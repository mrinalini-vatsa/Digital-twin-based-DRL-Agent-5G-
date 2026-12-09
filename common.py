"""Shared pieces: config, action grid, ns-3 session, state/reward tracker, baseline policies."""
import atexit, collections, math, os, shutil, signal, socket, subprocess, sys, threading, time
import numpy as np

# ns-3 children run in their own session (so we can kill the whole tree), which means Ctrl-C does NOT
# reach them. We therefore track them and kill them on exit / SIGTERM / Ctrl-C.
_ACTIVE, _ALOCK = set(), threading.Lock()


def kill_all():
    with _ALOCK:
        pids = list(_ACTIVE)
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGKILL)
        except Exception:
            pass


atexit.register(kill_all)
if threading.current_thread() is threading.main_thread():
    def _term(*a):                      # SIGTERM behaves like Ctrl-C (same clean-up path)
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)

# ----------------------------------------------------------------------------- config
CFG = dict(
    window=5,            # trailing steps (x20 ms) used for SSR
    alpha=0.1,           # weight of spectrum efficiency (bps/Hz)  -- calibrate
    beta=(1.0, 1.0, 1.0),
    gamma_min=2.0,       # reward-threshold ramp, PLACEHOLDERS -- calibrate from baselines
    gamma_max=2.8,
    total_bw_hz=100e6,
)

# action grid: 0.1 steps, every slice >= 0.1  -> 36 actions
ACTIONS = np.array([[a, b, 10 - a - b] for a in range(1, 9) for b in range(1, 10 - a)], float) / 10.0
N_ACTIONS = len(ACTIONS)
EQUAL = np.array([1 / 3, 1 / 3, 1 / 3])


def _clip(x, lo, hi):
    return min(max(x, lo), hi)


def _logbps(x):
    return math.log10(1.0 + max(x, 0.0)) / 9.0


FEATS = [  # (csv column, transform to ~[0,1])
    ("arrival_rate_bps", _logbps),
    ("ema_throughput_bps", _logbps),
    ("avg_mcs", lambda x: _clip(x / 28.0, 0, 1)),
    ("overload_ratio", lambda x: _clip(x, 0, 5) / 5.0),
    ("buffer_occupancy_ratio", lambda x: _clip(x, 0, 1)),
    ("avg_network_delay_ms", lambda x: math.log10(1.0 + max(x, 0.0)) / 4.0),
    ("delivery_efficiency", lambda x: _clip(x, 0, 1)),
    ("number_ue", lambda x: _clip(x / 50.0, 0, 1)),
]
STATE_DIM = 3 * (len(FEATS) + 1) + 3        # per-slice feats + window SSR, + last action


def shape_reward(U, step, total_steps, cfg=CFG):
    """Paper's reshaped reward with a linearly growing threshold (step = global env steps)."""
    gmin, gmax = cfg["gamma_min"], cfg["gamma_max"]
    gamma_t = min(gmin + (gmax - gmin) * step / max(total_steps, 1), gmax)
    if U < gamma_t:
        return 0.0
    if U < gmax:
        return 1.0
    return 1.0 + (U - gmax) / 2.0


# ----------------------------------------------------------------------------- ns-3 session
class Ns3Episode:
    """One ns-3 process = one episode. We are the TCP server; ns-3 connects."""

    def __init__(self, cmd_tpl, ep, port, tag, logdir, cwd=None, keep_dir=None):
        self.tag, self.cwd, self.ep, self.keep_dir = tag, cwd or os.getcwd(), ep, keep_dir
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))
        self.srv.listen(1)
        self.srv.settimeout(600)
        os.makedirs(logdir, exist_ok=True)
        self.logpath = os.path.join(logdir, f"ns3_{tag}.log")
        self.log = open(self.logpath, "w")
        cmd = cmd_tpl.format(port=port, tag=tag, ep=ep)
        shutil.rmtree(os.path.join(self.cwd, "CSV_" + tag), ignore_errors=True)   # stale CSV -> ns-3 would [SKIP]
        self.proc = subprocess.Popen(cmd, shell=True, cwd=self.cwd, stdout=self.log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        with _ALOCK:
            _ACTIVE.add(self.proc.pid)
        self.conn = self.f = None
        self.col = {}

    def _tail(self, n=15):
        try:
            return "".join(open(self.logpath).readlines()[-n:])
        except Exception:
            return "(no log)"

    def accept(self, timeout=1800):
        """Wait for ns-3 to connect; fail fast (with the log tail) if the process dies first."""
        t0 = time.time()
        self.srv.settimeout(5)
        while True:
            try:
                self.conn, _ = self.srv.accept()
                break
            except socket.timeout:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"ns-3 exited (code {self.proc.returncode}) before connecting. "
                                       f"Log tail ({self.logpath}):\n{self._tail()}")
                if time.time() - t0 > timeout:
                    raise TimeoutError(f"ns-3 did not connect within {timeout}s. Log tail:\n{self._tail()}")
        self.conn.settimeout(1800)
        self.f = self.conn.makefile("rw", newline="\n")
        print(f"[{self.tag}] ns-3 connected after {time.time() - t0:.0f}s", flush=True)

    def read_obs(self):
        """-> (tms, done, cum[3]=(tx,rx,inTime), rows) or None if ns-3 closed the socket."""
        while True:
            line = self.f.readline()
            if not line:
                return None
            line = line.rstrip("\n")
            if line.startswith("HEADER "):
                self.col = {c: i for i, c in enumerate(line[7:].split(","))}
            elif line.startswith("OBS "):
                break
        _, tms, done = line.split()
        cum = [None] * 3
        for _ in range(3):
            p = self.f.readline().split()           # CUM i tx rx inTime
            cum[int(p[1])] = (int(p[2]), int(p[3]), int(p[4]))
        assert self.f.readline().strip() == "ROWS"
        rows = []
        while True:
            r = self.f.readline().rstrip("\n")
            if r == "END":
                break
            rows.append(r.split(","))
        return int(tms), done == "1", cum, rows

    def send_action(self, vec):
        self.f.write("ACT %.5f %.5f %.5f\n" % tuple(vec))
        self.f.flush()

    def close(self, wait_exit=False):
        for c in (self.f, self.conn, self.srv):
            try:
                c.close()
            except Exception:
                pass
        if wait_exit and self.proc.poll() is None:      # episode ended normally: let ns-3 exit by itself
            try:
                self.proc.wait(timeout=120)
            except Exception:
                pass
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        with _ALOCK:
            _ACTIVE.discard(self.proc.pid)
        self.log.close()
        if self.keep_dir and wait_exit:                  # keep the full ns-3 CSV of COMPLETED episodes
            src = os.path.join(self.cwd, "CSV_" + self.tag, f"simulation_{self.ep}.csv")
            if os.path.exists(src):
                os.makedirs(self.keep_dir, exist_ok=True)
                shutil.move(src, os.path.join(self.keep_dir, f"{self.tag}.csv"))
        shutil.rmtree(os.path.join(self.cwd, "CSV_" + self.tag), ignore_errors=True)


# ----------------------------------------------------------------------------- state / reward
def _f(x):
    try:
        v = float(x)
        return 0.0 if math.isnan(v) else v
    except ValueError:
        return 0.0


class Tracker:
    """Turns ns-3 observations into (state, utility, SSR, SE). One per episode."""

    def __init__(self, cfg=CFG):
        self.cfg = cfg
        self.hist = collections.deque(maxlen=cfg["window"])
        self.prev_cum = None
        self.first_cum = None
        self.last_cum = None
        self.last_action = EQUAL.copy()
        self.Us, self.SEs = [], []

    def set_action(self, vec):
        self.last_action = np.asarray(vec, float)

    def update(self, col, cum, rows):
        sl = {}
        for r in rows:
            sl[int(_f(r[col["slice_id"]]))] = r
        if self.prev_cum is None:
            self.first_cum = cum
            delta = [(0, 0)] * 3
        else:
            delta = [(cum[i][0] - self.prev_cum[i][0], cum[i][2] - self.prev_cum[i][2]) for i in range(3)]
        self.prev_cum = self.last_cum = cum
        self.hist.append(delta)
        ssr = []
        for i in range(3):
            tx = sum(h[i][0] for h in self.hist)
            it = sum(h[i][1] for h in self.hist)
            ssr.append(1.0 if tx <= 0 else min(1.0, it / tx))   # nothing sent -> nothing violated
        thr = [_f(sl[i][col["throughput_bps"]]) for i in range(3)]
        se = sum(thr) / self.cfg["total_bw_hz"]
        U = self.cfg["alpha"] * se + sum(b * s for b, s in zip(self.cfg["beta"], ssr))
        feats = []
        for i in range(3):
            for name, fn in FEATS:
                feats.append(fn(_f(sl[i][col[name]])))
            feats.append(ssr[i])
        state = np.array(feats + list(self.last_action), np.float32)
        self.Us.append(U)
        self.SEs.append(se)
        return dict(state=state, U=U, ssr=ssr, se=se, thr=thr,
                    arrival=[_f(sl[i][col["arrival_rate_bps"]]) for i in range(3)])

    def summary(self):
        if self.first_cum is None:
            return {}
        tot = []
        for i in range(3):
            tx = self.last_cum[i][0] - self.first_cum[i][0]
            it = self.last_cum[i][2] - self.first_cum[i][2]
            tot.append(1.0 if tx <= 0 else min(1.0, it / tx))
        # Uep = episode-level utility from cumulative counts: independent of the SSR window, so it is
        # the number to compare across runs that use different windows.
        uep = self.cfg["alpha"] * float(np.mean(self.SEs)) + sum(tot)
        return dict(U=float(np.mean(self.Us)), Uep=float(uep), se=float(np.mean(self.SEs)),
                    ssr0=tot[0], ssr1=tot[1], ssr2=tot[2], ssr_sum=sum(tot), steps=len(self.Us))


def run_episode(cmd_tpl, ep, port, tag, policy, logdir, cwd=None, on_step=None, should_stop=None, keep_dir=None, cfg=None):
    """Runs one ns-3 episode under `policy`. on_step(prev_state, prev_idx, metrics, ep, tms)
    is called for every transition. Returns (list of per-step metrics, episode summary)."""
    sess = Ns3Episode(cmd_tpl, ep, port, tag, logdir, cwd, keep_dir)
    trk, prev, steps, finished = Tracker(cfg or CFG), None, [], False
    try:
        sess.accept()
        policy.reset()
        while True:
            o = sess.read_obs()
            if o is None:
                break
            tms, done, cum, rows = o
            m = trk.update(sess.col, cum, rows)
            if prev is not None and on_step:
                on_step(prev[0], prev[1], m, ep, tms)
            steps.append(m)
            if done:
                finished = True
                break
            if should_stop and should_stop():
                break
            vec, idx = policy.act(m)
            trk.set_action(vec)
            sess.send_action(vec)
            prev = (m["state"], idx)
    finally:
        sess.close(wait_exit=finished)
    return steps, trk.summary()


# ----------------------------------------------------------------------------- baseline policies
class Policy:
    window = None          # SSR window the policy was trained with (None = use the default)

    def reset(self):
        pass


class FixedPolicy(Policy):
    def __init__(self, vec):
        self.vec = np.asarray(vec, float) / np.sum(vec)

    def act(self, m):
        return self.vec, -1


class ProportionalPolicy(Policy):
    """Share proportional to offered load (arrival rate), floored at 0.1 per slice."""

    def act(self, m):
        a = np.maximum(np.array(m["arrival"]), 1.0)
        v = np.maximum(a / a.sum(), 0.1)
        return v / v.sum(), -1


class RandomPolicy(Policy):
    """Random grid action held for 10 steps (comparable to the sticky exploration)."""

    def __init__(self, seed=0, hold=10):
        self.rng, self.hold = np.random.default_rng(seed), hold
        self.left, self.idx = 0, 0

    def act(self, m):
        if self.left <= 0:
            self.idx, self.left = int(self.rng.integers(N_ACTIONS)), self.hold
        self.left -= 1
        return ACTIONS[self.idx], -1


class QPolicy(Policy):
    """Greedy policy from a saved Dueling DDQN checkpoint."""

    def __init__(self, path):
        import torch
        from agent import QNet
        self.torch = torch
        ck = torch.load(path, map_location="cpu")
        if isinstance(ck, dict) and "state_dict" in ck:
            sd, dueling = ck["state_dict"], ck["arch"]["dueling"]
        else:                                    # older checkpoints (pilot/fake) were dueling
            sd, dueling = ck, True
        self.net = QNet(STATE_DIM, N_ACTIONS, dueling=dueling)
        self.net.load_state_dict(sd)
        self.window = (ck["arch"].get("meta", {}) if isinstance(ck, dict) and "arch" in ck else {}).get("window")
        self.net.eval()

    def act(self, m):
        with self.torch.no_grad():
            q = self.net(self.torch.from_numpy(m["state"])[None])
        i = int(q.argmax())
        return ACTIONS[i], i