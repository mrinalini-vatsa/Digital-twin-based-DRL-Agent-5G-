"""Direct DRL (no digital twin): learns only from real ns-3 interaction; every env step is counted.

Example (from the ns-3 root):
  python3 rlslice/train.py --seed 0 --workers 10 --max-steps 50000 --out runs/direct_s0 \
     --cmd './ns3 run --no-build "main-nr-slicing --rl=1 --port={port} --tag={tag} --startEpisode={ep} --episodes={ep}"'
"""
import argparse, csv, os, sys, threading, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import kill_all, CFG, ACTIONS, N_ACTIONS, STATE_DIM, shape_reward, run_episode

ap = argparse.ArgumentParser()
ap.add_argument("--cmd", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--max-steps", type=int, default=50_000)
ap.add_argument("--ckpts", type=int, nargs="*", default=[10_000, 25_000, 50_000])
ap.add_argument("--port-base", type=int, default=7000)
ap.add_argument("--train-ids", type=int, nargs=2, default=[1000, 1999], help="inclusive episode-id range")
ap.add_argument("--utd", type=float, default=4.0, help="gradient updates per env step")
ap.add_argument("--eps-frac", type=float, default=0.5, help="fraction of budget over which eps decays")
ap.add_argument("--eps-min", type=float, default=0.05)
ap.add_argument("--hold", type=int, default=15, help="mean steps a random exploratory action is held")
ap.add_argument("--gmin", type=float, default=CFG["gamma_min"])
ap.add_argument("--gmax", type=float, default=CFG["gamma_max"])
ap.add_argument("--alpha", type=float, default=CFG["alpha"])
ap.add_argument("--reward", choices=["shaped", "dense"], default="shaped",
                help="shaped = paper's thresholded reward; dense = raw utility minus --dense-center")
ap.add_argument("--window", type=int, default=CFG["window"], help="trailing steps (x20 ms) used for the SSR")
ap.add_argument("--dense-center", type=float, default=2.44, help="dense reward = U - this (equal-split level)")
ap.add_argument("--agent", choices=["dqn", "dummy"], default="dqn", help="dummy = pipeline test only")
ap.add_argument("--algo", choices=["dqn", "ddqn"], default="ddqn", help="dqn = vanilla, ddqn = Double DQN")
ap.add_argument("--dueling", action="store_true", help="use the dueling network head (off by default)")
ap.add_argument("--ns3-dir", default=os.getcwd())
ap.add_argument("--keep-csv", default=None, help="directory to keep the full ns-3 CSV of every completed episode")
args = ap.parse_args()

args.ckpts = [c for c in args.ckpts if c <= args.max_steps]
cfg = dict(CFG, gamma_min=args.gmin, gamma_max=args.gmax, alpha=args.alpha, window=args.window)
os.makedirs(args.out, exist_ok=True)

if args.agent == "dqn":
    from agent import DQNAgent
    agent = DQNAgent(STATE_DIM, N_ACTIONS, seed=args.seed, algo=args.algo, dueling=args.dueling)
    print(f"algorithm: {args.algo}  dueling={args.dueling}  device={agent.dev}", flush=True)
else:
    class DummyAgent:                      # pipeline test only
        n = 0
        def ready(self): return True
        def push(self, *a): self.n += 1
        def update(self): return 0.0
        def act_greedy(self, s): return 0
        def sync_actor(self): pass
        def save(self, p): open(p, "w").write("dummy")
    agent = DummyAgent()

agent.meta = {"window": args.window, "reward": args.reward, "dense_center": args.dense_center}
print(f"reward={args.reward}  window={args.window} steps ({args.window*20} ms)", flush=True)
G = dict(steps=0, updates=0, stop=False, abort=False, loss=0.0, fails=0)
lock = threading.Lock()
step_f = open(os.path.join(args.out, "steps.csv"), "w", newline="")
step_w = csv.writer(step_f)
step_w.writerow(["step", "episode", "tms", "U", "ssr0", "ssr1", "ssr2", "se", "reward", "action_idx", "eps"])
ep_f = open(os.path.join(args.out, "episodes.csv"), "w", newline="")
ep_w = csv.writer(ep_f)
ep_w.writerow(["end_step", "worker", "episode", "U", "se", "ssr0", "ssr1", "ssr2", "ssr_sum", "steps"])


def eps_now(step):
    decay = max(args.eps_frac * args.max_steps, 1)
    return max(args.eps_min, 1.0 - (1.0 - args.eps_min) * step / decay)


class TrainPolicy:
    """Epsilon-greedy with sticky random actions (a random action is held ~`hold` steps, since a
    new random split every 20 ms would just average out). `p` is chosen so that the fraction of
    random *steps* equals eps."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.left, self.idx = 0, 0

    def reset(self):
        self.left = 0

    def act(self, m):
        if self.left > 0:
            self.left -= 1
            return ACTIONS[self.idx], self.idx
        e, H = eps_now(G["steps"]), args.hold
        p = e / (H - e * (H - 1))
        if self.rng.random() < p:
            self.idx = int(self.rng.integers(N_ACTIONS))
            self.left = int(self.rng.integers(max(2, H // 2), 2 * H - max(2, H // 2) + 1)) - 1
        else:
            self.idx = agent.act_greedy(m["state"])
        return ACTIONS[self.idx], self.idx


def on_step(ps, pidx, m, ep, tms):
    with lock:
        if G["stop"]:
            return
        G["steps"] += 1
        step = G["steps"]
        if step >= args.max_steps:
            G["stop"] = True
    r = (m["U"] - args.dense_center) if args.reward == "dense" else shape_reward(m["U"], step, args.max_steps, cfg)
    agent.push(ps, pidx, r, m["state"])
    with lock:
        step_w.writerow([step, ep, tms, "%.4f" % m["U"], *["%.3f" % s for s in m["ssr"]],
                         "%.4f" % m["se"], r, pidx, "%.3f" % eps_now(step)])
        if step % 500 == 0:
            step_f.flush()
        if step % 1000 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] steps={step} updates={G['updates']} "
                  f"loss={G['loss']:.4f} eps={eps_now(step):.2f}", flush=True)


def worker(w):
    rng = np.random.default_rng(args.seed * 1000 + w)
    pol = TrainPolicy(args.seed * 1000 + w)
    n = 0
    while not G["stop"]:
        ep = int(rng.integers(args.train_ids[0], args.train_ids[1] + 1))
        tag = f"d{args.seed}_w{w}_n{n}_e{ep}"
        n += 1
        try:
            _, s = run_episode(args.cmd, ep, args.port_base + w, tag, pol, args.out + "/ns3logs",
                               args.ns3_dir, on_step, lambda: G["stop"], keep_dir=args.keep_csv, cfg=cfg)
        except Exception as e:                       # a failed episode must not kill training
            print(f"[worker {w}] episode {ep} failed: {e}", flush=True)
            with lock:
                G["fails"] += 1
                if G["fails"] >= 4 and not G["stop"]:
                    print("ABORT: 4 consecutive episode failures with no success. Fix the ns-3 command first "
                          "(see the log tail above), then rerun.", flush=True)
                    G["abort"] = G["stop"] = True
            time.sleep(2)
            continue
        if s:
            G["fails"] = 0
            with lock:
                ep_w.writerow([G["steps"], w, ep, *["%.4f" % s[k] for k in
                               ("U", "se", "ssr0", "ssr1", "ssr2", "ssr_sum")], s["steps"]])
                ep_f.flush()


def learner():
    done = set()
    while True:
        s = G["steps"]
        for c in args.ckpts:
            if s >= c and c not in done:
                agent.save(os.path.join(args.out, f"ckpt_{c}.pt"))
                done.add(c)
                print(f"saved ckpt_{c}.pt", flush=True)
        if G["stop"] and (len(done) == len(args.ckpts) or G["abort"]):
            break
        if agent.ready() and G["updates"] < args.utd * s:
            G["loss"] = agent.update()
            G["updates"] += 1
            if G["updates"] % 200 == 0:
                agent.sync_actor()
        else:
            time.sleep(0.01)
    agent.save(os.path.join(args.out, "final.pt"))


L = threading.Thread(target=learner)
L.start()
W = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(args.workers)]
t0 = time.time()
for t in W:
    t.start()
try:
    for t in W:
        t.join()
except KeyboardInterrupt:
    print("interrupted: stopping workers and killing ns-3 (partial logs and final.pt are kept)", flush=True)
    G["abort"] = G["stop"] = True
    kill_all()
G["stop"] = True
L.join()
step_f.close(); ep_f.close()
print(f"done: {G['steps']} real steps in {(time.time()-t0)/3600:.2f} h")