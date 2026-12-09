"""Evaluate baselines and checkpoints on a FIXED set of episodes (same scenario per episode id).

  python3 rlslice/evaluate.py --out runs/eval_baselines --policies equal prop random fixed:0.8,0.1,0.1 fixed:0.1,0.8,0.1 \
     --ids 9001 9002 9003 9004 --workers 10 --cmd '<same cmd template as train.py>'
  python3 rlslice/evaluate.py --out runs/eval_s0 --policies ckpt:runs/direct_s0/ckpt_50000.pt --ids 9001 ... 
Reported utility is the RAW utility (no reward shaping), averaged over steps.
"""
import argparse, csv, itertools, os, re, sys, threading, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--cmd", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--policies", nargs="+", required=True)
ap.add_argument("--ids", type=int, nargs="+", default=list(range(9001, 9009)))
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--port-base", type=int, default=8000)
ap.add_argument("--window", type=int, default=CFG["window"], help="SSR window for policies that do not carry their own")
ap.add_argument("--repeat", type=int, default=1, help="repeat each job (determinism check)")
ap.add_argument("--ns3-dir", default=os.getcwd())
ap.add_argument("--keep-csv", default=None, help="directory to keep the full ns-3 CSV of every completed episode")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)


def make(name):
    if name == "equal": return FixedPolicy(EQUAL)
    if name == "prop": return ProportionalPolicy()
    if name == "random": return RandomPolicy(seed=0)
    if name.startswith("fixed:"): return FixedPolicy([float(x) for x in name[6:].split(",")])
    if name.startswith("ckpt:"): return QPolicy(name[5:])
    sys.exit(f"unknown policy {name}")


jobs = [(p, ep, r) for p in args.policies for ep in args.ids for r in range(args.repeat)]
ports = itertools.cycle(range(args.port_base, args.port_base + args.workers))
plock, results = threading.Lock(), []
KEYS = ["policy", "episode", "rep", "U", "Uep", "se", "ssr0", "ssr1", "ssr2", "ssr_sum", "steps", "U10", "U50", "U90"]
inc_path = os.path.join(args.out, "eval.csv")
if not os.path.exists(inc_path):
    csv.writer(open(inc_path, "w", newline="")).writerow(KEYS)
free = list(range(args.port_base, args.port_base + args.workers))


def run(job):
    p, ep, r = job
    with plock:
        port = free.pop()
    try:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", p)[-30:]
        tag = f"ev_{safe}_{zlib.crc32(p.encode()) % 10000}_e{ep}_r{r}"
        pol = make(p)
        cfg = dict(CFG, window=pol.window or args.window)      # checkpoints use the window they were trained with
        steps, s = run_episode(args.cmd, ep, port, tag, pol, args.out + "/ns3logs", args.ns3_dir, keep_dir=args.keep_csv, cfg=cfg)
        q = np.percentile([m["U"] for m in steps], [10, 50, 90])
        res = dict(policy=p, episode=ep, rep=r, **s, U10=q[0], U50=q[1], U90=q[2])
        with plock:
            results.append(res)
            with open(inc_path, "a", newline="") as fh:     # incremental: safe to Ctrl-C
                csv.writer(fh).writerow([res[k] for k in KEYS])
            n_done = len(results)
        print(f"[{n_done}/{len(jobs)}] {p:28s} ep={ep} rep={r} U={s['U']:.3f} ssr=({s['ssr0']:.3f},{s['ssr1']:.3f},{s['ssr2']:.3f}) se={s['se']:.3f}", flush=True)
    except Exception as e:          # one failed job must not abort the batch
        print(f"FAILED {p} ep={ep} rep={r}: {str(e)[:600]}", flush=True)
    finally:
        with plock:
            free.append(port)


ex = ThreadPoolExecutor(args.workers)
try:
    list(ex.map(run, jobs))
except KeyboardInterrupt:
    print("\ninterrupted: cancelling queued jobs and killing ns-3 (finished results are in eval.csv)", flush=True)
    ex.shutdown(wait=False, cancel_futures=True)
    kill_all()
    os._exit(130)
ex.shutdown()

keys = KEYS
with open(os.path.join(args.out, "eval.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader()
    for r in sorted(results, key=lambda r: (r["policy"], r["episode"], r["rep"])): w.writerow({k: r[k] for k in keys})

print("\n%-28s %7s %7s %7s %7s %7s %7s | per-step U 10/50/90%%" % ("policy", "Uep", "U", "ssr0", "ssr1", "ssr2", "se"))
for p in args.policies:
    R = [r for r in results if r["policy"] == p]
    if R:
        m = lambda k: np.mean([r[k] for r in R])
        print("%-28s %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f | %.2f / %.2f / %.2f" % (p, m("Uep"), m("U"), m("ssr0"), m("ssr1"), m("ssr2"), m("se"), m("U10"), m("U50"), m("U90")))