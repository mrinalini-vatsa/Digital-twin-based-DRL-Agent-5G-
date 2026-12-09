"""Training curves, paper style: reward vs real environment steps ("rounds").

  python3 rlslice/plot_training.py runs/dqn_s0 runs/ddqn_s0 \
      --baselines runs/eval_base/eval.csv --out runs/training_curves.png

* Run folders must be named <algo>_s<seed> (e.g. dqn_s0, ddqn_s1). Several seeds of the same
  algorithm are averaged; the shaded band is the min-max over seeds.
* Panels: (a) shaped training reward (what the paper plots), (b) raw utility, (c) eMBB SSR, (d) URLLC SSR.
  Dashed horizontal lines = baseline policies from evaluate.py (fixed test episodes).
  Markers = checkpoint evaluations, found automatically in runs/eval_<algo>_s<seed>_<ckpt>/eval.csv.
* The shaped reward uses a threshold that grows during training, so it is NOT stationary: read the raw
  utility panel (b) for real progress. The curves also include exploration (epsilon decays 1 -> 0.05).
"""
import argparse, glob, os, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--baselines", default=None, help="eval.csv from the baseline evaluation")
ap.add_argument("--smooth", type=int, default=1000, help="moving-average window in steps")
ap.add_argument("--out", default="runs/training_curves.png")
args = ap.parse_args()

COLORS = ["tab:blue", "tab:red", "tab:green", "tab:orange", "tab:purple"]
PANELS = [("reward", "Reward (training, shaped)"), ("U", "Utility (raw, moving avg)"),
          ("ssr0", "eMBB SSR"), ("ssr1", "URLLC SSR")]


def algo_seed(d):
    m = re.match(r"(.+)_s(\d+)$", os.path.basename(os.path.normpath(d)))
    return (m.group(1), int(m.group(2))) if m else (os.path.basename(os.path.normpath(d)), 0)


runs, eps_end = {}, None
for d in args.dirs:
    algo, seed = algo_seed(d)
    df = pd.read_csv(os.path.join(d, "steps.csv")).drop_duplicates("step").sort_values("step")
    df = df.set_index("step").reindex(range(1, int(df.step.max()) + 1))
    if "eps" in df and eps_end is None and (df.eps <= df.eps.min() + 1e-3).any():
        eps_end = int(df.index[(df.eps <= df.eps.min() + 1e-3).values][0])
    sm = df[[c for c, _ in PANELS]].rolling(args.smooth, min_periods=max(50, args.smooth // 5)).mean()
    runs.setdefault(algo, []).append((seed, sm, os.path.dirname(os.path.normpath(d))))

fig, axs = plt.subplots(2, 2, figsize=(13, 8.5))
for ai, (algo, lst) in enumerate(sorted(runs.items())):
    col = COLORS[ai % len(COLORS)]
    n = min(len(sm) for _, sm, _ in lst)
    x = np.arange(1, n + 1)
    for ax, (c, title) in zip(axs.flat, PANELS):
        Y = np.vstack([sm[c].values[:n] for _, sm, _ in lst])
        ax.plot(x, np.nanmean(Y, 0), color=col, lw=2, label=f"{algo.upper()} ({len(lst)} seed{'s' if len(lst) > 1 else ''})")
        if len(lst) > 1:
            ax.fill_between(x, np.nanmin(Y, 0), np.nanmax(Y, 0), color=col, alpha=0.18)
    # checkpoint evaluations (fixed test episodes)
    pts = {}
    for seed, _, base in lst:
        for f in glob.glob(os.path.join(base, f"eval_{algo}_s{seed}_*", "eval.csv")):
            ck = int(re.search(r"_(\d+)$", os.path.dirname(f)).group(1))
            e = pd.read_csv(f)
            pts.setdefault(ck, []).append(e[["U", "ssr0", "ssr1"]].mean())
    if pts:
        cks = sorted(pts)
        for ax, c in zip(axs.flat[1:], ["U", "ssr0", "ssr1"]):
            ax.plot(cks, [np.mean([p[c] for p in pts[k]]) for k in cks], "D", color=col, ms=9, mec="k",
                    label=f"{algo.upper()} checkpoint eval (test episodes)")

if args.baselines and os.path.exists(args.baselines):
    b = pd.read_csv(args.baselines).groupby("policy")[["U", "ssr0", "ssr1"]].mean()
    styles = ["--", ":", "-.", (0, (5, 1))]
    for i, (pol, row) in enumerate(b.iterrows()):
        for ax, c in zip(axs.flat[1:], ["U", "ssr0", "ssr1"]):
            ax.axhline(row[c], color="0.35", ls=styles[i % 4], lw=1.3, label=f"{pol} (test)" if c == "U" else None)

for ax, (c, title) in zip(axs.flat, PANELS):
    ax.set_title(title)
    ax.set_xlabel("Real environment steps (interactions)")
    ax.grid(alpha=0.3)
    if eps_end:
        ax.axvline(eps_end, color="0.6", ls=":", lw=1)
axs[0, 0].set_ylabel("Reward")
axs[0, 0].legend(loc="lower right")
axs[0, 1].legend(loc="best", fontsize=8)
if eps_end:
    axs[0, 0].text(eps_end, axs[0, 0].get_ylim()[0], " exploration floor reached", color="0.4", fontsize=8, va="bottom")
fig.suptitle("Direct DRL (no digital twin): learning from real ns-3 interaction", y=0.995)
fig.tight_layout()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.savefig(args.out, dpi=150)
print("saved", args.out)