#!/usr/bin/env bash
# Run from the ns-3 root:  bash rlslice/run.sh <step> [args]
# Steps: preflight | fake | check | baselines | valbase | train <dqn|ddqn> <seed> | eval <run> <seed> [ckpt] | plot <run dirs>
# Override via env vars, e.g.:  WORKERS=18 GMIN=2.45 bash rlslice/run.sh train 0
set -euo pipefail

PY311="${PY311:-$HOME/.pyenv/versions/3.11.13/bin/python}"   # python used ONLY to launch ./ns3
WORKERS="${WORKERS:-16}"                                      # ns-3 processes in parallel
GMIN="${GMIN:-2.4}"; GMAX="${GMAX:-2.7}"                      # reward thresholds (set from baselines)
TEST_IDS="${TEST_IDS:-9001 9002 9003 9004 9005 9006 9007 9008}"      # final comparison only
VAL_IDS="${VAL_IDS:-9101 9102 9103 9104 9105 9106 9107 9108}"       # for choosing reward/settings

NS3="$PY311 ./ns3 run --no-build \"main-nr-slicing --rl=1 --port={port} --tag={tag} --startEpisode={ep} --episodes={ep}\""
FAKE="python3 rlslice/fake_ns3.py --port {port} --episode {ep} --steps 300"

case "${1:-}" in
  preflight)   # 1 minute: GPU visible, ns-3 starts under 3.11, patched options present
    python3 -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
    $PY311 ./ns3 run --no-build "main-nr-slicing --PrintHelp" 2>&1 | grep -E -- "--(rl|port|tag|latUrllc|minShare)" || echo "!! patched options NOT found: rebuild ns-3 with the patched files"
    ;;
  fake)        # ~10 min, no ns-3: does the DQN learn on the fake environment?
    python3 rlslice/train.py --cmd "$FAKE" --out runs/fake_dqn --agent dqn --workers 4 --max-steps 8000 \
        --ckpts 8000 --train-ids 1 50 --gmin 2.3 --gmax 2.7 --utd 1
    python3 rlslice/evaluate.py --cmd "$FAKE" --out runs/fake_eval --workers 4 --ids 9001 9002 9003 9004 \
        --policies random equal prop ckpt:runs/fake_dqn/ckpt_8000.pt
    ;;
  check)       # run AFTER rebuilding ns-3: ONE episode; must show 1475 steps and 4426 CSV lines (~20-40 min)
    rm -rf runs/check20
    python3 rlslice/evaluate.py --cmd "$NS3" --out runs/check20 --workers 1 --ids 9003 --policies equal \
        --keep-csv runs/check20/csv
    python3 -c "import pandas as pd; d=pd.read_csv('runs/check20/eval.csv'); print('steps per episode:', int(d.steps.iloc[0]), '(expect 1475)')"
    wc -l runs/check20/csv/*.csv
    ;;
  baselines)   # 4 policies x 8 test episodes = 32 jobs; time it to learn episodes/hour
    python3 rlslice/evaluate.py --cmd "$NS3" --out runs/eval_base --workers "$WORKERS" --port-base "${PORT_BASE:-8000}" --ids $TEST_IDS \
        --policies equal prop random fixed:0.6,0.2,0.2 --keep-csv runs/eval_base/csv
    ;;
  valbase)     # baselines on the VALIDATION episodes (equal + fixed only: 16 jobs, ~2 h)
    python3 rlslice/evaluate.py --cmd "$NS3" --out runs/val_base --workers "$WORKERS" --port-base "${PORT_BASE:-8000}" \
        --ids $VAL_IDS --policies equal fixed:0.6,0.2,0.2 --keep-csv runs/val_base/csv
    ;;
  train)       # direct DRL, one algorithm + one seed, 50k real steps (override: STEPS=100000)
    ALGO="${2:?usage: train <dqn|ddqn> <seed>}"; SEED="${3:?usage: train <dqn|ddqn> <seed>}"
    RUN="${RUN:-$ALGO}"; OUT="runs/${RUN}_s$SEED"        # RUN=dqn_dense gives runs/dqn_dense_s0
    python3 rlslice/train.py --cmd "$NS3" --out "$OUT" --algo "$ALGO" --seed "$SEED" --workers "$WORKERS" \
        --max-steps "${STEPS:-50000}" --ckpts 10000 25000 50000 --utd 4 --gmin "$GMIN" --gmax "$GMAX" \
        --reward "${REWARD:-shaped}" --window "${WINDOW:-5}" --keep-csv "$OUT/csv"
    ;;
  eval)        # evaluate one checkpoint on the held-out test episodes
    ALGO="${2:?usage: eval <dqn|ddqn> <seed> [ckpt_steps]}"; SEED="${3:?usage: eval <dqn|ddqn> <seed> [ckpt_steps]}"
    CK="${4:-50000}"
    if [ "${VAL:-0}" = 1 ]; then IDSX="$VAL_IDS"; PFX=runs/val_eval; else IDSX="$TEST_IDS"; PFX=runs/eval; fi   # VAL=1: validation episodes
    python3 rlslice/evaluate.py --cmd "$NS3" --out "${PFX}_${ALGO}_s${SEED}_$CK" --workers "$WORKERS" --port-base "${PORT_BASE:-8000}" \
        --ids $IDSX --policies "ckpt:runs/${ALGO}_s$SEED/ckpt_$CK.pt" --keep-csv "${PFX}_${ALGO}_s${SEED}_$CK/csv"
    ;;
  plot)        # training curves: bash rlslice/run.sh plot runs/dqn_s0 runs/ddqn_s0
    shift
    python3 rlslice/plot_training.py "$@" --baselines runs/eval_base/eval.csv --out runs/training_curves.png
    ;;
  *) echo "usage: bash rlslice/run.sh preflight | fake | check | baselines | valbase | train <dqn|ddqn> <seed> | eval <run> <seed> [ckpt] | plot <run dirs>"; exit 1 ;;
esac