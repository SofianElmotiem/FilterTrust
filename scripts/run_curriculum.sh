#!/usr/bin/env bash
# Experiment 7 (docs/experiment_log.md, 2026-11-23): a curriculum where caution pays.
# Gate level 8, time limit 400, gap shadow 0.9; keep-out reward -10 for the first 1M steps, -50 for the next 1M.
# mean / mean_cov / mean_cov_nis x seeds 0-4. Evaluation in the final setting on 800 held-out test episodes at
# x1 and x0.25 (eval.csv), then the route classification on the same episodes (routes_eval.csv).
set -euo pipefail
cd "$(dirname "$0")/.."
LEVEL=8; ROOT=${ROOT:-results/exp7}; JOBS=${JOBS:-7}; mkdir -p $ROOT/logs
jobs() { for s in 0 1 2 3 4; do for v in mean mean_cov mean_cov_nis; do echo "$v $s"; done; done; }
run() {
  v=$1; s=$2; dir=$ROOT/level$LEVEL/$v/seed$s
  [ -f $dir/routes_eval.csv ] && { echo "skip"; return; }
  PY="env -u PYTHONPATH .venv/bin/python"
  $PY scripts/train.py --variant $v --seed $s --steps 2000000 --level $LEVEL --out $ROOT \
      --set reward_keepout=-10 --set max_steps=400 --set gate_shadow_prob=0.9 \
      --phase2-at 1000000 --set2 reward_keepout=-50 \
    && $PY scripts/evaluate.py $dir --episodes 800 --scales 1.0 0.25 \
    && $PY scripts/eval_routes.py --only $dir
}
export -f run; export ROOT LEVEL
jobs | xargs -P $JOBS -L 1 bash -c 'run $0 $1 > $ROOT/logs/$0_seed$1.log 2>&1 && echo "done $0 seed$1" || echo "FAILED $0 seed$1"'
