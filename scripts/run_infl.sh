#!/usr/bin/env bash
# Experiment 4 (docs/experiment_log.md, 2026-11-08): covariance shown as an inflated keep-out scan.
# Gate level 8, mean / mean_infl / mean_infl_nis x seeds 0-4, fixed filter, 500k steps,
# eval at scales 0.25-4 on 200 held-out episodes.
set -euo pipefail
cd "$(dirname "$0")/.."
LEVEL=8; OUT=${OUT:-results/infl}; STEPS=${STEPS:-500000}; JOBS=${JOBS:-7}; mkdir -p $OUT/logs
jobs() { for v in mean mean_infl mean_infl_nis; do for s in 0 1 2 3 4; do echo "$v $s"; done; done; }
run() {
  v=$1; s=$2; dir=$OUT/level$LEVEL/$v/seed$s
  [ -f $dir/eval.csv ] && { echo "skip $v seed$s"; return; }
  PY="env -u PYTHONPATH .venv/bin/python"
  $PY scripts/train.py --variant $v --seed $s --steps $STEPS --level $LEVEL --out $OUT \
    && $PY scripts/evaluate.py $dir --episodes 200
}
export -f run; export OUT STEPS LEVEL
jobs | xargs -P $JOBS -L 1 bash -c 'run $0 $1 > $OUT/logs/$0_seed$1.log 2>&1 && echo "done $0 seed$1" || echo "FAILED $0 seed$1"'
