#!/usr/bin/env bash
# Main grid (fixed in docs/experiment_log.md, 2026-11-07): level 4, 500k steps, seeds 0-4.
# oracle (fixed filter only; it never sees the filter) + {mean, mean_cov, mean_cov_nis, raw} x {fixed, rand}.
# Each job trains, then evaluates on 200 held-out episodes at filter scales 0.25, 0.5, 1, 2, 4.
#   scripts/run_grid.sh            # all 45 runs, 8 in parallel
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/main}; STEPS=${STEPS:-500000}; JOBS=${JOBS:-8}; mkdir -p $OUT/logs
jobs() {
  for s in 0 1 2 3 4; do echo "oracle $s 0"; done
  for v in mean mean_cov mean_cov_nis; do for r in 0 1; do for s in 0 1 2 3 4; do echo "$v $s $r"; done; done; done
  for s in 0 1 2 3 4; do echo "raw $s 0"; echo "raw $s 1"; done          # slowest last; not used by H1 to H4
}
run() {
  v=$1; s=$2; r=$3; flag=""; tag=$v; [ "$r" = 1 ] && flag="--rand" && tag=${v}_rand
  dir=$OUT/level4/$tag/seed$s
  [ -f $dir/eval.csv ] && { echo "skip $tag seed$s"; return; }
  PY="env -u PYTHONPATH .venv/bin/python"
  $PY scripts/train.py --variant $v --seed $s --steps $STEPS --level 4 $flag --out $OUT \
    && $PY scripts/evaluate.py $dir --episodes 200
}
export -f run; export OUT STEPS
jobs | xargs -P $JOBS -L 1 bash -c 'run $0 $1 $2 > $OUT/logs/$0_r$2_seed$1.log 2>&1 && echo "done $0 rand=$2 seed$1" || echo "FAILED $0 rand=$2 seed$1"'
