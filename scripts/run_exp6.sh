#!/usr/bin/env bash
# Experiment 6 (docs/experiment_log.md, 2026-11-17): does PPO use the covariance where caution pays?
# Gate level 8, cells N = K10_T800_S50 and P = K50_T400_S90, mean / mean_cov x seeds 0-4, 2M steps,
# evaluation on 400 held-out test episodes at x1 and x0.25 (eval.csv).
set -euo pipefail
cd "$(dirname "$0")/.."
LEVEL=8; ROOT=${ROOT:-results/exp6}; STEPS=${STEPS:-2000000}; JOBS=${JOBS:-7}; mkdir -p $ROOT/logs
jobs() {
  for c in "50 400 90" "10 800 50"; do for s in 0 1 2 3 4; do for v in mean mean_cov; do
    echo "$c $v $s"; done; done; done
}
run() {
  k=$1; t=$2; p=$3; v=$4; s=$5; out=$ROOT/K${k}_T${t}_S${p}; dir=$out/level$LEVEL/$v/seed$s
  [ -f $dir/eval.csv ] && { echo "skip"; return; }
  PY="env -u PYTHONPATH .venv/bin/python"
  $PY scripts/train.py --variant $v --seed $s --steps $STEPS --level $LEVEL --out $out \
      --set reward_keepout=-$k --set max_steps=$t --set gate_shadow_prob=0.$p \
    && $PY scripts/evaluate.py $dir --episodes 400 --scales 1.0 0.25
}
export -f run; export ROOT STEPS LEVEL
jobs | xargs -P $JOBS -L 1 bash -c 'run $0 $1 $2 $3 $4 > $ROOT/logs/K$0_T$1_S$2_$3_seed$4.log 2>&1 && echo "done K$0_T$1_S$2 $3 seed$4" || echo "FAILED K$0_T$1_S$2 $3 seed$4"'
