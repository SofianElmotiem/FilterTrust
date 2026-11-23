#!/usr/bin/env bash
# Pilot P1 (docs/experiment_log.md, 2026-11-17): when does a policy use the covariance?
# Gate level 8 with keep-out reward -10/-50 x time limit 400/800 x gap-shadow probability 0.5/0.9;
# mean / mean_cov x seeds 200, 201; 500k steps; evaluation on 200 calibration episodes at x1 (calib.csv).
set -euo pipefail
cd "$(dirname "$0")/.."
LEVEL=8; ROOT=${ROOT:-results/pilot}; STEPS=${STEPS:-500000}; JOBS=${JOBS:-7}; mkdir -p $ROOT/logs
jobs() {
  for k in 10 50; do for t in 400 800; do for p in 50 90; do
    for v in mean mean_cov; do for s in 200 201; do echo "$k $t $p $v $s"; done; done
  done; done; done
}
run() {
  k=$1; t=$2; p=$3; v=$4; s=$5; out=$ROOT/K${k}_T${t}_S${p}; dir=$out/level$LEVEL/$v/seed$s
  [ -f $dir/calib.csv ] && { echo "skip"; return; }
  PY="env -u PYTHONPATH .venv/bin/python"
  $PY scripts/train.py --variant $v --seed $s --steps $STEPS --level $LEVEL --out $out \
      --set reward_keepout=-$k --set max_steps=$t --set gate_shadow_prob=0.$p \
    && $PY scripts/evaluate.py $dir --episodes 200 --scales 1.0 --calibration
}
export -f run; export ROOT STEPS LEVEL
jobs | xargs -P $JOBS -L 1 bash -c 'run $0 $1 $2 $3 $4 > $ROOT/logs/K$0_T$1_S$2_$3_seed$4.log 2>&1 && echo "done K$0_T$1_S$2 $3 seed$4" || echo "FAILED K$0_T$1_S$2 $3 seed$4"'
