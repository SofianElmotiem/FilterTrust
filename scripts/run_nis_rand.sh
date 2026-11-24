#!/usr/bin/env bash
# Experiment 8 (docs/experiment_log.md, 2026-11-24): the NIS policy of experiment 7, trained with randomly
# mis-tuned filters. Same curriculum, setting and evaluation as experiment 7 (scripts/run_curriculum.sh);
# only --rand is added. mean_cov_nis_rand x seeds 0-4.
set -euo pipefail
cd "$(dirname "$0")/.."
LEVEL=8; ROOT=${ROOT:-results/exp8}; JOBS=${JOBS:-5}; mkdir -p $ROOT/logs
run() {
  s=$1; dir=$ROOT/level$LEVEL/mean_cov_nis_rand/seed$s
  [ -f $dir/routes_eval.csv ] && { echo "skip"; return; }
  PY="env -u PYTHONPATH .venv/bin/python"
  $PY scripts/train.py --variant mean_cov_nis --rand --seed $s --steps 2000000 --level $LEVEL --out $ROOT \
      --set reward_keepout=-10 --set max_steps=400 --set gate_shadow_prob=0.9 \
      --phase2-at 1000000 --set2 reward_keepout=-50 \
    && $PY scripts/evaluate.py $dir --episodes 800 --scales 1.0 0.25 \
    && $PY scripts/eval_routes.py --only $dir
}
export -f run; export ROOT LEVEL
printf "%s\n" 0 1 2 3 4 | xargs -P $JOBS -I{} bash -c 'run {} > $ROOT/logs/seed{}.log 2>&1 && echo "done seed{}" || echo "FAILED seed{}"'
