#!/usr/bin/env bash
# Second experiment: 35 non-recurrent runs at 5 filter tunings, 4 jobs in parallel.
set -euo pipefail
cd "$(dirname "$0")/.."
export ROOT_RUNS=results/main/level4
for t in oracle mean mean_rand mean_cov mean_cov_rand mean_cov_nis mean_cov_nis_rand; do for s in 0 1 2 3 4; do echo $ROOT_RUNS/$t/seed$s; done; done \
  | xargs -P ${JOBS:-4} -I{} bash -c '[ -f {}/eval_tunings.csv ] || { env -u PYTHONPATH .venv/bin/python scripts/evaluate_tunings.py {} && echo "done {}" || echo "FAILED {}"; }'
