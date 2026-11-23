"""Second experiment: evaluate one trained run at the (q, r) filter tunings, writing eval_tunings.csv.

    env -u PYTHONPATH .venv/bin/python scripts/evaluate_tunings.py results/main/level4/mean/seed0
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.eval.evaluate import TUNING_FIELDS, evaluate_tunings, write_rows  # noqa: E402

if __name__ == "__main__":
    run = Path(sys.argv[1])
    write_rows(evaluate_tunings(run, 200), run / "eval_tunings.csv", TUNING_FIELDS)
