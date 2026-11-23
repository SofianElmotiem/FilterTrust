"""Evaluate one or more trained runs and write per-episode rows to CSV.

    env -u PYTHONPATH .venv/bin/python scripts/evaluate.py results/runs/mean_cov/seed0 --episodes 200
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.eval.evaluate import CALIB_SEED_BASE, EVAL_SEED_BASE, TEST_SCALES, evaluate_run, write_rows  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run directories containing model.zip and config.json")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--scales", type=float, nargs="+", default=list(TEST_SCALES))
    p.add_argument("--calibration", action="store_true",
                   help="use calibration seeds and write calib.csv (difficulty calibration only)")
    a = p.parse_args()
    for run in a.runs:
        run = Path(run)
        base = CALIB_SEED_BASE if a.calibration else EVAL_SEED_BASE
        rows = evaluate_run(run, a.episodes, tuple(a.scales), seed_base=base)
        write_rows(rows, run / ("calib.csv" if a.calibration else "eval.csv"))
        for s in a.scales:
            sub = [r for r in rows if r["test_scale"] == s]
            n = len(sub)
            succ, coll = sum(r["success"] for r in sub), sum(r["collision"] for r in sub)
            print(f"{run}  scale {s:4}: success {succ}/{n} ({100 * succ / n:.1f}%), collision {coll}/{n}")
