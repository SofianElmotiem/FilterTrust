"""Classical baseline: tune on separate seeds, then evaluate with the parameters fixed.

    # 1. tuning (seeds 70,000,000 + i, scale 1.0), writes results/classical/tuning.csv and params.json
    env -u PYTHONPATH .venv/bin/python scripts/eval_classical.py tune --episodes 100 --jobs 6
    # 2. test with params.json: level 4 on the eval seeds, gate levels on the calibration seeds
    env -u PYTHONPATH .venv/bin/python scripts/eval_classical.py test --episodes 200 --jobs 6

The plan, grid and selection rule are fixed in docs/experiment_log.md (2026-11-08) before running.
"""

import argparse
import csv
import json
import sys
from dataclasses import replace
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.agents.classical import ClassicConfig, ClassicalPlanner  # noqa: E402
from src.envs.difficulty import level_config  # noqa: E402
from src.envs.nav_env import NavEnv  # noqa: E402
from src.eval.evaluate import CALIB_SEED_BASE, EVAL_SEED_BASE, FIELDS, TEST_SCALES, run_episode  # noqa: E402

CLASSIC_TUNE_SEED_BASE = 70_000_000
LEVELS = (4, 7, 8, 9)
GRID_M0 = (0.05, 0.1, 0.15, 0.2)
GRID_K = (1.0, 2.0, 3.0)
OUT = ROOT / "results" / "classical"
CFIELDS = FIELDS + ["m0", "k"]


def job(args) -> list[dict]:
    level, variant, m0, k, scale, seed_base, n = args
    cfg = replace(level_config(level), q_scale=scale, r_scale=scale)
    env = NavEnv("mean", cfg)                 # obs_mode only sets the obs; the planner reads the EKF
    pl = ClassicalPlanner(ClassicConfig(variant=variant, m0=m0, k=k))
    rows = []
    for i in range(n):
        r = run_episode(pl, env, seed_base + i)
        rows.append({"level": level, "variant": variant, "train_rand": 0, "seed": "", "test_scale": scale,
                     "episode": i, "m0": m0, "k": k, **r})
    return rows


def run(jobs: list, n_proc: int, path: Path) -> list[dict]:
    with Pool(n_proc) as p:
        rows = [r for chunk in p.imap(job, jobs) for r in chunk]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CFIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def mean_success(rows, **match) -> float:
    sub = [r for r in rows if all(r[k] == v for k, v in match.items())]
    return float(np.mean([r["success"] for r in sub]))


def tune(n: int, n_proc: int) -> None:
    jobs = [(lv, "classic_mean", m0, 0.0, 1.0, CLASSIC_TUNE_SEED_BASE, n) for lv in LEVELS for m0 in GRID_M0]
    jobs += [(lv, "classic_cov", m0, k, 1.0, CLASSIC_TUNE_SEED_BASE, n)
             for lv in LEVELS for m0, k in product(GRID_M0, GRID_K)]
    rows = run(jobs, n_proc, OUT / "tuning.csv")
    # Selection rule: highest success at scale 1, averaged with equal weight over the 4 levels;
    # ties go to the smaller m0, then the smaller k.
    def score(variant, m0, k):
        return np.mean([mean_success(rows, level=lv, variant=variant, m0=m0, k=k) for lv in LEVELS])
    best_mean = max(GRID_M0, key=lambda m0: (score("classic_mean", m0, 0.0), -m0))
    best_cov = max(product(GRID_M0, GRID_K), key=lambda mk: (score("classic_cov", *mk), -mk[0], -mk[1]))
    for m0 in GRID_M0:
        print(f"classic_mean m0={m0}: {100 * score('classic_mean', m0, 0.0):.1f}%")
    for m0, k in product(GRID_M0, GRID_K):
        print(f"classic_cov  m0={m0} k={k}: {100 * score('classic_cov', m0, k):.1f}%")
    params = {"classic_mean": {"m0": best_mean, "k": 0.0},
              "classic_cov": {"m0": best_cov[0], "k": best_cov[1]},
              "classic_cov_nis": {"m0": best_cov[0], "k": best_cov[1]}}
    (OUT / "params.json").write_text(json.dumps(params, indent=2))
    print("selected:", params)


def test(n: int, n_proc: int) -> None:
    params = json.loads((OUT / "params.json").read_text())
    jobs = []
    for lv, (v, p), s in product(LEVELS, params.items(), TEST_SCALES):
        base = EVAL_SEED_BASE if lv == 4 else CALIB_SEED_BASE
        jobs.append((lv, v, p["m0"], p["k"], s, base, n))
    rows = run(jobs, n_proc, OUT / "test.csv")
    for lv, v in product(LEVELS, params):
        line = "  ".join(f"x{s}: {100 * mean_success(rows, level=lv, variant=v, test_scale=s):.1f}" for s in TEST_SCALES)
        print(f"level {lv} {v:16s} success  {line}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "test"])
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if a.mode == "tune":
        tune(a.episodes or 100, a.jobs)
    else:
        test(a.episodes or 200, a.jobs)
