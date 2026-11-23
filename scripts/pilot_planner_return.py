"""Pilot P2: return of the fixed-margin and the covariance planner per task setting (plan: docs/experiment_log.md).

    env -u PYTHONPATH .venv/bin/python scripts/pilot_planner_return.py --jobs 7 > results/pilot2/summary.md

Writes results/pilot2/episodes.csv (one row per cell, planner and episode, with the exact episode return) and
prints the per-cell table with Delta = return(classic_cov) - return(classic_mean) and its paired bootstrap CI.
"""

import argparse
import csv
import json
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.agents.classical import ClassicConfig, ClassicalPlanner  # noqa: E402
from src.envs.difficulty import level_config  # noqa: E402
from src.envs.nav_env import NavEnv  # noqa: E402
from src.eval.evaluate import CALIB_SEED_BASE, run_episode  # noqa: E402

KEEPOUT = (10, 20, 30, 50)
STEPS = (400, 800)
SHADOW = (0.5, 0.9)
PLANNERS = ("classic_mean", "classic_cov")
OUT = ROOT / "results" / "pilot2"


class ReturnTracker:
    """Wraps a NavEnv and sums the rewards of the current episode; everything else is passed through."""

    def __init__(self, env: NavEnv):
        self._env = env
        self.ret = 0.0

    def reset(self, **kw):
        self.ret = 0.0
        return self._env.reset(**kw)

    def step(self, action):
        out = self._env.step(action)
        self.ret += float(out[1])
        return out

    def __getattr__(self, name):
        return getattr(self._env, name)


def cell_name(k, t, s):
    return f"K{k}_T{t}_S{int(round(s * 100))}"


def job(args) -> list[dict]:
    k, t, s, variant, p, n = args
    cfg = level_config(8, reward_keepout=-float(k), max_steps=t, gate_shadow_prob=s)
    env = ReturnTracker(NavEnv("mean", cfg))
    pl = ClassicalPlanner(ClassicConfig(variant=variant, m0=p["m0"], k=p["k"]))
    rows = []
    for i in range(n):
        r = run_episode(pl, env, CALIB_SEED_BASE + i)
        rows.append({"cell": cell_name(k, t, s), "planner": variant, "episode": i, "return": env.ret,
                     "success": r["success"], "keepout": r["keepout"], "collision": r["collision"],
                     "timeout": r["timeout"], "steps": r["steps"], "gap_shadowed": r["gap_shadowed"],
                     "used_gap": r["used_gap"]})
    return rows


def paired_ci(d: np.ndarray, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--analyze-only", action="store_true",
                    help="recompute the tables from results/pilot2/episodes.csv without re-running the planners")
    a = ap.parse_args()
    if a.analyze_only:
        num = ("episode", "success", "keepout", "collision", "timeout", "steps", "gap_shadowed", "used_gap")
        rows = [{**r, "return": float(r["return"]), **{k: int(r[k]) for k in num}}
                for r in csv.DictReader((OUT / "episodes.csv").open())]
        a.episodes = len({r["episode"] for r in rows})
    else:
        params = json.loads((ROOT / "results/classical/params.json").read_text())
        jobs = [(k, t, s, v, params[v], a.episodes) for k, t, s in product(KEEPOUT, STEPS, SHADOW) for v in PLANNERS]
        with Pool(a.jobs) as pool:
            rows = [r for chunk in pool.imap(job, jobs) for r in chunk]
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "episodes.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print(f"# Pilot P2, planners, level 8, x1, {a.episodes} calibration episodes per cell\n")
    print("| cell | planner | return | success | keep-out | timeout | return, shadowed (n) |")
    print("|---|---|---|---|---|---|---|")
    verdicts = {}
    summary = []
    for k, t, s in product(KEEPOUT, STEPS, SHADOW):
        c = cell_name(k, t, s)
        by = {v: sorted((r for r in rows if r["cell"] == c and r["planner"] == v), key=lambda r: r["episode"])
              for v in PLANNERS}
        for v in PLANNERS:
            R = by[v]
            sh = [r["return"] for r in R if r["gap_shadowed"] == 1]
            pct = lambda key: 100 * np.mean([r[key] for r in R])  # noqa: E731
            print(f"| {c} | {v} | {np.mean([r['return'] for r in R]):+.2f} | {pct('success'):.1f} | "
                  f"{pct('keepout'):.1f} | {pct('timeout'):.1f} | {np.mean(sh):+.2f} ({len(sh)}) |")
        d = np.array([b["return"] - a_["return"] for a_, b in zip(by["classic_mean"], by["classic_cov"])])
        shm = np.array([r["gap_shadowed"] == 1 for r in by["classic_mean"]])
        lo, hi = paired_ci(d)
        lo_s, hi_s = paired_ci(d[shm])
        v = "rewards caution" if lo > 0 else "penalises caution" if hi < 0 else "undecided"
        verdicts[v] = verdicts.get(v, 0) + 1
        summary.append(f"| {c} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | {d[shm].mean():+.2f} "
                       f"[{lo_s:+.2f}, {hi_s:+.2f}] | {v} |")
    print("\n## Delta = return(classic_cov) - return(classic_mean), paired over episodes\n")
    print("| cell | Delta, all | 95% CI | Delta, shadowed [95% CI] | verdict |")
    print("|---|---|---|---|---|")
    print("\n".join(summary))
    print("\n" + ", ".join(f"{k}: {n}" for k, n in sorted(verdicts.items())))


if __name__ == "__main__":
    main()
