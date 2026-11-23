"""Sanity numbers for the EKF and the environment, reported in docs/experiment_log.md.

    env -u PYTHONPATH .venv/bin/python scripts/check_filter.py

1. Monte Carlo consistency of the bare EKF (circling robot, 4 beacons) at three filter tunings.
2. Pooled NEES inside NavEnv under random actions at the same tunings.
3. Localization error with beacons available vs unavailable, and env throughput.
All seeds are fixed, so the output is reproducible.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.envs.nav_env import NavConfig, NavEnv  # noqa: E402
from tests.test_ekf import run_nees  # noqa: E402

SCALES = (1.0, 0.25, 4.0)


def random_rollouts(env: NavEnv, n_episodes: int, seed: int = 0):
    """Yield info dicts from n_episodes of uniform random actions (episode i reset with seed i)."""
    rng = np.random.default_rng(seed)
    for ep in range(n_episodes):
        env.reset(seed=ep)
        while True:
            _, _, term, trunc, info = env.step(rng.uniform(-1, 1, 2))
            yield info
            if term or trunc:
                break


def main() -> None:
    n_runs = 100
    half = 1.96 * np.sqrt(2 * 3 * n_runs) / n_runs
    print(f"1. Bare EKF, {n_runs} Monte Carlo runs x 150 steps (ideal ANEES 3, 95% band 3 +- {half:.2f})")
    for s in SCALES:
        a = run_nees(s, s, n_runs=n_runs)
        print(f"   scale {s:4}: ANEES mean {a.mean():6.2f}, steps inside band {np.mean((a > 3 - half) & (a < 3 + half)):.2f}")

    print("2. NEES inside NavEnv, 100 episodes of random actions (chi2(3): mean 3, median 2.37)")
    for s in SCALES:
        n = np.array([i["nees"] for i in random_rollouts(NavEnv("mean_cov", NavConfig(q_scale=s, r_scale=s)), 100)])
        print(f"   scale {s:4}: mean {n.mean():6.2f}, median {np.median(n):6.2f}, steps {len(n)}")

    print("3. Position error of the calibrated EKF in NavEnv, 40 episodes of random actions")
    env = NavEnv("mean_cov")
    t0 = time.perf_counter()
    infos = list(random_rollouts(env, 40))
    rate = len(infos) / (time.perf_counter() - t0)
    on = np.array([i["pos_error"] for i in infos if i["beacons_enabled"]])
    off = np.array([i["pos_error"] for i in infos if not i["beacons_enabled"]])
    print(f"   beacons on : median {np.median(on):.3f} m, 90th pct {np.percentile(on, 90):.3f} m, n={len(on)}")
    print(f"   beacons off: median {np.median(off):.3f} m, 90th pct {np.percentile(off, 90):.3f} m, n={len(off)}")
    print(f"   throughput : {rate:.0f} env steps/s (single process, includes rollout loop)")


if __name__ == "__main__":
    main()
