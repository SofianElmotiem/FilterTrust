"""Classical baseline: distance field, margins and a full episode through the shared evaluator."""

import numpy as np
import pytest

from src.agents.classical import ClassicConfig, ClassicalPlanner, distance_field
from src.envs.difficulty import level_config
from src.envs.nav_env import NavConfig, NavEnv
from src.eval.evaluate import run_episode


def test_distance_field_goes_around_a_wall():
    free = np.ones((10, 10), dtype=bool)
    free[5, :8] = False                       # wall with an opening at j = 8, 9
    V = distance_field(free, (0, 0), 1.0)
    assert V[0, 0] == 0.0 and not np.isfinite(V[5, 0])
    assert V[9, 0] > 9.0                      # must detour through the opening
    assert np.isfinite(V[9, 0])


def test_unreachable_cells_are_inf():
    free = np.ones((6, 6), dtype=bool)
    free[3, :] = False
    V = distance_field(free, (0, 0), 1.0)
    assert np.all(~np.isfinite(V[4:, :]))


@pytest.mark.parametrize("variant", ["classic_mean", "classic_cov", "classic_cov_nis"])
def test_margin_rules(variant):
    env = NavEnv("mean", NavConfig())
    env.reset(seed=0)
    pl = ClassicalPlanner(ClassicConfig(variant=variant, m0=0.1, k=2.0, m_max=10.0))
    pl.reset(env)
    env.ekf.P[:2, :2] = np.diag([0.04, 0.01])            # sigma = 0.2
    env.nis_ema = 8.0                                     # 4x the consistent value
    m = pl.margin()
    expected = {"classic_mean": 0.1, "classic_cov": 0.1 + 2 * 0.2, "classic_cov_nis": 0.1 + 2 * 0.2 * 2.0}
    assert m == pytest.approx(expected[variant])
    env.nis_ema = 1.0                                     # underconfident: no deflation
    if variant == "classic_cov_nis":
        assert pl.margin() == pytest.approx(0.5)


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        ClassicalPlanner(ClassicConfig(variant="classic_oracle"))


def test_planner_reaches_goal_without_degradation():
    cfg = NavConfig(n_obstacles=2, blackout_prob=0.0, n_dropout_zones=0)
    env = NavEnv("mean", cfg)
    pl = ClassicalPlanner(ClassicConfig(variant="classic_cov"))
    wins = sum(run_episode(pl, env, 123 + i)["success"] for i in range(5))
    assert wins >= 4


def test_planner_runs_on_gate_level():
    env = NavEnv("mean", level_config(8))
    r = run_episode(ClassicalPlanner(ClassicConfig(variant="classic_cov_nis")), env, 7)
    assert r["used_gap"] in (0, 1) and r["steps"] > 0
