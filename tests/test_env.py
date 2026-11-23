import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.envs.geometry import in_collision, ray_distances
from src.envs.nav_env import OBS_MODES, NavConfig, NavEnv

NO_OBSTACLES = np.zeros((0, 3))
STRAIGHT = np.array([1.0, 0.0])  # full speed, no turning


def test_rays_hit_walls_at_known_distances():
    d = ray_distances(np.array([2.0, 5.0]), 0.0, 4, 10.0, 10.0, NO_OBSTACLES)
    np.testing.assert_allclose(d, [8.0, 5.0, 2.0, 5.0])   # +x, +y, -x, -y


def test_rays_are_capped_and_hit_circles():
    d = ray_distances(np.array([2.0, 5.0]), 0.0, 4, 3.0, 10.0, np.array([[5.0, 5.0, 1.0]]))
    np.testing.assert_allclose(d, [2.0, 3.0, 2.0, 3.0])   # circle front at 2 m, others capped


def test_collision_with_wall_and_obstacle():
    obs = np.array([[5.0, 5.0, 1.0]])
    assert in_collision(np.array([0.1, 5.0]), 0.2, 10.0, obs)
    assert in_collision(np.array([5.0, 6.1]), 0.2, 10.0, obs)
    assert not in_collision(np.array([5.0, 6.3]), 0.2, 10.0, obs)


@pytest.mark.parametrize("mode", OBS_MODES)
def test_gymnasium_env_checker(mode):
    check_env(NavEnv(mode), skip_render_check=True)


@pytest.mark.parametrize("mode", OBS_MODES)
def test_observation_matches_space(mode):
    env = NavEnv(mode)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    for _ in range(20):
        obs, *_ = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs))


def test_same_seed_same_episode():
    def rollout(seed):
        env = NavEnv("mean_cov")
        obs, _ = env.reset(seed=seed)
        rng = np.random.default_rng(123)
        out = [obs]
        for _ in range(100):
            obs, r, term, trunc, _ = env.step(rng.uniform(-1, 1, 2))
            out.append(np.append(obs, r))
            if term or trunc:
                break
        return out
    a, b, c = rollout(7), rollout(7), rollout(8)
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0])


def test_oracle_mode_sees_true_pose():
    env = NavEnv("oracle")
    obs, info = env.reset(seed=3)
    L = env.cfg.arena_size
    pose = obs[env.cfg.n_rays + 2:env.cfg.n_rays + 4]
    np.testing.assert_allclose(pose, info["true_pose"][:2] / L, atol=1e-6)


def test_reaching_goal_is_success():
    env = NavEnv("oracle")
    env.reset(seed=0, options={"start": [2.0, 5.0], "start_heading": 0.0, "goal": [3.0, 5.0],
                               "obstacles": NO_OBSTACLES})
    for _ in range(20):
        _, r, term, trunc, info = env.step(STRAIGHT)
        if term:
            break
    assert info["is_success"] and not info["collision"]
    assert r > env.cfg.reward_success - 1.0


def test_driving_into_wall_is_collision():
    env = NavEnv("oracle")
    env.reset(seed=0, options={"start": [8.0, 5.0], "start_heading": 0.0, "goal": [2.0, 2.0],
                               "obstacles": NO_OBSTACLES})
    for _ in range(40):
        _, r, term, trunc, info = env.step(STRAIGHT)
        if term:
            break
    assert info["collision"] and not info["is_success"]


def circle_traces(start, blackout):
    """Covariance trace while the robot drives a slow circle with no obstacles or dropout zones."""
    env = NavEnv("mean_cov")
    env.reset(seed=0, options={"start": start, "start_heading": 0.0, "goal": [8.0, 8.0],
                               "obstacles": NO_OBSTACLES, "dropout_zones": np.zeros((0, 3)),
                               "blackout": blackout})
    traces, seen = [], []
    for _ in range(90):
        _, _, term, _, info = env.step(np.array([-0.6, 0.3]))
        assert not term
        traces.append(info["cov_trace"])
        seen.append(info["n_beacons_seen"])
    return np.array(traces), np.array(seen)


def test_covariance_grows_in_blackout_and_recovers_with_two_beacons():
    traces, seen = circle_traces([3.0, 2.5], blackout=(10, 60))   # two beacons within range here
    assert seen[8] >= 2 and seen[58] == 0 and seen[85] >= 2
    assert traces[58] > 5 * traces[8]      # grows while beacons are off
    assert traces[85] < 0.2 * traces[58]   # recovers once they return


def test_one_beacon_localizes_worse_than_two():
    """Spatial structure the experiment relies on: near the centre only one beacon is in range."""
    centre, seen_c = circle_traces([5.0, 5.0], blackout=None)
    corner, seen_k = circle_traces([3.0, 2.5], blackout=None)
    assert seen_c.max() == 1 and seen_k.min() >= 2
    assert np.median(centre) > 2 * np.median(corner)


def test_filter_scale_randomization_is_seeded_and_in_range():
    cfg = NavConfig(q_scale_range=(0.25, 4.0), r_scale_range=(0.25, 4.0))
    scales = []
    for seed in range(20):
        _, info = NavEnv("mean_cov", cfg).reset(seed=seed)
        scales.append((info["q_scale"], info["r_scale"]))
    scales = np.array(scales)
    assert np.all((scales >= 0.25) & (scales <= 4.0))
    assert len(np.unique(scales[:, 0])) == 20
    _, again = NavEnv("mean_cov", cfg).reset(seed=0)
    assert again["q_scale"] == scales[0, 0]


# --- keep-out zones and NIS ------------------------------------------------------------

def keepout_env(**kw):
    return NavEnv("oracle", NavConfig(n_keepout=4, keepout_radius=(0.6, 1.0), **kw))


def test_keepout_zones_respect_clearance_and_block_the_straight_line():
    env = keepout_env()
    for seed in range(50):
        env.reset(seed=seed)
        assert env.keepout.shape == (4, 3)
        for cx, cy, r in env.keepout:
            for p in (env.start, env.goal):
                assert np.hypot(cx - p[0], cy - p[1]) > r + env.cfg.keepout_clearance
        # The first zone crosses the start-goal segment.
        cx, cy, r = env.keepout[0]
        d = env.goal - env.start
        t = np.clip(np.dot([cx, cy] - env.start, d) / np.dot(d, d), 0.0, 1.0)
        assert np.linalg.norm(env.start + t * d - [cx, cy]) < r


def test_entering_keepout_ends_episode_with_penalty():
    env = keepout_env()
    env.reset(seed=0, options={"start": [2.0, 5.0], "start_heading": 0.0, "goal": [8.0, 5.0],
                               "obstacles": NO_OBSTACLES, "keepout": [[4.0, 5.0, 0.5]]})
    for _ in range(40):
        _, r, term, _, info = env.step(STRAIGHT)
        if term:
            break
    assert info["keepout"] and not info["is_success"] and not info["collision"]
    assert r < env.cfg.reward_keepout + 1.0
    assert info["keepout_gap"] < 0


def test_keepout_is_invisible_to_rays_but_in_the_pose_features():
    env = keepout_env()
    opts = {"start": [2.0, 5.0], "start_heading": 0.0, "goal": [8.0, 8.0], "obstacles": NO_OBSTACLES}
    obs_none, _ = env.reset(seed=0, options={**opts, "keepout": np.zeros((0, 3))})
    obs_zone, info = env.reset(seed=0, options={**opts, "keepout": [[4.0, 5.0, 0.5]]})
    n = env.cfg.n_rays
    np.testing.assert_allclose(obs_none[:n], obs_zone[:n], atol=0.2)   # rays only differ by noise
    k0 = n + 2 + 7                                                     # virtual keep-out scan
    np.testing.assert_allclose(obs_zone[k0:k0 + n], [1.5 / 3] + [1.0] * (n - 1), atol=1e-6)
    np.testing.assert_allclose(obs_none[k0:k0 + n], np.ones(n))
    assert info["keepout_gap"] == pytest.approx(1.5)


def test_nearest_zone_features_still_work():
    env = NavEnv("oracle", NavConfig(n_keepout=4, keepout_obs="nearest"))
    obs, _ = env.reset(seed=0, options={"start": [2.0, 5.0], "start_heading": 0.0, "goal": [8.0, 8.0],
                                        "obstacles": NO_OBSTACLES, "keepout": [[4.0, 5.0, 0.5]]})
    assert obs.shape == env.observation_space.shape
    k0 = env.cfg.n_rays + 2 + 7
    np.testing.assert_allclose(obs[k0:k0 + 8], [0.15, 1.0, 0.0, 0.05, 1.0, 1.0, 0.0, 0.0], atol=1e-6)


def test_virtual_keepout_scan_follows_the_estimate():
    """The zone scan is computed from the EKF mean, so a wrong estimate shifts it."""
    env = NavEnv("mean", NavConfig(n_keepout=1))
    obs, _ = env.reset(seed=0, options={"start": [2.0, 5.0], "start_heading": 0.0, "goal": [8.0, 8.0],
                                        "obstacles": NO_OBSTACLES, "keepout": [[4.0, 5.0, 0.5]]})
    env.ekf.x = np.array([1.0, 5.0, 0.0])                              # 1 m behind the truth
    k0 = env.cfg.n_rays + 2 + 7
    assert env._obs()[k0] == pytest.approx(2.5 / 3, abs=1e-6)


def nis_feature_on_circle(scale):
    env = NavEnv("mean_cov_nis", NavConfig(q_scale=scale, r_scale=scale))
    env.reset(seed=1, options={"start": [3.0, 2.5], "start_heading": 0.0, "goal": [8.0, 8.0],
                               "obstacles": NO_OBSTACLES, "dropout_zones": np.zeros((0, 3)),
                               "blackout": None})
    vals = []
    for _ in range(150):
        obs, _, term, _, _ = env.step(np.array([-0.6, 0.3]))
        assert not term
        vals.append(obs[-1])
    return float(np.mean(vals[50:]))


def test_nis_feature_flags_miscalibration():
    """The NIS feature is about 0 for a calibrated filter, positive when overconfident and
    negative when underconfident."""
    assert abs(nis_feature_on_circle(1.0)) < 0.4
    assert nis_feature_on_circle(0.25) > 0.8
    assert nis_feature_on_circle(4.0) < -0.8


# --- gate (experiment 3) ------------------------------------------------------------------

def gate_env(mode="oracle", **kw):
    from src.envs.difficulty import level_config
    return NavEnv(mode, level_config(8, **kw))


def test_gate_blocks_the_straight_line_except_through_the_gap():
    env = gate_env()
    shadows = 0
    for seed in range(40):
        env.reset(seed=seed)
        c, w = env.gap_centre, env.gap_width
        assert 0.5 <= w <= 0.8
        gaps = np.hypot(env.keepout[:, 0] - c[0], env.keepout[:, 1] - c[1]) - env.keepout[:, 2]
        assert gaps.min() == pytest.approx(w / 2)            # the gap is exactly w wide
        # Points along the wall line, outside the gap, are inside the wall (no holes).
        d = (env.goal - env.start) / np.linalg.norm(env.goal - env.start)
        n = np.array([-d[1], d[0]])
        for off in np.linspace(w / 2 + 0.05, w / 2 + 1.9, 30):
            for side in (1, -1):
                q = c + side * n * off
                inside = np.hypot(env.keepout[:, 0] - q[0], env.keepout[:, 1] - q[1]) < env.keepout[:, 2]
                assert inside.any()
        for ox, oy, r in env.obstacles:
            assert np.hypot(ox - c[0], oy - c[1]) > r + env.cfg.gate_obstacle_clearance
        shadows += env.gap_shadowed
    assert 8 <= shadows <= 32                               # about half the episodes


def test_shadow_switches_beacons_off_at_the_gap():
    env = gate_env()
    for seed in range(40):
        env.reset(seed=seed)
        if env.gap_shadowed:
            break
    env.robot.x[:2] = env.gap_centre
    env.blackout = None
    assert not env.beacons_enabled()


def test_gate_observation_uses_32_keepout_rays():
    env = gate_env("mean_cov_nis")
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape == (16 + 2 + 7 + 32 + 4 + 1,)


# --- inflated keep-out scan (mean_infl, mean_infl_nis) ----------------------------------------------

def _infl_env(mode):
    from src.envs.difficulty import level_config
    env = NavEnv(mode, level_config(8))
    env.reset(seed=3)
    return env


def test_infl_modes_have_mean_obs_size():
    from src.envs.difficulty import level_config
    assert NavEnv("mean_infl", level_config(8)).observation_space.shape == \
        NavEnv("mean", level_config(8)).observation_space.shape


def test_inflation_follows_covariance_and_cap():
    env = _infl_env("mean_infl")
    env.ekf.P[:2, :2] = np.diag([0.01, 0.0025])          # sigma = 0.1
    assert env.keepout_inflation() == pytest.approx(0.3)
    env.ekf.P[:2, :2] = np.diag([1.0, 1.0])              # sigma = 1 -> capped
    assert env.keepout_inflation() == pytest.approx(env.cfg.keepout_infl_cap)


def test_nis_inflation_only_when_overconfident():
    env = _infl_env("mean_infl_nis")
    env.ekf.P[:2, :2] = np.diag([0.01, 0.0025])
    env.nis_ema = 8.0
    assert env.keepout_inflation() == pytest.approx(0.6)
    env.nis_ema = 1.0
    assert env.keepout_inflation() == pytest.approx(0.3)


def test_inflated_scan_sees_zones_closer():
    plain, infl = _infl_env("mean"), _infl_env("mean_infl")
    infl.ekf.P[:2, :2] = np.diag([0.04, 0.04])           # inflation 0.6 m
    x = infl.ekf.x.copy()
    d_plain = np.array(plain._keepout_features(x))
    d_infl = np.array(infl._keepout_features(x))
    assert np.all(d_infl <= d_plain + 1e-12) and np.any(d_infl < d_plain)


def test_inside_inflated_zone_reads_zero():
    env = _infl_env("mean_infl")
    cx, cy, r = env.keepout[0]
    env.ekf.P[:2, :2] = np.diag([0.04, 0.04])
    x = np.array([cx + r + 0.1, cy, 0.0])                # outside the zone, inside the inflated one
    assert np.allclose(env._keepout_features(x), 0.0)


# --- plain plus inflated keep-out scan (mean_both, mean_both_nis) -----------------------------------

def test_both_modes_add_one_scan():
    from src.envs.difficulty import level_config
    n_mean = NavEnv("mean", level_config(8)).observation_space.shape[0]
    env = NavEnv("mean_both", level_config(8))
    assert env.observation_space.shape[0] == n_mean + env._n_keepout_rays()


def test_both_scans_are_the_plain_and_the_inflated_scan():
    plain, infl, both = _infl_env("mean"), _infl_env("mean_infl"), _infl_env("mean_both")
    P = np.diag([0.04, 0.04])                             # inflation 0.6 m
    infl.ekf.P[:2, :2] = P
    both.ekf.P[:2, :2] = P
    x = both.ekf.x.copy()
    f = np.array(both._keepout_features(x))
    n = both._n_keepout_rays()
    assert np.allclose(f[:n], plain._keepout_features(x))
    assert np.allclose(f[n:], infl._keepout_features(x))


def test_both_nis_inflates_like_infl_nis():
    a, b = _infl_env("mean_infl_nis"), _infl_env("mean_both_nis")
    for env in (a, b):
        env.ekf.P[:2, :2] = np.diag([0.01, 0.0025])
        env.nis_ema = 8.0
    assert b.keepout_inflation() == pytest.approx(a.keepout_inflation()) == pytest.approx(0.6)


def test_both_obs_matches_space_and_is_finite():
    env = _infl_env("mean_both")
    obs, _ = env.reset(seed=5)
    for _ in range(30):
        obs, *_ = env.step(env.action_space.sample())
    assert obs.shape == env.observation_space.shape and np.all(np.isfinite(obs))
