import numpy as np
import pytest

from src.envs.robot import Robot, measure_beacons, measure_odometry
from src.estimation.ekf import (EKF, NoiseParams, motion_jacobians, motion_model, nees,
                                range_bearing, range_bearing_jacobian, wrap_angle)

NOISE = NoiseParams()
BEACONS = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])


def numerical_jacobian(f, x, eps=1e-6):
    fx = f(x)
    J = np.zeros((len(fx), len(x)))
    for i in range(len(x)):
        dx = np.zeros(len(x))
        dx[i] = eps
        diff = f(x + dx) - f(x - dx)
        if len(fx) == 2:          # range-bearing: wrap the bearing difference
            diff[1] = wrap_angle(diff[1])
        else:                     # motion: wrap the heading difference
            diff[2] = wrap_angle(diff[2])
        J[:, i] = diff / (2 * eps)
    return J


def test_wrap_angle():
    assert wrap_angle(np.pi + 0.1) == pytest.approx(-np.pi + 0.1)
    assert wrap_angle(-np.pi - 0.1) == pytest.approx(np.pi - 0.1)
    assert wrap_angle(0.3) == pytest.approx(0.3)


@pytest.mark.parametrize("x", [np.array([1.0, 2.0, 0.3]), np.array([-3.0, 0.5, 3.0])])
def test_motion_jacobians_match_finite_differences(x):
    u, dt = np.array([0.8, -0.4]), 0.1
    F, G = motion_jacobians(x, u, dt)
    np.testing.assert_allclose(F, numerical_jacobian(lambda s: motion_model(s, u, dt), x), atol=1e-6)
    np.testing.assert_allclose(G, numerical_jacobian(lambda c: motion_model(x, c, dt), u), atol=1e-6)


@pytest.mark.parametrize("x", [np.array([2.0, 3.0, 0.5]), np.array([8.0, 1.0, -2.9])])
def test_measurement_jacobian_matches_finite_differences(x):
    b = BEACONS[2]
    H = range_bearing_jacobian(x, b)
    np.testing.assert_allclose(H, numerical_jacobian(lambda s: range_bearing(s, b), x), atol=1e-6)


def test_predict_without_noise_follows_true_motion_and_grows_covariance():
    x0 = np.array([1.0, 1.0, 0.2])
    ekf = EKF(x0, np.eye(3) * 1e-4, NOISE)
    robot = Robot(x0)
    u = np.array([0.5, 0.1])
    trace0 = np.trace(ekf.P)
    for _ in range(50):
        ekf.predict(u, 0.1)
        robot.step(u, 0.1)
    np.testing.assert_allclose(ekf.x, robot.x, atol=1e-12)
    assert np.trace(ekf.P) > trace0
    assert np.all(np.linalg.eigvalsh(ekf.P) > 0)


def test_update_shrinks_covariance_and_moves_toward_measurement():
    x_true = np.array([5.0, 5.0, 0.0])
    ekf = EKF(x_true + np.array([0.5, -0.4, 0.0]), np.eye(3) * 0.5, NOISE)
    err_before = np.linalg.norm(ekf.x[:2] - x_true[:2])
    trace_before = np.trace(ekf.P)
    for b in BEACONS:
        ekf.update(range_bearing(x_true, b), b)
    assert np.trace(ekf.P) < trace_before
    assert np.linalg.norm(ekf.x[:2] - x_true[:2]) < err_before
    assert np.all(np.linalg.eigvalsh(ekf.P) > 0)


def test_bearing_innovation_is_wrapped():
    # Robot heading so that the beacon's bearing sits right at +-pi.
    x = np.array([5.0, 0.0, 0.0])
    b = BEACONS[0]                      # directly behind: bearing = pi
    ekf = EKF(x, np.eye(3) * 0.01, NOISE)
    z = np.array([5.0, -np.pi + 1e-3])  # same direction, other side of the wrap
    ekf.update(z, b)
    assert abs(ekf.x[2]) < 0.01         # no spurious 2*pi heading jump


def run_nees(q_scale: float, r_scale: float, n_runs: int = 100, n_steps: int = 150) -> np.ndarray:
    """Average NEES over runs at each step for a circling robot seeing beacons within 6 m."""
    dt = 0.1
    u = np.array([0.6, 0.15])
    anees = np.zeros(n_steps)
    for run in range(n_runs):
        rng = np.random.default_rng(1000 + run)
        x0 = np.array([5.0, 3.0, 0.0])
        P0 = np.diag([0.05, 0.05, 0.01]) ** 2
        robot = Robot(x0)
        ekf = EKF(x0 + rng.multivariate_normal(np.zeros(3), P0), P0, NOISE, q_scale, r_scale)
        for k in range(n_steps):
            robot.step(u, dt)
            ekf.predict(measure_odometry(u, NOISE, rng), dt)
            for i, z in measure_beacons(robot.x, BEACONS, 6.0, NOISE, rng):
                ekf.update(z, BEACONS[i])
            anees[k] += nees(robot.x, ekf.x, ekf.P)
    return anees / n_runs


def test_calibrated_filter_is_consistent():
    """Bar-Shalom check: with N runs, N * ANEES ~ chi2(3N). Two-sided 95% bounds from the normal
    approximation; at least 90% of steps should fall inside them."""
    n_runs = 100
    anees = run_nees(1.0, 1.0, n_runs=n_runs)
    half = 1.96 * np.sqrt(2 * 3 * n_runs) / n_runs
    inside = np.mean((anees > 3 - half) & (anees < 3 + half))
    assert inside >= 0.90, f"only {inside:.2f} of steps inside the 95% NEES band, mean {anees.mean():.2f}"


def test_overconfident_filter_is_detected():
    """Shrinking the filter's assumed noise by 4x must show up as NEES far above 3."""
    anees = run_nees(0.25, 0.25, n_runs=30)
    assert anees[50:].mean() > 6.0
