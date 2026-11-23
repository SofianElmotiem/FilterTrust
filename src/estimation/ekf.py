"""EKF for a planar unicycle robot: odometry prediction, range-bearing beacon updates.

State x = [px, py, theta]. The filter's assumed noise can be scaled away from the true
noise (q_scale, r_scale) to model a mis-tuned filter: scale < 1 makes it overconfident.
"""

from dataclasses import dataclass

import numpy as np


def wrap_angle(a: float | np.ndarray) -> float | np.ndarray:
    """Wrap an angle (or array of angles) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class NoiseParams:
    """Standard deviations of the sensor noise."""
    sigma_v: float = 0.05        # forward speed from odometry [m/s]
    sigma_omega: float = 0.05    # yaw rate from odometry / gyro [rad/s]
    sigma_range: float = 0.10    # beacon range [m]
    sigma_bearing: float = 0.05  # beacon bearing [rad]


def motion_model(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Propagate state x = [px, py, theta] with control u = [v, omega] for dt seconds (Euler)."""
    px, py, th = x
    v, om = u
    return np.array([px + v * np.cos(th) * dt, py + v * np.sin(th) * dt, wrap_angle(th + om * dt)])


def motion_jacobians(x: np.ndarray, u: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """(F, G): Jacobians of motion_model with respect to the state and the control."""
    th = x[2]
    v = u[0]
    F = np.array([[1.0, 0.0, -v * np.sin(th) * dt],
                  [0.0, 1.0, v * np.cos(th) * dt],
                  [0.0, 0.0, 1.0]])
    G = np.array([[np.cos(th) * dt, 0.0],
                  [np.sin(th) * dt, 0.0],
                  [0.0, dt]])
    return F, G


def range_bearing(x: np.ndarray, beacon: np.ndarray) -> np.ndarray:
    """Expected measurement [range, bearing] of a beacon at (bx, by) from state x."""
    dx, dy = beacon[0] - x[0], beacon[1] - x[1]
    return np.array([np.hypot(dx, dy), wrap_angle(np.arctan2(dy, dx) - x[2])])


def range_bearing_jacobian(x: np.ndarray, beacon: np.ndarray) -> np.ndarray:
    """H: Jacobian of range_bearing with respect to the state."""
    dx, dy = beacon[0] - x[0], beacon[1] - x[1]
    q = dx * dx + dy * dy
    r = np.sqrt(q)
    return np.array([[-dx / r, -dy / r, 0.0],
                     [dy / q, -dx / q, -1.0]])


class EKF:
    """Planar EKF. `noise` is what the filter believes; q_scale and r_scale multiply the assumed
    standard deviations of odometry and beacon noise respectively."""

    def __init__(self, x0: np.ndarray, P0: np.ndarray, noise: NoiseParams,
                 q_scale: float = 1.0, r_scale: float = 1.0):
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.asarray(P0, dtype=float).copy()
        self.M = np.diag([(q_scale * noise.sigma_v) ** 2, (q_scale * noise.sigma_omega) ** 2])
        self.R = np.diag([(r_scale * noise.sigma_range) ** 2, (r_scale * noise.sigma_bearing) ** 2])

    def predict(self, u_meas: np.ndarray, dt: float) -> None:
        """Propagate with the measured control [v, omega]."""
        F, G = motion_jacobians(self.x, u_meas, dt)
        self.x = motion_model(self.x, u_meas, dt)
        self.P = F @ self.P @ F.T + G @ self.M @ G.T
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, z: np.ndarray, beacon: np.ndarray) -> float:
        """Fuse one range-bearing measurement z of `beacon`. Returns the NIS (normalized
        innovation squared), useful for consistency checks."""
        H = range_bearing_jacobian(self.x, beacon)
        y = z - range_bearing(self.x, beacon)
        y[1] = wrap_angle(y[1])
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = wrap_angle(self.x[2])
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T  # Joseph form, stays symmetric PSD
        self.P = 0.5 * (self.P + self.P.T)
        return float(y @ np.linalg.solve(S, y))


def nees(x_true: np.ndarray, x_est: np.ndarray, P: np.ndarray) -> float:
    """Normalized estimation error squared, with the heading error wrapped."""
    e = x_true - x_est
    e[2] = wrap_angle(e[2])
    return float(e @ np.linalg.solve(P, e))
