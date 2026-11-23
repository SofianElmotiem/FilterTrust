"""True robot motion and noisy sensors (odometry and range-bearing beacons)."""

import numpy as np

from src.estimation.ekf import NoiseParams, motion_model, range_bearing


class Robot:
    """Unicycle with perfect actuation; only the sensors are noisy."""

    def __init__(self, x0: np.ndarray):
        self.x = np.asarray(x0, dtype=float).copy()

    def step(self, u: np.ndarray, dt: float) -> None:
        self.x = motion_model(self.x, u, dt)


def measure_odometry(u: np.ndarray, noise: NoiseParams, rng: np.random.Generator) -> np.ndarray:
    """Measured [v, omega] = true control plus Gaussian noise."""
    return u + rng.normal(0.0, [noise.sigma_v, noise.sigma_omega])


def measure_beacons(x: np.ndarray, beacons: np.ndarray, max_range: float, noise: NoiseParams,
                    rng: np.random.Generator, enabled: bool = True) -> list[tuple[int, np.ndarray]]:
    """Noisy [range, bearing] for every beacon within max_range. Returns [] when disabled
    (a dropout). Noise is drawn for every beacon in a fixed order so the random stream does not
    depend on which beacons happen to be visible."""
    out = []
    for i, b in enumerate(beacons):
        n = rng.normal(0.0, [noise.sigma_range, noise.sigma_bearing])
        z = range_bearing(x, b)
        if enabled and z[0] <= max_range:
            out.append((i, z + n))
    return out
