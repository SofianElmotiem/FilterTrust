"""Ray casting and collision checks in a square arena with circular obstacles."""

import numpy as np


def ray_distances(pos: np.ndarray, heading: float, n_rays: int, max_range: float,
                  arena_size: float, obstacles: np.ndarray, walls: bool = True) -> np.ndarray:
    """Distance along each of n_rays evenly spaced rays (the first along `heading`) to the nearest
    wall or obstacle, capped at max_range. obstacles: (k, 3) array of [cx, cy, radius].
    walls=False ignores the arena walls (used for the virtual keep-out scan)."""
    angles = heading + np.arange(n_rays) * (2.0 * np.pi / n_rays)
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)          # (n, 2) unit directions
    out = np.full(n_rays, max_range)

    # Walls of [0, L] x [0, L]: distance to the wall the ray points at, per axis.
    with np.errstate(divide="ignore", invalid="ignore"):
        for axis in range(2 if walls else 0):
            t = np.where(d[:, axis] > 0, (arena_size - pos[axis]) / d[:, axis],
                         np.where(d[:, axis] < 0, -pos[axis] / d[:, axis], np.inf))
            out = np.minimum(out, t)

    # Circles: solve |pos + t d - c| = r for the smallest t >= 0.
    for cx, cy, r in obstacles:
        oc = pos - np.array([cx, cy])
        b = d @ oc
        c = oc @ oc - r * r
        disc = b * b - c
        hit = disc >= 0
        t = -b - np.sqrt(np.where(hit, disc, 0.0))
        out = np.where(hit & (t >= 0), np.minimum(out, t), out)
    return np.maximum(out, 0.0)


def in_collision(pos: np.ndarray, robot_radius: float, arena_size: float, obstacles: np.ndarray) -> bool:
    """True if a disc of robot_radius at pos overlaps a wall or an obstacle."""
    if np.any(pos < robot_radius) or np.any(pos > arena_size - robot_radius):
        return True
    if len(obstacles) == 0:
        return False
    gaps = np.hypot(obstacles[:, 0] - pos[0], obstacles[:, 1] - pos[1]) - obstacles[:, 2]
    return bool(np.any(gaps < robot_radius))
