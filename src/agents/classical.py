"""Classical non-learning baseline: grid planner on the known map, tracked with the EKF estimate.

The planner knows the map (obstacles, keep-out zones, walls) in world coordinates, like a costmap,
and localizes with the EKF mean only. Every step it computes a safety margin

    classic_mean     m = m0
    classic_cov      m = m0 + k * sigma,  sigma = sqrt of the largest eigenvalue of the position covariance
    classic_cov_nis  as classic_cov, with sigma * sqrt(max(1, NIS_ema / 2)): covariance inflation
                     when the filter's own consistency check says it is overconfident

inflates obstacles (plus the robot radius), walls and keep-out zones by m, and follows the
descent of a shortest-path distance field to the goal over the remaining free cells. Fields are
cached per margin (quantized), so the plan changes only when the margin does. If the estimated
position is not free at margin m, the next smaller cached margin is used, down to 0.

A reactive layer on the true-pose range scan (the same scan the policies see) stops and turns
when an obstacle is close in front. No learning; the controller is deterministic.
"""

from dataclasses import dataclass

import numpy as np

from src.estimation.ekf import wrap_angle

CLASSIC_VARIANTS = ("classic_mean", "classic_cov", "classic_cov_nis")
_STEPS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
          (-1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (1, 1, 2 ** 0.5)]


@dataclass
class ClassicConfig:
    variant: str = "classic_cov"
    m0: float = 0.1             # base margin [m]
    k: float = 2.0              # sigma multiplier (ignored by classic_mean)
    m_max: float = 0.45         # margin cap, keeps start and goal free
    m_quant: float = 0.025      # margin buckets for caching fields
    res: float = 0.05           # grid resolution [m]
    lookahead: float = 0.25     # radius of the descent probe [m]
    k_omega: float = 2.5        # heading gain
    stop_dist: float = 0.15     # reactive layer: front clearance beyond the robot radius [m]
    hold_dist: float = 0.1      # stop when the estimate is this close to the goal [m]


def distance_field(free: np.ndarray, goal_ij: tuple[int, int], res: float) -> np.ndarray:
    """Shortest 8-connected path length [m] from every free cell to the goal cell (inf if
    unreachable). Vectorized Bellman relaxation until no value changes."""
    V = np.full(free.shape, np.inf)
    V[goal_ij] = 0.0
    n = free.shape[0]
    for _ in range(4 * n):
        old = V
        P = np.pad(V, 1, constant_values=np.inf)
        best = V.copy()
        for di, dj, c in _STEPS:
            best = np.minimum(best, P[1 + di:n + 1 + di, 1 + dj:free.shape[1] + 1 + dj] + c * res)
        V = np.where(free, best, np.inf)
        V[goal_ij] = 0.0
        if np.array_equal(V, old):
            break
    return V


class ClassicalPlanner:
    def __init__(self, cfg: ClassicConfig):
        if cfg.variant not in CLASSIC_VARIANTS:
            raise ValueError(f"variant must be one of {CLASSIC_VARIANTS}")
        self.cfg = cfg
        self.variant = cfg.variant

    # --- per episode -----------------------------------------------------------
    def reset(self, env) -> None:
        c, ec = self.cfg, env.cfg
        self.env = env
        n = int(round(ec.arena_size / c.res))
        g = (np.arange(n) + 0.5) * c.res
        X, Y = np.meshgrid(g, g, indexing="ij")
        # Clearance of each cell centre: to obstacle edges minus the robot radius, to walls minus
        # the robot radius, and to keep-out edges (keep-out applies to the robot centre).
        clr = np.minimum.reduce([X, Y, ec.arena_size - X, ec.arena_size - Y]) - ec.robot_radius
        for cx, cy, r in env.obstacles:
            clr = np.minimum(clr, np.hypot(X - cx, Y - cy) - r - ec.robot_radius)
        for cx, cy, r in env.keepout:
            clr = np.minimum(clr, np.hypot(X - cx, Y - cy) - r)
        self.clearance = clr
        self.n = n
        self.goal_ij = self._cell(env.goal)
        self.fields: dict[int, np.ndarray] = {}

    def _cell(self, p: np.ndarray) -> tuple[int, int]:
        i = int(np.clip(p[0] // self.cfg.res, 0, self.n - 1))
        j = int(np.clip(p[1] // self.cfg.res, 0, self.n - 1))
        return i, j

    def _field(self, bucket: int) -> np.ndarray:
        if bucket not in self.fields:
            free = self.clearance >= bucket * self.cfg.m_quant
            free[self.goal_ij] = True
            self.fields[bucket] = distance_field(free, self.goal_ij, self.cfg.res)
        return self.fields[bucket]

    # --- margin ----------------------------------------------------------------
    def margin(self) -> float:
        c, env = self.cfg, self.env
        if self.variant == "classic_mean":
            return min(c.m0, c.m_max)
        sigma = float(np.sqrt(max(np.linalg.eigvalsh(env.ekf.P[:2, :2])[-1], 0.0)))
        if self.variant == "classic_cov_nis":
            sigma *= float(np.sqrt(max(1.0, env.nis_ema / 2.0)))
        return min(c.m0 + c.k * sigma, c.m_max)

    # --- control ---------------------------------------------------------------
    def act(self, obs: np.ndarray) -> np.ndarray:
        c, env, ec = self.cfg, self.env, self.env.cfg
        x = env.ekf.x
        p, th = x[:2], x[2]
        target = None
        if np.linalg.norm(env.goal - p) < 2 * c.lookahead:
            target = env.goal
        else:
            bucket = int(np.floor(self.margin() / c.m_quant + 1e-9))
            angles = np.arange(16) * (2 * np.pi / 16)
            probes = p + c.lookahead * np.stack([np.cos(angles), np.sin(angles)], axis=1)
            for b in range(bucket, -1, -1):
                V = self._field(b)
                if not np.isfinite(V[self._cell(p)]) and b > 0:
                    continue                      # estimate not free at this margin: relax it
                vals = np.array([V[self._cell(q)] for q in probes])
                if np.isfinite(vals).any():
                    target = probes[int(np.argmin(vals))]
                    break
            if target is None:
                target = env.goal
        if np.linalg.norm(env.goal - p) < c.hold_dist:
            # The estimate says we are there; nothing tells the planner otherwise. Hold still
            # (spinning would be the alternative) until a beacon fix moves the estimate.
            return np.array([-1.0, 0.0], dtype=np.float32)
        err = wrap_angle(np.arctan2(target[1] - p[1], target[0] - p[0]) - th)
        omega = np.clip(c.k_omega * err, -ec.omega_max, ec.omega_max)
        v = ec.v_max * max(0.0, np.cos(err)) ** 2
        # Reactive layer on the true-pose scan: rays are the first n_rays obs entries (scaled).
        rays = np.asarray(obs[: ec.n_rays], dtype=float) * ec.ray_range
        ang = wrap_angle(np.arange(ec.n_rays) * (2 * np.pi / ec.n_rays))
        front = np.abs(ang) <= np.pi / 3
        if rays[front].min() < ec.robot_radius + c.stop_dist:
            v = 0.0
            left = rays[(ang > 0) & (ang <= np.pi / 2)].min()
            right = rays[(ang < 0) & (ang >= -np.pi / 2)].min()
            omega = ec.omega_max if left > right else -ec.omega_max
        return np.array([2.0 * v / ec.v_max - 1.0, omega / ec.omega_max], dtype=np.float32)
