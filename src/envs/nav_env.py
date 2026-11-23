"""Goal-reaching navigation with an EKF in the loop.

The robot drives a unicycle in a square arena with random circular obstacles. A range scanner
(true pose, no localization needed) sees obstacles. Global position comes from an EKF fusing
noisy odometry with range-bearing measurements to fixed beacons, which drop out inside random
zones and during an optional blackout window. Keep-out zones are circles known on the map but
invisible to the scanner: the policy only knows where they are relative to its pose estimate, and
entering one (true pose) ends the episode. Reward, success, collisions and keep-out violations
always use the true pose; what the policy sees depends on `obs_mode`:

    oracle        pose and keep-out features (virtual scan of the zone map) from the true pose
    mean          pose and keep-out features from the EKF mean
    mean_cov      as mean, plus covariance features
    mean_cov_nis  as mean_cov, plus the filter's own consistency signal (running mean of NIS)
    mean_infl     as mean, but the keep-out scan is cast against zones enlarged by k * sigma (sigma =
                  sqrt of the largest eigenvalue of the position covariance): the covariance is shown
                  spatially, the way a costmap would inflate it, and not as separate numbers
    mean_infl_nis as mean_infl, with sigma * sqrt(max(1, NIS_ema / 2)) (NIS-based covariance inflation)
    mean_both     as mean, plus a second keep-out scan cast against the zones enlarged as in mean_infl:
                  the plain map to navigate by, and the covariance shown spatially next to it
    mean_both_nis as mean_both, with the NIS-inflated sigma of mean_infl_nis
    raw           no EKF: odometry, per-beacon measurements, start pose estimate, goal and the
                  keep-out map in world coordinates (meant for a recurrent policy)
"""

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.envs.geometry import in_collision, ray_distances
from src.envs.robot import Robot, measure_beacons, measure_odometry
from src.estimation.ekf import EKF, NoiseParams, nees, wrap_angle

OBS_MODES = ("oracle", "mean", "mean_cov", "mean_cov_nis", "raw", "mean_infl", "mean_infl_nis",
             "mean_both", "mean_both_nis")
INFL_MODES = ("mean_infl", "mean_infl_nis")
BOTH_MODES = ("mean_both", "mean_both_nis")
COV_MODES = ("mean_cov", "mean_cov_nis")


@dataclass
class NavConfig:
    arena_size: float = 10.0
    dt: float = 0.1
    max_steps: int = 400
    v_max: float = 1.0                  # forward speed limit [m/s]; actions map to [0, v_max]
    omega_max: float = 1.5              # yaw rate limit [rad/s]
    robot_radius: float = 0.2
    goal_tol: float = 0.3               # success radius around the goal, on the true pose [m]
    min_start_goal_dist: float = 4.0
    n_obstacles: int = 4
    obstacle_radius: tuple[float, float] = (0.4, 0.8)
    obstacle_clearance: float = 1.0     # min gap between obstacles and start / goal [m]
    n_rays: int = 16
    ray_range: float = 3.0
    ray_noise: float = 0.02
    beacons: tuple[tuple[float, float], ...] = ((1.0, 1.0), (9.0, 1.0), (9.0, 9.0),
                                                (1.0, 9.0), (5.0, 1.0), (5.0, 9.0))
    beacon_range: float = 4.0
    n_dropout_zones: int = 1
    dropout_radius: tuple[float, float] = (1.5, 2.5)
    blackout_prob: float = 0.5          # chance an episode has a beacon blackout window
    blackout_steps: tuple[int, int] = (30, 100)
    # Keep-out zones: on the map, not seen by the scanner; entering one ends the episode.
    n_keepout: int = 0
    keepout_radius: tuple[float, float] = (0.5, 0.8)
    keepout_on_path: bool = True        # place the first zone across the straight start-goal line
    keepout_clearance: float = 0.5      # min gap between a zone edge and start / goal [m]
    # How the policy sees zones: "rays" = virtual scan of the zone map from the pose the variant
    # uses (n_rays rays, ray_range, like a costmap keep-out layer); "nearest" = the n_keepout_obs
    # nearest zones as gap, bearing and radius (failed calibration on 2026-11-07, kept for the record).
    keepout_obs: str = "rays"
    n_keepout_obs: int = 3
    n_keepout_rays: int | None = None   # rays of the virtual keep-out scan; None = n_rays
    # Gate (experiment 3): a keep-out wall across the start-goal line with one narrow gap. Going
    # through the gap is short but needs good localization; going around the wall is long.
    gate: bool = False
    gate_gap: tuple[float, float] = (0.6, 0.9)        # free width for the robot centre [m]
    gate_arm: tuple[float, float] = (2.0, 3.5)        # wall length on each side of the gap [m]
    gate_circle_radius: float = 0.3                   # the wall is a chain of overlapping circles
    gate_shadow_prob: float = 0.5                     # chance of a beacon dropout zone on the gap
    gate_shadow_radius: tuple[float, float] = (2.0, 3.0)
    gate_obstacle_clearance: float = 1.0              # obstacles stay this far from the gap centre
    nis_ema_alpha: float = 0.05         # per beacon update; NIS feature for mean_cov_nis
    # mean_infl / mean_infl_nis: zone radii in the keep-out scan grow by min(k * sigma, cap).
    # k = 3 is the value the classical planner selected on its tuning seeds (2026-11-08).
    keepout_infl_k: float = 3.0
    keepout_infl_cap: float = 1.0
    # Odometry noise is per step and independent, so drift grows like sqrt(time); it has to be
    # this large for a few seconds without beacons to matter (heading std ~0.2 rad after 5 s).
    noise: NoiseParams = field(default_factory=lambda: NoiseParams(sigma_v=0.15, sigma_omega=0.3))
    init_pose_std: tuple[float, float, float] = (0.05, 0.05, 0.02)
    # Filter tuning. scale < 1 = overconfident. If *_scale_range is set, a scale is drawn
    # log-uniformly per episode from it (training-time randomization) and overrides *_scale.
    q_scale: float = 1.0
    r_scale: float = 1.0
    q_scale_range: tuple[float, float] | None = None
    r_scale_range: tuple[float, float] | None = None
    reward_progress: float = 1.0
    reward_step: float = -0.01
    reward_success: float = 10.0
    reward_collision: float = -10.0
    reward_keepout: float = -10.0


class NavEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, obs_mode: str = "mean_cov", config: NavConfig | None = None):
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
        self.obs_mode = obs_mode
        self.cfg = config or NavConfig()
        self.beacons = np.array(self.cfg.beacons, dtype=float)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self._obs_size(),), dtype=np.float32)

    # --- observation ------------------------------------------------------------
    def _obs_size(self) -> int:
        common = self.cfg.n_rays + 2                       # rays + previous action
        k = self.cfg.n_keepout_obs
        if self.obs_mode == "raw":
            return common + 2 + 4 * len(self.beacons) + 4 + 2 + 3 * k
        pose = 4 + 3                                       # x, y, cos, sin + goal dist, cos, sin
        pose += self._n_keepout_rays() if self.cfg.keepout_obs == "rays" else 4 * k
        if self.obs_mode in BOTH_MODES:
            pose += self._n_keepout_rays()                 # the second, inflated scan
        extra = {"mean_cov": 4, "mean_cov_nis": 5}.get(self.obs_mode, 0)
        return common + pose + extra

    def _pose_features(self, x: np.ndarray) -> list[float]:
        L = self.cfg.arena_size
        dx, dy = self.goal - x[:2]
        bearing = wrap_angle(np.arctan2(dy, dx) - x[2])
        return [x[0] / L, x[1] / L, np.cos(x[2]), np.sin(x[2]),
                np.hypot(dx, dy) / L, np.cos(bearing), np.sin(bearing)]

    def _n_keepout_rays(self) -> int:
        return self.cfg.n_keepout_rays or self.cfg.n_rays

    def _keepout_order(self, p: np.ndarray) -> np.ndarray:
        gaps = np.hypot(self.keepout[:, 0] - p[0], self.keepout[:, 1] - p[1]) - self.keepout[:, 2]
        return np.argsort(gaps)[: self.cfg.n_keepout_obs]

    def keepout_inflation(self) -> float:
        """Radius added to every keep-out zone in the scan of the mean_infl modes [m]."""
        sigma = float(np.sqrt(max(np.linalg.eigvalsh(self.ekf.P[:2, :2])[-1], 0.0)))
        if self.obs_mode in ("mean_infl_nis", "mean_both_nis"):
            sigma *= float(np.sqrt(max(1.0, self.nis_ema / 2.0)))
        return min(self.cfg.keepout_infl_k * sigma, self.cfg.keepout_infl_cap)

    def _inflated_scan(self, x: np.ndarray) -> list[float]:
        """Keep-out scan against zones enlarged by keepout_inflation(); all rays 0 inside an enlarged zone."""
        zones = self.keepout.copy()
        if len(zones):
            zones[:, 2] += self.keepout_inflation()
        d = ray_distances(x[:2], x[2], self._n_keepout_rays(), self.cfg.ray_range, self.cfg.arena_size,
                          zones, walls=False)
        if len(zones) and np.any(np.hypot(zones[:, 0] - x[0], zones[:, 1] - x[1]) < zones[:, 2]):
            d = np.zeros_like(d)
        return list(d / self.cfg.ray_range)

    def _keepout_features(self, x: np.ndarray) -> list[float]:
        if self.cfg.keepout_obs == "rays" and self.obs_mode in BOTH_MODES:
            d = ray_distances(x[:2], x[2], self._n_keepout_rays(), self.cfg.ray_range, self.cfg.arena_size,
                              self.keepout, walls=False)
            return list(d / self.cfg.ray_range) + self._inflated_scan(x)
        if self.cfg.keepout_obs == "rays":
            zones = self.keepout
            if self.obs_mode in INFL_MODES and len(zones):
                zones = zones.copy()
                zones[:, 2] += self.keepout_inflation()
            d = ray_distances(x[:2], x[2], self._n_keepout_rays(), self.cfg.ray_range, self.cfg.arena_size,
                              zones, walls=False)
            if self.obs_mode in INFL_MODES and len(zones) and np.any(
                    np.hypot(zones[:, 0] - x[0], zones[:, 1] - x[1]) < zones[:, 2]):
                d = np.zeros_like(d)    # inside an inflated zone: every ray reads 0
            return list(d / self.cfg.ray_range)
        return self._keepout_nearest(x)

    def _keepout_nearest(self, x: np.ndarray) -> list[float]:
        """Nearest zones as seen from pose x: edge gap, bearing (cos, sin) and radius, scaled.
        Missing zones are padded as far away (gap 1, i.e. one arena length)."""
        L, feats = self.cfg.arena_size, []
        for j in self._keepout_order(x[:2]):
            cx, cy, r = self.keepout[j]
            b = wrap_angle(np.arctan2(cy - x[1], cx - x[0]) - x[2])
            feats += [(np.hypot(cx - x[0], cy - x[1]) - r) / L, np.cos(b), np.sin(b), r / L]
        feats += [1.0, 1.0, 0.0, 0.0] * (self.cfg.n_keepout_obs - len(feats) // 4)
        return feats

    def _nis_feature(self) -> float:
        """log of the running NIS mean over its expected value (2 dof per range-bearing update):
        about 0 for a consistent filter, > 0 when overconfident, < 0 when underconfident."""
        return float(np.clip(np.log(self.nis_ema / 2.0), -5.0, 5.0))

    def _cov_features(self) -> list[float]:
        P = self.ekf.P
        sx, sy, st = np.sqrt(np.maximum(np.diag(P), 1e-12))
        return [np.log(sx), np.log(sy), np.log(st), P[0, 1] / (sx * sy)]

    def _obs(self) -> np.ndarray:
        cfg = self.cfg
        rays = ray_distances(self.robot.x[:2], self.robot.x[2], cfg.n_rays, cfg.ray_range,
                             cfg.arena_size, self.obstacles)
        rays = np.clip(rays + self.np_random.normal(0.0, cfg.ray_noise, cfg.n_rays), 0.0, cfg.ray_range)
        feats = list(rays / cfg.ray_range) + list(self.prev_action)
        if self.obs_mode == "oracle":
            feats += self._pose_features(self.robot.x) + self._keepout_features(self.robot.x)
        elif self.obs_mode != "raw":
            feats += self._pose_features(self.ekf.x) + self._keepout_features(self.ekf.x)
            if self.obs_mode in COV_MODES:
                feats += self._cov_features()
            if self.obs_mode == "mean_cov_nis":
                feats.append(self._nis_feature())
        else:  # raw
            L = cfg.arena_size
            feats += [self.last_odom[0] / cfg.v_max, self.last_odom[1] / cfg.omega_max]
            per_beacon = np.zeros((len(self.beacons), 4))
            for i, z in self.last_beacons:
                per_beacon[i] = [1.0, z[0] / cfg.beacon_range, np.cos(z[1]), np.sin(z[1])]
            feats += list(per_beacon.ravel())
            feats += [self.x0_est[0] / L, self.x0_est[1] / L, np.cos(self.x0_est[2]), np.sin(self.x0_est[2])]
            feats += [self.goal[0] / L, self.goal[1] / L]
            for j in range(cfg.n_keepout_obs):     # map order, fixed for the episode
                feats += list(self.keepout[j] / L) if j < len(self.keepout) else [-1.0, -1.0, 0.0]
        return np.asarray(feats, dtype=np.float32)

    # --- episode setup ------------------------------------------------------------
    def _sample_free_point(self, margin: float) -> np.ndarray:
        L = self.cfg.arena_size
        return self.np_random.uniform(margin, L - margin, size=2)

    def _sample_layout(self) -> None:
        cfg = self.cfg
        while True:
            start = self._sample_free_point(1.0)
            goal = self._sample_free_point(1.0)
            if np.linalg.norm(goal - start) >= cfg.min_start_goal_dist:
                break
        # Only gate levels draw extra random numbers here, so other levels keep their episodes.
        gate = self._sample_gate(start, goal) if cfg.gate else None
        obstacles = []
        while len(obstacles) < cfg.n_obstacles:
            r = self.np_random.uniform(*cfg.obstacle_radius)
            c = self._sample_free_point(r + cfg.robot_radius)
            if (np.linalg.norm(c - start) > r + cfg.obstacle_clearance
                    and np.linalg.norm(c - goal) > r + cfg.obstacle_clearance
                    and (gate is None or np.linalg.norm(c - gate[1]) > r + cfg.gate_obstacle_clearance)):
                obstacles.append([c[0], c[1], r])
        self.start = start
        self.goal = goal
        self.obstacles = np.array(obstacles, dtype=float).reshape(-1, 3)
        self.start_heading = self.np_random.uniform(-np.pi, np.pi)
        self.keepout = self._sample_keepout(start, goal)
        self.gap_centre, self.gap_width = None, None
        if gate is not None:
            self.keepout = np.vstack([self.keepout, gate[0]])
            self.gap_centre, self.gap_width = gate[1], gate[2]

    def _sample_gate(self, start: np.ndarray, goal: np.ndarray):
        """Wall of overlapping keep-out circles perpendicular to the start-goal line, 40 to 60% of
        the way, with a gap whose centre is shifted sideways by up to 1 m. Returns (circles, gap
        centre, gap width)."""
        cfg = self.cfg
        d = (goal - start) / np.linalg.norm(goal - start)
        n = np.array([-d[1], d[0]])
        centre = start + self.np_random.uniform(0.4, 0.6) * (goal - start) + n * self.np_random.uniform(-1.0, 1.0)
        width = self.np_random.uniform(*cfg.gate_gap)
        rc, step = cfg.gate_circle_radius, cfg.gate_circle_radius   # spacing = radius: no holes
        circles = []
        for side in (1.0, -1.0):
            arm = self.np_random.uniform(*cfg.gate_arm)
            k = 0
            while k * step <= arm:
                c = centre + side * n * (width / 2 + rc + k * step)
                circles.append([c[0], c[1], rc])
                k += 1
        return np.array(circles), centre, width
    def _sample_keepout(self, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        cfg, zones = self.cfg, []
        while len(zones) < cfg.n_keepout:
            r = self.np_random.uniform(*cfg.keepout_radius)
            if cfg.keepout_on_path and not zones:
                # Across the straight line, so the direct route has to go around it.
                t = self.np_random.uniform(0.35, 0.65)
                d = goal - start
                normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
                c = start + t * d + normal * self.np_random.uniform(-0.5, 0.5) * r
            else:
                c = self._sample_free_point(0.0)
            if (np.linalg.norm(c - start) > r + cfg.keepout_clearance
                    and np.linalg.norm(c - goal) > r + cfg.keepout_clearance):
                zones.append([c[0], c[1], r])
        return np.array(zones, dtype=float).reshape(-1, 3)

    def in_keepout(self) -> bool:
        """Whether the robot's true centre is inside a keep-out zone."""
        p = self.robot.x[:2]
        return bool(np.any(np.hypot(self.keepout[:, 0] - p[0], self.keepout[:, 1] - p[1]) < self.keepout[:, 2]))

    def keepout_gap(self) -> float:
        """True distance from the robot centre to the nearest keep-out edge (inf if none)."""
        if len(self.keepout) == 0:
            return float("inf")
        p = self.robot.x[:2]
        return float(np.min(np.hypot(self.keepout[:, 0] - p[0], self.keepout[:, 1] - p[1]) - self.keepout[:, 2]))

    def _sample_degradation(self) -> None:
        cfg = self.cfg
        zones = [[*self._sample_free_point(0.0), self.np_random.uniform(*cfg.dropout_radius)]
                 for _ in range(cfg.n_dropout_zones)]
        self.dropout_zones = np.array(zones, dtype=float).reshape(-1, 3)
        if self.np_random.uniform() < cfg.blackout_prob:
            length = int(self.np_random.integers(cfg.blackout_steps[0], cfg.blackout_steps[1] + 1))
            begin = int(self.np_random.integers(0, max(cfg.max_steps - length, 1)))
            self.blackout = (begin, begin + length)
        else:
            self.blackout = None
        self.gap_shadowed = False
        if cfg.gate and self.np_random.uniform() < cfg.gate_shadow_prob:
            z = [*self.gap_centre, self.np_random.uniform(*cfg.gate_shadow_radius)]
            self.dropout_zones = np.vstack([self.dropout_zones, z])
            self.gap_shadowed = True

    def _filter_scales(self) -> tuple[float, float]:
        cfg = self.cfg
        def draw(fixed, rng_range):
            if rng_range is None:
                return fixed
            lo, hi = np.log(rng_range[0]), np.log(rng_range[1])
            return float(np.exp(self.np_random.uniform(lo, hi)))
        return draw(cfg.q_scale, cfg.q_scale_range), draw(cfg.r_scale, cfg.r_scale_range)

    def beacons_enabled(self) -> bool:
        """Whether beacon measurements are available at the current true position and step."""
        if self.blackout is not None and self.blackout[0] <= self.steps < self.blackout[1]:
            return False
        p = self.robot.x[:2]
        for cx, cy, r in self.dropout_zones:
            if np.hypot(p[0] - cx, p[1] - cy) < r:
                return False
        return True

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self._sample_layout()
        self._sample_degradation()
        # Test hooks: override parts of the sampled episode.
        for key in ("start", "goal", "start_heading", "obstacles", "dropout_zones", "blackout", "keepout"):
            if key in options:
                setattr(self, key, options[key] if key in ("start_heading", "blackout")
                        else np.asarray(options[key], dtype=float))
        x0 = np.array([*self.start, self.start_heading])
        self.robot = Robot(x0)
        P0 = np.diag(self.cfg.init_pose_std) ** 2
        self.x0_est = x0 + self.np_random.multivariate_normal(np.zeros(3), P0)
        self.x0_est[2] = wrap_angle(self.x0_est[2])
        self.q_scale_ep, self.r_scale_ep = self._filter_scales()
        self.ekf = EKF(self.x0_est, P0, self.cfg.noise, self.q_scale_ep, self.r_scale_ep)
        self.nis_ema = 2.0                  # prior: the expected NIS of a consistent filter
        self.steps = 0
        self.prev_action = np.zeros(2)
        self.last_odom = np.zeros(2)
        self.last_beacons: list[tuple[int, np.ndarray]] = []
        self.prev_dist = float(np.linalg.norm(self.goal - self.robot.x[:2]))
        return self._obs(), self._info(success=False, collision=False, keepout=False)

    def _info(self, success: bool, collision: bool, keepout: bool) -> dict:
        x, xe = self.robot.x, self.ekf.x
        return {"is_success": success, "collision": collision, "keepout": keepout,
                "keepout_gap": self.keepout_gap(), "nis_ema": self.nis_ema,
                "gap_shadowed": self.gap_shadowed,
                "true_pose": x.copy(), "est_pose": xe.copy(),
                "pos_error": float(np.linalg.norm(x[:2] - xe[:2])),
                "nees": nees(x, xe, self.ekf.P), "cov_trace": float(np.trace(self.ekf.P)),
                "beacons_enabled": self.beacons_enabled(), "n_beacons_seen": len(self.last_beacons),
                "q_scale": self.q_scale_ep, "r_scale": self.r_scale_ep}

    def step(self, action):
        cfg = self.cfg
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        u = np.array([(a[0] + 1.0) / 2.0 * cfg.v_max, a[1] * cfg.omega_max])
        self.robot.step(u, cfg.dt)
        self.steps += 1

        self.last_odom = measure_odometry(u, cfg.noise, self.np_random)
        self.ekf.predict(self.last_odom, cfg.dt)
        self.last_beacons = measure_beacons(self.robot.x, self.beacons, cfg.beacon_range, cfg.noise,
                                            self.np_random, enabled=self.beacons_enabled())
        # The EKF runs in every mode, including raw (there only for logging pos_error and NEES).
        for i, z in self.last_beacons:
            nis = self.ekf.update(z, self.beacons[i])
            self.nis_ema += cfg.nis_ema_alpha * (nis - self.nis_ema)

        dist = float(np.linalg.norm(self.goal - self.robot.x[:2]))
        collision = in_collision(self.robot.x[:2], cfg.robot_radius, cfg.arena_size, self.obstacles)
        keepout = self.in_keepout()
        success = (not collision) and (not keepout) and dist <= cfg.goal_tol
        reward = cfg.reward_progress * (self.prev_dist - dist) + cfg.reward_step
        if success:
            reward += cfg.reward_success
        if collision:
            reward += cfg.reward_collision
        if keepout:
            reward += cfg.reward_keepout
        self.prev_dist = dist
        self.prev_action = a
        terminated = success or collision or keepout
        truncated = (not terminated) and self.steps >= cfg.max_steps
        return self._obs(), float(reward), terminated, truncated, self._info(success, collision, keepout)
