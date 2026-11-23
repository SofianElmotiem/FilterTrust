"""Evaluate trained runs on a fixed set of episodes at several test-time filter tunings.

Every policy sees exactly the same episodes: episode i is reset with EVAL_SEED_BASE + i, which
is disjoint from all training seeds. Actions are deterministic. Per-episode rows are written so
that statistics can be computed later from raw counts.
"""

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.envs.difficulty import nav_config_from_dict
from src.envs.nav_env import NavEnv

EVAL_SEED_BASE = 10_000_000
CALIB_SEED_BASE = 20_000_000   # difficulty calibration only; never used for reported results
TUNING_SEED_BASE = 40_000_000  # second experiment (unequal filter tunings)
# (q_scale, r_scale): the calibrated filter, then the tunings of the second experiment.
TEST_TUNINGS = ((1.0, 1.0), (4.0, 0.25), (0.25, 4.0), (1.0, 0.25), (0.25, 1.0))
TEST_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)

FIELDS = ["level", "variant", "train_rand", "seed", "test_scale", "episode", "success", "collision",
          "keepout", "min_keepout_gap", "mean_nis_ema", "timeout", "steps", "path_length", "straight_dist", "mean_pos_error", "max_pos_error",
          "frac_two_beacons", "frac_beacons_off", "mean_speed", "mean_nees", "gap_shadowed", "used_gap"]
TUNING_FIELDS = FIELDS + ["q_scale", "r_scale"]


@dataclass
class LoadedPolicy:
    model: PPO | RecurrentPPO
    vecnorm: VecNormalize
    variant: str
    recurrent: bool


def load_run(run_dir: Path) -> tuple[LoadedPolicy, dict]:
    meta = json.loads((run_dir / "config.json").read_text())
    variant = meta["train"]["variant"]
    recurrent = variant == "raw"
    model = (RecurrentPPO if recurrent else PPO).load(run_dir / "model.zip", device="cpu")
    cfg = nav_config_from_dict(meta["env"])
    vecnorm = VecNormalize.load(str(run_dir / "vecnormalize.pkl"), DummyVecEnv([lambda: NavEnv(variant, cfg)]))
    vecnorm.training = False
    return LoadedPolicy(model, vecnorm, variant, recurrent), meta


def run_episode(policy, env: NavEnv, seed: int) -> dict:
    """policy: a LoadedPolicy, or any object with reset(env) and act(obs) (the classical planner)."""
    obs, info = env.reset(seed=seed)
    scripted = not isinstance(policy, LoadedPolicy)
    if scripted:
        policy.reset(env)
    start = info["true_pose"][:2].copy()
    lstm_state, first = None, True
    prev = start
    path, pos_err, two, off, speed, steps = 0.0, [], 0, 0, [], 0
    gap, nis, nees = info["keepout_gap"], [], []
    used_gap = 0
    while True:
        o = None if scripted else policy.vecnorm.normalize_obs(obs)
        if scripted:
            action = policy.act(obs)
        elif policy.recurrent:
            action, lstm_state = policy.model.predict(o, state=lstm_state,
                                                      episode_start=np.array([first]), deterministic=True)
        else:
            action, _ = policy.model.predict(o, deterministic=True)
        first = False
        obs, _, term, trunc, info = env.step(action)
        p = info["true_pose"][:2]
        path += float(np.linalg.norm(p - prev))
        prev = p.copy()
        pos_err.append(info["pos_error"])
        gap = min(gap, info["keepout_gap"])
        nis.append(info["nis_ema"])
        nees.append(info["nees"])
        if env.gap_centre is not None and np.linalg.norm(p - env.gap_centre) < env.gap_width / 2 + 0.05:
            used_gap = 1
        two += info["n_beacons_seen"] >= 2
        off += not info["beacons_enabled"]
        speed.append((np.clip(action[0], -1, 1) + 1) / 2 * env.cfg.v_max)
        steps += 1
        if term or trunc:
            break
    return {"success": int(info["is_success"]), "collision": int(info["collision"]),
            "keepout": int(info["keepout"]), "min_keepout_gap": gap, "mean_nis_ema": float(np.mean(nis)),
            "timeout": int(trunc and not term), "steps": steps, "path_length": path,
            "straight_dist": float(np.linalg.norm(env.goal - start)),
            "mean_pos_error": float(np.mean(pos_err)), "max_pos_error": float(np.max(pos_err)),
            "frac_two_beacons": two / steps, "frac_beacons_off": off / steps,
            "mean_speed": float(np.mean(speed)), "mean_nees": float(np.mean(nees)),
            "gap_shadowed": int(info["gap_shadowed"]), "used_gap": used_gap if env.gap_centre is not None else -1}


def evaluate_run(run_dir: Path, n_episodes: int, scales: tuple[float, ...] = TEST_SCALES,
                 seed_base: int = EVAL_SEED_BASE) -> list[dict]:
    """Rows for every (test scale, episode). The env is rebuilt from the run's saved config (same
    difficulty as training); only the filter scales change, fixed per test, never randomized."""
    policy, meta = load_run(run_dir)
    train_env = nav_config_from_dict(meta["env"])
    rows = []
    for s in scales:
        cfg = replace(train_env, q_scale=s, r_scale=s, q_scale_range=None, r_scale_range=None)
        env = NavEnv(policy.variant, cfg)
        for i in range(n_episodes):
            r = run_episode(policy, env, seed_base + i)
            rows.append({"level": meta["train"]["level"], "variant": policy.variant,
                         "train_rand": int(meta["train"]["filter_randomization"]),
                         "seed": meta["train"]["seed"], "test_scale": s, "episode": i, **r})
    return rows


def evaluate_tunings(run_dir: Path, n_episodes: int, tunings: tuple[tuple[float, float], ...] = TEST_TUNINGS,
                     seed_base: int = TUNING_SEED_BASE) -> list[dict]:
    """Like evaluate_run, for (q_scale, r_scale) pairs that may differ, so the Kalman gain and the
    estimate change too. test_scale is empty in these rows."""
    policy, meta = load_run(run_dir)
    train_env = nav_config_from_dict(meta["env"])
    rows = []
    for q, r in tunings:
        cfg = replace(train_env, q_scale=q, r_scale=r, q_scale_range=None, r_scale_range=None)
        env = NavEnv(policy.variant, cfg)
        for i in range(n_episodes):
            res = run_episode(policy, env, seed_base + i)
            rows.append({"level": meta["train"]["level"], "variant": policy.variant,
                         "train_rand": int(meta["train"]["filter_randomization"]),
                         "seed": meta["train"]["seed"], "test_scale": "", "episode": i,
                         "q_scale": q, "r_scale": r, **res})
    return rows


def write_rows(rows: list[dict], path: Path, fields: list[str] = FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
