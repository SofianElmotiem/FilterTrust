"""Train one policy variant with one seed.

Variants: oracle, mean, mean_cov, mean_cov_nis use PPO with an MLP; raw uses RecurrentPPO with an LSTM,
since raw measurements need memory to be useful. All share the same PPO hyperparameters,
network width and step budget, so differences come from the observation, not the tuning.
"""

import json
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.envs.difficulty import level_config
from src.envs.nav_env import OBS_MODES, NavConfig, NavEnv

# Training env seeds are seed * TRAIN_SEED_STRIDE + env index; evaluation uses a disjoint range.
TRAIN_SEED_STRIDE = 1000


@dataclass
class TrainConfig:
    variant: str = "mean_cov"               # one of OBS_MODES
    seed: int = 0
    total_steps: int = 500_000
    level: int = 0                          # difficulty level, see src/envs/difficulty.py
    n_envs: int = 8
    filter_randomization: bool = False      # draw q/r scales per episode (H4)
    scale_range: tuple[float, float] = (0.25, 4.0)
    env_overrides: dict = field(default_factory=dict)   # NavConfig fields set on top of the level (pilot, 2026-11-17)
    # Curriculum (2026-11-23): after phase2_at steps, phase2_overrides are applied on top of env_overrides in every
    # training env, from the next step on. 0 = no second phase. Evaluation uses the final (phase 2) settings.
    phase2_at: int = 0
    phase2_overrides: dict = field(default_factory=dict)
    # PPO, shared by all variants
    learning_rate: float = 3e-4
    n_steps: int = 256                      # per env, so 2048 per rollout with 8 envs
    batch_size: int = 256
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    net_arch: list[int] = field(default_factory=lambda: [64, 64])
    lstm_hidden_size: int = 64              # raw variant only
    torch_threads: int = 1


def run_name(cfg: TrainConfig) -> str:
    return f"level{cfg.level}/{cfg.variant}{'_rand' if cfg.filter_randomization else ''}/seed{cfg.seed}"


def env_config(cfg: TrainConfig, final: bool = True) -> NavConfig:
    """The run's environment settings; final=False gives the first-phase settings of a curriculum."""
    over = {**cfg.env_overrides, **(cfg.phase2_overrides if final and cfg.phase2_at > 0 else {})}
    if cfg.filter_randomization:
        return level_config(cfg.level, q_scale_range=cfg.scale_range, r_scale_range=cfg.scale_range, **over)
    return level_config(cfg.level, **over)


class PhaseSwitch(BaseCallback):
    """Applies the phase-2 overrides to every training env once num_timesteps reaches the switch point."""

    def __init__(self, at: int, overrides: dict):
        super().__init__()
        self.at, self.overrides, self.switched_at = at, overrides, None

    def _on_step(self) -> bool:
        if self.switched_at is None and self.num_timesteps >= self.at:
            for e in self.training_env.venv.envs:
                base = e.unwrapped
                base.cfg = replace(base.cfg, **self.overrides)
            self.switched_at = self.num_timesteps
        return True


def make_vec_env(cfg: TrainConfig) -> VecNormalize:
    def factory(i: int):
        def _make():
            env = Monitor(NavEnv(cfg.variant, env_config(cfg, final=False)), info_keywords=("is_success", "collision", "keepout"))
            env.reset(seed=cfg.seed * TRAIN_SEED_STRIDE + i)
            return env
        return _make
    venv = DummyVecEnv([factory(i) for i in range(cfg.n_envs)])
    venv.seed(cfg.seed * TRAIN_SEED_STRIDE)
    return VecNormalize(venv, norm_obs=True, norm_reward=False)


def make_model(cfg: TrainConfig, venv: VecNormalize):
    common = dict(learning_rate=cfg.learning_rate, n_steps=cfg.n_steps, batch_size=cfg.batch_size,
                  n_epochs=cfg.n_epochs, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
                  clip_range=cfg.clip_range, ent_coef=cfg.ent_coef, seed=cfg.seed, verbose=0,
                  device="cpu")
    arch = dict(pi=cfg.net_arch, vf=cfg.net_arch)
    if cfg.variant == "raw":
        return RecurrentPPO("MlpLstmPolicy", venv, policy_kwargs=dict(
            net_arch=arch, lstm_hidden_size=cfg.lstm_hidden_size), **common)
    return PPO("MlpPolicy", venv, policy_kwargs=dict(net_arch=arch), **common)


def train(cfg: TrainConfig, out_root: Path) -> Path:
    """Train and save model.zip, vecnormalize.pkl, config.json and progress.csv under
    out_root / run_name(cfg). Returns the run directory."""
    if cfg.variant not in OBS_MODES:
        raise ValueError(f"unknown variant {cfg.variant!r}")
    torch.set_num_threads(cfg.torch_threads)
    out = out_root / run_name(cfg)
    out.mkdir(parents=True, exist_ok=True)

    venv = make_vec_env(cfg)
    model = make_model(cfg, venv)
    model.set_logger(configure(str(out), ["csv"]))
    t0 = time.perf_counter()
    switch = PhaseSwitch(cfg.phase2_at, cfg.phase2_overrides) if cfg.phase2_at > 0 else None
    model.learn(total_timesteps=cfg.total_steps, callback=switch)
    wall = time.perf_counter() - t0
    if switch is not None and switch.switched_at is None:
        raise RuntimeError(f"phase 2 never started: phase2_at {cfg.phase2_at} >= steps run")

    model.save(out / "model.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    meta = {"train": asdict(cfg), "env": asdict(env_config(cfg)), "wall_clock_s": wall,
            "steps_per_s": cfg.total_steps / wall,
            "phase2_switched_at": None if switch is None else switch.switched_at, "torch": torch.__version__, "numpy": np.__version__}
    (out / "config.json").write_text(json.dumps(meta, indent=2, default=list))
    venv.close()
    return out
