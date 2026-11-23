"""Difficulty levels from the calibration ladders in docs/experiment_log.md.

Levels 0 to 3: beacon outages only (2026-11-03). Levels 4 to 6: keep-out zones added (2026-11-07).
Levels 7 to 9: gate with a narrow gap, optionally in a beacon shadow (experiment 3, 2026-11-07).
"""

from dataclasses import fields, replace

from src.envs.nav_env import NavConfig
from src.estimation.ekf import NoiseParams

LEVELS: dict[int, dict] = {
    0: dict(blackout_prob=0.5, blackout_steps=(30, 100), n_dropout_zones=1, dropout_radius=(1.5, 2.5), beacon_range=4.0),
    1: dict(blackout_prob=0.7, blackout_steps=(100, 250), n_dropout_zones=2, dropout_radius=(2.0, 3.5), beacon_range=4.0),
    2: dict(blackout_prob=0.8, blackout_steps=(150, 300), n_dropout_zones=2, dropout_radius=(2.5, 4.0), beacon_range=4.0),
    3: dict(blackout_prob=0.8, blackout_steps=(150, 300), n_dropout_zones=2, dropout_radius=(2.5, 4.0), beacon_range=3.5),
}
LEVELS[4] = dict(LEVELS[1], n_keepout=3, keepout_radius=(0.5, 0.8))
LEVELS[5] = dict(LEVELS[1], n_keepout=4, keepout_radius=(0.6, 1.0))
LEVELS[6] = dict(LEVELS[2], n_keepout=4, keepout_radius=(0.6, 1.0))


def level_config(level: int, **overrides) -> NavConfig:
    return replace(NavConfig(), **LEVELS[level], **overrides)


def nav_config_from_dict(d: dict) -> NavConfig:
    """Rebuild a NavConfig saved with dataclasses.asdict (JSON turns tuples into lists)."""
    kw = {}
    for f in fields(NavConfig):
        if f.name not in d:
            continue
        v = d[f.name]
        if f.name == "noise":
            v = NoiseParams(**v)
        elif isinstance(v, list):
            v = tuple(tuple(x) if isinstance(x, list) else x for x in v)
        kw[f.name] = v
    return NavConfig(**kw)


# Experiment 3: gate levels. Fewer outages elsewhere, so the shadow on the gap is what matters.
_GATE = dict(n_keepout=0, gate=True, n_keepout_rays=32, blackout_prob=0.3, blackout_steps=(30, 100),
             n_dropout_zones=1, dropout_radius=(1.5, 2.5), beacon_range=4.0)
LEVELS[7] = dict(_GATE, gate_gap=(0.6, 0.9), reward_step=-0.02)
LEVELS[8] = dict(_GATE, gate_gap=(0.5, 0.8), reward_step=-0.03)
LEVELS[9] = dict(_GATE, gate_gap=(0.4, 0.7), reward_step=-0.05)
