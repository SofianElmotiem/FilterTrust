"""End-to-end smoke test: every variant trains a few steps, saves, loads and evaluates."""

import csv

import pytest

from src.agents.train import TrainConfig, train
from src.envs.nav_env import OBS_MODES
from src.eval.evaluate import FIELDS, TUNING_FIELDS, evaluate_run, evaluate_tunings, write_rows


@pytest.mark.parametrize("variant", OBS_MODES)
def test_train_save_load_evaluate(tmp_path, variant):
    cfg = TrainConfig(variant=variant, seed=0, total_steps=512, n_envs=2, n_steps=128, batch_size=64, n_epochs=1)
    run = train(cfg, tmp_path)
    for f in ("model.zip", "vecnormalize.pkl", "config.json", "progress.csv"):
        assert (run / f).exists()
    rows = evaluate_run(run, n_episodes=2, scales=(0.25, 1.0))
    assert len(rows) == 4
    write_rows(rows, run / "eval.csv")
    with (run / "eval.csv").open() as f:
        assert list(csv.DictReader(f).fieldnames) == FIELDS


def test_evaluation_episodes_are_identical_across_policies(tmp_path):
    """Same eval seeds must give the same layouts for every policy (paired comparison)."""
    runs = [train(TrainConfig(variant=v, seed=0, total_steps=256, n_envs=2, n_steps=128, batch_size=64,
                              n_epochs=1), tmp_path) for v in ("oracle", "mean")]
    a, b = (evaluate_run(r, n_episodes=3, scales=(1.0,)) for r in runs)
    assert [r["straight_dist"] for r in a] == [r["straight_dist"] for r in b]


def test_nav_config_roundtrips_through_json(tmp_path):
    import json
    from dataclasses import asdict
    from src.envs.difficulty import LEVELS, level_config, nav_config_from_dict
    for lvl in LEVELS:
        cfg = level_config(lvl, q_scale_range=(0.25, 4.0))
        assert nav_config_from_dict(json.loads(json.dumps(asdict(cfg)))) == cfg


def test_evaluation_uses_the_training_difficulty(tmp_path):
    from src.eval.evaluate import load_run
    run = train(TrainConfig(variant="mean", seed=0, total_steps=256, level=3, n_envs=2, n_steps=128,
                            batch_size=64, n_epochs=1), tmp_path)
    rows = evaluate_run(run, n_episodes=1, scales=(1.0,))
    assert rows[0]["level"] == 3
    _, meta = load_run(run)
    assert meta["env"]["beacon_range"] == 3.5


def test_evaluate_tunings_writes_each_pair(tmp_path):
    run = train(TrainConfig(variant="mean", seed=0, total_steps=256, n_envs=2, n_steps=128, batch_size=64,
                            n_epochs=1), tmp_path)
    rows = evaluate_tunings(run, n_episodes=2, tunings=((1.0, 1.0), (4.0, 0.25)))
    assert len(rows) == 4 and {r["q_scale"] for r in rows} == {1.0, 4.0}
    write_rows(rows, run / "eval_tunings.csv", TUNING_FIELDS)
    with (run / "eval_tunings.csv").open() as f:
        assert list(csv.DictReader(f).fieldnames) == TUNING_FIELDS


def test_env_overrides_reach_training_and_evaluation(tmp_path):
    """Pilot of 2026-11-17: overridden settings are saved with the run and used when it is evaluated."""
    from src.eval.evaluate import load_run
    over = {"reward_keepout": -50.0, "max_steps": 800, "gate_shadow_prob": 0.9}
    run = train(TrainConfig(variant="mean", seed=0, total_steps=256, level=8, n_envs=2, n_steps=128,
                            batch_size=64, n_epochs=1, env_overrides=over), tmp_path)
    _, meta = load_run(run)
    for k, v in over.items():
        assert meta["env"][k] == v
    assert meta["env"]["gate_gap"] == [0.5, 0.8]          # the rest of level 8 is kept
    rows = evaluate_run(run, n_episodes=1, scales=(1.0,))
    assert rows[0]["level"] == 8


def test_no_overrides_leaves_the_level_unchanged():
    from src.agents.train import env_config
    from src.envs.difficulty import level_config
    assert env_config(TrainConfig(level=8)) == level_config(8)


def test_parse_overrides_types_and_errors():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("train_script", Path(__file__).parents[1] / "scripts/train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    got = mod.parse_overrides(["reward_keepout=-50", "max_steps=800", "gate_shadow_prob=0.9"])
    assert got == {"reward_keepout": -50.0, "max_steps": 800, "gate_shadow_prob": 0.9}
    assert isinstance(got["max_steps"], int)
    with pytest.raises(SystemExit):
        mod.parse_overrides(["no_such_field=1"])


def test_curriculum_switches_settings_mid_training(tmp_path):
    """Curriculum of 2026-11-23: phase 1 trains with env_overrides, phase 2 adds phase2_overrides; the saved
    settings (used by evaluation) are the final ones."""
    from src.agents.train import env_config
    from src.eval.evaluate import load_run
    cfg = TrainConfig(variant="mean", seed=0, total_steps=512, level=8, n_envs=2, n_steps=128, batch_size=64,
                      n_epochs=1, env_overrides={"reward_keepout": -10.0, "gate_shadow_prob": 0.9},
                      phase2_at=256, phase2_overrides={"reward_keepout": -50.0})
    assert env_config(cfg, final=False).reward_keepout == -10.0
    assert env_config(cfg).reward_keepout == -50.0 and env_config(cfg).gate_shadow_prob == 0.9
    run = train(cfg, tmp_path)
    _, meta = load_run(run)
    assert meta["env"]["reward_keepout"] == -50.0
    assert 256 <= meta["phase2_switched_at"] < 512


def test_phase_switch_changes_every_training_env():
    from src.agents.train import PhaseSwitch, make_model, make_vec_env
    cfg = TrainConfig(variant="mean", seed=0, level=8, n_envs=2, n_steps=128, batch_size=64, n_epochs=1,
                      env_overrides={"reward_keepout": -10.0})
    venv = make_vec_env(cfg)
    model = make_model(cfg, venv)
    cb = PhaseSwitch(1, {"reward_keepout": -50.0})
    cb.init_callback(model)
    model.num_timesteps = 1          # on_step reads the step count from the model
    cb.on_step()
    assert [e.unwrapped.cfg.reward_keepout for e in venv.venv.envs] == [-50.0, -50.0]
    assert [e.unwrapped.cfg.gate_shadow_prob for e in venv.venv.envs] == [0.5, 0.5]
