"""Train one variant and seed.

    env -u PYTHONPATH .venv/bin/python scripts/train.py --variant mean_cov --seed 0 --steps 500000
    env -u PYTHONPATH .venv/bin/python scripts/train.py --variant raw --seed 0 --rand   # filter randomization
    ... --level 8 --set reward_keepout=-50 --set max_steps=800      # override environment settings
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.agents.train import TrainConfig, train  # noqa: E402
from src.envs.nav_env import OBS_MODES, NavConfig  # noqa: E402


def parse_overrides(items: list[str]) -> dict:
    """'name=value' pairs for NavConfig fields; the value takes the type of the field's default."""
    defaults = NavConfig()
    out = {}
    for item in items:
        name, _, value = item.partition("=")
        if not hasattr(defaults, name) or not value:
            raise SystemExit(f"--set {item!r}: not a NavConfig field or no value")
        kind = type(getattr(defaults, name))
        if kind not in (int, float, bool):
            raise SystemExit(f"--set {item!r}: only int, float and bool fields can be set")
        out[name] = (value.lower() in ("1", "true")) if kind is bool else kind(value)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=OBS_MODES, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--rand", action="store_true", help="randomize filter q/r scales per episode")
    p.add_argument("--level", type=int, default=0, help="difficulty level (src/envs/difficulty.py)")
    p.add_argument("--out", default=str(ROOT / "results" / "runs"))
    p.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                   help="override a NavConfig field of the level, e.g. reward_keepout=-50 (repeatable)")
    a = p.parse_args()
    out = train(TrainConfig(variant=a.variant, seed=a.seed, total_steps=a.steps, level=a.level,
                            filter_randomization=a.rand, env_overrides=parse_overrides(a.set)),
                Path(a.out))
    print(out)
