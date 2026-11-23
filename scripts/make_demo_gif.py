"""Animated demo for the README: one gate episode driven by the fixed-margin planner and by the covariance
planner side by side, with the true robot, the filter's estimate and its 95% uncertainty ellipse.

    env -u PYTHONPATH .venv/bin/python scripts/make_demo_gif.py --out docs/media/demo_gate.gif

The episode is the one of the report's scene figure (scripts/make_figures.py, pick_episode): the first
calibration episode at level 8 with the gap in shadow in which the fixed-margin planner enters a keep-out
zone and the covariance planner succeeds. Needs results/classical (data/results.tar.xz).
"""

import argparse
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from make_figures import C, INK, INK2, pick_episode  # noqa: E402
from src.agents.classical import ClassicConfig, ClassicalPlanner  # noqa: E402
from src.envs.difficulty import level_config  # noqa: E402
from src.envs.nav_env import NavEnv  # noqa: E402
from src.eval.evaluate import CALIB_SEED_BASE  # noqa: E402

TITLES = {"classic_mean": "Fixed safety margin", "classic_cov": "Margin widened by the covariance"}


def run(level, seed, variant, params):
    env = NavEnv("mean", level_config(level))
    pl = ClassicalPlanner(ClassicConfig(variant=variant, **params))
    obs, info = env.reset(seed=seed)
    pl.reset(env)
    frames = []
    while True:
        frames.append((env.robot.x[:2].copy(), env.ekf.x[:2].copy(), env.ekf.P[:2, :2].copy()))
        obs, _, term, trunc, info = env.step(pl.act(obs))
        if term or trunc:
            frames.append((env.robot.x[:2].copy(), env.ekf.x[:2].copy(), env.ekf.P[:2, :2].copy()))
            break
    outcome = "reaches the goal" if info["is_success"] else "enters a keep-out zone" if info["keepout"] else \
        "collision" if info["collision"] else "timeout"
    return env, frames, outcome


def ellipse(mean, P, color):
    w, v = np.linalg.eigh(P)
    w = np.maximum(w, 1e-9)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    k = np.sqrt(5.991)                                  # 95% for 2 dof
    return Ellipse(mean, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, fc=color, ec=color,
                   alpha=0.18, lw=0.8)


def draw_static(ax, env):
    for cx, cy, r in env.dropout_zones:
        ax.add_patch(Circle((cx, cy), r, fc="#f1f0ec", ec=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0))
    for cx, cy, r in env.obstacles:
        ax.add_patch(Circle((cx, cy), r, fc="#8a8984", ec="none", zorder=1))
    for cx, cy, r in env.keepout:
        ax.add_patch(Circle((cx, cy), r, fc="#f6c9c8", ec="none", zorder=1))
    ax.scatter(env.beacons[:, 0], env.beacons[:, 1], marker="^", s=26, color=INK, zorder=3)
    ax.scatter(*env.goal, marker="*", s=90, color=INK, zorder=3)
    ax.scatter(*env.start, marker="o", s=30, color=INK, zorder=3)
    ax.annotate("start", env.start, xytext=(5, -10), textcoords="offset points", fontsize=8)
    ax.annotate("goal", env.goal, xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.annotate("gap", env.gap_centre, xytext=(10, -14), textcoords="offset points", fontsize=8,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs/media/demo_gate.gif")
    ap.add_argument("--level", type=int, default=8)
    ap.add_argument("--every", type=int, default=3, help="simulation steps per frame")
    a = ap.parse_args()
    params = json.loads((ROOT / "results/classical/params.json").read_text())
    ep = pick_episode(a.level, params)
    runs = {v: run(a.level, CALIB_SEED_BASE + ep, v, params[v]) for v in ("classic_mean", "classic_cov")}
    n = max(len(f) for _, f, _ in runs.values())
    images = []
    for t in list(range(0, n, a.every)) + [n - 1] * 12:          # hold the last frame
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.3), dpi=80)
        for i, (ax, (v, (env, frames, outcome))) in enumerate(zip(axes, runs.items())):
            draw_static(ax, env)
            k = min(t, len(frames) - 1)
            true = np.array([f[0] for f in frames[:k + 1]])
            est = np.array([f[1] for f in frames[:k + 1]])
            ax.plot(true[:, 0], true[:, 1], color=C[i], lw=1.8, zorder=4)
            ax.plot(est[:, 0], est[:, 1], color=C[i], lw=0.9, ls=(0, (2, 2)), zorder=4)
            ax.add_patch(ellipse(frames[k][1], frames[k][2], C[i]))
            ax.scatter(*frames[k][0], s=40, color=C[i], zorder=5, edgecolor="white", lw=0.8)
            ax.scatter(*frames[k][1], s=22, marker="x", color=C[i], zorder=5)
            status = outcome if k == len(frames) - 1 else ""
            ax.set_title(f"{TITLES[v]}\n{status}", fontsize=10, loc="left")
        fig.text(0.5, 0.02, "solid: true path    dotted: filter estimate    shaded: 95% uncertainty    "
                 "dashed circles: no beacon signal    pink: keep-out zones", ha="center", fontsize=7.5, color=INK2)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        images.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(a.out, save_all=True, append_images=images[1:], duration=110, loop=0, optimize=True)
    print(f"{a.out}: {len(images)} frames, episode {ep}")


if __name__ == "__main__":
    main()
