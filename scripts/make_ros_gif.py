"""Animated demo for the README: the ROS 2 / Nav2 check, one leg with Nav2's keep-out zones as they are and
one with the zones widened by the EKF covariance, drawn from the logged data (results/ros2) on the depot map.

    env -u PYTHONPATH .venv/bin/python scripts/make_ros_gif.py --out docs/media/demo_ros2.gif

Needs Nav2's depot maps (/opt/ros/lyrical/share/nav2_bringup/maps). Which legs: for each condition, the
first leg whose result and route are the condition's most common ones (scripts/analyze_demo3.py), so the
animation shows typical behaviour, not a chosen one.
"""

import argparse
import csv
import io
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "ros2/filtertrust_ros"))
from analyze_demo3 import legs_of  # noqa: E402
from common import MAPS, RES, keepout_only_mask, read_pgm  # noqa: E402
from make_figures import C, INK, INK2  # noqa: E402

SHADOW, START, GOAL = (16.0, 7.05, 3.0), (9.0, 7.05), (29.0, 7.05)
TITLES = {"A": "Nav2 keep-out zones as they are", "B": "Keep-out zones widened by the covariance"}
X0, X1, Y0, Y1 = 7.5, 31.0, 0.0, 15.0


def dilate(mask, r):
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    P = np.pad(mask, r)
    out = np.zeros_like(mask)
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj <= r * r:
                out |= P[r + di:r + di + h, r + dj:r + dj + w]
    return out


def typical_leg(root, cond):
    legs = legs_of(root / cond)
    mode = Counter((r["result"], r["route"]) for r in legs).most_common(1)[0][0]
    pick = next(r for r in legs if (r["result"], r["route"]) == mode)
    log = [r for r in csv.DictReader((root / cond / pick["part"] / "log.csv").open()) if r["leg"] == str(pick["leg"])]
    g = lambda k: np.array([float(r[k]) for r in log])  # noqa: E731
    return pick, {k: g(k) for k in ("gt_x", "gt_y", "est_x", "est_y", "p_xx", "p_xy", "p_yy", "margin")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "results/ros2")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/media/demo_ros2.gif")
    ap.add_argument("--every", type=int, default=20, help="log samples (10 Hz) per frame")
    a = ap.parse_args()
    occ = read_pgm(MAPS / "depot.pgm")[::-1] < 250
    ko = keepout_only_mask()
    base = np.ones(occ.shape + (3,))
    base[ko] = np.array([0xf6, 0xc9, 0xc8]) / 255
    base[occ] = np.array([0x8a, 0x89, 0x84]) / 255
    ext = (0, occ.shape[1] * RES, 0, occ.shape[0] * RES)
    i0, i1, j0, j1 = int(Y0 / RES), int(Y1 / RES), int(X0 / RES), int(X1 / RES)
    cache = {}

    def background(m):
        b = int(round(m / RES))
        if b not in cache:
            img = base.copy()
            added = dilate(ko, b) & ~ko & ~occ
            img[added] = np.array([0xfb, 0xe4, 0xe3]) / 255
            cache[b] = img
        return cache[b]

    runs = {c: typical_leg(a.root, c) for c in ("A", "B")}
    n = max(len(d["gt_x"]) for _, d in runs.values())
    images = []
    for t in list(range(0, n, a.every)) + [n - 1] * 10:
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4), dpi=80)
        for i, (ax, (c, (pick, d))) in enumerate(zip(axes, runs.items())):
            k = min(t, len(d["gt_x"]) - 1)
            ax.imshow(background(d["margin"][k])[i0:i1, j0:j1], origin="lower", extent=(X0, X1, Y0, Y1),
                      interpolation="nearest")
            ax.add_patch(Circle(SHADOW[:2], SHADOW[2], fc="none", ec=INK2, lw=0.8, ls=(0, (3, 2))))
            col = C[0] if c == "A" else C[1]
            ax.plot(d["gt_x"][:k + 1], d["gt_y"][:k + 1], color=col, lw=1.8)
            ax.plot(d["est_x"][:k + 1], d["est_y"][:k + 1], color=col, lw=0.9, ls=(0, (2, 2)))
            P = np.array([[d["p_xx"][k], d["p_xy"][k]], [d["p_xy"][k], d["p_yy"][k]]])
            w, v = np.linalg.eigh(P)
            ax.add_patch(Ellipse((d["est_x"][k], d["est_y"][k]), 2 * 2.448 * np.sqrt(max(w[1], 1e-9)),
                                 2 * 2.448 * np.sqrt(max(w[0], 1e-9)), angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])),
                                 fc=col, ec=col, alpha=0.2, lw=0.8))
            ax.scatter(d["gt_x"][k], d["gt_y"][k], s=45, color=col, edgecolor="white", lw=0.8, zorder=5)
            ax.scatter(*START, s=26, color=INK, zorder=4)
            ax.scatter(*GOAL, marker="*", s=90, color=INK, zorder=4)
            ax.annotate("goal", GOAL, xytext=(-8, 6), textcoords="offset points", fontsize=8)
            ax.annotate("start", START, xytext=(-10, -12), textcoords="offset points", fontsize=8)
            ax.annotate("passage", (22.5, 7.05), xytext=(-14, 4), textcoords="offset points", fontsize=8, color=INK2)
            ax.annotate("no position fixes", (SHADOW[0], SHADOW[1] + SHADOW[2]), xytext=(0, 3),
                        textcoords="offset points", fontsize=7.5, color=INK2, ha="center")
            end = {"succeeded": "reaches the goal", "failed": "Nav2 gives up", "timeout": "timeout"}[pick["result"]]
            ax.set_title(f"{TITLES[c]}" + (f": {end}" if k == len(d["gt_x"]) - 1 else ""), fontsize=10, loc="left")
            ax.set_xlim(X0, X1)
            ax.set_ylim(Y0, Y1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        fig.text(0.5, 0.01, "solid: true path    dotted: EKF estimate    shaded: 95% uncertainty    "
                 "pink: keep-out zones    light pink: added margin", ha="center", fontsize=7.5, color=INK2)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        images.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=64))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(a.out, save_all=True, append_images=images[1:], duration=120, loop=0, optimize=True)
    print(f"{a.out}: {len(images)} frames; legs " + ", ".join(f"{c} {p['part']}/{p['leg']}" for c, (p, _) in runs.items()))


if __name__ == "__main__":
    main()
