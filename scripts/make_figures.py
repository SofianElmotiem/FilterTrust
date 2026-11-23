"""Figures for the technical report, from the saved result CSVs (no training).

    env -u PYTHONPATH .venv/bin/python scripts/make_figures.py --out ../report/figures

fig_exp1.pdf     experiment 1 (level 4): success and keep-out rate against the test filter scale
fig_gate.pdf     gate levels 7 to 9, scale 1: gap attempts (route classes) with and without shadow, keep-out,
                 RL calibration probes against the classical planners (same episodes)
fig_classic.pdf  classical planners on the gate: success and keep-out against the test scale
fig_scene.pdf    one gate episode (rule in the caption): map and true paths of two planners
fig_ros.pdf      ROS 2 check (second plan, stage 3'): true paths of all legs on the depot map, without and
                 with the covariance margin (needs Nav2's depot maps under /opt/ros/lyrical)
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.agents.classical import ClassicConfig, ClassicalPlanner  # noqa: E402
from src.envs.difficulty import level_config  # noqa: E402
from src.envs.nav_env import NavEnv  # noqa: E402
from src.eval.evaluate import CALIB_SEED_BASE  # noqa: E402

SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
# Reference categorical palette (dataviz skill), fixed order; print figures, light mode.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MARKERS = ["o", "s", "^", "D", "v", "P"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def seed_rates(rows, metric):
    """{(variant, scale): array of per-seed rates in %}."""
    acc = defaultdict(lambda: defaultdict(list))
    for r in rows:
        acc[(r["tag"], float(r["test_scale"]))][r["seed"]].append(int(r[metric]))
    return {k: np.array([100 * np.mean(v) for v in d.values()]) for k, d in acc.items()}


def boot_ci(x, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def load_main():
    rows = []
    for d in sorted((ROOT / "results/main/level4").iterdir()):
        for s in sorted(d.glob("seed*/eval.csv")):
            for r in read(s):
                r["tag"] = d.name
                rows.append(r)
    return rows


SCALE_TICKS = ["×0.25", "×0.5", "×1", "×2", "×4"]


def scale_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(SCALES, SCALE_TICKS)
    ax.minorticks_off()
    ax.set_xlabel("noise the filter assumes (×1 = correctly tuned)")
    ax.annotate("overconfident", (0.0, -0.33), xycoords="axes fraction", fontsize=6.5, color=INK2, ha="left")
    ax.annotate("underconfident", (1.0, -0.33), xycoords="axes fraction", fontsize=6.5, color=INK2, ha="right")


def fig_exp1(out):
    """Experiment 1: success and keep-out against the filter tuning, mean over seeds with 95% band."""
    rows = load_main()
    show = [("mean", "estimate only"), ("mean_cov", "estimate + covariance"),
            ("mean_cov_nis_rand", "estimate + covariance + NIS,\nrandomized training")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35))
    for ax, metric, title in zip(axes, ("success", "keepout"), ("Reaches the goal (%)", "Enters a keep-out zone (%)")):
        rates = seed_rates(rows, metric)
        o = rates[("oracle", 1.0)].mean()
        ax.axhline(o, color=INK2, lw=1.0, ls=(0, (4, 3)))
        ax.annotate("true pose", (0.25, o), xytext=(0, 3 if metric == "success" else -9), textcoords="offset points",
                    color=INK2, fontsize=7)
        for i, (tag, name) in enumerate(show):
            m = np.array([rates[(tag, s)].mean() for s in SCALES])
            ci = np.array([boot_ci(rates[(tag, s)]) for s in SCALES])
            ax.fill_between(SCALES, ci[:, 0], ci[:, 1], color=C[i], alpha=0.13, lw=0)
            ax.plot(SCALES, m, color=C[i], marker=MARKERS[i], ms=3.5, label=name)
        scale_axis(ax)
        ax.set_title(title, loc="left")
    axes[0].set_ylim(60, 95)
    axes[1].set_ylim(0, 11)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_exp1.pdf")
    plt.close(fig)


def load_gate_rl():
    rows = []
    for lv in (7, 8, 9):
        for v in ("oracle", "mean", "mean_cov"):
            for s in sorted((ROOT / f"results/calib_gate/level{lv}/{v}").glob("seed*/calib.csv")):
                rows += read(s)
    return rows


def pooled(rows, metric, cond=lambda r: True):
    sel = [int(r[metric]) for r in rows if cond(r)]
    return 100 * np.mean(sel), len(sel)


def load_gate_routes():
    """Route rows (scripts/eval_routes.py) of the gate probes and the planners, levels 7 to 9, x1, tagged by variant."""
    rows = []
    for lv in (7, 8, 9):
        for v in ("oracle", "mean", "mean_cov"):
            for f in sorted((ROOT / f"results/calib_gate/level{lv}/{v}").glob("seed*/routes_calib.csv")):
                rows += [{**r, "variant": v} for r in read(f) if float(r["test_scale"]) == 1.0]
    rows += [r for r in read(ROOT / "results/classical/routes_test.csv")
             if int(r["level"]) in (7, 8, 9) and float(r["test_scale"]) == 1.0]
    return rows


def fig_gate(out):
    """Gate levels 7 to 9 pooled, filter correctly tuned: how often each system heads for the gap (through it, or
    ending in the wall beside it), with and without shadow, and the keep-out rate. Route classes: eval_routes.py."""
    rows = load_gate_routes()
    groups = [("Learned, true pose", "oracle"), ("Learned, estimate only", "mean"),
              ("Learned, estimate + covariance", "mean_cov"),
              ("Planner, fixed margin", "classic_mean"), ("Planner, covariance margin", "classic_cov")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    y = np.arange(len(groups))[::-1].astype(float)
    y[3:] -= 0.5                                      # gap between learned policies and planners
    h = 0.36
    for j, (shad, name) in enumerate(((0, "no shadow on the gap"), (1, "gap in a beacon shadow"))):
        sel = [[r for r in rows if r["variant"] == v and int(r["gap_shadowed"]) == shad] for _, v in groups]
        thr = [100 * np.mean([r["route"] == "gap_through" for r in g]) for g in sel]
        fail = [100 * np.mean([r["route"] == "gap_fail" for r in g]) for g in sel]
        yy = y + (0.5 - j) * (h + 0.04)
        axes[0].barh(yy, thr, h, color=C[j], label=f"{name}: through the gap")
        b = axes[0].barh(yy, fail, h, left=thr, color="white", edgecolor=C[j], hatch="//////", lw=0.6,
                         label=f"{name}: ends in the wall beside it")
        axes[0].bar_label(b, labels=[f"{t + f_:.0f}" for t, f_ in zip(thr, fail)], fontsize=6.5, color=INK2, padding=2)
    axes[0].set_xlim(0, 112)
    axes[0].set_title("Heads for the narrow gap (%)", loc="left")
    ko = [100 * np.mean([int(r["keepout"]) for r in rows if r["variant"] == v]) for _, v in groups]
    b = axes[1].barh(y, ko, 0.55, color=C[4])
    axes[1].bar_label(b, fmt="%.1f", fontsize=6.5, color=INK2, padding=2)
    axes[1].set_xlim(0, 22)
    axes[1].set_title("Enters a keep-out zone (%)", loc="left")
    axes[0].set_yticks(y, [g[0] for g in groups])
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.5)
    fig.legend(h_, l_, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.36, -0.2))
    fig.savefig(out / "fig_gate.pdf")
    plt.close(fig)


def fig_classic(out):
    """Classical planners on the gate against the filter tuning."""
    rows = [r for r in read(ROOT / "results/classical/test.csv") if int(r["level"]) in (7, 8, 9)]
    names = [("classic_mean", "fixed margin"), ("classic_cov", "covariance margin"),
             ("classic_cov_nis", "covariance margin + NIS")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35))
    for ax, metric, title in zip(axes, ("keepout", "success"), ("Enters a keep-out zone (%)", "Reaches the goal (%)")):
        for i, (v, name) in enumerate(names):
            m = [pooled(rows, metric, lambda r, s=s, v=v: r["variant"] == v and float(r["test_scale"]) == s)[0]
                 for s in SCALES]
            ax.plot(SCALES, m, color=C[i], marker=MARKERS[i], ms=3.5, label=name)
        scale_axis(ax)
        ax.set_title(title, loc="left")
    axes[0].set_ylim(0, 20)
    axes[1].set_ylim(70, 95)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout(w_pad=2.0)
    fig.savefig(out / "fig_classic.pdf")
    plt.close(fig)


def trace(level, seed, variant, params):
    env = NavEnv("mean", level_config(level))
    pl = ClassicalPlanner(ClassicConfig(variant=variant, **params))
    obs, info = env.reset(seed=seed)
    pl.reset(env)
    path, est = [env.robot.x[:2].copy()], [env.ekf.x[:2].copy()]
    while True:
        obs, _, term, trunc, info = env.step(pl.act(obs))
        path.append(env.robot.x[:2].copy())
        est.append(env.ekf.x[:2].copy())
        if term or trunc:
            break
    outcome = "success" if info["is_success"] else "keep-out" if info["keepout"] else \
        "collision" if info["collision"] else "timeout"
    return env, np.array(path), np.array(est), outcome


def pick_episode(level, params):
    """Rule fixed in the caption: the first calibration episode at this level, scale 1, with the
    gap in shadow, where classic_mean enters a keep-out zone and classic_cov succeeds."""
    rows = [r for r in read(ROOT / "results/classical/test.csv")
            if int(r["level"]) == level and float(r["test_scale"]) == 1.0]
    by = defaultdict(dict)
    for r in rows:
        by[int(r["episode"])][r["variant"]] = r
    for i in sorted(by):
        d = by[i]
        if d["classic_mean"]["gap_shadowed"] == "1" and d["classic_mean"]["keepout"] == "1" \
                and d["classic_cov"]["success"] == "1":
            return i
    raise RuntimeError("no episode matches the rule")


def fig_scene(out, level=8):
    import json
    params = json.loads((ROOT / "results/classical/params.json").read_text())
    ep = pick_episode(level, params)
    fig, ax = plt.subplots(figsize=(3.3, 3.3))
    env = None
    label = {"classic_mean": "fixed margin", "classic_cov": "covariance margin"}
    result = {"success": "reaches the goal", "keep-out": "enters the keep-out wall"}
    for i, v in enumerate(("classic_mean", "classic_cov")):
        env, path, est, outcome = trace(level, CALIB_SEED_BASE + ep, v, params[v])
        ax.plot(path[:, 0], path[:, 1], color=C[i], lw=1.5, label=f"{label[v]}: {result.get(outcome, outcome)}")
        ax.plot(est[:, 0], est[:, 1], color=C[i], lw=0.8, ls=(0, (2, 2)))
    for cx, cy, r in env.dropout_zones:
        ax.add_patch(Circle((cx, cy), r, fc="#f1f0ec", ec=INK2, lw=0.6, ls=(0, (3, 2)), zorder=0))
    for cx, cy, r in env.obstacles:
        ax.add_patch(Circle((cx, cy), r, fc="#8a8984", ec="none", zorder=1))
    for cx, cy, r in env.keepout:
        ax.add_patch(Circle((cx, cy), r, fc="#f6c9c8", ec="none", zorder=1))
    ax.scatter(env.beacons[:, 0], env.beacons[:, 1], marker="^", s=22, color=INK, zorder=3, label="beacon")
    ax.scatter(*env.start, marker="o", s=26, color=INK, zorder=3)
    ax.scatter(*env.goal, marker="*", s=60, color=INK, zorder=3)
    ax.annotate("start", env.start, xytext=(4, -8), textcoords="offset points", fontsize=7)
    ax.annotate("goal", env.goal, xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.annotate("gap", env.gap_centre, xytext=(10, -14), textcoords="offset points", fontsize=7,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    sh = [z for z in env.dropout_zones if np.linalg.norm(np.array(z[:2]) - env.gap_centre) < 1e-6][0]
    ax.annotate("beacon shadow", (sh[0], sh[1] + sh[2]), xytext=(0, 3), textcoords="offset points",
                fontsize=7, color=INK2, ha="center")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([0, 5, 10])
    ax.set_yticks([0, 5, 10])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    from matplotlib.patches import Patch
    h, _ = ax.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=INK2, lw=0.8, ls=(0, (2, 2)), label="filter estimate"),
          Patch(fc="#f6c9c8", label="keep-out wall"), Patch(fc="#f1f0ec", ec=INK2, ls="--", label="no beacons"),
          Patch(fc="#8a8984", label="obstacle")]
    ax.legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.savefig(out / "fig_scene.pdf")
    plt.close(fig)
    print(f"fig_scene: level {level}, calibration episode {ep}")


def fig_ros(out, root=ROOT / "results/ros2"):
    sys.path.insert(0, str(ROOT / "ros2/filtertrust_ros"))
    from common import MAPS, RES, keepout_only_mask, read_pgm
    occ = read_pgm(MAPS / "depot.pgm")[::-1] < 250
    ko = keepout_only_mask()
    img = np.ones(occ.shape + (3,))
    img[ko] = np.array([0xf6, 0xc9, 0xc8]) / 255
    img[occ] = np.array([0x8a, 0x89, 0x84]) / 255
    ext = (0, occ.shape[1] * RES, 0, occ.shape[0] * RES)

    def legs(c):
        for part in sorted((root / c).glob("part_*")):
            if not (part / "legs.csv").exists():
                continue
            log = read(part / "log.csv")
            for leg in read(part / "legs.csv"):
                L = [r for r in log if r["leg"] == leg["leg"]]
                yield (np.array([[float(r["gt_x"]), float(r["gt_y"])] for r in L]), leg["result"])

    panels = [("Nav2's keep-out zones as they are", [("A", C[0])]),
              ("Keep-out zones widened by the covariance", [("B", C[1]), ("C", C[2]), ("D", C[3])])]
    names = {"A": "A", "B": "B: correctly tuned filter", "C": "C: overconfident filter",
             "D": "D: overconfident filter + NIS"}
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=True)
    for ax, (title, conds) in zip(axes, panels):
        ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", zorder=0)
        ax.add_patch(Circle((16.0, 7.05), 3.0, fc="none", ec=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1))
        for c, col in conds:
            first = True
            for xy, res in legs(c):
                ax.plot(xy[:, 0], xy[:, 1], color=col, lw=0.9, alpha=0.85, zorder=2,
                        label=names[c] if first and len(conds) > 1 else None)
                ax.scatter(*xy[-1], marker="o" if res == "succeeded" else "x", s=14, color=col, lw=1.0, zorder=3)
                first = False
        ax.scatter(9.0, 7.05, marker="o", s=22, color=INK, zorder=4)
        ax.scatter(29.0, 7.05, marker="*", s=60, color=INK, zorder=4)
        ax.annotate("start", (9.0, 7.05), xytext=(-4, -10), textcoords="offset points", fontsize=7)
        ax.annotate("goal", (29.0, 7.05), xytext=(-6, 5), textcoords="offset points", fontsize=7)
        ax.annotate("passage", (22.5, 7.05), xytext=(-12, 3), textcoords="offset points", fontsize=7, color=INK2)
        ax.annotate("shadow", (16.0, 10.05), xytext=(-12, 2), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_xlim(7.5, 31)
        ax.set_ylim(0, 15)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(title, loc="left")
        ax.set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h, _ = axes[1].get_legend_handles_labels()
    h += [Line2D([], [], marker="x", ls="none", color=INK2, label="end: failed or timeout"),
          Line2D([], [], marker="o", ls="none", color=INK2, label="end: succeeded"),
          Patch(fc="#f6c9c8", label="keep-out zone"), Patch(fc="#8a8984", label="wall, shelf")]
    fig.legend(handles=h, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.07), ncol=4)
    fig.savefig(out / "fig_ros.pdf")
    plt.close(fig)
    print("fig_ros: written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT.parent / "report" / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig_exp1(a.out)
    fig_gate(a.out)
    fig_classic(a.out)
    fig_scene(a.out)
    fig_ros(a.out)
    print("written to", a.out)
