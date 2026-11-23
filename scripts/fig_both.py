"""Figures for experiment 5 (results/both), drawn from the raw per-episode results.

    env -u PYTHONPATH .venv/bin/python scripts/fig_both.py --out figures

fig_both_rates.pdf: success, keep-out, timeout and shadowed-gap attempts (scripts/eval_routes.py) against the filter tuning, mean over seeds
with a 95% bootstrap band over seeds (descriptive; the tests are in scripts/analyze_both.py).
fig_both_tests.pdf: the pre-registered tests F1 to F4 with their 95% CIs, read from the analysis output
results/both/summary.md, so the plotted values are exactly the reported ones.
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_figures import C, INK2, MARKERS, SCALES, boot_ci, read, scale_axis  # noqa: E402

NAMES = {"mean": "estimate-only", "mean_both": "second-map (plain + widened map)",
         "mean_both_nis": "second-map + NIS"}


def per_seed(root, tag, metric, s):
    out = []
    for f in sorted((root / tag).glob("seed*/eval.csv")):
        rows = [r for r in read(f) if float(r["test_scale"]) == s]
        if metric == "gap_shadow":      # gap attempts (through the gap or ending in the wall beside it)
            routes = [r for r in read(f.parent / "routes_eval.csv")
                      if float(r["test_scale"]) == s and r["gap_shadowed"] == "1"]
            out.append(100 * np.mean([r["route"] in ("gap_through", "gap_fail") for r in routes]))
        else:
            out.append(100 * np.mean([int(r[metric]) for r in rows]))
    return np.array(out)


def fig_rates(root, out):
    panels = [("success", "Reaches the goal (%)"), ("keepout", "Enters a keep-out zone (%)"),
              ("timeout", "Times out (%)"), ("gap_shadow", "Heads for the gap when it is in shadow (%)")]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.6))
    for ax, (metric, title) in zip(axes.flat, panels):
        for i, tag in enumerate(NAMES):
            rates = [per_seed(root, tag, metric, s) for s in SCALES]
            m = np.array([r.mean() for r in rates])
            ci = np.array([boot_ci(r) for r in rates])
            ax.fill_between(SCALES, ci[:, 0], ci[:, 1], color=C[i], alpha=0.13, lw=0)
            ax.plot(SCALES, m, color=C[i], marker=MARKERS[i], ms=3.5, label=NAMES[tag])
        scale_axis(ax)
        ax.set_title(title, loc="left")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(h_pad=2.2, w_pad=2.0, rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig_both_rates.pdf")
    plt.close(fig)


def fig_tests(summary, out):
    pat = re.compile(r"^\| (F\d) \| [^|]+ \| ([+-]?[\d.]+) \| \[([+-]?[\d.]+), ([+-]?[\d.]+)\] \|")
    rows = [m.groups() for line in summary.read_text().splitlines() if (m := pat.match(line))]
    labels = {"F1": "F1  avoids the shadowed gap\n(gap use, estimate only − widened map, ×1)",
              "F2": "F2  safer\n(keep-out, estimate only − widened map, ×1)",
              "F3": "F3  overconfident filter hurts\n(keep-out of widened map, ×0.25 − ×1)",
              "F4": "F4  NIS repairs it\n(keep-out at ×0.25, widened map − with NIS)"}
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    for k, (name, est, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - k
        ax.plot([float(lo), float(hi)], [y, y], color=C[0], lw=1.6)
        ax.scatter(float(est), y, color=C[0], s=22, zorder=3)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(range(len(rows)), [labels[r[0]] for r in rows][::-1])
    ax.set_xlabel("difference in percentage points (predicted direction: > 0)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig_both_tests.pdf")
    plt.close(fig)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "results/both/level8")
    ap.add_argument("--summary", type=Path, default=ROOT / "results/both/summary.md")
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig_rates(a.root, a.out)
    print("tests plotted:", fig_tests(a.summary, a.out))


if __name__ == "__main__":
    main()
