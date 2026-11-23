"""Figure for pilot P2 (docs/experiment_log.md, 2026-11-17): does caution pay under the reward?

    env -u PYTHONPATH .venv/bin/python scripts/fig_pilot2.py --out ../report/figures

fig_pilot2.pdf: per task setting, the return difference covariance planner - fixed-margin planner with its 95%
paired bootstrap interval, read from results/pilot2/summary.md, so the plotted values are exactly the reported ones.
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_figures import C, INK2  # noqa: E402

PAT = re.compile(r"^\| K(\d+)_T(\d+)_S(\d+) \| ([+-][\d.]+) \| \[([+-][\d.]+), ([+-][\d.]+)\] \|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=ROOT / "results/pilot2/summary.md")
    ap.add_argument("--out", type=Path, default=ROOT.parent / "report" / "figures")
    a = ap.parse_args()
    rows = [m.groups() for line in a.summary.read_text().splitlines() if (m := PAT.match(line))]
    assert len(rows) == 16, len(rows)
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    for i, (k, t, s, est, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        est, lo, hi = float(est), float(lo), float(hi)
        col = C[2] if lo > 0 else C[1] if hi < 0 else INK2
        ax.plot([lo, hi], [y, y], color=col, lw=1.6)
        ax.scatter(est, y, color=col, s=16, zorder=3)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(range(len(rows)),
                  [f"keep-out −{k}, {t} steps, shadow {s}%" for k, t, s, *_ in rows][::-1])
    ax.set_xlabel("return of the covariance planner − return of the fixed-margin planner, per episode")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=C[2], marker="o", label="caution pays"),
                       Line2D([], [], color=C[1], marker="o", label="caution costs"),
                       Line2D([], [], color=INK2, marker="o", label="undecided")],
              frameon=False, loc="upper right")
    fig.tight_layout()
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "fig_pilot2.pdf")
    print("fig_pilot2: 16 settings plotted")


if __name__ == "__main__":
    main()
