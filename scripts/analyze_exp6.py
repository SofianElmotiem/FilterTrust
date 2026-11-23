"""Analyse experiment 6 exactly as fixed in docs/experiment_log.md (2026-11-17).

    env -u PYTHONPATH .venv/bin/python scripts/analyze_exp6.py results/exp6

Seed = unit. Shadow discrimination per seed D = gap use without shadow - gap use with shadow; covariance use
U = mean_seeds D(mean_cov) - mean_seeds D(mean). 95% percentile bootstrap resampling seeds within each group
(10,000, rng 0). E1: U(P) > 0; E2: U(N), consistent with 'no use' if the lower bound <= 0; E3: U(P) - U(N) > 0.
Precondition per cell: mean success of mean_cov at x1 >= 60%.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
CELLS = {"P": "K50_T400_S90", "N": "K10_T800_S50"}
VARIANTS = ("mean", "mean_cov")
SCALES = (1.0, 0.25)
METRICS = ("success", "keepout", "timeout")
N_BOOT = 10_000
rng = np.random.default_rng(0)

# data[cell][variant][scale] -> list over seeds of dicts with per-seed rates
data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for cell in CELLS.values():
    for v in VARIANTS:
        for f in sorted((ROOT / cell / "level8" / v).glob("seed*/eval.csv")):
            rows = list(csv.DictReader(f.open()))
            for s in SCALES:
                sub = [r for r in rows if float(r["test_scale"]) == s]
                if not sub:
                    continue
                sh = [int(r["used_gap"]) for r in sub if r["gap_shadowed"] == "1"]
                ns = [int(r["used_gap"]) for r in sub if r["gap_shadowed"] == "0"]
                d = {m: np.mean([int(r[m]) for r in sub]) for m in METRICS}
                d.update(n=len(sub), n_sh=len(sh), n_ns=len(ns), gap_sh=np.mean(sh), gap_ns=np.mean(ns))
                d["D"] = d["gap_ns"] - d["gap_sh"]
                data[cell][v][s].append(d)


def arr(cell, v, s, key):
    return np.array([d[key] for d in data[cell][v][s]])


def boot_mean(x):
    return x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)


def use(cell, s=1.0):
    """Point estimate and bootstrap distribution of U in one cell."""
    a, b = arr(cell, "mean_cov", s, "D"), arr(cell, "mean", s, "D")
    return a.mean() - b.mean(), boot_mean(a) - boot_mean(b)


def ci(bs):
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


print(f"# Experiment 6, {ROOT}\n")
for key, cell in CELLS.items():
    print(f"Cell {key} = {cell}: seeds " + ", ".join(f"{v} {len(data[cell][v][1.0])}" for v in VARIANTS))
print()
print("## Descriptive, mean over seeds (min to max), %\n")
print("| cell | variant | scale | success | keep-out | timeout | gap use, shadow | gap use, no shadow | D |")
print("|---|---|---|---|---|---|---|---|---|")
for key, cell in CELLS.items():
    for v in VARIANTS:
        for s in SCALES:
            if not data[cell][v][s]:
                continue
            cells = []
            for m in METRICS + ("gap_sh", "gap_ns", "D"):
                x = 100 * arr(cell, v, s, m)
                cells.append(f"{x.mean():.1f} ({x.min():.1f} to {x.max():.1f})")
            print(f"| {key} {cell} | {v} | ×{s:g} | " + " | ".join(cells) + " |")
print()
ns = {k: (int(arr(c, "mean", 1.0, "n_sh").sum()), int(arr(c, "mean", 1.0, "n_ns").sum()))
      for k, c in CELLS.items() if data[c]["mean"][1.0]}
print("Episodes per seed at ×1 with / without shadow: "
      + ", ".join(f"{k} {a // max(1, len(data[CELLS[k]]['mean'][1.0]))} / "
                  f"{b // max(1, len(data[CELLS[k]]['mean'][1.0]))}" for k, (a, b) in ns.items()) + "\n")

print("## Precondition (mean_cov success at ×1 >= 60%)\n")
ok = {}
for key, cell in CELLS.items():
    s = 100 * arr(cell, "mean_cov", 1.0, "success").mean()
    ok[key] = s >= 60.0
    print(f"- {key} {cell}: {s:.1f}%: {'met' if ok[key] else 'NOT met'}")
print()

print("## Pre-registered tests, ×1 (pp)\n")
print("| test | quantity | estimate | 95% CI | outcome | interpretable |")
print("|---|---|---|---|---|---|")
uP, bP = use(CELLS["P"])
uN, bN = use(CELLS["N"])
lo, hi = ci(bP)
print(f"| E1 | U(P) | {100 * uP:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
      f"{'supported' if lo > 0 else 'not supported'} | {'yes' if ok['P'] else 'no'} |")
lo, hi = ci(bN)
print(f"| E2 | U(N) | {100 * uN:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
      f"{'consistent with no use' if lo <= 0 else 'use shown'} | {'yes' if ok['N'] else 'no'} |")
lo, hi = ci(bP - bN)
print(f"| E3 | U(P) − U(N) | {100 * (uP - uN):+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
      f"{'supported' if lo > 0 else 'not supported'} | {'yes' if ok['P'] and ok['N'] else 'no'} |")
print()

print("## Descriptive: P1 measure (shadowed-gap use, mean − mean_cov), ×1 (pp)\n")
for key, cell in CELLS.items():
    a, b = arr(cell, "mean", 1.0, "gap_sh"), arr(cell, "mean_cov", 1.0, "gap_sh")
    lo, hi = ci(boot_mean(a) - boot_mean(b))
    print(f"- {key} {cell}: {100 * (a.mean() - b.mean()):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
