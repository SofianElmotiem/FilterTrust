"""Analyse the main grid exactly as fixed in docs/experiment_log.md (2026-11-07).

    env -u PYTHONPATH .venv/bin/python scripts/analyze.py [results/main] > results/main/summary.md

Unit = seed: per run, the rate over its episodes; per variant, the mean over seeds. Differences:
95% percentile bootstrap over seeds (10,000 resamples, stratified per variant, rng seed 0), plus an
exact McNemar test over the paired seed-episode outcomes. All numbers come from the eval.csv rows.
"""

import csv
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/main") / "level4"
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
METRICS = ("success", "keepout", "collision", "timeout")
ORDER = ["oracle", "mean", "mean_rand", "mean_cov", "mean_cov_rand", "mean_cov_nis", "mean_cov_nis_rand",
         "raw", "raw_rand"]
N_BOOT = 10_000

# outcomes[tag][seed][scale][metric] = np.array over episodes (sorted by episode index)
outcomes: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
for f in sorted(ROOT.glob("*/seed*/eval.csv")):
    tag, seed = f.parent.parent.name, int(f.parent.name[4:])
    rows = sorted(csv.DictReader(f.open()), key=lambda r: (float(r["test_scale"]), int(r["episode"])))
    for s in SCALES:
        sub = [r for r in rows if float(r["test_scale"]) == s]
        for m in METRICS:
            outcomes[tag][seed][s][m] = np.array([int(r[m]) for r in sub])
tags = [t for t in ORDER if t in outcomes]


def seed_rates(tag, scale, metric):
    return np.array([outcomes[tag][sd][scale][metric].mean() for sd in sorted(outcomes[tag])])


def boot_diff(a, b, rng):
    """mean(a) - mean(b) with a 95% percentile CI, resampling seeds within each variant."""
    ia = rng.integers(0, len(a), (N_BOOT, len(a)))
    ib = rng.integers(0, len(b), (N_BOOT, len(b)))
    d = a[ia].mean(1) - b[ib].mean(1)
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def mcnemar(tag_a, tag_b, scale, metric):
    """Exact two-sided McNemar over seed-episode pairs (seed i of A with seed i of B, same episode)."""
    seeds = sorted(set(outcomes[tag_a]) & set(outcomes[tag_b]))
    x = np.concatenate([outcomes[tag_a][s][scale][metric] for s in seeds])
    y = np.concatenate([outcomes[tag_b][s][scale][metric] for s in seeds])
    b, c = int(np.sum((x == 1) & (y == 0))), int(np.sum((x == 0) & (y == 1)))
    n = b + c
    if n == 0:
        return b, c, 1.0
    p = 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return b, c, min(p, 1.0)


def pct(x):
    return f"{100 * x:.1f}"


print("# Main grid, level 4\n")
print("Seeds per variant: " + ", ".join(f"{t} {len(outcomes[t])}" for t in tags) + "\n")
for m in METRICS:
    print(f"## {m} rate (%), mean over seeds (min to max over seeds)\n")
    print("| variant | " + " | ".join(f"×{s:g}" for s in SCALES) + " |")
    print("|---" * (len(SCALES) + 1) + "|")
    for t in tags:
        cells = []
        for s in SCALES:
            r = seed_rates(t, s, m)
            cells.append(f"{pct(r.mean())} ({pct(r.min())} to {pct(r.max())})")
        print(f"| {t} | " + " | ".join(cells) + " |")
    print()

rng = np.random.default_rng(0)
print("## Pre-registered hypothesis tests\n")
print("Difference in percentage points, mean over seeds, 95% bootstrap CI; McNemar over paired seed-episodes "
      "(b = A only, c = B only).\n")
print("| test | A | B | scale | metric | A − B (pp) | 95% CI | McNemar b / c, p | CI excludes 0 in stated direction |")
print("|---|---|---|---|---|---|---|---|---|")
TESTS = [("H1", "mean_cov", "mean", 1.0, "success", +1),
         ("H2", "mean_cov", "mean", 0.25, "keepout", +1),
         ("H3", "mean_cov", "mean_cov_nis_rand", 0.25, "keepout", +1),
         ("H4a", "mean_cov", "mean_cov_rand", 0.25, "keepout", +1),
         ("H4b", "mean_cov_rand", "mean_cov_nis_rand", 0.25, "keepout", +1)]
for name, a, b, s, m, sign in TESTS:
    if a not in outcomes or b not in outcomes:
        print(f"| {name} | {a} | {b} | ×{s:g} | {m} | missing | | | |")
        continue
    d, lo, hi = boot_diff(seed_rates(a, s, m), seed_rates(b, s, m), rng)
    bb, cc, p = mcnemar(a, b, s, m)
    ok = lo > 0 if sign > 0 else hi < 0
    print(f"| {name} | {a} | {b} | ×{s:g} | {m} | {100 * d:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
          f"{bb} / {cc}, p = {p:.3g} | {'yes' if ok else 'no'} |")

if all(t in outcomes for t in ("mean_cov", "mean_cov_nis_rand", "oracle")):
    a, n, o = (seed_rates(t, 0.25, "keepout") for t in ("mean_cov", "mean_cov_nis_rand", "oracle"))
    ia, i_n, io = (rng.integers(0, len(x), (N_BOOT, len(x))) for x in (a, n, o))
    num, den = a[ia].mean(1) - n[i_n].mean(1), a[ia].mean(1) - o[io].mean(1)
    valid = den > 0
    frac = num[valid] / den[valid]
    point = (a.mean() - n.mean()) / (a.mean() - o.mean()) if a.mean() > o.mean() else float("nan")
    print(f"\n**H3 recovered fraction** (KO(mean_cov) − KO(mean_cov_nis_rand)) / (KO(mean_cov) − KO(oracle)) at ×0.25: "
          f"{point:.2f}, 95% CI [{np.percentile(frac, 2.5):.2f}, {np.percentile(frac, 97.5):.2f}] "
          f"({valid.mean() * 100:.1f}% of resamples with a positive denominator). Pre-registered threshold: 0.5.")
