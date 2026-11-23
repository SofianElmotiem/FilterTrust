"""Analyse experiment 5 exactly as fixed in docs/experiment_log.md (2026-11-17).

    env -u PYTHONPATH .venv/bin/python scripts/analyze_both.py results/both/level8

Same statistics as scripts/analyze_infl.py (experiment 4): seed = unit; between variants, difference of
means over seeds with a 95% percentile bootstrap resampling seeds within each variant (10,000, rng 0); within a
variant across scales, paired by seed; exact McNemar over paired seed-episodes as a check (not for gap use).

Precondition (learnability), on point estimates at x1: a variant 'learns the task' if its mean success is at
least 60% and at most 10 pp below that of mean. P1 (mean_both) is needed to interpret F1 to F3, P2
(mean_both_nis) and P1 to interpret F4. The tests are computed and reported either way.
"""

import csv
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
METRICS = ("success", "keepout", "collision", "timeout")
ORDER = ["mean", "mean_both", "mean_both_nis"]
N_BOOT = 10_000
ep = defaultdict(lambda: defaultdict(dict))      # tag -> seed -> scale -> metric -> array
gap = defaultdict(lambda: defaultdict(dict))     # tag -> seed -> scale -> (shadow rate, no-shadow rate)
for f in sorted(ROOT.glob("*/seed*/eval.csv")):
    tag, seed = f.parent.parent.name, int(f.parent.name[4:])
    rows = sorted(csv.DictReader(f.open()), key=lambda r: (float(r["test_scale"]), int(r["episode"])))
    for s in SCALES:
        sub = [r for r in rows if float(r["test_scale"]) == s]
        ep[tag][seed][s] = {m: np.array([int(r[m]) for r in sub]) for m in METRICS}
        sh = [int(r["used_gap"]) for r in sub if r["gap_shadowed"] == "1"]
        ns = [int(r["used_gap"]) for r in sub if r["gap_shadowed"] == "0"]
        gap[tag][seed][s] = (np.mean(sh), np.mean(ns))
tags = [t for t in ORDER if t in ep]
rng = np.random.default_rng(0)


def per_seed(t, s, m):
    if m == "gap_shadow":
        return np.array([gap[t][sd][s][0] for sd in sorted(gap[t])])
    if m == "gap_noshadow":
        return np.array([gap[t][sd][s][1] for sd in sorted(gap[t])])
    return np.array([ep[t][sd][s][m].mean() for sd in sorted(ep[t])])


def between(a, b):
    est = a.mean() - b.mean()
    bs = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1) - b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
    return 100 * est, 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def paired(a, b):
    d = a - b
    bs = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def mcnemar(ta, sa, tb, sb, m):
    x = np.concatenate([ep[ta][sd][sa][m] for sd in sorted(ep[ta])])
    y = np.concatenate([ep[tb][sd][sb][m] for sd in sorted(ep[tb])])
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    n = b + c
    return b, c, 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


print(f"# Experiment 5, {ROOT}\n")
print("Seeds: " + ", ".join(f"{t} {len(ep[t])}" for t in tags) + "\n")
for m in METRICS + ("gap_shadow", "gap_noshadow"):
    print(f"## {m} (%), mean over seeds (min to max)\n")
    print("| variant | " + " | ".join(f"×{s:g}" for s in SCALES) + " |")
    print("|---|" + "---|" * len(SCALES))
    for t in tags:
        cells = []
        for s in SCALES:
            v = 100 * per_seed(t, s, m)
            cells.append(f"{v.mean():.1f} ({v.min():.1f} to {v.max():.1f})")
        print(f"| {t} | " + " | ".join(cells) + " |")
    print()

print("## Precondition: does the variant learn the task? (success at ×1, point estimates)\n")
ok = {}
if "mean" in ep:
    s_mean = 100 * per_seed("mean", 1.0, "success").mean()
    for name, t in (("P1", "mean_both"), ("P2", "mean_both_nis")):
        if t not in ep:
            print(f"- {name} {t}: missing")
            ok[t] = False
            continue
        s_t = 100 * per_seed(t, 1.0, "success").mean()
        ok[t] = s_t >= 60.0 and s_t >= s_mean - 10.0
        print(f"- {name} {t}: success {s_t:.1f}% against mean {s_mean:.1f}% "
              f"(need >= 60% and >= {s_mean - 10.0:.1f}%): {'met' if ok[t] else 'NOT met'}")
print()

tests = [
    ("F1", "gap use in shadow: mean − mean_both, ×1", "between", ("mean", 1.0), ("mean_both", 1.0), "gap_shadow"),
    ("F2", "KO(mean) − KO(mean_both), ×1", "between", ("mean", 1.0), ("mean_both", 1.0), "keepout"),
    ("F3", "KO(mean_both) ×0.25 − ×1", "paired", ("mean_both", 0.25), ("mean_both", 1.0), "keepout"),
    ("F4", "KO(mean_both) − KO(mean_both_nis), ×0.25", "between", ("mean_both", 0.25), ("mean_both_nis", 0.25), "keepout"),
]
needs = {"F1": ["mean_both"], "F2": ["mean_both"], "F3": ["mean_both"], "F4": ["mean_both", "mean_both_nis"]}
print("## Pre-registered tests (supported if the 95% CI excludes 0 above)\n")
print("| test | comparison | A − B (pp) | 95% CI | McNemar b / c, p | supported | interpretable (precondition) |")
print("|---|---|---|---|---|---|---|")
for name, desc, kind, a, b, m in tests:
    if a[0] not in ep or b[0] not in ep:
        print(f"| {name} | {desc} | missing | | | | |")
        continue
    xa, xb = per_seed(*a, m), per_seed(*b, m)
    est, lo, hi = (between if kind == "between" else paired)(xa, xb)
    mc = "n/a" if m.startswith("gap") else "{} / {}, p = {:.3g}".format(*mcnemar(a[0], a[1], b[0], b[1], m))
    interp = "yes" if all(ok.get(t, False) for t in needs[name]) else "no"
    print(f"| {name} | {desc} | {est:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {mc} | {'yes' if lo > 0 else 'no'} | {interp} |")
