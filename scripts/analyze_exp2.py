"""Analyse the second experiment as fixed in docs/experiment_log.md (2026-11-07).

    env -u PYTHONPATH .venv/bin/python scripts/analyze_exp2.py [results/main]

Unit = seed. Differences between variants: 95% percentile bootstrap, seeds resampled per variant.
Differences between tunings of one variant: seeds resampled as pairs. Exact McNemar as a check.
"""

import csv
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/main") / "level4"
TUNINGS = ((1.0, 1.0), (4.0, 0.25), (0.25, 4.0), (1.0, 0.25), (0.25, 1.0))
T, CAL = (4.0, 0.25), (1.0, 1.0)
METRICS = ("success", "keepout", "collision", "timeout")
ORDER = ["oracle", "mean", "mean_rand", "mean_cov", "mean_cov_rand", "mean_cov_nis", "mean_cov_nis_rand"]
N_BOOT = 10_000

out = defaultdict(lambda: defaultdict(dict))
extra = defaultdict(lambda: defaultdict(list))
for f in sorted(ROOT.glob("*/seed*/eval_tunings.csv")):
    tag, seed = f.parent.parent.name, int(f.parent.name[4:])
    rows = sorted(csv.DictReader(f.open()), key=lambda r: int(r["episode"]))
    for t in TUNINGS:
        sub = [r for r in rows if (float(r["q_scale"]), float(r["r_scale"])) == t]
        out[tag][seed][t] = {m: np.array([int(r[m]) for r in sub]) for m in METRICS}
        extra[tag][t] += [(float(r["mean_nees"]), float(r["mean_pos_error"]), float(r["max_pos_error"])) for r in sub]
tags = [t for t in ORDER if t in out]
rng = np.random.default_rng(0)


def rates(tag, t, m):
    return np.array([out[tag][s][t][m].mean() for s in sorted(out[tag])])


def between(a, b):
    ia, ib = rng.integers(0, len(a), (N_BOOT, len(a))), rng.integers(0, len(b), (N_BOOT, len(b)))
    d = a[ia].mean(1) - b[ib].mean(1)
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def paired(a, b):
    x = a - b
    d = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return x.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def mcnemar(xs, ys):
    x, y = np.concatenate(xs), np.concatenate(ys)
    b, c = int(np.sum((x == 1) & (y == 0))), int(np.sum((x == 0) & (y == 1)))
    p = 1.0 if b + c == 0 else min(1.0, 2 * sum(comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c))
    return b, c, p


print("# Second experiment: unequal filter tunings\n")
print("Tunings are (q, r). Seeds per variant: " + ", ".join(f"{t} {len(out[t])}" for t in tags) + "\n")
for m in METRICS:
    print(f"## {m} rate (%), mean over seeds (min to max)\n")
    print("| variant | " + " | ".join(f"({q:g}, {r:g})" for q, r in TUNINGS) + " |")
    print("|---" * (len(TUNINGS) + 1) + "|")
    for tag in tags:
        cells = [f"{100 * rates(tag, t, m).mean():.1f} ({100 * rates(tag, t, m).min():.1f} to {100 * rates(tag, t, m).max():.1f})" for t in TUNINGS]
        print(f"| {tag} | " + " | ".join(cells) + " |")
    print()

print("## Filter quality per tuning, all episodes of `mean`\n")
print("| tuning | median episode NEES | mean of episode mean pos error (m) | median episode max pos error (m) |")
print("|---|---|---|---|")
for t in TUNINGS:
    e = np.array(extra["mean"][t])
    print(f"| ({t[0]:g}, {t[1]:g}) | {np.median(e[:, 0]):.2f} | {e[:, 1].mean():.3f} | {np.median(e[:, 2]):.3f} |")
print()

print("## Pre-registered tests\n")
print("| test | A | B | metric | A − B (pp) | 95% CI | McNemar b / c, p | supported |")
print("|---|---|---|---|---|---|---|---|")
for name, a, ta, b, tb, m in [("E0a", "mean", T, "mean", CAL, "keepout"), ("E0b", "mean", CAL, "mean", T, "success"),
                              ("E1", "mean_cov", T, "mean", T, "keepout"), ("E2", "mean_cov", T, "mean_cov_nis_rand", T, "keepout"),
                              ("E3", "mean_cov", T, "mean_cov_rand", T, "keepout"), ("E4", "mean_cov_rand", T, "mean_cov_nis_rand", T, "keepout")]:
    x, y = rates(a, ta, m), rates(b, tb, m)
    d, lo, hi = paired(x, y) if a == b else between(x, y)
    seeds = sorted(out[a])
    bb, cc, p = mcnemar([out[a][s][ta][m] for s in seeds], [out[b][s][tb][m] for s in seeds])
    print(f"| {name} | {a} {ta} | {b} {tb} | {m} | {100 * d:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {bb} / {cc}, p = {p:.3g} | {'yes' if lo > 0 else 'no'} |")

a, n, o = (rates(t, T, "keepout") for t in ("mean_cov", "mean_cov_nis_rand", "oracle"))
ia, i_n, io = (rng.integers(0, 5, (N_BOOT, 5)) for _ in range(3))
num, den = a[ia].mean(1) - n[i_n].mean(1), a[ia].mean(1) - o[io].mean(1)
valid = den > 0
point = (a.mean() - n.mean()) / (a.mean() - o.mean()) if a.mean() > o.mean() else float("nan")
print(f"\n**E2 recovered fraction** at (4, 0.25): {point:.2f}, 95% CI [{np.percentile(num[valid] / den[valid], 2.5):.2f}, "
      f"{np.percentile(num[valid] / den[valid], 97.5):.2f}]. Threshold: 0.5.")
