"""Analysis of the classical baseline (plan in docs/experiment_log.md, 2026-11-08).

    env -u PYTHONPATH .venv/bin/python scripts/analyze_classical.py results/classical/test.csv

Unit: episode (deterministic planner). Paired bootstrap over episodes, 10,000 resamples, 95%
percentile CI, rng 0, stratified by level when levels are pooled. Exact McNemar as a check.
"""

import csv
import sys
from collections import defaultdict
from math import comb

import numpy as np

GATE = (7, 8, 9)
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
VARIANTS = ("classic_mean", "classic_cov", "classic_cov_nis")
METRICS = ("success", "keepout", "collision", "timeout")


def load(path):
    data = defaultdict(dict)   # (level, variant, scale) -> {episode: row}
    with open(path) as f:
        for r in csv.DictReader(f):
            data[(int(r["level"]), r["variant"], float(r["test_scale"]))][int(r["episode"])] = r
    return data


def paired(data, levels, a, b, metric):
    """Per-level paired arrays (A, B) over shared episodes; a, b = (variant, scale)."""
    out = []
    for lv in levels:
        A, B = data[(lv, *a)], data[(lv, *b)]
        eps = sorted(set(A) & set(B))
        out.append((np.array([int(A[e][metric]) for e in eps]), np.array([int(B[e][metric]) for e in eps])))
    return out


def boot(strata, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.concatenate([x - y for x, y in strata])
    est = 100 * d.mean()
    res = np.zeros(n_boot)
    sizes = [len(x) for x, _ in strata]
    for x, y in strata:
        diff = x - y
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        res += diff[idx].sum(axis=1)
    res = 100 * res / sum(sizes)
    return est, np.percentile(res, 2.5), np.percentile(res, 97.5)


def mcnemar(strata):
    x = np.concatenate([s[0] for s in strata])
    y = np.concatenate([s[1] for s in strata])
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
    return b, c, p


def rate(data, levels, v, s, metric, cond=None):
    vals = [int(r[metric]) for lv in levels for r in data[(lv, v, s)].values() if cond is None or cond(r)]
    return 100 * np.mean(vals) if vals else float("nan"), len(vals)


def main(path):
    data = load(path)
    print("# Classical baseline\n")
    for name, levels in (("level 4", (4,)), ("level 7", (7,)), ("level 8", (8,)), ("level 9", (9,)), ("gate (7 to 9 pooled)", GATE)):
        print(f"## {name}\n")
        for metric in METRICS:
            print(f"{metric} (%)\n")
            print("| variant | " + " | ".join(f"×{s:g}" for s in SCALES) + " |")
            print("|---|" + "---|" * len(SCALES))
            for v in VARIANTS:
                print(f"| {v} | " + " | ".join(f"{rate(data, levels, v, s, metric)[0]:.1f}" for s in SCALES) + " |")
            print()
        if levels[0] != 4:
            print("gap use, shadow / no shadow (%), ×1 and ×0.25\n")
            for v in VARIANTS:
                cells = []
                for s in (1.0, 0.25):
                    sh = rate(data, levels, v, s, "used_gap", lambda r: r["gap_shadowed"] == "1")
                    ns = rate(data, levels, v, s, "used_gap", lambda r: r["gap_shadowed"] == "0")
                    cells.append(f"×{s:g}: {sh[0]:.1f} / {ns[0]:.1f} (n = {sh[1]} / {ns[1]})")
                print(f"- {v}: " + "; ".join(cells))
            print()

    tests = [
        ("C1", GATE, ("classic_cov", 1.0), ("classic_mean", 1.0), "success"),
        ("C2", (4,), ("classic_cov", 1.0), ("classic_mean", 1.0), "success"),
        ("C3", GATE, ("classic_cov", 0.25), ("classic_cov", 1.0), "keepout"),
        ("C4", GATE, ("classic_cov", 0.25), ("classic_cov_nis", 0.25), "keepout"),
    ]
    print("## Pre-registered tests (A − B, pp; supported if the 95% CI excludes 0 above)\n")
    print("| test | levels | A | B | metric | A − B | 95% CI | McNemar b / c, p | supported |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, levels, a, b, metric in tests:
        st = paired(data, levels, a, b, metric)
        est, lo, hi = boot(st)
        bb, cc, p = mcnemar(st)
        lv = "7 to 9" if levels == GATE else str(levels[0])
        print(f"| {name} | {lv} | {a[0]} ×{a[1]:g} | {b[0]} ×{b[1]:g} | {metric} | {est:+.1f} | "
              f"[{lo:+.1f}, {hi:+.1f}] | {bb} / {cc}, p = {p:.3g} | {'yes' if lo > 0 else 'no'} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/classical/test.csv")
