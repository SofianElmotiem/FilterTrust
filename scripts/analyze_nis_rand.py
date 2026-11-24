"""Analyse experiment 8 (NIS policy with randomized mis-tuning) exactly as fixed in docs/experiment_log.md
(2026-11-24).

    env -u PYTHONPATH .venv/bin/python scripts/analyze_nis_rand.py results/exp7/level8 results/exp8/level8

Compares mean_cov_nis_rand (experiment 8) with mean_cov_nis and mean_cov (experiment 7), same setting and the
same 800 test episodes. Seed = unit; between variants: difference of means over seeds, 95% percentile bootstrap
resampling seeds within each variant; within a variant across scales: paired by seed. 10,000 resamples, a fresh
rng(0) per test.
"""

import csv
import sys
from pathlib import Path

import numpy as np

EXP7, EXP8 = Path(sys.argv[1]), Path(sys.argv[2])
GROUPS = {"mean_cov": EXP7 / "mean_cov", "mean_cov_nis": EXP7 / "mean_cov_nis",
          "mean_cov_nis_rand": EXP8 / "mean_cov_nis_rand"}
SCALES = (1.0, 0.25)
N_BOOT = 10_000
ATTEMPT = {"gap_through", "gap_fail"}


def seed_stats(run: Path) -> dict:
    out = {}
    rows = list(csv.DictReader((run / "routes_eval.csv").open()))
    for s in SCALES:
        sub = [r for r in rows if float(r["test_scale"]) == s]
        d = {m: 100 * np.mean([int(r[m]) for r in sub]) for m in ("success", "keepout", "timeout")}
        d["att_sh"] = 100 * np.mean([r["route"] in ATTEMPT for r in sub if r["gap_shadowed"] == "1"])
        d["att_ns"] = 100 * np.mean([r["route"] in ATTEMPT for r in sub if r["gap_shadowed"] == "0"])
        d["match"] = all(r["match"] == "1" for r in sub)
        out[s] = d
    return out


data = {g: [seed_stats(p) for p in sorted(d.glob("seed*")) if (p / "routes_eval.csv").exists()]
        for g, d in GROUPS.items()}


def arr(g, s, k):
    return np.array([d[s][k] for d in data[g]])


def drop(g, k="success"):
    """Per seed: value at x1 minus value at x0.25."""
    return arr(g, 1.0, k) - arr(g, 0.25, k)


def between(a, b):
    rng = np.random.default_rng(0)
    bs = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1) - b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
    return a.mean() - b.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def paired(d):
    rng = np.random.default_rng(0)
    bs = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


print(f"# Experiment 8 (NIS policy, randomized mis-tuning), {EXP8} against {EXP7}\n")
print("Seeds: " + ", ".join(f"{g} {len(data[g])}" for g in GROUPS))
print("Route re-run matches eval.csv in every episode: "
      + ("yes" if all(d[s]["match"] for g in GROUPS for d in data[g] for s in SCALES) else "NO") + "\n")
print("## Descriptive, mean over seeds (min to max), %\n")
print("| variant | scale | success | keep-out | timeout | attempt, shadow | attempt, no shadow |")
print("|---|---|---|---|---|---|---|")
for g in GROUPS:
    for s in SCALES:
        if data[g]:
            cells = [f"{arr(g, s, k).mean():.1f} ({arr(g, s, k).min():.1f} to {arr(g, s, k).max():.1f})"
                     for k in ("success", "keepout", "timeout", "att_sh", "att_ns")]
            print(f"| {g} | ×{s:g} | " + " | ".join(cells) + " |")
print()

print("## Precondition (mean_cov_nis_rand success at ×1, mean over seeds, >= 60%)\n")
m = arr("mean_cov_nis_rand", 1.0, "success").mean()
ok = bool(m >= 60.0)
print(f"- mean_cov_nis_rand: {m:.1f}%: {'met' if ok else 'NOT met'}\n")

print("## Pre-registered tests (pp; supported if the 95% CI lies above 0)\n")
print("| test | quantity | estimate | 95% CI | supported |")
print("|---|---|---|---|---|")
tests = [
    ("R1", "keep-out(mean_cov_nis) − keep-out(mean_cov_nis_rand), ×0.25",
     between(arr("mean_cov_nis", 0.25, "keepout"), arr("mean_cov_nis_rand", 0.25, "keepout"))),
    ("R2", "success drop ×1 − ×0.25: mean_cov_nis − mean_cov_nis_rand",
     between(drop("mean_cov_nis"), drop("mean_cov_nis_rand"))),
]
sup = {}
for name, q, (e, lo, hi) in tests:
    sup[name] = lo > 0
    print(f"| {name} | {q} | {e:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {'yes' if lo > 0 else 'no'} |")
print()
print("## Descriptive intervals (not tests)\n")
for g in GROUPS:
    for k in ("success", "keepout"):
        e, lo, hi = paired(drop(g, k))
        print(f"- {g}, {k} ×1 − ×0.25, paired by seed: {e:+.1f} [{lo:+.1f}, {hi:+.1f}]")
e, lo, hi = between(arr("mean_cov_nis_rand", 0.25, "keepout"), arr("mean_cov", 0.25, "keepout"))
print(f"- keep-out at ×0.25, mean_cov_nis_rand − mean_cov: {e:+.1f} [{lo:+.1f}, {hi:+.1f}]")
print()
answer = ("randomized training removes the fragility" if ok and sup["R1"] and sup["R2"] else
          "not learned with randomized training" if not ok else "fragility not shown to be removed")
print(f"**Answer, by the rule fixed in the plan:** {answer}")
