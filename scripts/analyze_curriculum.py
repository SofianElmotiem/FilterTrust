"""Analyse experiment 7 (curriculum) exactly as fixed in docs/experiment_log.md (2026-11-23).

    env -u PYTHONPATH .venv/bin/python scripts/analyze_curriculum.py results/exp7/level8

Seed = unit. Gap attempt = route gap_through or gap_fail (scripts/eval_routes.py). Per seed D = attempt rate
without shadow - attempt rate with shadow; U = mean_seeds D(mean_cov) - mean_seeds D(mean). Between variants:
difference of means over seeds, 95% percentile bootstrap resampling seeds within each variant; across scales of
one variant: paired by seed. 10,000 resamples, a fresh rng(0) per test.
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
VARIANTS = ("mean", "mean_cov", "mean_cov_nis")
SCALES = (1.0, 0.25)
N_BOOT = 10_000
ATTEMPT = {"gap_through", "gap_fail"}


def seed_stats(run: Path) -> dict:
    out = {}
    rows = list(csv.DictReader((run / "routes_eval.csv").open()))
    for s in SCALES:
        sub = [r for r in rows if float(r["test_scale"]) == s]
        sh = [r["route"] in ATTEMPT for r in sub if r["gap_shadowed"] == "1"]
        ns = [r["route"] in ATTEMPT for r in sub if r["gap_shadowed"] == "0"]
        d = {m: 100 * np.mean([int(r[m]) for r in sub]) for m in ("success", "keepout", "timeout")}
        d.update(att_sh=100 * np.mean(sh), att_ns=100 * np.mean(ns), n=len(sub), n_sh=len(sh), n_ns=len(ns),
                 match=all(r["match"] == "1" for r in sub))
        d["D"] = d["att_ns"] - d["att_sh"]
        out[s] = d
    return out


data = {v: [seed_stats(p) for p in sorted((ROOT / v).glob("seed*")) if (p / "routes_eval.csv").exists()]
        for v in VARIANTS}


def arr(v, s, k):
    return np.array([d[s][k] for d in data[v]])


def between(a, b):
    rng = np.random.default_rng(0)
    bs = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1) - b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
    return a.mean() - b.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def paired(a, b):
    rng = np.random.default_rng(0)
    d = a - b
    bs = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


print(f"# Experiment 7 (curriculum), {ROOT}\n")
print("Seeds: " + ", ".join(f"{v} {len(data[v])}" for v in VARIANTS))
print("Route re-run matches eval.csv in every episode: "
      + ("yes" if all(d[s]["match"] for v in VARIANTS for d in data[v] for s in SCALES) else "NO") + "\n")
print("## Descriptive, mean over seeds (min to max), %\n")
print("| variant | scale | success | keep-out | timeout | attempt, shadow | attempt, no shadow | D |")
print("|---|---|---|---|---|---|---|---|")
for v in VARIANTS:
    for s in SCALES:
        if not data[v]:
            continue
        cells = [f"{arr(v, s, k).mean():.1f} ({arr(v, s, k).min():.1f} to {arr(v, s, k).max():.1f})"
                 for k in ("success", "keepout", "timeout", "att_sh", "att_ns", "D")]
        print(f"| {v} | ×{s:g} | " + " | ".join(cells) + " |")
if data["mean"]:
    print(f"\nEpisodes per seed at ×1 with / without shadow: {data['mean'][0][1.0]['n_sh']} / "
          f"{data['mean'][0][1.0]['n_ns']}\n")

print("## Preconditions (success at ×1, mean over seeds, >= 60%)\n")
ok = {}
for v in ("mean_cov", "mean_cov_nis"):
    m = arr(v, 1.0, "success").mean() if data[v] else float("nan")
    ok[v] = m >= 60.0
    print(f"- {v}: {m:.1f}%: {'met' if ok[v] else 'NOT met'}")
print()

print("## Pre-registered tests (pp; supported if the 95% CI lies above 0)\n")
print("| test | quantity | estimate | 95% CI | supported | interpretable |")
print("|---|---|---|---|---|---|")
res = {}
tests = [("C1", "U = D(mean_cov) − D(mean), ×1", between(arr("mean_cov", 1.0, "D"), arr("mean", 1.0, "D")),
          ok["mean_cov"]),
         ("C2", "keep-out(mean) − keep-out(mean_cov), ×1",
          between(arr("mean", 1.0, "keepout"), arr("mean_cov", 1.0, "keepout")), ok["mean_cov"])]
for name, q, (e, lo, hi), interp in tests:
    res[name] = lo > 0 and interp
    print(f"| {name} | {q} | {e:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {'yes' if lo > 0 else 'no'} | "
          f"{'yes' if interp else 'no'} |")
e, lo, hi = paired(arr("mean_cov", 0.25, "keepout"), arr("mean_cov", 1.0, "keepout"))
interp3 = ok["mean_cov"] and res["C1"]
print(f"| C3 | keep-out(mean_cov) ×0.25 − ×1 | {e:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {'yes' if lo > 0 else 'no'} | "
      f"{'yes' if interp3 else 'no'} |")
e, lo, hi = between(arr("mean_cov", 0.25, "keepout"), arr("mean_cov_nis", 0.25, "keepout"))
interp4 = interp3 and ok["mean_cov_nis"]
print(f"| C4 | keep-out(mean_cov) − keep-out(mean_cov_nis), ×0.25 | {e:+.1f} | [{lo:+.1f}, {hi:+.1f}] | "
      f"{'yes' if lo > 0 else 'no'} | {'yes' if interp4 else 'no'} |")
