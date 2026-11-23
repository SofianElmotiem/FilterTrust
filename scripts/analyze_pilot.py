"""Analyse pilot P1 exactly as fixed in docs/experiment_log.md (2026-11-17).

    env -u PYTHONPATH .venv/bin/python scripts/analyze_pilot.py results/pilot

Per cell (keep-out reward x time limit x gap-shadow probability) and seed: rates on the 200 calibration
episodes at x1. Covariance use = shadowed-gap use of mean minus mean_cov, per seed (200 with 200, 201 with 201).
Signal: use >= 15 pp for both seeds and mean_cov success >= 60% for both seeds. Pilot only; no intervals.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
SEEDS = (200, 201)


def rates(f):
    rows = list(csv.DictReader(f.open()))
    sh = [r for r in rows if r["gap_shadowed"] == "1"]
    ns = [r for r in rows if r["gap_shadowed"] == "0"]
    pct = lambda rs, k: 100 * sum(int(r[k]) for r in rs) / len(rs) if rs else float("nan")  # noqa: E731
    return dict(success=pct(rows, "success"), keepout=pct(rows, "keepout"), timeout=pct(rows, "timeout"),
                gap_sh=pct(sh, "used_gap"), gap_ns=pct(ns, "used_gap"), n_sh=len(sh))


print(f"# Pilot P1, {ROOT}\n")
print("Calibration episodes (200 per run), x1. Pilot only: two seeds, no intervals.\n")
print("| cell | variant | seed | success | keep-out | timeout | gap use, shadow (n) | gap use, no shadow |")
print("|---|---|---|---|---|---|---|---|")
signal = {}
for cell in sorted(d for d in ROOT.iterdir() if d.is_dir() and d.name.startswith("K")):
    r = {}
    for v in ("mean", "mean_cov"):
        for s in SEEDS:
            f = cell / "level8" / v / f"seed{s}" / "calib.csv"
            if f.exists():
                r[v, s] = rates(f)
                x = r[v, s]
                print(f"| {cell.name} | {v} | {s} | {x['success']:.1f} | {x['keepout']:.1f} | {x['timeout']:.1f} | "
                      f"{x['gap_sh']:.1f} ({x['n_sh']}) | {x['gap_ns']:.1f} |")
    if all((v, s) in r for v in ("mean", "mean_cov") for s in SEEDS):
        use = [r["mean", s]["gap_sh"] - r["mean_cov", s]["gap_sh"] for s in SEEDS]
        ok = all(u >= 15 for u in use) and all(r["mean_cov", s]["success"] >= 60 for s in SEEDS)
        signal[cell.name] = (use, [r["mean_cov", s]["success"] for s in SEEDS], ok)
    else:
        signal[cell.name] = None

print("\n## Covariance use per cell (shadowed-gap use, mean − mean_cov, per seed)\n")
print("| cell | use seed 200 | use seed 201 | mean_cov success 200 / 201 | signal |")
print("|---|---|---|---|---|")
for c, s in signal.items():
    if s is None:
        print(f"| {c} | incomplete | | | |")
        continue
    (u0, u1), (a0, a1), ok = s
    print(f"| {c} | {u0:+.1f} | {u1:+.1f} | {a0:.1f} / {a1:.1f} | {'YES' if ok else 'no'} |")
n_yes = sum(1 for s in signal.values() if s and s[2])
print(f"\nCells with a signal: {n_yes} of {len(signal)}")
