"""Check the gate calibration criterion fixed in docs/experiment_log.md (2026-11-07, experiment 3).

    env -u PYTHONPATH .venv/bin/python scripts/check_calibration_gate.py --level 7 --root results/calib_gate

Reads calib.csv (calibration seeds, filter scale 1.0) of the oracle, mean and mean_cov probes,
seeds 0 to 2, pooled. (a) oracle success >= 85 %; (b) mean_cov success >= mean success + 5 pp,
and an exact two-sided McNemar test over the 600 paired episodes gives p < 0.05.
"""

import argparse
import csv
import sys
from math import comb
from pathlib import Path

SEEDS = (0, 1, 2)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--root", required=True)
    a = p.parse_args()
    base = Path(a.root) / f"level{a.level}"

    def rows(v):
        out = []
        for s in SEEDS:
            r = sorted(csv.DictReader((base / v / f"seed{s}" / "calib.csv").open()), key=lambda x: int(x["episode"]))
            assert all(x["test_scale"] == "1.0" for x in r), "calibration must use filter scale 1.0 only"
            out += r
        return out

    data = {v: rows(v) for v in ("oracle", "mean", "mean_cov")}
    print(f"level {a.level}, seeds {SEEDS}, pooled")
    rate = {}
    for v, r in data.items():
        n = len(r)
        f = lambda k: sum(int(x[k]) for x in r)
        sh = [x for x in r if x["gap_shadowed"] == "1"]
        rate[v] = 100 * f("success") / n
        print(f"  {v:8}: success {f('success')}/{n} = {rate[v]:.1f}%, keep-out {100 * f('keepout') / n:.1f}%, "
              f"collision {100 * f('collision') / n:.1f}%, timeout {100 * f('timeout') / n:.1f}% | used gap: "
              f"shadow {sum(int(x['used_gap']) for x in sh)}/{len(sh)}, no shadow "
              f"{sum(int(x['used_gap']) for x in r if x['gap_shadowed'] == '0')}/{n - len(sh)}")
    x = [int(r["success"]) for r in data["mean_cov"]]
    y = [int(r["success"]) for r in data["mean"]]
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    pval = 1.0 if b + c == 0 else min(1.0, 2 * sum(comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c))
    gap = rate["mean_cov"] - rate["mean"]
    ok_a, ok_b = rate["oracle"] >= 85.0, gap >= 5.0 and pval < 0.05
    print(f"(a) oracle success {rate['oracle']:.1f}% -> {'PASS' if ok_a else 'FAIL'} (need >= 85%)")
    print(f"(b) mean_cov - mean {gap:+.1f} pp, McNemar {b} / {c}, p = {pval:.3g} -> {'PASS' if ok_b else 'FAIL'} "
          f"(need >= 5 pp and p < 0.05)")
    sys.exit(0 if ok_a and ok_b else 1)
