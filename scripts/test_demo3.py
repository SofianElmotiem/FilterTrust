"""Pre-registered tests of demo 3, stage 3 (docs/experiment_log.md, 2026-11-08 demo 3 plan).

    env -u PYTHONPATH .venv/bin/python scripts/test_demo3.py results/demo3/main

Expects RUN_ROOT/{A,B,C,D} (ros2/run_demo3.sh output). Per condition: legs with a keep-out entry and
legs through the passage, counted by scripts/analyze_demo3.py. Tests are one-sided Fisher exact,
alpha 0.05:
  D1  keep-out  B < A
  D2  passage   C > B
  D3  keep-out  C > B
  D4  passage   D < C
"""

import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_demo3 import legs_of  # noqa: E402

TESTS = [("D1", "keepout", "A", "B"), ("D2", "passage", "C", "B"),
         ("D3", "keepout", "C", "B"), ("D4", "passage", "C", "D")]   # (name, count, higher, lower)


def fisher_greater(x1: int, n1: int, x2: int, n2: int) -> float:
    """One-sided Fisher exact p for 'rate in group 1 > rate in group 2': P(X >= x1), X hypergeometric."""
    k, n = x1 + x2, n1 + n2
    return sum(comb(n1, x) * comb(n2, k - x) for x in range(x1, min(n1, k) + 1)) / comb(n, k)


def main() -> None:
    root = Path(sys.argv[1])
    cnt = {}
    for c in "ABCD":
        R = legs_of(root / c)
        cnt[c] = {"n": len(R), "keepout": sum(r["keepout"] for r in R),
                  "passage": sum(r["route"] == "passage" for r in R)}
    print("| condition | legs | keep-out | passage |\n|---|---|---|---|")
    for c, v in cnt.items():
        print(f"| {c} | {v['n']} | {v['keepout']} | {v['passage']} |")
    print("\n| test | count | hypothesis | counts | one-sided p | supported (p < 0.05) |\n|---|---|---|---|---|---|")
    for name, what, hi, lo in TESTS:
        h, l = cnt[hi], cnt[lo]
        p = fisher_greater(h[what], h["n"], l[what], l["n"])
        hyp = f"{lo} < {hi}" if name in ("D1", "D4") else f"{hi} > {lo}"
        print(f"| {name} | {what} | {hyp} | {hi} {h[what]}/{h['n']}, {lo} {l[what]}/{l['n']} | {p:.4f} | "
              f"{'yes' if p < 0.05 else 'no'} |")


if __name__ == "__main__":
    assert abs(fisher_greater(7, 8, 1, 8) - 65 / 12870) < 1e-12   # hand-computed check
    assert fisher_greater(0, 8, 0, 8) == 1.0
    main()
