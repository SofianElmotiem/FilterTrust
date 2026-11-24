"""Re-analysis with the route classification (post hoc; plan: docs/experiment_log.md, 2026-11-23).

    env -u PYTHONPATH .venv/bin/python scripts/analyze_routes.py > results/routes_summary.md

Gap attempt = route gap_through or gap_fail. Rates are percentages of all episodes in the condition (undecided
episodes stay in the denominator). Tests: seed is the unit, difference of means over seeds, 95% percentile
bootstrap resampling seeds within each group, 10,000 resamples, a fresh rng(0) per test.
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
N_BOOT = 10_000
ATTEMPT = {"gap_through", "gap_fail"}
AROUND = {"around", "around_fail"}


def load(run_dir: Path, scale=1.0):
    f = run_dir / "routes_eval.csv"
    if not f.exists():
        f = run_dir / "routes_calib.csv"
    return [r for r in csv.DictReader(f.open()) if float(r["test_scale"]) == scale]


def rate(rows, cond, key="route"):
    sel = [r for r in rows if cond(r)]
    return 100 * np.mean([r[key] in ATTEMPT for r in sel]) if sel else float("nan"), len(sel)


def old_rate(rows, cond):
    sel = [r for r in rows if cond(r)]
    return 100 * np.mean([int(r["used_gap"]) for r in sel]) if sel else float("nan")


SH = lambda r: r["gap_shadowed"] == "1"     # noqa: E731
NS = lambda r: r["gap_shadowed"] == "0"     # noqa: E731


def seeds(group: Path):
    return sorted(p for p in group.glob("seed*") if (p / "routes_eval.csv").exists() or (p / "routes_calib.csv").exists())


def per_seed(group: Path, fn, scale=1.0):
    return np.array([fn(load(s, scale)) for s in seeds(group)])


def between(a, b):
    rng = np.random.default_rng(0)
    bs = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1) - b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
    return a.mean() - b.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def diff_of_diffs(a1, b1, a2, b2):
    rng = np.random.default_rng(0)
    bm = lambda x: x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)  # noqa: E731
    bs = (bm(a1) - bm(b1)) - (bm(a2) - bm(b2))
    return (a1.mean() - b1.mean()) - (a2.mean() - b2.mean()), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


att_sh = lambda rows: rate(rows, SH)[0]                       # noqa: E731
att_D = lambda rows: rate(rows, NS)[0] - rate(rows, SH)[0]    # noqa: E731
old_sh = lambda rows: old_rate(rows, SH)                      # noqa: E731
old_D = lambda rows: old_rate(rows, NS) - old_rate(rows, SH)  # noqa: E731


def describe(name, rows):
    ra, n_sh = rate(rows, SH)
    rn, n_ns = rate(rows, NS)
    und = 100 * np.mean([r["route"] in ("none", "other") for r in rows if SH(r)])
    s05, s15 = rate(rows, SH, "route_05")[0], rate(rows, SH, "route_15")[0]
    att = [r for r in rows if SH(r) and r["route"] in ATTEMPT]
    fail = sum(r["route"] == "gap_fail" for r in att)
    print(f"| {name} | {old_rate(rows, SH):.1f} / {old_rate(rows, NS):.1f} | {ra:.1f} / {rn:.1f} | "
          f"{s05:.1f} / {s15:.1f} | {und:.1f} | {fail} of {len(att)} ({100 * fail / max(1, len(att)):.1f}) | "
          f"{n_sh} / {n_ns} |")


def main():
    # the post hoc re-analysis covers experiments 1 to 6; experiments 7 and 8 planned the route classification
    # themselves and are analysed by scripts/analyze_curriculum.py and scripts/analyze_nis_rand.py
    files = [f for f in ROOT.glob("results/**/routes_*.csv") if not {"exp7", "exp8", "audit"} & set(f.parts)]
    cl = list(csv.DictReader((ROOT / "results/classical/routes_test.csv").open()))
    allrows = [r for f in files for r in csv.DictReader(f.open())]
    print("# Route re-analysis (post hoc)\n")
    print(f"Episodes re-run: {len(allrows)}; reproduction mismatches: "
          f"{sum(r['match'] == '0' for r in allrows)}\n")
    crossed = [r for r in allrows if r["crossed"] == "1"]
    agree = Counter((r["route"] == "gap_through", r["used_gap"] == "1") for r in crossed)
    print("Agreement among episodes that cross the wall line (gap_through, used_gap): "
          + ", ".join(f"{k}: {v}" for k, v in sorted(agree.items())) + "\n")
    print("Routes, all episodes: " + ", ".join(f"{k} {v}" for k, v in Counter(r["route"] for r in allrows).most_common()) + "\n")

    print("## Gap use (old) against gap attempt (new), ×1, % of episodes\n")
    print("| group | old: shadow / no shadow | attempt: shadow / no shadow | attempt in shadow at 0.5 / 1.5 m | "
          "undecided in shadow | attempts in shadow ending in the wall | n shadow / no shadow |")
    print("|---|---|---|---|---|---|---|")
    for v in ("oracle", "mean", "mean_cov"):
        rows = [r for lv in (7, 8, 9) for s in seeds(ROOT / f"results/calib_gate/level{lv}/{v}") for r in load(s)]
        describe(f"exp 3, levels 7–9 pooled, {v}", rows)
    rows = [r for v in ("mean", "mean_cov") for lv in (7, 8, 9)
            for s in seeds(ROOT / f"results/calib_gate/level{lv}/{v}") for r in load(s)]
    describe("exp 3, levels 7–9 pooled, mean and mean_cov", rows)
    for v in ("classic_mean", "classic_cov"):
        describe(f"exp 3, levels 7–9 pooled, {v}", [r for r in cl if r["variant"] == v])
    rows = [r for v in ("mean", "mean_both", "mean_both_nis") for s in seeds(ROOT / f"results/both/level8/{v}")
            for r in load(s)]
    describe("exp 5, all three variants", rows)
    for exp, base, vs in (("exp 4", "results/infl/level8", ("mean", "mean_infl", "mean_infl_nis")),
                          ("exp 5", "results/both/level8", ("mean", "mean_both", "mean_both_nis")),
                          ("exp 6 N", "results/exp6/K10_T800_S50/level8", ("mean", "mean_cov")),
                          ("exp 6 P", "results/exp6/K50_T400_S90/level8", ("mean", "mean_cov"))):
        for v in vs:
            describe(f"{exp}, {v}", [r for s in seeds(ROOT / base / v) for r in load(s)])
    print()

    print("## Tests recomputed with the gap-attempt rate, ×1 (pp)\n")
    print("| test | quantity | reported measure | attempt measure | outcome with attempt |")
    print("|---|---|---|---|---|")
    g = lambda p: ROOT / p  # noqa: E731
    for name, q, a, b in (("exp 4 R2", "shadowed: mean − mean_infl", "results/infl/level8/mean", "results/infl/level8/mean_infl"),
                          ("exp 5 F1", "shadowed: mean − mean_both", "results/both/level8/mean", "results/both/level8/mean_both")):
        o = between(per_seed(g(a), old_sh), per_seed(g(b), old_sh))
        n = between(per_seed(g(a), att_sh), per_seed(g(b), att_sh))
        print(f"| {name} | {q} | {o[0]:+.1f} [{o[1]:+.1f}, {o[2]:+.1f}] | {n[0]:+.1f} [{n[1]:+.1f}, {n[2]:+.1f}] | "
              f"{'supported' if n[1] > 0 else 'not supported'} |")
    P, N = "results/exp6/K50_T400_S90/level8", "results/exp6/K10_T800_S50/level8"
    for name, cell in (("exp 6 E1", P), ("exp 6 E2", N)):
        o = between(per_seed(g(f"{cell}/mean_cov"), old_D), per_seed(g(f"{cell}/mean"), old_D))
        n = between(per_seed(g(f"{cell}/mean_cov"), att_D), per_seed(g(f"{cell}/mean"), att_D))
        verdict = ("supported" if n[1] > 0 else "not supported") if name.endswith("E1") else \
            ("consistent with no use" if n[1] <= 0 else "use shown")
        print(f"| {name} | U = D(mean_cov) − D(mean) | {o[0]:+.1f} [{o[1]:+.1f}, {o[2]:+.1f}] | "
              f"{n[0]:+.1f} [{n[1]:+.1f}, {n[2]:+.1f}] | {verdict} |")
    args_old = [per_seed(g(f"{c}/{v}"), old_D) for c in (P, N) for v in ("mean_cov", "mean")]
    args_new = [per_seed(g(f"{c}/{v}"), att_D) for c in (P, N) for v in ("mean_cov", "mean")]
    o, n = diff_of_diffs(*args_old), diff_of_diffs(*args_new)
    print(f"| exp 6 E3 | U(P) − U(N) | {o[0]:+.1f} [{o[1]:+.1f}, {o[2]:+.1f}] | "
          f"{n[0]:+.1f} [{n[1]:+.1f}, {n[2]:+.1f}] | {'supported' if n[1] > 0 else 'not supported'} |")
    print("\nThe reported measure is recomputed here from used_gap with this script's bootstrap; it should equal the "
          "reported values (exp 4 R2 +71.5, exp 5 F1 +1.5, exp 6 E1 +2.5, E2 −2.0, E3 +4.6).")


if __name__ == "__main__":
    main()
