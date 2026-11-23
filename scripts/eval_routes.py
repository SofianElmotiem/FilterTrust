"""Route classification in the gate scenario (plan: docs/experiment_log.md, 2026-11-23).

Re-runs every saved gate run on exactly the episodes of its original evaluation (seeds, scales and episode
count read from the original CSV), records the true trajectory and classifies the route. Writes
routes_eval.csv / routes_calib.csv next to the original file, and results/classical/routes_test.csv for the
classical planners (levels 7 to 9, x1). Every episode is checked against the original row.

    env -u PYTHONPATH .venv/bin/python scripts/eval_routes.py --jobs 7            # everything in the plan
    env -u PYTHONPATH .venv/bin/python scripts/eval_routes.py --only results/both/level8/mean/seed0 --limit 5
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.agents.classical import ClassicConfig, ClassicalPlanner  # noqa: E402
from src.envs.difficulty import level_config, nav_config_from_dict  # noqa: E402
from src.envs.nav_env import NavEnv  # noqa: E402
from src.eval.evaluate import CALIB_SEED_BASE, EVAL_SEED_BASE, load_run, run_episode  # noqa: E402

CHECK = ("success", "keepout", "timeout", "steps", "used_gap", "gap_shadowed")
THRESHOLDS = (0.5, 1.0, 1.5)          # gap_fail threshold beyond w/2 [m]; 1.0 is the primary one
FIELDS = ["test_scale", "episode", "success", "keepout", "timeout", "collision", "steps", "used_gap",
          "gap_shadowed", "gap_width", "s_cross", "s_end", "crossed", "route", "route_05", "route_15", "match"]


class Tracker:
    """Passes everything through to the NavEnv and records the true position after reset and every step."""

    def __init__(self, env: NavEnv):
        self._env = env
        self.path = []

    def reset(self, **kw):
        obs, info = self._env.reset(**kw)
        self.path = [info["true_pose"][:2].copy()]
        return obs, info

    def step(self, action):
        out = self._env.step(action)
        self.path.append(out[4]["true_pose"][:2].copy())
        return out

    def __getattr__(self, name):
        return getattr(self._env, name)


def classify(env: Tracker, res: dict) -> dict:
    c, w = env.gap_centre, env.gap_width
    d = (env.goal - env.start) / np.linalg.norm(env.goal - env.start)
    n = np.array([-d[1], d[0]])
    P = np.array(env.path) - c
    t, s = P @ d, P @ n
    wall = env.keepout[np.abs((env.keepout[:, :2] - c) @ d) < 1e-6]
    ws = (wall[:, :2] - c) @ n
    e_plus, e_minus = float((ws + wall[:, 2]).max()), float((ws - wall[:, 2]).min())
    k = np.nonzero((t[:-1] < 0) & (t[1:] >= 0))[0]
    out = {"gap_width": float(w), "s_end": float(s[-1]), "s_cross": "", "crossed": int(len(k) > 0)}
    routes = {}
    if len(k):
        i = k[0]
        a = -t[i] / (t[i + 1] - t[i])
        sc = float(s[i] + a * (s[i + 1] - s[i]))
        out["s_cross"] = sc
        r = "gap_through" if abs(sc) <= w / 2 + 0.05 else "around" if (sc > e_plus or sc < e_minus) else "other"
        routes = {th: r for th in THRESHOLDS}
    elif res["keepout"]:
        routes = {th: "gap_fail" if abs(s[-1]) <= w / 2 + th else "around_fail" for th in THRESHOLDS}
    else:
        routes = {th: "none" for th in THRESHOLDS}
    out.update(route=routes[1.0], route_05=routes[0.5], route_15=routes[1.5])
    return out


def episodes_of(csv_path: Path):
    """(scale -> sorted episode indices) and the original rows keyed by (scale, episode)."""
    rows = list(csv.DictReader(csv_path.open()))
    by = defaultdict(list)
    orig = {}
    for r in rows:
        by[float(r["test_scale"])].append(int(r["episode"]))
        orig[(float(r["test_scale"]), int(r["episode"]))] = r
    return {s: sorted(v) for s, v in by.items()}, orig


def evaluate(env_for_scale, actor, csv_path: Path, seed_base: int, limit: int | None,
             out_path: Path) -> tuple[int, int]:
    eps, orig = episodes_of(csv_path)
    rows = []
    for s, idx in eps.items():
        env = Tracker(env_for_scale(s))
        for i in idx[:limit]:
            res = run_episode(actor, env, seed_base + i)
            o = orig[(s, i)]
            match = all(int(res[f]) == int(o[f]) for f in CHECK)
            rows.append({"test_scale": s, "episode": i, **{f: res[f] for f in CHECK},
                         "collision": res["collision"], **classify(env, res), "match": int(match)})
    with out_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    return len(rows), sum(1 - r["match"] for r in rows)


def job_rl(args):
    run_dir, limit = Path(args[0]), args[1]
    kind = "calib" if (run_dir / "calib.csv").exists() and not (run_dir / "eval.csv").exists() else "eval"
    policy, meta = load_run(run_dir)
    base_cfg = nav_config_from_dict(meta["env"])

    def env_for(s):
        return NavEnv(policy.variant, replace(base_cfg, q_scale=s, r_scale=s, q_scale_range=None, r_scale_range=None))
    n, bad = evaluate(env_for, policy, run_dir / f"{kind}.csv", CALIB_SEED_BASE if kind == "calib" else EVAL_SEED_BASE,
                      limit, run_dir / f"routes_{kind}.csv")
    return str(run_dir), n, bad


def job_classical(args):
    level, variant, limit = args
    params = json.loads((ROOT / "results/classical/params.json").read_text())[variant]
    pl = ClassicalPlanner(ClassicConfig(variant=variant, m0=params["m0"], k=params["k"]))
    out = ROOT / f"results/classical/routes_test_l{level}_{variant}.csv"

    def env_for(s):
        return NavEnv("mean", replace(level_config(level), q_scale=s, r_scale=s))
    src = ROOT / "results/classical/test.csv"
    # test.csv holds all levels and variants; select this level, variant and x1 into a temporary view
    tmp = ROOT / f"results/classical/.orig_l{level}_{variant}.csv"
    rows = [r for r in csv.DictReader(src.open())
            if r["level"] == str(level) and r["variant"] == variant and float(r["test_scale"]) == 1.0]
    with tmp.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    n, bad = evaluate(env_for, pl, tmp, CALIB_SEED_BASE, limit, out)
    tmp.unlink()
    return f"classical level{level} {variant}", n, bad


def plan_jobs(limit):
    rl = []
    for pat in ("results/calib_gate/level[789]/*/seed*", "results/infl/level8/*/seed*",
                "results/both/level8/*/seed*", "results/exp6/*/level8/*/seed*"):
        rl += sorted(str(p) for p in ROOT.glob(pat) if (p / "model.zip").exists())
    cl = [(lv, v, limit) for lv in (7, 8, 9) for v in ("classic_mean", "classic_cov")]
    return [(r, limit) for r in rl], cl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None, help="episodes per scale (smoke test only)")
    ap.add_argument("--only", default=None, help="a single RL run directory")
    a = ap.parse_args()
    if a.only:
        print(job_rl((a.only, a.limit)))
        return
    rl, cl = plan_jobs(a.limit)
    total_bad = 0
    with Pool(a.jobs) as pool:
        for name, n, bad in pool.imap_unordered(job_classical, cl):
            print(f"done {name}: {n} episodes, {bad} mismatches", flush=True)
            total_bad += bad
    parts = sorted((ROOT / "results/classical").glob("routes_test_l*_*.csv"))
    with (ROOT / "results/classical/routes_test.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["level", "variant"] + FIELDS)
        wr.writeheader()
        for part in parts:
            lv, v = part.stem[len("routes_test_l"):].split("_", 1)
            for r in csv.DictReader(part.open()):
                wr.writerow({"level": lv, "variant": v, **r})
            part.unlink()
    with Pool(a.jobs) as pool:
        for name, n, bad in pool.imap_unordered(job_rl, rl):
            print(f"done {name}: {n} episodes, {bad} mismatches", flush=True)
            total_bad += bad
    print(f"ALL DONE: {len(rl)} RL runs, {len(cl)} classical, mismatches {total_bad}")


if __name__ == "__main__":
    main()
