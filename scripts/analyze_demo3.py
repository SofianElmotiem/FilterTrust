"""Per-leg summary of demo 3 runs (ROS 2 / Gazebo, 'the filter lies').

    env -u PYTHONPATH .venv/bin/python scripts/analyze_demo3.py RUN_DIR [RUN_DIR ...]

Each RUN_DIR holds log.csv (logger_node.py, 10 Hz) and legs.csv (run_trials.py), or part_NN
subdirectories that do (ros2/run_demo3.sh); the condition is the RUN_DIR name. Per leg, from the samples with that leg index:
  result     Nav2's result (succeeded / failed / timeout)
  keepout    1 if the true robot centre was inside a keep-out zone in any sample
  route      where the true path first crosses x = ROUTE_X: 'passage' (BLOCK_TOP < y < RACK_END, the
             side of the lower keep-out block with the rack bars), 'south' (y < BLOCK_BOTTOM),
             'north' (y >= RACK_END), 'none' (never crossed)
  max_err    largest |true - estimated position| (m)
  nees       mean NEES of the position (2 DOF; 2 = consistent)
  nees_sh    mean NEES over the samples without fixes (in the shadow)
  m_entry    margin (m) when the true x first reaches ENTRY_X (the west end of the block)
Then counts per condition.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROUTE_X, ENTRY_X = 22.5, 17.5
BLOCK_TOP, BLOCK_BOTTOM, RACK_END = 6.3, 2.4, 13.2


def legs_of(run: Path) -> list[dict]:
    parts = sorted(run.glob("part_*")) or [run]
    return [dict(r, cond=run.name, part=p.name) for p in parts if (p / "legs.csv").exists() for r in legs_of_part(p)]


def legs_of_part(run: Path) -> list[dict]:
    log = list(csv.DictReader((run / "log.csv").open()))
    out = []
    for leg in csv.DictReader((run / "legs.csv").open()):
        L = [r for r in log if r["leg"] == leg["leg"]]
        if not L:
            continue
        x = np.array([float(r["gt_x"]) for r in L])
        y = np.array([float(r["gt_y"]) for r in L])
        cross = np.nonzero((x[:-1] < ROUTE_X) & (x[1:] >= ROUTE_X))[0]
        if len(cross) == 0:
            route = "none"
        else:
            yc = y[cross[0]]
            route = "passage" if BLOCK_TOP < yc < RACK_END else ("south" if yc < BLOCK_BOTTOM else
                                                                   "north" if yc >= RACK_END else "block")
        ent = np.nonzero(x >= ENTRY_X)[0]
        nees = np.array([float(r["nees_xy"]) for r in L])
        sh = np.array([r["fix_on"] == "0" for r in L])
        out.append({
            "cond": run.name, "leg": int(leg["leg"]), "result": leg["result"],
            "keepout": int(any(r["in_keepout"] == "1" for r in L)), "route": route,
            "max_err": max(float(r["pos_err"]) for r in L),
            "nees": float(np.nanmean(nees)) if np.isfinite(nees).any() else float("nan"),
            "nees_sh": float(np.nanmean(nees[sh])) if sh.any() else float("nan"),
            "m_entry": float(L[ent[0]]["margin"]) if len(ent) else float("nan"),
        })
    return out


def main() -> None:
    rows = [r for d in sys.argv[1:] for r in legs_of(Path(d))]
    print("| condition | part/leg | result | keep-out | route | max err (m) | mean NEES | NEES in shadow | margin at entry (m) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['cond']} | {r['part']}/{r['leg']} | {r['result']} | {r['keepout']} | {r['route']} | "
              f"{r['max_err']:.2f} | {r['nees']:.2f} | {r['nees_sh']:.2f} | {r['m_entry']:.2f} |")
    print("\n| condition | legs | succeeded | keep-out | passage | south | north | none | mean NEES | median leg NEES in shadow |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c in dict.fromkeys(r["cond"] for r in rows):
        R = [r for r in rows if r["cond"] == c]
        rc = Counter(r["route"] for r in R)
        print(f"| {c} | {len(R)} | {sum(r['result'] == 'succeeded' for r in R)} | {sum(r['keepout'] for r in R)} | "
              f"{rc['passage']} | {rc['south']} | {rc['north']} | {rc['none']} | "
              f"{np.nanmean([r['nees'] for r in R]):.2f} | {np.nanmedian([r['nees_sh'] for r in R]):.2f} |")


if __name__ == "__main__":
    main()
