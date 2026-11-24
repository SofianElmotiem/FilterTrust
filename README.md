<h1 align="center">FilterTrust</h1>

<p align="center"><b>When Does a Learned Policy Listen to Its Filter?<br>Localization Uncertainty and Mis-Tuning in Reinforcement Learning Navigation</b></p>

<p align="center">
<img alt="Python 3.14" src="https://img.shields.io/badge/python-3.14-3776ab">
<img alt="ROS 2 Lyrical" src="https://img.shields.io/badge/ROS%202-Lyrical-22314e">
<img alt="Pre-registered" src="https://img.shields.io/badge/experiments-pre--registered-2a78d6">
<img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green">
</p>

<p align="center"><img src="docs/media/demo_gate.gif" width="720" alt="Two planners drive the same episode. The one with a fixed safety margin hits a keep-out wall next to a gap without beacon signals; the one that widens its margin with the filter's uncertainty goes around and reaches the goal."></p>

A robot that navigates by a Kalman filter gets two things from it: an estimate of where it is, and a
**covariance** that says how sure the filter is. A navigation policy that sees the covariance could keep more
distance from danger when it is unsure, like the planner on the right above. But filters are tuned by hand and
often report the wrong uncertainty. A policy that trusts the covariance could then become confidently wrong.

This project asks:

1. Does a navigation policy trained with **reinforcement learning** on the task reward use the covariance to act
   more safely when localization is poor?
2. Under which conditions would using the covariance **pay off** under that reward, and does the policy use it there?
3. For a navigation system that does use the covariance, how much safety does an **overconfident filter** cost, and
   can the filter's own **consistency check** (the normalized innovation squared, NIS) or training with randomly
   mis-tuned filters restore it?

**Status:** research in progress; a technical report is in preparation.

Every experiment was **planned in writing before it was run**: hypotheses, statistics and decision rules are in
the [experiment log](docs/experiment_log.md), where each plan entry was written and committed before its runs.
Negative results are reported as they are.

## Findings

<p align="center"><img src="docs/media/gate.png" width="720" alt="Bar charts: the learned policies head for the gap as often with a beacon shadow on it as without, like a planner with a fixed margin, and many of their attempts in the shadow end in the keep-out wall; only the covariance planner chooses another route."></p>

- **The learned policies do not use the covariance.** With five training seeds per variant, a PPO policy that
  sees the covariance reaches the goal as often as one that sees only the estimate: −1.3 percentage points, 95%
  confidence interval [−4.5, +1.9]. In a scenario with a narrow gap that lies in a beacon shadow in half of the
  episodes, both head for the gap as often with the shadow as without (93.6% and 92.6% for the estimate-only
  policy), and 27.6% of their attempts in the shadow end in the keep-out wall beside the gap.
- **The information is useful.** A simple planner that widens its safety margin with the covariance chooses
  another route: it heads for the shadowed gap in 9.1% of episodes against 95.1% for the same planner with a
  fixed margin, and enters keep-out zones in 6.2% against 17.0%.
- **Mis-tuning matters for the planner, and the consistency check repairs it.** An overconfident filter raises
  the planner's keep-out rate by 9.0 points [+6.3, +11.8]; adding the NIS check lowers it again by 7.8 points
  [+5.2, +10.5].
- **Representation changes behaviour, but not usefully.** As a widened map of the keep-out zones, the covariance
  changes what PPO does but stops it from learning the task (28.1% success against 76.0%). As a second map next
  to the plain one, with four times the training, PPO learns the task (73.3% against 73.9%) but heads for the
  shadowed gap as before (87.4% against 84.5%).
- **Under the task reward, caution rarely pays.** Comparing the return of the two planners in 16 task settings,
  caution paid in one, cost return in three and was undecided in twelve, including the default setting.
  Where caution costs, PPO trained for 2M steps still ignores the covariance; in the one setting where it pays,
  the policies did not learn the task (35.9% success).
- **A curriculum made that setting learnable, but not the covariance useful to PPO.** Training first with the
  default keep-out penalty and then with the high one raised the covariance policy's success to 57.6%, still short
  of the 60% the plan required. No policy chose its route by the shadow: the covariance policy heads for the gap in
  58.6% of shadowed and 56.2% of unshadowed episodes. It is more cautious everywhere, not where it is uncertain.
- **Given to a policy as an input, the consistency signal is a risk.** The policy that also sees the NIS, trained
  with a correctly tuned filter, collapses under an overconfident one: success falls from 61.0% to 42.6% and
  keep-out entries rise from 26.6% to 36.7%, while the other policies do not change. Trained with randomly
  mis-tuned filters, it no longer collapses (55.8% to 52.2% success, keep-out 30.7% to 31.0%), but it is worse to
  begin with and not clearly safer under the overconfident filter: insensitive to the tuning, not safe.
- **The planner's result did not transfer to ROS 2 / Nav2.** With keep-out zones widened by the covariance,
  Nav2 gave up rather than detour. See [ros2/](ros2/README.md) and the clip below.

<p align="center"><img src="docs/media/pilot2.png" width="640" alt="Return difference between the covariance planner and the fixed-margin planner in 16 task settings with 95% intervals: one setting above zero, three below, twelve including zero."></p>

<p align="center"><img src="docs/media/gazebo_demo.gif" width="760" alt="Animation: a TurtleBot 4 driving through Nav2's depot world in Gazebo, then two RViz views of the same task. Left, Nav2's keep-out zones as mapped: the robot takes the narrow passage. Right, the zones widened by the filter's uncertainty: the passage closes and Nav2 gives up."><br>
<sub>TurtleBot 4 in Gazebo with Nav2 and the <code>robot_localization</code> EKF (32 s; <a href="docs/media/gazebo_demo.mp4">full-quality MP4</a>). Left: Nav2's keep-out zones as mapped; right: widened by three standard deviations of the filter's position uncertainty. One recorded run per side, for illustration; the counted runs are in the <a href="docs/experiment_log.md">experiment log</a>.</sub></p>

## How it works

| part | what it does |
|---|---|
| [`src/envs/`](src/envs) | Gymnasium environment: a wheeled robot in a 10 × 10 m arena with obstacles, a goal and **keep-out zones** that are on the map but invisible to its sensors, so it can only avoid them by knowing where it is |
| [`src/estimation/`](src/estimation) | planar extended Kalman filter fusing noisy odometry with range-bearing measurements to six beacons; beacons drop out in random zones and time windows; the filter's assumed noise can be scaled from ×0.25 (overconfident) to ×4 (underconfident) |
| [`src/agents/`](src/agents) | PPO training (Stable-Baselines3) and the classical covariance-inflating planner |
| [`src/eval/`](src/eval) | evaluation on fixed held-out episodes at every filter tuning |
| [`ros2/`](ros2) | the transfer check in ROS 2, Gazebo and Nav2 with a TurtleBot 4 and `robot_localization` |

The policies differ only in what they are told about the robot's position:

| policy | position input |
|---|---|
| `oracle` | the true position, an upper bound |
| `mean` | the filter's estimate |
| `mean_cov` | the estimate and the covariance |
| `mean_cov_nis` | the estimate, the covariance and the NIS consistency signal |
| `raw` | raw odometry and beacon measurements, recurrent policy |
| `*_rand` | trained with a filter mis-tuned at random in every episode |
| `mean_infl` | the estimate, with the keep-out zones widened by the covariance (experiment 4) |
| `mean_both` | the estimate, with both the plain and the widened keep-out zones (experiment 5) |
| `*_nis` | for the last two: the covariance is first inflated when the NIS shows the filter is overconfident |

In the gate scenario, a **route classification** ([`scripts/eval_routes.py`](scripts/eval_routes.py)) decides from
the true path whether the robot heads for the gap (through it, or ending in the wall beside it) or goes around.
It was added after experiment 6, when a check showed that the planned "gap use" measure counted a failed attempt
at the gap as avoiding it; the planned measures are reported as planned, the route classification next to them.

## Installation

Python 3.14, CPU only, tested on Ubuntu 26.04.

```bash
git clone https://github.com/SofianElmotiem/FilterTrust.git && cd FilterTrust
python3 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # 82 unit tests
```

If a ROS 2 installation is sourced in the shell, run Python as `env -u PYTHONPATH .venv/bin/python` so that
ROS 2's packages do not leak into the virtual environment.

## Quick start

```bash
PY=".venv/bin/python"
$PY scripts/check_filter.py                                   # EKF consistency at three tunings
$PY scripts/train.py --variant mean_cov --level 4 --seed 0     # about 9 min; experiment 1's setting
$PY scripts/evaluate.py results/runs/level4/mean_cov/seed0 --episodes 200
```

## Reproducing the results

The raw per-episode results of every run are in `data/results.tar.xz` (12 MB), for experiment 5 in
`data/results_exp5.tar.xz` (2 MB), for the pilots, experiment 6 and the route classification in
`data/results_exp6.tar.xz` (5 MB), for experiment 7 in `data/results_exp7.tar.xz` (3 MB), and for experiment 8 in
`data/results_exp8.tar.xz` (1 MB), so all analyses and figures can be re-created without training:

```bash
for a in data/results*.tar.xz; do tar -xJf $a; done      # creates results/
```

| experiment | analysis | to re-run it from scratch |
|---|---|---|
| 1. symmetric mis-tuning | `$PY scripts/analyze.py results/main` | `scripts/run_grid.sh` (45 runs) |
| 2. unequal mis-tuning | `$PY scripts/analyze_exp2.py results/main` | `scripts/run_exp2.sh` |
| 3. gate scenario, precondition | `$PY scripts/check_calibration_gate.py --level 8 --root results/calib_gate` (also 7, 9) | see the log |
| classical planner | `$PY scripts/analyze_classical.py results/classical/test.csv` | `$PY scripts/eval_classical.py tune`, then `test` |
| 4. covariance as a widened map | `$PY scripts/analyze_infl.py results/infl/level8` | `scripts/run_infl.sh` (15 runs) |
| 5. plain and widened map, 2M steps | `$PY scripts/analyze_both.py results/both/level8 > results/both/summary.md`, figures: `$PY scripts/fig_both.py` | `scripts/run_both.sh` (15 runs) |
| pilot P1: task settings for learned policies | `$PY scripts/analyze_pilot.py results/pilot` | `scripts/run_pilot.sh` (32 runs) |
| pilot P2: does caution pay? (planners) | `$PY scripts/pilot_planner_return.py --analyze-only > results/pilot2/summary.md`, figure: `$PY scripts/fig_pilot2.py` | `$PY scripts/pilot_planner_return.py` (about 35 min) |
| 6. where caution costs and where it pays, 2M steps | `$PY scripts/analyze_exp6.py results/exp6` | `scripts/run_exp6.sh` (20 runs) |
| 7. curriculum where caution pays, 2M steps | `$PY scripts/analyze_curriculum.py results/exp7/level8` | `scripts/run_curriculum.sh` (15 runs) |
| 8. the NIS policy of experiment 7, trained with mis-tuned filters | `$PY scripts/analyze_nis_rand.py results/exp7/level8 results/exp8/level8` | `scripts/run_nis_rand.sh` (5 runs) |
| route classification (re-analysis) | `$PY scripts/analyze_routes.py` | `$PY scripts/eval_routes.py` (needs the trained models, which are not included) |
| ROS 2 / Nav2 check | `$PY scripts/analyze_demo3.py results/ros2/{A,B,C,D}`, `$PY scripts/test_demo3.py results/ros2` | [ros2/README.md](ros2/README.md) |
| figures and animations | `$PY scripts/make_figures.py --out figures`, `scripts/make_demo_gif.py`, `scripts/make_ros_gif.py` | |

Each run trains for 500k steps on one CPU thread, about 9 minutes per run with six runs in parallel on a
4-core laptop; experiments 5 to 8 train for 2M steps, about 3.5 hours for the 15 runs of experiment 5 with seven in parallel. Everything is seeded. The ROS 2 figure and animation need Nav2's depot maps installed.

## Repository layout

```
src/            environment, EKF, PPO training, classical planner, evaluation
scripts/        training, evaluation, analysis, figures
tests/          unit tests for the EKF, the environment, the planner and the pipeline
ros2/           ROS 2 / Gazebo / Nav2 transfer check
docs/           experiment log with every plan and outcome; related work; media for this README
data/           raw per-episode results of every run (five archives; trained models are not included)
```

## License

[MIT](LICENSE) © 2026 Sofian Elmotiem
