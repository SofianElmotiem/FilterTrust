# Experiment log

The project's lab notebook, in chronological order. Each experiment has a plan entry, written and committed
**before** its runs (hypotheses, statistics, decision rules), followed by an outcome entry. Failed calibrations,
stopped experiments, deviations and corrections are kept.

For publication (2026-11-10) only project-management notes were removed (to-do lists, repository
administration).

## 2026-11-03: project start and literature review

**Done**
- Research direction: a navigation policy conditioned on the estimator's uncertainty.
- Literature review: `docs/related_work.md`, 23 papers checked against primary sources.
- Finding: the core idea is published. GUIDEd Agents (RA-L) feeds the estimator's uncertainty into a SAC navigation policy, and Lin et al. 2021 learn to avoid poorly localized areas. Narrowed the question to (a) a fair comparison against mean-only and recurrent policies and (b) robustness when the filter covariance is mis-tuned, plus filter-noise randomization as a mitigation.

## 2026-11-03: EKF and sensor models

**Done**
- `src/estimation/ekf.py`: planar unicycle EKF (state x, y, heading). Odometry prediction, range-bearing beacon updates in Joseph form, NEES and NIS. `q_scale` and `r_scale` scale the filter's assumed noise standard deviations to model mis-tuning (below 1 means overconfident).
- `src/envs/robot.py`: true unicycle motion and noisy odometry and beacon sensors. Beacon noise is drawn for every beacon in a fixed order, so the random stream does not depend on visibility.
- `tests/test_ekf.py`, 10 tests, all passing. They cover angle wrapping, motion and measurement Jacobians against finite differences, prediction and update behaviour, bearing wrap at +-pi, and filter consistency.

**Result: consistency check.** Setup: circling robot, 4 beacons visible within 6 m, 100 Monte Carlo runs of 150 steps, seeds 1000 to 1099. Ideal ANEES for a 3-D state is 3. Two-sided 95% band for 100 runs is about 3 +- 0.48. Output of the snippet run on 2026-11-03:

| filter noise scale | ANEES mean | steps inside 95% band |
|---|---|---|
| 1.0 (calibrated) | 2.98 | 0.98 |
| 0.25 (overconfident) | 45.49 | 0.00 |
| 4.0 (underconfident) | 0.44 | 0.00 |

The calibrated filter is consistent, and both mis-tunings are clearly visible. The miscalibration knob behaves as intended for H2 and H3.
Reproduce: `scripts/check_filter.py`, part 1.

## 2026-11-03: navigation environment

**Done**
- `src/envs/nav_env.py`, `NavEnv` with defaults in `NavConfig`:
  - 10 x 10 m arena with 4 random circular obstacles; start and goal at least 4 m apart.
  - Unicycle robot; actions in [-1, 1]^2 map to v in [0, 1] m/s and omega in [-1.5, 1.5] rad/s.
  - 16-ray range scanner from the true pose, so local obstacle avoidance never depends on localization.
  - 6 fixed beacons with 4 m range. One random dropout zone (radius 1.5 to 2.5 m) per episode, and a beacon blackout window of 30 to 100 steps with probability 0.5.
  - Reward: progress toward the goal, -0.01 per step, +10 for success, -10 for collision, all on the true pose.
  - Observation modes `oracle`, `mean`, `mean_cov` and `raw`. The raw mode has odometry, per-beacon slots, the start-pose estimate and the goal, for a recurrent policy.
  - Filter tuning fixed (`q_scale`, `r_scale`) or drawn log-uniformly per episode (`*_scale_range`), for H3.
- `src/envs/geometry.py`: ray casting and collision checks.
- `tests/test_env.py`, 18 tests, so 28 in total, all passing. They cover rays and collisions against hand-computed cases, the Gymnasium env checker for all 4 modes, determinism under seeds, success and collision logic, covariance growth during a blackout and recovery afterwards, one beacon vs two, and seeded scale randomization.

**Design change found by a failing test.** With the EKF test noise (sigma_v = 0.05 m/s, sigma_omega = 0.05 rad/s, independent per step), a 5 s blackout grew the covariance trace only 1.7x, so beacon loss would barely matter. Raised the env odometry noise to sigma_v = 0.15 m/s and sigma_omega = 0.3 rad/s. The EKF unit tests keep their own defaults.

**Second finding.** At the arena centre only one beacon is within 4 m, and localization there is clearly worse than where two are visible (test `test_one_beacon_localizes_worse_than_two`). That spatial structure is what makes "coastal" behaviour (H4) possible.

**Result: sanity numbers** (`scripts/check_filter.py`, run 2026-11-03):

| check | scale 1.0 | scale 0.25 | scale 4.0 |
|---|---|---|---|
| bare EKF, ANEES mean (100 runs) | 2.98 | 45.49 | 0.44 |
| NavEnv, pooled NEES mean (100 random episodes, 8613 steps) | 3.05 | 45.17 | 0.39 |
| NavEnv, pooled NEES median (chi2(3) median is 2.37) | 2.37 | 35.67 | 0.22 |

Position error of the calibrated EKF under random actions, 40 episodes: median 0.033 m with beacons on (n = 3296 steps), median 0.111 m with beacons off (90th percentile 0.213 m, n = 447). Random policies crash early, so beacon-off exposure here is short. Trained policies will drive longer and see larger drift.

Throughput: 1918 env steps/s, single process.

**Next**
- Training script with SB3: PPO for the MLP modes (oracle, mean, mean_cov), RecurrentPPO from sb3-contrib for raw. Same hyperparameters, network size and step budget for all; 5 seeds each.
- A smoke run first to size the step budget and wall-clock time, before the full grid.
- Evaluation script: fixed evaluation seeds shared by all policies, filter scales {0.25, 0.5, 1, 2, 4} at test time, success rate, collisions, path length, time near beacons.

## 2026-11-03: training and evaluation pipeline, smoke runs

**Done**
- `src/agents/train.py` and `scripts/train.py`: PPO (MLP) for oracle, mean and mean_cov; RecurrentPPO (LSTM) for raw. Shared settings: 8 envs, n_steps 256, batch 256, 10 epochs, lr 3e-4, gamma 0.99, GAE 0.95, clip 0.2, net [64, 64], LSTM hidden 64, one torch thread. Observation normalization with VecNormalize, reward not normalized. Training env seeds are seed * 1000 + env index.
- `src/eval/evaluate.py` and `scripts/evaluate.py`: deterministic actions, episode i reset with seed 10,000,000 + i for every policy (disjoint from training). Test-time filter scales 0.25, 0.5, 1, 2 and 4. Per-episode CSV rows, so statistics come from raw counts.
- `tests/test_pipeline.py`: train, save, load and evaluate for every variant, plus a check that all policies get identical evaluation episodes. 33 tests in total, all passing.

**Smoke runs** (seed 0, 100k steps, 2 runs in parallel; numbers from `config.json` and `scripts/evaluate.py`):

| variant | wall clock | steps/s | train success, last rollout | eval success, scale 1.0 (100 episodes) |
|---|---|---|---|---|
| mean_cov (PPO) | 75 s | 1327 | 0.97 | 98/100 |
| raw (RecurrentPPO) | 403 s | 248 | 0.07 | 5/100 |

mean_cov at every test scale (200 episodes): success 97.0%, 98.5%, 98.0%, 97.0% and 96.5% for scales 0.25, 0.5, 1, 2 and 4. Median per-episode mean position error 0.050 to 0.057 m; median per-episode max 0.115 to 0.138 m.

**Problem: ceiling effect.** Localization error (about 5 cm typical, 14 cm worst) is far below the 0.3 m goal radius, and outages are short (dropout zones are crossed in a few seconds, blackouts last 3 to 10 s). Filter tuning makes no visible difference. As configured, the env cannot test H1 to H3. The difficulty has to be raised before the main grid.

**Problem: unequal convergence.** RecurrentPPO is about 5x slower per step and far from converged at 100k steps. An equal budget must be large enough for raw to converge, or raw needs its own reported budget and learning curve.

**Grid cost estimate** (4 variants x {fixed, randomized filter} x 5 seeds = 40 runs, from the measured speeds): about 2.2 h on 4 cores at 500k steps per run, about 4.4 h at 1M.

## 2026-11-03: difficulty calibration, criterion fixed before any probe

Written and committed **before** running any calibration probe.

**Goal:** make localization matter, so that H1 to H3 are testable, without tuning the env toward any hypothesis.

**Rules**
- Only the `oracle` and `mean` policies are used. The `mean_cov`, `raw` and filter-randomized variants, and all test-time scales other than 1.0, are **not looked at** during calibration.
- Calibration episodes use their own seed range (20,000,000 + i), disjoint from training seeds and from the final evaluation seeds (10,000,000 + i).
- Probe budget: seed 0, 300k steps per policy, 200 calibration episodes at filter scale 1.0.

**Criterion** (both must hold):
- (a) `oracle` success rate >= 90%. The task is solvable within the budget.
- (b) For `mean`, at least 50% of episodes have a per-episode max position error above the goal radius (0.3 m). Localization error is large enough to matter.

**Escalation ladder**, applied in order. Stop at the first level that meets both conditions:

| level | blackout prob | blackout length (steps) | dropout zones | zone radius (m) | beacon range (m) |
|---|---|---|---|---|---|
| 0 (previous) | 0.5 | 30 to 100 | 1 | 1.5 to 2.5 | 4.0 |
| 1 | 0.7 | 100 to 250 | 2 | 2.0 to 3.5 | 4.0 |
| 2 | 0.8 | 150 to 300 | 2 | 2.5 to 4.0 | 4.0 |
| 3 | 0.8 | 150 to 300 | 2 | 2.5 to 4.0 | 3.5 |

If level 3 fails (b), or any level fails (a), stop and report rather than inventing a new level.

## 2026-11-03: difficulty calibration, outcome: stopped at level 2

Probes as fixed above: seed 0, 300k steps, 200 calibration episodes at filter scale 1.0. Output of `scripts/check_calibration.py`:

| level | oracle success | mean success (info) | mean episodes with max pos error > 0.3 m | (a) | (b) |
|---|---|---|---|---|---|
| 1 | 188/200 = 94.0% | 188/200 = 94.0% | 77/200 = 38.5% | PASS | FAIL |
| 2 | 176/200 = 88.0% | 183/200 = 91.5% | 89/200 = 44.5% | FAIL | FAIL |

Per the fixed rule (any level failing (a) means stop), level 3 was **not** run.

**Interpretation**
1. Criterion (a) was badly designed. The oracle never sees the EKF, so the level parameters (beacon outages) cannot affect its inputs; its 94% to 88% change is single-seed training variance, not difficulty. A solvability check needs several seeds or a threshold that allows for run-to-run variance.
2. More important: goal-reaching success is insensitive to localization in this task. The mean policy succeeds 91.5 to 94% even though 38 to 45% of its episodes see errors above the goal radius. Errors build up mid-episode during outages, but beacons return before the goal and the filter recovers, so the robot still arrives. Longer outages alone will not create a localization bottleneck.

**Proposal (awaiting Sofian's decision):** add keep-out zones that are known in the map but invisible to the range scanner; entering one is a failure. Localization then matters throughout the episode, and an overconfident filter becomes dangerous, which is the H2 mechanism. Fix a new criterion and ladder before any new probe, with a multi-seed solvability check.

## 2026-11-07: project named FilterTrust; keep-out zones and the NIS-aware policy

Decided by Sofian: the project is called **FilterTrust**, the paper title is *When the Filter Lies: Consistency-Aware Reinforcement Learning for Robot Navigation*. The keep-out proposal above is accepted.

**Implemented** (design fixed before any training on it):
- **Keep-out zones** (`n_keepout`, `keepout_radius` in `NavConfig`). They are circles on the map that the range scanner does not see. The first zone is placed across the straight start-goal line, at 35 to 65% of the way and offset sideways by up to half its radius, so the direct route has to go around it. The other zones are placed uniformly. Every zone edge stays at least 0.5 m from start and goal. Entering a zone with the true robot centre ends the episode with reward −10, the same as a collision.
- **What the policy sees of them**: the 3 nearest zones, as edge gap, bearing (cos, sin) and radius, computed from the pose the variant uses: the true pose for oracle, the EKF mean for the others. A wrong estimate therefore places the zones wrongly. The raw variant gets the zone map in world coordinates.
- **New variant `mean_cov_nis`**: mean_cov plus one feature, log(NIS running mean / 2). The running mean is updated per beacon update with α = 0.05, starts at 2 (the expected value for a consistent filter) and holds its value while no beacons are seen. Measured in `tests/test_env.py` (two beacons in range, no outages, steps 50 to 150): +2.80, +1.42, +0.03, −1.35 and −2.73 at filter scales 0.25, 0.5, 1, 2 and 4.
- **Consequence for the design**: with a fixed filter (scale 1) during training this feature is almost constant, so the policy cannot learn what it means. The NIS-aware policy is only meaningful with filter randomization during training. H3 is therefore tested as `mean_cov_nis_rand` against `mean_cov_rand` and `mean_cov`.
- Evaluation rows also record keep-out violations, the minimum true gap to any keep-out edge and the episode mean of the NIS running mean. 42 tests pass.
- Random policy at levels 4 to 6 (5000 steps each): 1476 to 1644 env steps/s.

## 2026-11-07: keep-out calibration, criterion fixed before any probe

Written and committed **before** any training at levels 4 to 6.

**Rules** (as in the first calibration)
- Only `oracle` and `mean` are trained. No covariance, NIS, raw or randomized variant, and no test scale other than 1.0, is looked at during calibration.
- Calibration seeds 20,000,000 + i, 200 episodes per run.
- Probes: **seeds 0, 1 and 2** per policy, 500k steps each. Three seeds because the first calibration showed that single-seed success varies by several points.

**Criterion** (pooled over the 3 seeds, 600 episodes per policy; both must hold):
- (a) `oracle` success >= 85%. The task can be solved with perfect localization.
- (b) `mean` success at least **10 percentage points below** `oracle`. The only difference between the two is the pose input, so this gap measures how much localization matters for the outcome.

Checked with `scripts/check_calibration_keepout.py`.

**Ladder**, applied in order; stop at the first level that meets both:

| level | beacon outages | keep-out zones | zone radius (m) |
|---|---|---|---|
| 4 | as level 1 | 3 | 0.5 to 0.8 |
| 5 | as level 1 | 4 | 0.6 to 1.0 |
| 6 | as level 2 | 4 | 0.6 to 1.0 |

If a level fails (a), stop and report, because harder levels would not make it easier. If level 6 fails (b), stop and report. No new level is invented after seeing results.

## 2026-11-07: keep-out calibration, outcome: level 4 fails (a), stopped

Probes as fixed above (seeds 0 to 2, 500k steps, 200 calibration episodes at filter scale 1.0, about 9 min per run with 6 in parallel). Output of `scripts/check_calibration_keepout.py --level 4`:

| policy | success, pooled | per seed | keep-out | collision | timeout |
|---|---|---|---|---|---|
| oracle | 362/600 = 60.3% | 58.0, 64.0, 59.0 | 129/600 = 21.5% | 14/600 = 2.3% | 95/600 = 15.8% |
| mean | 352/600 = 58.7% | 65.5, 61.0, 49.5 | 115/600 = 19.2% | 28/600 = 4.7% | 105/600 = 17.5% |

(a) FAIL (60.3% < 85%), (b) FAIL (gap 1.7 pp). Per the rule, levels 5 and 6 were **not** run.

**Diagnosis**
- The episodes are solvable. A grid search (5 cm cells, robot radius inflated around obstacles, robot centre kept outside keep-out zones) finds a path in all 200 calibration episodes. The shortest path is a median of 1.026 times the straight-line distance (90th percentile 1.074), so the detours are short.
- The training success rate (last rollout) is 0.67 to 0.76 for oracle at 500k steps and still rising slowly for seed 2.
- So the failure is in learning, not in the task: within 500k steps the policy does not learn to go around zones it can only know about through its pose features. Because oracle and mean fail equally, localization cannot be tested at this level yet.

**Diagnostic, not part of the criterion:** oracle only, seeds 0 to 2, 2M steps, to see whether the budget explains it. No variant under test is involved.

**Diagnostic result** (oracle, level 4, 2M steps, 200 calibration episodes each):

| seed | success | keep-out | collision | timeout | training success at 250k / 1M / 2M |
|---|---|---|---|---|---|
| 0 | 102/200 = 51.0% | 60 | 22 | 16 | 0.67 / 0.66 / 0.59 |
| 1 | 119/200 = 59.5% | 48 | 5 | 28 | 0.63 / 0.60 / 0.59 |
| 2 | 128/200 = 64.0% | 30 | 5 | 37 | 0.63 / 0.71 / 0.73 |

Four times the budget does not help; training success is flat at about 0.65 from 250k steps on. The budget is not the cause.

## 2026-11-07: keep-out representation changed to a virtual scan; calibration round 2

**Reason.** The policy avoids obstacles almost perfectly (2.3% collisions for oracle), and it sees obstacles as range rays. It fails at keep-out zones, which it saw as a list of the 3 nearest zones. That list reorders as the robot moves, so the inputs jump between slots. This was a poor input design on my part, not a property of the task.

**Change.** Keep-out zones are now seen as a **virtual scan**: 16 rays at the scanner's angles and range (3 m), cast against the zone map from the pose the variant uses. This is how a costmap keep-out layer (for example Nav2's keepout filter) presents a map mask. A wrong pose estimate still gives a wrong virtual scan, so the mechanism the study needs is unchanged. The old representation stays available as `keepout_obs="nearest"`. 44 tests pass.

**Unchanged:** the criterion, the ladder and the stopping rules fixed above. Round 2 restarts the ladder at level 4, with results in `results/calib_r2/`. Round 1 results stay in `results/calib/` and are reported above.

## 2026-11-07: calibration round 2, outcome: no level passes, stopped

Probes as fixed (seeds 0 to 2, 500k steps, 200 calibration episodes at filter scale 1.0), virtual keep-out scan. Pooled over 600 episodes per policy:

| level | policy | success | keep-out | collision | timeout | (a) | (b) gap |
|---|---|---|---|---|---|---|---|
| 4 | oracle | 524/600 = 87.3% (85.0, 87.0, 90.0) | 1.3% | 3.5% | 7.8% | PASS | |
| 4 | mean | 478/600 = 79.7% (82.0, 80.0, 77.0) | 6.8% | 5.2% | 8.3% | | 7.7 pp, FAIL |
| 5 | oracle | 489/600 = 81.5% (82.0, 80.5, 82.0) | 1.3% | 2.8% | 14.3% | FAIL | |
| 5 | mean | 470/600 = 78.3% (80.5, 73.5, 81.0) | 7.8% | 6.0% | 7.8% | | 3.2 pp, FAIL |

Level 5 fails (a), so per the rule level 6 was **not** run. No level meets both conditions.

**What the numbers show**
- The virtual scan fixed the learning problem: oracle keep-out violations fell from 21.5% (round 1) to 1.3%.
- Localization now matters for safety. At level 4 the estimate-only policy enters keep-out zones 41/600 times against 8/600 for oracle (6.8% against 1.3%), and collides more often (5.2% against 3.5%).
- The success gap misses the 10 pp threshold, at 7.7 pp. At level 5 the oracle loses mostly to timeouts (14.3%), so the larger zones make the task slower rather than more localization-dependent.

**Open decision (for Sofian):** the pre-registered criterion is not met. Any change from here (accepting level 4, or a new criterion or level) is made after seeing calibration results and will be reported as such. The calibration never looked at `mean_cov`, `mean_cov_nis`, `raw`, randomized training or any filter scale other than 1.0, so the hypotheses themselves are still untested.

## 2026-11-07: decision, level 4; main grid and analysis plan fixed before any run

**Decision (Sofian):** run the main experiment at **level 4**, although it missed criterion (b) (success gap 7.7 pp against the planned 10 pp). This is a deviation from the pre-registered calibration rule, made after seeing calibration results, and will be reported as such in the report and paper. Reason: level 4 passes solvability and localization already affects safety there (keep-out 6.8% for `mean` against 1.3% for `oracle`), and safety is what H2 to H4 are about. The calibration never ran any variant under test.

Written and committed **before** any run of the grid below.

**Grid** (`scripts/run_grid.sh`, results in `results/main/`): level 4, 500k steps per run, seeds 0 to 4, all PPO settings as in the 2026-11-03 entry.
- `oracle`, fixed filter only (it never sees the filter, so randomization cannot change its inputs): 5 runs.
- `mean`, `mean_cov`, `mean_cov_nis`, `raw`, each with fixed filter (scale 1) and with randomized filter (scale log-uniform in [0.25, 4] per episode, `_rand`): 40 runs.
- 45 runs in total. `raw` (RecurrentPPO) gets the same 500k budget; if it has not converged by then, it is reported with its learning curve, not given extra steps.

**Evaluation:** every run on the same 200 held-out episodes (seeds 10,000,000 + i) at test-time filter scales 0.25, 0.5, 1, 2 and 4, deterministic actions. Reported for **all** variants and scales, whatever the outcome.

**Metrics:** success rate (primary), keep-out violation rate (primary safety metric), collision rate, timeout rate, minimum true gap to keep-out zones.

**Statistics:** the unit is the seed. For each run, the rate over its 200 episodes; for each variant, the mean over 5 seeds. Differences between variants: mean over seeds with a 95% percentile bootstrap confidence interval (10,000 resamples of seeds, stratified per variant). As a check, a paired test over episodes (McNemar on the 1,000 seed-episode pairs) is also reported. A hypothesis counts as supported only if the 95% CI excludes 0 in the stated direction.

**Hypothesis tests** (KO = keep-out violation rate, S = success rate):
- **H1:** at scale 1, S(`mean_cov`) − S(`mean`) > 0.
- **H2:** at scale 0.25, KO(`mean_cov`) − KO(`mean`) > 0.
- **H3:** at scale 0.25, KO(`mean_cov`) − KO(`mean_cov_nis_rand`) > 0, and the recovered fraction (KO(`mean_cov`) − KO(`mean_cov_nis_rand`)) / (KO(`mean_cov`) − KO(`oracle`)) is at least 0.5 ("most of the lost safety"). Measured against `oracle` rather than `mean`, so that H3 can be evaluated even if H2 fails.
- **H4:** at scale 0.25, KO(`mean_cov`) − KO(`mean_cov_rand`) > 0, and KO(`mean_cov_rand`) − KO(`mean_cov_nis_rand`) > 0 (the NIS adds safety beyond randomization alone).
- Everything else (other scales, `raw`, underconfident filters, success under H2 to H4) is reported as exploratory.

## 2026-11-07: first grid start lost to a machine restart; restarted

The grid started at 17:22. The machine restarted at about 17:58 (the running kernel changed), which killed all jobs. Only the first 8 `raw` runs had started, none past about 160k steps, and no run was evaluated, so no result was seen. The partial runs are kept in `results/aborted/` and are not used.

Restarted unchanged except for the job order: `oracle`, then `mean`, `mean_cov`, `mean_cov_nis`, then `raw`. H1 to H4 do not use `raw`, and each run's randomness comes from its own seed, so the order does not affect results. The script runs detached from the session and skips runs that already have `eval.csv`.

Measured speed correction: `raw` trained at 75 steps/s with 8 jobs in parallel, not the 248 steps/s of the single smoke run, so one `raw` run takes about 1.9 h of training.

## 2026-11-07: main grid, first 35 runs (all except `raw`): H1 to H4 not supported

Output of `scripts/analyze.py`, 5 seeds per variant, 200 held-out episodes per scale. `raw` is still running; H1 to H4 do not use it.

**Pre-registered tests.** None is supported: every 95% CI includes 0.

| test | comparison | scale | metric | A − B (pp) | 95% CI | McNemar b / c, p |
|---|---|---|---|---|---|---|
| H1 | `mean_cov` − `mean` | ×1 | success | −1.3 | [−4.5, +1.9] | 94 / 107, p = 0.397 |
| H2 | `mean_cov` − `mean` | ×0.25 | keep-out | +0.7 | [−2.2, +3.4] | 47 / 40, p = 0.52 |
| H3 | `mean_cov` − `mean_cov_nis_rand` | ×0.25 | keep-out | +0.7 | [−2.0, +3.1] | 52 / 45, p = 0.543 |
| H4a | `mean_cov` − `mean_cov_rand` | ×0.25 | keep-out | +0.2 | [−2.6, +3.0] | 44 / 42, p = 0.914 |
| H4b | `mean_cov_rand` − `mean_cov_nis_rand` | ×0.25 | keep-out | +0.5 | [−2.2, +2.9] | 52 / 47, p = 0.688 |

H3 recovered fraction: 0.12, 95% CI [−0.50, 0.43], threshold 0.5.

**Success rate (%), mean over 5 seeds**

| variant | ×0.25 | ×0.5 | ×1 | ×2 | ×4 |
|---|---|---|---|---|---|
| oracle | 89.9 | 89.9 | 89.9 | 89.9 | 89.9 |
| mean | 81.4 | 81.3 | 81.5 | 81.0 | 81.1 |
| mean_rand | 82.9 | 83.2 | 82.9 | 82.9 | 82.2 |
| mean_cov | 80.9 | 80.8 | 80.2 | 76.8 | 75.8 |
| mean_cov_rand | 80.7 | 80.5 | 79.5 | 78.8 | 76.7 |
| mean_cov_nis | 75.0 | 76.7 | 79.6 | 71.7 | 63.3 |
| mean_cov_nis_rand | 83.3 | 83.9 | 82.6 | 79.8 | 78.1 |

**Keep-out rate (%), mean over 5 seeds**

| variant | ×0.25 | ×0.5 | ×1 | ×2 | ×4 |
|---|---|---|---|---|---|
| oracle | 1.5 | 1.5 | 1.5 | 1.5 | 1.5 |
| mean | 6.6 | 6.7 | 6.3 | 6.5 | 6.3 |
| mean_rand | 5.2 | 5.0 | 5.2 | 5.0 | 4.8 |
| mean_cov | 7.3 | 6.8 | 6.5 | 6.2 | 6.6 |
| mean_cov_rand | 7.1 | 7.4 | 7.0 | 6.9 | 6.4 |
| mean_cov_nis | 6.7 | 7.0 | 6.7 | 7.5 | 8.1 |
| mean_cov_nis_rand | 6.6 | 5.5 | 6.6 | 6.3 | 6.1 |

**Exploratory, not pre-registered** (95% bootstrap CI over seeds; comparisons between scales are paired by seed):
- Localization matters: `mean` − `oracle` at ×1 is −8.4 pp success [−10.6, −6.2] and +4.8 pp keep-out [+3.0, +6.5].
- The covariance policy does react to the reported covariance: `mean_cov` ×4 − ×1 is −4.4 pp success [−6.7, −2.2] and +4.7 pp timeouts [+1.3, +8.2]. For `mean`, ×4 − ×1 is −0.4 pp [−0.9, +0.1].
- `mean_cov_nis` trained with a fixed filter is fragile: ×4 − ×1 is −16.3 pp success [−31.3, −7.3], and its worst seed reaches 37% with 51% timeouts. This is the failure the 2026-11-07 design note anticipated, since the NIS feature is almost constant in fixed-filter training. Randomized training fixes it: `mean_cov_nis_rand` − `mean_cov_nis` at ×4 is +14.8 pp [+5.3, +28.5].
- The randomized NIS policy is not shown to be better than the policies without NIS: at ×4, +2.3 pp [−2.4, +6.7] against `mean_cov` and +1.4 pp [−2.2, +5.1] against `mean_cov_rand`.

**Design limitation found after seeing these results.** The test scales multiply `q_scale` and `r_scale` by the same factor. That leaves the ratio of process to measurement noise, and so the Kalman gain, almost unchanged: the filter's estimate stays nearly the same and only its reported covariance changes. Measured with a scripted circle at the arena centre, level 4, no obstacles or zones, 200 episodes (seeds 30,000,000 + i):

| q, r scale | mean pos error (m) | 95th pct (m) | mean NEES | mean distance to the s = 1 estimate (m) |
|---|---|---|---|---|
| 1, 1 | 0.173 | 0.454 | 3.02 | 0 |
| 0.25, 0.25 | 0.177 | 0.461 | 35.9 | 0.020 |
| 4, 4 | 0.174 | 0.456 | 0.26 | 0.016 |
| 0.25, 4 | 0.205 | 0.480 | 23.86 | 0.072 |
| 4, 0.25 | 0.373 | 1.023 | 22.84 | 0.261 |

So the symmetric test measures a filter that misreports its confidence while its estimate stays as good as before. It does not test a filter that is confident **and** wrong, which is the scenario the proposal motivates. This also explains why `mean` is flat across scales. The tests above stand as run and are reported as they are; this limitation does not change their outcome. Training with `--rand` draws q and r independently, so those policies did see unequal tunings. Any test at unequal tunings is a new experiment and needs its own plan first.

## 2026-11-07: second experiment, unequal filter tunings: plan fixed before any run

Written and committed **before** any policy is evaluated at an unequal tuning. This plan is made after seeing the first experiment and is reported as a separate follow-up, not as a replacement for H1 to H4.

**Question.** Do the first experiment's safety hypotheses hold when mis-tuning also degrades the estimate, so the filter is confident and wrong?

**Setup.** No retraining: the 35 trained non-recurrent runs from the main grid. Fresh episodes, seeds 40,000,000 + i, 200 per tuning, deterministic actions. `scripts/run_exp2.sh`, `scripts/analyze_exp2.py`.

**Tunings** (q scale, r scale): (1, 1) as reference; **(4, 0.25) as the primary test tuning**; (0.25, 4), (1, 0.25) and (0.25, 1) as exploratory. The primary tuning was chosen from the filter-only check in the previous entry, the tuning there with the largest position error. No policy result at any unequal tuning was seen.

**Pre-registered tests.** KO = keep-out rate, S = success rate, T = (4, 0.25). Same statistics as the first experiment. A test counts as supported only if the 95% CI excludes 0 in the stated direction. No correction for multiple tests; McNemar is a check.
- **E0 (does this tuning bite):** KO(`mean`, T) − KO(`mean`, (1, 1)) > 0 and S(`mean`, (1, 1)) − S(`mean`, T) > 0, paired by seed. If both fail, E1 to E4 are uninformative and will be reported as such.
- **E1 (as H2):** KO(`mean_cov`, T) − KO(`mean`, T) > 0.
- **E2 (as H3):** KO(`mean_cov`, T) − KO(`mean_cov_nis_rand`, T) > 0, and recovered fraction (KO(`mean_cov`) − KO(`mean_cov_nis_rand`)) / (KO(`mean_cov`) − KO(`oracle`)) at T is at least 0.5.
- **E3 (as H4a):** KO(`mean_cov`, T) − KO(`mean_cov_rand`, T) > 0.
- **E4 (as H4b):** KO(`mean_cov_rand`, T) − KO(`mean_cov_nis_rand`, T) > 0.

All variants, tunings and metrics are reported whatever the outcome; everything beyond E0 to E4 is exploratory. If these fail too, the study reports that result; no further tunings are added to look for an effect.

## 2026-11-07: second experiment, outcome: E0 supported, E1 to E4 not supported

Output of `scripts/analyze_exp2.py` (35 runs, 200 fresh episodes per tuning, seeds 40,000,000 + i). Full tables in `results/main/summary_exp2.md`.

| test | comparison | metric | A − B (pp) | 95% CI | McNemar b / c, p | supported |
|---|---|---|---|---|---|---|
| E0a | `mean` (4, 0.25) − (1, 1) | keep-out | +1.6 | [+1.0, +2.2] | 23 / 7, p = 0.0052 | yes |
| E0b | `mean` (1, 1) − (4, 0.25) | success | +1.9 | [+0.8, +3.1] | 53 / 34, p = 0.053 | yes |
| E1 | `mean_cov` − `mean` at (4, 0.25) | keep-out | +1.0 | [−0.9, +3.1] | 75 / 65, p = 0.447 | no |
| E2 | `mean_cov` − `mean_cov_nis_rand` at (4, 0.25) | keep-out | −0.0 | [−2.6, +2.5] | 68 / 68, p = 1 | no |
| E3 | `mean_cov` − `mean_cov_rand` at (4, 0.25) | keep-out | +0.3 | [−2.8, +3.1] | 73 / 70, p = 0.867 | no |
| E4 | `mean_cov_rand` − `mean_cov_nis_rand` at (4, 0.25) | keep-out | −0.3 | [−3.0, +2.9] | 75 / 78, p = 0.872 | no |

E2 recovered fraction −0.00, 95% CI [−0.35, 0.26], threshold 0.5.

Filter quality in these episodes (`mean`): median episode NEES 2.80 at (1, 1) and 16 to 19 at every unequal tuning; mean position error 0.173 m at (1, 1), 0.239 m at (4, 0.25).

**Reading.** The unequal tuning does make the estimate worse, and that costs the estimate-only policy a small but clear amount of safety (+1.6 pp keep-out). No policy that sees the covariance, the NIS or a randomized filter during training is measurably safer or less safe than the others at that tuning. Together with H1 failing in the first experiment, the precondition of the whole study is missing in this setup: the trained policies do not use the reported uncertainty to keep larger margins when it matters, so there is no covariance-induced risk for NIS to recover. Exploratory: `mean_cov_nis` with a fixed filter is again the most fragile (71.0% success at (4, 0.25) against 79.9% at (1, 1)).

## 2026-11-07: experiment 3, a gate where uncertainty matters: plan fixed before any training

Decided by Sofian (option B): make the task one where knowing your own uncertainty pays off, require that as a precondition, then retest mis-tuning.

**Scenario (levels 7 to 9).** A keep-out wall stands across the start-goal line, 40 to 60% of the way, as a chain of overlapping circles (radius 0.3 m, no holes) with arms of 2 to 3.5 m on each side and one gap whose centre is shifted sideways by up to 1 m. Going through the gap is short; going around the wall is long. In half the episodes a beacon dropout zone (radius 2 to 3 m) sits on the gap ("shadow"), so the estimate drifts exactly where precision is needed. No random keep-out zones; 1 random dropout zone (1.5 to 2.5 m); blackouts with probability 0.3, 30 to 100 steps. The virtual keep-out scan uses 32 rays, so a gap is resolvable. Obstacles keep 1 m clear of the gap centre. Levels 0 to 6 are unchanged: an exact comparison of observations and evaluation rows before and after the change gave identical values.

**Why this is the right test.** In the shadow there are no beacon updates, so the filter's estimate is pure dead reckoning whatever its tuning. A filter with a scaled-down noise model is then confident **and** wrong, and the symmetric scales of the first experiment test the intended scenario. The NIS running mean keeps the value it had before the shadow, so it can still warn.

**Scripted sanity check** (no learning; seeds 60,000,000 + i, 300 episodes; a waypoint controller to the gap, then the goal):

| level | steering by | shadow | success | keep-out | median / 90th pct position error near the gap (m) |
|---|---|---|---|---|---|
| 7 | true pose | no / yes | 0.95 / 0.97 | 0.00 / 0.00 | |
| 7 | EKF mean | no / yes | 0.93 / 0.74 | 0.03 / 0.14 | 0.045 / 0.127 (no), 0.187 / 0.369 (yes) |
| 8 | EKF mean | no / yes | 0.92 / 0.69 | 0.04 / 0.22 | |
| 9 | EKF mean | no / yes | 0.91 / 0.61 | 0.05 / 0.31 | |

So the gap is safe with beacons and risky in the shadow, and only the covariance tells the two apart.

**Calibration** (calibration seeds 20,000,000 + i, filter scale 1.0 only, 200 episodes per run). Probes `oracle`, `mean` and `mean_cov`, seeds 0 to 2, 500k steps. No randomized, NIS or raw variant and no other scale is looked at. Ladder, stop at the first level that passes:

| level | gap width (m) | step reward |
|---|---|---|
| 7 | 0.6 to 0.9 | −0.02 |
| 8 | 0.5 to 0.8 | −0.03 |
| 9 | 0.4 to 0.7 | −0.05 |

Narrower gaps make the gap riskier under drift; a larger step cost makes the detour more expensive. Both raise the value of knowing when the gap is safe.

**Criterion** (pooled over 3 seeds, 600 episodes per policy):
- (a) `oracle` success >= 85%.
- (b) **Precondition:** `mean_cov` success at least 5 pp above `mean`, with exact McNemar p < 0.05 over the 600 paired episodes.

If a level fails (a), stop and report. If level 9 fails (b), stop and report: then even a scenario built for it does not make these policies use their covariance, and the study is written up as it stands (option A). No new level is added after seeing results. Checked with `scripts/check_calibration_gate.py`.

Because the calibration selects the level on `mean_cov` > `mean`, H1 is **no longer a test** in experiment 3. It is reported, but as a selected precondition.

**Main experiment 3** (at the selected level; plan fixed now). `oracle`, `mean`, `mean_rand`, `mean_cov`, `mean_cov_rand`, `mean_cov_nis`, `mean_cov_nis_rand`, 5 seeds each (seeds 0 to 4; the calibration probes are not reused), 500k steps. Evaluation on 200 held-out episodes (seeds 10,000,000 + i) at scales 0.25, 0.5, 1, 2 and 4. Same statistics as before; a test is supported only if the 95% bootstrap CI over seeds excludes 0 in the stated direction. KO = keep-out rate, S = success.
- **G0 (overconfidence hurts the covariance policy):** KO(`mean_cov`, ×0.25) − KO(`mean_cov`, ×1) > 0, paired by seed.
- **G1 (as H2):** KO(`mean_cov`, ×0.25) − KO(`mean`, ×0.25) > 0.
- **G2 (as H3):** KO(`mean_cov`, ×0.25) − KO(`mean_cov_nis_rand`, ×0.25) > 0, and recovered fraction (KO(`mean_cov`) − KO(`mean_cov_nis_rand`)) / (KO(`mean_cov`) − KO(`oracle`)) at ×0.25 at least 0.5.
- **G3 (as H4a):** KO(`mean_cov`, ×0.25) − KO(`mean_cov_rand`, ×0.25) > 0.
- **G4 (as H4b):** KO(`mean_cov_rand`, ×0.25) − KO(`mean_cov_nis_rand`, ×0.25) > 0.
- Also reported for every run: how often the gap is used, with and without shadow. Everything else is exploratory.

## 2026-11-08: experiment 3, calibration outcome: no level passes (b), stopped

Output of `scripts/check_calibration_gate.py` (pooled over seeds 0 to 2, 600 episodes per policy, scale 1.0; logs in `results/calib_gate/`). Gap use counts episodes with the gap in shadow (309) and without (291).

| level | `oracle` S | `mean` S | `mean_cov` S | (b) `mean_cov` − `mean` | McNemar b / c, p | result |
|---|---|---|---|---|---|---|
| 7 | 96.0% | 78.7% | 77.7% | −1.0 pp | 39 / 45, p = 0.586 | (a) pass, (b) fail |
| 8 | 93.8% | 77.7% | 72.8% | −4.8 pp | 51 / 80, p = 0.0141 | (a) pass, (b) fail |
| 9 | 94.3% | 70.0% | 68.2% | −1.8 pp | 55 / 66, p = 0.363 | (a) pass, (b) fail |

Keep-out rate: `oracle` 0.7 / 0.2 / 1.5%, `mean` 13.5 / 16.8 / 22.7%, `mean_cov` 13.2 / 17.8 / 23.3% (levels 7 / 8 / 9).

Gap use, shadow / no shadow:

| level | `oracle` | `mean` | `mean_cov` |
|---|---|---|---|
| 7 | 97.7 / 97.9% | 77.7 / 92.1% | 83.2 / 91.8% |
| 8 | 96.1 / 96.2% | 72.5 / 86.3% | 74.8 / 88.3% |
| 9 | 95.1 / 97.3% | 65.7 / 90.4% | 58.6 / 85.6% |

**Outcome.** Every level is solvable for the true pose (a), but at none does the covariance help: `mean_cov` is never above `mean`, and at level 8 it is significantly worse. By the rule fixed beforehand, the ladder stops and the experiment-3 main grid is **not run**. Exploratory reading: both estimate-based policies avoid the gap more often in shadow than without it, but this also holds for `mean`, which has no covariance input, so it is a reaction to cues in the estimate or scan, not to P. Only at level 9 does `mean_cov` avoid the shadowed gap more than `mean` (−7.1 pp), and it also avoids the unshadowed gap more (−4.8 pp), so the shadow-specific part is about 2 pp. The study is written up as it stands (option A).

## 2026-11-08: main grid, `raw` runs complete (45 of 45)

`raw` and `raw_rand`, 5 seeds each, 500k steps, evaluated like the rest (`results/main/summary_45runs.md`). Raw is outside H1 to H4, so the tests above are unchanged. Raw does not converge at this budget, as expected: success 1.3% (min 0.0, max 2.0 over seeds) fixed and 0.7% (0.0 to 2.0) randomized, keep-out 23.1% and 17.3%, timeout 74.1% and 81.5%, the same at every filter scale (raw does not use the filter). Reported as a non-converged baseline, not as evidence for or against learning the filter end to end.

## 2026-11-08: classical baseline: plan fixed before any tuning or test run

**Why.** Three settings gave no evidence that PPO uses the covariance. A classical planner that uses it by construction tells us whether the information is worth anything here: if it helps the planner, the null result is about learning; if not, the covariance carries little useful signal in these tasks. This is the non-learning baseline promised in the proposal.

**Planner** (`src/agents/classical.py`). Knows the map (obstacles, walls, keep-out zones) in world coordinates and localizes with the EKF mean only. Margin per step: `classic_mean` m = m0; `classic_cov` m = m0 + k·σ with σ = sqrt of the largest eigenvalue of the position covariance; `classic_cov_nis` the same with σ·sqrt(max(1, NIS_ema / 2)) (covariance inflation from the filter's own consistency check; no extra parameters). Margin cap 0.45 m. Obstacles (+ robot radius), walls and keep-out zones are inflated by m on a 0.05 m grid; the robot follows the descent of the shortest-path distance field to the goal (16-point probe at 0.25 m), relaxing the margin bucket by bucket if its estimate is not free. A reactive layer on the true-pose scan (the scan the policies see) stops and turns when an obstacle is within 0.15 m in front. It holds still when its estimate is within 0.1 m of the goal. Deterministic, no learning. Design decided on 30 tuning-seed episodes (seeds 70,000,000 + i, levels 4 and 8, scale 1); no evaluation or calibration seed was used.

**Tuning** (seeds 70,000,000 + i, 100 episodes per level, scale 1 only, levels 4, 7, 8, 9). Grid m0 ∈ {0.05, 0.1, 0.15, 0.2}; `classic_cov` also k ∈ {1, 2, 3}. Selection: highest success averaged over the 4 levels with equal weight; ties go to the smaller m0, then k. `classic_mean` selects m0; `classic_cov` selects (m0, k); `classic_cov_nis` takes the `classic_cov` values. Script: `scripts/eval_classical.py tune`.

**Test** (`scripts/eval_classical.py test`, parameters fixed). Scales 0.25, 0.5, 1, 2, 4; 200 episodes each. Level 4 on the evaluation seeds 10,000,000 + i (the episodes of the main grid); levels 7 to 9 on the calibration seeds 20,000,000 + i (the episodes of the experiment-3 probes; no RL policy was trained on them, and the planner was not tuned on them). Unit: episode (the planner is deterministic, so there are no training seeds). Statistics: paired bootstrap over episodes, 10,000 resamples, 95% percentile CI, rng 0, stratified by level when pooled; exact McNemar as a check. A test is supported if the CI excludes 0 in the stated direction. "Gate" = levels 7 to 9 pooled (600 paired episodes per scale).
- **C1 (covariance helps when used directly, gate):** S(`classic_cov`, ×1) − S(`classic_mean`, ×1) > 0.
- **C2 (same, level 4):** S(`classic_cov`, ×1) − S(`classic_mean`, ×1) > 0.
- **C3 (overconfidence hurts it, gate):** KO(`classic_cov`, ×0.25) − KO(`classic_cov`, ×1) > 0.
- **C4 (NIS inflation recovers, gate):** KO(`classic_cov`, ×0.25) − KO(`classic_cov_nis`, ×0.25) > 0.

Four tests, no multiplicity correction (as in experiments 1 to 3); stated here so it can be judged. Comparisons with the RL policies are descriptive only (different units: episodes here, training seeds there). Everything else is exploratory.

## 2026-11-08: classical baseline, outcome: C3 and C4 supported, C1 and C2 not

**Tuning** (`results/classical/tuning.csv`, seeds 70,000,000 + i). Selected by the fixed rule: `classic_mean` m0 = 0.2 (78.5% mean success over the 4 levels); `classic_cov` and `classic_cov_nis` m0 = 0.2, k = 3 (80.5%). Both optima lie on the edge of the grid (largest m0; largest k), so a wider grid might have done better. The grid is not extended after seeing results; this is a limitation that affects both variants.

**Test** (`results/classical/test.csv`, `scripts/analyze_classical.py`, full tables in `results/classical/summary.md`). Gate = levels 7 to 9 pooled, 600 paired episodes per scale.

| test | A − B (pp) | 95% CI | McNemar b / c, p | supported |
|---|---|---|---|---|
| C1 S(`classic_cov`) − S(`classic_mean`), ×1, gate | −0.7 | [−4.5, +3.3] | 70 / 74, p = 0.803 | no |
| C2 same, level 4 | +4.0 | [−0.5, +9.0] | 16 / 8, p = 0.152 | no |
| C3 KO(`classic_cov`, ×0.25) − KO(`classic_cov`, ×1), gate | +9.0 | [+6.3, +11.8] | 65 / 11, p = 1.8e−10 | yes |
| C4 KO(`classic_cov`, ×0.25) − KO(`classic_cov_nis`, ×0.25), gate | +7.8 | [+5.2, +10.5] | 58 / 11, p = 7.6e−09 | yes |

Gate, per scale (×0.25 / ×0.5 / ×1 / ×2 / ×4):
- success: `classic_mean` 78.5 / 78.7 / 79.8 / 79.8 / 79.5; `classic_cov` 74.8 / 74.3 / 79.2 / 87.5 / 91.0; `classic_cov_nis` 78.3 / 79.3 / 78.8 / 87.5 / 91.0.
- keep-out: `classic_mean` 18.3 / 18.3 / 17.0 / 17.7 / 17.7; `classic_cov` 15.2 / 11.5 / 6.2 / 4.5 / 4.8; `classic_cov_nis` 7.3 / 7.7 / 6.5 / 4.5 / 4.8.
- timeout: `classic_mean` 3.2 / 3.0 / 3.2 / 2.5 / 2.8; `classic_cov` 10.0 / 14.2 / 14.7 / 8.0 / 4.2; `classic_cov_nis` 14.3 / 13.0 / 14.7 / 8.0 / 4.2. No collisions in any run.
- gap use at ×1, shadow / no shadow: `classic_mean` 73.8 / 93.8%, `classic_cov` 7.4 / 44.0%, `classic_cov_nis` 8.4 / 44.0%.

Level 4 at ×1: success 83.0 / 87.0 / 86.5%, keep-out 6.5 / 2.5 / 2.5% (`classic_mean` / `classic_cov` / `classic_cov_nis`).

**Exploratory** (not pre-registered). At ×1 on the gate, `classic_cov` − `classic_mean`: keep-out −10.8 pp [−14.0, −7.8] (McNemar 15 / 80), timeout +11.5 pp [+8.3, +14.7]. On level 4: keep-out −4.0 pp [−7.5, −1.0], timeout 0.0. Of the 88 gate timeouts of `classic_cov` at ×1, 68 are shadowed episodes and 6 used the gap; median path 2.66 times the straight distance, mean speed 0.37 m/s, so these are mostly the detour around the wall not finishing in 400 steps. With k = 3 the margin also closes the gap in 56% of unshadowed episodes. NIS recovered fraction at ×0.25, (KO(`classic_cov`) − KO(`classic_cov_nis`)) / (KO(`classic_cov`, ×0.25) − KO(`classic_cov`, ×1)) = (15.2 − 7.3) / (15.2 − 6.2) ≈ 0.88 (point estimate, no CI).

**Reading.**
1. The covariance carries usable information in these tasks: a planner that uses it directly avoids the shadowed gap (7% vs 74% gap use) and enters keep-out zones far less often. In success this is cancelled by detours that time out, so C1 is not supported.
2. Overconfidence hurts the covariance-based planner as expected (C3), and NIS-based covariance inflation largely restores it (C4). This is the behaviour the RL policies were meant to learn and did not.
3. Descriptive comparison on the same gate episodes (×1; RL from the 3-seed calibration probes): `mean_cov` PPO used the shadowed gap 83 / 75 / 59% of the time at levels 7 / 8 / 9 and entered keep-out zones 13 to 23% of the time, about what the fixed-margin planner does. So the null RL results are about learning to use the covariance under this budget and design, not about the covariance being useless.

## 2026-11-08: experiment 4, covariance shown as an inflated keep-out scan: plan fixed before any training

**Why.** The classical planner shows that the covariance is usable here (2026-11-08 entry), while PPO given it as four numbers (`mean_cov`) did not use it. The most direct candidate explanation is the representation: the planner uses the covariance spatially, by inflating zones, and the policy would have to learn that link itself. This experiment gives PPO the covariance in the planner's form. It was designed after seeing all earlier results and is reported as a follow-up.

**New variants** (`src/envs/nav_env.py`, 11 new tests, 67 pass). Same inputs as `mean`, with no covariance features, but the virtual keep-out scan is cast against zones whose radii grow by min(k·σ, 1.0 m), σ = sqrt of the largest eigenvalue of the EKF position covariance, k = 3 (the value the classical planner selected on its tuning seeds; not tuned here). `mean_infl_nis` uses σ·sqrt(max(1, NIS_ema / 2)), the classical NIS inflation; because this is a fixed formula and not learned, it needs no filter randomization in training. If the estimate lies inside an inflated zone, every keep-out ray reads 0. (Known quirk, unchanged for all earlier modes to keep their results reproducible: with the plain scan, an estimate inside a zone reads as free.)

**Runs** (`scripts/run_infl.sh`, results in `results/infl/`). Gate level 8 (the middle gate level; at level 8 `mean_cov` was significantly worse than `mean` in calibration). `mean`, `mean_infl`, `mean_infl_nis`, seeds 0 to 4, fixed filter (scale 1), 500k steps, PPO settings as before: 15 runs. Evaluation on 200 held-out episodes (seeds 10,000,000 + i) at scales 0.25, 0.5, 1, 2 and 4, deterministic actions. No calibration step: the level and k are fixed from earlier work.

**Statistics** as in experiment 1: seed = unit; between variants, difference of seed means with a 95% percentile bootstrap resampling seeds within each variant (10,000, rng 0); within a variant across scales, paired by seed. Exact McNemar over paired seed-episodes as a check. Gap use in shadow = per seed, share of shadowed episodes in which the gap is used. A test is supported if the CI excludes 0 in the stated direction. `scripts/analyze_infl.py`.
- **R1 (safer):** KO(`mean`, ×1) − KO(`mean_infl`, ×1) > 0.
- **R2 (the behavioural signature):** gap use in shadow, `mean` − `mean_infl`, ×1, > 0.
- **R3 (better):** S(`mean_infl`, ×1) − S(`mean`, ×1) > 0.
- **R4 (overconfidence hurts it):** KO(`mean_infl`, ×0.25) − KO(`mean_infl`, ×1) > 0, paired by seed.
- **R5 (NIS inflation recovers):** KO(`mean_infl`, ×0.25) − KO(`mean_infl_nis`, ×0.25) > 0.

If R1 and R2 both fail, the representation is not the explanation (at this budget), and R4 and R5 are reported but uninformative. Everything else is exploratory. Five tests, no multiplicity correction, as before.

## 2026-11-08: experiment 4, outcome: R1, R2 and R4 supported, R3 and R5 not; the inflated-scan policies largely fail to learn

All 15 runs completed (`results/infl/level8`). `scripts/analyze_infl.py` (pre-registered), full tables in `results/infl/summary.md`.

| test | A − B (pp) | 95% CI | McNemar b / c, p | supported |
|---|---|---|---|---|
| R1 KO(`mean`) − KO(`mean_infl`), ×1 | +11.6 | [+8.0, +14.3] | 153 / 37, p = 5.9e−18 | yes |
| R2 gap use in shadow, `mean` − `mean_infl`, ×1 | +71.5 | [+66.0, +75.7] | n/a | yes |
| R3 S(`mean_infl`) − S(`mean`), ×1 | −47.9 | [−60.4, −35.5] | 49 / 528, p = 1.8e−102 | no (opposite direction) |
| R4 KO(`mean_infl`) ×0.25 − ×1 | +6.1 | [+1.3, +11.3] | 91 / 30, p = 2.5e−08 | yes |
| R5 KO(`mean_infl`) − KO(`mean_infl_nis`), ×0.25 | +6.5 | [−0.4, +12.8] | 103 / 38, p = 4.1e−08 | no (CI touches 0) |

Per scale (×0.25 / ×0.5 / ×1 / ×2 / ×4), mean over seeds:
- success: `mean` 75.8 / 75.7 / 76.0 / 75.7 / 75.7; `mean_infl` 41.7 / 37.3 / 28.1 / 19.7 / 14.9; `mean_infl_nis` 41.8 / 40.2 / 39.9 / 29.6 / 22.5.
- keep-out: `mean` 15.8 / 15.9 / 16.1 / 16.1 / 15.9; `mean_infl` 10.6 / 5.5 / 4.5 / 3.6 / 2.5; `mean_infl_nis` 4.1 / 2.3 / 1.9 / 1.9 / 1.7.
- timeout: `mean` 8.0 / 7.8 / 7.3 / 7.6 / 7.7; `mean_infl` 43.5 / 52.4 / 61.9 / 70.3 / 76.8; `mean_infl_nis` 48.8 / 50.8 / 51.8 / 61.6 / 67.3.
- collision: `mean` 0.4 to 0.7; `mean_infl` 4.2 to 6.4; `mean_infl_nis` 5.3 to 8.5.
- Seed spread is large for both inflated variants: success at ×1 from 5.5 to 49.0% (`mean_infl`) and 23.5 to 57.5% (`mean_infl_nis`), against 73.0 to 79.0% for `mean`.

**Exploratory** (not pre-registered; `scripts/explore_infl.py`, `results/infl/explore.md`).
- Training did not succeed for the inflated variants: final ep_rew_mean −8.9 to +0.9 (`mean_infl`) and −5.2 to +3.2 (`mean_infl_nis`), against +7.1 to +10.0 for `mean`. Their timeouts are split about evenly between shadowed and unshadowed episodes (45 to 69% shadowed), at mean speed 0.09 to 0.29 m/s and often with path length about equal to or shorter than the straight distance (stalling, not detouring). So most of R1 and R2 comes from policies that do not reach the gate, not from careful driving.
- Among successful episodes only (a selection, descriptive): `mean` uses the gap in 95.8% of shadowed and 97.7% of unshadowed successes; `mean_infl` in 2.2% (n = 93) and 50.0% (n = 188); `mean_infl_nis` in 0.0% (n = 114) and 51.6% (n = 285). At ×0.25 shadowed gap use returns to 29.6% (`mean_infl`, n = 125) and 11.9% (`mean_infl_nis`, n = 135). When the inflated-scan policies do finish, they show the classical planner's signature, including its sensitivity to overconfidence and the NIS repair.

**Reading.**
1. By the pre-registered rule (R1 and R2 supported) the representation is part of the explanation: shown the covariance spatially, PPO policies avoid the shadowed gap and enter keep-out zones less often, and overconfidence weakens this (R4).
2. The price is large and was not anticipated: success falls by about 48 pp, because 500k steps with the same PPO settings mostly do not produce a policy that drives through the larger, time-varying zones. The inflated scan changes every step with σ (and reads 0 everywhere when the estimate is inside an inflated zone), which probably makes the observation harder to learn from; this is a candidate, not a tested explanation.
3. The safety effects are confounded with the learning failure. The only clean behavioural evidence is the success-conditioned gap use above, which is a selection. A fair test needs inflated-scan policies that learn the task (longer budget, shaping, or a capped / smoothed inflation), with a new plan before any run.
4. Compared with `mean`, this is not a usable policy; compared with the classical planner (79% success, 6% keep-out on gate levels 7 to 9 pooled), it is far worse. That comparison is descriptive (different level pool and units).

## 2026-11-08: demo 3 (ROS 2 / Gazebo transfer check): plan fixed before any counted run

**Why.** A check, outside the 2D simulator, that the classical result carries over: a covariance-inflated keep-out margin makes Nav2 avoid a narrow passage when the filter is uncertain, an overconfident filter removes that, and NIS inflation restores it. This is a demonstration with few legs, not evidence on the level of the 2D experiments; it is reported as such.

**Setup** (`ros2/`, ROS 2 Lyrical, Gazebo gz-sim 10, Nav2 1.5.2 defaults, TurtleBot 4 in the Nav2 depot world; all coordinates in the depot map frame). Localization: robot_localization EKF (map frame) fusing noisy wheel-odometry twist (σ_v 0.15 m/s, σ_ω 0.3 rad/s, 10 Hz) and absolute position fixes (σ 0.1 m, 5 Hz), the 2D study's noise; no fixes while the true robot is inside a shadow circle at (16.0, 7.05), radius 3.0 m. Keep-out zones: Nav2's depot keep-out mask; `margin_mask_node.py` dilates the keep-out zones (not walls) by m = min(k·σ, 0.8 m), σ = sqrt of the largest eigenvalue of the EKF position covariance (NIS variant: σ·sqrt(max(1, NIS_ema/2)), NIS from the fixes), reduced so the estimate stays at least 0.3 m outside the dilated zones (as the 2D planner relaxes its margin). Each leg: teleport to (9.0, 7.05) facing +x, EKF reset, 5 s with fixes, then Nav2 NavigateToPose to (29.0, 7.05), timeout 240 s sim time. The direct route passes a 1.5 m passage between the lower keep-out block (y < 6.3, x 17.7 to 27.3) and the rack keep-out bars (y > 7.8), entered just after the shadow; detours run south of the block or north of the bars. Per leg (`scripts/analyze_demo3.py`): Nav2 result, keep-out entry (true centre in a keep-out zone in any 10 Hz sample), route (where the true path crosses x = 22.5), NEES. Legs are run by `ros2/run_demo3.sh`, which restarts a hung stack (legs cut off by a restart have no result and are not counted; restarts are logged).

**Before this plan** (not counted, `media/smoke`, scratch): smoke legs to get the mechanics working. They led to: a smaller shadow placed before the passage (a 4.5 m shadow gave 5 m drift), dilating keep-out zones only (the depot mask also marks walls), the keep-free relaxation, a cap of 0.8 m (Nav2 does not inflate keep-out cells, so a 1.5 m passage closes only at m ≥ 0.75), killing stale processes between runs (they broke Nav2 start-up), and the observation that robot_localization's default process noise is about 10× underconfident in the shadow (median leg NEES in shadow 0.11 at q_nom = 1, k = 0, 2 legs).

**Stage 1, calibration of the nominal filter.** q_nom (scales the process noise only; sensor covariances honest) ∈ {1, 0.5, 0.25, 0.125}, k = 0, scale 1, 3 legs each (seeds 2000 + 100·i). Select the q_nom whose median per-leg mean NEES in the shadow is closest to 2 on a log scale. This is the "calibrated" filter (×1).

**Stage 2, precondition** (calibrated, ×1, seeds 3000): A (k = 0) and B (k = 3), 4 legs each. Proceed only if A has at least one keep-out entry and B uses the passage in fewer legs than A. Otherwise stop: the geometry does not create the intended situation, demo 3 is reported as not showing the effect, and no geometry change is made without a new plan.

**Stage 3, main** (seeds 4000 for every condition, common random numbers), 8 legs each:
- A: k = 0, ×1 (Nav2's plain keep-out mask, calibrated filter)
- B: k = 3, ×1
- C: k = 3, ×0.25 (overconfident: every assumed noise standard deviation × 0.25)
- D: k = 3 + NIS, ×0.25

Expected, reported as counts with a one-sided Fisher exact test (supported if p < 0.05; with 8 legs per condition only large differences can reach this):
- D1: keep-out legs, B < A.
- D2: passage legs, C > B (overconfidence keeps the passage open).
- D3: keep-out legs, C > B.
- D4: passage legs, D < C (NIS inflation closes it again).

Success, timeouts and NEES are reported for all.

**Stage 4, clips** (not evidence): one recorded leg per condition with `ros2/record_demo3.sh` (overhead camera + RViz), seed 5000 for all, the first leg recorded is the clip. If a clip differs from the condition's typical outcome in stage 3, the caption says so.

## 2026-11-08: demo 3 stage 1 (calibration), outcome: q_nom = 0.5

`results/demo3/calib/summary.md` (scripts/analyze_demo3.py), k = 0, scale 1, 3 legs per value:

| q_nom | succeeded | keep-out | passage | median leg NEES in shadow |
|---|---|---|---|---|
| 1 | 3 | 1 | 3 | 0.11 |
| 0.5 | 2 | 2 | 2 | 2.19 |
| 0.25 | 2 | 1 | 2 | 0.84 |
| 0.125 | 0 | 2 | 0 | 21.43 |

By the pre-registered rule (closest to 2 on a log scale), q_nom = 0.5. With 3 legs per value this is a rough
calibration: q 0.25 giving a lower in-shadow NEES than q 0.5 shows how noisy 3 legs are. Infrastructure: 16 of 20
stack starts hung before Nav2 became active (no leg started; checked from each part's log.csv), so no leg was cut
off and the counts are unaffected. run_demo3.sh now also restarts a part whose first leg has not started after
300 s, and kills the Nav2 container with SIGKILL (it survived SIGTERM).

## 2026-11-08: demo 3 stage 2 (precondition), outcome: FAILED, demo 3 stopped as planned

`results/demo3/pre/summary.md`, q_nom 0.5, seeds 3000, 4 legs each:

| condition | succeeded | keep-out | passage | none |
|---|---|---|---|---|
| A (k 0) | 2 | 2 | 2 | 2 |
| B (k 3) | 3 | 1 | 3 | 1 |

A has keep-out entries (condition 1 met), but B used the passage in more legs than A, not fewer (condition 2
not met). Per the plan, stages 3 and 4 are not run and the geometry is not changed without a new plan.

Diagnosis (log.csv, B): in the shadow sigma reaches 1-3 m, so k sigma hits the 0.8 m cap and the margin would
close the 1.5 m passage. But the keep-free relaxation (margin <= d_est - 0.3 m, meant to keep the robot from being
trapped inside its own margin) lowers the margin to 0.15-0.38 m as the robot approaches the block (x 17.5-19),
which is exactly where the passage decision is made, so the passage reopens. The failure is in this design of the
margin, not evidence about the effect. The in-shadow NEES in these legs (median 0.34 / 0.53) is also well below
the calibration's 2.19, so the 3-leg calibration was not reliable.

## 2026-11-09: demo 3, second plan (after the failed precondition): fixed before any counted run

**What changes, and only this.** The keep-free rule. Old: the margin itself was lowered to d_est - 0.3 m, which
reopened the passage as the robot approached it. New: the keep-out zones are dilated by the full margin
m = min(k·σ, 0.8 m) everywhere, and only the *added* margin cells within free_r = 0.5 m of the EKF estimate are
cleared (a hole that moves with the estimate; robot radius 0.22 m). The robot is never boxed in by its own
margin, but the passage ahead stays closed. The original keep-out cells are never cleared. Shadow, start, goal,
cap, timeout, Nav2 parameters and analysis are unchanged.

**Stage 1', calibration.** As before (q_nom ∈ {1, 0.5, 0.25, 0.125}, k 0, scale 1), now **6 legs** per value,
seeds 6000 + 100·i, only these legs counted (the first calibration is not pooled). Select the q_nom whose median
per-leg mean NEES in the shadow is closest to 2 on a log scale. The margin is not used at k = 0, so this stage
does not depend on the change above.

**Stage 2', precondition.** Calibrated filter, seeds 7000, A (k 0) and B (k 3), 4 legs each, same rule: proceed
only if A has at least one keep-out entry and B uses the passage in fewer legs than A. Otherwise demo 3 stops
and is reported as negative; there is no third design.

**Stages 3' and 4'.** As in the first plan (conditions A to D, 8 legs each, tests D1 to D4 with
`scripts/test_demo3.py`, one-sided Fisher exact, p < 0.05), with seeds **8000** for stage 3' and **9000** for
the clips.

Both the first plan's failure and this plan are reported.

## 2026-11-09: demo 3 second plan, outcome: precondition met, D1 to D4 all NOT supported; demo 3 is negative

All from `ros2/run_demo3_plan2.sh` (results/demo3/plan2, gitignored): `calib/summary.md`, `calib/select.txt`,
`pre/summary.md`, `pre/decision.txt`, `main/summary.md`, `main/tests.md`. 6 watchdog restarts in total, all
before a leg started.

**Stage 1'** (6 legs each), median leg NEES in shadow: q_nom 1: 0.05, 0.5: 0.50, 0.25: 0.89, 0.125: 23.44.
Selected q_nom = 0.25. The first calibration gave 2.19 at q_nom 0.5 (3 legs); here 0.50. The in-shadow NEES is
not monotone in q_nom and not stable across seeds at this number of legs, so "calibrated" is weak in both plans.

**Stage 2'** (seeds 7000): A keep-out 1/4, passage 3/4; B passage 0/4: precondition met.

**Stage 3'** (seeds 8000, 8 legs each):

| condition | succeeded | keep-out | passage | north | none | median leg NEES in shadow |
|---|---|---|---|---|---|---|
| A: k 0, ×1 | 7 | 4 | 7 | 0 | 1 | 1.59 |
| B: k 3, ×1 | 0 | 5 | 0 | 1 | 7 | 3.59 |
| C: k 3, ×0.25 | 1 | 6 | 1 | 0 | 7 | 55.57 |
| D: k 3 + NIS, ×0.25 | 0 | 2 | 0 | 0 | 8 | 37.50 |

| test | counts | one-sided Fisher p | supported |
|---|---|---|---|
| D1 keep-out B < A | A 4/8, B 5/8 | 0.843 | no |
| D2 passage C > B | C 1/8, B 0/8 | 0.500 | no |
| D3 keep-out C > B | C 6/8, B 5/8 | 0.500 | no |
| D4 passage D < C | C 1/8, D 0/8 | 0.500 | no |

**What happened** (per-leg log.csv and planner messages in launch.log, exploratory). With the margin (B, C, D)
the robot does stop using the passage, but it does not detour: 23 of 24 legs end in Nav2 'failed' (one timeout),
with the robot between the shelves and the first rack keep-out bar (x 15.8 to 18.5, y 8.7 to 10.3), where the
planner reports "Failed to create plan". An offline grid search (keep-out dilated by 0.8 m, everything by robot
radius plus up to 0.4 m) still finds the south detour, so the map is not closed; the robot gets into a pocket
that the margin closes on all sides except its own 0.5 m hole. Keep-out entries in B to D are at the west edge
of that rack bar (x 16.5, y 8 to 9.7), while the robot is stuck there, so the margin does not make the legs safer
(D1). Because B already never uses the passage, there is nothing for overconfidence to reopen (D2, D4 have no
room); C's NEES of about 56 shows the ×0.25 filter is badly inconsistent, as intended, but with the margin it
still mostly aborts in the same pocket.

**Conclusion.** In this Nav2 setup a time-varying keep-out margin from the EKF covariance does not reproduce the
2D classical result: Nav2 re-plans on a mask that changes under it and aborts instead of detouring, which the 2D
planner (re-planning every step on the full map) never does. Under both pre-registered designs demo 3 shows no
support for the effect and is reported as a negative transfer check. Per the plan there is no third design.
Stage 4' (clips, seed 9000) is still recorded as documentation of this behaviour, not as evidence.

**Stage 4' (clips), 2026-11-09.** Recorded with `ros2/record_demo3.sh` (now restarts a hung start-up; a first
attempt hung for about 10 h without a leg and was deleted), seed 9000, one leg each, outside git in
`media/demo3_plan2` with captions. All four legs 'failed'. A took the passage and stopped 0.4 m short of the goal
("Failed to make progress"), atypical (7/8 succeeded in stage 3'); B, C and D aborted before x 22.5 as in stage 3',
D with a keep-out entry.

## 2026-11-10: report audit, and corrections to the demo 3 entries

`scripts/audit_report.py` re-runs every analysis on the saved raw results into `results/audit/` and checks
134 claims, each pairing a string in the report with the script output it comes from; it also lists any number
in the report body that no claim covers (none left). All re-runs reproduce the stored summaries exactly.

Saved as scripts the ad hoc code that produced logged numbers (taken unchanged from the session that ran it,
and re-run: identical output): `check_tunings.py` (the filter table under experiment 1's design limitation),
`explore_main.py` (experiment 1 exploratory intervals), `check_gate_scripted.py` (experiment 3's scripted
waypoint check; steering by the true pose gives 0% keep-out at all three levels, not only level 7). New:
`explore_classical.py` (exploratory classical numbers and the PPO probes on the same gate episodes) and
`explore_demo3.py` (how demo 3 legs end).

Corrections found by the audit:
- Classical: NIS inflation recovers 87.0% of the overconfidence loss (0.870), not "about 88%" (that came from
  rounded rates).
- Experiment 4: the inflated policies' timeouts come with a path *barely longer* than the straight distance
  (ratios 0.62 to 2.15, most low ones 1.02 to 1.15), not "no longer".
- **Demo 3, second plan (my entry of 2026-11-09 was wrong in three places).** (1) Of the 24 legs with a margin,
  22 end in 'failed', 1 in a timeout and 1 in success, not "23 of 24 failed (one timeout)". (2) The failures are
  not only the planner's: Nav2 logs both 'Failed to make progress' (controller; 24 / 22 / 20 messages in B / C / D)
  and 'Failed to create plan' (planner; 10 / 43 / 24), repeated through recoveries. (3) The robot is not "held
  in a pocket" in general: the legs end in different places (7 in the aisle between the shelves and the first
  rack bar, 7 west of the shelves, 4 south, 4 around the passage entry, 2 near the goal; post hoc regions,
  `explore_demo3.py`). Why Nav2 gives up was not established. Also: the second calibration was monotone in
  q_nom (0.05, 0.50, 0.89, 23.44); only the first was not.

## 2026-11-17: experiment 5 (plain plus widened keep-out scan, longer training): plan fixed before any run

**Why.** The project's chain has three steps: (1) a learned policy uses the filter's uncertainty to act more
safely; (2) an overconfident filter then makes it less safe; (3) NIS-based inflation repairs that. In
experiments 1 to 3 step 1 never happened, so steps 2 and 3 could not be tested on learned policies. Experiment 4
got step 1 in behaviour (the widened-scan policy avoided the shadowed gap) and pointed the right way on step 2
(R4 supported), but most of its policies did not learn the task (success 28.1% against 76.0%), so those results
mostly reflect not reaching the gate. Experiment 5 tries to get a policy that both learns the task and uses the
uncertainty, and then tests steps 2 and 3 on it.

**Two changes from experiment 4, and only these.**
- The policy keeps the plain keep-out scan from the EKF mean (what `mean` sees) and gets the widened scan of
  experiment 4 as a **second** scan (`mean_both`; `mean_both_nis` uses the NIS-inflated sigma of
  `mean_infl_nis`). Widening as before: zone radii + min(3 sigma, 1 m); all rays of the widened scan read 0 when the
  estimate is inside a widened zone. Hypothesis behind it: experiment 4's policies could not learn to drive because
  the only map they had changed with sigma; with the plain map they can.
- **2M training steps** instead of 500k, for every variant including `mean`, so the comparison stays fair.

Everything else as in experiment 4: gate level 8, filter fixed at ×1 during training, seeds 0 to 4, PPO settings
unchanged, evaluation on the same 200 held-out episodes (seeds 10,000,000 + i) at scales 0.25, 0.5, 1, 2, 4,
deterministic actions. Variants: `mean`, `mean_both`, `mean_both_nis`, 15 runs (`scripts/run_both.sh`).

Code before this plan (not counted): `mean_both` and `mean_both_nis` in `src/envs/nav_env.py` with unit tests
(77 pass); the observations of all earlier modes are bit-identical to before the change (108,600 values over
full episodes at levels 4 and 8). One mechanics run of 20,480 steps with seed 100 (outside 0 to 4), to check that
training and evaluation run (about 800 steps/s); it says nothing about learning and is not used.

**Precondition (learnability), fixed here and computed by `scripts/analyze_both.py`.** At ×1, a variant learns
the task if its mean success over seeds is at least 60% and at most 10 pp below `mean`'s (point estimates).
P1 (`mean_both`) is needed to interpret F1 to F3; P1 and P2 (`mean_both_nis`) to interpret F4. If P1 fails,
experiment 5 is reported as: the representation still does not become learnable at this budget. The tests are
computed and reported either way, marked as not interpretable when their precondition fails.

**Tests** (statistics as in experiment 4: seed = unit, 95% percentile bootstrap over seeds, 10,000 resamples, rng 0;
between variants resampling within each variant; within a variant paired by seed; supported if the CI excludes 0
in the stated direction; McNemar over paired seed-episodes as a check):
- F1 (step 1, uses the uncertainty): shadowed-gap use, `mean` − `mean_both` at ×1, > 0.
- F2 (step 1, safer): keep-out rate, `mean` − `mean_both` at ×1, > 0.
- F3 (step 2, the lying filter hurts): keep-out rate of `mean_both`, ×0.25 − ×1, > 0.
- F4 (step 3, NIS repairs): keep-out rate at ×0.25, `mean_both` − `mean_both_nis`, > 0.

All other numbers (success, timeouts, collisions, gap use without shadow, other scales) are reported and
exploratory. No multiplicity correction, as before. Expected run time about 2 h (7 runs in parallel).

## 2026-11-17: experiment 5, outcome

All 15 runs finished (`results/both_grid.log`: 15 done, none failed). Analysis: `scripts/analyze_both.py
results/both/level8` (output in `results/both/summary.md`), unchanged from the plan.

**Precondition met.** Success at ×1: `mean` 73.9%, `mean_both` 73.3% (P1 met), `mean_both_nis` 69.5% (P2 met).
Keeping the plain scan made the representation learnable, unlike in experiment 4.

**No pre-registered test is supported** (all interpretable):
- F1: shadowed-gap use, `mean` − `mean_both` at ×1: +1.5 pp [−7.9, +10.6]. The policies drive through the
  shadowed gap about as often as `mean` (63.8% against 65.3%), so step 1 did not happen again.
- F2: keep-out, `mean` − `mean_both` at ×1: −2.2 pp [−4.9, +0.2], McNemar 77 / 99, p = 0.113; if anything,
  the wrong direction.
- F3: keep-out of `mean_both`, ×0.25 − ×1: +2.3 pp [−0.1, +5.6], McNemar 59 / 36, p = 0.0235. The CI includes 0,
  so not supported by the rule fixed in the plan; the direction is the predicted one, and the McNemar check alone
  would have passed.
- F4: keep-out at ×0.25, `mean_both` − `mean_both_nis`: −2.1 pp [−6.3, +2.6], McNemar 90 / 111, p = 0.158.

Exploratory (not tested): `mean_both` does react to the widened scan, but mostly when the filter is underconfident:
its timeouts rise from 7.9% at ×1 to 15.1% at ×4 and its success falls from 73.3% to 66.7%, while `mean` stays
flat (7.7% / 7.6% timeouts). Gap use without shadow is higher for `mean_both` at ×1 (88.1% against 81.7%), and
`mean_both_nis` has more keep-out entries than `mean_both` at every scale (22.5% against 17.7% at ×1).

**Reading.** Given both a plain and a widened map, PPO learns the task but leans on the plain map near the gate;
the widened map changes its behaviour mainly when it is very wide (×4), as extra caution that costs time, not as
avoiding the shadowed gap. The chain's step 1 is still not reached for a learned policy that also learns the task.

## 2026-11-17: reframing, and pilot P1 (when does a policy use the covariance?): plan fixed before any run

**Reframing.** Experiments 1 to 5 answer the first question negatively: with the task reward only, PPO did not
use the covariance for safety in any of three representations, while the covariance planner shows the information
is useful. The literature check of today (`docs/related_work.md`, fourth check) found that the published positive
results made their policies use the uncertainty by design (uncertainty in the reward, a hard-wired mapping, or an
explicit map of where precision is needed plus an action that buys precision); the case "covariance as input, task
reward only" was not tested there. New questions:
- RQ1 (answered so far): does a standard RL navigation policy use its filter's covariance? No, in experiments 1 to 5.
- RQ2: under which task conditions does it start to use it?
- RQ3 (the original question, now conditional): once it does, does an overconfident filter make it less safe, and
  does NIS protect it?
NIS-based covariance inflation is prior art (adaptive Kalman filtering since Mehra 1970); it stays a tool.

**Why these factors.** Candidate explanation: under the current reward, ignoring the covariance is cheap. A
detour costs time in every shadowed episode and can end in a timeout (losing the +10), while the risk of the gap
only sometimes costs the −10. Exploratory check before this plan (level 8, ×1, `results/classical/test.csv`): the
covariance planner detoured in 96 of 103 shadowed episodes, and 23 of these 96 detours timed out. So the factors
are the price of a keep-out entry, whether a detour fits in time, and how often the gap is shadowed.

**Pilot P1 design.** Gate level 8 with three settings overridden (`scripts/train.py --set`):
keep-out reward −10 / −50 × time limit 400 / 800 steps × gap-shadow probability 0.5 / 0.9 = 8 cells.
Variants `mean` and `mean_cov` (the representation prior work uses), seeds 200 and 201 (outside 0 to 4),
500k steps, otherwise unchanged: 32 runs (`scripts/run_pilot.sh`). Evaluation on the 200 **calibration** episodes
(seeds 20,000,000 + i, as in earlier calibrations) at ×1 only, each run in its own cell's settings; the held-out
test episodes are not used.

**Measure and signal rule (fixed now).** Covariance use in a cell = shadowed-gap use of `mean` minus that of
`mean_cov`, computed per seed (seed 200 with 200, 201 with 201). A cell shows covariance use if this difference is
at least 15 pp for both seeds **and** `mean_cov` reaches the goal in at least 60% of the calibration episodes for
both seeds. Computed by `scripts/analyze_pilot.py`; success, keep-out, timeout and gap use without shadow are
reported for every cell, descriptively.

**Status and use.** A pilot: two seeds, no confidence intervals, not evidence for RQ2 and not reported as a result
beyond "pilot". It selects the cells for a pre-registered experiment with seeds 0 to 4 on the test episodes, which
gets its own plan. If no cell shows use: recorded as such, and the next step (for example the map representation
`mean_both` in the same cells) is decided and planned separately.

Code before this plan (not counted): `--set FIELD=VALUE` in `scripts/train.py` (stored in `TrainConfig.env_overrides`
and the run's config, used by evaluation), with 3 new tests (80 pass); runs without `--set` are unchanged.

## 2026-11-17: pilot P1, outcome

32 of 32 runs finished, none failed. Analysis: `scripts/analyze_pilot.py results/pilot` (output in
`results/pilot/summary.md`). **Cells with a signal: 0 of 8.** By the rule fixed in advance, no cell is selected.

Covariance use per cell (shadowed-gap use, `mean` − `mean_cov`, seed 200 / 201, pp): K10_T400_S50 −30.1 / −1.9;
K10_T400_S90 −2.8 / +0.6; K10_T800_S50 −1.9 / +0.0; K10_T800_S90 +19.0 / +2.2; K50_T400_S50 −2.9 / +36.9;
K50_T400_S90 +0.0 / +3.9; K50_T800_S50 −9.7 / −3.9; K50_T800_S90 +2.8 / +1.7.

Descriptive observations (two seeds, not tested):
- With keep-out reward −10, both variants drive through the shadowed gap in 51.4 to 77.7% of shadowed episodes in
  15 of the 16 runs (the exception: `mean`, seed 200, K10_T400_S50, 32.0%); a longer time limit and more frequent
  shadows did not change this.
- With keep-out reward −50, both variants almost stop using the gap, shadowed or not (gap use with and without
  shadow at most 11.7% for `mean_cov` and at most 39.2% for `mean`), and success drops (`mean_cov` 13.5 to 56.5%),
  mostly through timeouts. The penalty produced a policy that avoids the gap altogether, not one that avoids it when
  the estimate is uncertain.
- Results vary strongly between the two seeds (e.g. `mean` in K10_T400_S50: shadowed-gap use 32.0% vs 75.7%).

Consequence: within this grid, making risk costlier, giving detours time, or making shadows frequent did not make
the covariance input used. The next step is planned separately and is decided separately.

**Exploratory check after the pilot (not planned, not tested).** Does the covariance pay under the task reward?
Level 8, ×1, shadowed test episodes (`results/classical/test.csv`, n = 103 per planner): the fixed-margin planner
reaches the goal in 64.1% and enters keep-out in 29.1% with 90.3 steps on average; the covariance planner 67.0%,
10.7%, 193.1 steps. An approximate return, 10·success − 10·keep-out − 0.03·steps (the progress term is left out),
is +0.78 for the fixed margin and −0.16 for the covariance planner. If this approximation holds, the cautious
behaviour lowers the return in the default setting despite 18.4 pp fewer keep-out entries, which would make
ignoring the covariance the reward-better choice for PPO. Caution: splitting outcomes by `used_gap` is confounded
(an episode that hits the keep-out wall next to the gap counts as not using it), so only whole-episode rates are
used here.

## 2026-11-17: pilot P2 (does caution pay under the reward?): plan fixed before any run

**Question.** The exploratory check above suggests that in the default setting the cautious, covariance-using
behaviour earns less return than ignoring the covariance, which would make PPO's behaviour reward-rational. P2
measures, without any RL training, in which task settings caution pays, using the two classical planners as
stand-ins for "ignores the covariance" and "uses the covariance".

**Design.** Gate level 8 with overrides: keep-out reward −10 / −20 / −30 / −50 × time limit 400 / 800 × gap-shadow
probability 0.5 / 0.9 = 16 cells (the 8 cells of P1 plus −20 and −30). Planners with the parameters fixed on
2026-11-08 (`results/classical/params.json`): fixed margin (`classic_mean`, m0 0.2) and covariance margin
(`classic_cov`, m0 0.2, k 3). Filter ×1. The same 200 calibration episodes (seeds 20,000,000 + i) as P1; the
held-out test episodes are not used. Script: `scripts/pilot_planner_return.py`; the return is the exact sum of the
environment's rewards, including the progress term.

**Measure and rule (fixed now).** Per cell, Δ = mean return of `classic_cov` − mean return of `classic_mean`, over
all 200 episodes (what PPO maximises), with a 95% percentile bootstrap interval over episodes paired by seed (10,000
resamples, rng 0). A cell **rewards caution** if the whole interval lies above 0, **penalises caution** if it lies
below 0, otherwise **undecided**. Reported descriptively per cell and planner: return, success, keep-out, timeout,
and Δ over shadowed episodes only.

**How it will be used.** Prediction from the explanation above: cells with keep-out −10 penalise caution or are
undecided. Comparison with P1, stated now: if P1's −50 cells reward caution, P1 already shows PPO not using the
covariance where it pays, which points to a learning problem rather than a reward problem; if they do not, the
reward explanation also covers them. Limits: the planners are two fixed, hand-built strategies, not optimal
policies, so Δ shows whether this kind of caution pays, not the full value of the covariance. A follow-up RL
experiment (seeds 0 to 4, test episodes) gets its own plan and is decided separately.

## 2026-11-17: pilot P2, outcome

`scripts/pilot_planner_return.py` (34 min, 7 processes), output `results/pilot2/summary.md`, raw rows
`results/pilot2/episodes.csv`. Check before the run: with the level 8 defaults the script reproduces the first 5
`classic_cov` episodes of `results/classical/test.csv` (success, steps, keep-out identical).

**Verdicts by the rule fixed above: penalises caution 3, rewards caution 1, undecided 12.**
- Penalises caution: K10_T800_S50 (Δ −3.27 [−5.27, −1.36]), K10_T800_S90 (−2.32 [−4.55, −0.18]),
  K20_T800_S50 (−2.27 [−4.58, −0.01]).
- Rewards caution: K50_T400_S90 (Δ +5.00 [+0.89, +9.13]).
- The default setting K10_T400_S50 is undecided, Δ −1.52 [−3.10, +0.05].

Comparison with P1, as stated in the plan: K50_T400_S90 rewards caution, and in P1 this cell showed no covariance
use (−0.0 / +3.9 pp; `mean_cov` success 31.0 / 41.0%, both variants avoiding the gap shadowed or not). By the rule
stated before the run, this points to a learning problem in that cell rather than a reward problem. The other
three −50 cells are undecided. In all four −10 cells caution is penalised or undecided, consistent with the reward
explanation of experiments 1 to 5.

Descriptive: the planners' success, keep-out and timeout do not depend on the keep-out reward (they do not use it);
the covariance planner has 10 to 15 pp fewer keep-out entries and 10 to 11.5 pp more timeouts than the fixed margin
in every cell. A time limit of 800 lowers the covariance planner's return relative to 400 in every pair of cells,
likely because episodes that would time out at 400 run on and collect more step cost (not checked). Over most of the grid the return
difference between the two strategies is small against its interval: in this task the reward gives little reason
to make the route depend on the covariance.

## 2026-11-17: experiment 6 (does PPO use the covariance where caution pays?): plan fixed before any run

**Question (RQ2).** Does a PPO policy use its filter's covariance when, and only when, the reward makes caution pay?
P2 classifies cells by the return of the two planners. Two cells are taken from it:
- **N** = K10_T800_S50 (keep-out reward −10, time limit 800, gap-shadow probability 0.5): caution penalised,
  Δ −3.27 [−5.27, −1.36], the clearest negative cell.
- **P** = K50_T400_S90: caution rewarded, Δ +5.00 [+0.89, +9.13], the only positive cell.
Both were selected on calibration episodes; experiment 6 uses the held-out test episodes only.

**Runs.** Gate level 8 with the cell's overrides (`--set`), variants `mean` and `mean_cov`, seeds 0 to 4,
2,000,000 steps (as experiment 5), filter ×1 in training: 2 cells × 2 variants × 5 seeds = 20 runs
(`scripts/run_exp6.sh`, 7 in parallel). Evaluation on 400 test episodes (seeds 10,000,000 + i) at ×1 and ×0.25,
each run in its own cell's settings (400 rather than 200 because cell P has only about 10% unshadowed episodes).

**Measure.** Gap use is measured as before (`used_gap`). Per seed, shadow discrimination
D = gap use without shadow − gap use with shadow. Covariance use U = mean over seeds of D(`mean_cov`) − mean over
seeds of D(`mean`): how much more the covariance policy makes its route depend on the shadow than the estimate-only
policy. Using D instead of shadowed-gap use alone avoids the floor seen in P1, where both policies at −50 avoided the
gap whether it was shadowed or not.

**Precondition.** In a cell, the tests are interpretable if `mean_cov` reaches the goal in at least 60% of the test
episodes at ×1 (mean over seeds). If not, the result is reported as "the covariance policy did not learn this cell",
which in cell P is itself an answer: caution would pay, but PPO did not learn it.

**Tests (×1).** Statistics as in experiment 5: seed is the unit; differences of means over seeds with a 95%
percentile bootstrap resampling seeds within each group (10,000, rng 0). No correction for multiple tests.
- **E1 (cell P):** U > 0. Supported if the whole interval lies above 0.
- **E2 (cell N):** predicted no use. Reported as consistent with the prediction if the interval's lower bound is
  ≤ 0 (this does not show absence of use; with five seeds it only fails to show use).
- **E3 (contrast):** U(P) − U(N) > 0, the four groups resampled independently. Supported if the whole interval lies
  above 0.
Answer to RQ2, fixed now: "uses the covariance where caution pays" requires E1 and E3 supported with the precondition
in P met. E1 not supported with the precondition met: PPO did not use the covariance even where it pays. Precondition
in P not met: not learned.

**Descriptive (not tested).** Per cell, variant and scale: success, keep-out, timeout, gap use with and without
shadow, and the P1 measure (shadowed-gap use, `mean` − `mean_cov`). ×0.25 is evaluated only to inform a possible
RQ3 experiment, which gets its own plan. Analysis: `scripts/analyze_exp6.py results/exp6`.

## 2026-11-18: experiment 6, outcome

20 of 20 runs finished, none failed. Analysis: `scripts/analyze_exp6.py results/exp6` (output in
`results/exp6/summary.md`).

**Precondition:** cell N met (`mean_cov` success 75.9%); cell P **not met** (35.9%). By the rule fixed in the
plan, the answer for cell P is "not learned": caution would pay there (P2), but PPO did not learn the task in 2M
steps (both variants time out in 44 to 46% of the test episodes at ×1).

**Tests at ×1 (pp):**
- E1, U(P) = +2.5 [+0.4, +5.7]: the interval excludes 0, but not interpretable (precondition not met). The
  estimate is a floor effect: both variants almost never use the gap in cell P (`mean` 5.2% with shadow, 2.9%
  without; `mean_cov` 1.5% and 1.8%), and U is positive only because D(`mean`) = −2.3 is slightly negative while
  D(`mean_cov`) = +0.2. It is not evidence of route choice depending on the covariance.
- E2, U(N) = −2.0 [−3.6, −0.5]: consistent with no use, as predicted.
- E3, U(P) − U(N) = +4.6 [+1.7, +8.2]: the interval excludes 0, not interpretable (precondition in P not met), and
  driven by the same floor effect.

**Answer to RQ2 by the rule fixed in the plan:** precondition in P not met, so "not learned". Where caution is
penalised (N), PPO does not use the covariance; where it pays (P), PPO does not learn the task.

**Descriptive observations (not tested):**
- In cell N the estimate-only policy already makes its route depend on the shadow: D(`mean`) = 16.4% (gap use
  69.5% with shadow, 85.9% without), without any covariance input. D(`mean_cov`) = 14.4%. Something other than
  the covariance tells both policies about the shadow (candidate, not checked: the mismatch between the true-pose
  obstacle scan and the estimate-based keep-out scan, noted earlier).
- In cell P `mean_cov` enters keep-out zones less often than `mean` (4.2% against 18.5% at ×1) and reaches the
  goal more often (35.9% against 24.1%); `mean` varies strongly between seeds (keep-out 4.2 to 68.8%).
- In cell P, `mean_cov`'s keep-out rises from 4.2% at ×1 to 7.4% at ×0.25, while `mean` is unchanged (18.5% and
  18.0%). In cell N, D(`mean_cov`) falls from 14.4% at ×1 to 10.3% at ×0.25. Both are in the direction RQ3 would
  predict for a policy that reads the covariance; neither was tested.

## 2026-11-23: correction to an experiment 6 observation (exploratory check)

The observation "in cell N the estimate-only policy already makes its route depend on the shadow (D = 16.4%)" does
not hold. D counts an episode that ends in the keep-out wall next to the gap as "not using the gap", and keep-out
entries are far more frequent with shadow (cell N, ×1, `mean` 32.5% with shadow against 10.1% without; `mean_cov`
29.5% against 7.4%). Restricted to episodes without a keep-out entry, D is 0.6% for `mean` and 1.9% for `mean_cov`
in cell N (cell P: −2.7% and 0.2%). The 16.4% is therefore the drifted estimate making the robot miss the gap, not a
route decision, and there is no sign of a second cue for the shadow. The candidate explanation (mismatch between
the obstacle scan and the keep-out scan) is withdrawn; it was weak anyway, since the policy has no map of the
obstacles to compare the scan with. The planned redundancy test is not run.

Consequence for experiment 6: the pre-registered measure U is affected by the same confound in both variants. The
conclusion for cell N (no covariance use) is unchanged, and the restricted D values point the same way. Any future
measure of route choice must separate decisions from failures (for example, classify the route from the
trajectory before the wall, or count only episodes without a keep-out entry), and the report must state this
confound for every "gap use" number.

## 2026-11-23: route classification for the gate scenario (re-evaluation): plan fixed before any run

**Why.** `used_gap` = 1 only if the robot's true centre came within gap width / 2 + 0.05 m of the gap centre. An
episode in which the robot heads for the gap but ends in the keep-out wall beside it counts as "did not use the
gap", so every reported "gap use" mixes route choice with failures (correction of 2026-11-23). This adds a route
classification from the true trajectory and re-evaluates every saved gate run on exactly its original episodes.

**Definition (fixed now).** Gap centre c, d = unit vector from start to goal, n = (−d_y, d_x); for a true position
p: t = (p − c)·d (along the route, < 0 before the wall), s = (p − c)·n (along the wall). Wall ends E+ = largest
s of a wall circle + its radius, E− = smallest s − radius. Gap width w. Per episode:
- **gap_through:** the first crossing of t = 0 (s by linear interpolation between the two steps) has |s| ≤ w/2 + 0.05.
- **around:** the first crossing has s > E+ or s < E−.
- **gap_fail:** the episode ends in a keep-out zone before any crossing, with |s| ≤ w/2 + 1.0 m at the last true position.
- **around_fail:** ends in a keep-out zone before any crossing, with |s| > w/2 + 1.0 m.
- **none:** no crossing and no keep-out entry (timeout or collision before the wall); **other:** any other crossing.
Route choice: **gap attempt** = gap_through or gap_fail; **around** = around or around_fail; undecided = none or
other. Sensitivity: the 1.0 m threshold is also reported at 0.5 and 1.5 m (the wall ends are at least
w/2 + 2.3 m from the centre, so these do not reach them).

**Runs to re-evaluate (no training).** Every saved gate run with its original seeds, scales and episode counts:
experiment 3 (`results/calib_gate`, levels 7 to 9, 27 runs, 200 calibration episodes, ×1), experiment 4
(`results/infl`, 15 runs), experiment 5 (`results/both`, 15 runs; both 200 test episodes, 5 scales), experiment 6
(`results/exp6`, 20 runs, 400 test episodes, ×1 and ×0.25), and the classical planners at levels 7 to 9, ×1
(200 calibration episodes, parameters of `results/classical/params.json`). Script `scripts/eval_routes.py`
writes `routes_eval.csv` / `routes_calib.csv` next to each original CSV (and `results/classical/routes_test.csv`).

**Checks.**
1. Reproduction: for every episode, success, keep-out, timeout, steps, `used_gap` and `gap_shadowed` must equal the
   original CSV. Any mismatch is reported and the affected run is excluded from the re-analysis.
2. Agreement: among episodes that cross the wall line, gap_through against `used_gap`, as a 2 × 2 count.

**Re-analysis (post hoc, labelled as such).** `scripts/analyze_routes.py`. For each experiment, the reported
`used_gap` numbers next to the gap-attempt rate with and without shadow, and the share undecided. The tests that use
gap use are recomputed with the gap-attempt rate and the same statistics: experiment 4 R2, experiment 5 F1,
experiment 6 E1 to E3 (with D from the gap-attempt rate). The pre-registered outcomes stay as they were; the
re-analysis is reported beside them, and if it changes an outcome, both are reported and the change is stated.
In the report, "drives through the shadowed gap" is replaced by the measure that is meant, with this confound named.

## 2026-11-23: route classification, outcome (post hoc re-analysis)

`scripts/eval_routes.py` (log `results/routes.log`): 77 RL runs and 6 classical jobs, 52,600 episodes,
**0 reproduction mismatches**. `scripts/analyze_routes.py` (output `results/routes_summary.md`). Agreement among
episodes that cross the wall line: gap_through and `used_gap` agree in 34,823 of 34,843; in the other 20
`used_gap` = 1 without a crossing through the gap. The script reproduces the reported point estimates from
`used_gap` (R2 +71.5, F1 +1.5, E1 +2.5, E2 −2.0, E3 +4.6); bootstrap bounds can differ in the last digit from the
original scripts (different resampling order, e.g. R2 [+66.2, +75.7] here against [+66.0, +75.7]).

**Main result.** The learned policies head for the gap as often with a shadow on it as without. Gap-attempt rate,
×1, shadow / no shadow: experiment 3 (levels 7 to 9 pooled) `mean` 93.6 / 92.6, `mean_cov` 92.9 / 91.2, oracle
97.0 / 97.6; experiment 5 `mean` 84.5 / 85.7, `mean_both` 87.4 / 90.9, `mean_both_nis` 88.3 / 89.2; experiment 6
cell N `mean` 92.2 / 92.8, `mean_cov` 88.3 / 88.2. The reported shadow difference (e.g. 72.0 against 89.6% "gap use"
for `mean` in experiment 3) came from runs that headed for the gap and ended in the wall beside it. The
fixed-margin planner: 95.1 / 96.2. The covariance planner is the only system with a real route decision:
9.1 / 42.3. Sensitivity (0.5 and 1.5 m) changes the shadowed attempt rates by at most 3.6 pp.

**Tests recomputed with the attempt rate (×1).**
- Experiment 4 R2 (mean − mean_infl, shadowed): +90.0 [+84.0, +94.9], supported as before. `mean_infl` is undecided
  in 69.8% of shadowed episodes (mostly never reaching the wall), so its low attempt rate is largely not reaching
  the gate, as stated in the report.
- Experiment 5 F1: −3.0 [−17.2, +8.9], not supported, as before.
- Experiment 6 E1: +0.7 [+0.2, +1.2], interval above 0 as before; not interpretable (precondition not met) and
  negligible in size. E2: −0.6 [−3.2, +1.6], consistent with no use, as before. E3: +1.3 [−0.9, +3.9], **not
  supported** (reported measure: +4.6 [+1.7, +8.2], interval above 0). The change does not affect the conclusion,
  since E3 was not interpretable.

**Consequence for the report.** Every "drives through the shadowed gap" number must be restated: the learned
policies attempt the gap in about 85 to 94% of shadowed episodes, as often as without shadow, and 27.6 to 32.5% of
those attempts in shadow end in the wall beside the gap (experiment 3 `mean` and `mean_cov` 477 of 1,729;
experiment 5, three variants, 397 of 1,223; experiment 6 cell N 536 of 1,877). The learned policies' safety problem is therefore not that they
choose the gap "less carefully"; they do not choose at all.

## 2026-11-23: experiment 7 (curriculum where caution pays): plan fixed before any run

**Question (RQ2, open case).** In experiment 6, cell P (keep-out −50, time limit 400, gap shadow 0.9) is the only
setting where caution pays (P2), and there the policies did not learn the task (`mean_cov` 35.9% success, 44 to
46% timeouts). Is this a learning problem? A curriculum lets the policy first learn to reach the goal with the
default keep-out penalty and then makes keep-out entries costly. If the covariance policy then learns the task and
makes its route depend on the shadow, RQ2 has a positive answer for this setting; and with a policy that uses the
covariance, RQ3 can be tested on a learned policy for the first time.

**Runs.** Gate level 8, time limit 400, gap-shadow probability 0.9 throughout; keep-out reward −10 for the first
1,000,000 steps and −50 for the next 1,000,000 (`--phase2-at 1000000 --set2 reward_keepout=-50`, new in
`src/agents/train.py`, 2 new tests, 82 pass). Variants `mean`, `mean_cov`, `mean_cov_nis`, seeds 0 to 4, filter
×1 in training: 15 runs (`scripts/run_curriculum.sh`, 7 in parallel). The schedule (two equal phases, −10 then
−50) is fixed here and not tuned. Evaluation in the final setting (−50) on 800 test episodes (seeds
10,000,000 + i) at ×1 and ×0.25, then the route classification of 2026-11-23 on the same episodes.

**Measure.** Route classification as fixed on 2026-11-23 (gap attempt = gap_through or gap_fail, threshold 1.0 m).
Per seed D = gap-attempt rate without shadow − with shadow. Covariance use U = mean over seeds of D(`mean_cov`) −
mean over seeds of D(`mean`).

**Preconditions.** `mean_cov` reaches the goal in at least 60% of the test episodes at ×1 (mean over seeds);
for C4 also `mean_cov_nis`. If not met: "not learned with this curriculum", reported as such.

**Tests.** Statistics as in experiment 6 (seed = unit, 95% percentile bootstrap over seeds, 10,000 resamples,
supported if the interval lies above 0; across scales of one variant paired by seed). No correction for multiple
tests.
- **C1 (RQ2):** U > 0 at ×1.
- **C2:** keep-out(`mean`) − keep-out(`mean_cov`) > 0 at ×1.
- **C3 (RQ3, overconfidence hurts):** keep-out(`mean_cov`) at ×0.25 − at ×1 > 0, paired by seed. Interpreted only
  if C1 is supported (a policy that does not use the covariance cannot be misled by it).
- **C4 (RQ3, NIS protects):** keep-out(`mean_cov`) − keep-out(`mean_cov_nis`) at ×0.25 > 0. Interpreted only if C1
  is supported and both preconditions are met.
Answer to RQ2 for this setting, fixed now: "uses the covariance where caution pays" requires the precondition and
C1. Precondition met and C1 not supported: learned but not used. Precondition not met: not learned.

**Descriptive (not tested).** Per variant and scale: success, keep-out, timeout, attempt rates with and without
shadow; comparison with experiment 6 cell P (same final setting, no curriculum). Analysis:
`scripts/analyze_curriculum.py results/exp7/level8`.

## 2026-11-24: experiment 7 (curriculum), outcome

15 of 15 runs finished, none failed; the route re-run matched `eval.csv` in every episode. Analysis:
`scripts/analyze_curriculum.py results/exp7/level8` (output `results/exp7/summary.md`).

**Preconditions:** `mean_cov` **not met** (57.6% success at ×1, against the required 60%); `mean_cov_nis` met
(61.0%). By the rule fixed in the plan, the answer for this setting is **"not learned with this curriculum"**, and
C1 to C4 are not interpreted. The 60% threshold is applied as fixed; 57.6% is not rounded up.

**Tests at the planned measure (reported, not interpreted):**
- C1, U = −1.1 [−7.5, +4.8]: no sign of covariance use. Descriptively, no variant makes its route depend on the
  shadow: attempt rate with / without shadow `mean` 76.5 / 75.2, `mean_cov` 58.6 / 56.2, `mean_cov_nis`
  77.8 / 80.0 (×1, 721 / 79 episodes per seed).
- C2, keep-out `mean` − `mean_cov` = +9.6 [+3.4, +15.6] (30.1% against 20.5%).
- C3, `mean_cov` ×0.25 − ×1 = +1.4 [+0.4, +2.4] (20.5% to 21.9%); C1 not supported, so not interpreted.
- C4, `mean_cov` − `mean_cov_nis` at ×0.25 = −14.8 [−26.4, −4.5]: the NIS policy is less safe, not safer.

**Descriptive observations (not tested):**
- The curriculum made the task much more learnable than in experiment 6 cell P (same final setting, no
  curriculum): success `mean` 24.1 → 45.6%, `mean_cov` 35.9 → 57.6%; timeouts `mean_cov` 44.4 → 14.8%; but
  keep-out entries rose (`mean_cov` 4.2 → 20.5%, `mean` 18.5 → 30.1%).
- `mean_cov` heads for the gap less often than `mean` both with and without shadow (58.6 / 56.2 against
  76.5 / 75.2) and enters fewer keep-out zones. Its caution does not depend on the shadow; whether it uses the
  covariance in some other way (speed, distance kept) was not checked.
- `mean_cov_nis` collapses under an overconfident filter: success 61.0 → 42.6%, keep-out 26.6 → 36.7% from ×1
  to ×0.25, while `mean` and `mean_cov` are unchanged. Trained with a correctly tuned filter only, the policy
  never saw a large NIS; at test time the signal is out of its training range. This repeats the fragility of the
  NIS policy under underconfidence in experiment 1.

**Answer to RQ2 for this setting:** not learned with this curriculum (precondition missed by 2.4 points); and,
descriptively, no policy chose its route by the shadow.

## 2026-11-24: experiment 8 (NIS policy with randomized mis-tuning): plan fixed before any run

**Question (RQ3).** In experiment 7 the policy that sees the NIS (`mean_cov_nis`), trained with a correctly tuned
filter only, collapsed under an overconfident filter (success 61.0 → 42.6%, keep-out 26.6 → 36.7%, ×1 → ×0.25),
while `mean` and `mean_cov` did not change. The explanation offered was that it never saw large NIS values in
training. If so, training with randomly mis-tuned filters should remove the collapse. This is a test of that one
explanation, not of covariance use (no policy in experiment 7 used the covariance for route choice).

**Runs.** Exactly experiment 7's setting, curriculum and evaluation (`scripts/run_curriculum.sh`), with filter
randomization added: variant `mean_cov_nis --rand` (q and r scales drawn independently and log-uniformly from
[0.25, 4] in every training episode, as in experiment 1), seeds 0 to 4, 2,000,000 steps, keep-out −10 then −50
after 1,000,000, time limit 400, gap shadow 0.9. Evaluation on the same 800 test episodes at ×1 and ×0.25, then
the route classification. `scripts/run_nis_rand.sh` (5 runs). Comparison groups are experiment 7's
`mean_cov_nis` and `mean_cov` runs, unchanged.

**Precondition.** `mean_cov_nis_rand` reaches the goal in at least 60% of the test episodes at ×1 (mean over
seeds). If not met: "not learned with randomized training", reported as such.

**Tests.** Seed = unit; between groups difference of means over seeds, 95% percentile bootstrap resampling seeds
within each group, 10,000 resamples; supported if the interval lies above 0. No correction for multiple tests.
- **R1:** keep-out(`mean_cov_nis`) − keep-out(`mean_cov_nis_rand`) at ×0.25 > 0.
- **R2:** success drop from ×1 to ×0.25, per seed, `mean_cov_nis` − `mean_cov_nis_rand` > 0.
Answer fixed now: "randomized training removes the fragility" requires the precondition, R1 and R2. Precondition
met but R1 or R2 not supported: "fragility not shown to be removed". Precondition not met: "not learned with
randomized training".

**Descriptive (not tested).** Success, keep-out, timeout and gap-attempt rates per group and scale; per group the
×1 − ×0.25 change of success and keep-out with a paired interval; keep-out at ×0.25 of `mean_cov_nis_rand` against
`mean_cov`. Analysis: `scripts/analyze_nis_rand.py results/exp7/level8 results/exp8/level8`.

**Caveat fixed now.** The comparison group was trained in experiment 7, not alongside; code and settings are
identical except `--rand`. A different robustness result at ×4 (underconfidence, experiment 1) is not tested
here; only ×1 and ×0.25 are evaluated, as in experiment 7.

## 2026-11-24: experiment 8 (NIS policy with randomized mis-tuning), outcome

5 of 5 runs finished, none failed; the route re-run matched `eval.csv` in every episode. Analysis:
`scripts/analyze_nis_rand.py results/exp7/level8 results/exp8/level8` (output `results/exp8/summary.md`).

**Precondition not met:** `mean_cov_nis_rand` reaches the goal in 55.8% of the test episodes at ×1 (required 60%;
seeds 42.1 to 62.1%). By the rule fixed in the plan the answer is **"not learned with randomized training"**.

**Tests, reported as planned:**
- R1, keep-out at ×0.25, `mean_cov_nis` − `mean_cov_nis_rand` = +5.8 [−4.0, +16.7]: not supported (36.7% against
  31.0%).
- R2, success drop ×1 − ×0.25, `mean_cov_nis` − `mean_cov_nis_rand` = +14.8 [+4.2, +27.8]: supported.

**Descriptive observations (not tested):**
- The sensitivity to overconfidence is largely gone: from ×1 to ×0.25 `mean_cov_nis_rand` loses 3.6 points of
  success [+2.1, +5.8] and its keep-out rate does not rise (30.7 → 31.0%), against 18.4 points and 26.6 → 36.7%
  for `mean_cov_nis`.
- But its level is worse at ×1: success 55.8% against 61.0%, keep-out 30.7% against 26.6%. Under the overconfident
  filter it is therefore not clearly safer than `mean_cov_nis` (R1), and it enters keep-out zones more often than
  `mean_cov` (+9.1 [+3.8, +15.2] at ×0.25).
- It heads for the gap more often than any experiment 7 policy (87.0 / 86.1% with / without shadow at ×1), again
  without regard to the shadow.

**Reading.** Randomized training removed the collapse, consistent with the explanation that the ×1-trained
policy failed on NIS values it never saw; but it did so by making the policy insensitive to the filter's tuning at
a lower level of performance, not by making it safe under overconfidence. The planned answer stands: not learned
with randomized training.
