# Related Work

Compiled 2026-11-03. Every entry was checked against a primary source: proceedings, journal page, arXiv record or the paper's PDF. The **Verified** line says what was confirmed. "Abstract only" means the full text was not read; read it before making any claim about the paper in a report.

Working question, for reference: **when does an RL navigation policy benefit from seeing its state estimator's covariance, and what happens when that covariance is wrong?**

---

## A. RL policies that use localization uncertainty (closest prior work)

**A1. Puthumanaillam, Padrao, Fuentes, Bobadilla, Ornik. "GUIDEd Agents: Enhancing Navigation Policies through Task-Specific Uncertainty Abstraction in Localization-Limited Environments." IEEE RA-L (accepted, per arXiv comments).** [arXiv:2410.15178](https://arxiv.org/abs/2410.15178)
SAC policy whose observation is augmented with the current localization uncertainty, a 95% confidence radius from the estimator covariance, plus a task-specific map of how much uncertainty is acceptable where. Real autonomous surface vessel on a lake. The agent learns to request exact GPS near obstacles and use cheap noisy estimates in open water.
*Difference:* **Closest prior work; the core of "policy sees covariance" is done here.** Their baselines have no pure "append covariance" variant and no recurrent policy (plain SAC gets neither the uncertainty nor the map). Degradation is a choice the agent makes (request GPS), not a time-varying schedule. The estimator is assumed correctly calibrated.
*Verified:* full text (arXiv HTML v4). RA-L acceptance is from arXiv comments, not the IEEE page.

**A2. Puthumanaillam, Padrao, Fuentes, Bobadilla, Ornik. "Enhancing Robot Navigation Policies with Task-Specific Uncertainty Managements." arXiv 2025.** [arXiv:2505.13837](https://arxiv.org/abs/2505.13837)
Same GUIDE / uncertainty-map framework, presented with real-world navigation results.
*Difference:* Same group and idea as A1. The relation between the two versions is not stated on the arXiv page.
*Verified:* abstract only.

**A3. Lin, Ji, Wei, Niu. "Reinforcement Learning-based Mapless Navigation with Fail-safe Localisation." TAROS 2021.** [PDF](https://lcas.lincoln.ac.uk/wp/wp-content/uploads/2021/09/p1.01-TAROS2021paper31.pdf)
RL mapless navigation where the pose comes from a particle filter instead of ground truth; the policy learns to avoid feature-poor areas where localization is unreliable. Simulation only.
*Difference:* Shows the emergent "stay where localization works" behaviour with RL. It does not compare input representations or study a wrong filter.
*Verified:* title, authors and abstract from the PDF. The TAROS 2021 venue is inferred from the PDF's hosting URL, **not from proceedings**; check before citing.

**A4. Bockrath, Ernst, Nadeem, Pedraza, Dera. "Trustworthy navigation with variational policy in deep reinforcement learning" (Trust-Nav). Front. Robot. AI 12:1652050, 2025.** DOI 10.3389/frobt.2025.1652050, [article](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1652050/full)
Bayesian DRL policy propagating variational covariance to estimate action uncertainty; localization and mapping uncertainty enters through a D-optimality reward term. Gazebo.
*Difference:* Uncertainty shapes the reward, not the policy input; no miscalibration study.
*Verified:* journal page, PMC record, and authors from the PDF.

**A5. Fan, Long, Liu, Pan, Yang, Manocha. "Learning Resilient Behaviors for Navigation Under Uncertainty." ICRA 2020.** [arXiv:1910.09998](https://arxiv.org/abs/1910.09998)
Uncertainty-aware navigation network with a predictor of *environmental* uncertainty; compares over-confident, balanced and over-conservative policies.
*Difference:* Environmental, not localization, uncertainty. Its over- vs under-confidence framing is useful for our miscalibration experiment.
*Verified:* arXiv record (comments: accepted to ICRA 2020).

**A6. Kahn, Villaflor, Pong, Abbeel, Levine. "Uncertainty-Aware Reinforcement Learning for Collision Avoidance." arXiv 2017.** [arXiv:1702.01182](https://arxiv.org/abs/1702.01182)
Model-based RL where the uncertainty of a learned collision predictor (bootstrap + dropout) sets the robot's speed; quadrotor and RC car.
*Difference:* Uncertainty of a learned model (epistemic), not of a state estimator. Useful precedent for "slow down when uncertain" as a measurable behaviour.
*Verified:* abstract only.

**A7. Chaplot, Parisotto, Salakhutdinov. "Active Neural Localization." ICLR 2018.** [arXiv:1801.08214](https://arxiv.org/abs/1801.08214)
Differentiable belief representation plus an RL policy trained end to end to localize in as few steps as possible.
*Difference:* Localization is the task itself; we study navigation to a goal while an external estimator localizes.
*Verified:* ICLR 2018 listing and arXiv.

## B. Classical planning in belief space

**B1. Roy, Thrun. "Coastal Navigation with Mobile Robots." NIPS 1999, pp. 1043–1049.** [proceedings](https://papers.neurips.cc/paper_files/paper/1999/file/df9028fcb6b065e000ffe8a4f03eeb38-Paper.pdf)
Plans in an augmented pose-plus-uncertainty space and prefers routes that keep localization good, like ships following a coast; fewer lost robots, especially when localization is degraded.
*Difference:* The classical version of the behaviour we hope RL discovers. We should measure whether our policies show "coastal" behaviour (time spent near landmarks).
*Verified:* NeurIPS proceedings, DBLP.

**B2. Prentice, Roy. "The Belief Roadmap: Efficient Planning in Belief Space by Factoring the Covariance." IJRR 28(11–12):1448–1465, 2009.** DOI 10.1177/0278364909341659
Probabilistic roadmap over Gaussian beliefs, with a factored covariance update that makes planning fast.
*Difference:* Model-based planner that assumes a correct filter model; a natural non-learned baseline if time allows.
*Verified:* MIT DSpace and author PDF.

**B3. Platt, Tedrake, Kaelbling, Lozano-Pérez. "Belief Space Planning Assuming Maximum Likelihood Observations." RSS 2010.** DOI 10.15607/RSS.2010.VI.037
Deterministic belief dynamics under the maximum-likelihood observation assumption, solved with LQR or a planner, with replanning.
*Difference:* Same as B2: requires the observation and noise model, which is exactly what goes wrong under miscalibration.
*Verified:* RSS VI proceedings, DBLP.

**B4. Kaelbling, Littman, Cassandra. "Planning and Acting in Partially Observable Stochastic Domains." Artificial Intelligence 101(1–2):99–134, 1998.** DOI 10.1016/S0004-3702(98)00023-X
The standard POMDP formulation and exact solution methods.
*Difference:* Theoretical framing: a mean plus covariance is a sufficient statistic only if the filter is right. That is the point our miscalibration study tests.
*Verified:* DBLP and journal DOI.

## C. Deep RL under partial observability

**C1. Ni, Eysenbach, Salakhutdinov. "Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs." ICML 2022, PMLR 162:16691–16723.** [arXiv:2110.05038](https://arxiv.org/abs/2110.05038)
A carefully tuned recurrent model-free agent matches or beats specialised POMDP methods on 18 of 21 environments.
*Difference:* The reason a recurrent policy on raw measurements **must** be a baseline. If it matches "mean + covariance", the filter's covariance adds nothing the network cannot learn.
*Verified:* PMLR proceedings.

**C2. Igl, Zintgraf, Le, Wood, Whiteson. "Deep Variational Reinforcement Learning for POMDPs." ICML 2018, PMLR 80:2117–2126.** [arXiv:1806.02426](https://arxiv.org/abs/1806.02426)
The agent learns a generative model and runs inference in it to form a belief, instead of relying on an RNN.
*Difference:* A learned belief; we use an engineered EKF belief and ask whether it helps or hurts.
*Verified:* PMLR proceedings.

**C3. Pinto, Andrychowicz, Welinder, Zaremba, Abbeel. "Asymmetric Actor Critic for Image-Based Robot Learning." RSS 2018.** DOI 10.15607/RSS.2018.XIV.008
The critic sees the full simulator state while the actor sees only images; transfers sim to real.
*Difference:* Standard trick when the true state exists in simulation. One of our policy variants: privileged critic, estimator-fed actor.
*Verified:* RSS XIV proceedings.

**C4. Lee, Hwangbo, Wellhausen, Koltun, Hutter. "Learning Quadrupedal Locomotion over Challenging Terrain." Science Robotics 5(47), 2020.** DOI 10.1126/scirobotics.abc5986
Blind locomotion learned in simulation with privileged learning, zero-shot transfer to natural terrain.
*Difference:* Example of privileged-information training; background for C3-style variants.
*Verified:* journal DOI and arXiv record. Teacher-student details not read in full.

## D. Robustness to model error and sim-to-real

**D1. Peng, Andrychowicz, Zaremba, Abbeel. "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization." ICRA 2018.** DOI 10.1109/ICRA.2018.8460528
Randomizing simulator dynamics during training makes policies robust to the real dynamics, including calibration error.
*Difference:* We propose the estimator-side analogue: randomize the **filter's noise tuning** during training so the policy does not over-trust a specific covariance.
*Verified:* IEEE DOI and arXiv.

**D2. Panda, Guo. "Belief-Adaptive Online Autonomy for Quadrotor UAV Navigation under GNSS Degradation in Urban Environments." arXiv 2026.** [arXiv:2609.14806](https://arxiv.org/abs/2609.14806)
EKF with an online-adapted GNSS-trust belief driven by filter consistency signals; simulated urban UAV with multipath and latency.
*Difference:* Fixes the filter, no learned policy. Shows the miscalibration problem is current; a consistency-adapted EKF could be a mitigation baseline.
*Verified:* abstract only.

## E. Evaluation practice in RL

**E1. Henderson, Islam, Bachman, Pineau, Precup, Meger. "Deep Reinforcement Learning that Matters." AAAI 2018.** [arXiv:1709.06560](https://arxiv.org/abs/1709.06560)
Shows how seeds, hyperparameters and codebases swing deep RL results; proposes reporting guidelines.
*Verified:* arXiv and AAAI listing.

**E2. Agarwal, Schwarzer, Castro, Courville, Bellemare. "Deep Reinforcement Learning at the Edge of the Statistical Precipice." NeurIPS 2021 (Outstanding Paper).** [arXiv:2108.13264](https://arxiv.org/abs/2108.13264)
Recommends interval estimates, interquartile mean and probability of improvement over point estimates; `rliable` library.
*Difference:* We will report with `rliable`-style bootstrap intervals over training seeds.
*Verified:* arXiv, Google Research and NeurIPS listings.

## F. Tools

**F1. Towers et al. "Gymnasium: A Standard Interface for Reinforcement Learning Environments." NeurIPS Datasets and Benchmarks 2025.** [arXiv:2407.17032](https://arxiv.org/abs/2407.17032)
*Verified:* arXiv (acceptance stated in the record).

**F2. Raffin, Hill, Gleave, Kanervisto, Ernestus, Dormann. "Stable-Baselines3: Reliable Reinforcement Learning Implementations." JMLR 22(268):1–8, 2021.** [JMLR](https://jmlr.org/papers/v22/20-1364.html)
*Verified:* JMLR page.

**F3. Moore, Stouch. "A Generalized Extended Kalman Filter Implementation for the Robot Operating System." IAS-13, 2014, AISC vol. 302, pp. 335–348.** DOI 10.1007/978-3-319-08338-4_25
The `robot_localization` package; the EKF we use for the ROS 2 transfer check.
*Verified:* Springer DOI and ROS docs.

**F4. Macenski, Martín, White, Ginés Clavero. "The Marathon 2: A Navigation System." IROS 2020, pp. 2718–2725.** DOI 10.1109/IROS45743.2020.9341207
Nav2, the ROS 2 navigation stack; context for the ROS 2 deployment.
*Verified:* IEEE record and arXiv.

---

## Gap analysis

### What is already done
- **An RL policy that sees localization uncertainty and learns to manage it:** GUIDEd Agents (A1, RA-L) and Lin et al. (A3). The headline "the policy learns to seek good localization" is not new, and neither is the classical version (B1, 1999).

### What I did not find (two searches each; not a systematic review)
1. **A fair test of whether the covariance adds anything.** A1's baselines lack both "mean + covariance appended" and a recurrent policy on raw measurements. C1 suggests a recurrent policy may recover the same information unaided.
2. **What happens when the estimator's covariance is wrong.** Every paper above assumes the filter is calibrated. Real filters (for example `robot_localization` configs) are hand-tuned and often over- or under-confident. A policy trained to trust the covariance could become *more* dangerous than a mean-only policy when the filter is overconfident.
3. **Mitigation by randomizing the filter tuning in training**, the estimator analogue of dynamics randomization (D1).

### Proposed question (narrowed)
> **Does giving an RL navigation policy its EKF's covariance improve robustness under time-varying sensor degradation, beyond what a recurrent policy learns from raw measurements, and how does that benefit change when the filter is mis-tuned at deployment?**

Hypotheses:
- **H1:** With a calibrated filter, mean + covariance beats mean only under degradation, and roughly matches a recurrent policy on raw measurements.
- **H2 (headline):** With an overconfident filter at test time, the covariance-conditioned policy degrades more than the mean-only and recurrent policies.
- **H3:** Randomizing the filter's noise parameters during training removes most of the H2 drop.
- **H4:** Policies that see covariance show more "coastal" behaviour (more time within beacon range, lower speed under high uncertainty), measured directly.

H2 and H3 are the contribution; H1 and H4 replicate known results in a controlled setting. If H2 turns out false, that is still a useful negative result: covariance inputs are safe even when mis-tuned.

---

## Second novelty check (2026-11-03)

Four more extended searches, focused on the parts we claim are new. New relevant papers:

**N1. Ristic, Arulampalam. "Reinforcement Learning Trained Observer Control for Bearings-Only Tracking." arXiv 2026.** [arXiv:2605.02120](https://arxiv.org/abs/2605.02120)
DQN whose observation is the cubature Kalman filter's mean **and covariance** (a belief-MDP); fixed noise parameters, no test with mis-specified filter noise.
*Verified:* full text (arXiv HTML).

**N2. Chen et al. "Deep Reinforcement Learning for Localizability-Enhanced Navigation in Dynamic Human Environments." arXiv 2023.** [arXiv:2303.12354](https://arxiv.org/abs/2303.12354)
PPO navigation with an augmented state including the confidence of the localization result; improves lost rate and arrival rate. No miscalibration test is mentioned.
*Verified:* abstract only.

**N3. Ji, Mun, Kim, Hwangbo. "Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion." IEEE RA-L 2022, DOI 10.1109/LRA.2022.3151396.** [arXiv:2202.05481](https://arxiv.org/abs/2202.05481)
Trains a learned state estimator together with the policy and randomizes observation noise for sim-to-real.
*Verified:* title, authors and RA-L acceptance with DOI from the PDF's first page.

**N4. Li, Peng, Abbeel, Levine, Berseth, Sreenath. "Reinforcement Learning for Versatile, Dynamic, and Robust Bipedal Locomotion Control." arXiv 2024.** [arXiv:2401.16889](https://arxiv.org/abs/2401.16889)
Reports that estimator error on hardware is large and recommends putting the estimator in the training loop.
*Verified:* title and authors from the PDF; **venue not verified**.

**N5. Doyle. "Guaranteed Margins for LQG Regulators." IEEE Trans. Automatic Control 23(4):756–757, 1978.** DOI 10.1109/TAC.1978.1101812
Abstract: "There are none." A controller with a Kalman filter in the loop has no guaranteed robustness margins, unlike pure state feedback.
*Difference:* The classical model-based version of our H2 question. We ask whether a **learned** policy that conditions on the filter's covariance inherits this fragility when the filter is mis-tuned.
*Verified:* Caltech repository and IEEE DOI.

### Updated verdict
- **Not new:** feeding filter covariance to an RL policy (A1, N1, N2); putting the estimator in the training loop and randomizing observation noise (N3, N4, D1).
- **Not found in 6 searches:** a controlled study of what happens when the filter's **self-reported** covariance is wrong at deployment, for a policy that learned to rely on it, compared with mean-only and recurrent policies; and randomizing the filter's **assumed** noise (its confidence), as opposed to the sensor noise.
- **Framing:** this is the learned-policy counterpart of Doyle 1978. It's a narrow, empirical contribution suited to a workshop paper, not a new method. Absence from web searches is not proof of novelty; a Google Scholar check and the supervisor's knowledge of the field are still needed.


PDFs of the papers are not redistributed here; the references above identify them.

---

## Third novelty check (2026-11-04): citation chaining

Method: OpenAlex API. I listed the papers citing GUIDEd Agents (1), Trust-Nav (3) and Doyle 1978 (799, filtered to "reinforcement learning", "learned policy", "neural network controller" and "robust policy"), then ran 8 structured keyword queries. The Semantic Scholar API was rate-limited. The PDFs are not redistributed here.

**T1. Venkataraman, Seiler. "Recovering Robustness in Model-Free Reinforcement Learning." ACC 2019.** [arXiv:1810.09337](https://arxiv.org/abs/1810.09337)
Poses LQG as model-free RL. Shows that RL with partial observations can have poor robustness margins (Doyle's point, for RL), and recovers robustness by injecting random input perturbations during training.
*Difference:* **The Doyle-for-RL framing and the "randomize during training" fix exist, for linear LQG and input perturbations.** We study nonlinear navigation, a policy whose input includes the filter covariance, and miscalibration of the filter itself. Must be cited prominently, and the Doyle link can no longer be our headline.
*Verified:* PDF.

**T2. Xu, Lee, Matni, Jayaraman. "How Are Learned Perception-Based Controllers Impacted by the Limits of Robust Control?" 2021.** [arXiv:2104.00827](https://arxiv.org/abs/2104.00827)
Asks whether classical control-difficulty metrics predict RL performance and sample complexity under partial observability (cartpole from images).
*Difference:* control-theoretic limits versus RL, but no estimator covariance and no miscalibration.
*Verified:* abstract and PDF title.

**T3. Zhang, Chen, Xiao, Li, Liu, Boning, Hsieh. "Robust Deep Reinforcement Learning against Adversarial Perturbations on State Observations" (SA-MDP). NeurIPS 2020.** [arXiv:2003.08938](https://arxiv.org/abs/2003.08938)
The standard framework for policies whose observations deviate from the true state; regularizes the policy against bounded perturbations. Large follow-up literature.
*Difference:* adversarial, bounded, unstructured perturbations. Ours is systematic, physically motivated miscalibration that changes both the mean (through the gain) and the reported covariance. **A reviewer will ask "isn't this just observation robustness?"**, so we must answer it, and SA-MDP regularization is a candidate baseline.
*Verified:* PDF, including the venue line.

**T4. Santos-Pascual, Ríos Insua. "Adversarial observations in probabilistic State-Space Models for robust Reinforcement Learning." 2026.** [arXiv:2606.20880](https://arxiv.org/abs/2606.20880)
Adversarial but statistically plausible observations on linear state-space models shift the belief and hurt RL agents; defence by directional covariance adaptation.
*Difference:* closest new hit. Adversarial attacker versus our mis-tuned filter; linear models versus nonlinear navigation; they defend the filter, we study and train the policy.
*Verified:* abstract and PDF title.

Also searched, with nothing found: policies that receive filter-consistency statistics (NIS or innovations) as input in order to detect a lying filter.

### Revised verdict (2026-11-04)
- **Taken:** covariance as policy input (A1, N1, N2); estimator in the training loop (N3, N4); the Doyle-for-RL robustness framing and training-time randomization as the fix (T1, linear case); robustness to perturbed observations (T3 and its literature); adversarial plausible observations on state-space models (T4).
- **Still open, as far as found:** nonlinear navigation policies conditioned on a **mis-tuned** filter's covariance (systematic, not adversarial), compared with mean-only and recurrent policies; filter-confidence randomization; and a policy that also sees **consistency statistics** (NIS) so it can detect that its filter is wrong.
- **Novelty level:** a narrow, combination-type empirical gap, honest for a workshop paper, not a field-opening idea. The NIS-input idea is the most original piece and could become the method contribution.

## Fourth check (2026-11-17): when do RL policies use their uncertainty?

Question after experiments 1 to 5: is there work on **when** a learned navigation policy uses an uncertainty
input, and on NIS-based covariance inflation? Web searches plus a re-read of the
closest papers for how their policies were made to use the uncertainty.

**How the positive prior results got their policies to use uncertainty** (read from the papers):
- Uncertainty in the **reward**: Lin et al. 2021 add a penalty for getting lost and call it critical for the
  behaviour; Chen et al. 2023 state that "it is essential to incorporate information about localization quality
  into the robot's state and use a reward function that gives frequent feedback on the behaviors that affect
  localization"; Trust-Nav (Bockrath et al. 2025) puts localization uncertainty into the reward; Ristic and
  Arulampalam 2026 reward filter consistency (Mahalanobis distance) directly.
- Uncertainty **hard-wired** into the policy: Fan et al. 2020 map the predicted uncertainty to the variance of the
  action distribution through a fixed function, so conservative behaviour does not have to be learned.
- Uncertainty that the policy **controls and is told where it matters**: GUIDEd Agents (Puthumanaillam et al.)
  give the policy a map of acceptable uncertainty (TSUM) and an action that buys precise localization (a GPS fix),
  and the task is only completed with enough precision in critical regions. Their plain SAC baseline has neither
  the map nor the uncertainty input, so the case "uncertainty as input, task reward only" is not tested there.

**What I did not find:** a study of whether a policy that receives its filter's covariance learns to use it for
safety when the reward is the task reward only (success, collision, forbidden zone), or of the conditions under
which it does. Our experiments 1 to 5 are exactly this case, with a negative answer so far. Not a systematic review.

**NIS-based inflation is not new.** Innovation-based adaptive Kalman filtering goes back to Mehra 1970 (whiteness
test of the innovations, estimation of Q and R; IEEE TAC 15(2):175-184, doi:10.1109/TAC.1970.1099422) and is
standard in INS/GPS (Mohamed 1999, UCGE report 20127; Mohamed and Schwarz 1999, J. Geodesy,
doi:10.1007/s001900050236, not read). Covariance scaling from innovations is a known family. A recent example uses
an NIS feedback law to set covariance compensation online (Jiang, Tao, Liu, Moura, CAR-EnKF, arXiv:2604.17343);
whether it uses a moving average like ours was not checked. Our classical NIS correction,
sigma * sqrt(max(1, NIS_ema / 2)), is a simple member of this family and must not be claimed as a contribution.

### Verdict (2026-11-17)
- The question "under which task conditions does a policy learn to use its covariance from the task reward alone"
  looks open, and prior positive results sidestep it by design (reward terms, hard-wiring, controllable
  uncertainty with an explicit tolerance map). This supports the reframed RQ2.
- The NIS correction is prior art; its role in the project is a tool and a reference, not a method contribution.
