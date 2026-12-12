# Working Theory of Strict Single-Arrival Online Generative Learning

This document states the **implementation-independent mathematical theory** of strict `batch_size = 1` chronological generative learning and world modeling. It is deliberately decoupled from specific training algorithms, candidate configurations, source files, and benchmark tables. All empirical outcomes, dead-end analyses, and frontier measurements live separately in [`docs/theory-learnings.md`](theory-learnings.md).

Machine-readable bindings live in [`configs/forge/theory.json`](../configs/forge/theory.json) and point unidirectionally to problem-side learning demands in [`configs/forge/capabilities.json`](../configs/forge/capabilities.json). No theory count or taxonomy is permanent: theories may be added, split, contested, falsified, or retired whenever controlled experiments demand it.

---

## Cross-Cutting Principles

### Principle A: Strict Single-Arrival Causality

Consider a chronological observation stream $\{x_t\}_{t=1}^{T}$ emitted by a potentially non-stationary, non-Markovian data law $P(x_t \mid x_{<t})$. At step $t$:

1. The learner may serve a prediction $\hat{x}_t$ conditioned solely on a bounded causal state $s_{t-1} = \Phi(s_{t-2}, x_{t-1})$ computed from strictly past observations.
2. After $x_t$ arrives, exactly one real observation ($B = 1$) and one model draw ($B = 1$) are available for parameter and state updates. Retrospective batch shuffling, stored-observation buffers, and future lookahead are excluded.

Because minibatch averaging is absent ($B = 1$), gradient variance and recency correlation cannot be amortized across simultaneous i.i.d. samples. Stability and retention must emerge from causal state design, bounded step geometry, and frequency-decoupled support representations.

### Principle B: Representation Signal-to-Noise and Geometric Equivariance

Let a target transition map an observation-action history $h_{t-1}$ to an outcome $x_t \in \mathcal{X}$ through an internal latent coordinate $z \in \mathbb{R}^{d_z}$ with intrinsic perturbation scale $\sigma_z > 0$.

1. **Resolution floor:** Any variation $\Delta x$ whose encoded projection satisfies $\lVert \Delta z \rVert_2 \lesssim \sigma_z$ is statistically drowned by latent perturbation noise. Fine-scale physical displacements and sparse action signals therefore require sufficient coordinate signal-to-noise ratio above $\sigma_z$ and observation gating thresholds strictly below the smallest informative command norm.
2. **Structural invariance and equivariance:** When the underlying law exhibits additive superposition (multi-operand composition) or translational shift equivariance (continuous spatial kinematics), destructive nonlinear normalizations (such as projecting multi-operand contexts onto the unit sphere) or non-equivariant coordinate bases destroy out-of-support generalization even when training fit is exact.

### Principle C: Causal State Sufficiency and Shortcut Avoidance

A conditional world model learns a distribution $Q_\theta(x_t \mid s_{t-1})$. Whenever the training stream contains spurious correlations between instantaneous appearance and future outcomes, a learner can minimize single-step training error via direct observation shortcuts while ignoring latent history variables.

Such shortcuts break along two distinct boundaries:
- **Ambiguous instantaneous states:** Identical current frames preceded by different histories require $s_{t-1}$ to remain sufficient for the true conditional law $P(x_t \mid x_{<t})$.
- **Closed-loop self-feeding:** When generated predictions $\hat{x}_t$ replace true observations in $s_t = \Phi(s_{t-1}, \hat{x}_t)$, any off-manifold error or shortcut dependence amplifies across rollout depth.

---

## Modular Theories

### 1. Sequential Measure Retention Under Non-IID Arrivals

**Claim.** Under strictly chronological single-arrival updates, prolonged homogeneous blocks (dwell length $L \gg 1$) and skewed arrival frequencies ($w_{\min} \ll w_{\max}$) induce exponential recency overwrite of inactive support regions whenever all modes share unconstrained, arrival-coupled plasticity.

**Mathematical structure.**
- Let a discrete finite-support target have distribution $p = (p_1, \dots, p_M)$ and let a model assign total probability mass $q_{\mathrm{valid}} \in [0, 1]$ inside valid target mode neighborhoods with per-mode masses $q_m$ ($\sum_{m=1}^{M} q_m = q_{\mathrm{valid}}$). By the triangle inequality, total variation against $p$ satisfies the exact lower bound:
  $$\mathrm{TV}(q, p) \ge 1 - q_{\mathrm{valid}}.$$
  Occupancy balance cannot compensate for blurred or off-mode samples; sharp valid support is mathematically prerequisite to low total variation.
- Under single-arrival dwells of length $L$, naive arrival-weighted updates decay inactive mode weights as $(1 - \eta)^L$, starving minority or dormant modes unless conditional support memory decouples stored mode identity from instantaneous arrival rate.
- Conversely, isotropic repulsive penalties across discrete low-cardinality modes push probability mass off point-like supports, inflating invalid mass $1 - q_{\mathrm{valid}}$ and violating the TV bound.

**Falsifier.** A strictly single-arrival learner passes cyclic uniform acquisition yet loses mode coverage or calibrated rare-mode occupancy across correlated dwell blocks ($L \ge 16$ or variable $L \in \{4, 8, 16, 32\}$) or skewed $5{:}5{:}5{:}1$ streams.

---

### 2. Causal History Disambiguation and Distractor-Invariant Recall

**Claim.** On non-Markovian streams where instantaneous frames are ambiguous, predictive identifiability requires separating fast temporal-difference information (for adjacent-frame velocity disambiguation) from contrast-gated persistent state (for retaining discrete cues across identical uninformative distractors).

**Mathematical structure.**
- If causal state updates strictly as a linear exponentially weighted average $s_t = (1 - \alpha) s_{t-1} + \alpha \psi(x_t)$, then across $k$ consecutive identical distractor frames $x_{t+1} = \dots = x_{t+k} = d$, the cue signal decays geometrically as $(1 - \alpha)^k$ while the adjacent frame difference $x_{t+j} - x_{t+j-1} = 0$ vanishes immediately after $j = 1$.
- Preserving delayed cues without erasing short-term kinematics requires an asymmetric write law: immediate appearance and local velocity channels respond every step, while long-horizon content channels update selectively when an arrival carries nonzero innovation relative to uninformative background states.

**Falsifier.** A causal state model that accurately disambiguates immediate direction on ambiguous interior frames collapses to chance accuracy when four pixel-identical distractors separate cue and outcome.

---

### 3. Conditional Multimodal Branching and Closed-Loop Trajectory Coherence

**Claim.** Stochastic future dynamics from an identical history $s_{t-1}$ cannot be represented by any deterministic map $s_{t-1} \mapsto \hat{x}_t$: deterministic conditional estimators minimize squared error at the conditional expectation $\mathbb{E}[x_t \mid s_{t-1}]$, which lies in zero-density valleys between branches. Sustaining multi-step rollouts without teacher forcing further requires that latent branch identity remain fixed along a trajectory and that generated outputs stay inside the invariant support of the transition operator.

**Mathematical structure.**
- Suppose $P(x_t \mid s_{t-1}) = \frac{1}{2} P_L + \frac{1}{2} P_R$ with disjoint supports. A conditional distribution requires a non-degenerate latent variable $z$ coupled to $s_{t-1}$ so distinct draws cover both $P_L$ and $P_R$ with balanced mass.
- Across multi-step closed-loop rollouts ($h \ge 3$ steps for persistent forks; $h = 8$ steps for geometric orbits and bidirectional domain cycles), self-feeding induces a composed operator $\mathcal{T}_\theta^{(h)}$. Per-step marginal validity does not prevent branch switching between steps $j$ and $j+1$ unless each rollout preserves its trajectory identity; likewise, small geometric drift compounds across $h$ steps unless $\mathcal{T}_\theta$ contracts deviations back onto the target manifold.

**Falsifier.** A learner meets single-step branching balance yet exhibits mid-rollout branch switching ($\text{consistency} < 0.95$) or closed-loop orbit/cycle divergence over $3$–$8$ self-fed steps without teacher forcing.

---

### 4. Compositional Structure and Out-of-Support Kinematic Extrapolation

**Claim.** Generalizing from a small chronological set of transitions to unseen spatial patches, novel multi-operand symbolic combinations, or velocities strictly outside the training speed hull requires preserving algebraic superposition and geometric equivariance in the conditional representation. Pure nearest-exemplar lookup snaps novel queries to previously seen targets and therefore fails systematically outside training support.

**Mathematical structure.**
- Consider an additive compositional map $y = f(a, b)$ observed sequentially as pairs $(a_t, b_t) \mapsto y_t$. Projecting combined context features onto a fixed norm sphere introduces nonlinear cross-term distortion that breaks linear separability of unseen carry combinations; retaining unnormalized linear superposition preserves compositional generalization.
- Consider a constant-velocity spatial point moving at speed $v$ outside $[v_{\min}^{\text{train}}, v_{\max}^{\text{train}}]$. Convex combinations of training frames remain bounded inside the training hull and produce smeared or clamped predictions. Accurate extrapolation requires inferring continuous kinematic coordinates $(p_t, v_t)$ from the observed prefix and propagating them through a shift-equivariant map.

**Falsifier.** A learner achieves near-zero error on seen training pairs or interpolated speeds while failing unseen carry combinations, unseen spatial patches, or extrapolated speeds outside the training hull.

---

### 5. Action-Conditioned Continuous Physical Transition Identifiability

**Claim.** Predicting millimetre-scale continuous one-step physical displacements $\Delta q_t = q_{t+1} - q_t$ from chronological state-action streams $(q_t, a_t) \mapsto \Delta q_t$ requires:
1. Unbounded invertible displacement encodings capable of representing both millimetre precision and rare high-velocity impacts without saturation clipping.
2. State gating thresholds below the smallest informative sparse action norm so low-amplitude control inputs are never silenced.
3. Full-rank continuous coordinate preservation with latent signal-to-noise ratio well above intrinsic perturbation scale, preventing collapse toward zero-motion persistence ($\Delta \hat{q}_t = 0$).

**Mathematical structure.**
- Let $\text{RMSE}_0 = \sqrt{\mathbb{E}[\lVert \Delta q_t \rVert_2^2]}$ be the zero-motion persistence baseline. Relative MSE $\text{rMSE} = \mathbb{E}[\lVert \Delta \hat{q}_t - \Delta q_t \rVert_2^2] / \text{RMSE}_0^2$ and moving-coordinate sign accuracy separate genuine action-conditioned physical modeling from trivial persistence or reversed-action failures.
- Under single-arrival updates, unaveraged live parameter jitter around zero displacement flips signs on small moving coordinates even when mean squared error is low; variance-controlled serving iterates are required to stabilize directional accuracy across sustained terminal windows.

**Falsifier.** A learner produces finite predictions yet fails to improve substantially over zero-motion persistence ($\text{rMSE} \le 0.80$), fails $5\text{ mm}$ RMS error, or fails $75\%$ moving-coordinate direction accuracy on smooth reaching, grasping, or impulsive sliding episodes.

---

### 6. Hybrid Contact-Discontinuity Regime Switching

**Claim (Contested).** Non-prehensile manipulation (such as pushing a free object across a frictional table) obeys a hybrid piecewise-smooth transition law:
$$\Delta q_t = \begin{cases} f_{\text{free}}(q_t, a_t), & g(q_t, a_t) > 0 \quad (\text{no contact}), \\ f_{\text{contact}}(q_t, a_t), & g(q_t, a_t) \le 0 \quad (\text{stick/slip contact}), \end{cases}$$
where $g(q_t, a_t)$ is the signed actuator-object contact gap. Because the local Jacobian $\partial \Delta q_{\text{obj}} / \partial a_t$ jumps discontinuously from $0$ in free space to nonzero coupled motion at $g = 0$, a globally smooth single-regime conditional predictor blurs across the contact boundary — tracking free-space actuator motion accurately while systematically under-predicting object displacement.

**Why contested.** Current empirical evidence shows single-regime online models succeeding on grasp-lift and impulsive sliding contact while failing intermittent non-prehensile pushing. It remains open whether explicit contact-regime partitioning is necessary, or whether improved local conditioning and sample efficiency within $480$ single-arrival transitions can resolve the contact boundary without explicit regime splits.

**Falsifier.** A globally smooth single-regime strictly online predictor without contact-boundary partitioning achieves $\le 5\text{ mm}$ joint actuator-and-object RMSE, $\text{rMSE} \le 0.80$, and $\ge 75\%$ moving-direction accuracy across five terminal checks on intermittent non-prehensile pushing within $480$ transitions.

---

### 7. Closed-Loop Physical Rollout Stability Beyond One-Step Accuracy

**Claim (Proposed).** Meeting a tight one-step held-out physical displacement bound ($\le 5\text{ mm}$) is necessary but not sufficient for multi-step closed-loop physical world modeling. When predicted states $\hat{q}_{t+1} = q_t + \Delta \hat{q}_t$ are fed back into subsequent predictions alongside future action sequences $(a_{t+1}, \dots, a_{t+h-1})$, small directional biases and contact-boundary errors compound superlinearly with horizon $h$, driving simulated trajectories off the physical contact manifold.

**Falsifier.** Learners meeting one-step physical accuracy gates automatically preserve bounded multi-step closed-loop physical rollout error across contact transitions without additional trajectory-stability mechanisms.
