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

**Claim.** Non-prehensile rigid-body manipulation obeys a multi-boundary hybrid complementarity transition law governed by unilateral contact gap functions — actuator-object separation $g_{\text{act}}(q_t, a_t) \ge 0$, environmental support clearance $g_{\text{env}}(q_t) \ge 0$, and kinematic workspace limits $g_{\text{lim}}(q_t, a_t) \ge 0$ — together with dry Coulomb friction. Under finite chronological single-arrival streams ($B = 1$), learnability splits sharply between two distinct physical regimes:

1. **Impulsive-strike / ballistic-glide transfer:** After a brief contact impulse, the object separates ($g_{\text{act}} > 0$) and evolves smoothly along a low-dimensional, inertia-dominated glide manifold:
   $$\Delta q_{\text{obj}, t} = v_{\text{obj}, t} \Delta t + \delta_{\text{drag}}(v_{\text{obj}, t}), \qquad \frac{\partial \Delta q_{\text{obj}, t}}{\partial a_t} = 0,$$
   where post-impulse displacement tracks pre-step velocity nearly linearly ($\lVert \delta_{\text{drag}} \rVert \ll \lVert v_{\text{obj}, t} \Delta t \rVert$) and high-energy impacts excite boundary departures within the training stream. A globally smooth single-regime conditional predictor can therefore approximate impulsive sliding to millimetre accuracy.
2. **Sustained intermittent non-prehensile pushing and unilateral boundary switching:** Under sustained high-friction pushing, transitions switch piecewise-smoothly across coupled unilateral regime boundaries:
   $$\Delta q_t = \begin{cases} f_{\text{free}}(q_t, a_t), & g_{\text{act}}(q_t, a_t) > 0,\; g_{\text{env}}(q_t) = 0 \quad (\text{free-space approach on support}), \\ f_{\text{stick/slip}}(q_t, a_t), & g_{\text{act}}(q_t, a_t) \le 0,\; g_{\text{env}}(q_t) = 0 \quad (\text{active contact impulse \& friction}), \\ f_{\text{release}}(q_t, a_t), & g_{\text{env}}(q_t) < 0 \quad (\text{unilateral support release / free fall}), \end{cases}$$
   with additional unilateral saturation whenever the actuator encounters a kinematic stop ($g_{\text{lim}} \le 0$).

**Mathematical structure.**
- Factoring object displacement as $\Delta q_{\text{obj}, t} = v_{\text{obj}, t}\Delta t + \delta_t(q_t, a_t)$ separates smooth inertial continuation from contact-induced acceleration $\delta_t$.
- **Intermittent active-contact and stick-slip discontinuity:** Across $g_{\text{act}} = 0$, the local action-to-object Jacobian $\partial \Delta q_{\text{obj}} / \partial a_t$ jumps discontinuously from near-zero in free space to strong coupled transfer in contact, while Coulomb friction produces non-differentiable arrest impulses ($\lVert \delta_t \rVert$ comparable to $\lVert v_{\text{obj}, t}\Delta t \rVert$). Globally smooth single-regime predictors blur across $g_{\text{act}} = 0$, systematically under-predicting active contact transfer while smearing free-space stops.
- **Unobserved unilateral boundary release (zero-excitation axis shift):** Whenever a unilateral support constraint stays continuously active across all $T$ chronological training arrivals ($g_{\text{env}}(q_t) = 0$ for all $t \le T$), normal-axis position is nearly constant and normal-axis velocity is unexcited ($\mathrm{Var}(v_{\perp, t}) \approx 0$). Any non-equivariant empirical regressor either collapses toward zero displacement outside the training ball ($\Delta \hat{q}_{\perp} \to 0$ for stationary local smoothers) or extrapolates catastrophically along previously constant coordinates (for unregularized global linear fits). A single unobserved boundary-release transition of displacement magnitude $M_{\perp}$ across $K$ held-out probes of $d$ coordinates contributes $\Delta \mathrm{MSE} = M_{\perp}^2 / (K d)$, imposing an irreducible RMSE floor $M_{\perp} / \sqrt{K d}$ unless the predictor preserves **isotropic inertial-continuation equivariance** (transferring learned tangential velocity-to-displacement continuity to newly released axes) alongside bounded local conditioning across active-contact and workspace-stop boundaries.

**Competing explanations.** It remains open whether in-support on-table stick-slip pushing ($g_{\text{env}} = 0$ throughout) strictly requires explicit contact-gap regime partitioning, or can be resolved by a locally adaptive nonparametric estimator once unobserved unilateral support-release and workspace-limit boundary shifts are accounted for via inertial equivariance and bounded extrapolation.

**Falsifier.** A globally smooth, non-inertial single-regime strictly online predictor without contact-boundary partitioning or isotropic inertial-continuation equivariance achieves $\le 5\text{ mm}$ joint actuator-and-object RMSE, $\text{rMSE} \le 0.80$, and $\ge 75\%$ moving-direction accuracy across five terminal checks on sustained intermittent non-prehensile pushing within $480$ chronological transitions (spanning both active stick-slip contact and unilateral boundary release); or, restricted strictly to in-support on-table contact transitions ($g_{\text{env}} = 0$), explicit contact-gap partitioning fails to improve active-contact object RMSE or moving-direction accuracy over an equal-capacity smooth single-regime predictor.

---

### 7. Closed-Loop Physical Rollout Stability Beyond One-Step Accuracy

**Claim.** Meeting a tight one-step held-out physical displacement bound ($\le 5\text{ mm}$) is necessary but not sufficient for multi-step closed-loop physical world modeling. When predicted states $\hat{q}_{t+1} = q_t + \Delta \hat{q}_t$ are fed back into subsequent predictions alongside future action sequences $(a_{t+1}, \dots, a_{t+h-1})$, small directional biases and contact-boundary errors compound superlinearly with horizon $h$, driving simulated trajectories off the physical contact manifold unless the learned transition operator actively contracts self-fed causal state drift toward the clean physical transition manifold.

**Mathematical structure.**
- Let $\hat{s}_{t} = \Phi(\hat{s}_{t-1}, \hat{q}_t, a_t)$ denote the self-fed causal state along an open-loop rollout and $e_t = \hat{s}_t - s_t$ its accumulated deviation from the true trajectory. Even when one-step teacher-forced error $\lVert \mathcal{T}_\theta(s_t) - q_{t+1} \rVert$ is small, linearization yields $e_{t+1} \approx D_s \mathcal{T}_\theta(s_t) e_t + \epsilon_t$, whose error compounds as $\prod_{j=0}^{h-1} \lVert D_s \mathcal{T}_\theta(s_{t+j}) \rVert$ whenever off-manifold sensitivities exceed unity.
- Achieving closed-loop contraction without corrupting the target transition law requires an asymmetric separation: reference transition supervision must remain strictly anchored on unperturbed causal contexts $(s_t, q_{t+1})$, while the transition generator is additionally exposed to strictly causal, episode-isolated drift perturbations $\tilde{s}_t = s_t + \delta_t$ (constructed solely from past prediction residuals, zero future leakage) so its local Jacobian contracts off-manifold perturbations back onto the physical contact manifold.

**Falsifier.** Learners meeting one-step physical accuracy gates automatically preserve bounded multi-step closed-loop physical rollout error across contact transitions without additional trajectory-stability mechanisms; or adding causal self-fed state contraction paired with clean-transition reference anchoring fails to improve closed-loop rollout error and contact consistency over an equal-capacity teacher-forced predictor.

---

### 8. High-DoF Articulated Kinematic Spectral Bottlenecks

**Claim.** Predicting coordinated multi-effector continuous displacements $\Delta q_t \in \mathbb{R}^{d_y}$ of a high-degree-of-freedom articulated kinematic chain from chronological joint-and-actuator streams $u_t = (q_t, \dot{q}_t, a_t) \in \mathbb{R}^{d_{\text{in}}}$ ($d_{\text{in}} \gg d_y > 1$) under strict single-arrival ($B = 1$) updates is obstructed primarily by a **coupled two-sided spectral rank bottleneck** across the causal input channel and the latent target channel, rather than by finite-sample count starvation alone. When an unsaturated fixed causal encoder implements an exact linear projection $c_t = P u_t$ ($P \in \mathbb{R}^{d_c \times d_{\text{in}}}$, $d_c \ll r_{\text{eff}}(u)$), the resulting nullspace error $\mathcal{E}_{\text{in}}(P)$ is an irreducible information-theoretic Bayes lower bound invariant to downstream estimator complexity and chronological sample budget $N$.

**Mathematical structure.**
- Locally along the articulated configuration manifold, one-step multi-effector displacement satisfies $\Delta q_t = J(q_t) u_t + r_t$, where $J \in \mathbb{R}^{d_y \times d_{\text{in}}}$ is the local articulated kinematic Jacobian and $\Sigma_u = \mathrm{Cov}(u_t)$ has broad effective spectral rank $r_{\text{eff}}(u) = \exp\!\left(-\sum_j \tilde{\lambda}_j \log \tilde{\lambda}_j\right)$ with normalized eigenvalues $\tilde{\lambda}_j = \lambda_j(\Sigma_u) / \mathrm{tr}(\Sigma_u)$.
- **Input-side predictive subspace misalignment (nullspace aliasing):** Let $P \in \mathbb{R}^{d_c \times d_{\text{in}}}$ compress $u_t$ into a bounded causal state $c_t \in \mathbb{R}^{d_c}$ with $d_c < r_{\text{eff}}(u)$, and let $\Pi_P$ denote the orthogonal projector onto $\mathrm{row}(P \Sigma_u^{1/2})$. Any predictor operating solely through $c_t$ obeys the irreducible population MSE lower bound:
  $$\mathcal{E}_{\text{in}}(P) = \frac{1}{d_y}\mathrm{tr}\!\left(J \Sigma_u^{1/2} (I - \Pi_P) \Sigma_u^{1/2} J^\top\right).$$
  Three geometric consequences follow immediately:
  1. *Isotropic random projection floor:* A fixed target-agnostic orthogonal compression of width $d_c \ll d_{\text{in}}$ retains only fraction $\approx d_c / d_{\text{in}}$ of the Jacobian row space $\mathcal{R}(J^\top)$, inducing a persistent relative-MSE floor $\text{rMSE} \gtrsim 1 - d_c / d_{\text{in}}$ that cannot be eliminated by downstream nonlinear regression or by increasing chronological sample count $N \to \infty$.
  2. *Unsupervised variance anti-alignment:* Compressing $u_t$ onto its top-$d_c$ unsupervised principal components can degrade prediction **strictly below random projection** whenever slow, high-amplitude joint-posture excursions dominate $\Sigma_u$ while instantaneous end-effector velocities are governed by lower-variance actuator commands and joint velocities nearly orthogonal to those leading input modes ($\mathrm{span}(V_{\text{top } d_c}) \perp \mathcal{R}(J^\top)$).
  3. *Low-rank predictive sufficiency:* Because $\mathrm{rank}(J) \le \min(d_y, d_{\text{in}})$, a **target-aligned causal state** whose span covers $\mathcal{R}(J^\top)$ achieves $\mathcal{E}_{\text{in}}(P) \approx 0$ even at compact channel width $d_c = d_y \ll d_{\text{in}}$ within $N = O(d_{\text{in}})$ chronological arrivals, whereas any target-agnostic linear channel requires $d_c \gtrsim r_{\text{eff}}(u)$ to avoid nullspace collapse.
- **Output-side Eckart-Young spectral truncation:** Unlike low-DoF end-effector reaching or rigid grasp-lift where displacements concentrate onto $1$–$4$ singular modes, multi-chain articulated motion spreads variance across all effectors ($r_{\text{eff}}(\Delta q) \gtrsim d_y / 2$). Compressing $\Delta q_t$ through any rank-$k$ latent channel incurs the Eckart-Young lower bound
  $$\mathcal{E}_{\text{out}}(k) = \frac{1}{d_y}\sum_{i=k+1}^{d_y} \lambda_i(\Sigma_{\Delta q}),$$
  and any non-principal basis frozen greedily from the earliest $k$ chronological arrivals suffers strictly larger residual energy $\frac{1}{d_y}\mathrm{tr}((I - \Pi_k)\Sigma_{\Delta q}) > \mathcal{E}_{\text{out}}(k)$. Passing tight multi-effector millimetre gates therefore requires both escaping input nullspace aliasing (via target-aligned causal encoding or sufficient channel rank $d_c \gtrsim r_{\text{eff}}(u)$) and utilizing a variance-aligned full-rank latent channel ($k \ge d_z$) rather than a greedily frozen sub-basis ($k < d_z$).

**Competing explanations.** Two rival hypotheses are separated directly by this formulation: (i) *sample-complexity starvation* ($N = 480$ insufficient to identify an $O(d_{\text{in}})$-dimensional map), which fails if full-input linear estimation passes cleanly at $N \le 480$ while fixed-$d_c$ estimation stalls even at $N \gg 480$; and (ii) *output-channel compression alone*, which is quantified independently by the Eckart-Young bound $\mathcal{E}_{\text{out}}(d_z)$ and is non-limiting whenever $\sqrt{\mathcal{E}_{\text{out}}(d_z)}$ lies well below the physical error gate.

**Falsifier.** Either (a) a strictly causal online learner restricted to a fixed, target-agnostic input compression of dimension $d_c \ll r_{\text{eff}}(u)$ achieves $\le 5\text{ mm}$ multi-effector RMSE, $\text{rMSE} \le 0.80$, and $\ge 75\%$ moving-direction accuracy on high-DoF articulated kinematics ($d_{\text{in}} \ge 80$, $d_y \ge 15$) without target-aligned input adaptation or expanded channel rank; or (b) an online learner supplied with a full-rank ($d_c \ge r_{\text{eff}}(u)$) or target-aligned ($d_c \ge \mathrm{rank}(J)$) causal state and full variance-aligned latent rank still fails to beat $5\text{ mm}$ within $480$ chronological arrivals due to sample-count starvation alone.
