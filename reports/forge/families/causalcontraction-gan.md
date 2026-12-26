<!-- Generated Forge family report -->

# CausalContraction-GAN

[← Technique leaderboard](../technique-inventory.md)

<a id="technique-overview"></a>
## Technique overview

CausalContraction-GAN is a strictly pure-adversarial sequential world-modeling family built on ParticleGAN `unified_v22` (`penalty_weight=0.0`, zero auxiliary CE/KL/MSE/L1/BCE losses, zero normalization layers or ops, zero softmax, `_fwad_path_is_attn_free=True`) under strict `batch_size=1` online streaming (`replay_policy="none"`, `rehearsal_batch=0`). It composes four domain-agnostic primitives—`causal_scan.py` (exact $O(\log_2 T)$ causal decay-reset recurrence for episode-isolated context and prediction-drift tracking), `rff_memory.py` (zero-norm multi-scale Random Fourier Feature Delta-Rule associative memory written strictly post-commit on clean context-target pairs and paired with smooth $C^\infty$ 1-Lipschitz match features), `copy_gate.py` (bounded descending-priority convex-complement stick-breaking copy gate regulated by a self-regulating Dirac thermostat), and `rollout_contraction.py` (`clean_d_self_g` causal self-feeding rollout contraction)—so the conditional critic stays anchored strictly on clean transitions while the generator and copy gate contract closed-loop rollout drift purely through equilibrated adversarial gradients.

[Implementation](../../../particlestream/contraction_prior.py) · [Mathematical formulation](causalcontraction-gan.md#mathematical-formulation) · [Simplified pseudocode](causalcontraction-gan.md#simplified-pseudocode) · [Training details](causalcontraction-gan.md#training-details) · [Protocol](../../../EXPERIMENTATION.md) · [Terminology](../../../RESEARCH_GLOSSARY.md)

<a id="mathematical-formulation"></a>
## Mathematical formulation

$G$ is the task-owned generator with base output $p_{\mathrm{head}}=G(z,c)$, $D$ is the conditional critic with `_fwad_path_is_attn_free=True` under ParticleGAN `unified_v22`, and $P$ is the trainable `MoGParticlePrior` ($K=32$, $d_z=8$, $\sigma=0.025$) wrapped with `CausalContractionPrior` (or generalized batched `VectorCausalContractionPrior` over `[B, T, D]`). At step $t$, $c_t^{\mathrm{clean}}\in\mathbb R^{d_c}$ ($d_c=16$) is the detached causal context (`normalize_key=False`, `contrast_threshold=0.002`, `prev_val_weight=1.0`), $e_{t-1}=\operatorname{sg}(\hat x_{D,t-1}-x_{t-1})$ is the detached prior-step prediction residual integrated by the causal decay-reset drift scan ($\gamma_{\mathrm{drift}}=0.85$) with episode-reset indicator $r_t\in\{0,1\}$, and $S_{h,t}\in\mathbb R^{(D+1)\times d_k}$ is the fused multi-scale RFF Delta-Rule state for head $h\in\{0,\dots,H-1\}$ ($d_k=512$, $\omega_h\in\{1.5,3.5\}$, $\gamma_{\mathrm{rff}}=0.999$) with frozen bounded-energy feature map $\phi_h(u)=\sqrt{2/d_k}\cos(W_h u+b_h)$ ($\lVert\phi_h(u)\rVert_2^2\le 2$). $h_{\mathrm{gate},h}\in[0,1]$ is the deadzone hit gate ($\tau_0=0.25$, $\tau_1=0.80$), $\hat r_h$ is the bounded debiased recall ($c_{\mathrm{unbias}}=0.85$), $g_h\in\mathbb R$ are the `StickBreakingCopyGate` scalar logits trained exclusively by `UnifiedV22Optimizer`, $p_{\mathrm{drop}}\in[0,0.25]$ is the Dirac thermostat drop rate, and $c_t^{\mathrm{self}}$ is the causally self-fed generator context scheduled on disjoint phases ($\mathrm{period}=6$, $\mathrm{phases}=(2,4)$, $p_{\mathrm{self}}\le 0.75$).

**Primitive 1: Exact Causal Decay-Reset Context and Drift Recurrence**

$$
\begin{aligned}h_{\mathrm{prev},t}&=(1-r_t)h_{t-1},\qquad h_t=d_t\,h_{\mathrm{prev},t}+u_t,\qquad d_t\in[0,1],\\\delta_t&=(1-r_t)\gamma_{\mathrm{drift}}\delta_{t-1}+\alpha_{\mathrm{drift}}P_{\mathrm{err}}\,\operatorname{sg}(\hat x_{D,t-1}-x_{t-1}).\end{aligned}
$$

Evaluated via an exact $O(\log_2 T)$ Hillis-Steele associative doubling scan over affine maps without `log`/`exp` or `cumprod` division (`causal_scan.py`), guaranteeing exact `0.0` future and cross-episode leakage, exact multi-chunk state carry, and exact float64 forward-mode AD (`fwAD`) parity at boundary decays $d_t\in\{0,1\}$.

**Primitive 2: Zero-Norm Multi-Scale RFF Delta-Rule Memory and Smooth Match Features**

$$
\begin{aligned}\phi_h(u)&=\sqrt{\frac{2}{d_k}}\cos(W_h u+b_h),\qquad S_{h,t}=\gamma_{\mathrm{rff}}S_{h,t-1}+\big([x_t;\,1]-S_{h,t-1}\phi_h(c_t^{\mathrm{clean}})\big)\phi_h(c_t^{\mathrm{clean}})^\top,\\\begin{bmatrix}z_{\mathrm{rec},h}\\ h_{\mathrm{hit},h}\end{bmatrix}&=S_{h,t-1}\phi_h(c_t),\qquad \psi_{\mathrm{Huber},h}=\sqrt{1+\operatorname{mean}\big((p_{\mathrm{head}}-\hat r_h)^2\big)}-1,\qquad \psi_{\mathrm{dot},h}=\operatorname{mean}(p_{\mathrm{head}}\odot\hat r_h).\end{aligned}
$$

Frozen RFF projections keep $\lVert\phi_h(u)\rVert_2^2\le 2$ without any normalization or softmax (`rff_memory.py`). Reads are strictly stateless during generation and evaluation, while post-commit writes use only clean pairs $(c_t^{\mathrm{clean}},x_t)$ via the 4-op $T=1$ fast path (or segment-aware WY-parallel triangular solve for batched chunks $T\ge 2$). Smooth $C^\infty$ 1-Lipschitz match features $h_{\mathrm{gate},h}[\psi_{\mathrm{Huber},h},\psi_{\mathrm{dot},h}]$ preserve exact `fwAD` through both the copy gate and conditional critics.

**Primitive 3: Bounded Descending-Priority Stick-Breaking Copy Gate and Dirac Thermostat**

$$
\begin{aligned}h_{\mathrm{gate},h}&=\operatorname{clip}\!\left(\frac{\min(\operatorname{ReLU}(h_{\mathrm{hit},h}),1)-\tau_0}{\tau_1-\tau_0},\,0,\,1\right),\qquad \hat r_h=\frac{z_{\mathrm{rec},h}}{\max(\min(\operatorname{ReLU}(h_{\mathrm{hit},h}),1),\,c_{\mathrm{unbias}})},\\w_h&=\mathrm{rem}_h\,h_{\mathrm{gate},h}\,\sigma(g_h)\quad(h=H-1,\dots,0),\qquad \mathrm{rem}_{h-1}=(\mathrm{rem}_h-w_h)_+,\qquad p_{\mathrm{out}}=\mathrm{rem}_{-1}\,p_{\mathrm{head}}+\sum_{h=0}^{H-1}w_h\hat r_h,\\p_{\mathrm{drop}}&=p_{\max}(1-\mathrm{diff\_frac})^4\,\overline{h_{\mathrm{gate}}}^2.\end{aligned}
$$

Applying scales in descending order ($h=H-1\dots 0$) lets finer/longer scales override coarser collisions while keeping convex weights non-negative and summing to $1$ so closed-loop gain never exceeds $1.0$ (`copy_gate.py`). On memory miss ($h_{\mathrm{gate}}=0$) or `disable_memory=True`, $p_{\mathrm{out}}$ is bit-exact $p_{\mathrm{head}}$. During training only, the Dirac thermostat simultaneously drops all heads per row when targets are constant and hits saturate, preventing `p_head` starvation while remaining exact identity in `.eval()`.

**Primitive 4: Pure-Adversarial Clean-D / Self-Fed-G Rollout Contraction**

$$
\begin{aligned}\mathcal L_D^{\mathrm{cond}}&=\mathcal L_{\mathrm{adv},D}\!\left(D_{\mathrm{cond}}(x_t\mid c_t^{\mathrm{clean}}),\,D_{\mathrm{cond}}(\operatorname{sg}(\hat x_{D,t}^{\mathrm{clean}})\mid c_t^{\mathrm{clean}})\right)+\mathcal R_{\mathrm{v22}}(D_{\mathrm{cond}}),\\\mathcal L_G^{\mathrm{contr}}&=\tfrac12\mathcal L_{\mathrm{adv},G}\!\left(D_{\mathrm{cond}}(\hat x_{G,t}^{\mathrm{clean}}\mid c_t^{\mathrm{clean}}),\,\bar r_t\right)+\tfrac12 w_{\mathrm{self}}\mathcal L_{\mathrm{adv},G}\!\left(D_{\mathrm{cond}}(\hat x_{G,t}^{\mathrm{self}}\mid c_t^{\mathrm{self}}),\,\bar r_t\right)+w_{\mathrm{man}}\mathcal L_{\mathrm{adv},G}\!\left(D_{\mathrm{man}}(\hat x_{G,t}^{\mathrm{self}}),\,\bar r_t^{\mathrm{man}}\right).\end{aligned}
$$

Under the `clean_d_self_g` contract (`rollout_contraction.py`), `D_cond` is never poisoned by mismatched `(real | c_self)` pairs; instead, on active disjoint phase steps, `G` and `StickBreakingCopyGate` generate from strictly causal episode-isolated drifted context $c_t^{\mathrm{self}}$ and contract back onto the clean conditional anchor $\bar r_t=\operatorname{sg}(D_{\mathrm{cond}}(x_t\mid c_t^{\mathrm{clean}}))$ with zero auxiliary reconstruction or divergence losses.

<a id="simplified-pseudocode"></a>
## Simplified pseudocode

```text
Initialize G, D, trainable MoGParticlePrior P, detached CausalStateMemory (d_c = 16, normalize_key = False, contrast_threshold = 0.002, prev_val_weight = 1.0), multi-scale RFF bank, StickBreakingCopyGate, SelfRegulatingDiracThermostat, and CausalSelfFeedContraction.
For each chronological arrival step t (batch_size = 1 online or [B, T, D] chunked, replay = none):
  Before revealing target x_t, serve y_hat = postprocess_generated(G(z, c_{t-1})) via stateless read-only RFF query and stick-breaking copy gate under eval mode (Dirac thermostat and self-feeding disabled).
  Phase 1 (Critic D): always condition on clean context c_clean; compute detached fake_d_clean = postprocess_generated(G(z_D, c_clean)) and step D with ParticleGAN unified_v22 critic loss and fwAD-exact penalty.
  Phase 2 (Generator G): on scheduled clean_d_self_g steps, build episode-isolated drifted context c_self from the causal decay-reset drift scan while keeping associative memory writes strictly clean.
  Evaluate fake_g = postprocess_generated(G(z_G, c_active)) with Dirac thermostat applied only to copy-gate hit inputs, and step G, P, and StickBreakingCopyGate through UnifiedV22Optimizer with penalty_weight = 0.0 (zero auxiliary losses).
  Strictly post-commit: update causal drift accumulator from detached (fake_d_clean - x_t) and write clean (c_clean -> x_t) into the multi-scale RFF Delta-Rule bank via the T = 1 fast path without storing or replaying raw frames.
```

<a id="training-details"></a>
## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Strictly pure-adversarial `unified_v22` objective (`penalty_weight=0.0`, zero CE, KL, MSE, L1, SmoothL1, Huber, or BCE auxiliary terms). Generalized batched mode additionally supports paired dual-critic `clean_d_self_g` conditional + manifold adversarial losses. |
| Optimizer | ParticleGAN `unified_v22` equilibrated optimizer (`UnifiedV22Optimizer` for $G$, trainable `MoGParticlePrior`, and `StickBreakingCopyGate` parameters; `UnifiedV22CriticAdam` for $D$). With `penalty_weight=0.0`, `GANTrainer` executes the native single-backward `backward_with_protected` pure-adversarial path. |
| Learning rates and annealing | Controlled by the declared ParticleGAN `unified_v22` recipe defaults with zero per-task tuning. |
| Parameter-gradient clipping | Managed internally by `unified_v22`'s equilibrated step-size geometry (`UnifiedV22Optimizer` / `UnifiedV22CriticAdam`). |
| Critic penalties and anchors | ParticleGAN `unified_v22` `UnifiedV22CriticPenalty` using exact forward-mode AD (`fwAD`), verified attention-free (`_fwad_path_is_attn_free=True`, `_critic_needs_fwad_attn_mode(...) is False`) with zero normalization or softmax ops. |
| Damping and update guards | Zero generator-center probes (`probe_law="no_generator_probes_v1"`), bounded stick-breaking convex loop gain $\le 1.0$, deadzone hit gating ($\tau_0=0.25$, $\tau_1=0.80$), and self-regulating Dirac thermostat ($p_{\max}=0.25$) active only during training. |
| Online memory, prior and routing | Detached `CausalStateMemory` ($d_c=16$, `normalize_key=False`, `contrast_threshold=0.002`, `prev_val_weight=1.0`) paired with `CausalContractionPrior` (and generalized batched `VectorCausalContractionPrior` via Torch-free `get_stream_recipe("causal_contraction")`): causal decay-reset drift scan, zero-norm multi-scale RFF associative bank (`rff_update_mode="delta"` via `MultiScaleRFFDeltaMemory`, or `rff_update_mode="rls"` exact causal Sherman-Morrison RLS over paired unit-energy orthogonal Gaussian RFFs with bounded inverse covariance `P` and leverage hit `1 - reg * k^T P k`), `StickBreakingCopyGate` (with optional training-only `train_copy_drop_prob` floor, exact identity in `.eval()`), and `CausalSelfFeedContraction(mode="clean_d_self_g")` under `replay_policy="none"`, `rehearsal_batch=0`. |
| Training and sampling noise | Zero extra scheduled critic or generator noise; base `MoGParticlePrior` perturbation ($\sigma=0.025$) is preserved intact without distorting latent codes. |
| Parameter averaging and serving | Live weights under `unified_v22` (`ema_decay=0.0`, `serve_average=False`). Evaluation and `isolated_session` serving perform strictly stateless read-only RFF queries with zero buffer or RNG mutation. |

<a id="configuration-differences"></a>
## Configuration differences

- Controlled 3-arm ablation structure on `unified_v22` isolates each mechanism cleanly: `online-causal-contraction-v22-base` (`disable_memory=True`, `contraction_mode="off"`) establishes the pure-adversarial baseline; `online-causal-contraction-v22-memory` (`disable_memory=False`, `contraction_mode="off"`) adds Primitives 1–3 under teacher forcing; and `online-causal-contraction-v22` (`disable_memory=False`, `contraction_mode="clean_d_self_g"`) flips solely Primitive 4 to test Theory 7's closed-loop contraction falsifier.
- Unsafe self-feeding contraction modes (`clean_d_self_man` and `alt_cond_man`) are rejected explicitly at configuration time in both `RolloutContractionSchedule` and Torch-free `StreamRecipe` validation.
- The generalized batched API (`get_stream_recipe("causal_contraction")` and `VectorCausalContractionPrior`) exposes both chunked `[B, T, D]` multi-chunk carry with dual-critic `clean_d_self_g` losses and `batch_size=1` online `GANTrainer` execution while keeping top-level `particlestream` and `particlestream.recipes` strictly Torch-free.
- Stage 1b (`online-causal-contraction-v22-rls-memory` -> `online-causal-contraction-v22-rls`) upgrades Primitive 2's single-pass Delta-Rule write law to exact causal single-arrival Sherman-Morrison RLS over paired unit-energy `[cos(W x), sin(W x)] / sqrt(d_k / 2)` orthogonal Gaussian RFFs (`rff_omegas=(3.5, 4.0)`, `rff_d_k=1024`, `rls_reg=0.01`, `rff_gamma=0.998`, `rls_p_cap_mult=10.0`, `unbias_clamp=1.0`) paired with conservative copy-gate bias `(-1.5, -0.5)`, `train_copy_drop_prob=0.20` (eval identity), and calibrated `clean_d_self_g` (`drift_proj_mode="orthogonal"`, `drift_scale=2.0`, `reset_jump_ratio=35.0`).
- Stage 1c (`online-causal-contraction-v22-rls-v3`) completes the single global recipe by raising `rff_d_k=1536` and `drift_scale=3.5` to match physical closed-loop drift scale, clamping only the detached linear RLS recall readout inside valid target support (`rls_clamp_recall=True`, zero squashing on `p_head`), and adding support-gated conditional residual-variance gating (`rls_v_h`, `rls_var_tau=0.005`, `rls_var_min_leverage=0.5`) so deterministic states keep full RLS recall while stochastic multimodal forks attenuate hit toward `0` and sample crisp modes through stochastic MoG `p_head`.
- Stage 2 (`online-causal-contraction-v22-rls-v4-pure`) upgrades `v3` while remaining 100% pure-adversarial (`penalty_weight=0.0`, zero norms, zero softmax, zero auxiliary losses, `_fwad_path_is_attn_free=True`) via quadratic residual-variance gating (`rls_var_tau=0.007`, `rls_var_power=2`, `contraction_warmup_steps=40`) and ctx-hit-gated zero-norm/zero-softmax marginal slot routing (`slot_router_mode="slot_rls"`, 8D QR orthogonal projections, squared-distance clustering, empirical CDF quantiles, and slot-keyed pure-adversarial RFF-RLS + `StickBreakingCopyGate` with `slot_gate_init_bias=0.5`) for `context_dim == 0` unconditional streams and stochastic forks.
- Stage 3 (`online-causal-contraction-v22-rls-v5-pure`) keeps the exact zero-norm/zero-softmax/zero-auxiliary-loss `CausalContractionPrior` code unchanged and pairs warmer copy-gate initialization (`gate_init_bias=[-0.5, 0.5]`) with higher training-only copy-drop regularization (`train_copy_drop_prob=0.30`, exact identity in `.eval()`), closing the step-420 FetchSlide excursion to `5/5 PASS` while keeping `p_head` un-starved under `clean_d_self_g` (`12.79 mm` 12-step rollout, `con=0.908`, `pen=0.000`).
- All four primitives obey the zero-norm, zero-softmax, zero-auxiliary-loss, and `_fwad_path_is_attn_free=True` contract with float64 `fwAD` vs `revAD` JVP parity `< 1e-10` on CPU and CUDA.

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [particlestream/contraction_prior.py](../../../particlestream/contraction_prior.py)
- [particlestream/causal_scan.py](../../../particlestream/causal_scan.py)
- [particlestream/rff_memory.py](../../../particlestream/rff_memory.py)
- [particlestream/copy_gate.py](../../../particlestream/copy_gate.py)
- [particlestream/rollout_contraction.py](../../../particlestream/rollout_contraction.py)
- [particlestream/vector_priors.py](../../../particlestream/vector_priors.py)
- [particlestream/recipes.py](../../../particlestream/recipes.py)
- [particlestream/gail_prior.py](../../../particlestream/gail_prior.py)
- [particlestream/memory.py](../../../particlestream/memory.py)
- [particlestream/transport.py](../../../particlestream/transport.py)
- [particlestream/tier1.py](../../../particlestream/tier1.py)
- [configs/forge/ideas/online-causal-contraction-v22-base.json](../../../configs/forge/ideas/online-causal-contraction-v22-base.json)
- [configs/forge/ideas/online-causal-contraction-v22-memory.json](../../../configs/forge/ideas/online-causal-contraction-v22-memory.json)
- [configs/forge/ideas/online-causal-contraction-v22.json](../../../configs/forge/ideas/online-causal-contraction-v22.json)
- [configs/forge/ideas/online-causal-contraction-v22-rls-memory.json](../../../configs/forge/ideas/online-causal-contraction-v22-rls-memory.json)
- [configs/forge/ideas/online-causal-contraction-v22-rls.json](../../../configs/forge/ideas/online-causal-contraction-v22-rls.json)
- [configs/forge/ideas/online-causal-contraction-v22-rls-v3.json](../../../configs/forge/ideas/online-causal-contraction-v22-rls-v3.json)
- [configs/forge/ideas/online-causal-contraction-v22-rls-v4-pure.json](../../../configs/forge/ideas/online-causal-contraction-v22-rls-v4-pure.json)
- [configs/forge/ideas/online-causal-contraction-v22-rls-v5-pure.json](../../../configs/forge/ideas/online-causal-contraction-v22-rls-v5-pure.json)

</details>

Each section below describes one exact global recipe. Configuration and parent deltas come from the declarations; results come from Forge's current source-bound receipts. Required and stretch evidence stay separate. A final metric can meet its gate while the sustained verdict fails: every one of the last five checks must pass.

ParticleGAN/Forge 0.20.0 generated this report. Each receipt records the engine used for training. The configuration below controls new runs.

<a id="online-causal-contraction-v22-rls-v5-pure"></a>
## `online-causal-contraction-v22-rls-v5-pure`

[Exact declaration](../../../configs/forge/ideas/online-causal-contraction-v22-rls-v5-pure.json)

Parent: [`online-causal-contraction-v22-rls-v4-pure`](causalcontraction-gan.md#online-causal-contraction-v22-rls-v4-pure).

Declared changes:

- v5-pure global recipe (online-causal-contraction-v22-rls-v5-pure): zero-code-change copy-gate warmup calibration (gate_init_bias=[-0.5, 0.5] paired with train_copy_drop_prob=0.30, eval identity) closing the +60 um step-420 FetchSlide excursion (4/5 -> 5/5 PASS) while keeping p_head un-starved under clean_d_self_g (improving 12-step rollout RMSE 13.81 -> 12.74 mm and contact consistency 0.8915 -> 0.908 with 0.000 penetration) under 100% pure-adversarial unified_v22

### Configuration delta from parent

| Field | Parent | This recipe |
| --- | --- | --- |
| `memory_policy.transport.gate_init_bias` | `[-1.5, -0.5]` | `[-0.5, 0.5]` |
| `memory_policy.transport.train_copy_drop_prob` | `0.2` | `0.3` |

### Effective declaration

```json
{
  "memory_policy": {
    "age_horizon": 8.0,
    "association_weight": 0.0,
    "barycentric_kinematics": false,
    "change_threshold": 0.04,
    "context_scale": 3.0,
    "contrast_threshold": 0.002,
    "decay": 0.9,
    "dim": 16,
    "key_gain": 0.5,
    "kind": "fast_weight",
    "normalize_key": false,
    "prev_val_weight": 1.0,
    "reader": "causal_state",
    "rehearsal_batch": 0,
    "replay_policy": "none",
    "reservoir_size": 64,
    "transport": {
      "context_clip": 8.0,
      "contraction_clean_prefix_len": 1,
      "contraction_max_p_self": 0.75,
      "contraction_mode": "clean_d_self_g",
      "contraction_period": 3,
      "contraction_phases": [
        1,
        2
      ],
      "contraction_prior": true,
      "contraction_ramp_steps": 80,
      "contraction_warmup_steps": 40,
      "ctx_bucket_capacity": 64,
      "ctx_bucket_tol_sq": 0.0625,
      "dirac_drop_threshold": 0.001,
      "dirac_max_drop": 0.25,
      "dirac_tol": 0.0001,
      "disable_memory": false,
      "drift_clip": 4.0,
      "drift_decay": 0.85,
      "drift_proj_mode": "orthogonal",
      "drift_scale": 3.5,
      "gate_init_bias": [
        -0.5,
        0.5
      ],
      "hit_deadzone": 0.25,
      "hit_full": 0.8,
      "keep_memory_clean": true,
      "penalty_weight": 0.0,
      "reconstruction_weight": 0.0,
      "reset_jump_ratio": 35.0,
      "rff_d_k": 1536,
      "rff_gamma": 0.998,
      "rff_omegas": [
        3.5,
        4.0
      ],
      "rff_update_mode": "rls",
      "rls_clamp_recall": true,
      "rls_p_cap_mult": 10.0,
      "rls_reg": 0.01,
      "rls_var_min_leverage": 0.5,
      "rls_var_power": 2,
      "rls_var_tau": 0.007,
      "router": "gail_conditional",
      "slot_gate_init_bias": 0.5,
      "slot_rls_d_k": 256,
      "slot_rls_omega": 1.5,
      "slot_rls_reg": 0.01,
      "slot_router_mode": "slot_rls",
      "slot_scale": 2.1,
      "slot_tol_sq": 0.0225,
      "summary_dim": 16,
      "tangent_decay": 0.99,
      "tangent_lr": 0.35,
      "tangent_max_gain": 2.0,
      "target_dim": 64,
      "train_copy_drop_prob": 0.3,
      "unbias_clamp": 1.0,
      "value_center": 0.5
    },
    "write_lr": 0.35
  },
  "recipe_overrides": {
    "input_noise_anneal_end": 1.0,
    "input_noise_std": 1e-06,
    "prior_update": "learned"
  },
  "recipe_preset": "unified_v22"
}
```

Current `cuda`, seed 0: **PASS**, 10/10 required passes (10 measured), 6/11 stretch passes (11 measured); qualified tier 1.

Receipt identity: candidate_fingerprint `945cad2afaf4b339c3f435efd9f8b76ec6c985a32d3fc7d6ccae4bb899c0bee6`; engine_source_sha256 `1139d52f43afce35583a35864c282633e772e3858b2775d00b9c6f755081ac8f`. Each receipt also binds its task and adapter source.

<a id="online-causal-contraction-v22-rls-v5-pure-required"></a>
### Required evidence

<a id="online-causal-contraction-v22-rls-v5-pure-tier-1-required"></a>
#### Tier 1 required

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_img_round_robin_bars4`](../technique-inventory.md#seq_img_round_robin_bars4) | **PASS** | 5/5 | `hq=1`; `modes=4`; `finite_template_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_round_robin_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_round_robin_bars4.gif) | 2026-12-26T09:07:14.870+00:00 |
| [`seq_img_dwell_bars4`](../technique-inventory.md#seq_img_dwell_bars4) | **PASS** | 5/5 | `hq=1`; `modes=4`; `finite_template_tv=0.03125` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_dwell_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_dwell_bars4.gif) | 2026-12-26T09:06:56.856+00:00 |
| [`seq_img_translating_bar_next`](../technique-inventory.md#seq_img_translating_bar_next) | **PASS** | 5/5 | `next_frame_rmse=0.001651`; `direction_acc=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_translating_bar_next.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_translating_bar_next.gif) | 2026-12-26T09:05:34.771+00:00 |
| [`seq_img_fork_rollout`](../technique-inventory.md#seq_img_fork_rollout) | **PASS** | 5/5 | `hq=1`; `within_state_modes=2`; `branch_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_fork_rollout.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_fork_rollout.gif) | 2026-12-26T09:06:14.528+00:00 |
| [`seq_img_variable_dwell_bars4`](../technique-inventory.md#seq_img_variable_dwell_bars4) | **PASS** | 5/5 | `hq=1`; `modes=4`; `finite_template_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_variable_dwell_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_variable_dwell_bars4.gif) | 2026-12-26T09:07:37.943+00:00 |
| [`seq_img_rare_mode_bars4`](../technique-inventory.md#seq_img_rare_mode_bars4) | **PASS** | 5/5 | `hq=1`; `finite_template_tv=0`; `support_modes=4`; `rare_mass=0.0625`; `rare_mass=0.0625` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_rare_mode_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_rare_mode_bars4.gif) | 2026-12-26T09:07:59.096+00:00 |
| [`seq_img_delayed_cue`](../technique-inventory.md#seq_img_delayed_cue) | **PASS** | 5/5 | `outcome_accuracy=1`; `prediction_rmse=0.035044` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_delayed_cue.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_delayed_cue.gif) | 2026-12-26T09:06:29.770+00:00 |
| [`seq_img_persistent_fork`](../technique-inventory.md#seq_img_persistent_fork) | **PASS** | 5/5 | `hq=1`; `within_state_modes=2`; `branch_tv=0.09375`; `trajectory_consistency=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_persistent_fork.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_persistent_fork.gif) | 2026-12-26T09:05:25.720+00:00 |
| [`seq_img_circle_orbit`](../technique-inventory.md#seq_img_circle_orbit) | **PASS** | 5/5 | `orbit_rmse=0.001394`; `xy_rmse=0.000278`; `step_accuracy=1`; `orbit_completion=1`; `waypoint_modes=8` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_circle_orbit.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_circle_orbit.gif) | 2026-12-26T09:04:19.377+00:00 |
| [`seq_img_square_circle_cycle`](../technique-inventory.md#seq_img_square_circle_cycle) | **PASS** | 5/5 | `cycle_rmse=0.001424`; `s2c_rmse=0.00141`; `c2s_rmse=0.001438`; `xy_rmse=0.000321`; `step_accuracy=1`; `cycle_completion=1`; `waypoint_modes=8` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_img_square_circle_cycle.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_img_square_circle_cycle.gif) | 2026-12-26T09:04:42.902+00:00 |

<a id="online-causal-contraction-v22-rls-v5-pure-stretch"></a>
### Stretch evidence

<a id="online-causal-contraction-v22-rls-v5-pure-tier-1-stretch"></a>
#### Tier 1 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_dense4`](../technique-inventory.md#seq_minimal_dense4) | **PASS** | 5/5 | `valid_fraction=1`; `modes=4`; `mass_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_minimal_dense4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_minimal_dense4.gif) | 2026-12-26T09:08:10.957+00:00 |
| [`seq_minimal_tokens4`](../technique-inventory.md#seq_minimal_tokens4) | **PASS** | 5/5 | `valid_fraction=1`; `modes=4`; `mass_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_minimal_tokens4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_minimal_tokens4.gif) | 2026-12-26T09:07:49.044+00:00 |

<a id="online-causal-contraction-v22-rls-v5-pure-tier-2-stretch"></a>
#### Tier 2 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_kernel2x2`](../technique-inventory.md#seq_minimal_kernel2x2) | **FAIL** | 0/5 | `seen_response_rmse=0.028346`; `seen_max_abs_error=0.14244`; `heldout_response_rmse=0.041002`; `heldout_max_abs_error=0.083448`; failed terminal bounds: heldout_max_abs_error <= 0.05; heldout_response_rmse <= 0.03; seen_max_abs_error <= 0.05; seen_response_rmse <= 0.03 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_minimal_kernel2x2.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_minimal_kernel2x2.gif) | 2026-12-26T09:08:37.885+00:00 |
| [`seq_minimal_addition2bit`](../technique-inventory.md#seq_minimal_addition2bit) | **FAIL** | 0/5 | `seen_exact_accuracy=0.79167`; `seen_min_bit_confidence=0.05752`; `heldout_exact_accuracy=0`; `heldout_min_bit_confidence=0.18143`; failed terminal bounds: heldout_exact_accuracy == 1.0; heldout_min_bit_confidence >= 0.9; seen_exact_accuracy == 1.0; seen_min_bit_confidence >= 0.9 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_minimal_addition2bit.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_minimal_addition2bit.gif) | 2026-12-26T09:08:12.681+00:00 |
| [`seq_robotics_fetch_reach`](../technique-inventory.md#seq_robotics_fetch_reach) | **PASS** | 5/5 | `position_delta_rmse_m=0.0014341`; `relative_mse=0.0073183`; `moving_direction_accuracy=0.97917`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_robotics_fetch_reach.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_robotics_fetch_reach.gif) | 2026-12-26T09:00:49.983+00:00 |
| [`seq_robotics_fetch_push`](../technique-inventory.md#seq_robotics_fetch_push) | **FAIL** | 0/5 | `position_delta_rmse_m=0.010705`; `relative_mse=0.76354`; `moving_direction_accuracy=0.82558`; `finite_fraction=1`; failed terminal bounds: position_delta_rmse_m <= 0.005; relative_mse <= 0.8 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_robotics_fetch_push.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_robotics_fetch_push.gif) | 2026-12-26T09:01:55.646+00:00 |
| [`seq_robotics_fetch_slide`](../technique-inventory.md#seq_robotics_fetch_slide) | **PASS** | 5/5 | `position_delta_rmse_m=0.0044228`; `relative_mse=0.11906`; `moving_direction_accuracy=0.93137`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_robotics_fetch_slide.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_robotics_fetch_slide.gif) | 2026-12-26T08:59:41.386+00:00 |
| [`seq_robotics_fetch_pick_and_place`](../technique-inventory.md#seq_robotics_fetch_pick_and_place) | **PASS** | 5/5 | `position_delta_rmse_m=0.0012335`; `relative_mse=0.0096943`; `moving_direction_accuracy=0.98246`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_robotics_fetch_pick_and_place.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_robotics_fetch_pick_and_place.gif) | 2026-12-26T09:01:59.305+00:00 |
| [`seq_robotics_hand_reach`](../technique-inventory.md#seq_robotics_hand_reach) | **FAIL** | 0/5 | `position_delta_rmse_m=0.0085263`; `relative_mse=1.0753`; `moving_direction_accuracy=0.62266`; `finite_fraction=1`; failed terminal bounds: moving_direction_accuracy >= 0.75; position_delta_rmse_m <= 0.005; relative_mse <= 0.8 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_robotics_hand_reach.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_robotics_hand_reach.gif) | 2026-12-26T09:03:02.322+00:00 |

<a id="online-causal-contraction-v22-rls-v5-pure-tier-3-stretch"></a>
#### Tier 3 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_velocity_extrapolation`](../technique-inventory.md#seq_minimal_velocity_extrapolation) | **FAIL** | 0/5 | `interpolation_centroid_rmse=0.055967`; `interpolation_speed_error=0.07065`; `interpolation_raw_rmse=0.041777`; `interpolation_point_validity=0.22917`; `interpolation_direction_accuracy=0.66667`; `extrapolation_centroid_rmse=0.17455`; `extrapolation_speed_error=0.16118`; `extrapolation_raw_rmse=0.057281`; `extrapolation_point_validity=0`; `extrapolation_direction_accuracy=0.66667`; failed terminal bounds: extrapolation_centroid_rmse <= 0.01; extrapolation_direction_accuracy == 1.0; extrapolation_point_validity == 1.0; extrapolation_speed_error <= 0.01; interpolation_centroid_rmse <= 0.01; interpolation_direction_accuracy == 1.0; interpolation_point_validity == 1.0; interpolation_speed_error <= 0.01 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_minimal_velocity_extrapolation.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_minimal_velocity_extrapolation.gif) | 2026-12-26T09:09:06.613+00:00 |
| [`seq_rollout_planar_body_closed_loop`](../technique-inventory.md#seq_rollout_planar_body_closed_loop) | **PASS** | 5/5 | `rollout_position_rmse_m=0.012792`; `horizon_relative_mse=0.031378`; `contact_consistency=0.90804`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v5-pure/seq_rollout_planar_body_closed_loop.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v5-pure_seq_rollout_planar_body_closed_loop.gif) | 2026-12-26T09:00:46.129+00:00 |

Reproduce this exact global recipe on every task: `particlestream compare --all-tasks --candidate online-causal-contraction-v22-rls-v5-pure --device cuda`.

<a id="online-causal-contraction-v22-rls-v4-pure"></a>
## `online-causal-contraction-v22-rls-v4-pure`

[Exact declaration](../../../configs/forge/ideas/online-causal-contraction-v22-rls-v4-pure.json)

Parent: [`online-causal-contraction-v22-rls-v3`](causalcontraction-gan.md#online-causal-contraction-v22-rls-v3).

Declared changes:

- Stage 1c causal online Sherman-Morrison RLS over paired unit-energy orthogonal Gaussian RFFs (rff_d_k=1536, rff_omegas=[3.5, 4.0], rff_gamma=0.998, rls_clamp_recall=true) with physical-scale orthogonal drift clean_d_self_g (drift_scale=3.5, reset_jump_ratio=35.0)
- v4-pure global recipe (online-causal-contraction-v22-rls-v4-pure): upgrades v3 while preserving 100% pure-adversarial zero-norm/zero-softmax/zero-auxiliary-loss purity via (1) quadratic conditional residual-variance gating (rls_var_tau=0.007, rls_var_power=2) cleanly separating deterministic trajectories (rollout 5/5, delayed_cue 5/5, circle_orbit 0.0014 RMSE) from stochastic bimodal forks (fork_rollout, persistent_fork), and (2) ctx-hit-gated zero-norm/zero-softmax marginal slot routing (slot_router_mode=slot_rls, 8D QR orthogonal projections, squared-distance clustering, empirical CDF quantiles, slot-keyed pure-adversarial RFF-RLS & StickBreakingCopyGate with slot_gate_init_bias=0.5) unlocking unconditional context_dim=0 dwell/rare/dense/token streams and stochastic forks purely adversarially

### Configuration delta from parent

| Field | Parent | This recipe |
| --- | --- | --- |
| `memory_policy.transport.ctx_bucket_capacity` | _unset_ | `64` |
| `memory_policy.transport.ctx_bucket_tol_sq` | _unset_ | `0.0625` |
| `memory_policy.transport.rls_var_power` | _unset_ | `2` |
| `memory_policy.transport.rls_var_tau` | `0.005` | `0.007` |
| `memory_policy.transport.slot_gate_init_bias` | _unset_ | `0.5` |
| `memory_policy.transport.slot_rls_d_k` | _unset_ | `256` |
| `memory_policy.transport.slot_rls_omega` | _unset_ | `1.5` |
| `memory_policy.transport.slot_rls_reg` | _unset_ | `0.01` |
| `memory_policy.transport.slot_router_mode` | _unset_ | `"slot_rls"` |
| `memory_policy.transport.slot_scale` | _unset_ | `2.1` |
| `memory_policy.transport.slot_tol_sq` | _unset_ | `0.0225` |

### Effective declaration

```json
{
  "memory_policy": {
    "age_horizon": 8.0,
    "association_weight": 0.0,
    "barycentric_kinematics": false,
    "change_threshold": 0.04,
    "context_scale": 3.0,
    "contrast_threshold": 0.002,
    "decay": 0.9,
    "dim": 16,
    "key_gain": 0.5,
    "kind": "fast_weight",
    "normalize_key": false,
    "prev_val_weight": 1.0,
    "reader": "causal_state",
    "rehearsal_batch": 0,
    "replay_policy": "none",
    "reservoir_size": 64,
    "transport": {
      "context_clip": 8.0,
      "contraction_clean_prefix_len": 1,
      "contraction_max_p_self": 0.75,
      "contraction_mode": "clean_d_self_g",
      "contraction_period": 3,
      "contraction_phases": [
        1,
        2
      ],
      "contraction_prior": true,
      "contraction_ramp_steps": 80,
      "contraction_warmup_steps": 40,
      "ctx_bucket_capacity": 64,
      "ctx_bucket_tol_sq": 0.0625,
      "dirac_drop_threshold": 0.001,
      "dirac_max_drop": 0.25,
      "dirac_tol": 0.0001,
      "disable_memory": false,
      "drift_clip": 4.0,
      "drift_decay": 0.85,
      "drift_proj_mode": "orthogonal",
      "drift_scale": 3.5,
      "gate_init_bias": [
        -1.5,
        -0.5
      ],
      "hit_deadzone": 0.25,
      "hit_full": 0.8,
      "keep_memory_clean": true,
      "penalty_weight": 0.0,
      "reconstruction_weight": 0.0,
      "reset_jump_ratio": 35.0,
      "rff_d_k": 1536,
      "rff_gamma": 0.998,
      "rff_omegas": [
        3.5,
        4.0
      ],
      "rff_update_mode": "rls",
      "rls_clamp_recall": true,
      "rls_p_cap_mult": 10.0,
      "rls_reg": 0.01,
      "rls_var_min_leverage": 0.5,
      "rls_var_power": 2,
      "rls_var_tau": 0.007,
      "router": "gail_conditional",
      "slot_gate_init_bias": 0.5,
      "slot_rls_d_k": 256,
      "slot_rls_omega": 1.5,
      "slot_rls_reg": 0.01,
      "slot_router_mode": "slot_rls",
      "slot_scale": 2.1,
      "slot_tol_sq": 0.0225,
      "summary_dim": 16,
      "tangent_decay": 0.99,
      "tangent_lr": 0.35,
      "tangent_max_gain": 2.0,
      "target_dim": 64,
      "train_copy_drop_prob": 0.2,
      "unbias_clamp": 1.0,
      "value_center": 0.5
    },
    "write_lr": 0.35
  },
  "recipe_overrides": {
    "input_noise_anneal_end": 1.0,
    "input_noise_std": 1e-06,
    "prior_update": "learned"
  },
  "recipe_preset": "unified_v22"
}
```

Current `cuda`, seed 0: **PASS**, 10/10 required passes (10 measured), 5/11 stretch passes (11 measured); qualified tier 1.

Receipt identity: candidate_fingerprint `70fd2dc15175112ca5a126fbd914969f0014feff21fadd3059ab4007cb4dbb62`; engine_source_sha256 `1139d52f43afce35583a35864c282633e772e3858b2775d00b9c6f755081ac8f`. Each receipt also binds its task and adapter source.

<a id="online-causal-contraction-v22-rls-v4-pure-required"></a>
### Required evidence

<a id="online-causal-contraction-v22-rls-v4-pure-tier-1-required"></a>
#### Tier 1 required

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_img_round_robin_bars4`](../technique-inventory.md#seq_img_round_robin_bars4) | **PASS** | 5/5 | `hq=1`; `modes=4`; `finite_template_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_round_robin_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_round_robin_bars4.gif) | 2026-12-26T07:47:07.215+00:00 |
| [`seq_img_dwell_bars4`](../technique-inventory.md#seq_img_dwell_bars4) | **PASS** | 5/5 | `hq=1`; `modes=4`; `finite_template_tv=0.03125` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_dwell_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_dwell_bars4.gif) | 2026-12-26T07:47:46.359+00:00 |
| [`seq_img_translating_bar_next`](../technique-inventory.md#seq_img_translating_bar_next) | **PASS** | 5/5 | `next_frame_rmse=0.028194`; `direction_acc=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_translating_bar_next.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_translating_bar_next.gif) | 2026-12-26T07:48:38.626+00:00 |
| [`seq_img_fork_rollout`](../technique-inventory.md#seq_img_fork_rollout) | **PASS** | 5/5 | `hq=1`; `within_state_modes=2`; `branch_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_fork_rollout.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_fork_rollout.gif) | 2026-12-26T07:49:33.812+00:00 |
| [`seq_img_variable_dwell_bars4`](../technique-inventory.md#seq_img_variable_dwell_bars4) | **PASS** | 5/5 | `hq=1`; `modes=4`; `finite_template_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_variable_dwell_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_variable_dwell_bars4.gif) | 2026-12-26T07:50:19.041+00:00 |
| [`seq_img_rare_mode_bars4`](../technique-inventory.md#seq_img_rare_mode_bars4) | **PASS** | 5/5 | `hq=1`; `finite_template_tv=0`; `support_modes=4`; `rare_mass=0.0625`; `rare_mass=0.0625` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_rare_mode_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_rare_mode_bars4.gif) | 2026-12-26T07:51:03.281+00:00 |
| [`seq_img_delayed_cue`](../technique-inventory.md#seq_img_delayed_cue) | **PASS** | 5/5 | `outcome_accuracy=1`; `prediction_rmse=0.060481` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_delayed_cue.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_delayed_cue.gif) | 2026-12-26T07:51:57.748+00:00 |
| [`seq_img_persistent_fork`](../technique-inventory.md#seq_img_persistent_fork) | **PASS** | 5/5 | `hq=1`; `within_state_modes=2`; `branch_tv=0.09375`; `trajectory_consistency=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_persistent_fork.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_persistent_fork.gif) | 2026-12-26T07:53:18.995+00:00 |
| [`seq_img_circle_orbit`](../technique-inventory.md#seq_img_circle_orbit) | **PASS** | 5/5 | `orbit_rmse=0.001414`; `xy_rmse=0.000279`; `step_accuracy=1`; `orbit_completion=1`; `waypoint_modes=8` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_circle_orbit.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_circle_orbit.gif) | 2026-12-26T07:54:44.953+00:00 |
| [`seq_img_square_circle_cycle`](../technique-inventory.md#seq_img_square_circle_cycle) | **PASS** | 5/5 | `cycle_rmse=0.001412`; `s2c_rmse=0.001411`; `c2s_rmse=0.001413`; `xy_rmse=0.000319`; `step_accuracy=1`; `cycle_completion=1`; `waypoint_modes=8` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_img_square_circle_cycle.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_img_square_circle_cycle.gif) | 2026-12-26T07:57:32.080+00:00 |

<a id="online-causal-contraction-v22-rls-v4-pure-stretch"></a>
### Stretch evidence

<a id="online-causal-contraction-v22-rls-v4-pure-tier-1-stretch"></a>
#### Tier 1 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_dense4`](../technique-inventory.md#seq_minimal_dense4) | **PASS** | 5/5 | `valid_fraction=1`; `modes=4`; `mass_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_minimal_dense4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_minimal_dense4.gif) | 2026-12-26T07:46:32.077+00:00 |
| [`seq_minimal_tokens4`](../technique-inventory.md#seq_minimal_tokens4) | **PASS** | 5/5 | `valid_fraction=1`; `modes=4`; `mass_tv=0` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_minimal_tokens4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_minimal_tokens4.gif) | 2026-12-26T07:46:44.350+00:00 |

<a id="online-causal-contraction-v22-rls-v4-pure-tier-2-stretch"></a>
#### Tier 2 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_kernel2x2`](../technique-inventory.md#seq_minimal_kernel2x2) | **FAIL** | 0/5 | `seen_response_rmse=0.037051`; `seen_max_abs_error=0.14057`; `heldout_response_rmse=0.051406`; `heldout_max_abs_error=0.10799`; failed terminal bounds: heldout_max_abs_error <= 0.05; heldout_response_rmse <= 0.03; seen_max_abs_error <= 0.05; seen_response_rmse <= 0.03 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_minimal_kernel2x2.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_minimal_kernel2x2.gif) | 2026-12-26T07:47:08.905+00:00 |
| [`seq_minimal_addition2bit`](../technique-inventory.md#seq_minimal_addition2bit) | **FAIL** | 0/5 | `seen_exact_accuracy=0.66667`; `seen_min_bit_confidence=0.043925`; `heldout_exact_accuracy=0`; `heldout_min_bit_confidence=0.1171`; failed terminal bounds: heldout_exact_accuracy == 1.0; heldout_min_bit_confidence >= 0.9; seen_exact_accuracy == 1.0; seen_min_bit_confidence >= 0.9 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_minimal_addition2bit.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_minimal_addition2bit.gif) | 2026-12-26T07:47:31.459+00:00 |
| [`seq_robotics_fetch_reach`](../technique-inventory.md#seq_robotics_fetch_reach) | **PASS** | 5/5 | `position_delta_rmse_m=0.0015559`; `relative_mse=0.0086143`; `moving_direction_accuracy=0.97917`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_robotics_fetch_reach.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_robotics_fetch_reach.gif) | 2026-12-26T07:49:21.774+00:00 |
| [`seq_robotics_fetch_push`](../technique-inventory.md#seq_robotics_fetch_push) | **FAIL** | 0/5 | `position_delta_rmse_m=0.010602`; `relative_mse=0.74889`; `moving_direction_accuracy=0.81977`; `finite_fraction=1`; failed terminal bounds: position_delta_rmse_m <= 0.005 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_robotics_fetch_push.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_robotics_fetch_push.gif) | 2026-12-26T07:50:19.675+00:00 |
| [`seq_robotics_fetch_slide`](../technique-inventory.md#seq_robotics_fetch_slide) | **FAIL** | 4/5 | `position_delta_rmse_m=0.0044848`; `relative_mse=0.12242`; `moving_direction_accuracy=0.95098`; `finite_fraction=1`; failed terminal bounds: position_delta_rmse_m <= 0.005 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_robotics_fetch_slide.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_robotics_fetch_slide.gif) | 2026-12-26T07:51:17.009+00:00 |
| [`seq_robotics_fetch_pick_and_place`](../technique-inventory.md#seq_robotics_fetch_pick_and_place) | **PASS** | 5/5 | `position_delta_rmse_m=0.001241`; `relative_mse=0.0098112`; `moving_direction_accuracy=0.98246`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_robotics_fetch_pick_and_place.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_robotics_fetch_pick_and_place.gif) | 2026-12-26T07:52:13.272+00:00 |
| [`seq_robotics_hand_reach`](../technique-inventory.md#seq_robotics_hand_reach) | **FAIL** | 0/5 | `position_delta_rmse_m=0.0083167`; `relative_mse=1.0231`; `moving_direction_accuracy=0.62383`; `finite_fraction=1`; failed terminal bounds: moving_direction_accuracy >= 0.75; position_delta_rmse_m <= 0.005; relative_mse <= 0.8 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_robotics_hand_reach.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_robotics_hand_reach.gif) | 2026-12-26T07:53:12.870+00:00 |

<a id="online-causal-contraction-v22-rls-v4-pure-tier-3-stretch"></a>
#### Tier 3 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_velocity_extrapolation`](../technique-inventory.md#seq_minimal_velocity_extrapolation) | **FAIL** | 0/5 | `interpolation_centroid_rmse=0.056145`; `interpolation_speed_error=0.070523`; `interpolation_raw_rmse=0.042034`; `interpolation_point_validity=0.16667`; `interpolation_direction_accuracy=0.66667`; `extrapolation_centroid_rmse=0.17517`; `extrapolation_speed_error=0.16041`; `extrapolation_raw_rmse=0.057363`; `extrapolation_point_validity=0`; `extrapolation_direction_accuracy=0.66667`; failed terminal bounds: extrapolation_centroid_rmse <= 0.01; extrapolation_direction_accuracy == 1.0; extrapolation_point_validity == 1.0; extrapolation_speed_error <= 0.01; interpolation_centroid_rmse <= 0.01; interpolation_direction_accuracy == 1.0; interpolation_point_validity == 1.0; interpolation_speed_error <= 0.01 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_minimal_velocity_extrapolation.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_minimal_velocity_extrapolation.gif) | 2026-12-26T07:48:23.487+00:00 |
| [`seq_rollout_planar_body_closed_loop`](../technique-inventory.md#seq_rollout_planar_body_closed_loop) | **PASS** | 5/5 | `rollout_position_rmse_m=0.013813`; `horizon_relative_mse=0.036587`; `contact_consistency=0.89152`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v4-pure/seq_rollout_planar_body_closed_loop.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v4-pure_seq_rollout_planar_body_closed_loop.gif) | 2026-12-26T07:54:56.019+00:00 |

Reproduce this exact global recipe on every task: `particlestream compare --all-tasks --candidate online-causal-contraction-v22-rls-v4-pure --device cuda`.

<a id="online-causal-contraction-v22-rls-v3"></a>
## `online-causal-contraction-v22-rls-v3`

[Exact declaration](../../../configs/forge/ideas/online-causal-contraction-v22-rls-v3.json)

Parent: [`online-causal-contraction-v22-rls`](causalcontraction-gan.md#online-causal-contraction-v22-rls).

Declared changes:

- Stage 1c global recipe (online-causal-contraction-v22-rls-v3): builds on v2 causal online Sherman-Morrison RLS over paired unit-energy orthogonal Gaussian RFFs with (1) rff_d_k=1536 and drift_scale=3.5 targeting physical closed-loop drift scale under clean_d_self_g, (2) detached linear RLS recall support clamp (rls_clamp_recall=true, zero squashing on p_head), and (3) support-gated conditional residual-variance gating (rls_v_h, rls_var_tau=0.005, rls_var_min_leverage=0.5) so deterministic states retain full RLS recall while stochastic multimodal forks attenuate hit toward 0 and route cleanly through stochastic MoG p_head

### Configuration delta from parent

| Field | Parent | This recipe |
| --- | --- | --- |
| `memory_policy.transport.drift_scale` | `2.0` | `3.5` |
| `memory_policy.transport.rff_d_k` | `1024` | `1536` |
| `memory_policy.transport.rls_clamp_recall` | _unset_ | `true` |
| `memory_policy.transport.rls_var_min_leverage` | _unset_ | `0.5` |
| `memory_policy.transport.rls_var_tau` | _unset_ | `0.005` |

### Effective declaration

```json
{
  "memory_policy": {
    "age_horizon": 8.0,
    "association_weight": 0.0,
    "barycentric_kinematics": false,
    "change_threshold": 0.04,
    "context_scale": 3.0,
    "contrast_threshold": 0.002,
    "decay": 0.9,
    "dim": 16,
    "key_gain": 0.5,
    "kind": "fast_weight",
    "normalize_key": false,
    "prev_val_weight": 1.0,
    "reader": "causal_state",
    "rehearsal_batch": 0,
    "replay_policy": "none",
    "reservoir_size": 64,
    "transport": {
      "context_clip": 8.0,
      "contraction_clean_prefix_len": 1,
      "contraction_max_p_self": 0.75,
      "contraction_mode": "clean_d_self_g",
      "contraction_period": 3,
      "contraction_phases": [
        1,
        2
      ],
      "contraction_prior": true,
      "contraction_ramp_steps": 80,
      "contraction_warmup_steps": 40,
      "dirac_drop_threshold": 0.001,
      "dirac_max_drop": 0.25,
      "dirac_tol": 0.0001,
      "disable_memory": false,
      "drift_clip": 4.0,
      "drift_decay": 0.85,
      "drift_proj_mode": "orthogonal",
      "drift_scale": 3.5,
      "gate_init_bias": [
        -1.5,
        -0.5
      ],
      "hit_deadzone": 0.25,
      "hit_full": 0.8,
      "keep_memory_clean": true,
      "penalty_weight": 0.0,
      "reconstruction_weight": 0.0,
      "reset_jump_ratio": 35.0,
      "rff_d_k": 1536,
      "rff_gamma": 0.998,
      "rff_omegas": [
        3.5,
        4.0
      ],
      "rff_update_mode": "rls",
      "rls_clamp_recall": true,
      "rls_p_cap_mult": 10.0,
      "rls_reg": 0.01,
      "rls_var_min_leverage": 0.5,
      "rls_var_tau": 0.005,
      "router": "gail_conditional",
      "summary_dim": 16,
      "tangent_decay": 0.99,
      "tangent_lr": 0.35,
      "tangent_max_gain": 2.0,
      "target_dim": 64,
      "train_copy_drop_prob": 0.2,
      "unbias_clamp": 1.0,
      "value_center": 0.5
    },
    "write_lr": 0.35
  },
  "recipe_overrides": {
    "input_noise_anneal_end": 1.0,
    "input_noise_std": 1e-06,
    "prior_update": "learned"
  },
  "recipe_preset": "unified_v22"
}
```

Current `cuda`, seed 0: **FAIL**, 3/10 required passes (10 measured), 3/11 stretch passes (11 measured); qualified tier 0.

Receipt identity: candidate_fingerprint `159224ee76ae4af0fcf092de598ff92617b802ab146210d2f18271e96e6f9289`; engine_source_sha256 `1139d52f43afce35583a35864c282633e772e3858b2775d00b9c6f755081ac8f`. Each receipt also binds its task and adapter source.

<a id="online-causal-contraction-v22-rls-v3-required"></a>
### Required evidence

<a id="online-causal-contraction-v22-rls-v3-tier-1-required"></a>
#### Tier 1 required

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_img_round_robin_bars4`](../technique-inventory.md#seq_img_round_robin_bars4) | **FAIL** | 0/5 | `hq=0`; `modes=0`; `finite_template_tv=1`; failed terminal bounds: finite_template_tv <= 0.15; hq >= 0.9; modes == 4.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_round_robin_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_round_robin_bars4.gif) | 2026-12-26T05:56:38.201+00:00 |
| [`seq_img_dwell_bars4`](../technique-inventory.md#seq_img_dwell_bars4) | **FAIL** | 0/5 | `hq=0`; `modes=0`; `finite_template_tv=1`; failed terminal bounds: finite_template_tv <= 0.2; hq >= 0.85; modes == 4.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_dwell_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_dwell_bars4.gif) | 2026-12-26T05:55:08.855+00:00 |
| [`seq_img_translating_bar_next`](../technique-inventory.md#seq_img_translating_bar_next) | **PASS** | 5/5 | `next_frame_rmse=0.018999`; `direction_acc=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_translating_bar_next.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_translating_bar_next.gif) | 2026-12-26T05:55:55.583+00:00 |
| [`seq_img_fork_rollout`](../technique-inventory.md#seq_img_fork_rollout) | **FAIL** | 0/5 | `hq=0`; `within_state_modes=0`; `branch_tv=1`; failed terminal bounds: branch_tv <= 0.2; hq >= 0.85; within_state_modes == 2.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_fork_rollout.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_fork_rollout.gif) | 2026-12-26T05:46:57.648+00:00 |
| [`seq_img_variable_dwell_bars4`](../technique-inventory.md#seq_img_variable_dwell_bars4) | **FAIL** | 0/5 | `hq=0`; `modes=0`; `finite_template_tv=1`; failed terminal bounds: finite_template_tv <= 0.2; hq >= 0.85; modes == 4.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_variable_dwell_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_variable_dwell_bars4.gif) | 2026-12-26T05:55:40.665+00:00 |
| [`seq_img_rare_mode_bars4`](../technique-inventory.md#seq_img_rare_mode_bars4) | **FAIL** | 0/5 | `hq=0`; `finite_template_tv=1`; `support_modes=0`; `rare_mass=0`; `rare_mass=0`; failed terminal bounds: finite_template_tv <= 0.15; hq >= 0.85; rare_mass >= 0.03125; support_modes == 4.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_rare_mode_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_rare_mode_bars4.gif) | 2026-12-26T05:56:18.462+00:00 |
| [`seq_img_delayed_cue`](../technique-inventory.md#seq_img_delayed_cue) | **FAIL** | 4/5 | `outcome_accuracy=1`; `prediction_rmse=0.093875`; failed terminal bounds: prediction_rmse <= 0.12 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_delayed_cue.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_delayed_cue.gif) | 2026-12-26T05:55:12.602+00:00 |
| [`seq_img_persistent_fork`](../technique-inventory.md#seq_img_persistent_fork) | **FAIL** | 0/5 | `hq=0`; `within_state_modes=0`; `branch_tv=1`; `trajectory_consistency=0`; failed terminal bounds: branch_tv <= 0.2; hq >= 0.85; trajectory_consistency >= 0.95; within_state_modes == 2.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_persistent_fork.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_persistent_fork.gif) | 2026-12-26T05:48:15.708+00:00 |
| [`seq_img_circle_orbit`](../technique-inventory.md#seq_img_circle_orbit) | **PASS** | 5/5 | `orbit_rmse=0.012029`; `xy_rmse=0.000962`; `step_accuracy=1`; `orbit_completion=1`; `waypoint_modes=8` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_circle_orbit.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_circle_orbit.gif) | 2026-12-26T05:54:26.910+00:00 |
| [`seq_img_square_circle_cycle`](../technique-inventory.md#seq_img_square_circle_cycle) | **PASS** | 5/5 | `cycle_rmse=0.001441`; `s2c_rmse=0.001428`; `c2s_rmse=0.001453`; `xy_rmse=0.00032`; `step_accuracy=1`; `cycle_completion=1`; `waypoint_modes=8` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_img_square_circle_cycle.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_img_square_circle_cycle.gif) | 2026-12-26T05:54:36.231+00:00 |

<a id="online-causal-contraction-v22-rls-v3-stretch"></a>
### Stretch evidence

<a id="online-causal-contraction-v22-rls-v3-tier-1-stretch"></a>
#### Tier 1 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_dense4`](../technique-inventory.md#seq_minimal_dense4) | **FAIL** | 0/5 | `valid_fraction=0`; `modes=0`; `mass_tv=1`; failed terminal bounds: mass_tv <= 0.15; modes == 4.0; valid_fraction >= 0.9 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_minimal_dense4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_minimal_dense4.gif) | 2026-12-26T05:57:11.442+00:00 |
| [`seq_minimal_tokens4`](../technique-inventory.md#seq_minimal_tokens4) | **FAIL** | 0/5 | `valid_fraction=0`; `modes=0`; `mass_tv=1`; failed terminal bounds: mass_tv <= 0.1; modes == 4.0; valid_fraction == 1.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_minimal_tokens4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_minimal_tokens4.gif) | 2026-12-26T05:56:55.443+00:00 |

<a id="online-causal-contraction-v22-rls-v3-tier-2-stretch"></a>
#### Tier 2 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_kernel2x2`](../technique-inventory.md#seq_minimal_kernel2x2) | **FAIL** | 0/5 | `seen_response_rmse=0.032314`; `seen_max_abs_error=0.10879`; `heldout_response_rmse=0.076882`; `heldout_max_abs_error=0.16331`; failed terminal bounds: heldout_max_abs_error <= 0.05; heldout_response_rmse <= 0.03; seen_max_abs_error <= 0.05; seen_response_rmse <= 0.03 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_minimal_kernel2x2.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_minimal_kernel2x2.gif) | 2026-12-26T05:56:45.893+00:00 |
| [`seq_minimal_addition2bit`](../technique-inventory.md#seq_minimal_addition2bit) | **FAIL** | 0/5 | `seen_exact_accuracy=0.625`; `seen_min_bit_confidence=0.093771`; `heldout_exact_accuracy=0`; `heldout_min_bit_confidence=0.089108`; failed terminal bounds: heldout_exact_accuracy == 1.0; heldout_min_bit_confidence >= 0.9; seen_exact_accuracy == 1.0; seen_min_bit_confidence >= 0.9 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_minimal_addition2bit.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_minimal_addition2bit.gif) | 2026-12-26T05:57:01.208+00:00 |
| [`seq_robotics_fetch_reach`](../technique-inventory.md#seq_robotics_fetch_reach) | **PASS** | 5/5 | `position_delta_rmse_m=0.0016371`; `relative_mse=0.0095364`; `moving_direction_accuracy=0.97917`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_robotics_fetch_reach.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_robotics_fetch_reach.gif) | 2026-12-26T05:51:10.733+00:00 |
| [`seq_robotics_fetch_push`](../technique-inventory.md#seq_robotics_fetch_push) | **FAIL** | 0/5 | `position_delta_rmse_m=0.010618`; `relative_mse=0.75118`; `moving_direction_accuracy=0.83721`; `finite_fraction=1`; failed terminal bounds: position_delta_rmse_m <= 0.005 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_robotics_fetch_push.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_robotics_fetch_push.gif) | 2026-12-26T05:52:18.445+00:00 |
| [`seq_robotics_fetch_slide`](../technique-inventory.md#seq_robotics_fetch_slide) | **PASS** | 5/5 | `position_delta_rmse_m=0.0044396`; `relative_mse=0.11996`; `moving_direction_accuracy=0.95098`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_robotics_fetch_slide.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_robotics_fetch_slide.gif) | 2026-12-26T05:53:21.920+00:00 |
| [`seq_robotics_fetch_pick_and_place`](../technique-inventory.md#seq_robotics_fetch_pick_and_place) | **PASS** | 5/5 | `position_delta_rmse_m=0.0012397`; `relative_mse=0.0097908`; `moving_direction_accuracy=0.98246`; `finite_fraction=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_robotics_fetch_pick_and_place.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_robotics_fetch_pick_and_place.gif) | 2026-12-26T05:51:12.256+00:00 |
| [`seq_robotics_hand_reach`](../technique-inventory.md#seq_robotics_hand_reach) | **FAIL** | 0/5 | `position_delta_rmse_m=0.0082096`; `relative_mse=0.9969`; `moving_direction_accuracy=0.62734`; `finite_fraction=1`; failed terminal bounds: moving_direction_accuracy >= 0.75; position_delta_rmse_m <= 0.005; relative_mse <= 0.8 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_robotics_hand_reach.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_robotics_hand_reach.gif) | 2026-12-26T05:52:21.476+00:00 |

<a id="online-causal-contraction-v22-rls-v3-tier-3-stretch"></a>
#### Tier 3 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_velocity_extrapolation`](../technique-inventory.md#seq_minimal_velocity_extrapolation) | **FAIL** | 0/5 | `interpolation_centroid_rmse=0.056156`; `interpolation_speed_error=0.070515`; `interpolation_raw_rmse=0.042048`; `interpolation_point_validity=0.16667`; `interpolation_direction_accuracy=0.66667`; `extrapolation_centroid_rmse=0.17522`; `extrapolation_speed_error=0.16035`; `extrapolation_raw_rmse=0.057368`; `extrapolation_point_validity=0`; `extrapolation_direction_accuracy=0.66667`; failed terminal bounds: extrapolation_centroid_rmse <= 0.01; extrapolation_direction_accuracy == 1.0; extrapolation_point_validity == 1.0; extrapolation_speed_error <= 0.01; interpolation_centroid_rmse <= 0.01; interpolation_direction_accuracy == 1.0; interpolation_point_validity == 1.0; interpolation_speed_error <= 0.01 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_minimal_velocity_extrapolation.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_minimal_velocity_extrapolation.gif) | 2026-12-26T05:49:27.900+00:00 |
| [`seq_rollout_planar_body_closed_loop`](../technique-inventory.md#seq_rollout_planar_body_closed_loop) | **FAIL** | 4/5 | `rollout_position_rmse_m=0.013475`; `horizon_relative_mse=0.034816`; `contact_consistency=0.90268`; `finite_fraction=1`; failed terminal bounds: contact_consistency >= 0.85 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-v3/seq_rollout_planar_body_closed_loop.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-v3_seq_rollout_planar_body_closed_loop.gif) | 2026-12-26T05:48:25.075+00:00 |

Reproduce this exact global recipe on every task: `particlestream compare --all-tasks --candidate online-causal-contraction-v22-rls-v3 --device cuda`.

<a id="online-causal-contraction-v22-rls"></a>
## `online-causal-contraction-v22-rls`

[Exact declaration](../../../configs/forge/ideas/online-causal-contraction-v22-rls.json)

Parent: [`online-causal-contraction-v22-rls-memory`](causalcontraction-gan.md#online-causal-contraction-v22-rls-memory).

Declared changes:

- Exact causal single-arrival Sherman-Morrison RLS over paired unit-energy orthogonal Gaussian RFFs (rff_update_mode=rls, rff_omegas=(3.5, 4.0), rff_d_k=1024, rls_reg=0.01, rff_gamma=0.998, rls_p_cap_mult=10.0, unbias_clamp=1.0) with conservative StickBreakingCopyGate bias (-1.5, -0.5) and training-only copy-drop floor (train_copy_drop_prob=0.20, eval identity)
- Stage 1b Arm 2 (online-causal-contraction-v22-rls): single-factor delta enabling calibrated Primitive 4 CausalSelfFeedContraction (contraction_mode=clean_d_self_g, drift_proj_mode=orthogonal, drift_scale=2.0, reset_jump_ratio=35.0, warmup=40, ramp=80, period=3, phases=(1, 2), keep_memory_clean=true) targeting physical closed-loop drift scale while keeping D and RLS memory strictly clean

### Configuration delta from parent

| Field | Parent | This recipe |
| --- | --- | --- |
| `memory_policy.transport.contraction_mode` | `"off"` | `"clean_d_self_g"` |

### Effective declaration

```json
{
  "memory_policy": {
    "age_horizon": 8.0,
    "association_weight": 0.0,
    "barycentric_kinematics": false,
    "change_threshold": 0.04,
    "context_scale": 3.0,
    "contrast_threshold": 0.002,
    "decay": 0.9,
    "dim": 16,
    "key_gain": 0.5,
    "kind": "fast_weight",
    "normalize_key": false,
    "prev_val_weight": 1.0,
    "reader": "causal_state",
    "rehearsal_batch": 0,
    "replay_policy": "none",
    "reservoir_size": 64,
    "transport": {
      "context_clip": 8.0,
      "contraction_clean_prefix_len": 1,
      "contraction_max_p_self": 0.75,
      "contraction_mode": "clean_d_self_g",
      "contraction_period": 3,
      "contraction_phases": [
        1,
        2
      ],
      "contraction_prior": true,
      "contraction_ramp_steps": 80,
      "contraction_warmup_steps": 40,
      "dirac_drop_threshold": 0.001,
      "dirac_max_drop": 0.25,
      "dirac_tol": 0.0001,
      "disable_memory": false,
      "drift_clip": 4.0,
      "drift_decay": 0.85,
      "drift_proj_mode": "orthogonal",
      "drift_scale": 2.0,
      "gate_init_bias": [
        -1.5,
        -0.5
      ],
      "hit_deadzone": 0.25,
      "hit_full": 0.8,
      "keep_memory_clean": true,
      "penalty_weight": 0.0,
      "reconstruction_weight": 0.0,
      "reset_jump_ratio": 35.0,
      "rff_d_k": 1024,
      "rff_gamma": 0.998,
      "rff_omegas": [
        3.5,
        4.0
      ],
      "rff_update_mode": "rls",
      "rls_p_cap_mult": 10.0,
      "rls_reg": 0.01,
      "router": "gail_conditional",
      "summary_dim": 16,
      "tangent_decay": 0.99,
      "tangent_lr": 0.35,
      "tangent_max_gain": 2.0,
      "target_dim": 64,
      "train_copy_drop_prob": 0.2,
      "unbias_clamp": 1.0,
      "value_center": 0.5
    },
    "write_lr": 0.35
  },
  "recipe_overrides": {
    "input_noise_anneal_end": 1.0,
    "input_noise_std": 1e-06,
    "prior_update": "learned"
  },
  "recipe_preset": "unified_v22"
}
```

Current `cuda`, seed 0: **FAIL**, 4/10 required passes (7 measured), 0/11 stretch passes (2 measured); qualified tier 0.

Receipt identity: candidate_fingerprint `9c23ba5843d45e11c8659d3039a4cd13c8bf43f634bcc297c14ce5beda171d7f`; engine_source_sha256 `1139d52f43afce35583a35864c282633e772e3858b2775d00b9c6f755081ac8f`. Each receipt also binds its task and adapter source.

<a id="online-causal-contraction-v22-rls-required"></a>
### Required evidence

<a id="online-causal-contraction-v22-rls-tier-1-required"></a>
#### Tier 1 required

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_img_round_robin_bars4`](../technique-inventory.md#seq_img_round_robin_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_dwell_bars4`](../technique-inventory.md#seq_img_dwell_bars4) | **FAIL** | 0/5 | `hq=0`; `modes=0`; `finite_template_tv=1`; failed terminal bounds: finite_template_tv <= 0.2; hq >= 0.85; modes == 4.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls/seq_img_dwell_bars4.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls_seq_img_dwell_bars4.gif) | 2026-12-26T05:38:18.793+00:00 |
| [`seq_img_translating_bar_next`](../technique-inventory.md#seq_img_translating_bar_next) | **PASS** | 5/5 | `next_frame_rmse=0.001698`; `direction_acc=1` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls/seq_img_translating_bar_next.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls_seq_img_translating_bar_next.gif) | 2026-12-26T05:37:42.502+00:00 |
| [`seq_img_fork_rollout`](../technique-inventory.md#seq_img_fork_rollout) | **FAIL** | 0/5 | `hq=0`; `within_state_modes=0`; `branch_tv=1`; failed terminal bounds: branch_tv <= 0.2; hq >= 0.85; within_state_modes == 2.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls/seq_img_fork_rollout.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls_seq_img_fork_rollout.gif) | 2026-12-26T05:38:51.097+00:00 |
| [`seq_img_variable_dwell_bars4`](../technique-inventory.md#seq_img_variable_dwell_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_rare_mode_bars4`](../technique-inventory.md#seq_img_rare_mode_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_delayed_cue`](../technique-inventory.md#seq_img_delayed_cue) | **PASS** | 5/5 | `outcome_accuracy=1`; `prediction_rmse=0.052134` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls/seq_img_delayed_cue.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls_seq_img_delayed_cue.gif) | 2026-12-26T05:36:48.363+00:00 |
| [`seq_img_persistent_fork`](../technique-inventory.md#seq_img_persistent_fork) | **FAIL** | 0/5 | `hq=0`; `within_state_modes=0`; `branch_tv=1`; `trajectory_consistency=0`; failed terminal bounds: branch_tv <= 0.2; hq >= 0.85; trajectory_consistency >= 0.95; within_state_modes == 2.0 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls/seq_img_persistent_fork.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls_seq_img_persistent_fork.gif) | 2026-12-26T05:37:55.593+00:00 |
| [`seq_img_circle_orbit`](../technique-inventory.md#seq_img_circle_orbit) | **PASS** | 5/5 | `orbit_rmse=0.001388`; `xy_rmse=0.000278`; `step_accuracy=1`; `orbit_completion=1`; `waypoint_modes=8` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls/seq_img_circle_orbit.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls_seq_img_circle_orbit.gif) | 2026-12-26T05:36:58.762+00:00 |
| [`seq_img_square_circle_cycle`](../technique-inventory.md#seq_img_square_circle_cycle) | **PASS** | 5/5 | `cycle_rmse=0.001417`; `s2c_rmse=0.001414`; `c2s_rmse=0.001419`; `xy_rmse=0.000323`; `step_accuracy=1`; `cycle_completion=1`; `waypoint_modes=8` | [receipt](../receipts/cuda/online-causal-contraction-v22-rls/seq_img_square_circle_cycle.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls_seq_img_square_circle_cycle.gif) | 2026-12-26T05:41:12.682+00:00 |

<a id="online-causal-contraction-v22-rls-stretch"></a>
### Stretch evidence

<a id="online-causal-contraction-v22-rls-tier-1-stretch"></a>
#### Tier 1 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_dense4`](../technique-inventory.md#seq_minimal_dense4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_tokens4`](../technique-inventory.md#seq_minimal_tokens4) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-rls-tier-2-stretch"></a>
#### Tier 2 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_kernel2x2`](../technique-inventory.md#seq_minimal_kernel2x2) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_addition2bit`](../technique-inventory.md#seq_minimal_addition2bit) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_reach`](../technique-inventory.md#seq_robotics_fetch_reach) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_push`](../technique-inventory.md#seq_robotics_fetch_push) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_slide`](../technique-inventory.md#seq_robotics_fetch_slide) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_pick_and_place`](../technique-inventory.md#seq_robotics_fetch_pick_and_place) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_hand_reach`](../technique-inventory.md#seq_robotics_hand_reach) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-rls-tier-3-stretch"></a>
#### Tier 3 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_velocity_extrapolation`](../technique-inventory.md#seq_minimal_velocity_extrapolation) | **FAIL** | 0/5 | `interpolation_centroid_rmse=1000`; `interpolation_speed_error=1e+06`; `interpolation_raw_rmse=1000`; `interpolation_point_validity=0`; `interpolation_direction_accuracy=0`; `extrapolation_centroid_rmse=1000`; `extrapolation_speed_error=1e+06`; `extrapolation_raw_rmse=1000`; `extrapolation_point_validity=0`; `extrapolation_direction_accuracy=0`; failed terminal bounds: extrapolation_centroid_rmse <= 0.01; extrapolation_direction_accuracy == 1.0; extrapolation_point_validity == 1.0; extrapolation_raw_rmse <= 0.12; extrapolation_speed_error <= 0.01; interpolation_centroid_rmse <= 0.01; interpolation_direction_accuracy == 1.0; interpolation_point_validity == 1.0; interpolation_raw_rmse <= 0.12; interpolation_speed_error <= 0.01 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls/seq_minimal_velocity_extrapolation.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls_seq_minimal_velocity_extrapolation.gif) | 2026-12-26T05:39:14.686+00:00 |
| [`seq_rollout_planar_body_closed_loop`](../technique-inventory.md#seq_rollout_planar_body_closed_loop) | **FAIL** | 3/5 | `rollout_position_rmse_m=0.012292`; `horizon_relative_mse=0.028974`; `contact_consistency=0.91652`; `finite_fraction=1`; failed terminal bounds: contact_consistency >= 0.85 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls/seq_rollout_planar_body_closed_loop.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls_seq_rollout_planar_body_closed_loop.gif) | 2026-12-26T05:35:02.697+00:00 |

Reproduce this exact global recipe on every task: `particlestream compare --all-tasks --candidate online-causal-contraction-v22-rls --device cuda`.

<a id="online-causal-contraction-v22"></a>
## `online-causal-contraction-v22`

[Exact declaration](../../../configs/forge/ideas/online-causal-contraction-v22.json)

Parent: [`online-causal-contraction-v22-memory`](causalcontraction-gan.md#online-causal-contraction-v22-memory).

Declared changes:

- Primitives 1-3 enabled (disable_memory=false: causal_decay_reset_scan drift tracker + MultiScaleRFFDeltaMemory omegas=(1.5, 3.5), d_k=512, gamma=0.999 + StickBreakingCopyGate + SelfRegulatingDiracThermostat)
- Arm 3 closed-loop contraction (online-causal-contraction-v22): single-factor delta enabling Primitive 4 CausalSelfFeedContraction (contraction_mode=clean_d_self_g, warmup=80, ramp=160, max_p_self=0.75, period=6, phases=(2, 4), clean_prefix_len=1, keep_memory_clean=true) so D remains strictly clean while G and StickBreakingCopyGate contract drifted rollout contexts purely adversarially

### Configuration delta from parent

| Field | Parent | This recipe |
| --- | --- | --- |
| `memory_policy.transport.contraction_mode` | `"off"` | `"clean_d_self_g"` |

### Effective declaration

```json
{
  "memory_policy": {
    "age_horizon": 8.0,
    "association_weight": 0.0,
    "barycentric_kinematics": false,
    "change_threshold": 0.04,
    "context_scale": 3.0,
    "contrast_threshold": 0.002,
    "decay": 0.9,
    "dim": 16,
    "key_gain": 0.5,
    "kind": "fast_weight",
    "normalize_key": false,
    "prev_val_weight": 1.0,
    "reader": "causal_state",
    "rehearsal_batch": 0,
    "replay_policy": "none",
    "reservoir_size": 64,
    "transport": {
      "context_clip": 8.0,
      "contraction_clean_prefix_len": 1,
      "contraction_max_p_self": 0.75,
      "contraction_mode": "clean_d_self_g",
      "contraction_period": 6,
      "contraction_phases": [
        2,
        4
      ],
      "contraction_prior": true,
      "contraction_ramp_steps": 160,
      "contraction_warmup_steps": 80,
      "dirac_drop_threshold": 0.001,
      "dirac_max_drop": 0.25,
      "dirac_tol": 0.0001,
      "disable_memory": false,
      "drift_clip": 4.0,
      "drift_decay": 0.85,
      "drift_proj_mode": "tangent",
      "drift_scale": 1.0,
      "hit_deadzone": 0.25,
      "hit_full": 0.8,
      "keep_memory_clean": true,
      "penalty_weight": 0.0,
      "reconstruction_weight": 0.0,
      "reset_jump_ratio": 6.0,
      "rff_d_k": 512,
      "rff_gamma": 0.999,
      "rff_omegas": [
        1.5,
        3.5
      ],
      "router": "gail_conditional",
      "summary_dim": 16,
      "tangent_decay": 0.99,
      "tangent_lr": 0.35,
      "tangent_max_gain": 2.0,
      "target_dim": 64,
      "unbias_clamp": 0.85,
      "value_center": 0.5
    },
    "write_lr": 0.35
  },
  "recipe_overrides": {
    "input_noise_anneal_end": 1.0,
    "input_noise_std": 1e-06,
    "prior_update": "learned"
  },
  "recipe_preset": "unified_v22"
}
```

Current `cuda`, seed 0: **INCOMPLETE**, 0/10 required passes (0 measured), 0/11 stretch passes (1 measured); qualified tier 0.

Receipt identity: candidate_fingerprint `5906142c9eea0ce53c0f9512aa5214124b6230b4082aa0ecefa51ab27bc82e98`; engine_source_sha256 `1139d52f43afce35583a35864c282633e772e3858b2775d00b9c6f755081ac8f`. Each receipt also binds its task and adapter source.

<a id="online-causal-contraction-v22-required"></a>
### Required evidence

<a id="online-causal-contraction-v22-tier-1-required"></a>
#### Tier 1 required

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_img_round_robin_bars4`](../technique-inventory.md#seq_img_round_robin_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_dwell_bars4`](../technique-inventory.md#seq_img_dwell_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_translating_bar_next`](../technique-inventory.md#seq_img_translating_bar_next) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_fork_rollout`](../technique-inventory.md#seq_img_fork_rollout) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_variable_dwell_bars4`](../technique-inventory.md#seq_img_variable_dwell_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_rare_mode_bars4`](../technique-inventory.md#seq_img_rare_mode_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_delayed_cue`](../technique-inventory.md#seq_img_delayed_cue) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_persistent_fork`](../technique-inventory.md#seq_img_persistent_fork) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_circle_orbit`](../technique-inventory.md#seq_img_circle_orbit) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_square_circle_cycle`](../technique-inventory.md#seq_img_square_circle_cycle) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-stretch"></a>
### Stretch evidence

<a id="online-causal-contraction-v22-tier-1-stretch"></a>
#### Tier 1 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_dense4`](../technique-inventory.md#seq_minimal_dense4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_tokens4`](../technique-inventory.md#seq_minimal_tokens4) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-tier-2-stretch"></a>
#### Tier 2 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_kernel2x2`](../technique-inventory.md#seq_minimal_kernel2x2) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_addition2bit`](../technique-inventory.md#seq_minimal_addition2bit) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_reach`](../technique-inventory.md#seq_robotics_fetch_reach) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_push`](../technique-inventory.md#seq_robotics_fetch_push) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_slide`](../technique-inventory.md#seq_robotics_fetch_slide) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_pick_and_place`](../technique-inventory.md#seq_robotics_fetch_pick_and_place) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_hand_reach`](../technique-inventory.md#seq_robotics_hand_reach) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-tier-3-stretch"></a>
#### Tier 3 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_velocity_extrapolation`](../technique-inventory.md#seq_minimal_velocity_extrapolation) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_rollout_planar_body_closed_loop`](../technique-inventory.md#seq_rollout_planar_body_closed_loop) | **FAIL** | 0/5 | `rollout_position_rmse_m=0.037961`; `horizon_relative_mse=0.27633`; `contact_consistency=0.59911`; `finite_fraction=1`; failed terminal bounds: contact_consistency >= 0.85; horizon_relative_mse <= 0.15; rollout_position_rmse_m <= 0.015 | [receipt](../receipts/cuda/online-causal-contraction-v22/seq_rollout_planar_body_closed_loop.json) · [goal.gif](../gifs/online-causal-contraction-v22_seq_rollout_planar_body_closed_loop.gif) | 2026-12-26T05:08:08.146+00:00 |

Reproduce this exact global recipe on every task: `particlestream compare --all-tasks --candidate online-causal-contraction-v22 --device cuda`.

<a id="online-causal-contraction-v22-base"></a>
## `online-causal-contraction-v22-base`

[Exact declaration](../../../configs/forge/ideas/online-causal-contraction-v22-base.json)

Declared changes:

- Pure-adversarial ParticleGAN 0.20.0 unified_v22 equilibrated optimizer with prior_update=learned and zero auxiliary reconstruction, CE, KL, MSE, L1, or BCE losses (penalty_weight=0.0, reconstruction_weight=0.0)
- Strict online batch_size=1 single-arrival execution with replay_policy=none, rehearsal_batch=0, zero generator probes (probe_law=no_generator_probes_v1), zero norms, zero softmax, and sequential single-sample critic fwAD probes (input_noise_std=1e-6, input_noise_anneal_end=1.0)
- Unnormalized CausalStateMemory reader (dim=16, normalize_key=false, contrast_threshold=0.002, prev_val_weight=1.0)
- Arm 1 ablation baseline (online-causal-contraction-v22-base): CausalContractionPrior with disable_memory=true and contraction_mode=off

### Effective declaration

```json
{
  "memory_policy": {
    "age_horizon": 8.0,
    "association_weight": 0.0,
    "barycentric_kinematics": false,
    "change_threshold": 0.04,
    "context_scale": 3.0,
    "contrast_threshold": 0.002,
    "decay": 0.9,
    "dim": 16,
    "key_gain": 0.5,
    "kind": "fast_weight",
    "normalize_key": false,
    "prev_val_weight": 1.0,
    "reader": "causal_state",
    "rehearsal_batch": 0,
    "replay_policy": "none",
    "reservoir_size": 64,
    "transport": {
      "context_clip": 8.0,
      "contraction_clean_prefix_len": 1,
      "contraction_max_p_self": 0.75,
      "contraction_mode": "off",
      "contraction_period": 6,
      "contraction_phases": [
        2,
        4
      ],
      "contraction_prior": true,
      "contraction_ramp_steps": 160,
      "contraction_warmup_steps": 80,
      "dirac_drop_threshold": 0.001,
      "dirac_max_drop": 0.25,
      "dirac_tol": 0.0001,
      "disable_memory": true,
      "drift_clip": 4.0,
      "drift_decay": 0.85,
      "drift_proj_mode": "tangent",
      "drift_scale": 1.0,
      "hit_deadzone": 0.25,
      "hit_full": 0.8,
      "keep_memory_clean": true,
      "penalty_weight": 0.0,
      "reconstruction_weight": 0.0,
      "reset_jump_ratio": 6.0,
      "rff_d_k": 512,
      "rff_gamma": 0.999,
      "rff_omegas": [
        1.5,
        3.5
      ],
      "router": "gail_conditional",
      "summary_dim": 16,
      "tangent_decay": 0.99,
      "tangent_lr": 0.35,
      "tangent_max_gain": 2.0,
      "target_dim": 64,
      "unbias_clamp": 0.85,
      "value_center": 0.5
    },
    "write_lr": 0.35
  },
  "recipe_overrides": {
    "input_noise_anneal_end": 1.0,
    "input_noise_std": 1e-06,
    "prior_update": "learned"
  },
  "recipe_preset": "unified_v22"
}
```

Current `cuda`, seed 0: **INCOMPLETE**, 0/10 required passes (0 measured), 0/11 stretch passes (1 measured); qualified tier 0.

Receipt identity: candidate_fingerprint `57c8e95f76c7cc2bb9453f26b9f24a50e030b535eb836d020942b55c5ebc0e66`; engine_source_sha256 `1139d52f43afce35583a35864c282633e772e3858b2775d00b9c6f755081ac8f`. Each receipt also binds its task and adapter source.

<a id="online-causal-contraction-v22-base-required"></a>
### Required evidence

<a id="online-causal-contraction-v22-base-tier-1-required"></a>
#### Tier 1 required

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_img_round_robin_bars4`](../technique-inventory.md#seq_img_round_robin_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_dwell_bars4`](../technique-inventory.md#seq_img_dwell_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_translating_bar_next`](../technique-inventory.md#seq_img_translating_bar_next) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_fork_rollout`](../technique-inventory.md#seq_img_fork_rollout) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_variable_dwell_bars4`](../technique-inventory.md#seq_img_variable_dwell_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_rare_mode_bars4`](../technique-inventory.md#seq_img_rare_mode_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_delayed_cue`](../technique-inventory.md#seq_img_delayed_cue) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_persistent_fork`](../technique-inventory.md#seq_img_persistent_fork) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_circle_orbit`](../technique-inventory.md#seq_img_circle_orbit) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_square_circle_cycle`](../technique-inventory.md#seq_img_square_circle_cycle) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-base-stretch"></a>
### Stretch evidence

<a id="online-causal-contraction-v22-base-tier-1-stretch"></a>
#### Tier 1 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_dense4`](../technique-inventory.md#seq_minimal_dense4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_tokens4`](../technique-inventory.md#seq_minimal_tokens4) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-base-tier-2-stretch"></a>
#### Tier 2 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_kernel2x2`](../technique-inventory.md#seq_minimal_kernel2x2) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_addition2bit`](../technique-inventory.md#seq_minimal_addition2bit) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_reach`](../technique-inventory.md#seq_robotics_fetch_reach) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_push`](../technique-inventory.md#seq_robotics_fetch_push) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_slide`](../technique-inventory.md#seq_robotics_fetch_slide) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_pick_and_place`](../technique-inventory.md#seq_robotics_fetch_pick_and_place) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_hand_reach`](../technique-inventory.md#seq_robotics_hand_reach) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-base-tier-3-stretch"></a>
#### Tier 3 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_velocity_extrapolation`](../technique-inventory.md#seq_minimal_velocity_extrapolation) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_rollout_planar_body_closed_loop`](../technique-inventory.md#seq_rollout_planar_body_closed_loop) | **FAIL** | 0/5 | `rollout_position_rmse_m=0.031178`; `horizon_relative_mse=0.18639`; `contact_consistency=0.52455`; `finite_fraction=1`; failed terminal bounds: contact_consistency >= 0.85; horizon_relative_mse <= 0.15; rollout_position_rmse_m <= 0.015 | [receipt](../receipts/cuda/online-causal-contraction-v22-base/seq_rollout_planar_body_closed_loop.json) · [goal.gif](../gifs/online-causal-contraction-v22-base_seq_rollout_planar_body_closed_loop.gif) | 2026-12-26T05:07:50.221+00:00 |

Reproduce this exact global recipe on every task: `particlestream compare --all-tasks --candidate online-causal-contraction-v22-base --device cuda`.

<a id="online-causal-contraction-v22-memory"></a>
## `online-causal-contraction-v22-memory`

[Exact declaration](../../../configs/forge/ideas/online-causal-contraction-v22-memory.json)

Parent: [`online-causal-contraction-v22-base`](causalcontraction-gan.md#online-causal-contraction-v22-base).

Declared changes:

- Arm 2 teacher-forced memory ablation (online-causal-contraction-v22-memory): single-factor delta enabling Primitives 1-3 (disable_memory=false: MultiScaleRFFDeltaMemory bank omegas=(1.5, 3.5), d_k=512, gamma=0.999 + StickBreakingCopyGate + SelfRegulatingDiracThermostat) with contraction_mode=off

### Configuration delta from parent

| Field | Parent | This recipe |
| --- | --- | --- |
| `memory_policy.transport.disable_memory` | `true` | `false` |

### Effective declaration

```json
{
  "memory_policy": {
    "age_horizon": 8.0,
    "association_weight": 0.0,
    "barycentric_kinematics": false,
    "change_threshold": 0.04,
    "context_scale": 3.0,
    "contrast_threshold": 0.002,
    "decay": 0.9,
    "dim": 16,
    "key_gain": 0.5,
    "kind": "fast_weight",
    "normalize_key": false,
    "prev_val_weight": 1.0,
    "reader": "causal_state",
    "rehearsal_batch": 0,
    "replay_policy": "none",
    "reservoir_size": 64,
    "transport": {
      "context_clip": 8.0,
      "contraction_clean_prefix_len": 1,
      "contraction_max_p_self": 0.75,
      "contraction_mode": "off",
      "contraction_period": 6,
      "contraction_phases": [
        2,
        4
      ],
      "contraction_prior": true,
      "contraction_ramp_steps": 160,
      "contraction_warmup_steps": 80,
      "dirac_drop_threshold": 0.001,
      "dirac_max_drop": 0.25,
      "dirac_tol": 0.0001,
      "disable_memory": false,
      "drift_clip": 4.0,
      "drift_decay": 0.85,
      "drift_proj_mode": "tangent",
      "drift_scale": 1.0,
      "hit_deadzone": 0.25,
      "hit_full": 0.8,
      "keep_memory_clean": true,
      "penalty_weight": 0.0,
      "reconstruction_weight": 0.0,
      "reset_jump_ratio": 6.0,
      "rff_d_k": 512,
      "rff_gamma": 0.999,
      "rff_omegas": [
        1.5,
        3.5
      ],
      "router": "gail_conditional",
      "summary_dim": 16,
      "tangent_decay": 0.99,
      "tangent_lr": 0.35,
      "tangent_max_gain": 2.0,
      "target_dim": 64,
      "unbias_clamp": 0.85,
      "value_center": 0.5
    },
    "write_lr": 0.35
  },
  "recipe_overrides": {
    "input_noise_anneal_end": 1.0,
    "input_noise_std": 1e-06,
    "prior_update": "learned"
  },
  "recipe_preset": "unified_v22"
}
```

Current `cuda`, seed 0: **INCOMPLETE**, 0/10 required passes (0 measured), 0/11 stretch passes (1 measured); qualified tier 0.

Receipt identity: candidate_fingerprint `98aa4a248c3a10a093a9b3da6ef1a8de2eb38bd8332ed4619890a186201c88cd`; engine_source_sha256 `1139d52f43afce35583a35864c282633e772e3858b2775d00b9c6f755081ac8f`. Each receipt also binds its task and adapter source.

<a id="online-causal-contraction-v22-memory-required"></a>
### Required evidence

<a id="online-causal-contraction-v22-memory-tier-1-required"></a>
#### Tier 1 required

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_img_round_robin_bars4`](../technique-inventory.md#seq_img_round_robin_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_dwell_bars4`](../technique-inventory.md#seq_img_dwell_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_translating_bar_next`](../technique-inventory.md#seq_img_translating_bar_next) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_fork_rollout`](../technique-inventory.md#seq_img_fork_rollout) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_variable_dwell_bars4`](../technique-inventory.md#seq_img_variable_dwell_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_rare_mode_bars4`](../technique-inventory.md#seq_img_rare_mode_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_delayed_cue`](../technique-inventory.md#seq_img_delayed_cue) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_persistent_fork`](../technique-inventory.md#seq_img_persistent_fork) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_circle_orbit`](../technique-inventory.md#seq_img_circle_orbit) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_square_circle_cycle`](../technique-inventory.md#seq_img_square_circle_cycle) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-memory-stretch"></a>
### Stretch evidence

<a id="online-causal-contraction-v22-memory-tier-1-stretch"></a>
#### Tier 1 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_dense4`](../technique-inventory.md#seq_minimal_dense4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_tokens4`](../technique-inventory.md#seq_minimal_tokens4) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-memory-tier-2-stretch"></a>
#### Tier 2 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_kernel2x2`](../technique-inventory.md#seq_minimal_kernel2x2) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_addition2bit`](../technique-inventory.md#seq_minimal_addition2bit) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_reach`](../technique-inventory.md#seq_robotics_fetch_reach) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_push`](../technique-inventory.md#seq_robotics_fetch_push) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_slide`](../technique-inventory.md#seq_robotics_fetch_slide) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_pick_and_place`](../technique-inventory.md#seq_robotics_fetch_pick_and_place) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_hand_reach`](../technique-inventory.md#seq_robotics_hand_reach) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-memory-tier-3-stretch"></a>
#### Tier 3 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_velocity_extrapolation`](../technique-inventory.md#seq_minimal_velocity_extrapolation) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_rollout_planar_body_closed_loop`](../technique-inventory.md#seq_rollout_planar_body_closed_loop) | **FAIL** | 0/5 | `rollout_position_rmse_m=0.037959`; `horizon_relative_mse=0.2763`; `contact_consistency=0.59911`; `finite_fraction=1`; failed terminal bounds: contact_consistency >= 0.85; horizon_relative_mse <= 0.15; rollout_position_rmse_m <= 0.015 | [receipt](../receipts/cuda/online-causal-contraction-v22-memory/seq_rollout_planar_body_closed_loop.json) · [goal.gif](../gifs/online-causal-contraction-v22-memory_seq_rollout_planar_body_closed_loop.gif) | 2026-12-26T05:09:23.856+00:00 |

Reproduce this exact global recipe on every task: `particlestream compare --all-tasks --candidate online-causal-contraction-v22-memory --device cuda`.

<a id="online-causal-contraction-v22-rls-memory"></a>
## `online-causal-contraction-v22-rls-memory`

[Exact declaration](../../../configs/forge/ideas/online-causal-contraction-v22-rls-memory.json)

Parent: [`online-causal-contraction-v22-memory`](causalcontraction-gan.md#online-causal-contraction-v22-memory).

Declared changes:

- Stage 1b Arm 1 (online-causal-contraction-v22-rls-memory): upgrades Primitive 2 write law to exact causal single-arrival Sherman-Morrison RLS over paired unit-energy orthogonal Gaussian RFFs (rff_update_mode=rls, rff_omegas=(3.5, 4.0), rff_d_k=1024, rls_reg=0.01, rff_gamma=0.998, rls_p_cap_mult=10.0, unbias_clamp=1.0) with conservative StickBreakingCopyGate bias (-1.5, -0.5) and training-only copy-drop floor (train_copy_drop_prob=0.20, eval identity) under teacher-forced contraction_mode=off

### Configuration delta from parent

| Field | Parent | This recipe |
| --- | --- | --- |
| `memory_policy.transport.contraction_period` | `6` | `3` |
| `memory_policy.transport.contraction_phases` | `[2, 4]` | `[1, 2]` |
| `memory_policy.transport.contraction_ramp_steps` | `160` | `80` |
| `memory_policy.transport.contraction_warmup_steps` | `80` | `40` |
| `memory_policy.transport.drift_proj_mode` | `"tangent"` | `"orthogonal"` |
| `memory_policy.transport.drift_scale` | `1.0` | `2.0` |
| `memory_policy.transport.gate_init_bias` | _unset_ | `[-1.5, -0.5]` |
| `memory_policy.transport.reset_jump_ratio` | `6.0` | `35.0` |
| `memory_policy.transport.rff_d_k` | `512` | `1024` |
| `memory_policy.transport.rff_gamma` | `0.999` | `0.998` |
| `memory_policy.transport.rff_omegas` | `[1.5, 3.5]` | `[3.5, 4.0]` |
| `memory_policy.transport.rff_update_mode` | _unset_ | `"rls"` |
| `memory_policy.transport.rls_p_cap_mult` | _unset_ | `10.0` |
| `memory_policy.transport.rls_reg` | _unset_ | `0.01` |
| `memory_policy.transport.train_copy_drop_prob` | _unset_ | `0.2` |
| `memory_policy.transport.unbias_clamp` | `0.85` | `1.0` |

### Effective declaration

```json
{
  "memory_policy": {
    "age_horizon": 8.0,
    "association_weight": 0.0,
    "barycentric_kinematics": false,
    "change_threshold": 0.04,
    "context_scale": 3.0,
    "contrast_threshold": 0.002,
    "decay": 0.9,
    "dim": 16,
    "key_gain": 0.5,
    "kind": "fast_weight",
    "normalize_key": false,
    "prev_val_weight": 1.0,
    "reader": "causal_state",
    "rehearsal_batch": 0,
    "replay_policy": "none",
    "reservoir_size": 64,
    "transport": {
      "context_clip": 8.0,
      "contraction_clean_prefix_len": 1,
      "contraction_max_p_self": 0.75,
      "contraction_mode": "off",
      "contraction_period": 3,
      "contraction_phases": [
        1,
        2
      ],
      "contraction_prior": true,
      "contraction_ramp_steps": 80,
      "contraction_warmup_steps": 40,
      "dirac_drop_threshold": 0.001,
      "dirac_max_drop": 0.25,
      "dirac_tol": 0.0001,
      "disable_memory": false,
      "drift_clip": 4.0,
      "drift_decay": 0.85,
      "drift_proj_mode": "orthogonal",
      "drift_scale": 2.0,
      "gate_init_bias": [
        -1.5,
        -0.5
      ],
      "hit_deadzone": 0.25,
      "hit_full": 0.8,
      "keep_memory_clean": true,
      "penalty_weight": 0.0,
      "reconstruction_weight": 0.0,
      "reset_jump_ratio": 35.0,
      "rff_d_k": 1024,
      "rff_gamma": 0.998,
      "rff_omegas": [
        3.5,
        4.0
      ],
      "rff_update_mode": "rls",
      "rls_p_cap_mult": 10.0,
      "rls_reg": 0.01,
      "router": "gail_conditional",
      "summary_dim": 16,
      "tangent_decay": 0.99,
      "tangent_lr": 0.35,
      "tangent_max_gain": 2.0,
      "target_dim": 64,
      "train_copy_drop_prob": 0.2,
      "unbias_clamp": 1.0,
      "value_center": 0.5
    },
    "write_lr": 0.35
  },
  "recipe_overrides": {
    "input_noise_anneal_end": 1.0,
    "input_noise_std": 1e-06,
    "prior_update": "learned"
  },
  "recipe_preset": "unified_v22"
}
```

Current `cuda`, seed 0: **INCOMPLETE**, 0/10 required passes (0 measured), 0/11 stretch passes (1 measured); qualified tier 0.

Receipt identity: candidate_fingerprint `31ecf606aa9ed379a576c193919b47e704ff190327fe35892c079fbe7e3eee8e`; engine_source_sha256 `1139d52f43afce35583a35864c282633e772e3858b2775d00b9c6f755081ac8f`. Each receipt also binds its task and adapter source.

<a id="online-causal-contraction-v22-rls-memory-required"></a>
### Required evidence

<a id="online-causal-contraction-v22-rls-memory-tier-1-required"></a>
#### Tier 1 required

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_img_round_robin_bars4`](../technique-inventory.md#seq_img_round_robin_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_dwell_bars4`](../technique-inventory.md#seq_img_dwell_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_translating_bar_next`](../technique-inventory.md#seq_img_translating_bar_next) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_fork_rollout`](../technique-inventory.md#seq_img_fork_rollout) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_variable_dwell_bars4`](../technique-inventory.md#seq_img_variable_dwell_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_rare_mode_bars4`](../technique-inventory.md#seq_img_rare_mode_bars4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_delayed_cue`](../technique-inventory.md#seq_img_delayed_cue) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_persistent_fork`](../technique-inventory.md#seq_img_persistent_fork) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_circle_orbit`](../technique-inventory.md#seq_img_circle_orbit) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_img_square_circle_cycle`](../technique-inventory.md#seq_img_square_circle_cycle) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-rls-memory-stretch"></a>
### Stretch evidence

<a id="online-causal-contraction-v22-rls-memory-tier-1-stretch"></a>
#### Tier 1 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_dense4`](../technique-inventory.md#seq_minimal_dense4) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_tokens4`](../technique-inventory.md#seq_minimal_tokens4) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-rls-memory-tier-2-stretch"></a>
#### Tier 2 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_kernel2x2`](../technique-inventory.md#seq_minimal_kernel2x2) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_minimal_addition2bit`](../technique-inventory.md#seq_minimal_addition2bit) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_reach`](../technique-inventory.md#seq_robotics_fetch_reach) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_push`](../technique-inventory.md#seq_robotics_fetch_push) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_slide`](../technique-inventory.md#seq_robotics_fetch_slide) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_fetch_pick_and_place`](../technique-inventory.md#seq_robotics_fetch_pick_and_place) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_robotics_hand_reach`](../technique-inventory.md#seq_robotics_hand_reach) | **NOT_RUN** | — | no receipt | — | — |

<a id="online-causal-contraction-v22-rls-memory-tier-3-stretch"></a>
#### Tier 3 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_velocity_extrapolation`](../technique-inventory.md#seq_minimal_velocity_extrapolation) | **NOT_RUN** | — | no receipt | — | — |
| [`seq_rollout_planar_body_closed_loop`](../technique-inventory.md#seq_rollout_planar_body_closed_loop) | **FAIL** | 1/5 | `rollout_position_rmse_m=0.012349`; `horizon_relative_mse=0.029244`; `contact_consistency=0.83527`; `finite_fraction=1`; failed terminal bounds: contact_consistency >= 0.85 | [receipt](../receipts/cuda/online-causal-contraction-v22-rls-memory/seq_rollout_planar_body_closed_loop.json) · [goal.gif](../gifs/online-causal-contraction-v22-rls-memory_seq_rollout_planar_body_closed_loop.gif) | 2026-12-26T05:35:19.566+00:00 |

Reproduce this exact global recipe on every task: `particlestream compare --all-tasks --candidate online-causal-contraction-v22-rls-memory --device cuda`.

<a id="refresh"></a>
## Refresh

```sh
particlestream compile --device cuda
```

This page is generated alongside the leaderboard from committed source-bound receipts and declarations; editing a generated page cannot change a verdict or earn qualification.

<a id="references"></a>
## References

- [Random Features for Large-Scale Kernel Machines](https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html). Frozen Random Fourier Feature projections providing bounded-energy zero-norm associative keys in rff_memory.py.
- [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174). Associative Delta-Rule fast-weight write law eliminating cross-talk interference in MultiScaleRFFDeltaMemory.
- [Data Parallel Algorithms](https://doi.org/10.1145/7902.7903). Exact O(log T) Hillis-Steele associative prefix scan powering causal_decay_reset_scan without log/exp or cumprod division.
- [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html). Closed-loop covariate-shift motivation for self-feeding rollout contraction in rollout_contraction.py.
- [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661). Pure-adversarial distribution matching formulation paired with unified_v22 without auxiliary reconstruction losses.
