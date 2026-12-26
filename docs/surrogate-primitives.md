# Surrogate Primitives for Pure Zero-Norm Generators

Domain-agnostic PyTorch primitives for running low-data, high-dimensional surrogate-guided optimization with pure zero-norm ParticleGAN (`unified_v22`) generators and critics without violating zero-norm, unbounded-head, or FP64 forward-mode AD (`fwAD`) invariants.

These primitives generalize the fixes validated on a 931-dimensional (559 raw tunable / 372 frozen, mixed log/linear, 16+ one-sided bound-anchored) real-time-strategy balance campaign into three standalone modules under `particlestream/`:

| Primitive | Module | Responsibility |
| --- | --- | --- |
| **1. Trust-Region Inner Ascent & Step Gate** | `particlestream/surrogate_trust_region.py` | Sum-reduced soft trust-region tether, replay-confidence step budget, eval-boundary hard projection, and step-norm-gated zero-norm generator updates |
| **2. Mask-Aware Delta-Centering Input Adapter** | `particlestream/surrogate_input_adapter.py` | Asymmetric piecewise log/linear delta-centering around baseline, frozen/degenerate masking, one-sided zero-bound alignment, and optional unit-slope `asinh` compression |
| **3. Dual-Anchor Shells, Oscillation Damping & Epistemic Shrinkage** | `particlestream/surrogate_proposals.py` | Dual-anchor fine-zoom particle shells, cross-target oscillation damping, collapse guard, and smooth replay-density / epistemic-uncertainty radius shrinkage |

---

## 1. The Three Downstream Failure Modes

Running a normless generator $G(z)$ with an unbounded `nn.Linear` output head inside a low-data (< 100 evaluations), high-dimensional ($K \approx 931$) surrogate loop exposed three coupled failure modes:

1. **Normless Generator Compounding & $1/K$ Penalty Dilution**:
   Under `Adam(lr=1e-3, betas=(0.0, 0.99))` for 8 unclipped inner steps on 4 replay samples, `beta1 = 0` made Adam take synchronous sign-like updates across every normless layer even as surrogate gradient norms shrank $25\times$, causing $\|\theta\|_2$ to jump $44\times$ in a single round. Simultaneously, averaging out-of-bounds (OOB) penalties across all $K = 931$ dimensions diluted per-coordinate restoring force by $1/931$, while trusting a 4-sample surrogate at full weight $1.0$ amplified surrogate hallucination.
2. **Constant Baseline Energy Dominance & One-Sided Phantom Gradients**:
   Feeding physical parameters through raw $0.25\,\operatorname{asinh}(x)$ produced $\|\text{base}\|_2 = 21.02$ vs $\|\Delta\|_2 = 1.15$ for $\pm 0.05$ normalized changes — **99.7% constant baseline energy** — plus 372 frozen dimensions carrying constant offsets. Furthermore, on one-sided bound-anchored coordinates ($\text{default} \le \text{low}$ or $\text{default} \ge \text{high}$), evaluation decoding clamps invalid half-space deltas back to $\text{default}$, so unaligned inner ascent sent phantom invalid-sign coordinates to the surrogate.
3. **Endgame Cross-Target Ping-Pong & Stagnation-Induced Anchor Collapse**:
   With < 100 evaluations in 559 tunable dimensions, uniform stagnation radius expansion coupled with surrogate over-optimism induced $0.0 \leftrightarrow 1.0$ ping-pong oscillation across target $0.50$ and dragged the search anchor onto collapsed states.

---

## 2. Pure Zero-Norm & `fwAD` Architectural Contract

All three modules follow ParticleStream's strict architectural boundary so they compose cleanly with `particlegan==0.20.1` (`unified_v22`) and `UnifiedV22CriticPenalty`:

| Layer | Boundary | Required Invariants |
| --- | --- | --- |
| Generator `G(z)` / Surrogate / Critic | Differentiable (`forward`) | 0 norm layers (`LayerNorm`, `RMSNorm`, `BatchNorm*`, `GroupNorm`, `InstanceNorm*`, `F.normalize`), 0 SwiGLU (`SiLU`/`silu` gates), 0 `softmax`/`log_softmax`, 0 `nn.Tanh`/`nn.Sigmoid` modules, 0 auxiliary losses (`mse_loss`, `l1_loss`, `cross_entropy`, `kl_div`, `bce*`), unbounded `nn.Linear` output head, `_fwad_path_is_attn_free = True` (`_critic_needs_fwad_attn_mode(m) is False`), `< 1e-10` FP64 `fwAD` vs `revAD` JVP parity |
| Differentiable Adapters & Soft Tethers (`SoftTrustRegionLoss`, `MaskedDeltaParamAdapter`, `ReplayDensityTrustShrinker`) | Differentiable (loss / surrogate input ONLY — NEVER inside `G.forward()`) | 0 trainable params, 0 norm layers, 0 mutable buffers, smooth $\sqrt{\|\delta\|^2 + \varepsilon}$ radials, `< 1e-10` FP64 `fwAD` vs `revAD` JVP parity on CPU and CUDA (including exact `delta == 0` and exact `theta == 0` on one-sided bounds) |
| Proposal / Eval / Step Boundaries (`project_trust_region_eval`, `decode_eval`, `TrustRegionGeneratorStep`, `DualAnchorShellScheduler`) | Non-differentiable (`@torch.no_grad()`) | Never mutates `G.forward()` graph; bit-exact `0.0` delta / exact `default` on frozen dims; explicit `torch.Generator` RNG isolation; deterministic `state_dict()` / `load_state_dict()` |
| Package top-level (`particlestream`, `particlestream.recipes`) | Torch-free config layer | Zero `torch` or `particlegan` imports on top-level import (lazy export via `_LAZY_EXPORTS` in `particlestream/__init__.py`) |

---

## 3. Primitive 1: Trust-Region & Replay-Confidence-Scaled Inner Ascent

**Module**: `particlestream/surrogate_trust_region.py`

### Key APIs
All symbols are available both from `particlestream.surrogate_trust_region` and lazily from top-level `particlestream`:
- `TrustRegionConfig`, `ReplayConfidenceSchedule`, `TrustRegionStepStats`
- `compute_replay_confidence(replay_size, *, min_conf=0.35, full_replay_size=16.0) -> float`
- `compute_inner_grad_steps(replay_size, max_inner_steps, *, min_inner_steps=2, oscillation_flips=0) -> int`
- `default_trust_region_l2(n_tunable, max_step_linf=0.16, *, min_l2=0.85, max_l2=2.25, coeff=0.42) -> float`
- `project_trust_region_eval(theta_raw, theta_anchor, *, tunable_mask=None, max_step_linf=0.16, max_step_l2=None, max_global_linf=0.85, eps=1e-8) -> Tensor`
- `project_parameter_trust_region(params, snapshot, max_param_step_norm, *, eps=1e-8) -> tuple[float, float, float]`
- `SoftTrustRegionLoss` & `soft_trust_region_loss(...) -> tuple[Tensor, dict[str, Tensor]]`
- `TrustRegionGeneratorStep`, `step_norm_gated_update`, `make_surrogate_generator_optimizer`

### Reference Formulas

**Dimension-scaled default $L_2$ radius**:

$$
r_{L_2}(N_{\text{tun}}) = \min\!\Bigl(2.25,\ \max\!\bigl(0.85,\ 0.42\,r_{\infty}\sqrt{N_{\text{tun}}}\bigr)\Bigr)
$$

**Replay-confidence schedule** (down-weights early surrogate ascent and halves steps during oscillation):

$$
c_{\text{replay}} = \min\!\Bigl(1.0,\ \max\!\bigl(0.35,\ \frac{N_{\text{replay}}}{16}\bigr)\Bigr), \qquad
n_{\text{inner}} = \max\!\bigl(1,\ \min(n_{\max},\ \max(2,\ \lfloor N_{\text{replay}} / 2 \rfloor))\bigr)
$$

When `oscillation_flips >= 1`, $n_{\text{inner}} \leftarrow \max(2,\ \lfloor n_{\text{inner}} / 2 \rfloor)$.

**Sum-reduced differentiable soft trust-region loss** (strictly in the loss, never clamping inside `G.forward()`):

With $\delta = (\theta_{\text{pred}} - \theta_{\text{anchor}}) \odot m_{\text{tun}}$ and smooth norm $\|\delta\|_{2,\varepsilon} = \sqrt{\sum_j \delta_j^2 + \varepsilon}$ ($\varepsilon = 10^{-8}$, keeping `fwAD` and `revAD` finite at $\delta = 0$):

$$
\begin{aligned}
\mathcal{L}_{\infty} &= \mathbb{E}_b\!\left[\sum_{j=1}^{K} \operatorname{ReLU}(|\delta_{b,j}| - r_{\infty})^2\right]
\quad\text{(sum over $K$, NOT mean, preventing $1/K$ dilution)}\\
\mathcal{L}_{L_2} &= \mathbb{E}_b\!\left[\operatorname{ReLU}(\|\delta_b\|_{2,\varepsilon} - r_{L_2})^2\right], \qquad
\mathcal{L}_{\text{anchor}} = \mathbb{E}_b\!\left[\frac{\sum_j \delta_{b,j}^2}{\max(r_{L_2}^2, 10^{-4})}\right] \\
\mathcal{L}_{\text{box}} &= \mathbb{E}_b\!\left[\sum_{j=1}^{K} \operatorname{ReLU}(|\theta_{b,j}| - r_{\text{global}})^2\right], \qquad
\mathcal{L}_{\text{non-tun}} = \mathbb{E}_{b,j}\!\left[\bigl(\theta_{b,j}(1 - m_{\text{tun},j})\bigr)^2\right] \\
\mathcal{L}_{\text{div}} &= \mathbf{1}_{B \ge 2}\,\frac{\sum_j m_{\text{tun},j}\,\operatorname{ReLU}\!\bigl(\min(0.05, 0.40\,r_{\infty}) - \sigma_j\bigr)^2}{\max(1, N_{\text{tun}})} \\
\mathcal{L}_{\text{prior}} &= 0.02\,\bigl(\mathbb{E}[z^2] - 1\bigr)^2 + 0.01\,\mathbb{E}_d\!\bigl[\mathbb{E}_b[z_{b,d}]^2\bigr] \\
\mathcal{L}_{\text{total}} &= c_{\text{replay}}\,\mathcal{L}_{\text{surrogate}} + w_{\text{tr}}\bigl(\mathcal{L}_{\infty} + 0.5\,\mathcal{L}_{L_2} + 0.08\,\mathcal{L}_{\text{anchor}}\bigr) + w_{\text{box}}\,\mathcal{L}_{\text{box}} + w_{\text{div}}\,\mathcal{L}_{\text{div}} + 0.05\,\mathcal{L}_{\text{non-tun}} + \mathcal{L}_{\text{prior}}
\end{aligned}
$$

Reference defaults: $w_{\text{tr}} = 6.0$, $w_{\text{box}} = 4.0$, $w_{\text{div}} = 0.10$, $r_{\infty} = 0.16$, $r_{\text{global}} = 0.85$.

**Optimizer hygiene & step-norm gate**:
Use `Adam(lr=1.75e-4, betas=(0.5, 0.99))` (via `make_surrogate_generator_optimizer`) with `clip_grad_norm_(params, 1.0)`. `TrustRegionGeneratorStep` snapshots pre-step parameters and an optional probe `theta_0 = G(z_probe)` under `@torch.no_grad()`, rolls back non-finite losses/gradients, steps the optimizer, optionally caps post-step parameter step norm at `max_param_step_norm` (via `project_parameter_trust_region`), and smoothly interpolates parameters back toward the pre-step snapshot via bisection if post-step probe displacement exceeds `step_gate_mult * (r_inf, r_l2)`.

**Eval-boundary hard projection** (`project_trust_region_eval`, `@torch.no_grad()`):
Applies mask-zeroing -> elementwise $L_\infty$ clamp -> rowwise $L_2$ ball projection -> global box clamp `[-max_global_linf, +max_global_linf]` -> frozen-dim re-zeroing strictly outside `G.forward()`.

---

## 4. Primitive 2: Mask-Aware Delta-Centering & One-Sided Bound-Aligned Input Adapter

**Module**: `particlestream/surrogate_input_adapter.py`

### Key APIs
All symbols are available both from `particlestream.surrogate_input_adapter` and lazily from top-level `particlestream`:
- `MaskedDeltaAdapterConfig(output_scale=4.0, asinh_compression=False, soft_bound="tanh", eps=1e-8, clamp_decode=True)`
- `align_onesided_bounds(u, *, lower_anchored_mask=None, upper_anchored_mask=None) -> Tensor`
- `center_masked_deltas(x, default, low, high, *, is_log=None, tunable_mask=None, output_scale=4.0, asinh_compression=False, eps=1e-8) -> Tensor`
- `MaskedDeltaParamAdapter(default, low, high, *, tunable_mask=None, is_log=None, config=None)` (`nn.Module`, `_fwad_path_is_attn_free = True`, 0 trainable params, frozen buffers only):
  - `.encode_physical(x)`
  - `.encode_unbounded(theta)` / `.forward(theta)`
  - `.decode_eval(theta, *, apply_soft_bound=False)` (`@torch.no_grad()`)
  - `.baseline_energy_ratio(x_baseline, x_perturbed)` (`@torch.no_grad()`)

### Geometry, Effective Masks & Degenerate-Dim Safety

Given 1D parameter vectors `default`, `low`, `high` of length $K$ and optional boolean masks `tunable_mask`, `is_log`:

$$
\begin{aligned}
m_{\text{valid},j} &= (\text{high}_j > \text{low}_j) \land \operatorname{isfinite}(\text{default}_j) \land \operatorname{isfinite}(\text{low}_j) \land \operatorname{isfinite}(\text{high}_j) \\
m_{\text{eff},j} &= m_{\text{tun},j} \land m_{\text{valid},j} \\
m_{\text{log},j} &= \text{is\_log}_j \land (\text{low}_j > 0) \land (\text{high}_j > \text{low}_j) \land (\text{default}_j > 0) \land \operatorname{isfinite}(\dots) \\
m_{\text{lo},j} &= m_{\text{eff},j} \land (\text{default}_j \le \text{low}_j), \qquad
m_{\text{hi},j} = m_{\text{eff},j} \land (\text{default}_j \ge \text{high}_j)
\end{aligned}
$$

Degenerate dimensions ($\text{high}_j \le \text{low}_j$ or non-finite bounds/defaults) are **auto-frozen** in $m_{\text{eff}}$ so $\varepsilon = 10^{-8}$ span clamping can never produce $10^8$ blow-ups, while `decode_eval` always restores bit-exact `default` on frozen dimensions.

### Asymmetric Piecewise Delta-Centering & Unit-Slope `asinh` Compression

Let $v_j(x) = \log(\max(x_j, \varepsilon))$ if $m_{\text{log},j}$ else $x_j$, with $v_{\text{df},j} = v_j(\operatorname{clamp}(\text{default}_j, \text{low}_j, \text{high}_j))$, $s_j^+ = \max(v_{\text{hi},j} - v_{\text{df},j}, \varepsilon)$, and $s_j^- = \max(v_{\text{df},j} - v_{\text{lo},j}, \varepsilon)$:

$$
u_j(x) =
\begin{cases}
\dfrac{v_j(x) - v_{\text{df},j}}{s_j^+}, & v_j(x) \ge v_{\text{df},j}\ \text{(and } v_j > v_{\text{df}} \text{ when } m_{\text{hi},j}\text{)} \\[8pt]
\dfrac{v_j(x) - v_{\text{df},j}}{s_j^-}, & \text{otherwise}
\end{cases}
$$

After one-sided alignment and frozen-dim masking ($u_{\text{masked}} = m_{\text{eff}} \odot u$):

- **`asinh_compression=True`**:

$$
y = \frac{\operatorname{asinh}(g \cdot u_{\text{masked}})}{g}, \qquad g = \text{output\_scale} = 4.0
$$

  This maps baseline $0 \mapsto 0$ exactly, has **exact unit Jacobian at baseline**:

  $$
  \left.\frac{\partial y}{\partial u}\right|_{u=0} = \left.\frac{1}{\sqrt{1 + (g u)^2}}\right|_{u=0} = 1.0
  $$

  so small $\pm 0.05$ deltas suffer zero attenuation while large tails compress smoothly as $O(\log)$ ($y(\pm 1) = \pm 0.5237$ for $g = 4.0$).
- **`asinh_compression=False` (default)**:

$$
y = g \cdot u_{\text{masked}}
$$

  Designed to feed an external surrogate trunk that applies $\operatorname{asinh}(y) / g$ internally (recovering the exact same unit-slope composition $\operatorname{asinh}(4.0\,u) / 4.0$).

### One-Sided Zero-Bound Alignment & Exact `fwAD` Subgradient at `u = 0`

PyTorch's `clamp_min(0.0)` and `F.relu` assign subgradient $0.0$ at exact $u = 0.0$, which can stall a deterministic $\theta = 0$ initialization on lower- or upper-anchored dimensions. `align_onesided_bounds` instead uses explicit `torch.where` guards:

- On $m_{\text{lo}}$ ($\text{default} \le \text{low}$): `torch.where(u >= 0.0, u, 0.0)` $\implies$ valid half-space $u \ge 0$, exact $u = 0$ keeps **unit subgradient $1.0$**.
- On $m_{\text{hi}}$ ($\text{default} \ge \text{high}$): `torch.where(u <= 0.0, u, 0.0)` $\implies$ valid half-space $u \le 0$, exact $u = 0$ keeps **unit subgradient $1.0$**.

Because `torch.where` routes both primal and dual tangents using the primal predicate, FP64 `fwAD` and `revAD` match with **exact `0.0` discrepancy** for both `+1` and `-1` tangents at `u == 0.0` as well as interior points.

### Domain Alignment: `encode_unbounded` vs `decode_eval`

- Inside surrogate inner ascent, `encode_unbounded(theta)` applies functional `torch.tanh(theta)` (when `soft_bound="tanh"`) strictly **inside the adapter**, leaving `G.forward()` an unbounded linear head.
- At evaluation time after trust-region projection (where $|\theta_j| \le 0.16$ so $|\theta - \tanh(\theta)| < 0.0014$), call `decode_eval(theta, apply_soft_bound=False)`.
- For exact round-trip parity with `encode_unbounded(theta)` across arbitrary unbounded $\theta$, pass `decode_eval(theta, apply_soft_bound=True)`:

  $$
  \max_j \bigl|\operatorname{encode\_unbounded}(\theta)_j - \operatorname{encode\_physical}(\operatorname{decode\_eval}(\theta, \text{apply\_soft\_bound=True}))_j\bigr| < 2\times 10^{-6}\ \text{(FP32)},\ < 10^{-12}\ \text{(FP64)}
  $$

---

## 5. Primitive 3: Dual-Anchor Multi-Scale Shells, Oscillation Damping & Replay-Density Shrinkage

**Module**: `particlestream/surrogate_proposals.py`

### Key APIs
All symbols are available both from `particlestream.surrogate_proposals` and lazily from top-level `particlestream` (reusing `default_trust_region_l2` and `project_trust_region_eval` from `particlestream.surrogate_trust_region`):
- `DualAnchorShellConfig`, `BestAnchorState`, `SearchAnchorState`, `ShellSchedule`, `ProposalBatch`
- `num_fine_shells(num_proposals) -> int`, `shell_multipliers(num_proposals) -> tuple[float, ...]`
- `count_cross_target_flips(signals, *, target=0.50, deadband=0.15, window=6) -> int`
- `compute_stagnation_radius_scale(stagnation_rounds, *, oscillation_flips=0, best_score=0.0, high_elite_score=0.65) -> float`
- `CrossTargetOscillationDamper` (checkpointable via `state_dict()` / `load_state_dict()`)
- `ReplayDensityTrustShrinker` (`nn.Module`, `_fwad_path_is_attn_free = True`, 0 trainable params, 0 norms, 0 softmax) & `compute_epistemic_shrinkage(...) -> Tensor`
- `DualAnchorShellScheduler` (checkpointable controller with explicit `torch.Generator` isolation)

### Dual-Anchor Fine-Zoom Shells & Stratified Per-Shell Selection

Given $M$ evaluation proposals per round, leading fine shells anchor on `best_anchor` while outer exploratory shells anchor on `search_anchor` (falling back to `best_anchor` until set):

| Proposals $M$ | Fine Shells $n_{\text{fine}}$ | Shell Radius Multipliers |
| --- | --- | --- |
| `1` | `0` | `(1.00,)` |
| `2` | `1` | `(0.30, 1.00)` |
| `3` | `1` | `(0.28, 0.85, 1.25)` |
| `4` | `2` | `(0.18, 0.42, 0.85, 1.25)` |
| `>= 5` | `2` | `(0.18, 0.42, *linspace(0.85, 1.25, M - 2))` |

**Fine-zoom asymmetry**:
Let $r_{\infty,\text{eff}} = \min(r_{\infty,\text{cap}}, r_{\infty,\text{base}} \cdot s_{\text{stag}})$ and $r_{\infty,\text{zoom}} = \min(r_{\infty,\text{eff}}, r_{\infty,\text{base}})$ (with matching $r_{L_2,\text{eff}}$ and $r_{L_2,\text{zoom}}$): fine shells damp during oscillation or high-elite endgame and **never expand above nominal $r_{\infty,\text{base}}$**. Per-shell reference bounds then multiply by each shell's replay-density / epistemic shrinkage scale $s_{\text{epistemic},m}$: $r_{\infty,\text{ref},m} = (r_{\infty,\text{zoom}}\text{ if fine else }r_{\infty,\text{eff}}) \cdot s_{\text{epistemic},m}$, and shell bounds scale by the shell multiplier $\mu_m$: $r_{\infty,\text{shell},m} = r_{\infty,\text{ref},m} \cdot \mu_m$.

**Stratified proposal pool** (`M * per_shell`, default `per_shell=8`):
Raw generator proposals are projected into each shell's reference ball, scaled by the shell multiplier, perturbed with annealed per-slot noise ($\sigma_t = \max(0.015,\ \sigma_0 / (1 + 0.03\,t))$ with slot scales `[0.0..0.90]` on shell 0 preserving 1 exact zero-noise surgical candidate, `[0.25..1.00]` on other fine shells, `[0.45..1.15]` on mid outer shells, and `[0.90..1.30]` on the outermost shell), re-projected to `(cand_linf, cand_l2, max_global_linf)`, and masked to exact `0.0` on frozen dims. Each shell selects its own candidate independently via penalized `argmax`:

$$
\text{rank}(c) = \hat{s}(c) - \lambda_{\text{dist}}\frac{\|\theta_c - \theta_{\text{anchor}}\|_2}{r_{L_2,\text{pool}}} - \lambda_{\text{unc}}\,\sigma_{\text{epistemic}}(c)
$$

On `round_idx == 0` (when $M \ge 2$ and `pin_round0_baseline=True`), candidate 0 is pinned to baseline $\theta = 0$.

### Cross-Target Oscillation Damping & Collapse Guard

- **Oscillation flip count**: Over the trailing `window=6` signals, map $s < \text{target} - 0.15 \mapsto -1$ and $s > \text{target} + 0.15 \mapsto +1$ (ignoring interior values) and count consecutive sign flips.
- **Damping vs. calm stagnation expansion**:
  - *Damping regime* (`flips >= 1` OR `best_score >= 0.65`): takes `min` of active damping scales in `[0.65, 0.85]` (`0.65` for `flips >= 2`; `0.80` / `0.72` for `flips == 1`; `0.85 / 0.75 / 0.65` for high-elite stagnation).
  - *Calm low-score stagnation expansion*: `1.0` ($s < 2$), `1.35` ($s = 2$), `1.75` ($s = 3$), $\min(2.05,\ 1.75 + 0.15(s - 3))$ ($s \ge 4$).
- **Collapse guard**: Once any valid candidate lands in-band ($|s - \text{target}| \le 0.10$), `has_in_band_elite` latches; candidates with $|s - \text{target}| > 0.25$ are blocked from updating `search_anchor`, and any previously collapsed `search_anchor` is replaced immediately when an in-band candidate arrives.

### Smooth Replay-Density & Epistemic-Uncertainty Shrinkage

`ReplayDensityTrustShrinker` / `compute_epistemic_shrinkage` shrinks the trust-region radius smoothly into $[s_{\min}, 1.0]$ based on local replay support distance (masked squared Euclidean distances with smooth $\sqrt{d^2 + \varepsilon}$, zero `softmax`, zero `F.normalize`), surrogate epistemic standard deviation, and optimism gap:

$$
s_{\text{epistemic}} = s_{\min} + (1 - s_{\min}) \cdot f_{\text{density}}(q, \mathcal{R}) \cdot \frac{1}{1 + w_u \max(\sigma_e, 0) + w_o \operatorname{ReLU}(g_{\text{opt}})}
$$

Because every operation is smooth without hard zero-gradient cliffs, `ReplayDensityTrustShrinker` maintains `< 1e-10` FP64 `fwAD` vs `revAD` JVP parity even when composed inside differentiable inner-loop objectives.

---

## 6. End-to-End Composition Example

```python
import torch
from torch import nn

from particlestream import (
    DualAnchorShellConfig,
    DualAnchorShellScheduler,
    MaskedDeltaAdapterConfig,
    MaskedDeltaParamAdapter,
    ReplayConfidenceSchedule,
    SoftTrustRegionLoss,
    TrustRegionConfig,
    TrustRegionGeneratorStep,
    compute_inner_grad_steps,
    compute_replay_confidence,
    default_trust_region_l2,
    make_surrogate_generator_optimizer,
)

# 1. Pure zero-norm generator with unbounded nn.Linear head (NEVER clamp/tanh inside G.forward)
K, z_dim = 931, 32
G = nn.Sequential(nn.Linear(z_dim, 256), nn.GELU(), nn.Linear(256, K))

# 2. Mask-aware delta-centering input adapter (0 trainable params, 0 norms)
adapter = MaskedDeltaParamAdapter(
    default,
    low,
    high,
    tunable_mask=tunable_mask,
    is_log=is_log,
    config=MaskedDeltaAdapterConfig(output_scale=4.0, asinh_compression=True),
)
eff_mask = adapter.effective_mask

# 3. Trust-region inner ascent & step-norm gate
tr_cfg = TrustRegionConfig(max_step_linf=0.16, max_global_linf=0.85)
tr_sched = ReplayConfidenceSchedule(max_inner_steps=8)
tr_loss_fn = SoftTrustRegionLoss(tr_cfg)
opt_g = make_surrogate_generator_optimizer(G.parameters(), config=tr_cfg)
stepper = TrustRegionGeneratorStep(config=tr_cfg, schedule=tr_sched)

# 4. Dual-anchor shell scheduler with deterministic RNG
scheduler = DualAnchorShellScheduler(
    dim=K,
    tunable_mask=eff_mask,
    config=DualAnchorShellConfig(base_step_linf=0.16, max_global_linf=0.85),
)
rng = torch.Generator().manual_seed(0)

# --- Inside one optimization round ---
replay_size = len(replay_thetas)
surrogate_conf = compute_replay_confidence(replay_size)
n_inner = compute_inner_grad_steps(
    replay_size,
    max_inner_steps=8,
    oscillation_flips=scheduler.oscillation_flips,
)
step_l2 = default_trust_region_l2(adapter.num_tunable, tr_cfg.max_step_linf)
anchor = scheduler.best_anchor.theta
z_probe = torch.randn((8, z_dim), generator=rng)

for _ in range(n_inner):
    z = torch.randn((16, z_dim), generator=rng)
    theta_pred = G(z)
    surrogate_in = adapter.encode_unbounded(theta_pred)
    inner_loss = -surrogate(surrogate_in).mean()
    total_loss, _ = tr_loss_fn(
        theta_pred,
        anchor,
        z=z,
        tunable_mask=eff_mask,
        max_step_linf=tr_cfg.max_step_linf,
        max_step_l2=step_l2,
        surrogate_loss=inner_loss,
        surrogate_conf=surrogate_conf,
    )
    stepper.step(
        G,
        opt_g,
        loss=total_loss,
        z_probe=z_probe,
        theta_anchor=anchor,
        tunable_mask=eff_mask,
        max_step_linf=tr_cfg.max_step_linf,
        max_step_l2=step_l2,
    )

# Dual-anchor proposal pool -> per-shell screening -> eval-only physical decode
num_proposals = 4
with torch.no_grad():
    raw_pool = G(torch.randn((scheduler.pool_size(num_proposals), z_dim), generator=rng))
pool = scheduler.build_proposal_pool(
    raw_pool,
    num_proposals,
    generator=rng,
    replay_thetas=replay_thetas,
)
with torch.no_grad():
    pred_scores = surrogate(adapter.encode_unbounded(pool.candidates))
selected_thetas, _ = scheduler.select_per_shell(pool, pred_scores)
physical_candidates = adapter.decode_eval(selected_thetas, apply_soft_bound=False)
# After evaluating physical_candidates -> (eval_scores, eval_signals):
# scheduler.observe_batch(selected_thetas, eval_scores, signals=eval_signals)
```

---

## 7. Verification Commands

Run unit and integration tests from the repository root (prefix with `PYTHONPATH="$PWD"` when invoking a shared editable virtual environment):

```bash
PYTHONPATH="$PWD" pytest -q \
  tests/test_surrogate_trust_region.py \
  tests/test_surrogate_input_adapter.py \
  tests/test_surrogate_proposals.py \
  tests/test_surrogate_primitives_integration.py
```

Key checks covered by the test suite:
- 931-dim synthetic geometry with frozen, degenerate, log/linear, and one-sided bound-anchored dims (`0.0` centered baseline energy vs `> 98%` raw `asinh` energy).
- `< 2e-6` (FP32) and `< 1e-12` (FP64) round-trip parity between `encode_unbounded(theta)` and `encode_physical(decode_eval(theta, apply_soft_bound=True))`.
- Exact unit Jacobian `1.0` at `u = 0` for `asinh_compression=True`.
- `< 1e-10` FP64 `fwAD` vs `revAD` JVP parity across all differentiable paths on CPU and CUDA (including exact `delta == 0` and exact `theta == 0` with both `+1` and `-1` tangents).
- Zero-norm compounding regression (bounded `||theta||_2` vs unbounded naive `Adam(lr=1e-3, betas=(0.0, 0.99))`), anti-ping-pong endgame convergence, collapse guard latching, and static AST + runtime zero-norm / `_critic_needs_fwad_attn_mode(...) is False` audits.
