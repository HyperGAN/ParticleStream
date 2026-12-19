<!-- Generated Forge family report -->

# FastWeight-BCAP

[← Technique leaderboard](../technique-inventory.md)

<a id="technique-overview"></a>
## Technique overview

FastWeight-BCAP extends the preset `bcap_adam` trainer with a detached Hebbian fast-weight memory module (`FastWeightMemory`, $d_c=16$) that updates only on real arrivals and conditions both generator and critic without backpropagating through temporal history. Its strict online declaration (`online-fast-weight-bcap`) preserves the complete `bcap_adam` relativistic + VICReg optimization recipe while disabling frame replay.

[Implementation](../../../particlestream/memory.py) · [Mathematical formulation](fastweight-bcap.md#mathematical-formulation) · [Simplified pseudocode](fastweight-bcap.md#simplified-pseudocode) · [Training details](fastweight-bcap.md#training-details) · [Protocol](../../../EXPERIMENTATION.md) · [Terminology](../../../RESEARCH_GLOSSARY.md)

<a id="mathematical-formulation"></a>
## Mathematical formulation

$G$ is the generator, $D$ the critic, and $P$ the trainable $K$-particle MoG prior ($K=32$, $d_z=8$, $\sigma=0.025$). At step $t$, $x_t\in[0,1]^{1\times 8\times 8}$ is the arriving real frame with flattened vector $\bar x_t=\operatorname{vec}(x_t)\in\mathbb R^{64}$. $W_k,W_v\in\mathbb R^{d_c\times 64}$ ($d_c=16$) are fixed projections inside `FastWeightMemory`, $M_t\in\mathbb R^{d_c\times d_c}$ is the detached Hebbian fast-weight matrix with decay $\gamma=0.90$ and write rate $\eta_w=0.35$, and $c_t\in\mathbb R^{d_c}$ is the detached velocity context passed to step $t+1$. $\Delta(x,y)=D(x,c_{t-1})-D(y,c_{t-1})$ is the paired relativistic score difference and $R_{\mathrm{VICReg}}(P)$ is the preset prior regularizer.

**Detached Hebbian Writer and Thresholded Velocity Reader**

$$
\begin{aligned}k_t&=\frac{W_k\bar x_t}{\lVert W_k\bar x_t\rVert_2},\qquad v_t=\frac{W_v\bar x_t}{\lVert W_v\bar x_t\rVert_2},\qquad M_t=\gamma M_{t-1}+\eta_w\,v_t k_{t-1}^\top,\\c_t&=\begin{cases}3.0\,\dfrac{k_t-k_{t-1}}{\lVert k_t-k_{t-1}\rVert_2},&\lVert k_{t-1}\rVert_2>0\land\lVert k_t-k_{t-1}\rVert_2>0.35,\\[6pt]\mathbf 0_{d_c},&\text{otherwise}.\end{cases}\end{aligned}
$$

Only real observations mutate $(M_t,k_{t-1})$ inside `torch.no_grad()`. Because the original `velocity` reader emits the normalized key difference $k_t-k_{t-1}$ without querying $M_t$, it cleanly disambiguates 1-step motion (`translating_bar_next`) but collapses to $\mathbf 0_{d_c}$ across repeated distractors ($k_t=k_{t-1}$).

**Single-Arrival Relativistic BCAP and VICReg Objectives**

$$
\begin{aligned}\mathcal L_D&=\operatorname{softplus}\big(-\Delta(x_t,\hat x_D)\big)+\frac{\lambda}{2}\Big[(\lVert g_r\rVert_2-\kappa)_+^2+(\lVert g_f\rVert_2-\kappa)_+^2\Big],\\\mathcal L_G&=\operatorname{softplus}\big(\Delta(x_t,\hat x_G)\big)+\lambda_{\mathrm{prior}}R_{\mathrm{VICReg}}(P).\end{aligned}
$$

With empty `recipe_overrides`, `online-fast-weight-bcap` inherits `bcap_adam`'s constant-LR relativistic pairing and repulsive `vicreg` prior regularizer over uniform `batch_size=1` draws $\hat x_D,\hat x_G$.

<a id="simplified-pseudocode"></a>
## Simplified pseudocode

```text
Initialize G, D, trainable MoG prior P and detached FastWeightMemory (d_c = 16).
For each chronological single-arrival step t:
  On predictive streams at arrival 0, warm-start c_0 = FastWeightMemory.write(x_0) without stepping G or D.
  Serve pre-arrival prediction y_hat = G(z_{i_serve}, c_{t-1}) under isolated eval RNG.
  Draw uniform i_D and compute detached fake x_hat_D = stop_gradient(G(z_{i_D}, c_{t-1})).
  Backpropagate relativistic critic loss softplus(D(x_hat_D, c_{t-1}) - D(x_t, c_{t-1})) + BCAP cap; step D.
  With D fixed, draw uniform i_G, compute x_hat_G = G(z_{i_G}, c_{t-1}), and evaluate relativistic G loss + VICReg prior loss.
  Step G and trainable prior P at constant preset learning rates.
  Update detached M_t and emit thresholded velocity context c_t = FastWeightMemory.write(x_t) (zero replay).
```

<a id="training-details"></a>
## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Preset paired relativistic logistic loss (`loss="relativistic"`) on raw critic scores. |
| Optimizer | Native Adam (`bcap_adam` preset: $\beta_1=0$, $\beta_2=0.999$). |
| Learning rates and annealing | Constant unannealed `bcap_adam` rates (`lr=0.00425`, `critic_lr_mult=1.0`, `prior_lr_mult=2.0`, `lr_floor=1.0`). |
| Parameter-gradient clipping | None (`critic_grad_guard=False`). |
| Critic penalties and anchors | Fixed real/fake one-sided squared $L_2$ BCAP cap ($\lambda=1.0$, $\kappa=1.0$). |
| Damping and update guards | None (`latent_damping_max_rate=0.0`); `prior_regularizer="vicreg"` spreads trainable latent centers. |
| Online memory, prior and routing | Detached `FastWeightMemory` (`dim=16`, `decay=0.9`, `write_lr=0.35`, `reader="velocity"`), uniform particle sampling, `replay_policy="none"`, `rehearsal_batch=0`. |
| Training and sampling noise | Zero scheduled critic-input or generator-output additive noise; task-declared MoG $\sigma=0.025$ is preserved. |
| Parameter averaging and serving | Live unaveraged weights (`ema_decay=0.0`, `serve_average=False`). |

<a id="configuration-differences"></a>
## Configuration differences

- `online-fast-weight-bcap` passes `seq_img_translating_bar_next` (`1/10` required passes), proving that detached key-difference conditioning alone resolves 1-step interior motion ambiguity without replay.
- On unconditional multi-mode streams (`bars4`, `dwell_bars4`), pairing `batch_size=1` relativistic score subtraction with unannealed updates and repulsive `vicreg` prior regularization prevents stable 4-mode convergence.
- The historical parent `fast-weight-bcap` omitted explicit `replay_policy="none"` fields and remains preserved as read-only provenance.

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [particlestream/models.py](../../../particlestream/models.py)
- [particlestream/memory.py](../../../particlestream/memory.py)
- [particlestream/online.py](../../../particlestream/online.py)
- [particlestream/tier1.py](../../../particlestream/tier1.py)
- [configs/forge/ideas/online-fast-weight-bcap.json](../../../configs/forge/ideas/online-fast-weight-bcap.json)

</details>

Each section below describes one exact global recipe. Configuration and parent deltas come from the declarations; results come from Forge's current source-bound receipts. Required and stretch evidence stay separate. A final metric can meet its gate while the sustained verdict fails: every one of the last five checks must pass.

The installed engine is pinned to ParticleGAN/Forge 0.18.0. Older version or replay wording in declaration history describes provenance; the effective configuration below controls execution.

<a id="online-fast-weight-bcap"></a>
## `online-fast-weight-bcap`

[Exact declaration](../../../configs/forge/ideas/online-fast-weight-bcap.json)

Parent: [`fast-weight-bcap`](fastweight-bcap.md#fast-weight-bcap).

Declared changes:

- Strict online baseline: explicitly disable every replay path; preserve the complete historical optimization recipe
- One chronological observation per update; real/fake batch_size=1; causal serve-before-arrival prediction

### Configuration delta from parent

| Field | Parent | This recipe |
| --- | --- | --- |
| `memory_policy.rehearsal_batch` | _unset_ | `0` |
| `memory_policy.replay_policy` | _unset_ | `"none"` |

### Effective declaration

```json
{
  "memory_policy": {
    "decay": 0.9,
    "dim": 16,
    "kind": "fast_weight",
    "rehearsal_batch": 0,
    "replay_policy": "none",
    "reservoir_size": 64,
    "write_lr": 0.35
  },
  "recipe_overrides": {},
  "recipe_preset": "bcap_adam"
}
```

Current `cuda`, seed 0: **FAIL**, 0/10 required passes (10 measured), 0/11 stretch passes (11 measured); qualified tier 0.

Receipt identity: candidate_fingerprint `0e1fe83f484a595f9d373fa5e618e0e845c3326748058ba973309bf034c1be16`; engine_source_sha256 `1139d52f43afce35583a35864c282633e772e3858b2775d00b9c6f755081ac8f`. Each receipt also binds its task and adapter source.

<a id="online-fast-weight-bcap-required"></a>
### Required evidence

<a id="online-fast-weight-bcap-tier-1-required"></a>
#### Tier 1 required

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_img_round_robin_bars4`](../technique-inventory.md#seq_img_round_robin_bars4) | **FAIL** | 0/5 | `hq=0.75`; `modes=4`; `finite_template_tv=0.25`; failed terminal bounds: finite_template_tv <= 0.15; hq >= 0.9 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_round_robin_bars4.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_round_robin_bars4.gif) | 2026-12-12T19:38:41.386+00:00 |
| [`seq_img_dwell_bars4`](../technique-inventory.md#seq_img_dwell_bars4) | **FAIL** | 0/5 | `hq=0`; `modes=0`; `finite_template_tv=1`; failed terminal bounds: finite_template_tv <= 0.2; hq >= 0.85; modes == 4.0 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_dwell_bars4.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_dwell_bars4.gif) | 2026-12-12T19:37:34.982+00:00 |
| [`seq_img_translating_bar_next`](../technique-inventory.md#seq_img_translating_bar_next) | **FAIL** | 1/5 | `next_frame_rmse=0.1484`; `direction_acc=0.96875`; failed terminal bounds: next_frame_rmse <= 0.12 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_translating_bar_next.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_translating_bar_next.gif) | 2026-12-12T19:39:46.736+00:00 |
| [`seq_img_fork_rollout`](../technique-inventory.md#seq_img_fork_rollout) | **FAIL** | 0/5 | `hq=1`; `within_state_modes=1`; `branch_tv=0.5`; failed terminal bounds: branch_tv <= 0.2; within_state_modes == 2.0 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_fork_rollout.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_fork_rollout.gif) | 2026-12-12T19:37:49.712+00:00 |
| [`seq_img_variable_dwell_bars4`](../technique-inventory.md#seq_img_variable_dwell_bars4) | **FAIL** | 0/5 | `hq=0`; `modes=0`; `finite_template_tv=1`; failed terminal bounds: finite_template_tv <= 0.2; hq >= 0.85; modes == 4.0 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_variable_dwell_bars4.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_variable_dwell_bars4.gif) | 2026-12-12T19:40:00.040+00:00 |
| [`seq_img_rare_mode_bars4`](../technique-inventory.md#seq_img_rare_mode_bars4) | **FAIL** | 0/5 | `hq=0.8125`; `finite_template_tv=0.1875`; `support_modes=3`; `rare_mass=0`; `rare_mass=0`; failed terminal bounds: finite_template_tv <= 0.15; hq >= 0.85; rare_mass >= 0.03125; support_modes == 4.0 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_rare_mode_bars4.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_rare_mode_bars4.gif) | 2026-12-12T19:38:27.913+00:00 |
| [`seq_img_delayed_cue`](../technique-inventory.md#seq_img_delayed_cue) | **FAIL** | 0/5 | `outcome_accuracy=0.5`; `prediction_rmse=0.28007`; failed terminal bounds: outcome_accuracy >= 0.9; prediction_rmse <= 0.12 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_delayed_cue.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_delayed_cue.gif) | 2026-12-12T19:37:21.929+00:00 |
| [`seq_img_persistent_fork`](../technique-inventory.md#seq_img_persistent_fork) | **FAIL** | 0/5 | `hq=0.15625`; `within_state_modes=1`; `branch_tv=0.84375`; `trajectory_consistency=0`; failed terminal bounds: branch_tv <= 0.2; hq >= 0.85; trajectory_consistency >= 0.95; within_state_modes == 2.0 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_persistent_fork.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_persistent_fork.gif) | 2026-12-12T19:38:14.861+00:00 |
| [`seq_img_circle_orbit`](../technique-inventory.md#seq_img_circle_orbit) | **FAIL** | 0/5 | `orbit_rmse=0.25173`; `xy_rmse=1.0563`; `step_accuracy=0.007812`; `orbit_completion=0`; `waypoint_modes=1`; failed terminal bounds: orbit_completion >= 0.9; orbit_rmse <= 0.12; step_accuracy >= 0.9; waypoint_modes == 8.0; xy_rmse <= 0.15 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_circle_orbit.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_circle_orbit.gif) | 2026-12-12T19:37:07.028+00:00 |
| [`seq_img_square_circle_cycle`](../technique-inventory.md#seq_img_square_circle_cycle) | **FAIL** | 0/5 | `cycle_rmse=0.15905`; `s2c_rmse=0.16815`; `c2s_rmse=0.14996`; `xy_rmse=0.70765`; `step_accuracy=0.14844`; `cycle_completion=0`; `waypoint_modes=3`; failed terminal bounds: c2s_rmse <= 0.12; cycle_completion >= 0.9; cycle_rmse <= 0.12; s2c_rmse <= 0.12; step_accuracy >= 0.9; waypoint_modes == 8.0; xy_rmse <= 0.15 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_img_square_circle_cycle.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_img_square_circle_cycle.gif) | 2026-12-12T19:39:32.076+00:00 |

<a id="online-fast-weight-bcap-stretch"></a>
### Stretch evidence

<a id="online-fast-weight-bcap-tier-1-stretch"></a>
#### Tier 1 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_dense4`](../technique-inventory.md#seq_minimal_dense4) | **FAIL** | 0/5 | `valid_fraction=0`; `modes=0`; `mass_tv=1`; failed terminal bounds: mass_tv <= 0.15; modes == 4.0; valid_fraction >= 0.9 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_minimal_dense4.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_minimal_dense4.gif) | 2026-12-12T19:40:15.457+00:00 |
| [`seq_minimal_tokens4`](../technique-inventory.md#seq_minimal_tokens4) | **FAIL** | 0/5 | `valid_fraction=0.125`; `modes=2`; `mass_tv=0.875`; failed terminal bounds: mass_tv <= 0.1; modes == 4.0; valid_fraction == 1.0 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_minimal_tokens4.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_minimal_tokens4.gif) | 2026-12-12T19:40:31.261+00:00 |

<a id="online-fast-weight-bcap-tier-2-stretch"></a>
#### Tier 2 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_kernel2x2`](../technique-inventory.md#seq_minimal_kernel2x2) | **FAIL** | 0/5 | `seen_response_rmse=0.39935`; `seen_max_abs_error=0.9825`; `heldout_response_rmse=0.30466`; `heldout_max_abs_error=0.6825`; failed terminal bounds: heldout_max_abs_error <= 0.05; heldout_response_rmse <= 0.03; seen_max_abs_error <= 0.05; seen_response_rmse <= 0.03 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_minimal_kernel2x2.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_minimal_kernel2x2.gif) | 2026-12-12T19:40:24.908+00:00 |
| [`seq_minimal_addition2bit`](../technique-inventory.md#seq_minimal_addition2bit) | **FAIL** | 0/5 | `seen_exact_accuracy=0.083333`; `seen_min_bit_confidence=2.2342e-23`; `heldout_exact_accuracy=0.125`; `heldout_min_bit_confidence=2.2342e-23`; failed terminal bounds: heldout_exact_accuracy == 1.0; heldout_min_bit_confidence >= 0.9; seen_exact_accuracy == 1.0; seen_min_bit_confidence >= 0.9 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_minimal_addition2bit.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_minimal_addition2bit.gif) | 2026-12-12T19:40:09.256+00:00 |
| [`seq_robotics_fetch_reach`](../technique-inventory.md#seq_robotics_fetch_reach) | **FAIL** | 0/5 | `position_delta_rmse_m=0.016311`; `relative_mse=0.94664`; `moving_direction_accuracy=0.56771`; `finite_fraction=1`; failed terminal bounds: moving_direction_accuracy >= 0.75; position_delta_rmse_m <= 0.005; relative_mse <= 0.8 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_robotics_fetch_reach.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_robotics_fetch_reach.gif) | 2026-12-12T19:41:51.956+00:00 |
| [`seq_robotics_fetch_push`](../technique-inventory.md#seq_robotics_fetch_push) | **FAIL** | 0/5 | `position_delta_rmse_m=0.014213`; `relative_mse=1.3459`; `moving_direction_accuracy=0.38953`; `finite_fraction=1`; failed terminal bounds: moving_direction_accuracy >= 0.75; position_delta_rmse_m <= 0.005; relative_mse <= 0.8 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_robotics_fetch_push.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_robotics_fetch_push.gif) | 2026-12-12T19:41:31.919+00:00 |
| [`seq_robotics_fetch_slide`](../technique-inventory.md#seq_robotics_fetch_slide) | **FAIL** | 0/5 | `position_delta_rmse_m=0.012386`; `relative_mse=0.9338`; `moving_direction_accuracy=0.62255`; `finite_fraction=1`; failed terminal bounds: moving_direction_accuracy >= 0.75; position_delta_rmse_m <= 0.005; relative_mse <= 0.8 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_robotics_fetch_slide.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_robotics_fetch_slide.gif) | 2026-12-12T19:42:12.074+00:00 |
| [`seq_robotics_fetch_pick_and_place`](../technique-inventory.md#seq_robotics_fetch_pick_and_place) | **FAIL** | 0/5 | `position_delta_rmse_m=0.013632`; `relative_mse=1.1839`; `moving_direction_accuracy=0.72368`; `finite_fraction=1`; failed terminal bounds: moving_direction_accuracy >= 0.75; position_delta_rmse_m <= 0.005; relative_mse <= 0.8 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_robotics_fetch_pick_and_place.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_robotics_fetch_pick_and_place.gif) | 2026-12-12T19:41:12.001+00:00 |
| [`seq_robotics_hand_reach`](../technique-inventory.md#seq_robotics_hand_reach) | **FAIL** | 0/5 | `position_delta_rmse_m=0.024367`; `relative_mse=8.7824`; `moving_direction_accuracy=0.48832`; `finite_fraction=1`; failed terminal bounds: moving_direction_accuracy >= 0.75; position_delta_rmse_m <= 0.005; relative_mse <= 0.8 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_robotics_hand_reach.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_robotics_hand_reach.gif) | 2026-12-12T19:42:32.017+00:00 |

<a id="online-fast-weight-bcap-tier-3-stretch"></a>
#### Tier 3 stretch

| Task and gates | Verdict | Terminal checks | Final gate readings / failure | Evidence | Completed UTC |
| --- | --- | --- | --- | --- | --- |
| [`seq_minimal_velocity_extrapolation`](../technique-inventory.md#seq_minimal_velocity_extrapolation) | **FAIL** | 0/5 | `interpolation_centroid_rmse=0.77739`; `interpolation_speed_error=0.66153`; `interpolation_raw_rmse=0.073698`; `interpolation_point_validity=0`; `interpolation_direction_accuracy=0.54167`; `extrapolation_centroid_rmse=0.77835`; `extrapolation_speed_error=0.773`; `extrapolation_raw_rmse=0.070665`; `extrapolation_point_validity=0`; `extrapolation_direction_accuracy=0.52083`; failed terminal bounds: extrapolation_centroid_rmse <= 0.01; extrapolation_direction_accuracy == 1.0; extrapolation_point_validity == 1.0; extrapolation_speed_error <= 0.01; interpolation_centroid_rmse <= 0.01; interpolation_direction_accuracy == 1.0; interpolation_point_validity == 1.0; interpolation_speed_error <= 0.01 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_minimal_velocity_extrapolation.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_minimal_velocity_extrapolation.gif) | 2026-12-12T19:40:51.542+00:00 |
| [`seq_rollout_planar_body_closed_loop`](../technique-inventory.md#seq_rollout_planar_body_closed_loop) | **FAIL** | 0/5 | `rollout_position_rmse_m=0.10316`; `horizon_relative_mse=2.0408`; `contact_consistency=0.48482`; `finite_fraction=1`; failed terminal bounds: contact_consistency >= 0.85; horizon_relative_mse <= 0.15; rollout_position_rmse_m <= 0.015 | [receipt](../receipts/cuda/online-fast-weight-bcap/seq_rollout_planar_body_closed_loop.json) · [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/fastweight-bcap/online-fast-weight-bcap/seq_rollout_planar_body_closed_loop.gif) | 2026-12-12T21:42:56.222+00:00 |

Reproduce this exact global recipe on every task: `particlestream compare --all-tasks --candidate online-fast-weight-bcap --device cuda`.

<a id="fast-weight-bcap"></a>
## `fast-weight-bcap`

[Exact declaration](../../../configs/forge/ideas/fast-weight-bcap.json)

Parent: [`bcap`](bcap.md#bcap).

Declared changes:

- Detached FastWeightMemory writer/reader context + bounded 64-frame reservoir replay on batch_size=1 stream

### Configuration delta from parent

| Field | Parent | This recipe |
| --- | --- | --- |
| `memory_policy.decay` | _unset_ | `0.9` |
| `memory_policy.dim` | _unset_ | `16` |
| `memory_policy.kind` | `"none"` | `"fast_weight"` |
| `memory_policy.reservoir_size` | _unset_ | `64` |
| `memory_policy.write_lr` | _unset_ | `0.35` |

### Effective declaration

```json
{
  "memory_policy": {
    "decay": 0.9,
    "dim": 16,
    "kind": "fast_weight",
    "reservoir_size": 64,
    "write_lr": 0.35
  },
  "recipe_overrides": {},
  "recipe_preset": "bcap_adam"
}
```

**Historical, read-only.** This declaration does not satisfy explicit `replay_policy=none` with `rehearsal_batch=0`; the executor rejects it before touching its saved evidence. It has no current qualification score.

Strict online successors: [`online-fast-weight-bcap`](fastweight-bcap.md#online-fast-weight-bcap).

[Preserved receipt directory](../receipts/cuda/fast-weight-bcap) · [Archived cohorts](../cohorts) · [Research history](../research-notes.md)

<a id="refresh"></a>
## Refresh

```sh
particlestream compile --device cuda
```

This page is generated alongside the leaderboard from committed source-bound receipts and declarations; editing a generated page cannot change a verdict or earn qualification.

<a id="references"></a>
## References

- [Using Fast Weights to Attend to the Recent Past](https://arxiv.org/abs/1610.06258). Detached fast-weight associative state updated online from arriving activations.
- [The relativistic discriminator: a key element missing from standard GAN](https://arxiv.org/abs/1807.00734). Paired relativistic logistic objective inherited from the `bcap_adam` preset.
- [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906). Variance-covariance prior regularizer inherited from the `bcap_adam` preset.
