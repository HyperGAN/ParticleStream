# ParticleStream Empirical Learnings & Frontier Record

This document is the companion empirical record to [`docs/theory.md`](theory.md). Pure mathematical principles and falsifiable claims live in `docs/theory.md` (with zero recipe bleed); concrete candidate results, dead ends, ablation discoveries, and open frontier gaps live here and in the single generated leaderboard [`reports/forge/technique-inventory.md`](../reports/forge/technique-inventory.md).

All active evidence adheres strictly to ParticleStream's protocol invariants: chronological `batch_size = 1` real and fake updates, `seed = 0`, `replay_policy = "none"`, `rehearsal_batch = 0`, one unchanged global recipe per candidate across all 20 tasks (`single_stream_stability` view 10), 24 observations with last 5 terminal checks passing, oracle PASS + destructive FAIL controls, and actual-training `goal.gif`s.

---

## 1. Key Empirical Dead Ends (Do Not Re-Propose)

Synthesized from [`DEAD_ENDS.md`](../DEAD_ENDS.md) and [`reports/forge/research-notes.md`](../reports/forge/research-notes.md):

1. **High learning rates (`lr > 0.006`) under plain `batch_size=1` updates:** Single-arrival recency gradient oscillation collapses 4-mode visual streams to 1–2 modes.
2. **Repulsive prior regularizers (Coulomb, SBNP, VICReg, SigReg) on discrete low-cardinality modes:** Repulsion pushes particles off point-like bar supports, inflating invalid mass and forcing `finite_template_tv` into `0.20–0.66` (`0/5` passes). By the triangle inequality (`finite_template_tv >= 1 - hq`), occupancy tuning cannot bypass invalid boundary mass.
3. **Naive replay / uneven dwell rehearsal:** Historical replay recipes (`stream-*`) are read-only; even historically, `(step % 2 == 0)` rehearsal induced a `5.53:1` update-frequency bias starving dormant modes, and random reservoir draws disrupted deterministic round-robin cycles.
4. **Pure unassisted adversarial baselines under strict `replay_policy = "none"`:** Across the 20-task CUDA cohort, `online-ka2*` scores `0/20`, `online-fast-weight-bcap-ns` scores `0/20`, `online-bispf*` peaks at `1/20`, `online-fast-weight-bcap` peaks at `1/20`, and `online-bcap-balanced-bce` peaks at `3/20`. Lowering rates or tuning KA2 anchor weights without addressing beta2 readiness (`beta2 = 0.999` never activates within 480 steps) had zero effect.
5. **Bounded affine displacement encoding on robotics tasks:** The initial `±0.10 m` affine encoding clipped and failed `INVALID` on a fast `FetchSlide-v4` contact impulse. Replacing it with the shared unbounded invertible arctangent map (`0.5 + atan(delta / 0.1) / pi`) in view 10 eliminated clipping across all five robotics tasks without changing recipes or physical gates.
6. **Unit-sphere context normalization on compositional tasks:** Normalizing causal-memory keys (`normalize_key = true` in `online-residual-prior-bce`) broke linear multi-operand superposition and scored `0.0` on held-out `seq_minimal_addition2bit`, whereas linear keys (`normalize_key = false`, `key_gain = 0.5`) immediately jumped to `1.0` exact held-out accuracy.

---

## 2. Empirical Progression Across the 20-Task Suite (View 10)

Every milestone below represents **one unchanged global recipe** evaluated across all 10 Tier 1 required tasks and 10 Tier 1–3 stretch tasks (`5 minimal_probe` + `5 gym_robotics`):

| Frontier milestone | Representative global recipe | Required | Stretch | Total | Newly conquered capabilities / tasks |
| --- | --- | :---: | :---: | :---: | --- |
| Strict online baseline | `online-bcap-balanced-bce` | 3/10 | 0/10 | 3/20 | Basic round-robin / balanced acquisition |
| Causal memory + conditional feature prior | `online-feature-prior-bce` | 10/10 | 1/10 | 11/20 | All 10 required Tier 1 tasks (dwells, rare mode, delayed cue, persistent fork, orbit, bidirectional cycle) + `seq_minimal_tokens4` |
| Linear-key RLS residual prior | `online-residual-prior-linear-key` | 10/10 | 3/10 | 13/20 | `+ seq_minimal_addition2bit` (1.0 held-out exact), `+ seq_robotics_fetch_reach` (`3.53 mm <= 5 mm`) |
| Frontier 2: Latent-SNR + fine action contrast | `online-gail-bcap-snr` | 10/10 | 3/10 | 13/20 | Cut `FetchReach` RMSE 46% to `1.92 mm`; raised `FetchPickAndPlace` to `4/5` terminal checks (`2.45 mm`, pre-cooldown sign jitter on step 400) |
| Frontier 3a: Whitened innovation subspace + KRR | `online-gail-bcap-subspace` | 10/10 | 4/10 | 14/20 | `+ seq_robotics_fetch_pick_and_place` (`5/5` PASS) |
| Frontier 3b: Primal-Dual Schedule-Free averaging | `online-gail-bcap-schedule-free` | 10/10 | 5/10 | 15/20 | `+ seq_minimal_dense4` (`5/5` PASS) |
| Frontier 4a: Debiased KRR + prev-frame readout | `online-gail-bcap-debiased-krr` | 10/10 | 6/10 | 16/20 | `+ seq_robotics_fetch_slide` (`5/5` PASS) |
| Frontier 4b: Dirichlet-precision Sobolev calibration | `online-gail-bcap-dirichlet-sobolev` | 10/10 | 7/10 | 17/20 | `+ seq_minimal_kernel2x2` (`5/5` PASS) |
| Frontier 5 (PR #32): Barycentric kinematics + Z² shift equivariance | `online-gail-bcap-kinematic-equivariant` | 10/10 | 8/10 | 18/20 | `+ seq_minimal_velocity_extrapolation` (`5/5` PASS, `extrap_centroid_rmse = 0.0053`, `dir = 1.0`, `speed_err = 0.0047`) |

---

## 3. Mechanistic Lessons Mapped to Working Theory

1. **Sparse action salience (`Principle B`, `Theory 5`):** Raising sensitivity by lowering causal memory's `contrast_threshold` from `0.03` to `0.005` / `0.002` exposed that 4-of-64-pixel sub-4 cm grasp actions had norm `0.025 < 0.03` and were silently erased before reaching the predictor.
2. **Latent SNR vs MoG perturbation (`Principle B`, `Theory 5`):** Under fixed task `prior_sigma = 0.025`, millimetre physical displacements were attenuated by fixed random projections until precision-whitened Gram-Schmidt innovation rows and higher latent scaling lifted posterior SNR above perturbation noise.
3. **Single-arrival live-decoder sign jitter (`Principle A`, `Theory 5`):** On `FetchPickAndPlace`, final RMSE reached `2.45 mm` while step-400 direction accuracy dipped to `71.9%` (`< 75%`) due to unaveraged `batch_size=1` parameter jitter around zero displacement (`0.5` code midpoint); Schedule-Free iterate averaging stabilized all five terminal checks (`1.5 mm`, `91.2%` direction on Frontier 5).
4. **Superposition & shift equivariance (`Principle B`, `Theory 4`):** Unnormalized linear causal keys unlocked compositional 2-bit binary carry generalization (`seq_minimal_addition2bit`), and 2D lattice-harmonic barycentric coordinates with $\mathbb{Z}^2$ shift-equivariant calibration unlocked out-of-hull velocity extrapolation (`seq_minimal_velocity_extrapolation`).

---

## 4. Open Frontier Gaps (Driving Next Discovery Loops)

Even at `18/20` (`online-gail-bcap-kinematic-equivariant`), **two robotics tasks remain stubborn numerical FAILs**, plus **one unisolated physical rollout capability**:

| Open gap | Current frontier readings (`online-gail-bcap-kinematic-equivariant`) | Target gates | Graph classification & next loop |
| --- | --- | --- | --- |
| `seq_robotics_fetch_push` (`predict_nonprehensile_intermittent_contact_pushing`) | `position_delta_rmse_m = 11.0 mm` (`gripper = 6.4 mm`, **`object = 14.2 mm`**), `relative_mse = 0.8056`, `moving_direction_accuracy = 67.44%`, `0/5` terminal | `<= 5.0 mm`, `rMSE <= 0.80`, `dir >= 75%` | **Contested theory** (`hybrid-contact-regime-switching`) -> **Recipe Hill-Climb & Theory Loop** (`configs/forge/studies/frontier-contact-push-regime.json`) |
| `seq_robotics_hand_reach` (`predict_high_dof_articulated_kinematics`) | `position_delta_rmse_m = 7.5 mm` (vs persistence `8.2 mm`), `relative_mse = 0.8376`, `moving_direction_accuracy = 65.42%`, `0/5` terminal | `<= 5.0 mm`, `rMSE <= 0.80`, `dir >= 75%` | **Unexplained capability** (competing explanations: 83-DoF sample-complexity starvation in 480 steps vs 15-coord `8x8` raster capacity bottleneck) -> **Theory Discovery Loop** (`configs/forge/studies/frontier-high-dof-hand-reach-diagnosis.json`) |
| `sustain_multi_step_closed_loop_physical_rollout` | _Not yet isolated by any task_ (all 5 robotics tasks test 1-step transitions only) | Multi-step physical rollout gates TBD | **Unisolated capability** + **Untested theory** (`closed-loop-physical-rollout-stability`) -> **Experiment Discovery Loop** |

---

## 5. `particlegan==0.18.0` Cross-GPU Cohort Refresh Note

All 44 executable candidates × 20 tasks (`880/880` cells, `0 INVALID`, `0 NOT_RUN`, `208 PASS`, `672 FAIL`) were freshly re-run under `particlegan==0.18.0` (`torch==2.15.0+cu132`, `batch_size=1`, `seed=0`) across a cross-GPU cohort: **29 candidates (580 cells)** on 2× local NVIDIA RTX A6000 and **15 candidates (300 cells)** on 2× Colab GPUs (NVIDIA L4 + NVIDIA A100-SXM4-40GB), paired with fresh `0.18.0` controls (`20/20` oracle `PASS`, `45/45` destructive `FAIL`, `reports/forge/controls/controls-0.18.0.json`).

- **878/880 cells reproduced prior `0.9.7` verdicts identically**, including all 15 Tier 1 qualifying candidates (`10/10` required) and Frontier 5 (`online-gail-bcap-kinematic-equivariant` at `18/20`).
- **2/880 honest cross-GPU numerical boundary deltas** were observed on Colab hardware vs the earlier local RTX A6000 `0.9.7` cohort:
  1. `online-gail-bcap-debiased-krr` / `seq_robotics_fetch_slide` (Colab L4): `position_delta_rmse_m = 0.005019 m` vs the `<= 0.005 m` gate (`19 µm` over threshold, `0/5` terminal checks -> `15/20` total on L4 vs `16/20` on RTX A6000; both Frontier 4b `dirichlet-sobolev` at `17/20` and Frontier 5 `kinematic-equivariant` at `18/20` continue to pass `seq_robotics_fetch_slide` `5/5`).
  2. `online-fast-weight-bcap` / `seq_img_translating_bar_next` (Colab A100): `next_frame_rmse = 0.1484` (`1/5` terminal checks -> `0/20` total on A100 vs `1/20` on RTX A6000).

