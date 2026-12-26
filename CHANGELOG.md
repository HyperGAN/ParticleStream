# Changelog

All notable changes to ParticleStream are documented in this file.

## [Unreleased](https://github.com/HyperGAN/ParticleStream/compare/v0.5.0...develop)

### Added
- **Pure zero-norm surrogate optimization primitives (`particlestream/surrogate_trust_region.py`, `particlestream/surrogate_input_adapter.py`, `particlestream/surrogate_proposals.py`, `docs/surrogate-primitives.md`):**
  - Added trust-region inner surrogate ascent and step-norm gating (`TrustRegionConfig`, `ReplayConfidenceSchedule`, `SoftTrustRegionLoss`, `soft_trust_region_loss`, `default_trust_region_l2`, `project_trust_region_eval`, `project_parameter_trust_region`, `step_norm_gated_update`, `TrustRegionGeneratorStep`, `make_surrogate_generator_optimizer`) with sum-reduced `L_inf`/box tethers, smooth `sqrt(sq + eps)` `fwAD`-exact `L_2`/diversity terms, replay-confidence step scaling, and `@torch.no_grad()` eval projection and post-step backtracking without mutating `G.forward()`.
  - Added mask-aware baseline delta-centering and one-sided bound-aligned input adaptation (`MaskedDeltaAdapterConfig`, `MaskedDeltaParamAdapter`, `center_masked_deltas`, `align_onesided_bounds`) with cancellation-free piecewise log/linear centering, automatic degenerate-dim freezing, exact unit Jacobian at baseline for `asinh` compression, and exact unit subgradient at `u == 0.0` on one-sided bounds.
  - Added dual-anchor multi-scale particle shells, cross-target oscillation damping, collapse guard, and smooth replay-density / epistemic-uncertainty trust shrinkage (`DualAnchorShellConfig`, `DualAnchorShellScheduler`, `CrossTargetOscillationDamper`, `ReplayDensityTrustShrinker`, `compute_epistemic_shrinkage`, `count_cross_target_flips`, `compute_stagnation_radius_scale`, `num_fine_shells`, `shell_multipliers`).
  - Lazily re-exported all 30 surrogate primitive symbols in `particlestream/__init__.py` while keeping top-level `particlestream` and `particlestream.recipes` imports strictly Torch-free and ParticleGAN-free, with end-to-end integration tests (`tests/test_surrogate_primitives_integration.py`) and usage guide (`docs/surrogate-primitives.md`).

## [0.5.0](https://github.com/HyperGAN/ParticleStream/releases/tag/v0.5.0) - 2026-12-26

### Changed
- Support ParticleGAN `>=0.20.1,<0.21`. Colab workers install the tested lower bound, `0.20.1`. `DEFAULT_STREAM_RECIPE` remains `stateful_unified_v22` (`base_recipe="unified_v22"`), preserving backward-compatible defaults and all named v20, v21, and v22 presets.
- Preserve historical benchmark recipes, numerical gates, Forge task/adapter digests, and recorded ParticleGAN `0.18.0` and `0.20.0` CUDA receipts intact (`particlegan 0.20.1` updates `particlegan_forge`, so its `engine_source_sha256` differs from earlier receipts as expected).

### Added
- **Vectorized causal decay-reset linear recurrence & Hebbian memory scans (`particlestream/causal_scan.py`):**
  - Added exact $O(\log_2 T)$ Hillis-Steele associative scan `causal_decay_reset_scan` (no `log`/`exp` or `cumprod` division; exact boundary decays `0.0` and `1.0` in revAD and fp64 fwAD) plus sequential reference `causal_decay_reset_scan_sequential`.
  - Added fused `[B, T, T]` `bmm` Hebbian stream-memory scan `scan_hebbian_stream_memory`, packed state helpers, and zero-norm `CausalDecayResetMemoryScan` (`_fwad_path_is_attn_free = True`) with exact episode-reset isolation and multi-chunk carry.
- **Zero-norm multi-scale phrase-keyed RFF Delta-Rule associative memory (`particlestream/rff_memory.py`):**
  - Added frozen-RFF `MultiScaleRFFDeltaMemory` (`_fwad_path_is_attn_free = True`) with causal window unfolding, 4-op `T == 1` fast path, segment-aware WY-parallel `torch.linalg.solve_triangular` for `T >= 2`, exact chunk-boundary `(S_mat, tail, tail_len)` carry, and smooth 1-Lipschitz `fwAD`-exact critic match features `rff_match_features`.
- **Bounded stick-breaking convex-complement copy gate & Dirac thermostat (`particlestream/copy_gate.py`):**
  - Added `compute_rff_hit_gate`, `compute_rff_gate_and_est`, `apply_stick_breaking_copy`, and `StickBreakingCopyGate` (`_fwad_path_is_attn_free = True`, descending-priority stick-breaking with closed-loop gain `<= 1.0`, deadzone suppression, and `detach_gate=True` conditional-only supervision).
  - Added zero-norm/zero-softmax self-regulating Dirac thermostat (`compute_dirac_copy_drop_prob`, `mask_rff_hit_dirac`, `SelfRegulatingDiracThermostat`) to prevent copy-gate collapse on constant/repeating streams while remaining strictly inactive on diverse streams and in eval mode.
- **Strictly causal self-feeding rollout contraction (`particlestream/rollout_contraction.py`):**
  - Added `build_causal_self_fed_context`, `RolloutContractionSchedule`, `CausalSelfFeedContraction`, and the pure-adversarial `clean_d_self_g` dual-critic loss contract (`compute_clean_d_self_g_critic_loss`, `compute_clean_d_self_g_generator_loss`, `compute_clean_d_self_g_losses`) with exact `0.0` future and cross-episode leakage.
- **Generalized `VectorCausalContractionPrior` & Torch-free `causal_contraction` recipe (`particlestream/vector_priors.py`, `particlestream/recipes.py`):**
  - Added domain-agnostic `VectorCausalContractionPrior` and registered the Torch-free `causal_contraction` stream recipe preset (`base_recipe="unified_v22"`, zero auxiliary losses, zero norms/softmax, and `clean_d_self_g` self-feeding contraction).
- **Forge `CausalContractionPrior`, `HybridCausalContractionPrior`, and closed-loop contraction studies v1–v4 (`particlestream/contraction_prior.py`, `particlestream/hybrid_contraction_prior.py`, `configs/forge/studies/causal-contraction-rollout-v*.json`):**
  - Added pure-adversarial `CausalContractionPrior` (`CausalContraction-GAN`) with causal Sherman-Morrison paired-ORF RLS memory, quadratic conditional variance gating, zero-norm/zero-softmax marginal slot routing, and `clean_d_self_g` rollout contraction.
  - Added `HybridCausalContractionPrior` (`GAIL-BCAP`) composing Frontier 6 LOO support GP with paired-ORF RLS, normalized relative-MSE `StickBreakingCopyGate`, and `clean_d_self_g` continuous-manifold contraction.
  - Recorded pre-registered CUDA studies `causal-contraction-rollout-v1` through `v4` (`docs/theory-learnings.md`), achieving `15/21 PASS` (`10/10` Tier 1 required + `5/5` closed-loop planar body rollout) with pure-adversarial `v4-pure` and `19/21 PASS` (`10/10` Tier 1 required + `9/11` stretch including `2/2` Tier 3) with `v4-hybrid`.
- **Lazy top-level exports & verification (`particlestream/__init__.py`, `tests/test_causal_primitives_integration.py`, `scripts/bench_causal_primitives.py`):**
  - Re-exported the new causal memory and contraction symbols lazily in `particlestream/__init__.py` while keeping recipe inspection strictly Torch-free and preserving all Forge task digests and historical CUDA receipts unchanged.

## [0.4.0](https://github.com/HyperGAN/ParticleStream/releases/tag/v0.4.0) - 2026-12-23

- Support ParticleGAN `>=0.20.0,<0.21`. Colab workers install the tested lower bound, `0.20.0`.
- Use `stateful_unified_v22` by default and add `fast_weight_unified_v22`. Both v20 and v21 presets remain available. The `feature_prior` and `gail_core` presets now use Unified v22. Pass `base_recipe="unified_v20"` or `base_recipe="unified_v21"` to keep their previous behavior.
- Add the MIT `LICENSE` file and package license metadata.
- Document the [release and verification process](docs/releasing.md) for maintainers.
- Preserve the benchmark recipes, numerical gates and original ParticleGAN 0.18.0 CUDA receipts under the unchanged Forge grading digest. The leaderboard continues to describe those runs.

## [0.3.0](https://github.com/HyperGAN/ParticleStream/releases/tag/v0.3.0) - 2026-12-19

- Support ParticleGAN `>=0.19.0,<0.20`. Colab workers install the tested lower bound, `0.19.0`.
- Use `stateful_unified_v21` by default and add `fast_weight_unified_v21`. Both v20 presets remain available. The `feature_prior` and `gail_core` presets now use Unified v21. Pass `base_recipe="unified_v20"` to keep their previous behavior.
- Include the Forge candidate declarations and theory graph in the distribution. The installed CLI can bootstrap an independent workspace in the current directory. Use `particlestream --version` to see both package versions.
- Keep vector prior projections bit-identical when workers split observations into different batch sizes.
- Make trace archive checksums independent of the time of publication.
- Preserve the benchmark recipes, numerical gates and original ParticleGAN 0.18.0 CUDA receipts. The leaderboard continues to describe those runs.

## [0.2.0] - 2026-12-18

### Added
- **Functional batched episode memory (`particlestream/functional_memory.py`):**
  - Added domain-agnostic `FunctionalFastWeightMemory` and `FunctionalCausalStateMemory` operating on arbitrary `[B, obs_dim]` (or `[B, *obs_shape]`) observations with zero mutable module buffers.
  - Added `initial_state`, `reset_slots`, `pack_state`, `unpack_state`, and `read_context` supporting both single packed `Tensor[B, state_dim]` (default) and structured `dict[str, Tensor]` states with bit-identical per-slot `episode_reset[B]` isolation and forward-mode AD (`fwAD`) compatibility.
- **Generalized batched prior manipulators (`particlestream/vector_priors.py`):**
  - Added `VectorFeatureConditionalPrior` extending `particlegan.priors.PriorManipulator` for arbitrary `[B, *target_shape]`, arbitrary `z_dim` (both `z_dim <= flat_dim` and `z_dim > flat_dim` via deterministic semi-orthogonal projection), arbitrary `context[B, C]`, and configurable reconstruction losses (`"mse"`, `"l1"`, `"binary_cross_entropy"`, `"none"`).
  - Added `VectorGAILConditionalPrior` adding prioritized survival/reconstruction anchor, bounded sigmoid critic style bonus (`1 + alpha * sigmoid(D)`), per-slot `[B]` causal discounted return trace and advantage gain with `episode_reset[B]`, and detached Woodbury/Sherman-Morrison RLS associative fast weights `M_assoc` without 8x8 wavepacket or 2D-conv Sobolev heuristics.
  - Added `extract_pending_observations()` / `commit_observations(contexts, features)` for exact multi-GPU `all_gather` parity and `export_stats_state()` / `merge_stats_state(peer_stats, mode="merge"|"master"|"local")` for federated island synchronization.
- **Torch-free stream recipe API (`particlestream/recipes.py`):**
  - Added frozen `StreamRecipe` dataclass, `DEFAULT_STREAM_RECIPE`, `list_stream_recipes()`, `get_stream_recipe()`, and strictly Torch-free `get_stream_recipe_fields()` (re-exported via PEP 562 lazy `__getattr__` in `particlestream/__init__.py` so inspecting recipes never imports `torch`).
- **Tests:**
  - Added unit test suites in `tests/test_functional_memory.py`, `tests/test_vector_priors.py`, and `tests/test_stream_recipes.py`.

### Changed
- Relaxed `particlegan` dependency in `pyproject.toml` from `particlegan==0.18.0` to `particlegan>=0.18.1,<0.19` and updated version-pin test assertions for `particlegan 0.18.1` compatibility while preserving all existing 8x8/MuJoCo Forge contracts and receipts.
