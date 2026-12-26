# Changelog

All notable changes to ParticleStream are documented in this file.

## [Unreleased](https://github.com/HyperGAN/ParticleStream/compare/v0.5.0...develop)

### Changed
- **Default winner switch across Python Recipe API and Forge CLI (`particlestream/recipes.py`, `particlestream/forge.py`):**
  - Switched `DEFAULT_STREAM_RECIPE` to `"hybrid_causal_contraction"` (`StreamRecipe() == get_stream_recipe() == get_stream_recipe("hybrid_causal_contraction")`), matching the `19/21 PASS` Unified Frontier winner (`online-causal-contraction-v4-hybrid`) with `reconstruction_loss="mse"` for arbitrary vector tensors, while preserving all legacy v20, v21, and v22 presets (`stateful_unified_v22/v21/v20`, `fast_weight_unified_*`, `stateful_bcap`, `stateful_bcap_adam`, `feature_prior`, `gail_core`, `gail_hinge`, `causal_contraction`).
  - Switched Forge CLI `--candidate` defaults on `core`, `robotics`, `rollout` and optional positional `candidate` on `run` to `DEFAULT_FORGE_CANDIDATE` (`online-causal-contraction-v4-hybrid`), with zero changes to the 16 frozen benchmark/harness files and zero receipt invalidations.

### Added
- **Generalized batched Unified Frontier hybrid prior (`particlestream/vector_priors.py`):**
  - Added `VectorHybridCausalContractionPrior(VectorGAILConditionalPrior)` (lazily exported in `particlestream/__init__.py`) composing generalized batched `[B, *target_shape]` `VectorGAILConditionalPrior` with v4 paired unit-energy ORF Sherman-Morrison RLS (`rff_omegas=(3.5, 4.0)`, `rff_d_k=1536`, `rff_gamma=0.998`, `rls_reg=0.01`, quadratic variance gate `rls_var_tau=0.007, rls_var_power=2`), `StickBreakingCopyGate` (`gate_init_bias=(1.5, 3.5)`, normalized relative-MSE supervision against causal D-phase `p_head_d`), and calibrated `clean_d_self_g` (`warmup=20, period=3, phases=(1, 2), drift_scale=3.5`), defaulting to `reconstruction_loss="mse"` and unclamped recall for arbitrary unbounded vector tensors (with optional `[0, 1]` recall clamp & `binary_cross_entropy`), full `state_dict` / `export_stats_state` / `merge_stats_state` support, and `_fwad_path_is_attn_free = True`.
  - Extended AST-pure `VectorCausalContractionPrior` (`0` norms, `0` softmax, `0` auxiliary losses, `_fwad_path_is_attn_free = True`) with zero-norm opt-in `rff_update_mode="rls"` and quadratic variance gating (`rls_var_power=2`) for `v4-pure` / `v5-pure` parity without altering existing Delta-Rule defaults.
- **New Torch-free stream recipe presets & Forge candidate constants (`particlestream/recipes.py`, `particlestream/__init__.py`):**
  - Exported strictly Torch-free constants `DEFAULT_FORGE_CANDIDATE = "online-causal-contraction-v4-hybrid"` (`19/21 PASS`) and `PURE_ADVERSARIAL_FORGE_CANDIDATE = "online-causal-contraction-v22-rls-v5-pure"` (`16/21 PASS`).
  - Added `"vector_hybrid_causal_contraction"` to `VALID_PRIOR_MANIPULATORS`; registered `"hybrid_causal_contraction"`, `"causal_contraction_v5_pure"`, and `"causal_contraction_v4_pure"` while keeping all legacy presets 100% preserved.
- **Pure-adversarial `v5-pure` qualification (`16/21 PASS`) & exact frozen-`CTX16` ceiling proof (`configs/forge/studies/causal-contraction-robotics-v5.json`, `configs/forge/studies/frontier-high-dof-hand-reach-diagnosis.json`):**
  - Qualified `online-causal-contraction-v22-rls-v5-pure` (`gate_init_bias=[-0.5, 0.5]`, `train_copy_drop_prob=0.30`, zero changes to `contraction_prior.py`) across all `21/21` CUDA tasks, lifting 100% pure-adversarial `CausalContraction-GAN` from `15/21` to `16/21 PASS` (`+ seq_robotics_fetch_slide` `5/5 PASS` at `4.42 mm`, `seq_rollout_planar_body_closed_loop` `5/5 PASS` at `12.79 mm` / `con=0.908` / `pen=0.000`).
  - Closed the open Theory 8 diagnostic study (`frontier-high-dof-hand-reach-diagnosis`) with an exact `R^2=1.000000` `P_ctx16` proof (`6.88–7.00 mm` `CTX16` Bayes ceiling vs `4.07 mm` target-aligned `15D` vs `3.08 mm` causal `83D` RLS) alongside Theory 6's `10.15 mm` frozen-`CTX16` `FetchPush` floor (`4.17 mm` with encoded-29D isotropic inertial continuation), establishing `19/21` as the exact mathematical ceiling under the 16 frozen harness files and promoting Theories 6, 7, and 8 to `active`.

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
