# Changelog

All notable changes to ParticleStream are documented in this file.

## [Unreleased](https://github.com/HyperGAN/ParticleStream/compare/v0.4.0...develop)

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
