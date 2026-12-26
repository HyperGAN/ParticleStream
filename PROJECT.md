# ParticleStream project

ParticleStream compares trainer families on sequential 8×8 image learning and
short-horizon memory tasks. The current declared view is
`single_stream_stability` revision 11, with ten required and eleven stretch tasks.

## Runtime

- Install the published `particlegan==0.20.1` wheel in the project environment;
  this distribution also supplies `particlegan_forge`.
- `particlestream.tier1` declares tasks, candidates and the `seq_image` adapter.
- `particlestream.models` supplies the task-owned generator/critic and bounded
  recipe-owned memory. The input stream emits one frame per update; real and
  fake training batches are one, and execution rejects historical replay recipes.
- `particlestream.streams` supplies detached data and numerical scorers.
- `particlestream.recipes` and `particlestream.vector_priors` provide the
  Torch-free Python Recipe API (`DEFAULT_STREAM_RECIPE = "hybrid_causal_contraction"`
  backed by `VectorHybridCausalContractionPrior`, pure-adversarial
  `"causal_contraction_v5_pure"` (and preserved `"causal_contraction_v4_pure"`) backed by AST-pure
  `VectorCausalContractionPrior(rff_update_mode="rls")`, and preserved legacy
  presets `stateful_unified_v22/v21/v20`, `fast_weight_unified_*`,
  `feature_prior`, `gail_core`, `gail_hinge`, and `causal_contraction`).
- `particlestream.forge.StreamWorkspace` extends public `ForgeWorkspace` path
  properties, retaining `configs/forge`, `reports/forge` and `runs/forge`.
- The `particlestream` CLI delegates execution, grading, RNG isolation and
  qualification to `particlegan_forge` and defaults `run`, `core`, `robotics`,
  and `rollout` to `DEFAULT_FORGE_CANDIDATE` (`online-causal-contraction-v4-hybrid`,
  `19/21 PASS`). Use this CLI instead of upstream's CLI, whose default namespace
  differs.

## Gauntlet

The ten required tasks are round-robin mode acquisition, fixed and variable
dwell retention, rare-mode retention, direction-sensitive next-frame prediction,
delayed cue recall, single-step and persistent fork generation, 8-step closed-loop
circular-orbit point prediction (`seq_img_circle_orbit`), and 8-step cross-fed
bidirectional Square $\leftrightarrow$ Circle CycleGAN orbit translation
(`seq_img_square_circle_cycle`). Each required task runs 480 updates with
24 observations; all bounds must pass at the final five checks. Seed is always 0.

Compare all ten trainer families—including the `19/21 PASS` Unified Frontier
default `GAIL-BCAP` (`online-causal-contraction-v4-hybrid`), the `16/21 PASS`
pure-adversarial `CausalContraction-GAN` (`online-causal-contraction-v22-rls-v5-pure`),
`SubspacePrior-BCAP`, `ResidualPrior-BCAP`, `FeaturePrior-BCAP`, `BCAP`, `BISPF`,
`FastWeight-BCAP`, `Global-Stream-BCAP`, and `KA2`. Every candidate
uses one global recipe over the suite. Changes are declared in candidate files;
there is no per-task recipe selection. Common conditional network architecture
is task-owned, including zero context for stateless candidates.

## Evidence and checks

- Qualification receipts bind task/candidate fingerprints, seed, device, engine
  and adapter sources. Task fingerprints additionally bind model, stream,
  recipe-construction and initializer-helper implementation code.
- Receipts retain the complete resolved recipe, memory policy, ParticleGAN and
  Torch versions, implementation hashes and actual-training GIF hash.
- Original candidate IDs, 16 pre-upgrade receipts and GIFs remain unchanged.
  Historical passes are not fresh qualification for the new engine.
- The eight-task qualifying 0.9.6 cohort is preserved with a SHA-256 manifest
  under `reports/forge/cohorts/particlegan-0.9.6-view5/`.
- `reports/forge/technique-inventory.md` is the only generated leaderboard.
  `EXPERIMENTS_BY_TIER.md` and `EXPERIMENT_MEMORY.md` are generated from the same
  declarations and receipts; `research-notes.md` retains interpretation.
- Tests cover numerical oracle/destructive controls, memory detachment, RNG
  isolation, sustained gates, invalid evidence, family identity, public trainer
  execution, historical artifact integrity and rejection of stale receipts.

See [README.md](README.md) for setup and [EXPERIMENTATION.md](EXPERIMENTATION.md)
for the protocol and declared family deltas.
