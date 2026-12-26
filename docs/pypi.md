# ParticleStream

ParticleStream adds causal memory and conditional priors to
[ParticleGAN](https://pypi.org/project/particlegan/). Use the Python API to keep
state across observations or the Forge CLI to benchmark sequential learning.
The benchmark processes one observation per update with no replay.

## Install

Use Python 3.11 or newer.

```sh
python -m pip install particlestream
```

For the MuJoCo tasks, install `particlestream[robotics]`. For publishing
benchmark results to Hugging Face, install `particlestream[hf]`.

## Inspect a recipe

```python
from particlestream import (
    DEFAULT_FORGE_CANDIDATE,
    DEFAULT_STREAM_RECIPE,
    PURE_ADVERSARIAL_FORGE_CANDIDATE,
    get_stream_recipe,
    list_stream_recipes,
)

recipe = get_stream_recipe()
print(recipe.name, recipe.base_recipe, recipe.prior_manipulator)
# hybrid_causal_contraction bcap_adam vector_hybrid_causal_contraction
print(DEFAULT_FORGE_CANDIDATE)           # online-causal-contraction-v4-hybrid (19/21 PASS)
print(PURE_ADVERSARIAL_FORGE_CANDIDATE)  # online-causal-contraction-v22-rls-v5-pure (16/21 PASS)
print(list_stream_recipes())
memory = recipe.make_memory(obs_dim=32, context_dim=16)
prior = recipe.make_prior_manipulator(target_dim=32, context_dim=16)
```

Recipe inspection works without loading PyTorch. Building the memory or prior
manipulator loads PyTorch lazily.

- **Default (`hybrid_causal_contraction`):** Generalized batched
  `VectorHybridCausalContractionPrior` matching the `19/21 PASS` Forge winner
  `online-causal-contraction-v4-hybrid` (`reconstruction_loss="mse"` and
  unclamped recall for arbitrary vector tensors; opt into
  `reconstruction_loss="binary_cross_entropy"`, `target_center=0.5`,
  `rls_clamp_recall=True` for `[0, 1]` images).
- **Pure-adversarial (`causal_contraction_v5_pure`, with `causal_contraction_v4_pure` preserved):** Strictly
  pure-adversarial `unified_v22` + AST-pure `VectorCausalContractionPrior(rff_update_mode="rls")`
  matching the `16/21 PASS` Forge winner `online-causal-contraction-v22-rls-v5-pure`
  (`0` norms, `0` softmax, `0` auxiliary losses).
- **Legacy presets:** All previous presets (`stateful_unified_v22`,
  `fast_weight_unified_v22`, `stateful_unified_v21`, `fast_weight_unified_v21`,
  `stateful_unified_v20`, `fast_weight_unified_v20`, `feature_prior`,
  `gail_core`, `gail_hinge`, `causal_contraction`) remain preserved. You can
  also pass `base_recipe="unified_v20"` or `base_recipe="unified_v21"` to
  `get_stream_recipe("feature_prior", ...)` or `get_stream_recipe("gail_core", ...)`.

## Set up a benchmark workspace

Run these commands in a new directory. Bootstrap writes task definitions,
recipes and reports there. Validation checks the declarations without training.

```sh
mkdir my-stream
cd my-stream
particlestream bootstrap
particlestream validate
particlestream theory audit --strict
particlestream controls
```

See the [experiment protocol](https://github.com/HyperGAN/ParticleStream/blob/master/EXPERIMENTATION.md)
for training commands and the [leaderboard](https://github.com/HyperGAN/ParticleStream/blob/develop/reports/forge/technique-inventory.md)
for recorded results. Each training receipt identifies its ParticleGAN version.
