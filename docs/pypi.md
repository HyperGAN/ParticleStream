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
from particlestream import get_stream_recipe, list_stream_recipes

recipe = get_stream_recipe()
print(recipe.name, recipe.base_recipe)  # stateful_unified_v22 unified_v22
print(list_stream_recipes())
memory = recipe.make_memory(obs_dim=32, context_dim=16)
```

Recipe inspection works without loading PyTorch. Building the memory loads
PyTorch. To reproduce a v20 or v21 configuration, choose `stateful_unified_v20`,
`fast_weight_unified_v20`, `stateful_unified_v21`, or `fast_weight_unified_v21`,
or pass `base_recipe="unified_v20"` or `base_recipe="unified_v21"` to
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
