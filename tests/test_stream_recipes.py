"""Tests for Torch-free StreamRecipe definitions, presets, validation, and factories."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from particlestream import (
    DEFAULT_STREAM_RECIPE,
    FunctionalCausalStateMemory,
    FunctionalFastWeightMemory,
    StreamRecipe,
    VectorFeatureConditionalPrior,
    VectorGAILConditionalPrior,
    get_stream_recipe,
    get_stream_recipe_fields,
    list_stream_recipes,
)
from particlestream.vector_priors import VectorCausalContractionPrior


ROOT = Path(__file__).resolve().parents[1]


def test_stream_recipe_inspection_is_strictly_torch_free():
    # 1. Direct import of particlestream.recipes and top-level particlestream recipe API
    code = f"""
import json, sys
sys.path.insert(0, {str(ROOT)!r})
import particlestream
from particlestream.recipes import DEFAULT_STREAM_RECIPE, get_stream_recipe, get_stream_recipe_fields, list_stream_recipes
assert "torch" not in sys.modules, "importing particlestream.recipes imported torch!"
assert "particlegan" not in sys.modules, "importing particlestream.recipes imported particlegan!"
presets = list_stream_recipes()
assert DEFAULT_STREAM_RECIPE in presets
for p in presets:
    fields = get_stream_recipe_fields(p)
    json.dumps(fields)
    rec = get_stream_recipe(p)
    assert rec.to_dict() == fields
assert "torch" not in sys.modules, "evaluating stream recipes imported torch!"
assert "particlegan" not in sys.modules, "evaluating stream recipes imported particlegan!"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # 2. Isolated spec_from_file_location loading (matching HyperGAN's particlegan_recipe_fields pattern)
    recipe_path = ROOT / "particlestream" / "recipes.py"
    code_spec = f"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("_ps_recipes_probe", {str(recipe_path)!r})
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
fields = mod.get_stream_recipe_fields("gail_core", reconstruction_loss="l1")
assert fields["prior_manipulator"] == "vector_gail"
assert fields["reconstruction_loss"] == "l1"
assert "torch" not in sys.modules
"""
    proc2 = subprocess.run([sys.executable, "-c", code_spec], capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, proc2.stderr


def test_all_presets_roundtrip_and_build_expected_components():
    presets = list_stream_recipes()
    assert DEFAULT_STREAM_RECIPE in presets
    assert {
        "stateful_unified_v20",
        "fast_weight_unified_v20",
        "stateful_unified_v21",
        "fast_weight_unified_v21",
        "stateful_unified_v22",
        "fast_weight_unified_v22",
        "feature_prior",
        "gail_core",
        "causal_contraction",
    }.issubset(set(presets))

    for preset in presets:
        fields = get_stream_recipe_fields(preset)
        encoded = json.dumps(fields)
        restored = StreamRecipe.from_dict(json.loads(encoded))
        assert restored == get_stream_recipe(preset)

        mem = restored.make_memory(obs_dim=32, context_dim=16)
        if restored.memory_kind == "none":
            assert mem is None
        elif restored.memory_kind == "fast_weight":
            assert isinstance(mem, FunctionalFastWeightMemory)
        else:
            assert isinstance(mem, FunctionalCausalStateMemory)

        manip = restored.make_prior_manipulator(target_dim=32, context_dim=16)
        if restored.prior_manipulator == "none":
            assert manip is None
        elif restored.prior_manipulator == "vector_feature":
            assert isinstance(manip, VectorFeatureConditionalPrior)
            assert not isinstance(manip, VectorGAILConditionalPrior)
        elif restored.prior_manipulator == "vector_causal_contraction":
            assert isinstance(manip, VectorCausalContractionPrior)
            assert manip.penalty_weight == 0.0
            assert manip._fwad_path_is_attn_free is True
        else:
            assert isinstance(manip, VectorGAILConditionalPrior)


def test_unified_defaults_track_particlegan_and_preserve_previous_versions():
    from particlegan import get_recipe

    assert DEFAULT_STREAM_RECIPE == "stateful_unified_v22"
    assert get_stream_recipe() == StreamRecipe()
    assert get_stream_recipe().base_recipe == get_recipe().effective_critic_formulation == "unified_v22"
    for kind in ("stateful", "fast_weight"):
        current = get_stream_recipe(f"{kind}_unified_v22")
        assert current.base_recipe == "unified_v22"
        for old_base in ("unified_v20", "unified_v21"):
            previous = get_stream_recipe(f"{kind}_{old_base}")
            assert previous.base_recipe == old_base
            assert current == previous.replace(name=f"{kind}_unified_v22", base_recipe="unified_v22")
    for name in ("feature_prior", "gail_core", "causal_contraction"):
        assert get_stream_recipe(name).base_recipe == "unified_v22"
        assert get_stream_recipe(name, base_recipe="unified_v21").base_recipe == "unified_v21"
        assert get_stream_recipe(name, base_recipe="unified_v20").base_recipe == "unified_v20"


def test_stream_recipe_overrides_and_validation_errors():
    rec = get_stream_recipe(
        "gail_core",
        reconstruction_loss="l1",
        sync_prior_stats="master",
        online_predict=True,
        particlegan_overrides={"lr": 0.005},
    )
    assert rec.reconstruction_loss == "l1"
    assert rec.sync_prior_stats == "master"
    assert rec.online_predict is True
    assert dict(rec.particlegan_overrides) == {"lr": 0.005}

    replaced = rec.replace(memory_kind="none", prior_manipulator="none")
    assert replaced.make_memory(16, 8) is None
    assert replaced.make_prior_manipulator(target_dim=16, context_dim=8) is None

    with pytest.raises(KeyError, match="Unknown stream recipe preset"):
        get_stream_recipe("does_not_exist")
    with pytest.raises(TypeError, match="Unknown StreamRecipe field"):
        get_stream_recipe("stateful_unified_v20", unknown_key=123)
    with pytest.raises(ValueError, match="memory_kind"):
        get_stream_recipe("stateful_unified_v20", memory_kind="invalid")
    with pytest.raises(ValueError, match="prior_manipulator"):
        get_stream_recipe("stateful_unified_v20", prior_manipulator="invalid")
    with pytest.raises(ValueError, match="reconstruction_loss"):
        get_stream_recipe("feature_prior", reconstruction_loss="huber")
    with pytest.raises(ValueError, match="sync_prior_stats"):
        get_stream_recipe("gail_core", sync_prior_stats="broadcast")
    with pytest.raises(ValueError, match="cancel_linear_gan"):
        get_stream_recipe("gail_core", cancel_linear_gan=True, reconstruction_weight=0.0)
    with pytest.raises(ValueError, match="pure-adversarial"):
        get_stream_recipe("causal_contraction", reconstruction_loss="mse")
    with pytest.raises(ValueError, match="pure-adversarial"):
        get_stream_recipe("causal_contraction", reconstruction_weight=1.0)
    with pytest.raises(ValueError, match="Unsafe contraction_mode"):
        get_stream_recipe("causal_contraction", contraction_mode="clean_d_self_man")
    with pytest.raises(ValueError, match="Unsafe contraction_mode"):
        get_stream_recipe("causal_contraction", contraction_mode="alt_cond_man")
