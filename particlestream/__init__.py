"""ParticleStream: sequential online and generalized batched streaming recipes on ParticleGAN.

Recipe inspection (:mod:`particlestream.recipes`) is strictly Torch-free.
Torch-backed modules are loaded lazily on attribute access so CLI tools can
inspect ``particlestream`` recipes without importing PyTorch.
"""
from __future__ import annotations

import importlib
from importlib.metadata import PackageNotFoundError, version as _version

from .recipes import (
    DEFAULT_STREAM_RECIPE,
    StreamRecipe,
    get_stream_recipe,
    get_stream_recipe_fields,
    list_stream_recipes,
)

try:
    __version__ = _version("particlestream")
except PackageNotFoundError:  # uninstalled source checkout
    __version__ = "0+unknown"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Legacy single-stream (8x8) models, memory, trainers, and priors
    "FastWeightMemory": (".models", "FastWeightMemory"),
    "StreamImageCritic": (".models", "StreamImageCritic"),
    "StreamImageGenerator": (".models", "StreamImageGenerator"),
    "OnlineSession": (".online", "OnlineSession"),
    "CausalStateMemory": (".memory", "CausalStateMemory"),
    "make_stream_memory": (".memory", "make_stream_memory"),
    "TransportGANTrainer": (".transport", "TransportGANTrainer"),
    "FeatureConditionalReconstruction": (".feature_prior", "FeatureConditionalReconstruction"),
    "GAILConditionalReconstruction": (".gail_prior", "GAILConditionalReconstruction"),
    "ResidualFeatureConditionalReconstruction": (".residual_prior", "ResidualFeatureConditionalReconstruction"),
    "SubspaceResidualConditionalReconstruction": (".subspace_prior", "SubspaceResidualConditionalReconstruction"),
    "CausalContractionPrior": (".contraction_prior", "CausalContractionPrior"),
    "HybridCausalContractionPrior": (".hybrid_contraction_prior", "HybridCausalContractionPrior"),
    # Generalized domain-agnostic [B, ...] functional memories and vector priors
    "FunctionalFastWeightMemory": (".functional_memory", "FunctionalFastWeightMemory"),
    "FunctionalCausalStateMemory": (".functional_memory", "FunctionalCausalStateMemory"),
    "VectorFeatureConditionalPrior": (".vector_priors", "VectorFeatureConditionalPrior"),
    "VectorGAILConditionalPrior": (".vector_priors", "VectorGAILConditionalPrior"),
    "VectorCausalContractionPrior": (".vector_priors", "VectorCausalContractionPrior"),
    # Pure-adversarial causal memory primitives (zero-norm, zero-softmax, fwAD-exact)
    "CausalDecayResetMemoryScan": (".causal_scan", "CausalDecayResetMemoryScan"),
    "causal_decay_reset_scan": (".causal_scan", "causal_decay_reset_scan"),
    "causal_decay_reset_scan_sequential": (".causal_scan", "causal_decay_reset_scan_sequential"),
    "hebbian_memory_state_dim": (".causal_scan", "hebbian_memory_state_dim"),
    "pack_hebbian_memory_state": (".causal_scan", "pack_hebbian_memory_state"),
    "scan_hebbian_stream_memory": (".causal_scan", "scan_hebbian_stream_memory"),
    "scan_hebbian_stream_memory_sequential": (".causal_scan", "scan_hebbian_stream_memory_sequential"),
    "unpack_hebbian_memory_state": (".causal_scan", "unpack_hebbian_memory_state"),
    "MultiScaleRFFDeltaMemory": (".rff_memory", "MultiScaleRFFDeltaMemory"),
    "rff_match_features": (".rff_memory", "rff_match_features"),
    "CopyGateOutput": (".copy_gate", "CopyGateOutput"),
    "DiracThermostatStats": (".copy_gate", "DiracThermostatStats"),
    "SelfRegulatingDiracThermostat": (".copy_gate", "SelfRegulatingDiracThermostat"),
    "StickBreakingCopyGate": (".copy_gate", "StickBreakingCopyGate"),
    "apply_stick_breaking_copy": (".copy_gate", "apply_stick_breaking_copy"),
    "compute_dirac_copy_drop_prob": (".copy_gate", "compute_dirac_copy_drop_prob"),
    "compute_rff_gate_and_est": (".copy_gate", "compute_rff_gate_and_est"),
    "compute_rff_hit_gate": (".copy_gate", "compute_rff_hit_gate"),
    "mask_rff_hit_dirac": (".copy_gate", "mask_rff_hit_dirac"),
    "ALLOWED_ROLLOUT_CONTRACTION_MODES": (".rollout_contraction", "ALLOWED_ROLLOUT_CONTRACTION_MODES"),
    "CausalSelfFeedContraction": (".rollout_contraction", "CausalSelfFeedContraction"),
    "CleanDSelfGLossBundle": (".rollout_contraction", "CleanDSelfGLossBundle"),
    "RolloutContractionLossOutput": (".rollout_contraction", "RolloutContractionLossOutput"),
    "RolloutContractionSchedule": (".rollout_contraction", "RolloutContractionSchedule"),
    "UNSAFE_ROLLOUT_CONTRACTION_MODES": (".rollout_contraction", "UNSAFE_ROLLOUT_CONTRACTION_MODES"),
    "build_causal_self_fed_context": (".rollout_contraction", "build_causal_self_fed_context"),
    "compute_clean_d_self_g_critic_loss": (".rollout_contraction", "compute_clean_d_self_g_critic_loss"),
    "compute_clean_d_self_g_generator_loss": (".rollout_contraction", "compute_clean_d_self_g_generator_loss"),
    "compute_clean_d_self_g_losses": (".rollout_contraction", "compute_clean_d_self_g_losses"),
    "compute_self_feed_prob": (".rollout_contraction", "compute_self_feed_prob"),
    "should_run_self_feed": (".rollout_contraction", "should_run_self_feed"),
    # Pure zero-norm surrogate optimization primitives (fwAD-exact, unbounded-head safe)
    "ReplayConfidenceSchedule": (".surrogate_trust_region", "ReplayConfidenceSchedule"),
    "SoftTrustRegionLoss": (".surrogate_trust_region", "SoftTrustRegionLoss"),
    "TrustRegionConfig": (".surrogate_trust_region", "TrustRegionConfig"),
    "TrustRegionGeneratorStep": (".surrogate_trust_region", "TrustRegionGeneratorStep"),
    "TrustRegionStepStats": (".surrogate_trust_region", "TrustRegionStepStats"),
    "compute_inner_grad_steps": (".surrogate_trust_region", "compute_inner_grad_steps"),
    "compute_replay_confidence": (".surrogate_trust_region", "compute_replay_confidence"),
    "default_trust_region_l2": (".surrogate_trust_region", "default_trust_region_l2"),
    "make_surrogate_generator_optimizer": (".surrogate_trust_region", "make_surrogate_generator_optimizer"),
    "project_parameter_trust_region": (".surrogate_trust_region", "project_parameter_trust_region"),
    "project_trust_region_eval": (".surrogate_trust_region", "project_trust_region_eval"),
    "soft_trust_region_loss": (".surrogate_trust_region", "soft_trust_region_loss"),
    "step_norm_gated_update": (".surrogate_trust_region", "step_norm_gated_update"),
    "MaskedDeltaAdapterConfig": (".surrogate_input_adapter", "MaskedDeltaAdapterConfig"),
    "MaskedDeltaParamAdapter": (".surrogate_input_adapter", "MaskedDeltaParamAdapter"),
    "align_onesided_bounds": (".surrogate_input_adapter", "align_onesided_bounds"),
    "center_masked_deltas": (".surrogate_input_adapter", "center_masked_deltas"),
    "BestAnchorState": (".surrogate_proposals", "BestAnchorState"),
    "CrossTargetOscillationDamper": (".surrogate_proposals", "CrossTargetOscillationDamper"),
    "DualAnchorShellConfig": (".surrogate_proposals", "DualAnchorShellConfig"),
    "DualAnchorShellScheduler": (".surrogate_proposals", "DualAnchorShellScheduler"),
    "ProposalBatch": (".surrogate_proposals", "ProposalBatch"),
    "ReplayDensityTrustShrinker": (".surrogate_proposals", "ReplayDensityTrustShrinker"),
    "SearchAnchorState": (".surrogate_proposals", "SearchAnchorState"),
    "ShellSchedule": (".surrogate_proposals", "ShellSchedule"),
    "compute_epistemic_shrinkage": (".surrogate_proposals", "compute_epistemic_shrinkage"),
    "compute_stagnation_radius_scale": (".surrogate_proposals", "compute_stagnation_radius_scale"),
    "count_cross_target_flips": (".surrogate_proposals", "count_cross_target_flips"),
    "num_fine_shells": (".surrogate_proposals", "num_fine_shells"),
    "shell_multipliers": (".surrogate_proposals", "shell_multipliers"),
    # Benchmarks and streams
    "CIRCLE_WAYPOINTS": (".challenges", "CIRCLE_WAYPOINTS"),
    "SQUARE_WAYPOINTS": (".challenges", "SQUARE_WAYPOINTS"),
    "CircleOrbitStream": (".challenges", "CircleOrbitStream"),
    "SquareCircleCycleStream": (".challenges", "SquareCircleCycleStream"),
    "circle_orbit_coords": (".challenges", "circle_orbit_coords"),
    "circle_orbit_templates": (".challenges", "circle_orbit_templates"),
    "extract_circle_coords": (".challenges", "extract_circle_coords"),
    "render_circle_orbit_gif": (".challenges", "render_circle_orbit_gif"),
    "render_square_circle_cycle_gif": (".challenges", "render_square_circle_cycle_gif"),
    "score_circle_orbit": (".challenges", "score_circle_orbit"),
    "score_square_circle_cycle": (".challenges", "score_square_circle_cycle"),
    "square_orbit_coords": (".challenges", "square_orbit_coords"),
    "square_orbit_templates": (".challenges", "square_orbit_templates"),
    "ForkStream": (".streams", "ForkStream"),
    "SequentialBarsStream": (".streams", "SequentialBarsStream"),
    "TranslatingBarStream": (".streams", "TranslatingBarStream"),
    "bars4_templates": (".streams", "bars4_templates"),
    "fork_templates": (".streams", "fork_templates"),
    "score_fork_rollout": (".streams", "score_fork_rollout"),
    "score_multimodal_bars": (".streams", "score_multimodal_bars"),
    "score_translating_next": (".streams", "score_translating_next"),
    "translating_bar_cycle": (".streams", "translating_bar_cycle"),
}

__all__ = [
    "DEFAULT_STREAM_RECIPE",
    "StreamRecipe",
    "get_stream_recipe",
    "get_stream_recipe_fields",
    "list_stream_recipes",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
