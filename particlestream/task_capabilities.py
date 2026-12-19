"""Canonical inline capability bindings & gate witnesses for all ParticleStream tasks.

These bindings live directly at top-level on ``configs/forge/tasks/<id>.json``
(never in separate sidecar files, and never carrying direct ``theory`` or
``laws`` tags). Because ``particlegan_forge.TaskSpec.from_dict`` ignores extra
top-level metadata keys and hashes only ``TaskSpec.to_dict()``, updating
capability annotations never invalidates scientific execution receipts.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

TASK_CAPABILITIES: dict[str, dict[str, Any]] = {
    # --- Tier 1 required: seq_image (10 tasks) ---
    "seq_img_round_robin_bars4": {
        "capabilities": {
            "isolates": ["acquire_multimodal_stream_support"],
            "exercises": [],
        },
        "isolation_metrics": {
            "acquire_multimodal_stream_support": ["hq", "modes", "finite_template_tv"],
        },
    },
    "seq_img_dwell_bars4": {
        "capabilities": {
            "isolates": ["retain_modes_across_correlated_dwells"],
            "exercises": ["acquire_multimodal_stream_support"],
        },
        "isolation_metrics": {
            "retain_modes_across_correlated_dwells": ["hq", "modes", "finite_template_tv"],
        },
    },
    "seq_img_variable_dwell_bars4": {
        "capabilities": {
            "isolates": ["retain_modes_across_correlated_dwells"],
            "exercises": ["acquire_multimodal_stream_support", "preserve_rare_mode_calibrated_mass"],
        },
        "isolation_metrics": {
            "retain_modes_across_correlated_dwells": ["hq", "modes", "finite_template_tv"],
        },
    },
    "seq_img_rare_mode_bars4": {
        "capabilities": {
            "isolates": ["preserve_rare_mode_calibrated_mass"],
            "exercises": ["acquire_multimodal_stream_support", "retain_modes_across_correlated_dwells"],
        },
        "isolation_metrics": {
            "preserve_rare_mode_calibrated_mass": ["support_modes", "rare_mass", "finite_template_tv"],
        },
    },
    "seq_img_translating_bar_next": {
        "capabilities": {
            "isolates": ["disambiguate_short_term_kinematic_state"],
            "exercises": ["extrapolate_unseen_continuous_velocity"],
        },
        "isolation_metrics": {
            "disambiguate_short_term_kinematic_state": ["next_frame_rmse", "direction_acc"],
        },
    },
    "seq_img_delayed_cue": {
        "capabilities": {
            "isolates": ["retain_delayed_cue_across_distractors"],
            "exercises": ["disambiguate_short_term_kinematic_state"],
        },
        "isolation_metrics": {
            "retain_delayed_cue_across_distractors": ["outcome_accuracy", "prediction_rmse"],
        },
    },
    "seq_img_fork_rollout": {
        "capabilities": {
            "isolates": ["represent_conditional_multimodal_branching"],
            "exercises": ["acquire_multimodal_stream_support"],
        },
        "isolation_metrics": {
            "represent_conditional_multimodal_branching": ["within_state_modes", "branch_tv", "hq"],
        },
    },
    "seq_img_persistent_fork": {
        "capabilities": {
            "isolates": ["sustain_branch_coherent_closed_loop_rollout"],
            "exercises": [
                "represent_conditional_multimodal_branching",
                "retain_delayed_cue_across_distractors",
            ],
        },
        "isolation_metrics": {
            "sustain_branch_coherent_closed_loop_rollout": [
                "trajectory_consistency",
                "within_state_modes",
                "branch_tv",
            ],
        },
    },
    "seq_img_circle_orbit": {
        "capabilities": {
            "isolates": ["sustain_closed_loop_geometric_orbit"],
            "exercises": [
                "disambiguate_short_term_kinematic_state",
                "sustain_branch_coherent_closed_loop_rollout",
                "extrapolate_unseen_continuous_velocity",
            ],
        },
        "isolation_metrics": {
            "sustain_closed_loop_geometric_orbit": [
                "orbit_rmse",
                "orbit_completion",
                "waypoint_modes",
            ],
        },
    },
    "seq_img_square_circle_cycle": {
        "capabilities": {
            "isolates": ["sustain_bidirectional_cross_domain_cycle"],
            "exercises": [
                "sustain_closed_loop_geometric_orbit",
                "disambiguate_short_term_kinematic_state",
            ],
        },
        "isolation_metrics": {
            "sustain_bidirectional_cross_domain_cycle": [
                "cycle_rmse",
                "s2c_rmse",
                "c2s_rmse",
                "cycle_completion",
            ],
        },
    },
    # --- Minimal probes: minimal_probe (5 stretch tasks) ---
    "seq_minimal_dense4": {
        "capabilities": {
            "isolates": ["acquire_high_entropy_dense_patterns"],
            "exercises": [
                "acquire_multimodal_stream_support",
                "generalize_local_spatial_operator_to_unseen_inputs",
            ],
        },
        "isolation_metrics": {
            "acquire_high_entropy_dense_patterns": ["valid_fraction", "modes", "mass_tv"],
        },
    },
    "seq_minimal_tokens4": {
        "capabilities": {
            "isolates": ["emit_calibrated_discrete_symbols"],
            "exercises": [
                "acquire_multimodal_stream_support",
                "generalize_compositional_discrete_arithmetic",
            ],
        },
        "isolation_metrics": {
            "emit_calibrated_discrete_symbols": ["valid_fraction", "modes", "mass_tv"],
        },
    },
    "seq_minimal_kernel2x2": {
        "capabilities": {
            "isolates": ["generalize_local_spatial_operator_to_unseen_inputs"],
            "exercises": ["acquire_high_entropy_dense_patterns"],
        },
        "isolation_metrics": {
            "generalize_local_spatial_operator_to_unseen_inputs": [
                "heldout_response_rmse",
                "heldout_max_abs_error",
            ],
        },
    },
    "seq_minimal_addition2bit": {
        "capabilities": {
            "isolates": ["generalize_compositional_discrete_arithmetic"],
            "exercises": ["emit_calibrated_discrete_symbols"],
        },
        "isolation_metrics": {
            "generalize_compositional_discrete_arithmetic": [
                "heldout_exact_accuracy",
                "heldout_min_bit_confidence",
            ],
        },
    },
    "seq_minimal_velocity_extrapolation": {
        "capabilities": {
            "isolates": ["extrapolate_unseen_continuous_velocity"],
            "exercises": [
                "disambiguate_short_term_kinematic_state",
                "sustain_closed_loop_geometric_orbit",
            ],
        },
        "isolation_metrics": {
            "extrapolate_unseen_continuous_velocity": [
                "extrapolation_centroid_rmse",
                "extrapolation_speed_error",
                "extrapolation_direction_accuracy",
                "interpolation_centroid_rmse",
            ],
        },
    },
    # --- Gymnasium-Robotics: gym_robotics (5 Tier 2 stretch tasks) ---
    "seq_robotics_fetch_reach": {
        "capabilities": {
            "isolates": ["predict_action_conditioned_continuous_kinematics"],
            "exercises": [],
        },
        "isolation_metrics": {
            "predict_action_conditioned_continuous_kinematics": [
                "position_delta_rmse_m",
                "relative_mse",
                "moving_direction_accuracy",
            ],
        },
    },
    "seq_robotics_fetch_pick_and_place": {
        "capabilities": {
            "isolates": ["predict_coupled_grasp_and_impulsive_contact_motion"],
            "exercises": ["predict_action_conditioned_continuous_kinematics"],
        },
        "isolation_metrics": {
            "predict_coupled_grasp_and_impulsive_contact_motion": [
                "position_delta_rmse_m",
                "relative_mse",
                "moving_direction_accuracy",
            ],
        },
    },
    "seq_robotics_fetch_slide": {
        "capabilities": {
            "isolates": ["predict_coupled_grasp_and_impulsive_contact_motion"],
            "exercises": [
                "predict_action_conditioned_continuous_kinematics",
                "predict_nonprehensile_intermittent_contact_pushing",
            ],
        },
        "isolation_metrics": {
            "predict_coupled_grasp_and_impulsive_contact_motion": [
                "position_delta_rmse_m",
                "relative_mse",
                "moving_direction_accuracy",
            ],
        },
    },
    "seq_robotics_fetch_push": {
        "capabilities": {
            "isolates": ["predict_nonprehensile_intermittent_contact_pushing"],
            "exercises": [
                "predict_action_conditioned_continuous_kinematics",
                "predict_coupled_grasp_and_impulsive_contact_motion",
            ],
        },
        "isolation_metrics": {
            "predict_nonprehensile_intermittent_contact_pushing": [
                "position_delta_rmse_m",
                "relative_mse",
                "moving_direction_accuracy",
            ],
        },
    },
    "seq_robotics_hand_reach": {
        "capabilities": {
            "isolates": ["predict_high_dof_articulated_kinematics"],
            "exercises": ["predict_action_conditioned_continuous_kinematics"],
        },
        "isolation_metrics": {
            "predict_high_dof_articulated_kinematics": [
                "position_delta_rmse_m",
                "relative_mse",
                "moving_direction_accuracy",
            ],
        },
    },
    # --- Closed-loop physical rollout: physical_rollout (1 Tier 3 stretch task) ---
    "seq_rollout_planar_body_closed_loop": {
        "capabilities": {
            "isolates": ["sustain_multi_step_closed_loop_physical_rollout"],
            "exercises": [
                "predict_action_conditioned_continuous_kinematics",
                "predict_nonprehensile_intermittent_contact_pushing",
            ],
        },
        "isolation_metrics": {
            "sustain_multi_step_closed_loop_physical_rollout": [
                "rollout_position_rmse_m",
                "horizon_relative_mse",
                "contact_consistency",
            ],
        },
    },
}


def get_task_capability_binding(task_id: str) -> dict[str, Any]:
    """Return a deep copy of the canonical inline binding for ``task_id``."""
    if task_id not in TASK_CAPABILITIES:
        raise KeyError(f"no canonical capability binding declared for task {task_id!r}")
    return deepcopy(TASK_CAPABILITIES[task_id])


def apply_task_capability_bindings(tasks_dir: Path | str) -> list[Path]:
    """Attach inline ``capabilities`` and ``isolation_metrics`` to task JSON files.

    Preserves all existing execution/evaluation/resource fields byte-identically
    so ``TaskSpec`` fingerprints stay unchanged.
    """
    tasks_dir = Path(tasks_dir)
    updated: list[Path] = []
    for path in sorted(tasks_dir.glob("*.json")):
        task_id = path.stem
        if task_id not in TASK_CAPABILITIES:
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        binding = get_task_capability_binding(task_id)
        doc["capabilities"] = binding["capabilities"]
        doc["isolation_metrics"] = binding["isolation_metrics"]
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
        updated.append(path)
    return updated
