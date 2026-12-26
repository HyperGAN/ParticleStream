"""Torch-free generalized stateful online stream recipes.

This module uses only the Python standard library at import time so HyperGAN
CLI config validation (e.g., ``hypergan validate``) and engine default
resolution remain strictly Torch-free. Torch modules are imported lazily only
inside :meth:`StreamRecipe.make_memory` and
:meth:`StreamRecipe.make_prior_manipulator`.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace as dc_replace
import math
from typing import Any


_DEFAULT_BASE_RECIPE = "unified_v22"
DEFAULT_STREAM_RECIPE = "hybrid_causal_contraction"
DEFAULT_FORGE_CANDIDATE = "online-causal-contraction-v4-hybrid"
PURE_ADVERSARIAL_FORGE_CANDIDATE = "online-causal-contraction-v22-rls-v5-pure"

VALID_MEMORY_KINDS = ("none", "fast_weight", "causal_state")
VALID_PRIOR_MANIPULATORS = (
    "none",
    "vector_feature",
    "vector_gail",
    "vector_causal_contraction",
    "vector_hybrid_causal_contraction",
)
VALID_RFF_UPDATE_MODES = ("delta", "rls")
VALID_RECONSTRUCTION_LOSSES = ("mse", "l1", "binary_cross_entropy", "none")
VALID_SYNC_MODES = ("merge", "master", "local")
VALID_CONTRACTION_MODES = ("off", "clean_d_self_g")
UNSAFE_CONTRACTION_MODES = ("clean_d_self_man", "alt_cond_man")


def _check_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _check_int(name: str, value: Any, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _check_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    min_strict: bool = False,
    max_value: float | None = None,
    max_strict: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if min_value is not None and (out <= min_value if min_strict else out < min_value):
        op = ">" if min_strict else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {value!r}")
    if max_value is not None and (out >= max_value if max_strict else out > max_value):
        op = "<" if max_strict else "<="
        raise ValueError(f"{name} must be {op} {max_value}, got {value!r}")
    return out


def _normalize_positive_ascending_ints(name: str, raw: Any) -> tuple[int, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of strictly ascending positive ints, got {raw!r}")
    out: list[int] = []
    for item in raw:
        val = _check_int(f"{name} entry", item, minimum=1)
        if out and val <= out[-1]:
            raise ValueError(f"{name} must be strictly ascending positive ints, got {raw!r}")
        out.append(val)
    return tuple(out)


def _normalize_positive_floats(name: str, raw: Any) -> tuple[float, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of positive finite floats, got {raw!r}")
    return tuple(_check_float(f"{name} entry", item, min_value=0.0, min_strict=True) for item in raw)


def _normalize_int_tuple(name: str, raw: Any) -> tuple[int, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{name} must be a sequence of ints, got {raw!r}")
    out: list[int] = []
    for item in raw:
        if type(item) is not int:
            raise ValueError(f"{name} entries must be ints, got {item!r}")
        out.append(item)
    return tuple(out)


def _normalize_gate_init_bias(name: str, raw: Any) -> float | tuple[float, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return _check_float(name, raw)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) > 0:
        return tuple(_check_float(f"{name} entry", item) for item in raw)
    raise ValueError(f"{name} must be None, a finite float, or a non-empty sequence of finite floats, got {raw!r}")


def _normalize_overrides(raw: Any) -> tuple[tuple[str, Any], ...]:
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        pairs = [(str(k), v) for k, v in raw.items()]
    else:
        try:
            pairs = [(str(k), v) for k, v in raw]
        except (TypeError, ValueError) as exc:
            raise ValueError("particlegan_overrides must be a mapping or (key, value) pairs") from exc
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("particlegan_overrides keys must be unique")
    return tuple(sorted(pairs, key=lambda item: item[0]))


@dataclass(frozen=True)
class StreamRecipe:
    """Resolved, Torch-free specification for a generalized stateful stream recipe."""

    name: str = DEFAULT_STREAM_RECIPE
    base_recipe: str = "bcap_adam"
    particlegan_overrides: tuple[tuple[str, Any], ...] = (
        ("loss", "hinge"),
        ("prior_lr_mult", 2.0),
        ("prior_reg", 0.0),
        ("prior_regularizer", "none"),
        ("prior_update", "learned"),
    )

    # Functional episode memory settings
    memory_kind: str = "causal_state"
    memory_decay: float = 0.90
    memory_write_lr: float = 0.35
    memory_context_scale: float = 3.0
    memory_velocity_weight: float = 0.5
    memory_diff_threshold: float = 0.0
    memory_contrast_threshold: float = 0.002
    memory_change_threshold: float = 0.04
    memory_association_weight: float = 0.0
    memory_age_horizon: int = 8
    memory_normalize_key: bool = False
    memory_key_gain: float = 0.5
    memory_prev_val_weight: float = 1.0
    memory_center_obs: bool = True
    memory_detach_context: bool = False

    # Generalized batched prior manipulator settings
    prior_manipulator: str = "vector_hybrid_causal_contraction"
    reconstruction_weight: float = 10.0
    reconstruction_loss: str = "mse"
    encoder_seed: int = 0
    feature_scale: float = 2.0
    target_center: float = 0.0
    feature_tolerance: float = 0.15
    context_capacity: int = 64
    context_tolerance: float = 0.25
    context_clip: float = 8.0

    # GAIL core settings (active for "vector_gail" and "vector_hybrid_causal_contraction")
    style_bonus_weight: float = 0.1
    cancel_linear_gan: bool = True
    return_discount: float = 0.99
    advantage_scale: float = 0.25
    policy_entropy_bonus: float = 0.01
    assoc_ridge: float = 0.05
    assoc_forgetting: float = 1.0
    assoc_blend_scale: float = 0.25
    assoc_max_blend: float = 1.0

    # CausalContraction / Unified Frontier Hybrid settings
    contraction_mode: str = "clean_d_self_g"
    contraction_max_p_self: float = 0.75
    contraction_warmup_steps: int = 20
    contraction_ramp_steps: int = 80
    contraction_period: int = 3
    contraction_phases: tuple[int, ...] = (1, 2)
    contraction_clean_prefix_len: int = 1
    contraction_self_g_weight: float = 1.0
    keep_memory_clean: bool = True
    disable_rff_memory: bool = False
    scan_decay: float = 0.5
    drift_decay: float = 0.85
    drift_scale: float = 3.5
    drift_clip: float = 4.0
    reset_jump_ratio: float = 35.0
    rff_update_mode: str = "rls"
    rff_k_wins: tuple[int, ...] = (1,)
    rff_omegas: tuple[float, ...] = (3.5, 4.0)
    rff_d_k: int = 1536
    rff_gamma: float = 0.998
    rls_reg: float = 0.01
    rls_p_cap_mult: float = 10.0
    rls_clamp_recall: bool = False
    rls_var_tau: float = 0.007
    rls_var_power: int = 2
    rls_var_min_leverage: float = 0.5
    differentiable_rff: bool = False
    rff_hit_deadzone: float = 0.25
    rff_hit_full: float = 0.75
    rff_unbias_clamp: float = 1.0
    copy_gate_hidden_dim: int | None = None
    copy_gate_init_bias: float | tuple[float, ...] | None = (1.5, 3.5)
    gate_loss_weight: float = 1.0
    gate_tie_penalty: float = 0.0
    train_copy_drop_prob: float = 0.0
    thermostat_max_drop: float = 0.25
    thermostat_tol: float = 1e-4
    thermostat_drop_threshold: float = 1e-3

    # Stream execution & distributed sync defaults
    online_predict: bool = False
    sync_prior_stats: str = "merge"
    all_gather_prior_stats: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a nonempty string")
        if not isinstance(self.base_recipe, str) or not self.base_recipe.strip():
            raise ValueError("base_recipe must be a nonempty string")
        object.__setattr__(self, "particlegan_overrides", _normalize_overrides(self.particlegan_overrides))

        if self.memory_kind not in VALID_MEMORY_KINDS:
            raise ValueError(f"memory_kind must be one of {VALID_MEMORY_KINDS}, got {self.memory_kind!r}")
        object.__setattr__(self, "memory_decay", _check_float("memory_decay", self.memory_decay, min_value=0.0, max_value=1.0, max_strict=True))
        object.__setattr__(self, "memory_write_lr", _check_float("memory_write_lr", self.memory_write_lr, min_value=0.0))
        object.__setattr__(self, "memory_context_scale", _check_float("memory_context_scale", self.memory_context_scale, min_value=0.0, min_strict=True))
        object.__setattr__(self, "memory_velocity_weight", _check_float("memory_velocity_weight", self.memory_velocity_weight, min_value=0.0))
        object.__setattr__(self, "memory_diff_threshold", _check_float("memory_diff_threshold", self.memory_diff_threshold, min_value=0.0))
        object.__setattr__(self, "memory_contrast_threshold", _check_float("memory_contrast_threshold", self.memory_contrast_threshold, min_value=0.0))
        object.__setattr__(self, "memory_change_threshold", _check_float("memory_change_threshold", self.memory_change_threshold, min_value=0.0))
        object.__setattr__(self, "memory_association_weight", _check_float("memory_association_weight", self.memory_association_weight, min_value=0.0))
        _check_int("memory_age_horizon", self.memory_age_horizon, minimum=1)
        _check_bool("memory_normalize_key", self.memory_normalize_key)
        object.__setattr__(self, "memory_key_gain", _check_float("memory_key_gain", self.memory_key_gain, min_value=0.0, min_strict=True))
        object.__setattr__(self, "memory_prev_val_weight", _check_float("memory_prev_val_weight", self.memory_prev_val_weight, min_value=0.0))
        _check_bool("memory_center_obs", self.memory_center_obs)
        _check_bool("memory_detach_context", self.memory_detach_context)

        if self.prior_manipulator not in VALID_PRIOR_MANIPULATORS:
            raise ValueError(
                f"prior_manipulator must be one of {VALID_PRIOR_MANIPULATORS}, got {self.prior_manipulator!r}"
            )
        object.__setattr__(self, "reconstruction_weight", _check_float("reconstruction_weight", self.reconstruction_weight, min_value=0.0))
        if self.reconstruction_loss not in VALID_RECONSTRUCTION_LOSSES:
            raise ValueError(
                f"reconstruction_loss must be one of {VALID_RECONSTRUCTION_LOSSES}, got {self.reconstruction_loss!r}"
            )
        _check_int("encoder_seed", self.encoder_seed, minimum=0)
        object.__setattr__(self, "feature_scale", _check_float("feature_scale", self.feature_scale, min_value=0.0, min_strict=True))
        object.__setattr__(self, "target_center", _check_float("target_center", self.target_center))
        object.__setattr__(self, "feature_tolerance", _check_float("feature_tolerance", self.feature_tolerance, min_value=0.0))
        _check_int("context_capacity", self.context_capacity, minimum=1)
        object.__setattr__(self, "context_tolerance", _check_float("context_tolerance", self.context_tolerance, min_value=0.0))
        object.__setattr__(self, "context_clip", _check_float("context_clip", self.context_clip, min_value=0.0, min_strict=True))

        object.__setattr__(self, "style_bonus_weight", _check_float("style_bonus_weight", self.style_bonus_weight, min_value=0.0))
        _check_bool("cancel_linear_gan", self.cancel_linear_gan)
        if (
            self.prior_manipulator in ("vector_gail", "vector_hybrid_causal_contraction")
            and self.cancel_linear_gan
            and self.reconstruction_weight <= 0.0
        ):
            raise ValueError("cancel_linear_gan=True requires positive reconstruction_weight")
        object.__setattr__(self, "return_discount", _check_float("return_discount", self.return_discount, min_value=0.0, max_value=1.0, max_strict=True))
        object.__setattr__(self, "advantage_scale", _check_float("advantage_scale", self.advantage_scale, min_value=0.0, max_value=1.0, max_strict=True))
        object.__setattr__(self, "policy_entropy_bonus", _check_float("policy_entropy_bonus", self.policy_entropy_bonus, min_value=0.0, max_value=0.5))
        object.__setattr__(self, "assoc_ridge", _check_float("assoc_ridge", self.assoc_ridge, min_value=0.0))
        object.__setattr__(self, "assoc_forgetting", _check_float("assoc_forgetting", self.assoc_forgetting, min_value=0.0, min_strict=True, max_value=1.0))
        object.__setattr__(self, "assoc_blend_scale", _check_float("assoc_blend_scale", self.assoc_blend_scale, min_value=0.0, min_strict=True))
        object.__setattr__(self, "assoc_max_blend", _check_float("assoc_max_blend", self.assoc_max_blend, min_value=0.0, max_value=1.0))

        if self.contraction_mode in UNSAFE_CONTRACTION_MODES:
            raise ValueError(
                f"Unsafe contraction_mode {self.contraction_mode!r} is rejected; "
                f"choose from {VALID_CONTRACTION_MODES}"
            )
        if self.contraction_mode not in VALID_CONTRACTION_MODES:
            raise ValueError(
                f"contraction_mode must be one of {VALID_CONTRACTION_MODES}, got {self.contraction_mode!r}"
            )
        object.__setattr__(self, "contraction_max_p_self", _check_float("contraction_max_p_self", self.contraction_max_p_self, min_value=0.0, max_value=1.0))
        _check_int("contraction_warmup_steps", self.contraction_warmup_steps, minimum=0)
        _check_int("contraction_ramp_steps", self.contraction_ramp_steps, minimum=0)
        _check_int("contraction_period", self.contraction_period, minimum=1)
        object.__setattr__(self, "contraction_phases", _normalize_int_tuple("contraction_phases", self.contraction_phases))
        _check_int("contraction_clean_prefix_len", self.contraction_clean_prefix_len, minimum=0)
        object.__setattr__(self, "contraction_self_g_weight", _check_float("contraction_self_g_weight", self.contraction_self_g_weight, min_value=0.0))
        _check_bool("keep_memory_clean", self.keep_memory_clean)
        _check_bool("disable_rff_memory", self.disable_rff_memory)
        object.__setattr__(self, "scan_decay", _check_float("scan_decay", self.scan_decay, min_value=0.0, max_value=1.0))
        object.__setattr__(self, "drift_decay", _check_float("drift_decay", self.drift_decay, min_value=0.0, max_value=1.0))
        object.__setattr__(self, "drift_scale", _check_float("drift_scale", self.drift_scale, min_value=0.0))
        object.__setattr__(self, "drift_clip", _check_float("drift_clip", self.drift_clip, min_value=0.0, min_strict=True))
        object.__setattr__(self, "reset_jump_ratio", _check_float("reset_jump_ratio", self.reset_jump_ratio, min_value=0.0, min_strict=True))
        if self.rff_update_mode not in VALID_RFF_UPDATE_MODES:
            raise ValueError(f"rff_update_mode must be one of {VALID_RFF_UPDATE_MODES}, got {self.rff_update_mode!r}")
        object.__setattr__(self, "rff_k_wins", _normalize_positive_ascending_ints("rff_k_wins", self.rff_k_wins))
        object.__setattr__(self, "rff_omegas", _normalize_positive_floats("rff_omegas", self.rff_omegas))
        _check_int("rff_d_k", self.rff_d_k, minimum=1)
        object.__setattr__(self, "rff_gamma", _check_float("rff_gamma", self.rff_gamma, min_value=0.0, max_value=1.0))
        object.__setattr__(self, "rls_reg", _check_float("rls_reg", self.rls_reg, min_value=0.0, min_strict=True))
        object.__setattr__(self, "rls_p_cap_mult", _check_float("rls_p_cap_mult", self.rls_p_cap_mult, min_value=1.0))
        _check_bool("rls_clamp_recall", self.rls_clamp_recall)
        object.__setattr__(self, "rls_var_tau", _check_float("rls_var_tau", self.rls_var_tau, min_value=0.0))
        _check_int("rls_var_power", self.rls_var_power, minimum=1)
        object.__setattr__(self, "rls_var_min_leverage", _check_float("rls_var_min_leverage", self.rls_var_min_leverage, min_value=0.0, max_value=1.0))
        uses_rls = self.prior_manipulator == "vector_hybrid_causal_contraction" or (
            self.prior_manipulator == "vector_causal_contraction" and self.rff_update_mode == "rls"
        )
        if uses_rls:
            if self.rff_d_k < 2 or self.rff_d_k % 2 != 0:
                raise ValueError(f"rff_d_k must be an even integer >= 2 for RLS mode, got {self.rff_d_k!r}")
            if self.rff_gamma <= 0.0:
                raise ValueError(f"rff_gamma must be > 0.0 for RLS mode, got {self.rff_gamma!r}")
        _check_bool("differentiable_rff", self.differentiable_rff)
        object.__setattr__(self, "rff_hit_deadzone", _check_float("rff_hit_deadzone", self.rff_hit_deadzone, min_value=0.0, max_value=1.0))
        object.__setattr__(self, "rff_hit_full", _check_float("rff_hit_full", self.rff_hit_full, min_value=self.rff_hit_deadzone, max_value=1.0))
        object.__setattr__(self, "rff_unbias_clamp", _check_float("rff_unbias_clamp", self.rff_unbias_clamp, min_value=0.0, min_strict=True))
        if self.copy_gate_hidden_dim is not None:
            _check_int("copy_gate_hidden_dim", self.copy_gate_hidden_dim, minimum=1)
        object.__setattr__(self, "copy_gate_init_bias", _normalize_gate_init_bias("copy_gate_init_bias", self.copy_gate_init_bias))
        object.__setattr__(self, "gate_loss_weight", _check_float("gate_loss_weight", self.gate_loss_weight, min_value=0.0))
        object.__setattr__(self, "gate_tie_penalty", _check_float("gate_tie_penalty", self.gate_tie_penalty, min_value=0.0))
        object.__setattr__(self, "train_copy_drop_prob", _check_float("train_copy_drop_prob", self.train_copy_drop_prob, min_value=0.0, max_value=1.0))
        object.__setattr__(self, "thermostat_max_drop", _check_float("thermostat_max_drop", self.thermostat_max_drop, min_value=0.0, max_value=1.0))
        object.__setattr__(self, "thermostat_tol", _check_float("thermostat_tol", self.thermostat_tol, min_value=0.0))
        object.__setattr__(self, "thermostat_drop_threshold", _check_float("thermostat_drop_threshold", self.thermostat_drop_threshold, min_value=0.0))

        if self.prior_manipulator == "vector_causal_contraction":
            if self.reconstruction_loss != "none" or self.reconstruction_weight != 0.0:
                raise ValueError(
                    "vector_causal_contraction is strictly pure-adversarial: "
                    "reconstruction_loss must be 'none' and reconstruction_weight must be 0.0"
                )

        _check_bool("online_predict", self.online_predict)
        if self.sync_prior_stats not in VALID_SYNC_MODES:
            raise ValueError(f"sync_prior_stats must be one of {VALID_SYNC_MODES}, got {self.sync_prior_stats!r}")
        _check_bool("all_gather_prior_stats", self.all_gather_prior_stats)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary of every resolved recipe field."""
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if f.name == "particlegan_overrides":
                out[f.name] = dict(val)
            elif f.name in ("contraction_phases", "rff_k_wins", "rff_omegas"):
                out[f.name] = list(val)
            elif f.name == "copy_gate_init_bias" and isinstance(val, tuple):
                out[f.name] = list(val)
            else:
                out[f.name] = val
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StreamRecipe":
        """Restore a StreamRecipe from a saved mapping."""
        if not isinstance(data, Mapping):
            raise TypeError("saved stream recipe fields must be a mapping")
        declared = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - declared
        if unknown:
            raise TypeError(f"Unknown StreamRecipe field(s): {', '.join(sorted(unknown))}")
        return cls(**dict(data))

    def replace(self, **overrides: Any) -> "StreamRecipe":
        """Return a validated copy with selected fields replaced."""
        if "particlegan_overrides" in overrides:
            overrides = dict(overrides)
            overrides["particlegan_overrides"] = _normalize_overrides(overrides["particlegan_overrides"])
        return dc_replace(self, **overrides)

    def memory_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for constructing the configured functional memory module."""
        if self.memory_kind == "none":
            return {}
        if self.memory_kind == "fast_weight":
            return {
                "decay": self.memory_decay,
                "write_lr": self.memory_write_lr,
                "context_scale": self.memory_context_scale,
                "velocity_weight": self.memory_velocity_weight,
                "association_weight": self.memory_association_weight,
                "diff_threshold": self.memory_diff_threshold,
                "normalize_key": self.memory_normalize_key,
                "detach_context": self.memory_detach_context,
            }
        return {
            "decay": self.memory_decay,
            "write_lr": self.memory_write_lr,
            "contrast_threshold": self.memory_contrast_threshold,
            "change_threshold": self.memory_change_threshold,
            "context_scale": self.memory_context_scale,
            "association_weight": self.memory_association_weight,
            "age_horizon": self.memory_age_horizon,
            "normalize_key": self.memory_normalize_key,
            "key_gain": self.memory_key_gain,
            "prev_val_weight": self.memory_prev_val_weight,
            "center_obs": self.memory_center_obs,
            "detach_context": self.memory_detach_context,
        }

    def prior_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for constructing the configured vector prior manipulator."""
        if self.prior_manipulator == "none":
            return {}
        if self.prior_manipulator == "vector_causal_contraction":
            return {
                "encoder_seed": self.encoder_seed,
                "context_clip": self.context_clip,
                "disable_memory": self.disable_rff_memory,
                "scan_decay": self.scan_decay,
                "drift_decay": self.drift_decay,
                "drift_scale": self.drift_scale,
                "drift_clip": self.drift_clip,
                "rff_update_mode": self.rff_update_mode,
                "rff_k_wins": self.rff_k_wins,
                "rff_omegas": self.rff_omegas,
                "rff_d_k": self.rff_d_k,
                "rff_gamma": self.rff_gamma,
                "rls_reg": self.rls_reg,
                "rls_p_cap_mult": self.rls_p_cap_mult,
                "rls_clamp_recall": self.rls_clamp_recall,
                "rls_var_tau": self.rls_var_tau,
                "rls_var_power": self.rls_var_power,
                "rls_var_min_leverage": self.rls_var_min_leverage,
                "value_center": self.target_center,
                "differentiable_rff": self.differentiable_rff,
                "hit_deadzone": self.rff_hit_deadzone,
                "hit_full": self.rff_hit_full,
                "unbias_clamp": self.rff_unbias_clamp,
                "gate_hidden_dim": self.copy_gate_hidden_dim,
                "gate_init_bias": self.copy_gate_init_bias,
                "train_copy_drop_prob": self.train_copy_drop_prob,
                "thermostat_max_drop": self.thermostat_max_drop,
                "thermostat_tol": self.thermostat_tol,
                "thermostat_drop_threshold": self.thermostat_drop_threshold,
                "contraction_mode": self.contraction_mode,
                "contraction_max_p_self": self.contraction_max_p_self,
                "contraction_warmup_steps": self.contraction_warmup_steps,
                "contraction_ramp_steps": self.contraction_ramp_steps,
                "contraction_period": self.contraction_period,
                "contraction_phases": self.contraction_phases,
                "contraction_clean_prefix_len": self.contraction_clean_prefix_len,
                "contraction_self_g_weight": self.contraction_self_g_weight,
                "keep_memory_clean": self.keep_memory_clean,
            }
        base = {
            "reconstruction_weight": self.reconstruction_weight,
            "reconstruction_loss": self.reconstruction_loss,
            "encoder_seed": self.encoder_seed,
            "feature_scale": self.feature_scale,
            "target_center": self.target_center,
            "feature_tolerance": self.feature_tolerance,
            "context_capacity": self.context_capacity,
            "context_tolerance": self.context_tolerance,
            "context_clip": self.context_clip,
        }
        if self.prior_manipulator in ("vector_gail", "vector_hybrid_causal_contraction"):
            base.update(
                style_bonus_weight=self.style_bonus_weight,
                cancel_linear_gan=self.cancel_linear_gan,
                return_discount=self.return_discount,
                advantage_scale=self.advantage_scale,
                policy_entropy_bonus=self.policy_entropy_bonus,
                assoc_ridge=self.assoc_ridge,
                assoc_forgetting=self.assoc_forgetting,
                assoc_blend_scale=self.assoc_blend_scale,
                assoc_max_blend=self.assoc_max_blend,
            )
        if self.prior_manipulator == "vector_hybrid_causal_contraction":
            base.update(
                disable_memory=self.disable_rff_memory,
                rff_omegas=self.rff_omegas,
                rff_d_k=self.rff_d_k,
                rff_gamma=self.rff_gamma,
                rls_reg=self.rls_reg,
                rls_p_cap_mult=self.rls_p_cap_mult,
                rls_clamp_recall=self.rls_clamp_recall,
                rls_var_tau=self.rls_var_tau,
                rls_var_power=self.rls_var_power,
                rls_var_min_leverage=self.rls_var_min_leverage,
                hit_deadzone=self.rff_hit_deadzone,
                hit_full=self.rff_hit_full,
                unbias_clamp=self.rff_unbias_clamp,
                gate_hidden_dim=self.copy_gate_hidden_dim,
                gate_init_bias=self.copy_gate_init_bias,
                gate_loss_weight=self.gate_loss_weight,
                gate_tie_penalty=self.gate_tie_penalty,
                drift_decay=self.drift_decay,
                drift_scale=self.drift_scale,
                drift_clip=self.drift_clip,
                reset_jump_ratio=self.reset_jump_ratio,
                contraction_mode=self.contraction_mode,
                contraction_warmup_steps=self.contraction_warmup_steps,
                contraction_ramp_steps=self.contraction_ramp_steps,
                contraction_max_p_self=self.contraction_max_p_self,
                contraction_period=self.contraction_period,
                contraction_phases=self.contraction_phases,
                contraction_clean_prefix_len=self.contraction_clean_prefix_len,
                keep_memory_clean=self.keep_memory_clean,
            )
        return base

    def make_memory(self, obs_dim: int, context_dim: int):
        """Instantiate the configured functional memory module (imports Torch lazily)."""
        if self.memory_kind == "none":
            return None
        from .functional_memory import FunctionalCausalStateMemory, FunctionalFastWeightMemory

        if self.memory_kind == "fast_weight":
            return FunctionalFastWeightMemory(obs_dim, context_dim, **self.memory_kwargs())
        return FunctionalCausalStateMemory(obs_dim, context_dim, **self.memory_kwargs())

    def make_prior_manipulator(self, *, target_dim: int | None = None, context_dim: int = 0):
        """Instantiate the configured batched prior manipulator (imports Torch lazily)."""
        if self.prior_manipulator == "none":
            return None
        from .vector_priors import (
            VectorCausalContractionPrior,
            VectorFeatureConditionalPrior,
            VectorGAILConditionalPrior,
            VectorHybridCausalContractionPrior,
        )

        kwargs = self.prior_kwargs()
        kwargs["target_dim"] = target_dim
        kwargs["context_dim"] = context_dim
        if self.prior_manipulator == "vector_feature":
            return VectorFeatureConditionalPrior(**kwargs)
        if self.prior_manipulator == "vector_causal_contraction":
            return VectorCausalContractionPrior(**kwargs)
        if self.prior_manipulator == "vector_hybrid_causal_contraction":
            return VectorHybridCausalContractionPrior(**kwargs)
        return VectorGAILConditionalPrior(**kwargs)


_LEGACY_STREAM_DEFAULTS: dict[str, Any] = {
    "particlegan_overrides": (),
    "memory_contrast_threshold": 0.03,
    "memory_association_weight": 0.125,
    "memory_normalize_key": True,
    "memory_prev_val_weight": 0.0,
    "prior_manipulator": "none",
    "cancel_linear_gan": False,
    "contraction_warmup_steps": 80,
    "contraction_ramp_steps": 160,
    "contraction_period": 6,
    "contraction_phases": (2, 4),
    "drift_scale": 0.25,
    "rff_update_mode": "delta",
    "rff_omegas": (1.5, 3.5),
    "rff_d_k": 512,
    "rff_gamma": 0.999,
    "rls_var_tau": 0.0,
    "rff_hit_full": 0.80,
    "rff_unbias_clamp": 0.85,
    "copy_gate_init_bias": None,
}


_STREAM_PRESETS: dict[str, dict[str, Any]] = {
    "hybrid_causal_contraction": {
        "name": "hybrid_causal_contraction",
        "base_recipe": "bcap_adam",
        "particlegan_overrides": {
            "loss": "hinge",
            "prior_update": "learned",
            "prior_regularizer": "none",
            "prior_reg": 0.0,
            "prior_lr_mult": 2.0,
        },
        "memory_kind": "causal_state",
        "memory_normalize_key": False,
        "memory_contrast_threshold": 0.002,
        "memory_prev_val_weight": 1.0,
        "memory_association_weight": 0.0,
        "prior_manipulator": "vector_hybrid_causal_contraction",
        "reconstruction_weight": 10.0,
        "reconstruction_loss": "mse",
        "style_bonus_weight": 0.1,
        "cancel_linear_gan": True,
        "return_discount": 0.99,
        "advantage_scale": 0.25,
        "policy_entropy_bonus": 0.01,
        "assoc_ridge": 0.05,
        "contraction_mode": "clean_d_self_g",
        "contraction_max_p_self": 0.75,
        "contraction_warmup_steps": 20,
        "contraction_ramp_steps": 80,
        "contraction_period": 3,
        "contraction_phases": (1, 2),
        "contraction_clean_prefix_len": 1,
        "keep_memory_clean": True,
        "disable_rff_memory": False,
        "drift_decay": 0.85,
        "drift_scale": 3.5,
        "drift_clip": 4.0,
        "reset_jump_ratio": 35.0,
        "rff_update_mode": "rls",
        "rff_k_wins": (1,),
        "rff_omegas": (3.5, 4.0),
        "rff_d_k": 1536,
        "rff_gamma": 0.998,
        "rls_reg": 0.01,
        "rls_p_cap_mult": 10.0,
        "rls_clamp_recall": False,
        "rls_var_tau": 0.007,
        "rls_var_power": 2,
        "rls_var_min_leverage": 0.5,
        "rff_hit_deadzone": 0.25,
        "rff_hit_full": 0.75,
        "rff_unbias_clamp": 1.0,
        "copy_gate_init_bias": (1.5, 3.5),
        "gate_loss_weight": 1.0,
        "gate_tie_penalty": 0.0,
    },
    "causal_contraction_v4_pure": {
        "name": "causal_contraction_v4_pure",
        "base_recipe": _DEFAULT_BASE_RECIPE,
        "particlegan_overrides": {
            "input_noise_anneal_end": 1.0,
            "input_noise_std": 1e-6,
            "prior_update": "learned",
        },
        "memory_kind": "causal_state",
        "memory_normalize_key": False,
        "memory_contrast_threshold": 0.002,
        "memory_prev_val_weight": 1.0,
        "memory_association_weight": 0.0,
        "prior_manipulator": "vector_causal_contraction",
        "reconstruction_weight": 0.0,
        "reconstruction_loss": "none",
        "cancel_linear_gan": False,
        "contraction_mode": "clean_d_self_g",
        "contraction_max_p_self": 0.75,
        "contraction_warmup_steps": 40,
        "contraction_ramp_steps": 80,
        "contraction_period": 3,
        "contraction_phases": (1, 2),
        "contraction_clean_prefix_len": 1,
        "contraction_self_g_weight": 1.0,
        "keep_memory_clean": True,
        "disable_rff_memory": False,
        "scan_decay": 0.5,
        "drift_decay": 0.85,
        "drift_scale": 3.5,
        "drift_clip": 4.0,
        "reset_jump_ratio": 35.0,
        "rff_update_mode": "rls",
        "rff_k_wins": (1,),
        "rff_omegas": (3.5, 4.0),
        "rff_d_k": 1536,
        "rff_gamma": 0.998,
        "rls_reg": 0.01,
        "rls_p_cap_mult": 10.0,
        "rls_clamp_recall": False,
        "rls_var_tau": 0.007,
        "rls_var_power": 2,
        "rls_var_min_leverage": 0.5,
        "rff_hit_deadzone": 0.25,
        "rff_hit_full": 0.80,
        "rff_unbias_clamp": 1.0,
        "copy_gate_init_bias": (-1.5, -0.5),
        "train_copy_drop_prob": 0.2,
        "thermostat_max_drop": 0.25,
    },
    "causal_contraction_v5_pure": {
        "name": "causal_contraction_v5_pure",
        "base_recipe": _DEFAULT_BASE_RECIPE,
        "particlegan_overrides": {
            "input_noise_anneal_end": 1.0,
            "input_noise_std": 1e-6,
            "prior_update": "learned",
        },
        "memory_kind": "causal_state",
        "memory_normalize_key": False,
        "memory_contrast_threshold": 0.002,
        "memory_prev_val_weight": 1.0,
        "memory_association_weight": 0.0,
        "prior_manipulator": "vector_causal_contraction",
        "reconstruction_weight": 0.0,
        "reconstruction_loss": "none",
        "cancel_linear_gan": False,
        "contraction_mode": "clean_d_self_g",
        "contraction_max_p_self": 0.75,
        "contraction_warmup_steps": 40,
        "contraction_ramp_steps": 80,
        "contraction_period": 3,
        "contraction_phases": (1, 2),
        "contraction_clean_prefix_len": 1,
        "contraction_self_g_weight": 1.0,
        "keep_memory_clean": True,
        "disable_rff_memory": False,
        "scan_decay": 0.5,
        "drift_decay": 0.85,
        "drift_scale": 3.5,
        "drift_clip": 4.0,
        "reset_jump_ratio": 35.0,
        "rff_update_mode": "rls",
        "rff_k_wins": (1,),
        "rff_omegas": (3.5, 4.0),
        "rff_d_k": 1536,
        "rff_gamma": 0.998,
        "rls_reg": 0.01,
        "rls_p_cap_mult": 10.0,
        "rls_clamp_recall": False,
        "rls_var_tau": 0.007,
        "rls_var_power": 2,
        "rls_var_min_leverage": 0.5,
        "rff_hit_deadzone": 0.25,
        "rff_hit_full": 0.80,
        "rff_unbias_clamp": 1.0,
        "copy_gate_init_bias": (-0.5, 0.5),
        "train_copy_drop_prob": 0.3,
        "thermostat_max_drop": 0.25,
    },
    "stateful_bcap": {
        **_LEGACY_STREAM_DEFAULTS,
        "name": "stateful_bcap",
        "base_recipe": "bcap",
        "memory_kind": "causal_state",
        "prior_manipulator": "none",
    },
    "stateful_bcap_adam": {
        **_LEGACY_STREAM_DEFAULTS,
        "name": "stateful_bcap_adam",
        "base_recipe": "bcap_adam",
        "memory_kind": "causal_state",
        "prior_manipulator": "none",
    },
    "feature_prior": {
        **_LEGACY_STREAM_DEFAULTS,
        "name": "feature_prior",
        "base_recipe": _DEFAULT_BASE_RECIPE,
        "memory_kind": "causal_state",
        "prior_manipulator": "vector_feature",
        "reconstruction_weight": 10.0,
        "reconstruction_loss": "mse",
    },
    "gail_core": {
        **_LEGACY_STREAM_DEFAULTS,
        "name": "gail_core",
        "base_recipe": _DEFAULT_BASE_RECIPE,
        "memory_kind": "causal_state",
        "prior_manipulator": "vector_gail",
        "reconstruction_weight": 10.0,
        "reconstruction_loss": "mse",
        "style_bonus_weight": 0.1,
        "cancel_linear_gan": False,
        "return_discount": 0.99,
        "advantage_scale": 0.25,
        "policy_entropy_bonus": 0.01,
        "assoc_ridge": 0.05,
    },
    "causal_contraction": {
        **_LEGACY_STREAM_DEFAULTS,
        "name": "causal_contraction",
        "base_recipe": _DEFAULT_BASE_RECIPE,
        "memory_kind": "causal_state",
        "memory_normalize_key": False,
        "memory_contrast_threshold": 0.002,
        "memory_prev_val_weight": 1.0,
        "prior_manipulator": "vector_causal_contraction",
        "reconstruction_weight": 0.0,
        "reconstruction_loss": "none",
        "contraction_mode": "clean_d_self_g",
        "contraction_max_p_self": 0.75,
        "contraction_warmup_steps": 80,
        "contraction_ramp_steps": 160,
        "contraction_period": 6,
        "contraction_phases": (2, 4),
        "contraction_clean_prefix_len": 1,
        "contraction_self_g_weight": 1.0,
        "keep_memory_clean": True,
        "disable_rff_memory": False,
        "scan_decay": 0.5,
        "drift_decay": 0.85,
        "drift_scale": 0.25,
        "rff_update_mode": "delta",
        "rff_k_wins": (1,),
        "rff_omegas": (1.5, 3.5),
        "rff_d_k": 512,
        "rff_gamma": 0.999,
        "rff_hit_deadzone": 0.25,
        "rff_hit_full": 0.80,
        "rff_unbias_clamp": 0.85,
        "thermostat_max_drop": 0.25,
    },
    "gail_hinge": {
        **_LEGACY_STREAM_DEFAULTS,
        "name": "gail_hinge",
        "base_recipe": "bcap_adam",
        "particlegan_overrides": {"loss": "hinge"},
        "memory_kind": "causal_state",
        "prior_manipulator": "vector_gail",
        "reconstruction_weight": 10.0,
        "reconstruction_loss": "mse",
        "style_bonus_weight": 0.1,
        "cancel_linear_gan": True,
        "return_discount": 0.99,
        "advantage_scale": 0.25,
        "policy_entropy_bonus": 0.01,
        "assoc_ridge": 0.05,
    },
}

for _base in ("unified_v20", "unified_v21", "unified_v22"):
    _STREAM_PRESETS[f"stateful_{_base}"] = {
        **_LEGACY_STREAM_DEFAULTS,
        "name": f"stateful_{_base}",
        "base_recipe": _base,
        "memory_kind": "causal_state",
    }
    _STREAM_PRESETS[f"fast_weight_{_base}"] = {
        **_LEGACY_STREAM_DEFAULTS,
        "name": f"fast_weight_{_base}",
        "base_recipe": _base,
        "memory_kind": "fast_weight",
        "memory_context_scale": 1.0,
        "memory_association_weight": 0.25,
    }


def list_stream_recipes() -> tuple[str, ...]:
    """Return all registered stream recipe preset names in sorted order (Torch-free)."""
    return tuple(sorted(_STREAM_PRESETS))


def get_stream_recipe(preset: str = DEFAULT_STREAM_RECIPE, **overrides: Any) -> StreamRecipe:
    """Resolve and validate a named stream recipe with optional field overrides (Torch-free)."""
    if not isinstance(preset, str) or preset not in _STREAM_PRESETS:
        raise KeyError(
            f"Unknown stream recipe preset {preset!r}; choose from {', '.join(list_stream_recipes())}"
        )
    merged = dict(_STREAM_PRESETS[preset])
    if "particlegan_overrides" in overrides and "particlegan_overrides" in merged:
        base_ov = dict(merged["particlegan_overrides"])
        extra_ov = dict(_normalize_overrides(overrides["particlegan_overrides"]))
        base_ov.update(extra_ov)
        overrides = dict(overrides)
        overrides["particlegan_overrides"] = base_ov
    merged.update(overrides)
    return StreamRecipe.from_dict(merged)


def get_stream_recipe_fields(preset: str = DEFAULT_STREAM_RECIPE, **overrides: Any) -> dict[str, Any]:
    """Resolve a named stream recipe to a JSON-serializable dict without importing Torch."""
    return get_stream_recipe(preset, **overrides).to_dict()


__all__ = [
    "DEFAULT_FORGE_CANDIDATE",
    "DEFAULT_STREAM_RECIPE",
    "PURE_ADVERSARIAL_FORGE_CANDIDATE",
    "UNSAFE_CONTRACTION_MODES",
    "VALID_CONTRACTION_MODES",
    "VALID_MEMORY_KINDS",
    "VALID_PRIOR_MANIPULATORS",
    "VALID_RECONSTRUCTION_LOSSES",
    "VALID_RFF_UPDATE_MODES",
    "VALID_SYNC_MODES",
    "StreamRecipe",
    "get_stream_recipe",
    "get_stream_recipe_fields",
    "list_stream_recipes",
]
