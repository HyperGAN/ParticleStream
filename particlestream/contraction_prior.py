"""Pure-adversarial causal contraction prior composing PR #49 primitives for batch_size=1 Forge.

Composes all four strictly zero-norm, zero-softmax, zero-auxiliary-loss primitives for
strict single-arrival (``batch_size=1``, ``replay_policy="none"``, ``rehearsal_batch=0``)
ParticleStream Forge world modeling under ``particlegan==0.20.0`` ``unified_v22``:

1. **Primitive 1 (:mod:`particlestream.causal_scan`)**: Detached causal episode drift
   accumulator updated via :func:`causal_decay_reset_scan` with automatic causal
   discontinuity reset detection, integrating detached target residuals
   ``err = fake_d - real`` projected into context coordinates via either a fixed seeded
   orthonormal map (``drift_proj_mode="orthogonal"``) or an online zero-norm bounded-gain
   Delta-Rule tangent map learned causally from compressed target summaries to context
   increments (``drift_proj_mode="tangent"``). Stores zero raw frames.
2. **Primitive 2 (:mod:`particlestream.rff_memory`)**: Multi-scale bank of ``H``
   hetero-associative :class:`MultiScaleRFFDeltaMemory` modules (``k_wins=(1,)``,
   ``differentiable=False``) queried in strictly read-only mode during serving, evaluation,
   and ``postprocess_generated``, and written strictly post-commit on clean
   ``(ctx_clean -> real_target - value_center)`` pairs via the ``T == 1`` fast path with
   exact ``tail = ctx_clean, tail_len = 1`` alignment (zero off-by-one lag, zero eval
   mutation, ``keep_memory_clean=True``).
3. **Primitive 3 (:mod:`particlestream.copy_gate`)**: :class:`StickBreakingCopyGate`
   blending ``p_head`` with bounded debiased multi-scale recalls in descending scale
   priority (fine ``omega`` overrides coarse ``omega``, convex loop gain ``<= 1.0``,
   bit-exact ``p_head`` on miss / ``disable_memory=True`` / ``context_dim == 0``),
   paired with :class:`SelfRegulatingDiracThermostat` active strictly during training
   generator steps and exact identity during evaluation. Gate weights train purely
   adversarially inside ``unified_v22``'s ``opt_g`` with ``penalty_weight=0.0``.
4. **Primitive 4 (:mod:`particlestream.rollout_contraction`)**:
   :class:`CausalSelfFeedContraction` with :class:`RolloutContractionSchedule`
   (``mode="clean_d_self_g"`` or ``"off"``). Critic steps (``_phase == 1``) ALWAYS
   execute strictly on clean context ``(real | ctx_clean)`` vs ``(fake_d_clean | ctx_clean)``.
   On scheduled generator steps (``_phase == 2``), feeds causally drifted ``ctx_self``
   into ``G`` and :class:`StickBreakingCopyGate` while keeping ``D`` anchored on
   ``ctx_clean``, then restores ``G.active_context = ctx_clean`` immediately after
   generation. Disabled automatically in ``.eval()``.
"""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .causal_scan import causal_decay_reset_scan
from .copy_gate import (
    SelfRegulatingDiracThermostat,
    StickBreakingCopyGate,
    compute_rff_gate_and_est,
)
from .rff_memory import MultiScaleRFFDeltaMemory, rff_match_features
from .rollout_contraction import (
    CausalSelfFeedContraction,
    RolloutContractionSchedule,
    should_run_self_feed,
)
from .transport import CompetitiveReconstruction

__all__ = ["CausalContractionPrior"]

_PRIMITIVE_SOURCE_FILES: tuple[str, ...] = (
    "contraction_prior.py",
    "causal_scan.py",
    "rff_memory.py",
    "copy_gate.py",
    "rollout_contraction.py",
)

_SOURCE_SHA256_CACHE: dict[str, str] | None = None


def _source_sha256_manifest() -> dict[str, str]:
    """Return SHA-256 hex digests for ``contraction_prior.py`` and all 4 PR #49 primitives."""
    global _SOURCE_SHA256_CACHE
    if _SOURCE_SHA256_CACHE is None:
        pkg_dir = Path(__file__).resolve().parent
        _SOURCE_SHA256_CACHE = {
            name: hashlib.sha256((pkg_dir / name).read_bytes()).hexdigest()
            for name in _PRIMITIVE_SOURCE_FILES
        }
    return dict(_SOURCE_SHA256_CACHE)


def _check_int(name: str, value: Any, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _check_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    min_strict: bool = False,
    max_value: float | None = None,
    max_strict: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    out = float(value)
    if min_value is not None and (out <= min_value if min_strict else out < min_value):
        op = ">" if min_strict else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {value!r}")
    if max_value is not None and (out >= max_value if max_strict else out > max_value):
        op = "<" if max_strict else "<="
        raise ValueError(f"{name} must be {op} {max_value}, got {value!r}")
    return out


def _validate_rff_omegas(rff_omegas: Sequence[float]) -> list[float]:
    if isinstance(rff_omegas, (str, bytes)) or not isinstance(rff_omegas, Sequence) or len(rff_omegas) == 0:
        raise ValueError(f"rff_omegas must be a non-empty ascending sequence of positive floats, got {rff_omegas!r}")
    parsed: list[float] = []
    for idx, val in enumerate(rff_omegas):
        w = _check_finite_float(f"rff_omegas[{idx}]", val, min_value=0.0, min_strict=True)
        if parsed and w < parsed[-1]:
            raise ValueError(f"rff_omegas must be in ascending order (coarse -> fine), got {rff_omegas!r}")
        parsed.append(w)
    return parsed


def _validate_phases(phases: Sequence[int]) -> list[int]:
    if isinstance(phases, (str, bytes)) or not isinstance(phases, Sequence):
        raise ValueError(f"contraction_phases must be a sequence of ints, got {phases!r}")
    out: list[int] = []
    for idx, val in enumerate(phases):
        if type(val) is not int:
            raise ValueError(f"contraction_phases[{idx}] must be an int, got {val!r}")
        out.append(val)
    return out


def _make_orthonormal_projection(out_dim: int, in_dim: int, seed: int) -> torch.Tensor:
    """Construct a deterministic seeded CPU orthonormal projection [out_dim, in_dim] without norms."""
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        if in_dim >= out_dim:
            raw = torch.randn((in_dim, out_dim), generator=gen, dtype=torch.float64)
            q_mat, r_mat = torch.linalg.qr(raw, mode="reduced")
            signs = torch.where(torch.diagonal(r_mat) >= 0.0, 1.0, -1.0)
            proj = (q_mat * signs.unsqueeze(0)).t()
        else:
            raw = torch.randn((out_dim, in_dim), generator=gen, dtype=torch.float64)
            q_mat, r_mat = torch.linalg.qr(raw, mode="reduced")
            signs = torch.where(torch.diagonal(r_mat) >= 0.0, 1.0, -1.0)
            proj = q_mat * signs.unsqueeze(0)
        return proj.to(dtype=torch.float32).contiguous()


def _make_orthogonal_rff_weights(
    num_freqs: int,
    in_dim: int,
    omega: float,
    seed: int,
) -> torch.Tensor:
    """Construct seeded orthogonal Gaussian RFF frequencies [num_freqs, in_dim] without norms."""
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        blocks: list[torch.Tensor] = []
        n_blocks = (num_freqs + in_dim - 1) // in_dim
        scale = omega / math.sqrt(float(in_dim))
        for _ in range(n_blocks):
            raw = torch.randn((in_dim, in_dim), generator=gen, dtype=torch.float64)
            q_mat, r_mat = torch.linalg.qr(raw, mode="reduced")
            signs = torch.where(torch.diagonal(r_mat) >= 0.0, 1.0, -1.0)
            q_orth = q_mat * signs.unsqueeze(0)
            radii = (
                torch.randn((in_dim, in_dim), generator=gen, dtype=torch.float64)
                .square()
                .sum(dim=-1, keepdim=True)
                .sqrt()
            )
            blocks.append((q_orth * radii * scale).to(dtype=torch.float32))
        return torch.cat(blocks, dim=0)[:num_freqs].contiguous()


class CausalContractionPrior(CompetitiveReconstruction):
    """Pure-adversarial multi-scale RFF copy-gate and self-feeding rollout contraction prior."""

    _fwad_path_is_attn_free: bool = True
    additive_transform = True
    config_fields = CompetitiveReconstruction.config_fields + (
        "encoder_seed",
        "context_clip",
        "target_dim",
        "value_center",
        "disable_memory",
        "rff_update_mode",
        "rls_reg",
        "rls_p_cap_mult",
        "rls_clamp_recall",
        "rls_var_tau",
        "rls_var_power",
        "rls_var_min_leverage",
        "slot_router_mode",
        "slot_scale",
        "slot_tol_sq",
        "ctx_bucket_tol_sq",
        "ctx_bucket_capacity",
        "slot_rls_d_k",
        "slot_rls_omega",
        "slot_rls_reg",
        "slot_gate_init_bias",
        "rff_omegas",
        "rff_d_k",
        "rff_gamma",
        "hit_deadzone",
        "hit_full",
        "unbias_clamp",
        "gate_hidden_dim",
        "gate_init_bias",
        "train_copy_drop_prob",
        "dirac_max_drop",
        "dirac_tol",
        "dirac_drop_threshold",
        "drift_decay",
        "drift_proj_mode",
        "drift_scale",
        "drift_clip",
        "summary_dim",
        "tangent_lr",
        "tangent_decay",
        "tangent_max_gain",
        "reset_jump_ratio",
        "contraction_mode",
        "contraction_warmup_steps",
        "contraction_ramp_steps",
        "contraction_max_p_self",
        "contraction_period",
        "contraction_phases",
        "contraction_clean_prefix_len",
        "keep_memory_clean",
    )

    def __init__(
        self,
        generator: nn.Module,
        *,
        reconstruction_weight: float = 0.0,
        penalty_weight: float = 0.0,
        temperature: float = 0.0,
        usage_penalty: float = 0.0,
        usage_decay: float = 1.0,
        routing_generator: torch.Generator | None = None,
        reconstruction_loss: str = "mse",
        encoder_seed: int = 0,
        context_clip: float = 8.0,
        target_dim: int = 64,
        value_center: float = 0.5,
        disable_memory: bool = False,
        rff_update_mode: str = "delta",
        rls_reg: float = 0.01,
        rls_p_cap_mult: float = 10.0,
        rls_clamp_recall: bool = False,
        rls_var_tau: float = 0.0,
        rls_var_power: int = 1,
        rls_var_min_leverage: float = 0.5,
        slot_router_mode: str = "off",
        slot_scale: float = 2.1,
        slot_tol_sq: float = 0.0225,
        ctx_bucket_tol_sq: float = 0.0625,
        ctx_bucket_capacity: int = 64,
        slot_rls_d_k: int = 256,
        slot_rls_omega: float = 1.5,
        slot_rls_reg: float = 0.01,
        slot_gate_init_bias: float = 0.5,
        rff_omegas: Sequence[float] = (1.5, 3.5),
        rff_d_k: int = 512,
        rff_gamma: float = 0.999,
        hit_deadzone: float = 0.25,
        hit_full: float = 0.80,
        unbias_clamp: float = 0.85,
        gate_hidden_dim: int | None = None,
        gate_init_bias: float | Sequence[float] | None = None,
        train_copy_drop_prob: float = 0.0,
        dirac_max_drop: float = 0.25,
        dirac_tol: float = 1e-4,
        dirac_drop_threshold: float = 1e-3,
        drift_decay: float = 0.85,
        drift_proj_mode: str = "tangent",
        drift_scale: float = 1.0,
        drift_clip: float = 4.0,
        summary_dim: int = 16,
        tangent_lr: float = 0.35,
        tangent_decay: float = 0.99,
        tangent_max_gain: float = 2.0,
        reset_jump_ratio: float = 6.0,
        contraction_mode: str = "clean_d_self_g",
        contraction_warmup_steps: int = 80,
        contraction_ramp_steps: int = 160,
        contraction_max_p_self: float = 0.75,
        contraction_period: int = 6,
        contraction_phases: Sequence[int] = (2, 4),
        contraction_clean_prefix_len: int = 1,
        keep_memory_clean: bool = True,
    ) -> None:
        rw = _check_finite_float("reconstruction_weight", reconstruction_weight, min_value=0.0)
        pw = _check_finite_float("penalty_weight", penalty_weight, min_value=0.0)
        if rw != 0.0 or pw != 0.0:
            raise ValueError(
                "CausalContractionPrior is strictly pure-adversarial: "
                "reconstruction_weight and penalty_weight must both be 0.0"
            )
        if not isinstance(disable_memory, bool):
            raise ValueError(f"disable_memory must be a bool, got {disable_memory!r}")
        if not isinstance(keep_memory_clean, bool):
            raise ValueError(f"keep_memory_clean must be a bool, got {keep_memory_clean!r}")
        if not isinstance(rls_clamp_recall, bool):
            raise ValueError(f"rls_clamp_recall must be a bool, got {rls_clamp_recall!r}")
        if rff_update_mode not in ("delta", "rls"):
            raise ValueError(
                f"rff_update_mode must be 'delta' or 'rls', got {rff_update_mode!r}"
            )
        if slot_router_mode not in ("off", "latent_only", "slot_rls"):
            raise ValueError(
                f"slot_router_mode must be 'off', 'latent_only', or 'slot_rls', got {slot_router_mode!r}"
            )
        if drift_proj_mode not in ("orthogonal", "tangent"):
            raise ValueError(
                f"drift_proj_mode must be 'orthogonal' or 'tangent', got {drift_proj_mode!r}"
            )
        if contraction_mode == "clean_d_self_g" and not keep_memory_clean:
            raise ValueError("clean_d_self_g contraction requires keep_memory_clean=True")

        enc_seed = _check_int("encoder_seed", encoder_seed, minimum=0)
        ctx_clip = _check_finite_float("context_clip", context_clip, min_value=0.0, min_strict=True)
        t_dim = _check_int("target_dim", target_dim, minimum=1)
        v_center = _check_finite_float("value_center", value_center)
        omegas = _validate_rff_omegas(rff_omegas)
        d_k = _check_int("rff_d_k", rff_d_k, minimum=1)
        if rff_update_mode == "rls" and (d_k < 2 or d_k % 2 != 0):
            raise ValueError(f"rff_d_k must be an even integer >= 2 for rff_update_mode='rls', got {d_k!r}")
        r_reg = _check_finite_float("rls_reg", rls_reg, min_value=0.0, min_strict=True)
        r_cap_mult = _check_finite_float("rls_p_cap_mult", rls_p_cap_mult, min_value=1.0)
        r_var_tau = _check_finite_float("rls_var_tau", rls_var_tau, min_value=0.0)
        r_var_pow = _check_int("rls_var_power", rls_var_power, minimum=1)
        r_var_min_lev = _check_finite_float(
            "rls_var_min_leverage", rls_var_min_leverage, min_value=0.0, max_value=1.0
        )
        s_scale = _check_finite_float("slot_scale", slot_scale, min_value=0.0, min_strict=True)
        s_tol_sq = _check_finite_float("slot_tol_sq", slot_tol_sq, min_value=0.0, min_strict=True)
        cb_tol_sq = _check_finite_float("ctx_bucket_tol_sq", ctx_bucket_tol_sq, min_value=0.0, min_strict=True)
        cb_cap = _check_int("ctx_bucket_capacity", ctx_bucket_capacity, minimum=1)
        s_rls_dk = _check_int("slot_rls_d_k", slot_rls_d_k, minimum=2)
        if s_rls_dk % 2 != 0:
            raise ValueError(f"slot_rls_d_k must be an even integer >= 2, got {s_rls_dk!r}")
        s_rls_omega = _check_finite_float("slot_rls_omega", slot_rls_omega, min_value=0.0, min_strict=True)
        s_rls_reg = _check_finite_float("slot_rls_reg", slot_rls_reg, min_value=0.0, min_strict=True)
        s_gate_bias = _check_finite_float("slot_gate_init_bias", slot_gate_init_bias)
        gamma = _check_finite_float("rff_gamma", rff_gamma, min_value=0.0, max_value=1.0)
        if rff_update_mode == "rls" and gamma <= 0.0:
            raise ValueError(f"rff_gamma must be > 0.0 for rff_update_mode='rls', got {gamma!r}")
        dz = _check_finite_float("hit_deadzone", hit_deadzone, min_value=0.0, max_value=1.0)
        hf = _check_finite_float("hit_full", hit_full, min_value=dz, max_value=1.0)
        uc = _check_finite_float("unbias_clamp", unbias_clamp, min_value=0.0, min_strict=True)
        g_hidden = None if gate_hidden_dim is None else _check_int("gate_hidden_dim", gate_hidden_dim, minimum=1)
        if gate_init_bias is None:
            g_bias: float | list[float] | None = None
        elif isinstance(gate_init_bias, (int, float)) and not isinstance(gate_init_bias, bool):
            g_bias = _check_finite_float("gate_init_bias", gate_init_bias)
        elif isinstance(gate_init_bias, Sequence) and not isinstance(gate_init_bias, (str, bytes)):
            g_bias = [_check_finite_float(f"gate_init_bias[{i}]", v) for i, v in enumerate(gate_init_bias)]
        else:
            raise ValueError(f"invalid gate_init_bias: {gate_init_bias!r}")
        t_drop = _check_finite_float("train_copy_drop_prob", train_copy_drop_prob, min_value=0.0, max_value=1.0)

        d_max_drop = _check_finite_float("dirac_max_drop", dirac_max_drop, min_value=0.0, max_value=1.0)
        d_tol = _check_finite_float("dirac_tol", dirac_tol, min_value=0.0)
        d_thresh = _check_finite_float("dirac_drop_threshold", dirac_drop_threshold, min_value=0.0)

        dr_decay = _check_finite_float("drift_decay", drift_decay, min_value=0.0, max_value=1.0)
        dr_scale = _check_finite_float("drift_scale", drift_scale, min_value=0.0)
        dr_clip = _check_finite_float("drift_clip", drift_clip, min_value=0.0, min_strict=True)
        s_dim = _check_int("summary_dim", summary_dim, minimum=1)
        t_lr = _check_finite_float("tangent_lr", tangent_lr, min_value=0.0)
        t_decay = _check_finite_float("tangent_decay", tangent_decay, min_value=0.0, max_value=1.0)
        t_max_gain = _check_finite_float("tangent_max_gain", tangent_max_gain, min_value=0.0, min_strict=True)
        r_jump = _check_finite_float("reset_jump_ratio", reset_jump_ratio, min_value=0.0, min_strict=True)

        phases_list = _validate_phases(contraction_phases)
        schedule = RolloutContractionSchedule(
            mode=contraction_mode,
            max_p_self=contraction_max_p_self,
            warmup_steps=contraction_warmup_steps,
            ramp_steps=contraction_ramp_steps,
            period=contraction_period,
            phases=tuple(phases_list),
            clean_prefix_len=contraction_clean_prefix_len,
            self_g_weight=1.0,
            keep_memory_clean=keep_memory_clean,
        )

        super().__init__(
            generator,
            reconstruction_weight=0.0,
            temperature=temperature,
            usage_penalty=usage_penalty,
            usage_decay=usage_decay,
            routing_generator=routing_generator,
            reconstruction_loss=reconstruction_loss,
        )
        if self.temperature != 0.0 or self.usage_penalty != 0.0 or self.usage_decay != 1.0:
            raise ValueError(
                "CausalContractionPrior uses uniform base-prior draws without probes; "
                "temperature, usage_penalty, and usage_decay must retain defaults"
            )
        self.probe_law = "no_generator_probes_v1"

        self.encoder_seed = enc_seed
        self.context_clip = ctx_clip
        self.target_dim = t_dim
        self.value_center = v_center
        self.disable_memory = disable_memory
        self.rff_update_mode = rff_update_mode
        self.rls_reg = r_reg
        self.rls_p_cap_mult = r_cap_mult
        self.rls_clamp_recall = rls_clamp_recall
        self.rls_var_tau = r_var_tau
        self.rls_var_power = r_var_pow
        self.rls_var_min_leverage = r_var_min_lev
        self.slot_router_mode = slot_router_mode
        self.slot_scale = s_scale
        self.slot_tol_sq = s_tol_sq
        self.ctx_bucket_tol_sq = cb_tol_sq
        self.ctx_bucket_capacity = cb_cap
        self.slot_rls_d_k = s_rls_dk
        self._slot_num_freqs = s_rls_dk // 2
        self._slot_scale_rff = 1.0 / math.sqrt(float(max(1, self._slot_num_freqs)))
        self.slot_rls_omega = s_rls_omega
        self.slot_rls_reg = s_rls_reg
        self.slot_gate_init_bias = s_gate_bias
        self.rff_omegas = omegas
        self.num_heads = len(omegas)
        self.rff_d_k = d_k
        self._rls_num_freqs = d_k // 2
        self._rls_scale = 1.0 / math.sqrt(float(max(1, self._rls_num_freqs)))
        self.rff_gamma = gamma
        self.hit_deadzone = dz
        self.hit_full = hf
        self.unbias_clamp = uc
        self.gate_hidden_dim = g_hidden
        self.gate_init_bias = g_bias
        self.train_copy_drop_prob = t_drop
        self.dirac_max_drop = d_max_drop
        self.dirac_tol = d_tol
        self.dirac_drop_threshold = d_thresh
        self.drift_decay = dr_decay
        self.drift_proj_mode = drift_proj_mode
        self.drift_scale = dr_scale
        self.drift_clip = dr_clip
        self.summary_dim = s_dim
        self.eff_summary_dim = min(s_dim, t_dim)
        self.tangent_lr = t_lr
        self.tangent_decay = t_decay
        self.tangent_max_gain = t_max_gain
        self.reset_jump_ratio = r_jump
        self.contraction_mode = schedule.mode
        self.contraction_warmup_steps = schedule.warmup_steps
        self.contraction_ramp_steps = schedule.ramp_steps
        self.contraction_max_p_self = schedule.max_p_self
        self.contraction_period = schedule.period
        self.contraction_phases = phases_list
        self.contraction_clean_prefix_len = schedule.clean_prefix_len
        self.keep_memory_clean = schedule.keep_memory_clean

        self.context_dim = int(getattr(generator, "context_dim", 0))
        self.thermostat = SelfRegulatingDiracThermostat(
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            max_drop=self.dirac_max_drop,
            tol=self.dirac_tol,
            drop_threshold=self.dirac_drop_threshold,
        )
        self.contraction = CausalSelfFeedContraction(schedule)

        if self.context_dim > 0:
            if self.rff_update_mode == "delta":
                self.rff_bank = nn.ModuleList(
                    [
                        MultiScaleRFFDeltaMemory(
                            dim=self.context_dim,
                            value_dim=self.target_dim,
                            k_wins=(1,),
                            d_k=self.rff_d_k,
                            omega=w,
                            gamma=self.rff_gamma,
                            seed=self.encoder_seed + 1009 * (h + 1),
                            differentiable=False,
                        )
                        for h, w in enumerate(self.rff_omegas)
                    ]
                )
                for h, rff_h in enumerate(self.rff_bank):
                    self.register_buffer(
                        f"rff_state_{h}",
                        rff_h.init_state(1, device="cpu", dtype=torch.float32),
                    )
            else:
                self.rff_bank = nn.ModuleList()
                for h, w in enumerate(self.rff_omegas):
                    self.register_buffer(
                        f"rls_w_{h}",
                        _make_orthogonal_rff_weights(
                            self._rls_num_freqs,
                            self.context_dim,
                            w,
                            self.encoder_seed + 1009 * (h + 1),
                        ),
                    )
                    self.register_buffer(
                        f"rls_s_{h}",
                        torch.zeros(self.target_dim, self.rff_d_k, dtype=torch.float32),
                    )
                    self.register_buffer(
                        f"rls_p_{h}",
                        torch.eye(self.rff_d_k, dtype=torch.float32) * (1.0 / self.rls_reg),
                    )
                    self.register_buffer(
                        f"rls_v_{h}",
                        torch.zeros(self.rff_d_k, dtype=torch.float32),
                    )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.encoder_seed + 7919)
                self.copy_gate: StickBreakingCopyGate | None = StickBreakingCopyGate(
                    d_ctx=self.context_dim + 2 * self.num_heads,
                    num_heads=self.num_heads,
                    hit_deadzone=self.hit_deadzone,
                    hit_full=self.hit_full,
                    unbias_clamp=self.unbias_clamp,
                    gate_hidden_dim=self.gate_hidden_dim,
                    init_bias=self.gate_init_bias,
                )
            self.register_buffer(
                "drift_proj_ortho",
                _make_orthonormal_projection(self.context_dim, self.target_dim, self.encoder_seed + 101),
            )
            self.register_buffer(
                "target_summary_proj",
                _make_orthonormal_projection(self.eff_summary_dim, self.target_dim, self.encoder_seed + 211),
            )
            self.register_buffer("drift_state", torch.zeros(1, self.context_dim))
            self.register_buffer("last_ctx_clean", torch.zeros(1, self.context_dim))
            self.register_buffer("tangent_j", torch.zeros(self.context_dim, self.eff_summary_dim))
            self.register_buffer("thermostat_target_buf", torch.zeros(2, self.eff_summary_dim))
            self.register_buffer("thermostat_hit_buf", torch.zeros(2, self.num_heads))
            self.register_buffer("last_target_summary", torch.zeros(1, self.eff_summary_dim))
        else:
            self.rff_bank = nn.ModuleList()
            self.copy_gate = None
            self.register_buffer("drift_proj_ortho", torch.empty(0, 0))
            self.register_buffer("target_summary_proj", torch.empty(0, 0))
            self.register_buffer("drift_state", torch.empty(1, 0))
            self.register_buffer("last_ctx_clean", torch.empty(1, 0))
            self.register_buffer("tangent_j", torch.empty(0, 0))
            self.register_buffer("thermostat_target_buf", torch.empty(2, 0))
            self.register_buffer("thermostat_hit_buf", torch.empty(2, 0))
            self.register_buffer("last_target_summary", torch.empty(1, 0))

        self.register_buffer("has_prev_ctx", torch.zeros((), dtype=torch.long))
        self.register_buffer("explicit_reset", torch.zeros((), dtype=torch.long))
        self.register_buffer("ctx_step_diff_ema", torch.zeros(()))
        self.register_buffer("ctx_step_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("tangent_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("thermostat_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("has_target_summary", torch.zeros((), dtype=torch.long))
        self.register_buffer("rff_writes", torch.zeros((), dtype=torch.long))
        self.register_buffer("self_feed_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("episode_reset_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("last_rff_hit_mean", torch.zeros(()))
        self.register_buffer("last_copy_weight_mean", torch.zeros(()))
        self.register_buffer("last_dirac_p_drop", torch.zeros(()))
        self.register_buffer("last_drift_msd", torch.zeros(()))
        self.register_buffer("last_rls_p_max_diag", torch.zeros(()))
        self.register_buffer("last_rls_var_mean", torch.zeros(()))
        self.register_buffer("slot_encoder", torch.empty(0, 0))
        self.register_buffer("slot_centroids", torch.empty(0, 0))
        self.register_buffer("slot_visits", torch.empty(0, dtype=torch.long))
        self.register_buffer("slot_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("slot_ctx_keys", torch.empty(0, 0))
        self.register_buffer("slot_ctx_outcomes", torch.empty(0, 0, dtype=torch.long))
        self.register_buffer("slot_ctx_visits", torch.empty(0, dtype=torch.long))
        self.register_buffer("slot_ctx_last", torch.empty(0, dtype=torch.long))
        self.register_buffer("slot_ctx_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("slot_rls_w", torch.empty(0, 0))
        self.register_buffer("slot_rls_s", torch.empty(0, 0))
        self.register_buffer("slot_rls_p", torch.empty(0, 0))
        self.register_buffer("slot_rls_writes", torch.zeros((), dtype=torch.long))
        self.slot_copy_gate: StickBreakingCopyGate | None = None

        self._fallback_rng = torch.Generator(device="cpu")
        self._fallback_rng.manual_seed(self.encoder_seed + 31337)

        self._pending_ctx_clean: torch.Tensor | None = None
        self._pending_target_flat: torch.Tensor | None = None
        self._pending_fake_d: torch.Tensor | None = None
        self._pending_rff_hit: torch.Tensor | None = None
        self._pending_copy_weight_mean: float | None = None
        self._pending_dirac_p_drop: float | None = None
        self._pending_used_self_feed: bool = False
        self._pending_ctx_self: torch.Tensor | None = None
        self._pending_is_reset: bool = False
        self._pending_slot_u: torch.Tensor | None = None
        self._ephemeral_slot_anchor: torch.Tensor | None = None

        ref_tensor = next(generator.parameters(), None)
        if ref_tensor is None:
            ref_tensor = next(generator.buffers(), None)
        if ref_tensor is not None:
            self.to(device=ref_tensor.device)

    def _rng(self) -> torch.Generator:
        return self.routing_generator if self.routing_generator is not None else self._fallback_rng

    def _clear_pending_state(self) -> None:
        self._pending_ctx_clean = None
        self._pending_target_flat = None
        self._pending_fake_d = None
        self._pending_rff_hit = None
        self._pending_copy_weight_mean = None
        self._pending_dirac_p_drop = None
        self._pending_used_self_feed = False
        self._pending_ctx_self = None
        self._pending_is_reset = False
        self._pending_slot_u = None
        self._ephemeral_slot_anchor = None

    def _restore_clean_generator_context(self) -> None:
        if self.context_dim == 0 or self._pending_ctx_clean is None:
            return
        model = self._generator()
        if model is None:
            return
        active = getattr(model, "active_context", None)
        if isinstance(active, torch.Tensor) and tuple(active.shape) == (1, self.context_dim):
            with torch.no_grad():
                active.copy_(self._pending_ctx_clean.to(active))

    def _current_context(self) -> torch.Tensor:
        model = self._generator()
        if model is None:
            raise RuntimeError("the generator model no longer exists")
        if self.context_dim == 0:
            return self.drift_state.new_empty(1, 0)
        active = getattr(model, "active_context", None)
        if (
            not isinstance(active, torch.Tensor)
            or tuple(active.shape) != (1, self.context_dim)
            or not bool(torch.isfinite(active).all())
        ):
            raise ValueError(
                f"CausalContractionPrior requires one finite conditioning context of shape "
                f"(1, {self.context_dim})"
            )
        return (
            active.detach()
            .to(device=self.drift_state.device)
            .clamp(-self.context_clip, self.context_clip)
            .clone()
        )

    @torch.no_grad()
    def reset_episode(self) -> None:
        """Signal an explicit causal episode boundary before the next step."""
        self.explicit_reset.fill_(1)
        if self.context_dim > 0:
            self.drift_state.zero_()

    def bind(self, base_prior: nn.Module) -> None:
        super().bind(base_prior)
        device = base_prior.z.device
        if self.slot_router_mode != "off":
            n_part = int(base_prior.num_particles)
            z_dim = int(base_prior.z_dim)
            if self.slot_encoder.numel() == 0:
                enc = _make_orthonormal_projection(z_dim, self.target_dim, self.encoder_seed + 503)
                self.slot_encoder = enc.to(device=device, dtype=torch.float32)
                self.slot_centroids = torch.zeros(n_part, z_dim, device=device, dtype=torch.float32)
                self.slot_visits = torch.zeros(n_part, device=device, dtype=torch.long)
                c_dim = max(1, self.context_dim)
                self.slot_ctx_keys = torch.zeros(self.ctx_bucket_capacity, c_dim, device=device, dtype=torch.float32)
                self.slot_ctx_outcomes = torch.zeros(self.ctx_bucket_capacity, n_part, device=device, dtype=torch.long)
                self.slot_ctx_visits = torch.zeros(self.ctx_bucket_capacity, device=device, dtype=torch.long)
                self.slot_ctx_last = torch.zeros(self.ctx_bucket_capacity, device=device, dtype=torch.long)
                if self.slot_router_mode == "slot_rls":
                    w_slot = _make_orthogonal_rff_weights(
                        self._slot_num_freqs, z_dim, self.slot_rls_omega, self.encoder_seed + 911
                    )
                    self.slot_rls_w = w_slot.to(device=device, dtype=torch.float32)
                    self.slot_rls_s = torch.zeros(self.target_dim, self.slot_rls_d_k, device=device, dtype=torch.float32)
                    self.slot_rls_p = (
                        torch.eye(self.slot_rls_d_k, device=device, dtype=torch.float32) * (1.0 / self.slot_rls_reg)
                    )
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(self.encoder_seed + 9973)
                        self.slot_copy_gate = StickBreakingCopyGate(
                            d_ctx=z_dim + 2,
                            num_heads=1,
                            hit_deadzone=self.hit_deadzone,
                            hit_full=self.hit_full,
                            unbias_clamp=self.unbias_clamp,
                            init_bias=self.slot_gate_init_bias,
                        ).to(device=device)
        self.to(device=device)

    @torch.no_grad()
    def _detect_episode_reset(self, ctx_clean: torch.Tensor) -> tuple[bool, float]:
        if self.context_dim == 0:
            return False, 0.0
        if int(self.has_prev_ctx.item()) == 0 or int(self.explicit_reset.item()) > 0:
            return True, 0.0
        step_msd = float((ctx_clean - self.last_ctx_clean).square().mean().item())
        ema = float(self.ctx_step_diff_ema.item())
        is_reset = (
            int(self.ctx_step_count.item()) >= 4
            and ema > 1e-8
            and step_msd > self.reset_jump_ratio * ema
        )
        return is_reset, step_msd

    def _rls_features(
        self,
        head_idx: int,
        ctx: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Exact unit-energy paired [cos(W x), sin(W x)] / sqrt(d_k / 2) RFF map (||phi||_2^2 == 1)."""
        w_h: torch.Tensor = getattr(self, f"rls_w_{head_idx}")
        if w_h.device != device or w_h.dtype != dtype:
            w_h = w_h.to(device=device, dtype=dtype)
        proj = F.linear(ctx, w_h)
        return torch.cat((torch.cos(proj), torch.sin(proj)), dim=-1) * self._rls_scale

    def _query_rff_readonly(
        self,
        ctx: torch.Tensor,
        *,
        work_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateless read-only query across all H RFF heads at ``ctx`` (zero buffer mutation)."""
        dev = ctx.device
        ctx_w = ctx.detach().to(device=dev, dtype=work_dtype)
        recalls: list[torch.Tensor] = []
        hits: list[torch.Tensor] = []
        if self.rff_update_mode == "rls":
            lo = 1e-6 - self.value_center
            hi = (1.0 - 1e-6) - self.value_center
            for h in range(self.num_heads):
                k_q = self._rls_features(h, ctx_w, dev, work_dtype)  # [B_c, d_k]
                s_2d: torch.Tensor = getattr(self, f"rls_s_{h}").detach().to(device=dev, dtype=work_dtype)
                p_2d: torch.Tensor = getattr(self, f"rls_p_{h}").detach().to(device=dev, dtype=work_dtype)
                rec_h = k_q @ s_2d.t()  # [B_c, target_dim]
                if self.rls_clamp_recall:
                    rec_h = rec_h.clamp(lo, hi)
                recalls.append(rec_h)
                quad = ((k_q @ p_2d) * k_q).sum(dim=-1)  # [B_c]
                hit_h = (1.0 - self.rls_reg * quad).clamp(0.0, 1.0)
                if self.rls_var_tau > 0.0:
                    v_1d: torch.Tensor = getattr(self, f"rls_v_{h}").detach().to(device=dev, dtype=work_dtype)
                    pred_var = F.relu(k_q @ v_1d)
                    ratio = pred_var / self.rls_var_tau
                    if self.rls_var_power == 1:
                        denom = 1.0 + ratio
                    elif self.rls_var_power == 2:
                        denom = 1.0 + ratio * ratio
                    else:
                        denom = 1.0 + ratio.pow(self.rls_var_power)
                    hit_h = hit_h * (1.0 / denom)
                hits.append(hit_h)
            return torch.stack(recalls, dim=1), torch.stack(hits, dim=1)

        for h, rff_h in enumerate(self.rff_bank):
            state_h: torch.Tensor = getattr(self, f"rff_state_{h}")
            s_mat_h, _, _ = rff_h.unpack_state(state_h.detach())
            s_2d = s_mat_h[0, 0].to(device=dev, dtype=work_dtype)  # [target_dim + 1, d_k]
            k_q = rff_h._rff_features(0, ctx_w, dev, work_dtype)  # [B_c, d_k]
            read_h = k_q @ s_2d.t()  # [B_c, target_dim + 1]
            recalls.append(read_h[:, : self.target_dim])
            hits.append(read_h[:, self.target_dim])
        return torch.stack(recalls, dim=1), torch.stack(hits, dim=1)

    @torch.no_grad()
    def recall_for_context(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read-only recall inspection returning ``(r_est_uncentered, rff_hit, h_gate)``."""
        if self.context_dim == 0 or self.num_heads == 0:
            bsz = int(ctx.shape[0]) if isinstance(ctx, torch.Tensor) and ctx.ndim >= 1 else 1
            empty_r = self.drift_state.new_zeros(bsz, 0, self.target_dim)
            empty_h = self.drift_state.new_zeros(bsz, 0)
            return empty_r, empty_h, empty_h
        if ctx.ndim == 1:
            ctx = ctx.unsqueeze(0)
        ctx_c = ctx.detach().to(device=self.drift_state.device).clamp(-self.context_clip, self.context_clip)
        rec_c, hit = self._query_rff_readonly(ctx_c, work_dtype=ctx_c.dtype)
        h_gate, r_est_c = compute_rff_gate_and_est(
            rec_c,
            hit,
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            unbias_clamp=self.unbias_clamp,
        )
        return r_est_c + self.value_center, hit, h_gate

    @torch.no_grad()
    def _compute_dirac_drop_prob(self) -> float:
        if self.context_dim == 0 or int(self.thermostat_count.item()) < 2:
            return 0.0
        t_buf = self.thermostat_target_buf
        h_buf = self.thermostat_hit_buf
        pair_diff = float((t_buf[0] - t_buf[1]).abs().amax().item())
        if pair_diff > self.thermostat.tol:
            return 0.0
        stats = self.thermostat.compute_drop_prob(t_buf, h_buf, generator=self._rng())
        return float(stats.p_drop)

    @contextmanager
    def training_target(self, frame: torch.Tensor):
        if self._target is not None:
            raise RuntimeError("a CausalContractionPrior update is already active")
        if (
            not isinstance(frame, torch.Tensor)
            or not frame.is_floating_point()
            or frame.ndim < 2
            or frame.shape[0] != 1
            or frame[0].numel() != self.target_dim
            or frame.requires_grad
            or not bool(torch.isfinite(frame).all())
        ):
            raise ValueError(
                f"CausalContractionPrior requires one detached finite floating target with "
                f"batch_size=1 and {self.target_dim} elements"
            )
        self._clear_pending_state()
        self._target = frame.detach().clone()
        self._phase, self._selected = 0, None
        self._pending_ctx_clean = self._current_context()
        self._pending_target_flat = frame.detach().reshape(1, self.target_dim).to(
            device=self.drift_state.device
        )
        if self.slot_router_mode != "off" and self.slot_encoder.numel() > 0:
            self._pending_slot_u = self._encode_slot_u(self._pending_target_flat)[0]
        is_reset, _ = self._detect_episode_reset(self._pending_ctx_clean)
        self._pending_is_reset = is_reset
        try:
            yield
            if self._phase != 2 or self._selected is None:
                raise RuntimeError("CausalContractionPrior requires one D draw and one G draw")
            with torch.no_grad():
                self.assignment_mass.mul_(self.usage_decay)
                self.assignment_mass[self._selected].add_(1)
                self.assignment_updates.add_(1)
                self._commit_observation()
        finally:
            self._restore_clean_generator_context()
            self._target, self._selected, self._phase = None, None, 0
            self._clear_pending_state()

    def sample_indices(self, base_prior: nn.Module, batch_size: int, *, generator: torch.Generator | None = None):
        if self._target is None:
            return None
        if batch_size != 1:
            raise ValueError("CausalContractionPrior optimizer sampling requires batch_size=1")
        self._phase += 1
        if self._phase == 1:
            # Critic step (D): strictly clean context, uniform base-prior mixture.
            self._restore_clean_generator_context()
            return None
        if self._phase != 2:
            raise RuntimeError("unexpected extra optimizer sampling phase")

        indices = base_prior.sample_indices(batch_size, generator=generator)
        self._selected = int(indices.item())

        # Generator step (G): optionally feed causally drifted ctx_self into G + CopyGate
        # while D remains strictly anchored on ctx_clean.
        if (
            self.training
            and self.context_dim > 0
            and self.contraction_mode == "clean_d_self_g"
            and self._pending_ctx_clean is not None
            and int(self.has_prev_ctx.item()) > 0
        ):
            step = int(self.assignment_updates.item())
            if should_run_self_feed(step, self.contraction.schedule):
                with torch.no_grad():
                    ctx_clean = self._pending_ctx_clean
                    ctx_drift = (ctx_clean + self.drift_state).clamp(
                        -self.context_clip, self.context_clip
                    )
                    ctx_pair = torch.stack((self.last_ctx_clean, ctx_clean), dim=1)
                    drift_pair = torch.stack((ctx_drift, ctx_drift), dim=1)
                    ep_reset = torch.tensor(
                        [[False, self._pending_is_reset]],
                        device=ctx_pair.device,
                        dtype=torch.bool,
                    )
                    ctx_out, use_mask = self.contraction(
                        ctx_pair,
                        drift_pair,
                        step=step,
                        episode_reset=ep_reset,
                        generator=self._rng(),
                        return_mask=True,
                    )
                    if bool(use_mask[0, 1].item()):
                        ctx_self = ctx_out[:, 1]
                        model = self._generator()
                        if model is not None:
                            active = getattr(model, "active_context", None)
                            if isinstance(active, torch.Tensor) and tuple(active.shape) == (1, self.context_dim):
                                active.copy_(ctx_self.to(active))
                                self._pending_used_self_feed = True
                                self._pending_ctx_self = ctx_self.detach().clone()

        return indices.detach().clone()

    def _encode_slot_u(self, target_flat: torch.Tensor) -> torch.Tensor:
        return self.slot_scale * (
            (target_flat.detach().to(self.slot_encoder) - self.value_center) @ self.slot_encoder.t()
        )

    def _slot_rls_features(self, anchor: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        w_slot = self.slot_rls_w.to(device=anchor.device, dtype=work_dtype)
        proj = F.linear(anchor, w_slot)
        return torch.cat((torch.cos(proj), torch.sin(proj)), dim=-1) * self._slot_scale_rff

    @torch.no_grad()
    def _lookup_slot_ctx_bucket_sq(self, ctx: torch.Tensor, *, require_match: bool) -> int | None:
        cnt = int(self.slot_ctx_count.item())
        if cnt == 0:
            return None
        if self.context_dim == 0:
            return 0
        sq = (self.slot_ctx_keys[:cnt] - ctx.to(self.slot_ctx_keys)).square().sum(dim=-1)
        nearest = int(sq.argmin().item())
        if not require_match or float(sq[nearest].item()) <= self.ctx_bucket_tol_sq:
            return nearest
        return None

    @torch.no_grad()
    def _ctx_rls_is_confident(self, ctx: torch.Tensor) -> bool:
        if self.context_dim == 0 or self.disable_memory or int(self.rff_writes.item()) == 0:
            return False
        _, hit = self._query_rff_readonly(ctx, work_dtype=ctx.dtype)
        return bool((hit > self.hit_deadzone).any().item())

    def transform(self, codes, idx=None, *, base_prior, generator=None, training=True):
        if self.slot_router_mode == "off" or idx is None or self.slot_encoder.numel() == 0:
            self._ephemeral_slot_anchor = None
            return codes
        if self.context_dim > 0:
            ctx = (
                self._pending_ctx_clean
                if (self._target is not None and self._pending_ctx_clean is not None)
                else self._current_context()
            )
            if self._ctx_rls_is_confident(ctx):
                self._ephemeral_slot_anchor = None
                return codes

        centers = base_prior.means() if hasattr(base_prior, "means") else base_prior.z
        perturbation = codes - centers[idx]

        # G-phase: anchor purely adversarially to current arrival's orthogonal latent slot.
        if training and self._target is not None and self._phase == 2 and self._pending_slot_u is not None:
            anchor = self._pending_slot_u.unsqueeze(0).to(codes)
            self._ephemeral_slot_anchor = anchor.detach()
            return anchor + perturbation

        # D-phase & eval: deterministic empirical CDF quantile over observed mode slots (zero softmax, zero norms).
        ctx_cur = (
            self._pending_ctx_clean
            if (self._target is not None and self._pending_ctx_clean is not None)
            else self._current_context()
        )
        bucket = self._lookup_slot_ctx_bucket_sq(ctx_cur, require_match=False)
        if bucket is None:
            self._ephemeral_slot_anchor = None
            return codes
        counts = self.slot_ctx_outcomes[bucket]
        total = int(counts.sum().item())
        if total == 0:
            self._ephemeral_slot_anchor = None
            return codes
        active = counts > 0
        last_active = int(torch.nonzero(active, as_tuple=False)[-1].item())
        probs = counts.double() / float(total)
        cdf = probs.cumsum(0)
        cdf[last_active:] = 1.0
        quantiles = (idx.double() + 0.5) / float(base_prior.num_particles)
        chosen = torch.searchsorted(cdf, quantiles, right=True).clamp_max(last_active)
        anchor = self.slot_centroids[chosen].to(codes)
        self._ephemeral_slot_anchor = anchor.detach()
        return anchor + perturbation

    def _postprocess_slot_rls(
        self,
        generated: torch.Tensor,
        anchor: torch.Tensor,
        *,
        is_d_phase: bool,
        is_g_phase: bool,
    ) -> torch.Tensor:
        bsz = int(generated.shape[0])
        assert self.slot_copy_gate is not None
        gate_dtype = self.slot_copy_gate.copy_gate_pre.weight.dtype
        work_dtype = torch.promote_types(generated.dtype, gate_dtype)
        p_head = generated.reshape(bsz, self.target_dim).to(dtype=work_dtype)
        p_head_c = p_head - self.value_center
        anch = anchor.to(device=generated.device, dtype=work_dtype)
        if anch.shape[0] == 1 and bsz > 1:
            anch = anch.expand(bsz, -1)

        k_q = self._slot_rls_features(anch, work_dtype)
        s_2d = self.slot_rls_s.detach().to(device=generated.device, dtype=work_dtype)
        p_2d = self.slot_rls_p.detach().to(device=generated.device, dtype=work_dtype)
        rec = k_q @ s_2d.t()
        if self.rls_clamp_recall:
            rec = rec.clamp(1e-6 - self.value_center, (1.0 - 1e-6) - self.value_center)
        quad = ((k_q @ p_2d) * k_q).sum(dim=-1)
        hit = (1.0 - self.slot_rls_reg * quad).clamp(0.0, 1.0).unsqueeze(-1)
        rec_h = rec.unsqueeze(1)

        if self.training and is_g_phase and self.train_copy_drop_prob > 0.0:
            hit_gate_in = self.thermostat.mask_hit(
                hit, self.train_copy_drop_prob, training=True, generator=self._rng()
            )
        else:
            hit_gate_in = hit

        match_feat = rff_match_features(
            p_head_c.detach(),
            rec_h,
            hit_gate_in,
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            unbias_clamp=self.unbias_clamp,
        )
        h_in = torch.cat((anch, match_feat.to(dtype=work_dtype)), dim=-1)
        gate_out = self.slot_copy_gate(
            p_head_c, h_in, rec_h, hit_gate_in, disable_memory=False, return_details=True
        )
        any_hit = (gate_out.h_gate > 0.0).any(dim=-1, keepdim=True)
        p_out = torch.where(any_hit, gate_out.p_out + self.value_center, p_head).to(dtype=generated.dtype)
        out = p_out.reshape_as(generated)
        if is_d_phase:
            self._pending_fake_d = out.detach().reshape(bsz, self.target_dim)[:1].clone()
        return out

    def postprocess_generated(self, generated: torch.Tensor) -> torch.Tensor:
        if not isinstance(generated, torch.Tensor) or not generated.is_floating_point() or generated.ndim < 2:
            raise ValueError("postprocess_generated requires a floating tensor with batch dimension")
        bsz = int(generated.shape[0])
        if bsz < 1 or generated[0].numel() != self.target_dim:
            raise ValueError(
                f"generated must have B >= 1 and {self.target_dim} elements per sample, "
                f"got shape {tuple(generated.shape)}"
            )
        anchor = self._ephemeral_slot_anchor
        self._ephemeral_slot_anchor = None
        in_train_step = self._target is not None
        is_d_phase = in_train_step and self._phase == 1
        is_g_phase = in_train_step and self._phase == 2
        try:
            if self.disable_memory:
                if is_d_phase:
                    self._pending_fake_d = generated.detach().reshape(bsz, self.target_dim)[:1].clone()
                return generated

            if self.context_dim == 0 or self.copy_gate is None:
                if (
                    self.slot_router_mode == "slot_rls"
                    and anchor is not None
                    and self.slot_copy_gate is not None
                    and int(self.slot_count.item()) > 0
                ):
                    return self._postprocess_slot_rls(
                        generated, anchor, is_d_phase=is_d_phase, is_g_phase=is_g_phase
                    )
                if is_d_phase:
                    self._pending_fake_d = generated.detach().reshape(bsz, self.target_dim)[:1].clone()
                return generated

            ctx_active = self._current_context()  # [1, C]
            gate_dtype = self.copy_gate.copy_gate_pre.weight.dtype
            work_dtype = torch.promote_types(generated.dtype, gate_dtype)
            p_head_raw = generated.reshape(bsz, self.target_dim)
            p_head = p_head_raw.to(dtype=work_dtype)
            p_head_c = p_head - self.value_center

            # Read-only stateless RFF query across all H scales (ZERO buffer mutation).
            rff_recall_1, rff_hit_1 = self._query_rff_readonly(
                ctx_active.to(device=generated.device, dtype=work_dtype),
                work_dtype=work_dtype,
            )
            if is_d_phase:
                self._pending_rff_hit = rff_hit_1.detach().clone()

            # On stochastic forks / low-hit misses where context RLS falls below deadzone,
            # delegate to slot-keyed pure-adversarial RFF-RLS when enabled.
            if (
                not bool((rff_hit_1 > self.hit_deadzone).any().item())
                and self.slot_router_mode == "slot_rls"
                and anchor is not None
                and self.slot_copy_gate is not None
                and int(self.slot_count.item()) > 0
            ):
                return self._postprocess_slot_rls(
                    generated, anchor, is_d_phase=is_d_phase, is_g_phase=is_g_phase
                )

            ctx_b = ctx_active.to(device=generated.device, dtype=work_dtype).expand(bsz, -1)
            rff_recall_b = rff_recall_1.expand(bsz, -1, -1)
            rff_hit_b = rff_hit_1.expand(bsz, -1)

            if self.training and is_g_phase:
                p_drop = max(self._compute_dirac_drop_prob(), self.train_copy_drop_prob)
                self._pending_dirac_p_drop = p_drop
                rff_hit_gate = self.thermostat.mask_hit(
                    rff_hit_b,
                    p_drop,
                    training=True,
                    generator=self._rng(),
                )
            else:
                rff_hit_gate = rff_hit_b

            match_feat = rff_match_features(
                p_head_c.detach(),
                rff_recall_b,
                rff_hit_gate,
                hit_deadzone=self.hit_deadzone,
                hit_full=self.hit_full,
                unbias_clamp=self.unbias_clamp,
            )
            h_ctx_plus_match = torch.cat((ctx_b, match_feat.to(dtype=work_dtype)), dim=-1)

            gate_out = self.copy_gate(
                p_head_c,
                h_ctx_plus_match,
                rff_recall_b,
                rff_hit_gate,
                disable_memory=False,
                return_details=True,
            )
            if is_g_phase:
                self._pending_copy_weight_mean = float(
                    gate_out.head_weights.detach().sum(dim=-1).mean().item()
                )

            # Bit-exact p_head pass-through whenever all heads fall inside the miss deadzone.
            any_hit = (gate_out.h_gate > 0.0).any(dim=-1, keepdim=True)
            p_out_work = gate_out.p_out + self.value_center
            p_out = torch.where(any_hit, p_out_work, p_head).to(dtype=generated.dtype)
            out = p_out.reshape_as(generated)

            if is_d_phase:
                self._pending_fake_d = out.detach().reshape(bsz, self.target_dim)[:1].clone()
            return out
        finally:
            if is_g_phase and self._pending_used_self_feed:
                self._restore_clean_generator_context()

    def regularize(self, raw_rows, *, sampled_codes=None, indices=None, generated=None, logits=None):
        """Pure-adversarial prior: exact 0.0 auxiliary loss."""
        return torch.zeros((), device=raw_rows.device, dtype=raw_rows.dtype)

    def penalty(self, raw_rows: torch.Tensor | None = None, *args, **kwargs) -> torch.Tensor:
        """Return exact scalar 0.0 (pure-adversarial zero auxiliary loss invariant)."""
        if isinstance(raw_rows, torch.Tensor):
            return torch.zeros((), device=raw_rows.device, dtype=raw_rows.dtype)
        return torch.zeros((), device=self.assignment_mass.device, dtype=self.assignment_mass.dtype)

    @torch.no_grad()
    def _write_rls_clean(self, ctx_clean: torch.Tensor, target_flat: torch.Tensor) -> None:
        """Exact causal single-arrival Sherman-Morrison RLS write on clean (ctx_clean, target)."""
        dev = ctx_clean.device
        v_centered = (target_flat.detach() - self.value_center).to(device=dev)
        p_cap = self.rls_p_cap_mult / self.rls_reg
        max_diag = 0.0
        var_sum = 0.0
        for h in range(self.num_heads):
            s_buf: torch.Tensor = getattr(self, f"rls_s_{h}")
            p_buf: torch.Tensor = getattr(self, f"rls_p_{h}")
            v_buf: torch.Tensor = getattr(self, f"rls_v_{h}")
            work_dtype = s_buf.dtype
            k_i = self._rls_features(h, ctx_clean.detach().to(device=dev, dtype=work_dtype), dev, work_dtype)[0]
            q = p_buf @ k_i
            quad_prev = torch.dot(k_i, q)
            lev_prev = max(0.0, min(1.0, 1.0 - self.rls_reg * float(quad_prev.item())))
            denom = self.rff_gamma + quad_prev
            gain = q / denom
            err = v_centered[0].to(dtype=work_dtype) - (s_buf @ k_i)
            s_buf.add_(err.unsqueeze(1) * gain.unsqueeze(0))
            # Support-gated conditional residual variance tracker:
            # First-visit novelty (lev_prev < min_leverage) anchors 0.0 variance;
            # revisits record true residual MSE so stochastic forks drive hit -> 0.
            obs_var = (
                err.square().mean()
                if lev_prev >= self.rls_var_min_leverage
                else torch.zeros((), device=dev, dtype=work_dtype)
            )
            pred_var_prev = torch.dot(v_buf, k_i)
            v_buf.add_((obs_var - pred_var_prev) * gain)
            var_sum += float(F.relu(torch.dot(v_buf, k_i)).item())
            p_buf.sub_(gain.unsqueeze(1) * q.unsqueeze(0))
            if self.rff_gamma < 1.0:
                p_buf.div_(self.rff_gamma)
                dmax = float(torch.diagonal(p_buf).amax().item())
                if dmax > p_cap:
                    p_buf.mul_(p_cap / dmax)
                    dmax = p_cap
            else:
                dmax = float(torch.diagonal(p_buf).amax().item())
            if dmax > max_diag:
                max_diag = dmax
        self.last_rls_p_max_diag.fill_(max_diag)
        if self.num_heads > 0:
            self.last_rls_var_mean.fill_(var_sum / float(self.num_heads))
        self.rff_writes.add_(1)

    @torch.no_grad()
    def _write_rff_clean(self, ctx_clean: torch.Tensor, target_flat: torch.Tensor) -> None:
        """Write clean ``(ctx_clean -> target_flat - value_center)`` via T=1 fast path or RLS."""
        if self.rff_update_mode == "rls":
            self._write_rls_clean(ctx_clean, target_flat)
            return
        dev = ctx_clean.device
        v_centered = (target_flat.detach() - self.value_center).to(device=dev)
        x_step = ctx_clean.detach().unsqueeze(1)  # [1, 1, C]
        v_step = v_centered.unsqueeze(1)  # [1, 1, target_dim]
        tlen_one = torch.ones((1, 1), device=dev, dtype=torch.float32)
        for h, rff_h in enumerate(self.rff_bank):
            state_buf: torch.Tensor = getattr(self, f"rff_state_{h}")
            s_mat0, _, _ = rff_h.unpack_state(state_buf)
            init_aligned = rff_h.pack_state(
                s_mat0.to(device=dev, dtype=state_buf.dtype),
                x_step.to(device=dev, dtype=state_buf.dtype),
                tlen_one.to(device=dev, dtype=state_buf.dtype),
            )
            _, _, next_state = rff_h(
                x_step.to(dtype=state_buf.dtype),
                v_seq=v_step.to(dtype=state_buf.dtype),
                init_state=init_aligned,
            )
            state_buf.copy_(next_state.to(state_buf))
        self.rff_writes.add_(1)

    @torch.no_grad()
    def _commit_slot_observation(self) -> None:
        if (
            self.slot_router_mode == "off"
            or self._pending_target_flat is None
            or self.slot_encoder.numel() == 0
        ):
            return
        u = self._encode_slot_u(self._pending_target_flat)[0]
        cnt = int(self.slot_count.item())
        if cnt > 0:
            sq = (self.slot_centroids[:cnt] - u.unsqueeze(0)).square().sum(dim=-1)
            nearest = int(sq.argmin().item())
            min_sq = float(sq[nearest].item())
        else:
            nearest, min_sq = 0, float("inf")
        if cnt < len(self.slot_centroids) and (cnt == 0 or min_sq > self.slot_tol_sq):
            nearest = cnt
            self.slot_count.add_(1)
        vis = int(self.slot_visits[nearest].item()) + 1
        self.slot_centroids[nearest].add_((u - self.slot_centroids[nearest]) / float(vis))
        self.slot_visits[nearest].fill_(vis)

        ctx = (
            self._pending_ctx_clean
            if (self.context_dim > 0 and self._pending_ctx_clean is not None)
            else u.new_zeros(1, 1)
        )
        bucket = self._lookup_slot_ctx_bucket_sq(ctx, require_match=True)
        if bucket is None:
            occ = int(self.slot_ctx_count.item())
            if occ < self.ctx_bucket_capacity:
                bucket = occ
                self.slot_ctx_count.add_(1)
            else:
                bucket = int(self.slot_ctx_last.argmin().item())
            if self.context_dim > 0:
                self.slot_ctx_keys[bucket].copy_(ctx[0].to(self.slot_ctx_keys))
            self.slot_ctx_outcomes[bucket].zero_()
            self.slot_ctx_visits[bucket].zero_()
        b_vis = int(self.slot_ctx_visits[bucket].item()) + 1
        if self.context_dim > 0:
            self.slot_ctx_keys[bucket].add_(
                (ctx[0].to(self.slot_ctx_keys) - self.slot_ctx_keys[bucket]) / float(b_vis)
            )
        self.slot_ctx_outcomes[bucket, nearest].add_(1)
        self.slot_ctx_visits[bucket].fill_(b_vis)
        self.slot_ctx_last[bucket].copy_(self.assignment_updates)

        if self.slot_router_mode == "slot_rls" and not self.disable_memory and self.slot_rls_s.numel() > 0:
            anch = self.slot_centroids[nearest : nearest + 1]
            k_i = self._slot_rls_features(anch, self.slot_rls_s.dtype)[0]
            q = self.slot_rls_p @ k_i
            denom = self.rff_gamma + torch.dot(k_i, q)
            gain = q / denom
            v_c = self._pending_target_flat[0].to(self.slot_rls_s) - self.value_center
            err = v_c - (self.slot_rls_s @ k_i)
            self.slot_rls_s.add_(err.unsqueeze(1) * gain.unsqueeze(0))
            self.slot_rls_p.sub_(gain.unsqueeze(1) * q.unsqueeze(0))
            if self.rff_gamma < 1.0:
                self.slot_rls_p.div_(self.rff_gamma)
                p_cap = self.rls_p_cap_mult / self.slot_rls_reg
                dmax = float(torch.diagonal(self.slot_rls_p).amax().item())
                if dmax > p_cap:
                    self.slot_rls_p.mul_(p_cap / dmax)
            self.slot_rls_writes.add_(1)

    @torch.no_grad()
    def _commit_observation(self) -> None:
        if self._pending_target_flat is None:
            return
        if self.context_dim == 0 or self._pending_ctx_clean is None:
            self._commit_slot_observation()
            return
        ctx_clean = self._pending_ctx_clean.to(self.drift_state)
        target_flat = self._pending_target_flat.to(self.drift_state)
        dev = ctx_clean.device
        is_reset, step_msd = self._detect_episode_reset(ctx_clean)

        if is_reset:
            self.episode_reset_count.add_(1)
        elif int(self.has_prev_ctx.item()) > 0:
            if int(self.ctx_step_count.item()) == 0:
                self.ctx_step_diff_ema.fill_(step_msd)
            else:
                self.ctx_step_diff_ema.mul_(0.9).add_(0.1 * step_msd)
            self.ctx_step_count.add_(1)

        # 1. Online zero-norm bounded-gain Delta-Rule tangent map J: summary -> delta_ctx.
        if (
            not is_reset
            and int(self.has_prev_ctx.item()) > 0
            and int(self.has_target_summary.item()) > 0
        ):
            u_prev = self.last_target_summary.to(self.tangent_j)  # [1, S]
            d_ctx = ctx_clean - self.last_ctx_clean  # [1, C]
            u_sq = (u_prev * u_prev).sum()
            denom = 1.0 + u_sq
            pred_dctx = u_prev @ self.tangent_j.t()
            resid = d_ctx - pred_dctx
            j_next = self.tangent_decay * self.tangent_j + (self.tangent_lr / denom) * (resid.t() @ u_prev)
            self.tangent_j.copy_(j_next.clamp(-self.tangent_max_gain, self.tangent_max_gain))
            self.tangent_updates.add_(1)

        # 2. Primitive 1: update episode drift accumulator via causal_decay_reset_scan.
        if self._pending_fake_d is not None:
            err_flat = self._pending_fake_d.to(target_flat) - target_flat  # [1, target_dim]
            if self.drift_proj_mode == "tangent":
                err_sum = err_flat @ self.target_summary_proj.to(err_flat).t()
                delta_drift = self.drift_scale * (err_sum @ self.tangent_j.to(err_flat).t())
            else:
                delta_drift = self.drift_scale * (err_flat @ self.drift_proj_ortho.to(err_flat).t())
        else:
            delta_drift = torch.zeros_like(self.drift_state)

        ep_reset_t = torch.tensor([[is_reset]], device=dev, dtype=torch.bool)
        _, next_drift = causal_decay_reset_scan(
            delta_drift.detach().unsqueeze(1),
            self.drift_decay,
            episode_reset=ep_reset_t,
            init_state=self.drift_state,
            ema=False,
        )
        self.drift_state.copy_(next_drift.clamp(-self.drift_clip, self.drift_clip).to(self.drift_state))
        self.last_drift_msd.fill_(float(self.drift_state.square().mean().item()))

        # 3. Primitive 2: strictly post-commit clean RFF memory write (keep_memory_clean=True).
        if not self.disable_memory and self.num_heads > 0:
            self._write_rff_clean(ctx_clean, target_flat)

        # 4. Update 2-step detached target-summary & hit buffer for Dirac thermostat (0 raw frames).
        target_summary = (target_flat - self.value_center) @ self.target_summary_proj.to(target_flat).t()
        slot = int(self.thermostat_count.item()) % 2
        self.thermostat_target_buf[slot].copy_(target_summary[0].to(self.thermostat_target_buf))
        if self._pending_rff_hit is not None:
            hit_vec = self._pending_rff_hit[0].to(self.thermostat_hit_buf)
            self.thermostat_hit_buf[slot].copy_(hit_vec)
            self.last_rff_hit_mean.fill_(float(hit_vec.mean().item()))
        else:
            self.thermostat_hit_buf[slot].zero_()
        self.thermostat_count.add_(1)
        self.last_target_summary.copy_(target_summary.to(self.last_target_summary))
        self.has_target_summary.fill_(1)

        # 5. Update clean context carry and diagnostics.
        self.last_ctx_clean.copy_(ctx_clean)
        self.has_prev_ctx.fill_(1)
        self.explicit_reset.zero_()
        if self._pending_used_self_feed:
            self.self_feed_steps.add_(1)
        if self._pending_copy_weight_mean is not None:
            self.last_copy_weight_mean.fill_(float(self._pending_copy_weight_mean))
        if self._pending_dirac_p_drop is not None:
            self.last_dirac_p_drop.fill_(float(self._pending_dirac_p_drop))

        # 6. Post-commit zero-norm marginal / fork slot statistics & slot-keyed RFF-RLS.
        self._commit_slot_observation()

    def diagnostics(self) -> dict[str, Any]:
        return {
            "manipulator": self.manipulator_spec(),
            "critic_sampling": "uniform_clean_context_v1",
            "generator_sampling": (
                "pure_adversarial_clean_d_self_g_v1"
                if self.contraction_mode == "clean_d_self_g"
                else "pure_adversarial_clean_v1"
            ),
            "probe_forwards": int(self.probe_forwards.item()),
            "assignment_updates": int(self.assignment_updates.item()),
            "assignment_mass": self.assignment_mass.detach().cpu().tolist(),
            "target_retained": self._target is not None,
            "observation_state_retained": (
                self._pending_ctx_clean is not None
                or self._pending_target_flat is not None
                or self._pending_fake_d is not None
                or self._pending_rff_hit is not None
                or self._pending_ctx_self is not None
                or self._pending_slot_u is not None
                or self._ephemeral_slot_anchor is not None
                or bool(self._pending_used_self_feed)
            ),
            "source_sha256": _source_sha256_manifest(),
            "disable_memory": self.disable_memory,
            "rff_update_mode": self.rff_update_mode,
            "rls_reg": self.rls_reg,
            "rls_clamp_recall": self.rls_clamp_recall,
            "rls_var_tau": self.rls_var_tau,
            "rls_var_power": self.rls_var_power,
            "rls_var_min_leverage": self.rls_var_min_leverage,
            "slot_router_mode": self.slot_router_mode,
            "slot_count": int(self.slot_count.item()),
            "slot_ctx_count": int(self.slot_ctx_count.item()),
            "slot_rls_writes": int(self.slot_rls_writes.item()),
            "train_copy_drop_prob": self.train_copy_drop_prob,
            "contraction_mode": self.contraction_mode,
            "drift_proj_mode": self.drift_proj_mode,
            "rff_writes": int(self.rff_writes.item()),
            "self_feed_steps": int(self.self_feed_steps.item()),
            "episode_reset_count": int(self.episode_reset_count.item()),
            "tangent_updates": int(self.tangent_updates.item()),
            "last_rff_hit_mean": float(self.last_rff_hit_mean.item()),
            "last_copy_weight_mean": float(self.last_copy_weight_mean.item()),
            "last_dirac_p_drop": float(self.last_dirac_p_drop.item()),
            "last_drift_msd": float(self.last_drift_msd.item()),
            "last_rls_p_max_diag": float(self.last_rls_p_max_diag.item()),
            "last_rls_var_mean": float(self.last_rls_var_mean.item()),
        }
