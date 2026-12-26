"""Unified Frontier hybrid prior composing GAILConditionalReconstruction with v4 RLS & clean_d_self_g.

Layers :class:`CausalContractionPrior`'s exact Sherman-Morrison RLS over paired unit-energy
orthogonal Gaussian RFFs (``d_k=1536``, ``omega=(3.5, 4.0)``, quadratic conditional residual
variance gating, detached ``[0, 1]`` recall clamp), :class:`StickBreakingCopyGate`, and
calibrated ``clean_d_self_g`` rollout contraction on top of Frontier 6
:class:`GAILConditionalReconstruction` as the base ``p_head`` provider under strict
``batch_size=1``, ``seed=0``, ``replay_policy="none"``, ``rehearsal_batch=0`` execution.

Domain-agnostic 3-regime routing law (zero task-ID branching):
1. ``context_dim == 0``, discrete finite-prototype manifolds (``g_disc -> 1``), or localized
   mass-conserving equivariant wavepackets (``wavepacket_steps > 0``): ``cont_gate -> 0`` ->
   ``h_gate == 0`` -> bit-exact base Frontier 5/6 ``p_head``.
2. In-distribution stochastic multimodal forks (``pred_var >> rls_var_tau``): quadratic
   variance gate ``1 / (1 + (pred_var / rls_var_tau)^2)`` drives ``h_gate -> 0`` -> bit-exact
   base Frontier 5/6 multimodal ``p_head``.
3. In-distribution continuous deterministic dynamics (``cont_gate -> 1``, ``pred_var -> 0``,
   ``leverage >= hit_deadzone``): ``h_gate -> 1`` -> Sherman-Morrison RLS +
   :class:`StickBreakingCopyGate` (supervised via scale-invariant normalized relative MSE
   against strictly causal D-phase ``p_head_d``) + calibrated ``clean_d_self_g`` contraction
   (critic ``D`` strictly anchored on ``ctx_clean`` while ``G`` and the copy gate contract
   drifted ``ctx_self`` with Markov context-bypass shrinkage released on continuous regimes).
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
from .contraction_prior import (
    _check_finite_float,
    _check_int,
    _make_orthogonal_rff_weights,
    _make_orthonormal_projection,
    _validate_phases,
    _validate_rff_omegas,
)
from .copy_gate import StickBreakingCopyGate, compute_rff_gate_and_est
from .gail_prior import GAILConditionalReconstruction
from .rff_memory import rff_match_features
from .rollout_contraction import (
    CausalSelfFeedContraction,
    RolloutContractionSchedule,
    should_run_self_feed,
)

__all__ = ["HybridCausalContractionPrior"]

_HYBRID_SOURCE_FILES: tuple[str, ...] = (
    "hybrid_contraction_prior.py",
    "gail_prior.py",
    "contraction_prior.py",
    "causal_scan.py",
    "rff_memory.py",
    "copy_gate.py",
    "rollout_contraction.py",
)

_HYBRID_SHA256_CACHE: dict[str, str] | None = None


def _hybrid_source_sha256_manifest() -> dict[str, str]:
    global _HYBRID_SHA256_CACHE
    if _HYBRID_SHA256_CACHE is None:
        pkg_dir = Path(__file__).resolve().parent
        _HYBRID_SHA256_CACHE = {
            name: hashlib.sha256((pkg_dir / name).read_bytes()).hexdigest()
            for name in _HYBRID_SOURCE_FILES
        }
    return dict(_HYBRID_SHA256_CACHE)


class HybridCausalContractionPrior(GAILConditionalReconstruction):
    """Unified Frontier hybrid: GAILConditionalReconstruction + v4 RLS + CopyGate + clean_d_self_g."""

    additive_transform = True
    config_fields = GAILConditionalReconstruction.config_fields + (
        "disable_memory",
        "rff_omegas",
        "rff_d_k",
        "rff_gamma",
        "rls_reg",
        "rls_p_cap_mult",
        "rls_clamp_recall",
        "rls_var_tau",
        "rls_var_power",
        "rls_var_min_leverage",
        "hit_deadzone",
        "hit_full",
        "unbias_clamp",
        "gate_hidden_dim",
        "gate_init_bias",
        "gate_loss_weight",
        "gate_tie_penalty",
        "release_bypass_on_continuous",
        "drift_decay",
        "drift_scale",
        "drift_clip",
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
        disable_memory: bool = False,
        rff_omegas: Sequence[float] = (3.5, 4.0),
        rff_d_k: int = 1536,
        rff_gamma: float = 0.998,
        rls_reg: float = 0.01,
        rls_p_cap_mult: float = 10.0,
        rls_clamp_recall: bool = True,
        rls_var_tau: float = 0.007,
        rls_var_power: int = 2,
        rls_var_min_leverage: float = 0.5,
        hit_deadzone: float = 0.25,
        hit_full: float = 0.75,
        unbias_clamp: float = 1.0,
        gate_hidden_dim: int | None = None,
        gate_init_bias: float | Sequence[float] | None = (1.5, 3.5),
        gate_loss_weight: float = 1.0,
        gate_tie_penalty: float = 0.0,
        release_bypass_on_continuous: bool = True,
        drift_decay: float = 0.85,
        drift_scale: float = 3.5,
        drift_clip: float = 4.0,
        reset_jump_ratio: float = 35.0,
        contraction_mode: str = "clean_d_self_g",
        contraction_warmup_steps: int = 20,
        contraction_ramp_steps: int = 80,
        contraction_max_p_self: float = 0.75,
        contraction_period: int = 3,
        contraction_phases: Sequence[int] = (1, 2),
        contraction_clean_prefix_len: int = 1,
        keep_memory_clean: bool = True,
        **gail_kwargs: Any,
    ) -> None:
        gail_kwargs.pop("hybrid_contraction_prior", None)
        gail_kwargs.pop("contraction_prior", None)

        if not isinstance(disable_memory, bool):
            raise ValueError(f"disable_memory must be a bool, got {disable_memory!r}")
        if not isinstance(rls_clamp_recall, bool):
            raise ValueError(f"rls_clamp_recall must be a bool, got {rls_clamp_recall!r}")
        if not isinstance(release_bypass_on_continuous, bool):
            raise ValueError(
                f"release_bypass_on_continuous must be a bool, got {release_bypass_on_continuous!r}"
            )
        if not isinstance(keep_memory_clean, bool):
            raise ValueError(f"keep_memory_clean must be a bool, got {keep_memory_clean!r}")
        if contraction_mode == "clean_d_self_g" and not keep_memory_clean:
            raise ValueError("clean_d_self_g contraction requires keep_memory_clean=True")

        omegas = _validate_rff_omegas(rff_omegas)
        d_k = _check_int("rff_d_k", rff_d_k, minimum=2)
        if d_k % 2 != 0:
            raise ValueError(f"rff_d_k must be an even integer >= 2, got {d_k!r}")
        gamma = _check_finite_float("rff_gamma", rff_gamma, min_value=0.0, min_strict=True, max_value=1.0)
        r_reg = _check_finite_float("rls_reg", rls_reg, min_value=0.0, min_strict=True)
        r_cap_mult = _check_finite_float("rls_p_cap_mult", rls_p_cap_mult, min_value=1.0)
        r_var_tau = _check_finite_float("rls_var_tau", rls_var_tau, min_value=0.0)
        r_var_pow = _check_int("rls_var_power", rls_var_power, minimum=1)
        r_var_min_lev = _check_finite_float(
            "rls_var_min_leverage", rls_var_min_leverage, min_value=0.0, max_value=1.0
        )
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
        g_loss_w = _check_finite_float("gate_loss_weight", gate_loss_weight, min_value=0.0)
        g_tie_p = _check_finite_float("gate_tie_penalty", gate_tie_penalty, min_value=0.0)
        dr_decay = _check_finite_float("drift_decay", drift_decay, min_value=0.0, max_value=1.0)
        dr_scale = _check_finite_float("drift_scale", drift_scale, min_value=0.0)
        dr_clip = _check_finite_float("drift_clip", drift_clip, min_value=0.0, min_strict=True)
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

        super().__init__(generator, **gail_kwargs)

        self.disable_memory = disable_memory
        self.rff_omegas = omegas
        self.num_heads = len(omegas)
        self.rff_d_k = d_k
        self._rls_num_freqs = d_k // 2
        self._rls_scale = 1.0 / math.sqrt(float(max(1, self._rls_num_freqs)))
        self.rff_gamma = gamma
        self.rls_reg = r_reg
        self.rls_p_cap_mult = r_cap_mult
        self.rls_clamp_recall = rls_clamp_recall
        self.rls_var_tau = r_var_tau
        self.rls_var_power = r_var_pow
        self.rls_var_min_leverage = r_var_min_lev
        self.hit_deadzone = dz
        self.hit_full = hf
        self.unbias_clamp = uc
        self.gate_hidden_dim = g_hidden
        self.gate_init_bias = g_bias
        self.gate_loss_weight = g_loss_w
        self.gate_tie_penalty = g_tie_p
        self.release_bypass_on_continuous = release_bypass_on_continuous
        self.drift_decay = dr_decay
        self.drift_scale = dr_scale
        self.drift_clip = dr_clip
        self.reset_jump_ratio = r_jump
        self.contraction_mode = schedule.mode
        self.contraction_warmup_steps = schedule.warmup_steps
        self.contraction_ramp_steps = schedule.ramp_steps
        self.contraction_max_p_self = schedule.max_p_self
        self.contraction_period = schedule.period
        self.contraction_phases = phases_list
        self.contraction_clean_prefix_len = schedule.clean_prefix_len
        self.keep_memory_clean = schedule.keep_memory_clean

        self.target_dim = 64
        self.value_center = self.image_center
        self.context_dim = int(getattr(generator, "context_dim", 0))
        self.contraction = CausalSelfFeedContraction(schedule)

        if self.context_dim > 0:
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
            self.register_buffer("drift_state", torch.zeros(1, self.context_dim))
            self.register_buffer("last_ctx_clean", torch.zeros(1, self.context_dim))
        else:
            self.copy_gate = None
            self.register_buffer("drift_proj_ortho", torch.empty(0, 0))
            self.register_buffer("drift_state", torch.empty(1, 0))
            self.register_buffer("last_ctx_clean", torch.empty(1, 0))

        self.register_buffer("has_prev_ctx", torch.zeros((), dtype=torch.long))
        self.register_buffer("explicit_reset", torch.zeros((), dtype=torch.long))
        self.register_buffer("ctx_step_diff_ema", torch.zeros(()))
        self.register_buffer("ctx_step_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("rff_writes", torch.zeros((), dtype=torch.long))
        self.register_buffer("self_feed_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("episode_reset_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("last_rff_hit_mean", torch.zeros(()))
        self.register_buffer("last_copy_weight_mean", torch.zeros(()))
        self.register_buffer("last_drift_msd", torch.zeros(()))
        self.register_buffer("last_rls_p_max_diag", torch.zeros(()))
        self.register_buffer("last_rls_var_mean", torch.zeros(()))

        self._fallback_rng = torch.Generator(device="cpu")
        self._fallback_rng.manual_seed(self.encoder_seed + 31337)
        self._pending_p_head_d: torch.Tensor | None = None
        self._pending_p_head_g: torch.Tensor | None = None
        self._pending_fake_d: torch.Tensor | None = None
        self._pending_target_flat: torch.Tensor | None = None
        self._pending_rff_hit: torch.Tensor | None = None
        self._pending_ctx_self: torch.Tensor | None = None
        self._pending_used_self_feed: bool = False
        self._pending_is_reset: bool = False

        ref_tensor = next(generator.parameters(), None)
        if ref_tensor is None:
            ref_tensor = next(generator.buffers(), None)
        if ref_tensor is not None:
            self.to(device=ref_tensor.device)

    def _rng(self) -> torch.Generator:
        return self.routing_generator if self.routing_generator is not None else self._fallback_rng

    def _clear_hybrid_pending(self) -> None:
        self._pending_p_head_d = None
        self._pending_p_head_g = None
        self._pending_fake_d = None
        self._pending_target_flat = None
        self._pending_rff_hit = None
        self._pending_ctx_self = None
        self._pending_used_self_feed = False
        self._pending_is_reset = False

    def _restore_clean_generator_context(self) -> None:
        if self.context_dim == 0 or self._pending_context is None:
            return
        model = self._generator()
        if model is None:
            return
        active = getattr(model, "active_context", None)
        if isinstance(active, torch.Tensor) and tuple(active.shape) == (1, self.context_dim):
            with torch.no_grad():
                active.copy_(self._pending_context.unsqueeze(0).to(active))

    @torch.no_grad()
    def reset_episode(self) -> None:
        """Signal an explicit causal episode boundary before the next step."""
        self.explicit_reset.fill_(1)
        if self.context_dim > 0:
            self.drift_state.zero_()

    def bind(self, base_prior: nn.Module) -> None:
        super().bind(base_prior)
        self.to(device=base_prior.z.device)

    @torch.no_grad()
    def _cont_manifold_gate(self) -> float:
        """Causal continuous non-wavepacket manifold gate in ``[0, 1]`` (zero task branching)."""
        if self.context_dim == 0 or self.disable_memory:
            return 0.0
        if self._has_wavepacket_mode() and (self._pending_wavepacket or int(self.wavepacket_steps.item()) > 0):
            return 0.0
        if int(self.assoc_updates.item()) <= self.context_dim:
            return 0.0
        return max(0.0, min(1.0, 1.0 - self._disc_gate()))

    @torch.no_grad()
    def _detect_episode_reset(self, ctx_clean_2d: torch.Tensor) -> tuple[bool, float]:
        if self.context_dim == 0:
            return False, 0.0
        if int(self.has_prev_ctx.item()) == 0 or int(self.explicit_reset.item()) > 0:
            return True, 0.0
        step_msd = float((ctx_clean_2d - self.last_ctx_clean).square().mean().item())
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
        """Stateless read-only query across all H RLS heads gated by ``cont_manifold_gate``."""
        dev = ctx.device
        ctx_w = ctx.detach().to(device=dev, dtype=work_dtype)
        cg = self._cont_manifold_gate()
        recalls: list[torch.Tensor] = []
        hits: list[torch.Tensor] = []
        lo = 1e-6 - self.value_center
        hi = (1.0 - 1e-6) - self.value_center
        for h in range(self.num_heads):
            k_q = self._rls_features(h, ctx_w, dev, work_dtype)
            s_2d: torch.Tensor = getattr(self, f"rls_s_{h}").detach().to(device=dev, dtype=work_dtype)
            p_2d: torch.Tensor = getattr(self, f"rls_p_{h}").detach().to(device=dev, dtype=work_dtype)
            rec_h = k_q @ s_2d.t()
            if self.rls_clamp_recall:
                rec_h = rec_h.clamp(lo, hi)
            recalls.append(rec_h)
            if cg <= 0.0:
                hits.append(torch.zeros(ctx_w.shape[0], device=dev, dtype=work_dtype))
                continue
            quad = ((k_q @ p_2d) * k_q).sum(dim=-1)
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
            hits.append(hit_h * cg)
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

    @contextmanager
    def training_target(self, frame: torch.Tensor):
        self._clear_hybrid_pending()
        self._pending_target_flat = frame.detach().reshape(1, self.target_dim).to(self.drift_state).clone()
        try:
            with super().training_target(frame):
                if self.context_dim > 0 and self._pending_context is not None:
                    c2d = self._pending_context.unsqueeze(0).to(self.drift_state)
                    self._pending_is_reset, _ = self._detect_episode_reset(c2d)
                yield
        finally:
            self._restore_clean_generator_context()
            self._clear_hybrid_pending()

    def sample_indices(self, base_prior: nn.Module, batch_size: int, *, generator: torch.Generator | None = None):
        indices = super().sample_indices(base_prior, batch_size, generator=generator)
        if self._phase == 1:
            self._restore_clean_generator_context()
            return indices
        if (
            self._phase == 2
            and self.training
            and self.context_dim > 0
            and not self.disable_memory
            and self._cont_manifold_gate() > 0.5
            and self.contraction_mode == "clean_d_self_g"
            and self._pending_context is not None
            and int(self.has_prev_ctx.item()) > 0
            and should_run_self_feed(int(self.assignment_updates.item()), self.contraction.schedule)
        ):
            with torch.no_grad():
                ctx_clean_2d = self._pending_context.unsqueeze(0).to(self.drift_state)
                ctx_drift = (ctx_clean_2d + self.drift_state).clamp(-self.context_clip, self.context_clip)
                ctx_pair = torch.stack((self.last_ctx_clean, ctx_clean_2d), dim=1)
                drift_pair = torch.stack((ctx_drift, ctx_drift), dim=1)
                ep_reset = torch.tensor(
                    [[False, self._pending_is_reset]],
                    device=ctx_pair.device,
                    dtype=torch.bool,
                )
                ctx_out, use_mask = self.contraction(
                    ctx_pair,
                    drift_pair,
                    step=int(self.assignment_updates.item()),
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
        return indices

    def _apply_copy_gate(
        self,
        p_head: torch.Tensor,
        ctx_2d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.copy_gate is not None
        bsz = int(p_head.shape[0])
        gate_dtype = self.copy_gate.copy_gate_pre.weight.dtype
        work_dtype = torch.promote_types(p_head.dtype, gate_dtype)
        p_w = p_head.reshape(bsz, self.target_dim).to(dtype=work_dtype)
        p_c = p_w - self.value_center
        rff_rec_1, rff_hit_1 = self._query_rff_readonly(
            ctx_2d.to(device=p_head.device, dtype=work_dtype),
            work_dtype=work_dtype,
        )
        ctx_b = ctx_2d.to(device=p_head.device, dtype=work_dtype).expand(bsz, -1)
        rec_b = rff_rec_1.expand(bsz, -1, -1)
        hit_b = rff_hit_1.expand(bsz, -1)
        match_feat = rff_match_features(
            p_c.detach(),
            rec_b,
            hit_b,
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            unbias_clamp=self.unbias_clamp,
        )
        h_in = torch.cat((ctx_b, match_feat.to(dtype=work_dtype)), dim=-1)
        gate_out = self.copy_gate(p_c, h_in, rec_b, hit_b, disable_memory=False, return_details=True)
        any_hit = (gate_out.h_gate > 0.0).any(dim=-1, keepdim=True)
        p_out = torch.where(any_hit, gate_out.p_out + self.value_center, p_w).to(dtype=p_head.dtype)
        return p_out.reshape_as(p_head), gate_out.head_weights, rff_hit_1

    def postprocess_generated(self, generated: torch.Tensor) -> torch.Tensor:
        if not isinstance(generated, torch.Tensor) or not generated.is_floating_point() or generated.ndim < 2:
            raise ValueError("postprocess_generated requires a floating tensor with batch dimension")
        bsz = int(generated.shape[0])
        if bsz < 1 or generated[0].numel() != self.target_dim:
            raise ValueError(
                f"generated must have B >= 1 and {self.target_dim} elements per sample, "
                f"got shape {tuple(generated.shape)}"
            )
        in_train = self._target is not None
        is_d = in_train and self._phase == 1
        is_g = in_train and self._phase == 2
        try:
            if self.disable_memory or self.context_dim == 0 or self.copy_gate is None:
                if is_d:
                    self._pending_fake_d = generated.detach().reshape(bsz, self.target_dim)[:1].clone()
                return generated
            if is_g:
                # Keep base Frontier p_head_g 100% un-starved; StickBreakingCopyGate is
                # supervised apples-to-apples against causal D-phase p_head_d in regularize().
                self._pending_p_head_g = generated
                return generated
            ctx_1d = self._pending_context if in_train else self._current_context()
            if ctx_1d is None or ctx_1d.numel() == 0:
                return generated
            ctx_2d = ctx_1d.unsqueeze(0)
            if is_d:
                self._pending_p_head_d = generated.detach().clone()
            out, _, rff_hit_1 = self._apply_copy_gate(generated, ctx_2d)
            if is_d:
                self._pending_rff_hit = rff_hit_1.detach().clone()
                self._pending_fake_d = out.detach().reshape(bsz, self.target_dim)[:1].clone()
            return out
        finally:
            if is_g and self._pending_used_self_feed:
                self._restore_clean_generator_context()

    def regularize(self, raw_rows, *, sampled_codes=None, indices=None, generated=None, logits=None):
        p_head_g = self._pending_p_head_g if self._pending_p_head_g is not None else generated
        self._pending_p_head_g = None
        cg = self._cont_manifold_gate()
        orig_cbw = self.context_bypass_weight
        # On continuous dynamical manifolds, release Markov context-bypass shrinkage so G can
        # genuinely contract causally drifted ctx_self under clean_d_self_g.
        if self.release_bypass_on_continuous and cg > 0.5:
            self.context_bypass_weight = 0.0
        try:
            total = super().regularize(
                raw_rows,
                sampled_codes=sampled_codes,
                indices=indices,
                generated=p_head_g,
                logits=logits,
            )
        finally:
            self.context_bypass_weight = orig_cbw

        if (
            self.disable_memory
            or self.context_dim == 0
            or self.copy_gate is None
            or not self.training
            or self._target is None
            or self._pending_p_head_d is None
            or self._pending_context is None
            or int(self.rff_writes.item()) == 0
            or cg <= 1e-4
            or self.gate_loss_weight <= 0.0
        ):
            return total

        # Strictly apples-to-apples scale-invariant normalized relative-MSE gate supervision
        # comparing causal D-phase p_head_d(ctx_clean) vs RLS recall at ctx_clean.
        ctx_clean_2d = self._pending_context.unsqueeze(0).to(self.drift_state)
        p_head_det = self._pending_p_head_d.detach()
        e_head = (p_head_det - self._target).square().mean().detach()
        p_gate_clean, w_clean, _ = self._apply_copy_gate(p_head_det, ctx_clean_2d)
        loss_gate = (p_gate_clean - self._target).square().mean() / (e_head + 1e-6)
        if self.gate_tie_penalty > 0.0:
            loss_gate = loss_gate + self.gate_tie_penalty * w_clean.sum(dim=-1).mean()
        with torch.no_grad():
            self.last_copy_weight_mean.fill_(float(w_clean.detach().sum(dim=-1).mean().item()))
        scale = self.gate_loss_weight / max(self.penalty_weight, 1e-6)
        return total + scale * loss_gate

    @torch.no_grad()
    def _write_rls_clean(self, ctx_clean: torch.Tensor, target_flat: torch.Tensor) -> None:
        dev = ctx_clean.device
        v_centered = (target_flat.detach() - self.value_center).to(device=dev)
        p_cap = self.rls_p_cap_mult / self.rls_reg
        max_diag = 0.0
        var_sum = 0.0
        for h in range(self.num_heads):
            s_buf: torch.Tensor = getattr(self, f"rls_s_{h}")
            p_buf: torch.Tensor = getattr(self, f"rls_p_{h}")
            v_buf: torch.Tensor = getattr(self, f"rls_v_{h}")
            wd = s_buf.dtype
            k_i = self._rls_features(h, ctx_clean.detach().to(device=dev, dtype=wd), dev, wd)[0]
            q = p_buf @ k_i
            quad_prev = torch.dot(k_i, q)
            lev_prev = max(0.0, min(1.0, 1.0 - self.rls_reg * float(quad_prev.item())))
            gain = q / (self.rff_gamma + quad_prev)
            err = v_centered[0].to(dtype=wd) - (s_buf @ k_i)
            s_buf.add_(err.unsqueeze(1) * gain.unsqueeze(0))
            obs_var = (
                err.square().mean()
                if lev_prev >= self.rls_var_min_leverage
                else torch.zeros((), device=dev, dtype=wd)
            )
            v_buf.add_((obs_var - torch.dot(v_buf, k_i)) * gain)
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
    def _commit_observation(self, context, feature) -> None:
        super()._commit_observation(context, feature)
        if self.context_dim == 0 or context is None or context.numel() == 0 or self._pending_target_flat is None:
            return
        ctx_clean = context.unsqueeze(0).to(self.drift_state)
        target_flat = self._pending_target_flat.to(self.drift_state)
        is_reset, step_msd = self._detect_episode_reset(ctx_clean)
        if is_reset:
            self.episode_reset_count.add_(1)
        elif int(self.has_prev_ctx.item()) > 0:
            if int(self.ctx_step_count.item()) == 0:
                self.ctx_step_diff_ema.fill_(step_msd)
            else:
                self.ctx_step_diff_ema.mul_(0.9).add_(0.1 * step_msd)
            self.ctx_step_count.add_(1)

        if self._pending_fake_d is not None:
            err_flat = self._pending_fake_d.to(target_flat) - target_flat
            delta_drift = self.drift_scale * (err_flat @ self.drift_proj_ortho.to(err_flat).t())
        else:
            delta_drift = torch.zeros_like(self.drift_state)
        ep_reset_t = torch.tensor([[is_reset]], device=ctx_clean.device, dtype=torch.bool)
        _, next_drift = causal_decay_reset_scan(
            delta_drift.detach().unsqueeze(1),
            self.drift_decay,
            episode_reset=ep_reset_t,
            init_state=self.drift_state,
            ema=False,
        )
        self.drift_state.copy_(next_drift.clamp(-self.drift_clip, self.drift_clip).to(self.drift_state))
        self.last_drift_msd.fill_(float(self.drift_state.square().mean().item()))

        if not self.disable_memory and self.num_heads > 0:
            self._write_rls_clean(ctx_clean, target_flat)

        if self._pending_rff_hit is not None:
            self.last_rff_hit_mean.fill_(float(self._pending_rff_hit.mean().item()))
        self.last_ctx_clean.copy_(ctx_clean)
        self.has_prev_ctx.fill_(1)
        self.explicit_reset.zero_()
        if self._pending_used_self_feed:
            self.self_feed_steps.add_(1)

    def diagnostics(self) -> dict[str, Any]:
        result = super().diagnostics()
        result.update(
            source_sha256=_hybrid_source_sha256_manifest(),
            disable_memory=self.disable_memory,
            rls_reg=self.rls_reg,
            rls_clamp_recall=self.rls_clamp_recall,
            rls_var_tau=self.rls_var_tau,
            rls_var_power=self.rls_var_power,
            rls_var_min_leverage=self.rls_var_min_leverage,
            contraction_mode=self.contraction_mode,
            release_bypass_on_continuous=self.release_bypass_on_continuous,
            rff_writes=int(self.rff_writes.item()),
            self_feed_steps=int(self.self_feed_steps.item()),
            episode_reset_count=int(self.episode_reset_count.item()),
            last_rff_hit_mean=float(self.last_rff_hit_mean.item()),
            last_copy_weight_mean=float(self.last_copy_weight_mean.item()),
            last_drift_msd=float(self.last_drift_msd.item()),
            last_rls_p_max_diag=float(self.last_rls_p_max_diag.item()),
            last_rls_var_mean=float(self.last_rls_var_mean.item()),
            cont_manifold_gate=float(self._cont_manifold_gate()),
            observation_state_retained=(
                bool(result.get("observation_state_retained", False))
                or self._pending_p_head_d is not None
                or self._pending_p_head_g is not None
                or self._pending_fake_d is not None
                or self._pending_target_flat is not None
                or self._pending_rff_hit is not None
                or self._pending_ctx_self is not None
                or bool(self._pending_used_self_feed)
            ),
        )
        return result
