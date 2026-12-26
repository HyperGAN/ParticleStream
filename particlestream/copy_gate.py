"""Bounded stick-breaking convex-complement copy gate and self-regulating Dirac thermostat.

Domain-agnostic primitives for safely combining a base particle head ``p_head``
with multi-scale associative memory readouts ``(rff_recall, rff_hit)``:

* :func:`compute_rff_hit_gate` & :func:`compute_rff_gate_and_est` — deadzone hit
  gating (zeroing low-confidence cross-talk) paired with bounded debiased recall
  ``r_est`` guaranteeing closed-loop gain ``<= 1.0``.
* :func:`apply_stick_breaking_copy` — descending-priority (``h = H - 1 .. 0``,
  longest/most-specific scale overrides shorter scales) convex-complement
  stick-breaking blend using functional ``torch.sigmoid`` strictly on scalar
  mixing weights. Yields bit-exact ``p_head`` on miss (``h_gate == 0``) or
  ``disable_memory=True``.
* :class:`StickBreakingCopyGate` — 2-layer zero-norm, zero-softmax, zero-buffer
  gate network over ``cat(h_ctx, h_gate.detach())`` with ``detach_gate=True``
  support (conditional-only gate supervision) and ``_fwad_path_is_attn_free = True``.
* :func:`compute_dirac_copy_drop_prob`, :func:`mask_rff_hit_dirac`, and
  :class:`SelfRegulatingDiracThermostat` — zero-norm, zero-softmax,
  zero-task-branching self-regulating thermostat that stochastically drops all
  memory heads simultaneously per row during training ONLY when batch targets
  are near-constant and memory hit gates are saturated, keeping ``p_head``
  supervised against closed-loop integrator drift while staying strictly inactive
  on diverse streams and during evaluation.

All components obey the strict ParticleStream architectural invariants:
zero normalization layers/ops, zero softmax ops, zero ``nn.Sigmoid``/``nn.Tanh``
modules, zero output-head squashing, and zero auxiliary reconstruction losses.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal, overload

import torch
import torch.nn.functional as F
from torch import nn


__all__ = [
    "CopyGateOutput",
    "DiracThermostatStats",
    "SelfRegulatingDiracThermostat",
    "StickBreakingCopyGate",
    "apply_stick_breaking_copy",
    "compute_dirac_copy_drop_prob",
    "compute_rff_gate_and_est",
    "compute_rff_hit_gate",
    "mask_rff_hit_dirac",
]


def _check_int(name: str, value: Any, *, minimum: int = 1) -> int:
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


def _validate_deadzone_params(hit_deadzone: float, hit_full: float) -> tuple[float, float, float]:
    dz = _check_float("hit_deadzone", hit_deadzone, min_value=0.0)
    hf = _check_float("hit_full", hit_full, min_value=dz)
    span = max(hf - dz, 1e-4)
    return dz, hf, span


def _validate_floating_tensor(name: str, tensor: Any, *, min_ndim: int = 1) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor, got dtype={tensor.dtype}")
    if tensor.ndim < min_ndim:
        raise ValueError(f"{name} must have at least {min_ndim} dimensions, got shape={tuple(tensor.shape)}")
    return tensor


def _normalize_init_bias(
    num_heads: int,
    init_bias: float | Sequence[float] | None,
) -> tuple[float, ...]:
    if init_bias is None:
        if num_heads == 2:
            return (-1.5, 0.0)
        return tuple(-0.5 for _ in range(num_heads))
    if isinstance(init_bias, (int, float)) and not isinstance(init_bias, bool):
        val = _check_float("init_bias", init_bias)
        return tuple(val for _ in range(num_heads))
    if isinstance(init_bias, Sequence) and not isinstance(init_bias, (str, bytes)):
        if len(init_bias) != num_heads:
            raise ValueError(
                f"init_bias length ({len(init_bias)}) must match num_heads ({num_heads})"
            )
        return tuple(_check_float(f"init_bias[{idx}]", item) for idx, item in enumerate(init_bias))
    raise ValueError(
        f"init_bias must be None, a finite float, or a sequence of {num_heads} finite floats, "
        f"got {init_bias!r}"
    )


def compute_rff_hit_gate(
    rff_hit: torch.Tensor,
    *,
    hit_deadzone: float = 0.40,
    hit_full: float = 0.80,
) -> torch.Tensor:
    """Map raw associative memory hit scores to deadzone-gated confidences in ``[0, 1]``.

    Args:
        rff_hit: Floating-point hit tensor of shape ``[..., H]`` (arbitrary leading dims).
        hit_deadzone: Lower hit threshold at or below which the gate is exactly ``0.0``.
        hit_full: Upper hit threshold at or above which the gate saturates to ``1.0``.

    Returns:
        Deadzone-gated confidence tensor ``h_gate`` of shape ``[..., H]`` in ``[0, 1]``.
    """
    hit = _validate_floating_tensor("rff_hit", rff_hit, min_ndim=1)
    if hit.shape[-1] < 1:
        raise ValueError(f"rff_hit last dimension H must be >= 1, got shape={tuple(hit.shape)}")
    dz, _, span = _validate_deadzone_params(hit_deadzone, hit_full)
    h_pos = F.relu(hit).clamp_max(1.0)
    return ((h_pos - dz) / span).clamp(0.0, 1.0)


def compute_rff_gate_and_est(
    rff_recall: torch.Tensor,
    rff_hit: torch.Tensor,
    *,
    hit_deadzone: float = 0.40,
    hit_full: float = 0.80,
    unbias_clamp: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute deadzone hit gate ``h_gate`` and bounded debiased recall ``r_est``.

    Debiasing divides ``rff_recall`` by ``max(clamp(relu(rff_hit), 0, 1), unbias_clamp)``
    so high-confidence recalls undo associative decay shrinkage while keeping closed-loop
    gain strictly ``<= 1.0`` (``||r_est|| <= (h_pos / max(h_pos, unbias_clamp)) ||v|| <= ||v||``).

    Args:
        rff_recall: Raw recalled values of shape ``[..., H, D]`` (e.g. ``[B, H, D]`` or
            ``[B, T, H, D]``).
        rff_hit: Raw hit scores of shape ``[..., H]`` matching ``rff_recall.shape[:-1]``.
        hit_deadzone: Lower hit threshold at or below which ``h_gate == 0.0``.
        hit_full: Upper hit threshold at or above which ``h_gate == 1.0``.
        unbias_clamp: Positive lower clamp on the debiasing denominator (default ``0.85``).

    Returns:
        Tuple ``(h_gate, r_est)`` with shapes ``[..., H]`` and ``[..., H, D]``.
    """
    rec = _validate_floating_tensor("rff_recall", rff_recall, min_ndim=2)
    hit = _validate_floating_tensor("rff_hit", rff_hit, min_ndim=1)
    if hit.ndim != rec.ndim - 1 or tuple(hit.shape) != tuple(rec.shape[:-1]):
        raise ValueError(
            f"rff_hit shape {tuple(hit.shape)} must match rff_recall.shape[:-1] {tuple(rec.shape[:-1])}"
        )
    if hit.shape[-1] < 1:
        raise ValueError(f"num_heads H must be >= 1, got rff_hit shape={tuple(hit.shape)}")
    dz, _, span = _validate_deadzone_params(hit_deadzone, hit_full)
    uc = _check_float("unbias_clamp", unbias_clamp, min_value=0.0, min_strict=True)

    h_pos = F.relu(hit).clamp_max(1.0)
    h_gate = ((h_pos - dz) / span).clamp(0.0, 1.0)
    denom = h_pos.clamp_min(uc).unsqueeze(-1)
    r_est = rec / denom
    return h_gate, r_est


def _stick_breaking_blend(
    p_head: torch.Tensor,
    r_est: torch.Tensor,
    h_gate: torch.Tensor,
    gate_logits: torch.Tensor,
    *,
    return_weights: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Internal descending-priority convex-complement stick-breaking kernel."""
    num_heads = r_est.shape[-2]
    work_dtype = torch.promote_types(
        torch.promote_types(p_head.dtype, r_est.dtype),
        torch.promote_types(h_gate.dtype, gate_logits.dtype),
    )
    p_in = p_head if p_head.dtype == work_dtype else p_head.to(dtype=work_dtype)
    r_in = r_est if r_est.dtype == work_dtype else r_est.to(dtype=work_dtype)
    hg_in = h_gate if h_gate.dtype == work_dtype else h_gate.to(dtype=work_dtype)
    gl_in = gate_logits if gate_logits.dtype == work_dtype else gate_logits.to(dtype=work_dtype)

    # Functional torch.sigmoid strictly on scalar convex mixing weights (never on particle outputs).
    g_sig = torch.sigmoid(gl_in)

    top_idx = num_heads - 1
    w_top = hg_in[..., top_idx : top_idx + 1] * g_sig[..., top_idx : top_idx + 1]
    acc = w_top * r_in[..., top_idx, :]
    rem = (1.0 - w_top).clamp_min(0.0)

    weights_rev: list[torch.Tensor] | None = [w_top] if return_weights else None
    for h_idx in range(num_heads - 2, -1, -1):
        w_h = rem * hg_in[..., h_idx : h_idx + 1] * g_sig[..., h_idx : h_idx + 1]
        acc = acc + w_h * r_in[..., h_idx, :]
        rem = (rem - w_h).clamp_min(0.0)
        if weights_rev is not None:
            weights_rev.append(w_h)

    p_out = rem * p_in + acc
    if weights_rev is None:
        return p_out, None, None
    head_weights = torch.cat(list(reversed(weights_rev)), dim=-1)
    base_weight = rem.squeeze(-1)
    return p_out, head_weights, base_weight


def apply_stick_breaking_copy(
    p_head: torch.Tensor,
    r_est: torch.Tensor,
    h_gate: torch.Tensor,
    gate_logits: torch.Tensor,
    *,
    disable_memory: bool = False,
) -> torch.Tensor:
    """Blend ``p_head`` and multi-scale ``r_est`` via descending-priority stick-breaking.

    Heads are applied in strictly descending index order ``h = H - 1, ..., 0`` so
    longer/more-specific memory scales override colliding shorter scales:

    .. math::
        w_h = \\text{rem}_h \\cdot h_{\\text{gate},h} \\cdot \\sigma(g_h), \\qquad
        \\text{rem}_{h-1} = \\max(\\text{rem}_h - w_h, 0), \\qquad
        p_{\\text{out}} = \\text{rem}_{-1} \\cdot p_{\\text{head}} + \\sum_{h=0}^{H-1} w_h r_{\\text{est},h}.

    All weights are non-negative and sum to ``1.0``, bounding closed-loop gain by ``1.0``.
    On memory miss (``h_gate == 0``) or ``disable_memory=True``, returns bit-exact ``p_head``.

    Args:
        p_head: Base head output of shape ``[..., D]``.
        r_est: Bounded debiased recall of shape ``[..., H, D]``.
        h_gate: Deadzone hit gate of shape ``[..., H]`` in ``[0, 1]``.
        gate_logits: Unbounded scalar gate logits of shape ``[..., H]``.
        disable_memory: If ``True``, bypasses memory completely and returns ``p_head`` directly.

    Returns:
        Convexly blended output tensor of shape ``[..., D]``.
    """
    p_t = _validate_floating_tensor("p_head", p_head, min_ndim=1)
    r_t = _validate_floating_tensor("r_est", r_est, min_ndim=2)
    hg_t = _validate_floating_tensor("h_gate", h_gate, min_ndim=1)
    gl_t = _validate_floating_tensor("gate_logits", gate_logits, min_ndim=1)

    lead = tuple(p_t.shape[:-1])
    d_out = p_t.shape[-1]
    if r_t.ndim != p_t.ndim + 1 or tuple(r_t.shape[:-2]) != lead or r_t.shape[-1] != d_out:
        raise ValueError(
            f"r_est shape {tuple(r_t.shape)} incompatible with p_head shape {tuple(p_t.shape)}"
        )
    num_heads = r_t.shape[-2]
    if num_heads < 1:
        raise ValueError(f"num_heads H must be >= 1, got r_est shape={tuple(r_t.shape)}")
    expected_h = (*lead, num_heads)
    if tuple(hg_t.shape) != expected_h:
        raise ValueError(f"h_gate shape {tuple(hg_t.shape)} must match {expected_h}")
    if tuple(gl_t.shape) != expected_h:
        raise ValueError(f"gate_logits shape {tuple(gl_t.shape)} must match {expected_h}")

    if disable_memory:
        return p_t

    p_out, _, _ = _stick_breaking_blend(p_t, r_t, hg_t, gl_t, return_weights=False)
    return p_out


@dataclass(frozen=True)
class CopyGateOutput:
    """Detailed outputs returned by :class:`StickBreakingCopyGate` when ``return_details=True``.

    Attributes:
        p_out: Convexly blended output tensor of shape ``[..., D]``.
        h_gate: Deadzone hit confidence tensor of shape ``[..., H]`` in ``[0, 1]``.
        r_est: Bounded debiased recall tensor of shape ``[..., H, D]``.
        gate_logits: Per-head scalar gate logits of shape ``[..., H]`` (detached when
            ``detach_gate=True``).
        head_weights: Effective stick-breaking convex weights of shape ``[..., H]``.
        base_weight: Remaining convex weight assigned to ``p_head`` of shape ``[...]``,
            satisfying ``head_weights.sum(dim=-1) + base_weight == 1.0``.
    """

    p_out: torch.Tensor
    h_gate: torch.Tensor
    r_est: torch.Tensor
    gate_logits: torch.Tensor
    head_weights: torch.Tensor
    base_weight: torch.Tensor


class StickBreakingCopyGate(nn.Module):
    """Zero-norm 2-layer stick-breaking convex-complement associative copy gate.

    Computes per-head gate logits directly from ``cat(h_ctx, h_gate.detach())`` so
    high-hit associative queries are isolated from zero-hit filler in ``h_ctx``, then
    applies descending-priority convex-complement stick-breaking via
    :func:`apply_stick_breaking_copy`.

    Supports ``detach_gate=True`` (``copy_gate_cond_only``) so unconditional critics
    receive the blended particles while sending exact ``0.0`` gradient to both
    ``copy_gate_pre`` and ``copy_gate``, leaving gate supervision exclusively to
    conditional critics.
    """

    _fwad_path_is_attn_free: bool = True

    def __init__(
        self,
        d_ctx: int,
        num_heads: int = 2,
        *,
        hit_deadzone: float = 0.40,
        hit_full: float = 0.80,
        unbias_clamp: float = 0.85,
        gate_hidden_dim: int | None = None,
        init_bias: float | Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.d_ctx = _check_int("d_ctx", d_ctx, minimum=0)
        self.num_heads = _check_int("num_heads", num_heads, minimum=1)
        dz, hf, _ = _validate_deadzone_params(hit_deadzone, hit_full)
        self.hit_deadzone = dz
        self.hit_full = hf
        self.unbias_clamp = _check_float("unbias_clamp", unbias_clamp, min_value=0.0, min_strict=True)
        self.gate_hidden_dim = (
            min(64, max(32, self.d_ctx // 4))
            if gate_hidden_dim is None
            else _check_int("gate_hidden_dim", gate_hidden_dim, minimum=1)
        )
        self.init_bias = _normalize_init_bias(self.num_heads, init_bias)

        in_dim = self.d_ctx + self.num_heads
        self.copy_gate_pre = nn.Linear(in_dim, self.gate_hidden_dim, bias=True)
        self.copy_gate = nn.Linear(self.gate_hidden_dim, self.num_heads, bias=True)
        self._reset_gate_parameters()

    def _reset_gate_parameters(self) -> None:
        in_dim = self.d_ctx + self.num_heads
        with torch.no_grad():
            nn.init.normal_(self.copy_gate_pre.weight, mean=0.0, std=0.70 / math.sqrt(in_dim))
            nn.init.zeros_(self.copy_gate_pre.bias)
            nn.init.normal_(
                self.copy_gate.weight,
                mean=0.0,
                std=0.05 / math.sqrt(self.gate_hidden_dim),
            )
            self.copy_gate.bias.copy_(
                torch.tensor(self.init_bias, device=self.copy_gate.bias.device, dtype=self.copy_gate.bias.dtype)
            )

    def compute_gate_logits(self, h_ctx: torch.Tensor, h_gate: torch.Tensor) -> torch.Tensor:
        """Compute per-head scalar gate logits from ``cat(h_ctx, h_gate.detach())``."""
        ctx = _validate_floating_tensor("h_ctx", h_ctx, min_ndim=1)
        hg = _validate_floating_tensor("h_gate", h_gate, min_ndim=1)
        if ctx.shape[-1] != self.d_ctx:
            raise ValueError(f"h_ctx last dim {ctx.shape[-1]} != expected d_ctx={self.d_ctx}")
        if hg.shape[-1] != self.num_heads:
            raise ValueError(f"h_gate last dim {hg.shape[-1]} != expected num_heads={self.num_heads}")
        if tuple(ctx.shape[:-1]) != tuple(hg.shape[:-1]):
            raise ValueError(
                f"h_ctx leading shape {tuple(ctx.shape[:-1])} != h_gate leading shape {tuple(hg.shape[:-1])}"
            )
        h_gate_det = hg.detach().to(device=ctx.device, dtype=ctx.dtype)
        gate_in = torch.cat((ctx, h_gate_det), dim=-1)
        return self.copy_gate(F.gelu(self.copy_gate_pre(gate_in)))

    @overload
    def forward(
        self,
        p_head: torch.Tensor,
        h_ctx: torch.Tensor,
        rff_recall: torch.Tensor,
        rff_hit: torch.Tensor,
        *,
        disable_memory: bool = False,
        detach_gate: bool = False,
        return_details: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def forward(
        self,
        p_head: torch.Tensor,
        h_ctx: torch.Tensor,
        rff_recall: torch.Tensor,
        rff_hit: torch.Tensor,
        *,
        disable_memory: bool = False,
        detach_gate: bool = False,
        return_details: Literal[True],
    ) -> CopyGateOutput: ...

    def forward(
        self,
        p_head: torch.Tensor,
        h_ctx: torch.Tensor,
        rff_recall: torch.Tensor,
        rff_hit: torch.Tensor,
        *,
        disable_memory: bool = False,
        detach_gate: bool = False,
        return_details: bool = False,
    ) -> torch.Tensor | CopyGateOutput:
        """Apply bounded stick-breaking convex-complement associative copy gating.

        Supports arbitrary leading dimensions (e.g. ``[B, ...]`` or ``[B, T, ...]``).

        Args:
            p_head: Base particle output of shape ``[..., D]``.
            h_ctx: Conditioning context of shape ``[..., d_ctx]``.
            rff_recall: Raw recalled memory values of shape ``[..., H, D]``.
            rff_hit: Raw memory hit scores of shape ``[..., H]``.
            disable_memory: If ``True``, bypasses memory completely and returns bit-exact
                ``p_head`` (zero grad to gate parameters).
            detach_gate: If ``True``, detaches ``gate_logits`` before blending so losses
                on the returned output send exact ``0.0`` gradient to both
                ``copy_gate_pre`` and ``copy_gate``.
            return_details: If ``True``, returns a :class:`CopyGateOutput` bundle instead
                of only ``p_out``.

        Returns:
            Blended particle tensor ``p_out`` of shape ``[..., D]``, or
            :class:`CopyGateOutput` if ``return_details=True``.
        """
        p_t = _validate_floating_tensor("p_head", p_head, min_ndim=1)
        ctx = _validate_floating_tensor("h_ctx", h_ctx, min_ndim=1)
        rec = _validate_floating_tensor("rff_recall", rff_recall, min_ndim=2)
        hit = _validate_floating_tensor("rff_hit", rff_hit, min_ndim=1)

        lead = tuple(p_t.shape[:-1])
        d_out = p_t.shape[-1]
        if tuple(ctx.shape) != (*lead, self.d_ctx):
            raise ValueError(f"h_ctx shape {tuple(ctx.shape)} must match {(*lead, self.d_ctx)}")
        if tuple(hit.shape) != (*lead, self.num_heads):
            raise ValueError(f"rff_hit shape {tuple(hit.shape)} must match {(*lead, self.num_heads)}")
        if tuple(rec.shape) != (*lead, self.num_heads, d_out):
            raise ValueError(
                f"rff_recall shape {tuple(rec.shape)} must match {(*lead, self.num_heads, d_out)}"
            )

        if disable_memory:
            if not return_details:
                return p_t
            zeros_h = torch.zeros_like(hit)
            zeros_r = torch.zeros_like(rec)
            base_w = torch.ones(lead, device=p_t.device, dtype=p_t.dtype)
            return CopyGateOutput(
                p_out=p_t,
                h_gate=zeros_h,
                r_est=zeros_r,
                gate_logits=zeros_h,
                head_weights=zeros_h,
                base_weight=base_w,
            )

        h_gate, r_est = compute_rff_gate_and_est(
            rec,
            hit,
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            unbias_clamp=self.unbias_clamp,
        )
        gate_logits = self.compute_gate_logits(ctx, h_gate)
        if detach_gate:
            gate_logits = gate_logits.detach()

        p_out, head_weights, base_weight = _stick_breaking_blend(
            p_t,
            r_est,
            h_gate,
            gate_logits,
            return_weights=return_details,
        )
        if not return_details:
            return p_out
        assert head_weights is not None and base_weight is not None
        return CopyGateOutput(
            p_out=p_out,
            h_gate=h_gate,
            r_est=r_est,
            gate_logits=gate_logits,
            head_weights=head_weights,
            base_weight=base_weight,
        )

    def extra_repr(self) -> str:
        return (
            f"d_ctx={self.d_ctx}, num_heads={self.num_heads}, "
            f"gate_hidden_dim={self.gate_hidden_dim}, "
            f"hit_deadzone={self.hit_deadzone}, hit_full={self.hit_full}, "
            f"unbias_clamp={self.unbias_clamp}"
        )


@dataclass(frozen=True)
class DiracThermostatStats:
    """Diagnostics returned by :func:`compute_dirac_copy_drop_prob`.

    Attributes:
        p_drop: Computed copy-gate drop probability in ``[0.0, 1.0]``.
        diff_frac: Fraction of randomly paired targets differing by more than ``tol``
            in ``L_inf`` distance (``0.0`` on constant streams, near ``1.0`` on diverse streams).
        mean_hg: Mean deadzone-gated hit confidence across batch rows and heads.
    """

    p_drop: float
    diff_frac: float
    mean_hg: float


def compute_dirac_copy_drop_prob(
    target_x: torch.Tensor,
    rff_hit: torch.Tensor,
    *,
    hit_deadzone: float = 0.40,
    hit_full: float = 0.80,
    max_drop: float = 0.25,
    tol: float = 1e-4,
    generator: torch.Generator | None = None,
) -> DiracThermostatStats:
    """Compute the self-regulating Dirac copy-gate drop probability.

    Implements the zero-norm, zero-softmax, zero-task-ID thermostat formula:

    .. math::
        p_{\\text{drop}} = p_{\\max} \\cdot (1 - \\text{diff\\_frac})^4 \\cdot \\overline{h_{\\text{gate}}}^2

    where ``diff_frac`` is the fraction of randomly paired batch targets whose
    coordinatewise max absolute difference exceeds ``tol``, and ``mean_hg`` is
    the mean deadzone-gated hit confidence. Returns ``p_drop = 0.0`` whenever
    fewer than 2 target rows are present or any input contains non-finite values.

    Args:
        target_x: Batch target tensor of shape ``[B, D]`` or ``[B, T, D]`` (all
            leading dimensions are flattened to ``N`` rows).
        rff_hit: Raw memory hit tensor of shape ``[B, H]`` or ``[B, T, H]`` with
            the same total row count ``N`` as ``target_x``.
        hit_deadzone: Lower deadzone hit threshold (default ``0.40``).
        hit_full: Upper saturation hit threshold (default ``0.80``).
        max_drop: Maximum drop probability in ``[0, 1]`` (default ``0.25``).
        tol: Coordinatewise ``L_inf`` difference tolerance (default ``1e-4``).
        generator: Optional ``torch.Generator`` for deterministic row pairing.

    Returns:
        :class:`DiracThermostatStats` containing ``(p_drop, diff_frac, mean_hg)``.
    """
    tgt = _validate_floating_tensor("target_x", target_x, min_ndim=2)
    hit = _validate_floating_tensor("rff_hit", rff_hit, min_ndim=2)
    if tgt.shape[-1] < 1:
        raise ValueError(f"target_x feature dim D must be >= 1, got shape={tuple(tgt.shape)}")
    if hit.shape[-1] < 1:
        raise ValueError(f"rff_hit head dim H must be >= 1, got shape={tuple(hit.shape)}")
    dz, hf, _ = _validate_deadzone_params(hit_deadzone, hit_full)
    max_drop_f = _check_float("max_drop", max_drop, min_value=0.0, max_value=1.0)
    tol_f = _check_float("tol", tol, min_value=0.0)

    n_rows = math.prod(tgt.shape[:-1])
    n_hit_rows = math.prod(hit.shape[:-1])
    if n_rows != n_hit_rows:
        raise ValueError(
            f"target_x row count ({n_rows} from shape {tuple(tgt.shape)}) must match "
            f"rff_hit row count ({n_hit_rows} from shape {tuple(hit.shape)})"
        )

    with torch.no_grad():
        x_flat = tgt.detach().reshape(n_rows, tgt.shape[-1])
        h_flat = hit.detach().reshape(n_rows, hit.shape[-1])

        if n_rows == 0:
            return DiracThermostatStats(p_drop=0.0, diff_frac=0.0, mean_hg=0.0)

        h_finite = bool(torch.isfinite(h_flat).all())
        if not h_finite:
            return DiracThermostatStats(p_drop=0.0, diff_frac=0.0, mean_hg=0.0)

        h_gate = compute_rff_hit_gate(h_flat.float(), hit_deadzone=dz, hit_full=hf)
        mean_hg = float(h_gate.mean().item())
        if not math.isfinite(mean_hg):
            return DiracThermostatStats(p_drop=0.0, diff_frac=0.0, mean_hg=0.0)

        if n_rows < 2 or not bool(torch.isfinite(x_flat).all()):
            return DiracThermostatStats(p_drop=0.0, diff_frac=0.0, mean_hg=mean_hg)

        dev = x_flat.device
        gen_dev = dev if generator is None else generator.device
        perm = torch.randperm(n_rows, generator=generator, device=gen_dev)
        if gen_dev != dev:
            perm = perm.to(device=dev)

        x_cmp = x_flat if x_flat.dtype in (torch.float32, torch.float64) else x_flat.float()
        diff_mask = ((x_cmp - x_cmp[perm]).abs().amax(dim=-1) > tol_f).to(torch.float32)
        diff_frac = float(diff_mask.mean().item())
        if not math.isfinite(diff_frac):
            return DiracThermostatStats(p_drop=0.0, diff_frac=0.0, mean_hg=mean_hg)

        raw_p_drop = max_drop_f * ((1.0 - diff_frac) ** 4) * (mean_hg ** 2)
        if not math.isfinite(raw_p_drop):
            p_drop = 0.0
        else:
            p_drop = min(1.0, max(0.0, raw_p_drop))

        return DiracThermostatStats(p_drop=p_drop, diff_frac=diff_frac, mean_hg=mean_hg)


def mask_rff_hit_dirac(
    rff_hit: torch.Tensor,
    p_drop: float,
    *,
    training: bool = True,
    drop_threshold: float = 1e-3,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Stochastically mask all memory heads simultaneously per row for Dirac thermostatting.

    Returns ``rff_hit`` unchanged (exact identity) whenever ``not training`` or
    ``p_drop <= drop_threshold``. Otherwise draws an independent keep indicator
    per leading row with shape ``[..., 1]`` and broadcasts across all ``H`` heads,
    ensuring a dropped row silences every associative scale simultaneously so
    ``p_head`` receives direct supervision.

    Scoping contract: apply ONLY to the ``rff_hit`` consumed by the copy gate /
    decoder during training, while leaving context encoders (``h_ctx``) and
    conditional critics (``D_cond``) unmasked.

    Args:
        rff_hit: Memory hit tensor of shape ``[..., H]`` (e.g. ``[B, H]`` or ``[B, T, H]``).
        p_drop: Drop probability in ``[0, 1]`` (typically from
            :func:`compute_dirac_copy_drop_prob`).
        training: Whether the model is in training mode. Always returns identity when ``False``.
        drop_threshold: Minimum ``p_drop`` required to activate masking (default ``1e-3``).
        generator: Optional ``torch.Generator`` for deterministic masking.

    Returns:
        Either ``rff_hit`` unchanged (identity) or a newly allocated tensor with
        all-heads-simultaneous row masking applied.
    """
    hit = _validate_floating_tensor("rff_hit", rff_hit, min_ndim=1)
    if hit.shape[-1] < 1:
        raise ValueError(f"rff_hit last dim H must be >= 1, got shape={tuple(hit.shape)}")
    p_drop_f = _check_float("p_drop", p_drop, min_value=0.0, max_value=1.0)
    thresh_f = _check_float("drop_threshold", drop_threshold, min_value=0.0)

    if (not training) or (p_drop_f <= thresh_f) or (hit.numel() == 0):
        return hit

    dev = hit.device
    mask_shape = (*hit.shape[:-1], 1)
    gen_dev = dev if generator is None else generator.device
    u = torch.empty(mask_shape, device=gen_dev, dtype=torch.float32).uniform_(
        0.0, 1.0, generator=generator
    )
    if gen_dev != dev:
        u = u.to(device=dev)
    keep = (u >= p_drop_f).to(dtype=hit.dtype)
    return hit * keep


class SelfRegulatingDiracThermostat(nn.Module):
    """Convenience module bundling Dirac copy-gate thermostat hyperparameters.

    Holds zero trainable parameters and zero buffers, respects ``.train()`` /
    ``.eval()`` automatically via ``self.training``, and declares
    ``_fwad_path_is_attn_free = True``.
    """

    _fwad_path_is_attn_free: bool = True

    def __init__(
        self,
        hit_deadzone: float = 0.40,
        hit_full: float = 0.80,
        max_drop: float = 0.25,
        tol: float = 1e-4,
        drop_threshold: float = 1e-3,
    ) -> None:
        super().__init__()
        dz, hf, _ = _validate_deadzone_params(hit_deadzone, hit_full)
        self.hit_deadzone = dz
        self.hit_full = hf
        self.max_drop = _check_float("max_drop", max_drop, min_value=0.0, max_value=1.0)
        self.tol = _check_float("tol", tol, min_value=0.0)
        self.drop_threshold = _check_float("drop_threshold", drop_threshold, min_value=0.0)

    def compute_drop_prob(
        self,
        target_x: torch.Tensor,
        rff_hit: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> DiracThermostatStats:
        """Compute :class:`DiracThermostatStats` using the bundled hyperparameters."""
        return compute_dirac_copy_drop_prob(
            target_x,
            rff_hit,
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            max_drop=self.max_drop,
            tol=self.tol,
            generator=generator,
        )

    def mask_hit(
        self,
        rff_hit: torch.Tensor,
        p_drop: float | DiracThermostatStats,
        *,
        training: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply :func:`mask_rff_hit_dirac` using ``self.training`` unless overridden."""
        eff_p_drop = p_drop.p_drop if isinstance(p_drop, DiracThermostatStats) else p_drop
        eff_training = self.training if training is None else bool(training)
        return mask_rff_hit_dirac(
            rff_hit,
            eff_p_drop,
            training=eff_training,
            drop_threshold=self.drop_threshold,
            generator=generator,
        )

    def forward(
        self,
        rff_hit: torch.Tensor,
        p_drop: float | DiracThermostatStats,
        *,
        training: bool | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Alias for :meth:`mask_hit`."""
        return self.mask_hit(rff_hit, p_drop, training=training, generator=generator)

    def extra_repr(self) -> str:
        return (
            f"hit_deadzone={self.hit_deadzone}, hit_full={self.hit_full}, "
            f"max_drop={self.max_drop}, tol={self.tol}, "
            f"drop_threshold={self.drop_threshold}"
        )
