"""Mask-aware delta-centering, baseline-offset removal, and one-sided bound-aligned input adapter.

Domain-agnostic surrogate input primitive solving two high-dimensional low-data
surrogate failure modes without introducing normalization layers or mutating the
generator forward graph:

1. **Constant baseline energy dominance & frozen-dimension noise**:
   Raw ``asinh(x) / output_scale`` encodings of physical parameter vectors can
   carry >98% constant baseline energy (e.g. ``||base||_2 = 21.02`` vs
   ``||delta||_2 = 1.15`` on a 931-dim mixed log/linear parameter vector),
   drowning small ``+-0.05`` optimization deltas. :class:`MaskedDeltaParamAdapter`
   and :func:`center_masked_deltas` apply asymmetric piecewise log/linear
   delta-centering around ``default``, guarantee exact ``0.0`` at baseline and
   exact ``0.0`` on all frozen or degenerate dimensions, and optionally apply
   smooth ``asinh(output_scale * u) / output_scale`` compression with exact unit
   Jacobian ``1.0`` at ``u = 0`` and ``O(log)`` tails.

2. **One-sided zero-bound phantom gradients**:
   When a tunable parameter is anchored at a boundary (``default <= low`` or
   ``default >= high``), evaluation decoding clamps invalid half-space deltas
   back to ``default``. :func:`align_onesided_bounds` projects the invalid
   half-space to ``0.0`` in the surrogate adapter (NEVER inside ``G.forward()``)
   using ``torch.where(u >= 0.0, u, 0.0)`` / ``torch.where(u <= 0.0, u, 0.0)``
   so exact ``u == 0.0`` retains unit subgradient ``1.0`` (preventing
   deterministic baseline stall) while preserving exact ``0.0`` FP64 ``fwAD`` vs
   ``revAD`` JVP parity for both ``+1`` and ``-1`` tangents.

All components obey the strict ParticleStream zero-norm architectural contract:
0 trainable parameters, 0 normalization layers/ops, 0 SwiGLU blocks, 0 softmax
ops, 0 ``nn.Tanh``/``nn.Sigmoid`` modules, 0 auxiliary losses, frozen buffers
only, ``_fwad_path_is_attn_free = True``, and ``< 1e-10`` FP64 ``fwAD`` parity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

import torch
from torch import nn


__all__ = [
    "MaskedDeltaAdapterConfig",
    "MaskedDeltaParamAdapter",
    "align_onesided_bounds",
    "center_masked_deltas",
]

_ALLOWED_SOFT_BOUNDS: tuple[str, ...] = ("tanh", "none")


def _check_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    min_strict: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if min_value is not None and (out <= min_value if min_strict else out < min_value):
        op = ">" if min_strict else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {value!r}")
    return out


def _check_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_floating_tensor(name: str, tensor: Any, *, min_ndim: int = 1) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor, got dtype={tensor.dtype}")
    if tensor.ndim < min_ndim:
        raise ValueError(
            f"{name} must have at least {min_ndim} dimensions, got shape={tuple(tensor.shape)}"
        )
    if tensor.shape[-1] < 1:
        raise ValueError(f"{name} last dimension must be >= 1, got shape={tuple(tensor.shape)}")
    return tensor


def _validate_1d_floating(name: str, tensor: Any, *, expected_dim: int | None = None) -> torch.Tensor:
    t = _validate_floating_tensor(name, tensor, min_ndim=1)
    if t.ndim != 1:
        raise ValueError(f"{name} must be a 1D tensor of shape [K], got shape={tuple(t.shape)}")
    if expected_dim is not None and t.shape[0] != expected_dim:
        raise ValueError(
            f"{name} length ({t.shape[0]}) must match expected dimension ({expected_dim})"
        )
    return t


def _validate_optional_bool_mask(
    name: str,
    mask: torch.Tensor | None,
    *,
    dim: int,
    device: torch.device,
    default_value: bool,
) -> torch.Tensor:
    if mask is None:
        return torch.full((dim,), default_value, dtype=torch.bool, device=device)
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor or None, got {type(mask).__name__}")
    if mask.dtype is not torch.bool:
        raise ValueError(f"{name} must have dtype torch.bool, got dtype={mask.dtype}")
    if mask.ndim != 1 or mask.shape[0] != dim:
        raise ValueError(f"{name} must have shape ({dim},), got shape={tuple(mask.shape)}")
    return mask.to(device=device)


def _prepare_broadcast_bool_mask(
    name: str,
    mask: torch.Tensor | None,
    ref: torch.Tensor,
) -> torch.Tensor | None:
    if mask is None:
        return None
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor or None, got {type(mask).__name__}")
    if mask.dtype is not torch.bool:
        raise ValueError(f"{name} must have dtype torch.bool, got dtype={mask.dtype}")
    try:
        broadcast_shape = torch.broadcast_shapes(mask.shape, ref.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"{name} with shape {tuple(mask.shape)} is not broadcastable to {tuple(ref.shape)}"
        ) from exc
    if broadcast_shape != ref.shape:
        raise ValueError(
            f"{name} with shape {tuple(mask.shape)} cannot broadcast cleanly into {tuple(ref.shape)}"
        )
    return mask.to(device=ref.device)


def _apply_output_scale(
    u_masked: torch.Tensor,
    *,
    output_scale: float,
    asinh_compression: bool,
) -> torch.Tensor:
    scaled = output_scale * u_masked
    if asinh_compression:
        return torch.asinh(scaled) / output_scale
    return scaled


def _compute_adapter_geometry(
    default: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    *,
    tunable_mask: torch.Tensor | None,
    is_log: torch.Tensor | None,
    eps: float,
) -> dict[str, torch.Tensor]:
    df = _validate_1d_floating("default", default)
    dim = df.shape[0]
    lo = _validate_1d_floating("low", low, expected_dim=dim)
    hi = _validate_1d_floating("high", high, expected_dim=dim)

    common_dtype = torch.promote_types(torch.promote_types(df.dtype, lo.dtype), hi.dtype)
    device = df.device
    df = df.detach().to(device=device, dtype=common_dtype)
    lo = lo.detach().to(device=device, dtype=common_dtype)
    hi = hi.detach().to(device=device, dtype=common_dtype)

    tun_base = _validate_optional_bool_mask(
        "tunable_mask", tunable_mask, dim=dim, device=device, default_value=True
    )
    log_req = _validate_optional_bool_mask(
        "is_log", is_log, dim=dim, device=device, default_value=False
    )

    finite_all = torch.isfinite(df) & torch.isfinite(lo) & torch.isfinite(hi)
    valid_bounds = (hi > lo) & finite_all
    effective_mask = tun_base & valid_bounds

    # Log transform is active only on strictly positive, non-degenerate finite ranges.
    is_log_eff = log_req & (lo > 0.0) & (hi > lo) & (df > 0.0) & finite_all

    ones = torch.ones_like(df)
    twos = torch.full_like(df, 2.0)
    lo_safe = torch.where(valid_bounds, lo, ones)
    hi_safe = torch.where(valid_bounds, hi, twos)
    df_raw_safe = torch.where(valid_bounds, df, ones)
    # Clamp anchor inside [low, high] on valid dims so spans are strictly non-negative.
    df_anchor = torch.clamp(df_raw_safe, min=lo_safe, max=hi_safe)

    lower_anchored_mask = effective_mask & (df <= lo)
    upper_anchored_mask = effective_mask & (df >= hi)

    df_log = torch.log(torch.clamp_min(df_anchor, eps))
    v_default = torch.where(is_log_eff, df_log, df_anchor)

    # Cancellation-free log spans: log(hi / df) = log1p((hi - df) / df),
    # log(df / lo) = log1p((df - lo) / lo).
    df_pos_denom = torch.where(is_log_eff, torch.clamp_min(df_anchor, eps), ones)
    lo_pos_denom = torch.where(is_log_eff, torch.clamp_min(lo_safe, eps), ones)
    pos_span_log = torch.log1p(torch.clamp_min((hi_safe - df_anchor) / df_pos_denom, 0.0))
    neg_span_log = torch.log1p(torch.clamp_min((df_anchor - lo_safe) / lo_pos_denom, 0.0))

    pos_span_raw = torch.where(is_log_eff, pos_span_log, hi_safe - df_anchor)
    neg_span_raw = torch.where(is_log_eff, neg_span_log, df_anchor - lo_safe)
    pos_span = torch.clamp_min(pos_span_raw, eps)
    neg_span = torch.clamp_min(neg_span_raw, eps)

    return {
        "default": df,
        "default_anchor": df_anchor,
        "low": lo,
        "high": hi,
        "low_safe": lo_safe,
        "high_safe": hi_safe,
        "effective_mask": effective_mask,
        "is_log_eff": is_log_eff,
        "lower_anchored_mask": lower_anchored_mask,
        "upper_anchored_mask": upper_anchored_mask,
        "v_default": v_default,
        "pos_span": pos_span,
        "neg_span": neg_span,
    }


def _encode_physical_with_geometry(
    x: torch.Tensor,
    *,
    default_anchor: torch.Tensor,
    effective_mask: torch.Tensor,
    is_log_eff: torch.Tensor,
    lower_anchored_mask: torch.Tensor,
    upper_anchored_mask: torch.Tensor,
    pos_span: torch.Tensor,
    neg_span: torch.Tensor,
    output_scale: float,
    asinh_compression: bool,
    eps: float,
) -> torch.Tensor:
    device = x.device
    dtype = x.dtype

    eff_m = effective_mask.to(device=device)
    log_m = is_log_eff.to(device=device)
    lo_m = lower_anchored_mask.to(device=device)
    hi_m = upper_anchored_mask.to(device=device)
    df_a = default_anchor.to(device=device, dtype=dtype)
    p_sp = pos_span.to(device=device, dtype=dtype)
    n_sp = neg_span.to(device=device, dtype=dtype)

    # Replace frozen dims with finite anchor before log/division so non-finite values
    # on frozen coordinates can never poison revAD/fwAD through 0 * NaN.
    x_eff = torch.where(eff_m, x, df_a)
    # Cancellation-free log delta: use log1p((x - df) / df) near baseline (rel >= -0.5)
    # and log(x / df) far below baseline so FP32 avoids both log(x) - log(df)
    # cancellation and log1p(-1.0) rounding when x << df.
    ones = torch.ones_like(df_a)
    x_pos = torch.where(log_m, torch.clamp_min(x_eff, eps), ones)
    df_pos = torch.where(log_m, torch.clamp_min(df_a, eps), ones)
    rel = (x_pos - df_pos) / df_pos
    delta_v_log = torch.where(
        rel >= -0.5,
        torch.log1p(torch.clamp_min(rel, -0.5)),
        torch.log(torch.clamp_min(x_pos / df_pos, 1e-30)),
    )
    delta_v = torch.where(log_m, delta_v_log, x_eff - df_a)

    # On upper-anchored dims (default >= high), exact baseline (delta_v == 0) must use
    # neg_span rather than degenerate pos_span == eps; on lower-anchored dims it uses pos_span.
    use_pos = torch.where(hi_m, delta_v > 0.0, delta_v >= 0.0)
    # On one-sided dims, guard the invalid half-space's divisor with the valid span before
    # align_onesided_bounds zeroes it so out-of-range inputs cannot overflow by 1 / eps.
    p_sp_safe = torch.where(hi_m, n_sp, p_sp)
    n_sp_safe = torch.where(lo_m, p_sp, n_sp)
    span = torch.where(use_pos, p_sp_safe, n_sp_safe)

    u = delta_v / span
    u = align_onesided_bounds(
        u,
        lower_anchored_mask=lo_m,
        upper_anchored_mask=hi_m,
    )
    u_masked = torch.where(eff_m, u, torch.zeros_like(u))
    return _apply_output_scale(
        u_masked,
        output_scale=output_scale,
        asinh_compression=asinh_compression,
    )


@dataclass(frozen=True)
class MaskedDeltaAdapterConfig:
    """Configuration for :class:`MaskedDeltaParamAdapter`.

    Output scaling modes:
        - ``asinh_compression=True``: outputs ``asinh(output_scale * u_masked) / output_scale``,
          which maps baseline ``0 -> 0`` exactly, has **exact unit Jacobian ``1.0`` at
          ``u = 0``**, preserves sensitivity to small ``+-0.05`` perturbations, and
          provides smooth ``O(log)`` tail compression (``0.5237`` at ``u = +-1`` for
          ``output_scale=4.0``).
        - ``asinh_compression=False`` (default): outputs ``output_scale * u_masked``,
          ready to feed an external surrogate trunk that applies ``asinh(y) / output_scale``
          internally (matching the downstream reference ``0.25 * asinh(4.0 * u)`` design).

    Attributes:
        output_scale: Positive gain applied to centered masked deltas (default ``4.0``).
        asinh_compression: Whether to apply ``asinh(output_scale * u) / output_scale``
            inside the adapter (default ``False``).
        soft_bound: Soft saturation applied in ``encode_unbounded`` (``"tanh"`` or
            ``"none"``). Functional ``torch.tanh`` is applied ONLY inside the surrogate
            adapter, never inside ``G.forward()``.
        eps: Positive floor for log clamping and span denominators (default ``1e-8``).
        clamp_decode: Whether ``decode_eval`` clamps decoded tunable values to
            ``[low, high]`` (default ``True``).
    """

    output_scale: float = 4.0
    asinh_compression: bool = False
    soft_bound: Literal["tanh", "none"] = "tanh"
    eps: float = 1e-8
    clamp_decode: bool = True

    def __post_init__(self) -> None:
        _check_float("output_scale", self.output_scale, min_value=0.0, min_strict=True)
        _check_bool("asinh_compression", self.asinh_compression)
        if self.soft_bound not in _ALLOWED_SOFT_BOUNDS:
            raise ValueError(
                f"soft_bound must be one of {_ALLOWED_SOFT_BOUNDS!r}, got {self.soft_bound!r}"
            )
        _check_float("eps", self.eps, min_value=0.0, min_strict=True)
        _check_bool("clamp_decode", self.clamp_decode)


def align_onesided_bounds(
    u: torch.Tensor,
    *,
    lower_anchored_mask: torch.Tensor | None = None,
    upper_anchored_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero invalid half-spaces on one-sided bound-anchored dimensions.

    Uses ``torch.where(u >= 0.0, u, 0.0)`` on ``lower_anchored_mask``
    (``default <= low``) and ``torch.where(u <= 0.0, u, 0.0)`` on
    ``upper_anchored_mask`` (``default >= high``). Unlike ``clamp_min(0.0)`` or
    ``F.relu``, exact ``u == 0.0`` retains unit subgradient ``1.0`` (preventing
    deterministic baseline stall on one-sided parameters) while preserving exact
    ``0.0`` FP64 ``fwAD`` vs ``revAD`` JVP parity for both ``+1`` and ``-1``
    tangents.

    If a coordinate is marked in both ``lower_anchored_mask`` and
    ``upper_anchored_mask`` (degenerate zero-width interval), it is mapped to
    exact ``0.0`` with zero gradient.

    Args:
        u: Floating-point centered coordinate tensor of shape ``[..., K]``.
        lower_anchored_mask: Optional bool mask broadcastable to ``u`` marking
            coordinates where ``default <= low`` (valid region ``u >= 0``).
        upper_anchored_mask: Optional bool mask broadcastable to ``u`` marking
            coordinates where ``default >= high`` (valid region ``u <= 0``).

    Returns:
        Tensor of the same shape and dtype as ``u`` with invalid half-spaces
        zeroed.
    """
    u_t = _validate_floating_tensor("u", u, min_ndim=1)
    lo_m = _prepare_broadcast_bool_mask("lower_anchored_mask", lower_anchored_mask, u_t)
    hi_m = _prepare_broadcast_bool_mask("upper_anchored_mask", upper_anchored_mask, u_t)

    if lo_m is None and hi_m is None:
        return u_t

    zeros = torch.zeros_like(u_t)
    if lo_m is not None and hi_m is not None:
        zero_out = (lo_m & (u_t < 0.0)) | (hi_m & (u_t > 0.0)) | (lo_m & hi_m)
    elif lo_m is not None:
        zero_out = lo_m & (u_t < 0.0)
    else:
        assert hi_m is not None
        zero_out = hi_m & (u_t > 0.0)
    return torch.where(zero_out, zeros, u_t)


def center_masked_deltas(
    x: torch.Tensor,
    default: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
    *,
    is_log: torch.Tensor | None = None,
    tunable_mask: torch.Tensor | None = None,
    output_scale: float = 4.0,
    asinh_compression: bool = False,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Encode physical parameters ``x`` into mask-aware baseline-centered deltas.

    Applies asymmetric piecewise log/linear centering around ``default``,
    auto-freezes degenerate (``high <= low``) or non-finite coordinates, aligns
    one-sided bounds, zeroes frozen coordinates, and applies either
    ``output_scale * u_masked`` (``asinh_compression=False``) or
    ``asinh(output_scale * u_masked) / output_scale`` (``asinh_compression=True``,
    exact unit Jacobian ``1.0`` at baseline ``u = 0``).

    Args:
        x: Physical parameter tensor of shape ``[..., K]``.
        default: 1D baseline parameter tensor of shape ``[K]``.
        low: 1D lower bound tensor of shape ``[K]``.
        high: 1D upper bound tensor of shape ``[K]``.
        is_log: Optional 1D bool mask ``[K]`` marking log-scaled dimensions.
        tunable_mask: Optional 1D bool mask ``[K]`` marking tunable dimensions.
        output_scale: Positive gain applied to centered deltas (default ``4.0``).
        asinh_compression: Apply ``asinh(output_scale * u) / output_scale`` when
            ``True`` (default ``False``).
        eps: Positive floor for log clamping and span denominators (default ``1e-8``).

    Returns:
        Encoded centered delta tensor of shape ``[..., K]`` matching ``x``'s
        device and floating dtype.
    """
    x_t = _validate_floating_tensor("x", x, min_ndim=1)
    scale = _check_float("output_scale", output_scale, min_value=0.0, min_strict=True)
    use_asinh = _check_bool("asinh_compression", asinh_compression)
    eps_val = _check_float("eps", eps, min_value=0.0, min_strict=True)

    geom = _compute_adapter_geometry(
        default,
        low,
        high,
        tunable_mask=tunable_mask,
        is_log=is_log,
        eps=eps_val,
    )
    dim = geom["default"].shape[0]
    if x_t.shape[-1] != dim:
        raise ValueError(
            f"x last dimension ({x_t.shape[-1]}) must match default length ({dim})"
        )

    return _encode_physical_with_geometry(
        x_t,
        default_anchor=geom["default_anchor"],
        effective_mask=geom["effective_mask"],
        is_log_eff=geom["is_log_eff"],
        lower_anchored_mask=geom["lower_anchored_mask"],
        upper_anchored_mask=geom["upper_anchored_mask"],
        pos_span=geom["pos_span"],
        neg_span=geom["neg_span"],
        output_scale=scale,
        asinh_compression=use_asinh,
        eps=eps_val,
    )


class MaskedDeltaParamAdapter(nn.Module):
    """Stateless zero-norm mask-aware delta-centering & one-sided bound-aligned adapter.

    Maintains frozen geometry buffers only (0 trainable parameters, 0 norm layers,
    0 ``nn.Tanh``/``nn.Sigmoid`` modules) and exposes aligned physical/unbounded
    encoders plus an eval-only physical decoder:

    - :meth:`encode_physical`: physical ``[..., K]`` -> centered masked deltas.
    - :meth:`encode_unbounded` / :meth:`forward`: unbounded generator output
      ``theta`` ``[..., K]`` -> optional functional ``torch.tanh`` ->
      one-sided zero-bound alignment -> frozen-dim zeroing -> output scaling.
    - :meth:`decode_eval`: ``@torch.no_grad()`` inverse piecewise map back to
      physical coordinates with bit-exact ``default`` restoration on frozen dims.
    - :meth:`baseline_energy_ratio`: ``@torch.no_grad()`` diagnostic comparing
      centered vs raw ``asinh`` baseline energy fractions.

    Output scaling contract (see :class:`MaskedDeltaAdapterConfig`):
        - ``asinh_compression=True``: ``asinh(output_scale * u_masked) / output_scale``
          gives exact unit Jacobian ``1.0`` at ``u = 0``, exact ``0 -> 0``
          baseline mapping, and smooth ``O(log)`` tails.
        - ``asinh_compression=False`` (default): ``output_scale * u_masked``
          matches an external surrogate trunk applying ``asinh(y) / output_scale``.
    """

    _fwad_path_is_attn_free: bool = True

    default: torch.Tensor
    default_anchor: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor
    low_safe: torch.Tensor
    high_safe: torch.Tensor
    effective_mask: torch.Tensor
    is_log_eff: torch.Tensor
    lower_anchored_mask: torch.Tensor
    upper_anchored_mask: torch.Tensor
    v_default: torch.Tensor
    pos_span: torch.Tensor
    neg_span: torch.Tensor

    def __init__(
        self,
        default: torch.Tensor,
        low: torch.Tensor,
        high: torch.Tensor,
        *,
        tunable_mask: torch.Tensor | None = None,
        is_log: torch.Tensor | None = None,
        config: MaskedDeltaAdapterConfig | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            cfg = MaskedDeltaAdapterConfig()
        elif isinstance(config, MaskedDeltaAdapterConfig):
            cfg = config
        else:
            raise TypeError(
                f"config must be a MaskedDeltaAdapterConfig or None, got {type(config).__name__}"
            )
        self.config = cfg

        geom = _compute_adapter_geometry(
            default,
            low,
            high,
            tunable_mask=tunable_mask,
            is_log=is_log,
            eps=cfg.eps,
        )
        self._dim = int(geom["default"].shape[0])
        for name, buf in geom.items():
            self.register_buffer(name, buf)

    @property
    def dim(self) -> int:
        """Total parameter vector dimension ``K``."""
        return self._dim

    @property
    def num_tunable(self) -> int:
        """Number of effective tunable dimensions."""
        return int(self.effective_mask.sum().item())

    @property
    def num_frozen(self) -> int:
        """Number of effective frozen dimensions (explicit + auto-frozen degenerate)."""
        return self._dim - self.num_tunable

    @property
    def num_log(self) -> int:
        """Number of effective tunable log-scaled dimensions."""
        return int((self.effective_mask & self.is_log_eff).sum().item())

    @property
    def num_lower_anchored(self) -> int:
        """Number of effective tunable lower-anchored (``default <= low``) dimensions."""
        return int(self.lower_anchored_mask.sum().item())

    @property
    def num_upper_anchored(self) -> int:
        """Number of effective tunable upper-anchored (``default >= high``) dimensions."""
        return int(self.upper_anchored_mask.sum().item())

    def _validate_last_dim(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        t = _validate_floating_tensor(name, tensor, min_ndim=1)
        if t.shape[-1] != self._dim:
            raise ValueError(
                f"{name} last dimension ({t.shape[-1]}) must match adapter dim ({self._dim})"
            )
        return t

    def encode_physical(self, x: torch.Tensor) -> torch.Tensor:
        """Encode physical parameters ``x`` (``[..., K]``) to centered masked deltas."""
        x_t = self._validate_last_dim("x", x)
        return _encode_physical_with_geometry(
            x_t,
            default_anchor=self.default_anchor,
            effective_mask=self.effective_mask,
            is_log_eff=self.is_log_eff,
            lower_anchored_mask=self.lower_anchored_mask,
            upper_anchored_mask=self.upper_anchored_mask,
            pos_span=self.pos_span,
            neg_span=self.neg_span,
            output_scale=self.config.output_scale,
            asinh_compression=self.config.asinh_compression,
            eps=self.config.eps,
        )

    def encode_unbounded(self, theta: torch.Tensor) -> torch.Tensor:
        """Encode unbounded generator output ``theta`` (``[..., K]``) for surrogate input.

        Applies functional ``torch.tanh(theta)`` when ``config.soft_bound == 'tanh'``
        (strictly inside this adapter, never inside ``G.forward()``), aligns
        one-sided bounds, zeroes frozen dimensions, and applies the configured
        ``output_scale`` / ``asinh`` mapping.
        """
        theta_t = self._validate_last_dim("theta", theta)
        u = torch.tanh(theta_t) if self.config.soft_bound == "tanh" else theta_t
        u = align_onesided_bounds(
            u,
            lower_anchored_mask=self.lower_anchored_mask,
            upper_anchored_mask=self.upper_anchored_mask,
        )
        eff_m = self.effective_mask.to(device=theta_t.device)
        u_masked = torch.where(eff_m, u, torch.zeros_like(u))
        return _apply_output_scale(
            u_masked,
            output_scale=self.config.output_scale,
            asinh_compression=self.config.asinh_compression,
        )

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        """Delegate to :meth:`encode_unbounded`."""
        return self.encode_unbounded(theta)

    @torch.no_grad()
    def decode_eval(
        self,
        theta: torch.Tensor,
        *,
        apply_soft_bound: bool = False,
    ) -> torch.Tensor:
        """Decode ``theta`` (``[..., K]``) into physical coordinates for evaluation.

        When ``apply_soft_bound=True`` and ``config.soft_bound == 'tanh'``,
        applies functional ``torch.tanh(theta)`` before clamping to ``[-1, 1]``
        so ``decode_eval`` matches :meth:`encode_unbounded`'s soft-bound domain.
        Frozen dimensions always return bit-exact ``default``.
        """
        _check_bool("apply_soft_bound", apply_soft_bound)
        theta_t = self._validate_last_dim("theta", theta).detach()
        device = theta_t.device
        dtype = theta_t.dtype

        u = torch.tanh(theta_t) if (apply_soft_bound and self.config.soft_bound == "tanh") else theta_t
        u = torch.clamp(u, -1.0, 1.0)

        eff_m = self.effective_mask.to(device=device)
        log_m = self.is_log_eff.to(device=device)
        lo_m = self.lower_anchored_mask.to(device=device)
        hi_m = self.upper_anchored_mask.to(device=device)

        u = align_onesided_bounds(
            u,
            lower_anchored_mask=lo_m,
            upper_anchored_mask=hi_m,
        )
        u = torch.where(eff_m, u, torch.zeros_like(u))

        p_sp = self.pos_span.to(device=device, dtype=dtype)
        n_sp = self.neg_span.to(device=device, dtype=dtype)
        df_buf = self.default.to(device=device, dtype=dtype)
        df_anc = self.default_anchor.to(device=device, dtype=dtype)

        delta_v = torch.where(u >= 0.0, u * p_sp, u * n_sp)
        # Guard expm1 input on linear dims so large linear deltas never overflow exp.
        delta_v_log_safe = torch.where(log_m, delta_v, torch.zeros_like(delta_v))
        raw_log = df_anc + df_anc * torch.expm1(delta_v_log_safe)
        raw_lin = df_anc + delta_v
        raw = torch.where(log_m, raw_log, raw_lin)
        # Exact baseline u == 0 returns bit-exact anchor without 1-ULP round-trip drift.
        raw = torch.where(u == 0.0, df_anc, raw)

        if self.config.clamp_decode:
            lo_safe = self.low_safe.to(device=device, dtype=dtype)
            hi_safe = self.high_safe.to(device=device, dtype=dtype)
            raw = torch.clamp(raw, min=lo_safe, max=hi_safe)

        return torch.where(eff_m, raw, df_buf)

    @torch.no_grad()
    def baseline_energy_ratio(
        self,
        x_baseline: torch.Tensor,
        x_perturbed: torch.Tensor,
    ) -> dict[str, float]:
        """Compare centered vs raw ``asinh`` baseline energy fractions.

        Computes ``E_base / (E_base + E_delta + eps)`` for both this adapter's
        :meth:`encode_physical` representation and the uncentered baseline
        ``asinh(x) / output_scale``. Supports 1D ``[K]`` or broadcastable
        batched ``[..., K]`` inputs.
        """
        xb = self._validate_last_dim("x_baseline", x_baseline).detach()
        xp = self._validate_last_dim("x_perturbed", x_perturbed).detach()
        xb_b, xp_b = torch.broadcast_tensors(xb, xp)

        scale = self.config.output_scale
        eps = self.config.eps

        c_base = self.encode_physical(xb_b)
        c_pert = self.encode_physical(xp_b)
        c_delta = c_pert - c_base

        c_base_e = float(c_base.square().sum(dim=-1).mean().item())
        c_delta_e = float(c_delta.square().sum(dim=-1).mean().item())
        c_ratio = c_base_e / (c_base_e + c_delta_e + eps)

        r_base = torch.asinh(xb_b) / scale
        r_pert = torch.asinh(xp_b) / scale
        r_delta = r_pert - r_base

        r_base_e = float(r_base.square().sum(dim=-1).mean().item())
        r_delta_e = float(r_delta.square().sum(dim=-1).mean().item())
        r_ratio = r_base_e / (r_base_e + r_delta_e + eps)

        return {
            "centered_baseline_energy": c_base_e,
            "centered_delta_energy": c_delta_e,
            "centered_baseline_ratio": c_ratio,
            "centered_baseline_l2": math.sqrt(max(c_base_e, 0.0)),
            "centered_delta_l2": math.sqrt(max(c_delta_e, 0.0)),
            "raw_baseline_energy": r_base_e,
            "raw_delta_energy": r_delta_e,
            "raw_baseline_ratio": r_ratio,
            "raw_baseline_l2": math.sqrt(max(r_base_e, 0.0)),
            "raw_delta_l2": math.sqrt(max(r_delta_e, 0.0)),
        }
