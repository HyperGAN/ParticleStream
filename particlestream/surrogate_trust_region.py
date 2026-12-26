"""Trust-region, replay-confidence-scaled inner ascent & step-norm-gated generator updates.

This module implements domain-agnostic surrogate trust-region primitives
(Primitive 1) for pure zero-norm generators with unbounded ``nn.Linear`` heads
trained inside low-data inner-loop surrogate ascent:

Why Naive Inner-Loop Surrogate Ascent Explodes on Zero-Norm Trunks
------------------------------------------------------------------
On a zero-norm generator (0 normalization layers, unbounded ``nn.Linear`` head),
running ``Adam(lr=1e-3, betas=(0.0, 0.99))`` for several inner ascent steps on a
tiny replay buffer (e.g. 4 samples) compounds layer norms multiplicatively
(``||theta||_2`` can jump >40x in a single round):

1. ``beta1 = 0.0`` turns Adam into memoryless sign-like steps across all layers
   synchronously, amplifying activations even as surrogate gradients shrink.
2. Coordinate-mean penalties (``mean()`` over ``K`` dims) dilute per-coordinate
   trust-region and box violations by ``1 / K`` in high dimensions.
3. Unscaled low-data surrogate gradients push the generator far outside the
   region where the replay buffer supports the surrogate.

Architecture & Differentiability Contract
-----------------------------------------
* **Pure zero-norm / ``fwAD``-exact**: zero normalization layers/ops, zero
  ``softmax``/``log_softmax``, zero SwiGLU, zero ``nn.Tanh``/``nn.Sigmoid``,
  zero auxiliary loss helpers (``mse_loss``, ``l1_loss``, etc.).
* **Never mutates ``G.forward()``**: hard evaluation/proposal-boundary
  projection (:func:`project_trust_region_eval`) and post-step parameter/probe
  gating (:func:`step_norm_gated_update`, :func:`project_parameter_trust_region`)
  run strictly under ``@torch.no_grad()``.
* **Differentiable soft trust-region tether** (:class:`SoftTrustRegionLoss` /
  :func:`soft_trust_region_loss`): operates strictly in the inner loss using
  ``sum(dim=-1)`` on ``L_inf`` and global box penalties (eliminating ``1 / K``
  dilution) and smooth ``sqrt(sq + eps)`` on ``L_2`` and batch std terms so
  FP64 ``fwAD`` vs ``revAD`` JVP parity holds to ``< 1e-10`` everywhere,
  including exact ``delta == 0`` and zero-variance batches.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.autograd import forward_ad as fwAD
import torch.nn.functional as F

__all__ = [
    "TrustRegionConfig",
    "ReplayConfidenceSchedule",
    "TrustRegionStepStats",
    "compute_replay_confidence",
    "compute_inner_grad_steps",
    "default_trust_region_l2",
    "project_trust_region_eval",
    "project_parameter_trust_region",
    "soft_trust_region_loss",
    "SoftTrustRegionLoss",
    "step_norm_gated_update",
    "TrustRegionGeneratorStep",
    "make_surrogate_generator_optimizer",
]

_DEFAULT_L2_MIN: float = 0.85
_DEFAULT_L2_MAX: float = 2.25
_DEFAULT_L2_COEFF: float = 0.42
_DIV_TARGET_MAX: float = 0.05
_DIV_TARGET_FRAC: float = 0.40
_TR_L2_REL_WEIGHT: float = 0.5
_ANCHOR_DENOM_MIN: float = 1e-4


def _check_int(name: str, value: int, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _check_finite_float(
    name: str,
    value: float,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if min_value is not None:
        if strict_min:
            if out <= min_value:
                raise ValueError(f"{name} must be > {min_value}, got {value!r}")
        elif out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None:
        if strict_max:
            if out >= max_value:
                raise ValueError(f"{name} must be < {max_value}, got {value!r}")
        elif out > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return out


def _detach_primal(tensor: torch.Tensor) -> torch.Tensor:
    """Detach a scalar/tensor stat and strip any active fwAD dual tangent."""
    primal, _ = fwAD.unpack_dual(tensor)
    return primal.detach()


def _coerce_theta_2d(theta: torch.Tensor, *, name: str) -> tuple[torch.Tensor, bool]:
    if not isinstance(theta, torch.Tensor) or not theta.is_floating_point():
        raise ValueError(
            f"{name} must be a floating-point torch.Tensor, got {type(theta).__name__}"
        )
    if theta.ndim == 1:
        if theta.shape[0] == 0:
            raise ValueError(f"{name} must be non-empty, got shape {tuple(theta.shape)}")
        return theta.unsqueeze(0), True
    if theta.ndim == 2:
        if theta.shape[0] == 0 or theta.shape[1] == 0:
            raise ValueError(f"{name} must be non-empty, got shape {tuple(theta.shape)}")
        return theta, False
    raise ValueError(f"{name} must have shape [K] or [B, K], got {tuple(theta.shape)}")


def _coerce_anchor(
    theta_anchor: torch.Tensor,
    batch_size: int,
    dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if not isinstance(theta_anchor, torch.Tensor) or not theta_anchor.is_floating_point():
        raise ValueError(
            "theta_anchor must be a floating-point torch.Tensor, "
            f"got {type(theta_anchor).__name__}"
        )
    if theta_anchor.ndim == 1:
        if theta_anchor.shape[0] != dim:
            raise ValueError(
                f"theta_anchor length {theta_anchor.shape[0]} != theta dim {dim}"
            )
        anchor = theta_anchor.unsqueeze(0)
    elif theta_anchor.ndim == 2:
        if theta_anchor.shape[1] != dim or theta_anchor.shape[0] not in (1, batch_size):
            raise ValueError(
                f"theta_anchor shape {tuple(theta_anchor.shape)} is incompatible with "
                f"(B={batch_size}, K={dim})"
            )
        anchor = theta_anchor
    else:
        raise ValueError(
            f"theta_anchor must have shape [K] or [B, K], got {tuple(theta_anchor.shape)}"
        )
    if anchor.device != device or anchor.dtype != dtype:
        anchor = anchor.to(device=device, dtype=dtype)
    return anchor


def _coerce_tunable_mask(
    tunable_mask: torch.Tensor | None,
    batch_size: int,
    dim: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    if tunable_mask is None:
        return torch.ones((1, dim), device=device, dtype=torch.bool)
    if not isinstance(tunable_mask, torch.Tensor):
        raise ValueError(
            f"tunable_mask must be a torch.Tensor or None, got {type(tunable_mask).__name__}"
        )
    if tunable_mask.ndim == 1:
        if tunable_mask.shape[0] != dim:
            raise ValueError(
                f"tunable_mask length {tunable_mask.shape[0]} != theta dim {dim}"
            )
        mask = tunable_mask.unsqueeze(0)
    elif tunable_mask.ndim == 2:
        if tunable_mask.shape[1] != dim or tunable_mask.shape[0] not in (1, batch_size):
            raise ValueError(
                f"tunable_mask shape {tuple(tunable_mask.shape)} is incompatible with "
                f"(B={batch_size}, K={dim})"
            )
        mask = tunable_mask
    else:
        raise ValueError(
            f"tunable_mask must have shape [K] or [B, K], got {tuple(tunable_mask.shape)}"
        )
    if mask.device != device:
        mask = mask.to(device=device)
    if mask.dtype == torch.bool:
        return mask
    if mask.is_floating_point():
        return mask > 0.5
    return mask != 0


def _coerce_bound_col(
    bound: float | int | torch.Tensor,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    """Coerce scalar or [B]/[B, 1] bound into shape [1, 1] or [B, 1]."""
    if isinstance(bound, torch.Tensor):
        if bound.dtype == torch.bool:
            raise ValueError(f"{name} cannot be a boolean tensor")
        shape = tuple(bound.shape)
        if shape == () or shape == (1,):
            out = bound.reshape(1, 1)
        elif shape == (batch_size,):
            out = bound.reshape(batch_size, 1)
        elif shape == (1, 1) or shape == (batch_size, 1):
            out = bound
        else:
            raise ValueError(
                f"{name} shape {shape} is incompatible with batch_size={batch_size}"
            )
        if out.device != device or out.dtype != dtype:
            out = out.to(device=device, dtype=dtype)
        return out
    val = _check_finite_float(name, bound)
    return torch.tensor([[val]], device=device, dtype=dtype)


def _default_l2_col(
    n_tunable_col: torch.Tensor,
    step_linf_col: torch.Tensor,
    *,
    min_l2: float = _DEFAULT_L2_MIN,
    max_l2: float = _DEFAULT_L2_MAX,
    coeff: float = _DEFAULT_L2_COEFF,
) -> torch.Tensor:
    raw = coeff * step_linf_col.clamp_min(0.0) * torch.sqrt(n_tunable_col.clamp_min(0.0))
    return torch.clamp(raw, min=min_l2, max=max_l2)


@dataclass(frozen=True)
class TrustRegionConfig:
    """Configuration for trust-region surrogate loss, eval projection, and step gating.

    Attributes:
        max_step_linf: Elementwise ``L_inf`` trust-region radius around
            ``theta_anchor`` (``<= 0`` disables the ``L_inf`` cap).
        max_step_l2: Rowwise ``L_2`` trust-region radius around
            ``theta_anchor``. ``None`` uses the dimension-scaled default
            :func:`default_trust_region_l2`; ``<= 0`` disables the ``L_2`` cap.
        max_global_linf: Global ``L_inf`` box bound on ``theta`` (``<= 0``
            disables global box clamping/penalty).
        w_tr: Weight on the composite soft trust-region tether
            ``(tr_linf + 0.5 * tr_l2 + w_anchor_pull * anchor_pull)``.
        w_box: Weight on the sum-reduced global box out-of-bounds penalty.
        w_div: Weight on batch diversity floor penalty (active for ``B >= 2``).
        w_non_tunable: Weight penalizing non-zero predictions on frozen dims.
        w_anchor_pull: Relative weight of quadratic anchor pull inside ``w_tr``.
        w_prior_var: Weight on latent prior variance tether
            ``(E[z^2] - 1)^2``.
        w_prior_mean: Weight on latent prior mean tether ``E[mean_b(z)^2]``.
        grad_clip_norm: Global gradient ``L_2`` clip norm before optimizer step
            (``None`` or ``<= 0`` disables clipping).
        step_gate_mult: Multiplier on ``max_step_linf`` / ``max_step_l2`` for
            the post-step probe output gate (``None`` or ``<= 0`` disables
            probe output gating).
        max_param_step_norm: Optional global ``L_2`` cap on raw post-step
            parameter displacement ``||theta_param_new - theta_param_old||_2``
            (``None`` or ``<= 0`` disables parameter-norm capping).
        eps: Positive smoothing epsilon inside ``sqrt(sq + eps)`` and
            denominator guards.
        recommended_lr: Recommended Adam learning rate for zero-norm surrogate
            generators (``1.5e-4 .. 2.0e-4``).
        recommended_betas: Recommended Adam momentum pair ``(beta1, beta2)``.
            Using ``beta1 = 0.5`` (instead of ``0.0``) avoids memoryless
            sign-like compounding across normless layers.
    """

    max_step_linf: float = 0.16
    max_step_l2: float | None = None
    max_global_linf: float = 0.85
    w_tr: float = 6.0
    w_box: float = 4.0
    w_div: float = 0.10
    w_non_tunable: float = 0.05
    w_anchor_pull: float = 0.08
    w_prior_var: float = 0.02
    w_prior_mean: float = 0.01
    grad_clip_norm: float | None = 1.0
    step_gate_mult: float | None = 1.25
    max_param_step_norm: float | None = None
    eps: float = 1e-8
    recommended_lr: float = 1.75e-4
    recommended_betas: tuple[float, float] = (0.5, 0.99)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "max_step_linf", _check_finite_float("max_step_linf", self.max_step_linf)
        )
        if self.max_step_l2 is not None:
            object.__setattr__(
                self, "max_step_l2", _check_finite_float("max_step_l2", self.max_step_l2)
            )
        object.__setattr__(
            self, "max_global_linf", _check_finite_float("max_global_linf", self.max_global_linf)
        )
        for name in (
            "w_tr",
            "w_box",
            "w_div",
            "w_non_tunable",
            "w_anchor_pull",
            "w_prior_var",
            "w_prior_mean",
        ):
            object.__setattr__(
                self, name, _check_finite_float(name, getattr(self, name), min_value=0.0)
            )
        if self.grad_clip_norm is not None:
            object.__setattr__(
                self,
                "grad_clip_norm",
                _check_finite_float("grad_clip_norm", self.grad_clip_norm, min_value=0.0),
            )
        if self.step_gate_mult is not None:
            object.__setattr__(
                self,
                "step_gate_mult",
                _check_finite_float("step_gate_mult", self.step_gate_mult, min_value=0.0),
            )
        if self.max_param_step_norm is not None:
            object.__setattr__(
                self,
                "max_param_step_norm",
                _check_finite_float(
                    "max_param_step_norm", self.max_param_step_norm, min_value=0.0
                ),
            )
        object.__setattr__(
            self, "eps", _check_finite_float("eps", self.eps, min_value=0.0, strict_min=True)
        )
        object.__setattr__(
            self,
            "recommended_lr",
            _check_finite_float("recommended_lr", self.recommended_lr, min_value=0.0, strict_min=True),
        )
        if (
            not isinstance(self.recommended_betas, tuple)
            or len(self.recommended_betas) != 2
        ):
            raise ValueError(
                f"recommended_betas must be a 2-tuple of floats, got {self.recommended_betas!r}"
            )
        b1 = _check_finite_float(
            "recommended_betas[0]",
            self.recommended_betas[0],
            min_value=0.0,
            max_value=1.0,
            strict_max=True,
        )
        b2 = _check_finite_float(
            "recommended_betas[1]",
            self.recommended_betas[1],
            min_value=0.0,
            max_value=1.0,
            strict_max=True,
        )
        object.__setattr__(self, "recommended_betas", (b1, b2))


def compute_replay_confidence(
    replay_size: int,
    *,
    min_conf: float = 0.35,
    full_replay_size: float = 16.0,
) -> float:
    """Compute replay-size-scaled surrogate confidence in ``[min_conf, 1.0]``.

    Implements ``min(1.0, max(min_conf, replay_size / full_replay_size))``.
    Handles ``replay_size == 0`` gracefully (returning ``min_conf``).
    """
    n = _check_int("replay_size", replay_size, minimum=0)
    lo = _check_finite_float("min_conf", min_conf, min_value=0.0, max_value=1.0)
    full = _check_finite_float("full_replay_size", full_replay_size, min_value=0.0, strict_min=True)
    return float(min(1.0, max(lo, float(n) / full)))


def compute_inner_grad_steps(
    replay_size: int,
    max_inner_steps: int,
    *,
    min_inner_steps: int = 2,
    oscillation_flips: int = 0,
) -> int:
    """Compute replay-size and oscillation-aware inner surrogate gradient step budget.

    Implements ``n = max(1, min(max_inner_steps, max(min_inner_steps, replay_size // 2)))``
    with halving ``max(min_inner_steps, n // 2)`` (clamped to ``[1, max_inner_steps]``)
    when ``oscillation_flips >= 1``. Returns ``0`` if ``max_inner_steps == 0`` and
    handles ``replay_size == 0`` gracefully.
    """
    n_replay = _check_int("replay_size", replay_size, minimum=0)
    max_steps = _check_int("max_inner_steps", max_inner_steps, minimum=0)
    min_steps = _check_int("min_inner_steps", min_inner_steps, minimum=0)
    flips = _check_int("oscillation_flips", oscillation_flips, minimum=0)
    if max_steps == 0:
        return 0
    steps = max(1, min(max_steps, max(min_steps, n_replay // 2)))
    if flips >= 1:
        steps = max(1, min(max_steps, max(min_steps, steps // 2)))
    return int(steps)


@dataclass(frozen=True)
class ReplayConfidenceSchedule:
    """Frozen schedule mapping replay buffer size and oscillation flips to inner-ascent controls.

    Attributes:
        min_conf: Lower bound on surrogate loss confidence weight.
        full_replay_size: Replay count at which surrogate confidence reaches ``1.0``.
        max_inner_steps: Upper bound on inner surrogate gradient steps per round.
        min_inner_steps: Floor on inner surrogate gradient steps (clamped by
            ``max_inner_steps``).
        halve_on_oscillation: Whether to halve inner steps when
            ``oscillation_flips >= 1``.
    """

    min_conf: float = 0.35
    full_replay_size: float = 16.0
    max_inner_steps: int = 8
    min_inner_steps: int = 2
    halve_on_oscillation: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "min_conf",
            _check_finite_float("min_conf", self.min_conf, min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self,
            "full_replay_size",
            _check_finite_float(
                "full_replay_size", self.full_replay_size, min_value=0.0, strict_min=True
            ),
        )
        _check_int("max_inner_steps", self.max_inner_steps, minimum=0)
        _check_int("min_inner_steps", self.min_inner_steps, minimum=0)
        if type(self.halve_on_oscillation) is not bool:
            raise ValueError(
                f"halve_on_oscillation must be a bool, got {self.halve_on_oscillation!r}"
            )

    def confidence(self, replay_size: int) -> float:
        """Return the replay-scaled surrogate confidence in ``[min_conf, 1.0]``."""
        return compute_replay_confidence(
            replay_size,
            min_conf=self.min_conf,
            full_replay_size=self.full_replay_size,
        )

    def inner_steps(self, replay_size: int, *, oscillation_flips: int = 0) -> int:
        """Return the inner gradient step count for ``replay_size`` and ``oscillation_flips``."""
        flips = _check_int("oscillation_flips", oscillation_flips, minimum=0)
        return compute_inner_grad_steps(
            replay_size,
            self.max_inner_steps,
            min_inner_steps=self.min_inner_steps,
            oscillation_flips=flips if self.halve_on_oscillation else 0,
        )

    def resolve(self, replay_size: int, *, oscillation_flips: int = 0) -> tuple[float, int]:
        """Return ``(surrogate_conf, n_inner_steps)`` together."""
        return (
            self.confidence(replay_size),
            self.inner_steps(replay_size, oscillation_flips=oscillation_flips),
        )


def default_trust_region_l2(
    n_tunable: int,
    max_step_linf: float = 0.16,
    *,
    min_l2: float = _DEFAULT_L2_MIN,
    max_l2: float = _DEFAULT_L2_MAX,
    coeff: float = _DEFAULT_L2_COEFF,
) -> float:
    """Compute dimension-scaled default ``L_2`` trust-region radius.

    Implements ``min(max_l2, max(min_l2, coeff * max(0.0, max_step_linf) * sqrt(n_tunable)))``.
    """
    n_tun = _check_int("n_tunable", n_tunable, minimum=0)
    linf = _check_finite_float("max_step_linf", max_step_linf)
    lo = _check_finite_float("min_l2", min_l2, min_value=0.0)
    hi = _check_finite_float("max_l2", max_l2, min_value=lo)
    c = _check_finite_float("coeff", coeff, min_value=0.0)
    raw = c * max(0.0, linf) * math.sqrt(float(n_tun))
    return float(min(hi, max(lo, raw)))


@torch.no_grad()
def project_trust_region_eval(
    theta_raw: torch.Tensor,
    theta_anchor: torch.Tensor,
    *,
    tunable_mask: torch.Tensor | None = None,
    max_step_linf: float | torch.Tensor = 0.16,
    max_step_l2: float | torch.Tensor | None = None,
    max_global_linf: float | torch.Tensor = 0.85,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Hard evaluation/proposal-boundary trust-region projection (never inside ``G.forward()``).

    Applies in order under ``@torch.no_grad()``:
    1. Masked displacement ``delta = where(tunable_mask, theta_raw - theta_anchor, 0)``.
    2. Elementwise ``L_inf`` clamp to ``[-max_step_linf, +max_step_linf]`` where ``> 0``.
    3. Rowwise ``L_2`` ball projection onto radius ``max_step_l2`` where ``> 0``
       (defaulting to :func:`default_trust_region_l2` when ``max_step_l2 is None``).
    4. Global box clamp of ``theta_anchor + delta`` to ``[-max_global_linf, +max_global_linf]``
       where ``> 0``, followed by exact ``0.0`` zeroing on frozen dimensions.

    Supports ``theta_raw`` of shape ``[K]`` or ``[B, K]``, ``theta_anchor`` of
    shape ``[K]`` or ``[B, K]``, and scalar or ``[B]``/``[B, 1]`` bounds.
    """
    eps_val = _check_finite_float("eps", eps, min_value=0.0, strict_min=True)
    raw_2d, was_1d = _coerce_theta_2d(theta_raw.detach(), name="theta_raw")
    bsz, dim = raw_2d.shape
    device = raw_2d.device
    dtype = raw_2d.dtype

    anchor = _coerce_anchor(theta_anchor.detach(), bsz, dim, device=device, dtype=dtype)
    tun_mask = _coerce_tunable_mask(tunable_mask, bsz, dim, device=device)

    zero = torch.zeros((bsz, dim), device=device, dtype=dtype)
    delta = torch.where(tun_mask, raw_2d - anchor, zero)

    step_linf_col = _coerce_bound_col(
        max_step_linf, bsz, device=device, dtype=dtype, name="max_step_linf"
    )
    linf_active = step_linf_col > 0.0
    eff_linf = step_linf_col.clamp_min(0.0)
    delta = torch.where(linf_active, torch.clamp(delta, min=-eff_linf, max=eff_linf), delta)

    if max_step_l2 is None:
        n_tun_col = tun_mask.to(dtype=dtype).sum(dim=-1, keepdim=True)
        step_l2_col = _default_l2_col(n_tun_col, step_linf_col)
    else:
        step_l2_col = _coerce_bound_col(
            max_step_l2, bsz, device=device, dtype=dtype, name="max_step_l2"
        )
    l2_active = step_l2_col > 0.0
    eff_l2 = step_l2_col.clamp_min(0.0)
    delta_norm = torch.sqrt(delta.square().sum(dim=-1, keepdim=True))
    scale = torch.clamp(eff_l2 / delta_norm.clamp_min(eps_val), max=1.0)
    delta = torch.where(l2_active, delta * scale, delta)

    out = anchor + delta
    global_linf_col = _coerce_bound_col(
        max_global_linf, bsz, device=device, dtype=dtype, name="max_global_linf"
    )
    box_active = global_linf_col > 0.0
    eff_box = global_linf_col.clamp_min(0.0)
    out = torch.where(box_active, torch.clamp(out, min=-eff_box, max=eff_box), out)
    out = torch.where(tun_mask, out, zero)

    if was_1d:
        return out.squeeze(0)
    return out


def soft_trust_region_loss(
    theta_pred: torch.Tensor,
    theta_anchor: torch.Tensor,
    *,
    z: torch.Tensor | None = None,
    tunable_mask: torch.Tensor | None = None,
    max_step_linf: float | torch.Tensor | None = None,
    max_step_l2: float | torch.Tensor | None = None,
    max_global_linf: float | torch.Tensor | None = None,
    surrogate_loss: torch.Tensor | None = None,
    surrogate_conf: float | torch.Tensor = 1.0,
    config: TrustRegionConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Differentiable inner-loop soft trust-region tether (strictly outside ``G.forward()``).

    Computes the sum-reduced trust-region and global box tethers:

    * ``tr_linf = F.relu(delta.abs() - step_linf).square().sum(dim=-1).mean()``
    * ``delta_l2 = sqrt(delta.square().sum(dim=-1) + eps)``
    * ``tr_l2 = F.relu(delta_l2 - step_l2).square().mean()``
    * ``anchor_pull = (delta.square().sum(dim=-1) / max(step_l2**2, 1e-4)).mean()``
    * ``oob = F.relu(theta_pred.abs() - max_global_linf).square().sum(dim=-1).mean()``
    * ``non_tun = (theta_pred * (1 - tun_mask_f)).square().mean()``
    * ``div_loss = (F.relu(min(0.05, 0.40 * step_linf) - std_dim).square() * tun_mask_f).sum() / max(1, N_tun)``
      (for ``B >= 2``, using smooth ``std_dim = sqrt(var_dim + eps)``; ``0.0`` for ``B == 1``)
    * ``prior_tether = w_prior_var * (mean(z^2) - 1)^2 + w_prior_mean * mean(mean_b(z)^2)``

    Total loss:
    ``surrogate_conf * surrogate_loss + w_tr * (tr_linf + 0.5 * tr_l2 + w_anchor_pull * anchor_pull)
    + w_box * oob + w_div * div_loss + w_non_tunable * non_tun + prior_tether``.

    Returns:
        ``(total_loss, stats_dict)`` where ``stats_dict`` holds detached primal
        scalar diagnostic tensors (zero GPU-CPU sync, safe under ``fwAD``).
    """
    cfg = config if config is not None else TrustRegionConfig()
    pred_2d, _ = _coerce_theta_2d(theta_pred, name="theta_pred")
    bsz, dim = pred_2d.shape
    device = pred_2d.device
    dtype = pred_2d.dtype

    anchor = _coerce_anchor(theta_anchor, bsz, dim, device=device, dtype=dtype)
    tun_mask = _coerce_tunable_mask(tunable_mask, bsz, dim, device=device)
    tun_mask_f = tun_mask.to(dtype=dtype)
    n_tun_col = tun_mask_f.sum(dim=-1, keepdim=True)
    has_tunable = (n_tun_col.squeeze(-1) > 0.0).to(dtype=dtype)

    linf_arg = cfg.max_step_linf if max_step_linf is None else max_step_linf
    step_linf_col = _coerce_bound_col(
        linf_arg, bsz, device=device, dtype=dtype, name="max_step_linf"
    )
    l2_arg = cfg.max_step_l2 if max_step_l2 is None else max_step_l2
    if l2_arg is None:
        step_l2_col = _default_l2_col(n_tun_col, step_linf_col)
    else:
        step_l2_col = _coerce_bound_col(
            l2_arg, bsz, device=device, dtype=dtype, name="max_step_l2"
        )
    global_arg = cfg.max_global_linf if max_global_linf is None else max_global_linf
    global_linf_col = _coerce_bound_col(
        global_arg, bsz, device=device, dtype=dtype, name="max_global_linf"
    )

    if isinstance(surrogate_conf, torch.Tensor):
        if surrogate_conf.dtype == torch.bool or surrogate_conf.numel() != 1:
            raise ValueError(
                "surrogate_conf tensor must be a single numeric scalar, "
                f"got shape {tuple(surrogate_conf.shape)}, dtype {surrogate_conf.dtype}"
            )
        conf_val: float | torch.Tensor = surrogate_conf.reshape(()).to(device=device, dtype=dtype)
    else:
        conf_val = _check_finite_float("surrogate_conf", surrogate_conf, min_value=0.0)

    delta = (pred_2d - anchor) * tun_mask_f

    # Sum-reduced L_inf penalty (no 1/K dilution).
    linf_active = (step_linf_col > 0.0).to(dtype=dtype)
    eff_linf = step_linf_col.clamp_min(0.0)
    tr_linf = (F.relu(delta.abs() - eff_linf).square() * linf_active).sum(dim=-1).mean()

    # Smooth L_2 penalty and quadratic anchor pull.
    step_l2_1d = step_l2_col.squeeze(-1)
    l2_active = (step_l2_1d > 0.0).to(dtype=dtype) * has_tunable
    eff_l2 = step_l2_1d.clamp_min(0.0)
    delta_sq_sum = delta.square().sum(dim=-1)
    delta_l2 = torch.sqrt(delta_sq_sum + cfg.eps)
    tr_l2 = (F.relu(delta_l2 - eff_l2).square() * l2_active).mean()
    anchor_denom = eff_l2.square().clamp_min(_ANCHOR_DENOM_MIN)
    anchor_pull = ((delta_sq_sum / anchor_denom) * l2_active).mean()

    # Sum-reduced global box out-of-bounds penalty (no 1/K dilution).
    box_active = (global_linf_col > 0.0).to(dtype=dtype)
    eff_box = global_linf_col.clamp_min(0.0)
    oob = (F.relu(pred_2d.abs() - eff_box).square() * box_active).sum(dim=-1).mean()

    # Non-tunable zero-tether.
    non_tun = (pred_2d * (1.0 - tun_mask_f)).square().mean()

    # Batch diversity floor on tunable dimensions (B >= 2 only, smooth sqrt(var + eps)).
    if bsz >= 2:
        centered = pred_2d - pred_2d.mean(dim=0, keepdim=True)
        var_dim = centered.square().mean(dim=0)
        std_dim = torch.sqrt(var_dim + cfg.eps)
        tun_mask_dim = tun_mask_f[0] if tun_mask_f.shape[0] == 1 else tun_mask_f.amax(dim=0)
        n_tun_div = tun_mask_dim.sum().clamp_min(1.0)
        step_linf_div = eff_linf.mean()
        div_target = torch.clamp(_DIV_TARGET_FRAC * step_linf_div, max=_DIV_TARGET_MAX)
        div_loss = (F.relu(div_target - std_dim).square() * tun_mask_dim).sum() / n_tun_div
    else:
        div_loss = pred_2d.new_zeros(())

    # Optional latent prior tether.
    if z is not None:
        if not isinstance(z, torch.Tensor) or not z.is_floating_point():
            raise ValueError(f"z must be a floating-point torch.Tensor, got {type(z).__name__}")
        if z.ndim < 1:
            raise ValueError(f"z must have at least 1 dimension, got shape {tuple(z.shape)}")
        z_t = z.unsqueeze(0) if z.ndim == 1 else z
        if z_t.device != device or z_t.dtype != dtype:
            z_t = z_t.to(device=device, dtype=dtype)
        prior_var = (z_t.square().mean() - 1.0).square()
        prior_mean = z_t.mean(dim=0).square().mean()
        prior_tether = cfg.w_prior_var * prior_var + cfg.w_prior_mean * prior_mean
    else:
        prior_tether = pred_2d.new_zeros(())

    # Optional replay-confidence-scaled surrogate objective.
    if surrogate_loss is not None:
        if not isinstance(surrogate_loss, torch.Tensor) or not surrogate_loss.is_floating_point():
            raise ValueError(
                "surrogate_loss must be a floating-point torch.Tensor or None, "
                f"got {type(surrogate_loss).__name__}"
            )
        raw_surrogate = surrogate_loss if surrogate_loss.ndim == 0 else surrogate_loss.mean()
        if raw_surrogate.device != device or raw_surrogate.dtype != dtype:
            raw_surrogate = raw_surrogate.to(device=device, dtype=dtype)
        surrogate_weighted = raw_surrogate * conf_val
    else:
        raw_surrogate = pred_2d.new_zeros(())
        surrogate_weighted = pred_2d.new_zeros(())

    tr_term = cfg.w_tr * (tr_linf + _TR_L2_REL_WEIGHT * tr_l2 + cfg.w_anchor_pull * anchor_pull)
    total_loss = (
        surrogate_weighted
        + tr_term
        + cfg.w_box * oob
        + cfg.w_div * div_loss
        + cfg.w_non_tunable * non_tun
        + prior_tether
    )

    delta_abs_max = (
        delta.abs().amax() if delta.numel() > 0 else pred_2d.new_zeros(())
    )
    delta_l2_actual = torch.sqrt(delta_sq_sum)
    conf_tensor = (
        conf_val
        if isinstance(conf_val, torch.Tensor)
        else torch.tensor(conf_val, device=device, dtype=dtype)
    )
    stats = {
        "total_loss": _detach_primal(total_loss),
        "surrogate_loss": _detach_primal(raw_surrogate),
        "surrogate_weighted": _detach_primal(surrogate_weighted),
        "surrogate_conf": _detach_primal(conf_tensor),
        "tr_linf": _detach_primal(tr_linf),
        "tr_l2": _detach_primal(tr_l2),
        "anchor_pull": _detach_primal(anchor_pull),
        "oob": _detach_primal(oob),
        "non_tunable": _detach_primal(non_tun),
        "div_loss": _detach_primal(div_loss),
        "prior_tether": _detach_primal(prior_tether),
        "delta_linf_max": _detach_primal(delta_abs_max),
        "delta_l2_max": _detach_primal(delta_l2_actual.amax()),
        "delta_l2_mean": _detach_primal(delta_l2_actual.mean()),
    }
    return total_loss, stats


class SoftTrustRegionLoss(nn.Module):
    """Stateless zero-norm ``nn.Module`` wrapper for :func:`soft_trust_region_loss`.

    Holds 0 trainable parameters, 0 buffers, and 0 normalization layers, and
    declares ``_fwad_path_is_attn_free = True`` for ``particlegan`` ``unified_v22``
    compatibility.
    """

    _fwad_path_is_attn_free: bool = True

    def __init__(self, config: TrustRegionConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else TrustRegionConfig()

    def forward(
        self,
        theta_pred: torch.Tensor,
        theta_anchor: torch.Tensor,
        *,
        z: torch.Tensor | None = None,
        tunable_mask: torch.Tensor | None = None,
        max_step_linf: float | torch.Tensor | None = None,
        max_step_l2: float | torch.Tensor | None = None,
        max_global_linf: float | torch.Tensor | None = None,
        surrogate_loss: torch.Tensor | None = None,
        surrogate_conf: float | torch.Tensor = 1.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return soft_trust_region_loss(
            theta_pred,
            theta_anchor,
            z=z,
            tunable_mask=tunable_mask,
            max_step_linf=max_step_linf,
            max_step_l2=max_step_l2,
            max_global_linf=max_global_linf,
            surrogate_loss=surrogate_loss,
            surrogate_conf=surrogate_conf,
            config=self.config,
        )


def _extract_params(
    params_or_module: Iterable[torch.nn.Parameter] | nn.Module,
) -> tuple[list[torch.nn.Parameter], nn.Module | None]:
    if isinstance(params_or_module, nn.Module):
        return [p for p in params_or_module.parameters() if p.requires_grad], params_or_module
    return [p for p in params_or_module if p.requires_grad], None


@torch.no_grad()
def _global_param_delta_norm(
    params: Sequence[torch.nn.Parameter],
    snapshot: Sequence[torch.Tensor],
) -> float:
    total_sq = 0.0
    for p, s in zip(params, snapshot):
        diff = p.detach() - s
        if not bool(torch.isfinite(diff).all().item()):
            return float("inf")
        total_sq += float(diff.to(dtype=torch.float64).square().sum().item())
    return math.sqrt(total_sq)


@torch.no_grad()
def _global_grad_norm(params: Sequence[torch.nn.Parameter]) -> float:
    total_sq = 0.0
    for p in params:
        if p.grad is None:
            continue
        if not bool(torch.isfinite(p.grad).all().item()):
            return float("inf")
        total_sq += float(p.grad.detach().to(dtype=torch.float64).square().sum().item())
    return math.sqrt(total_sq)


@torch.no_grad()
def project_parameter_trust_region(
    params: Iterable[torch.nn.Parameter] | nn.Module,
    snapshot: Sequence[torch.Tensor],
    max_param_step_norm: float,
    *,
    eps: float = 1e-8,
) -> tuple[float, float, float]:
    """Project post-step parameters into an ``L_2`` trust ball around ``snapshot``.

    Operates in-place under ``@torch.no_grad()``. If any parameter became
    non-finite, rolls back to ``snapshot`` with ``scale = 0.0``.

    Returns:
        ``(raw_step_norm, final_step_norm, scale)`` where ``scale == 1.0`` when
        no scaling was needed, ``scale in (0, 1)`` when projected onto the
        sphere of radius ``max_param_step_norm``, and ``0.0`` on rollback.
    """
    max_norm = _check_finite_float("max_param_step_norm", max_param_step_norm, min_value=0.0)
    eps_val = _check_finite_float("eps", eps, min_value=0.0, strict_min=True)
    param_list, _ = _extract_params(params)
    if len(param_list) != len(snapshot):
        raise ValueError(
            f"snapshot length {len(snapshot)} != number of trainable params {len(param_list)}"
        )
    raw_norm = _global_param_delta_norm(param_list, snapshot)
    if not math.isfinite(raw_norm):
        for p, s in zip(param_list, snapshot):
            p.copy_(s)
        return raw_norm, 0.0, 0.0
    if max_norm <= 0.0 or raw_norm <= max_norm:
        return raw_norm, raw_norm, 1.0
    scale = max_norm / max(raw_norm, eps_val)
    for p, s in zip(param_list, snapshot):
        p.copy_(s + scale * (p - s))
    return raw_norm, raw_norm * scale, float(scale)


@dataclass(frozen=True)
class TrustRegionStepStats:
    """Diagnostics returned by :func:`step_norm_gated_update` and :class:`TrustRegionGeneratorStep`."""

    applied: bool
    rolled_back: bool
    grad_clipped: bool
    param_gate_triggered: bool
    probe_gate_triggered: bool
    step_scale: float
    grad_norm: float
    param_step_norm_raw: float
    param_step_norm: float
    probe_linf_before: float | None = None
    probe_linf_after: float | None = None
    probe_l2_before: float | None = None
    probe_l2_after: float | None = None
    probe_jump_linf: float | None = None
    probe_jump_l2: float | None = None
    backtrack_iters: int = 0
    reason: str = "ok"


@torch.no_grad()
def _probe_metrics(
    theta_2d: torch.Tensor,
    ref_2d: torch.Tensor,
    tun_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    diff = torch.where(tun_mask, theta_2d - ref_2d, torch.zeros_like(theta_2d))
    linf_rows = diff.abs().amax(dim=-1) if diff.shape[-1] > 0 else diff.new_zeros((diff.shape[0],))
    l2_rows = torch.sqrt(diff.square().sum(dim=-1))
    return linf_rows, l2_rows


def step_norm_gated_update(
    params: Iterable[torch.nn.Parameter] | nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    loss: torch.Tensor | None = None,
    backward: bool = True,
    zero_grad_before_backward: bool = True,
    generator: nn.Module | None = None,
    z_probe: torch.Tensor | None = None,
    probe_fn: Callable[[], torch.Tensor] | None = None,
    theta_anchor: torch.Tensor | None = None,
    tunable_mask: torch.Tensor | None = None,
    max_step_linf: float | torch.Tensor | None = None,
    max_step_l2: float | torch.Tensor | None = None,
    grad_clip_norm: float | None = None,
    step_gate_mult: float | None = None,
    max_param_step_norm: float | None = None,
    max_backtrack_iters: int = 12,
    config: TrustRegionConfig | None = None,
) -> TrustRegionStepStats:
    """Optimizer-agnostic step-norm & probe-output trust-gated generator update.

    Safely steps any PyTorch optimizer (``Adam``, ``UnifiedV22Optimizer``, etc.)
    on a zero-norm generator without modifying ``G.forward()``:

    1. Validates ``loss`` finiteness before running ``loss.backward()``.
    2. Validates gradient finiteness across all trainable parameters before
       touching optimizer state; rolls back cleanly if any loss/grad is non-finite.
    3. Snapshots pre-step parameters and (when ``probe_fn`` or ``(generator, z_probe)``
       is supplied) pre-step reference probe ``theta_0 = G(z_probe)`` under
       ``torch.no_grad()``.
    4. Applies global ``clip_grad_norm_(params, grad_clip_norm)`` when configured.
    5. Calls ``optimizer.step()`` and verifies post-step parameter finiteness.
    6. Enforces optional ``max_param_step_norm`` via
       :func:`project_parameter_trust_region`.
    7. Enforces optional probe output displacement gate
       (``step_gate_mult * max_step_linf`` and ``step_gate_mult * max_step_l2``
       against ``theta_anchor``, or against ``theta_0`` when ``theta_anchor is None``)
       by smoothly interpolating parameters ``p = p_pre + alpha * (p_post - p_pre)``
       via bracketed bisection so single-step amplification on a zero-norm trunk
       is strictly bounded.
    """
    cfg = config if config is not None else TrustRegionConfig()
    _check_int("max_backtrack_iters", max_backtrack_iters, minimum=1)

    param_list, inferred_gen = _extract_params(params)
    gen_module = generator if generator is not None else inferred_gen
    if z_probe is not None and gen_module is None and probe_fn is None:
        raise ValueError(
            "z_probe requires passing an nn.Module as `params`, setting `generator`, "
            "or providing `probe_fn` so the probe output trust gate can be evaluated."
        )
    if not param_list:
        return TrustRegionStepStats(
            applied=False,
            rolled_back=False,
            grad_clipped=False,
            param_gate_triggered=False,
            probe_gate_triggered=False,
            step_scale=0.0,
            grad_norm=0.0,
            param_step_norm_raw=0.0,
            param_step_norm=0.0,
            reason="empty_params",
        )

    eff_grad_clip = cfg.grad_clip_norm if grad_clip_norm is None else _check_finite_float(
        "grad_clip_norm", grad_clip_norm, min_value=0.0
    )
    eff_gate_mult = cfg.step_gate_mult if step_gate_mult is None else _check_finite_float(
        "step_gate_mult", step_gate_mult, min_value=0.0
    )
    eff_max_param_step = (
        cfg.max_param_step_norm
        if max_param_step_norm is None
        else _check_finite_float("max_param_step_norm", max_param_step_norm, min_value=0.0)
    )

    # 1. Check loss finiteness before backward (leaves optimizer state untouched on NaN/Inf).
    if loss is not None:
        if not isinstance(loss, torch.Tensor) or not loss.is_floating_point():
            raise ValueError(
                f"loss must be a floating-point torch.Tensor or None, got {type(loss).__name__}"
            )
        if not bool(torch.isfinite(loss.detach()).all().item()):
            optimizer.zero_grad(set_to_none=True)
            return TrustRegionStepStats(
                applied=False,
                rolled_back=True,
                grad_clipped=False,
                param_gate_triggered=False,
                probe_gate_triggered=False,
                step_scale=0.0,
                grad_norm=float("nan"),
                param_step_norm_raw=0.0,
                param_step_norm=0.0,
                reason="non_finite_loss",
            )
        if backward:
            if zero_grad_before_backward:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()

    # 2. Check gradient finiteness before touching optimizer state.
    for p in param_list:
        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
            optimizer.zero_grad(set_to_none=True)
            return TrustRegionStepStats(
                applied=False,
                rolled_back=True,
                grad_clipped=False,
                param_gate_triggered=False,
                probe_gate_triggered=False,
                step_scale=0.0,
                grad_norm=float("inf"),
                param_step_norm_raw=0.0,
                param_step_norm=0.0,
                reason="non_finite_grad",
            )

    grad_norm_before = _global_grad_norm(param_list)
    if not math.isfinite(grad_norm_before):
        optimizer.zero_grad(set_to_none=True)
        return TrustRegionStepStats(
            applied=False,
            rolled_back=True,
            grad_clipped=False,
            param_gate_triggered=False,
            probe_gate_triggered=False,
            step_scale=0.0,
            grad_norm=grad_norm_before,
            param_step_norm_raw=0.0,
            param_step_norm=0.0,
            reason="non_finite_grad",
        )

    # 3. Snapshot pre-step parameters and optional reference probe under no_grad.
    def _eval_probe_2d() -> torch.Tensor | None:
        if probe_fn is not None:
            raw = probe_fn()
        elif gen_module is not None and z_probe is not None:
            raw = gen_module(z_probe)
        else:
            return None
        out_2d, _ = _coerce_theta_2d(raw.detach(), name="probe_output")
        return out_2d.clone()

    with torch.no_grad():
        snapshot = [p.detach().clone() for p in param_list]
        theta_pre = _eval_probe_2d()

    # 4. Clip gradients when enabled.
    grad_clipped = False
    if eff_grad_clip is not None and eff_grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(param_list, eff_grad_clip)
        grad_clipped = grad_norm_before > eff_grad_clip

    # 5. Step optimizer and verify post-step parameter finiteness.
    optimizer.step()

    with torch.no_grad():
        raw_param_step_norm = _global_param_delta_norm(param_list, snapshot)
        if not math.isfinite(raw_param_step_norm):
            for p, s in zip(param_list, snapshot):
                p.copy_(s)
            optimizer.zero_grad(set_to_none=True)
            return TrustRegionStepStats(
                applied=False,
                rolled_back=True,
                grad_clipped=grad_clipped,
                param_gate_triggered=False,
                probe_gate_triggered=False,
                step_scale=0.0,
                grad_norm=grad_norm_before,
                param_step_norm_raw=raw_param_step_norm,
                param_step_norm=0.0,
                reason="non_finite_post_step",
            )

        # 6. Optional parameter step-norm trust ball projection.
        param_gate_triggered = False
        param_scale = 1.0
        final_param_step_norm = raw_param_step_norm
        if eff_max_param_step is not None and eff_max_param_step > 0.0:
            _, final_param_step_norm, param_scale = project_parameter_trust_region(
                param_list,
                snapshot,
                eff_max_param_step,
                eps=cfg.eps,
            )
            param_gate_triggered = param_scale < 1.0

        # 7. Optional probe output trust-region gate with smooth parameter interpolation.
        if theta_pre is None:
            reason = "param_gate_scaled" if param_gate_triggered else "ok"
            return TrustRegionStepStats(
                applied=True,
                rolled_back=False,
                grad_clipped=grad_clipped,
                param_gate_triggered=param_gate_triggered,
                probe_gate_triggered=False,
                step_scale=param_scale,
                grad_norm=grad_norm_before,
                param_step_norm_raw=raw_param_step_norm,
                param_step_norm=final_param_step_norm,
                reason=reason,
            )

        bsz, dim = theta_pre.shape
        device = theta_pre.device
        dtype = theta_pre.dtype
        tun_mask = _coerce_tunable_mask(tunable_mask, bsz, dim, device=device)
        has_anchor = theta_anchor is not None
        ref_2d = (
            _coerce_anchor(theta_anchor.detach(), bsz, dim, device=device, dtype=dtype)
            if has_anchor
            else theta_pre
        )

        pre_linf_rows, pre_l2_rows = _probe_metrics(theta_pre, ref_2d, tun_mask)
        probe_linf_before = float(pre_linf_rows.amax().item())
        probe_l2_before = float(pre_l2_rows.amax().item())

        linf_arg = cfg.max_step_linf if max_step_linf is None else max_step_linf
        step_linf_col = _coerce_bound_col(
            linf_arg, bsz, device=device, dtype=dtype, name="max_step_linf"
        )
        l2_arg = cfg.max_step_l2 if max_step_l2 is None else max_step_l2
        if l2_arg is None:
            n_tun_col = tun_mask.to(dtype=dtype).sum(dim=-1, keepdim=True)
            step_l2_col = _default_l2_col(n_tun_col, step_linf_col)
        else:
            step_l2_col = _coerce_bound_col(
                l2_arg, bsz, device=device, dtype=dtype, name="max_step_l2"
            )

        gate_enabled = eff_gate_mult is not None and eff_gate_mult > 0.0
        gate_mult_f = float(eff_gate_mult) if gate_enabled else 0.0
        gate_linf_1d = (step_linf_col.squeeze(-1) * gate_mult_f).expand(bsz)
        gate_l2_1d = (step_l2_col.squeeze(-1) * gate_mult_f).expand(bsz)
        linf_active = (step_linf_col.squeeze(-1) > 0.0).expand(bsz) & gate_enabled
        l2_active = (step_l2_col.squeeze(-1) > 0.0).expand(bsz) & gate_enabled

        # If theta_pre was already outside the anchor trust gate (e.g., right after an
        # anchor switch), permit steps that contract toward theta_anchor while still
        # capping single-step output jumps at gate_linf / gate_l2.
        eff_anchor_linf = torch.maximum(gate_linf_1d, pre_linf_rows)
        eff_anchor_l2 = torch.maximum(gate_l2_1d, pre_l2_rows)
        pre_outside_linf = has_anchor & (pre_linf_rows > gate_linf_1d)
        pre_outside_l2 = has_anchor & (pre_l2_rows > gate_l2_1d)

        def _check_probe(theta_cand: torch.Tensor) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if not bool(torch.isfinite(theta_cand).all().item()):
                inf_t = torch.full((bsz,), float("inf"), device=device, dtype=dtype)
                return False, inf_t, inf_t, inf_t, inf_t
            ref_linf, ref_l2 = _probe_metrics(theta_cand, ref_2d, tun_mask)
            jump_linf, jump_l2 = _probe_metrics(theta_cand, theta_pre, tun_mask)
            if not gate_enabled:
                return True, ref_linf, ref_l2, jump_linf, jump_l2
            tol = 1e-7
            ok = True
            if bool(linf_active.any().item()):
                if has_anchor:
                    ok_anchor = bool(
                        ((~linf_active) | (ref_linf <= eff_anchor_linf + tol)).all().item()
                    )
                    ok_jump = bool(
                        ((~(linf_active & pre_outside_linf)) | (jump_linf <= gate_linf_1d + tol))
                        .all()
                        .item()
                    )
                    ok = ok and ok_anchor and ok_jump
                else:
                    ok = ok and bool(
                        ((~linf_active) | (jump_linf <= gate_linf_1d + tol)).all().item()
                    )
            if ok and bool(l2_active.any().item()):
                if has_anchor:
                    ok_anchor_l2 = bool(
                        ((~l2_active) | (ref_l2 <= eff_anchor_l2 + tol)).all().item()
                    )
                    ok_jump_l2 = bool(
                        ((~(l2_active & pre_outside_l2)) | (jump_l2 <= gate_l2_1d + tol))
                        .all()
                        .item()
                    )
                    ok = ok and ok_anchor_l2 and ok_jump_l2
                else:
                    ok = ok and bool(
                        ((~l2_active) | (jump_l2 <= gate_l2_1d + tol)).all().item()
                    )
            return ok, ref_linf, ref_l2, jump_linf, jump_l2

        theta_post = _eval_probe_2d()
        assert theta_post is not None
        ok_post, post_linf_rows, post_l2_rows, jump_linf_rows, jump_l2_rows = _check_probe(
            theta_post
        )

        if ok_post:
            reason = "param_gate_scaled" if param_gate_triggered else "ok"
            return TrustRegionStepStats(
                applied=True,
                rolled_back=False,
                grad_clipped=grad_clipped,
                param_gate_triggered=param_gate_triggered,
                probe_gate_triggered=False,
                step_scale=param_scale,
                grad_norm=grad_norm_before,
                param_step_norm_raw=raw_param_step_norm,
                param_step_norm=final_param_step_norm,
                probe_linf_before=probe_linf_before,
                probe_linf_after=float(post_linf_rows.amax().item()),
                probe_l2_before=probe_l2_before,
                probe_l2_after=float(post_l2_rows.amax().item()),
                probe_jump_linf=float(jump_linf_rows.amax().item()),
                probe_jump_l2=float(jump_l2_rows.amax().item()),
                backtrack_iters=0,
                reason=reason,
            )

        # Backtrack smoothly along p(alpha) = p_pre + alpha * (p_post - p_pre).
        if not bool(torch.isfinite(theta_pre).all().item()):
            for p, s in zip(param_list, snapshot):
                p.copy_(s)
            return TrustRegionStepStats(
                applied=False,
                rolled_back=True,
                grad_clipped=grad_clipped,
                param_gate_triggered=param_gate_triggered,
                probe_gate_triggered=True,
                step_scale=0.0,
                grad_norm=grad_norm_before,
                param_step_norm_raw=raw_param_step_norm,
                param_step_norm=0.0,
                probe_linf_before=probe_linf_before,
                probe_linf_after=probe_linf_before,
                probe_l2_before=probe_l2_before,
                probe_l2_after=probe_l2_before,
                probe_jump_linf=0.0,
                probe_jump_l2=0.0,
                backtrack_iters=0,
                reason="probe_gate_rollback",
            )

        deltas = [p.detach() - s for p, s in zip(param_list, snapshot)]

        def _set_alpha(alpha_val: float) -> None:
            for p, s, dp in zip(param_list, snapshot, deltas):
                p.copy_(s + alpha_val * dp)

        # Analytical initial bracket guess when post-step probe is finite.
        init_guess = 0.5
        if bool(torch.isfinite(theta_post).all().item()):
            ratios: list[float] = []
            if bool(linf_active.any().item()):
                for i in range(bsz):
                    if not bool(linf_active[i].item()):
                        continue
                    g_val = float(gate_linf_1d[i].item())
                    p_jump = float(jump_linf_rows[i].item())
                    if p_jump > cfg.eps:
                        if has_anchor and not bool(pre_outside_linf[i].item()):
                            pre_v = float(pre_linf_rows[i].item())
                            post_v = float(post_linf_rows[i].item())
                            if post_v > g_val and post_v > pre_v + cfg.eps:
                                ratios.append(max(0.0, (g_val - pre_v) / (post_v - pre_v)))
                        elif p_jump > g_val:
                            ratios.append(g_val / p_jump)
            if bool(l2_active.any().item()):
                for i in range(bsz):
                    if not bool(l2_active[i].item()):
                        continue
                    g_val = float(gate_l2_1d[i].item())
                    p_jump = float(jump_l2_rows[i].item())
                    if p_jump > cfg.eps:
                        if has_anchor and not bool(pre_outside_l2[i].item()):
                            pre_v = float(pre_l2_rows[i].item())
                            post_v = float(post_l2_rows[i].item())
                            if post_v > g_val and post_v > pre_v + cfg.eps:
                                ratios.append(max(0.0, (g_val - pre_v) / (post_v - pre_v)))
                        elif p_jump > g_val:
                            ratios.append(g_val / p_jump)
            if ratios:
                init_guess = min(0.95, max(0.01, 0.9 * min(ratios)))

        lo = 0.0
        hi = 1.0
        best_linf = pre_linf_rows
        best_l2 = pre_l2_rows
        best_jump_linf = torch.zeros_like(pre_linf_rows)
        best_jump_l2 = torch.zeros_like(pre_l2_rows)
        iters = 0

        for it in range(max_backtrack_iters):
            alpha_try = init_guess if it == 0 else 0.5 * (lo + hi)
            _set_alpha(alpha_try)
            cand = _eval_probe_2d()
            assert cand is not None
            ok_try, r_linf, r_l2, j_linf, j_l2 = _check_probe(cand)
            iters = it + 1
            if ok_try:
                lo = alpha_try
                best_linf = r_linf
                best_l2 = r_l2
                best_jump_linf = j_linf
                best_jump_l2 = j_l2
                if hi - lo <= 0.03 * max(lo, 0.1):
                    break
            else:
                hi = alpha_try

        _set_alpha(lo)
        net_scale = float(param_scale * lo)
        final_norm = float(final_param_step_norm * lo)
        rolled_back = lo == 0.0
        if rolled_back:
            reason = "probe_gate_rollback"
        elif param_gate_triggered:
            reason = "param_and_probe_gate_scaled"
        else:
            reason = "probe_gate_scaled"
        return TrustRegionStepStats(
            applied=not rolled_back,
            rolled_back=rolled_back,
            grad_clipped=grad_clipped,
            param_gate_triggered=param_gate_triggered,
            probe_gate_triggered=True,
            step_scale=net_scale,
            grad_norm=grad_norm_before,
            param_step_norm_raw=raw_param_step_norm,
            param_step_norm=final_norm,
            probe_linf_before=probe_linf_before,
            probe_linf_after=float(best_linf.amax().item()),
            probe_l2_before=probe_l2_before,
            probe_l2_after=float(best_l2.amax().item()),
            probe_jump_linf=float(best_jump_linf.amax().item()),
            probe_jump_l2=float(best_jump_l2.amax().item()),
            backtrack_iters=iters,
            reason=reason,
        )


def make_surrogate_generator_optimizer(
    params: Iterable[torch.nn.Parameter] | nn.Module,
    *,
    lr: float | None = None,
    betas: tuple[float, float] | None = None,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    config: TrustRegionConfig | None = None,
) -> torch.optim.Adam:
    """Create an Adam optimizer with zero-norm surrogate-safe defaults.

    Uses ``lr = 1.75e-4`` (recommended band ``1.5e-4 .. 2.0e-4``) and
    ``betas = (0.5, 0.99)`` by default. Using ``beta1 = 0.5`` rather than
    ``0.0`` prevents memoryless sign-like compounding across normless layers
    during multi-step inner surrogate ascent.
    """
    cfg = config if config is not None else TrustRegionConfig()
    eff_lr = cfg.recommended_lr if lr is None else _check_finite_float(
        "lr", lr, min_value=0.0, strict_min=True
    )
    if betas is None:
        eff_betas = cfg.recommended_betas
    else:
        if not isinstance(betas, tuple) or len(betas) != 2:
            raise ValueError(f"betas must be a 2-tuple of floats, got {betas!r}")
        eff_betas = (
            _check_finite_float("betas[0]", betas[0], min_value=0.0, max_value=1.0, strict_max=True),
            _check_finite_float("betas[1]", betas[1], min_value=0.0, max_value=1.0, strict_max=True),
        )
    eff_eps = _check_finite_float("eps", eps, min_value=0.0, strict_min=True)
    eff_wd = _check_finite_float("weight_decay", weight_decay, min_value=0.0)
    param_iter = params.parameters() if isinstance(params, nn.Module) else params
    return torch.optim.Adam(
        param_iter,
        lr=eff_lr,
        betas=eff_betas,
        eps=eff_eps,
        weight_decay=eff_wd,
    )


class TrustRegionGeneratorStep:
    """Composable trust-region controller for low-data inner-loop surrogate ascent.

    Unifies :class:`TrustRegionConfig`, :class:`ReplayConfidenceSchedule`,
    :class:`SoftTrustRegionLoss`, :func:`project_trust_region_eval`, and
    :func:`step_norm_gated_update` in an optimizer-agnostic interface.
    """

    def __init__(
        self,
        config: TrustRegionConfig | None = None,
        schedule: ReplayConfidenceSchedule | None = None,
    ) -> None:
        self.config = config if config is not None else TrustRegionConfig()
        self.schedule = schedule if schedule is not None else ReplayConfidenceSchedule()
        self.loss_module = SoftTrustRegionLoss(self.config)

    def replay_confidence(self, replay_size: int) -> float:
        """Return replay-size-scaled surrogate confidence."""
        return self.schedule.confidence(replay_size)

    def inner_grad_steps(self, replay_size: int, *, oscillation_flips: int = 0) -> int:
        """Return replay- and oscillation-scaled inner gradient step count."""
        return self.schedule.inner_steps(replay_size, oscillation_flips=oscillation_flips)

    def compute_loss(
        self,
        theta_pred: torch.Tensor,
        theta_anchor: torch.Tensor,
        *,
        z: torch.Tensor | None = None,
        tunable_mask: torch.Tensor | None = None,
        max_step_linf: float | torch.Tensor | None = None,
        max_step_l2: float | torch.Tensor | None = None,
        max_global_linf: float | torch.Tensor | None = None,
        surrogate_loss: torch.Tensor | None = None,
        surrogate_conf: float | torch.Tensor | None = None,
        replay_size: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Evaluate the soft trust-region loss, optionally deriving confidence from ``replay_size``."""
        if surrogate_conf is None:
            eff_conf: float | torch.Tensor = (
                self.replay_confidence(replay_size) if replay_size is not None else 1.0
            )
        else:
            eff_conf = surrogate_conf
        return self.loss_module(
            theta_pred,
            theta_anchor,
            z=z,
            tunable_mask=tunable_mask,
            max_step_linf=max_step_linf,
            max_step_l2=max_step_l2,
            max_global_linf=max_global_linf,
            surrogate_loss=surrogate_loss,
            surrogate_conf=eff_conf,
        )

    @torch.no_grad()
    def project_eval(
        self,
        theta_raw: torch.Tensor,
        theta_anchor: torch.Tensor,
        *,
        tunable_mask: torch.Tensor | None = None,
        max_step_linf: float | torch.Tensor | None = None,
        max_step_l2: float | torch.Tensor | None = None,
        max_global_linf: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply hard no-grad trust-region projection at evaluation/proposal boundaries."""
        linf = self.config.max_step_linf if max_step_linf is None else max_step_linf
        l2 = self.config.max_step_l2 if max_step_l2 is None else max_step_l2
        box = self.config.max_global_linf if max_global_linf is None else max_global_linf
        return project_trust_region_eval(
            theta_raw,
            theta_anchor,
            tunable_mask=tunable_mask,
            max_step_linf=linf,
            max_step_l2=l2,
            max_global_linf=box,
            eps=self.config.eps,
        )

    def make_optimizer(
        self,
        params: Iterable[torch.nn.Parameter] | nn.Module,
        *,
        lr: float | None = None,
        betas: tuple[float, float] | None = None,
        eps: float | None = None,
        weight_decay: float = 0.0,
    ) -> torch.optim.Adam:
        """Construct an Adam optimizer using this controller's recommended defaults."""
        return make_surrogate_generator_optimizer(
            params,
            lr=lr,
            betas=betas,
            eps=self.config.eps if eps is None else eps,
            weight_decay=weight_decay,
            config=self.config,
        )

    def step(
        self,
        params: Iterable[torch.nn.Parameter] | nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        loss: torch.Tensor | None = None,
        backward: bool = True,
        zero_grad_before_backward: bool = True,
        generator: nn.Module | None = None,
        z_probe: torch.Tensor | None = None,
        probe_fn: Callable[[], torch.Tensor] | None = None,
        theta_anchor: torch.Tensor | None = None,
        tunable_mask: torch.Tensor | None = None,
        max_step_linf: float | torch.Tensor | None = None,
        max_step_l2: float | torch.Tensor | None = None,
        grad_clip_norm: float | None = None,
        step_gate_mult: float | None = None,
        max_param_step_norm: float | None = None,
        max_backtrack_iters: int = 12,
    ) -> TrustRegionStepStats:
        """Run a trust-region step-norm & probe-gated optimizer update."""
        return step_norm_gated_update(
            params,
            optimizer,
            loss=loss,
            backward=backward,
            zero_grad_before_backward=zero_grad_before_backward,
            generator=generator,
            z_probe=z_probe,
            probe_fn=probe_fn,
            theta_anchor=theta_anchor,
            tunable_mask=tunable_mask,
            max_step_linf=max_step_linf,
            max_step_l2=max_step_l2,
            grad_clip_norm=grad_clip_norm,
            step_gate_mult=step_gate_mult,
            max_param_step_norm=max_param_step_norm,
            max_backtrack_iters=max_backtrack_iters,
            config=self.config,
        )
