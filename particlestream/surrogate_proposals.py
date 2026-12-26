"""Dual-anchor multi-scale particle shells, oscillation damping, collapse guard, and epistemic shrinkage.

Domain-agnostic Primitive 3 for sample-efficient high-dimensional surrogate
optimization with pure zero-norm generators:

* **Cross-target oscillation damping** (:func:`count_cross_target_flips`,
  :func:`compute_stagnation_radius_scale`, :class:`CrossTargetOscillationDamper`):
  detects ping-pong oscillations across a target band (ignoring the interior
  deadband) and damps the trust-region radius into ``[0.65, 0.85]`` whenever
  oscillation flips occur or the best score enters the high-elite regime, while
  reserving stagnation expansion (``1.0 -> 1.35 -> 1.75 -> 2.05``) strictly for
  calm low-score stagnation.
* **Replay-density & epistemic-uncertainty trust shrinkage**
  (:func:`compute_epistemic_shrinkage`, :class:`ReplayDensityTrustShrinker`):
  smooth, zero-parameter, zero-norm, zero-softmax radius modulator combining
  masked local k-NN replay support distance (via smooth ``sqrt(sq + eps)``)
  with optional epistemic standard deviation and surrogate optimism gap into
  ``[min_scale, 1.0]``. Achieves ``< 1e-10`` FP64 ``fwAD`` vs ``revAD`` JVP
  exactness and sets ``_fwad_path_is_attn_free = True``.
* **Dual-anchor fine-zoom shell scheduler** (:class:`DualAnchorShellConfig`,
  :class:`ShellSchedule`, :class:`ProposalBatch`, :class:`DualAnchorShellScheduler`):
  checkpointable controller with explicit :class:`torch.Generator` RNG
  isolation, fine-zoom asymmetry (fine shells anchored on ``best_anchor`` never
  expand above ``base_step_linf``), outer exploration shells anchored on a
  collapse-guarded ``search_anchor``, stratified noise pool construction with an
  exact zero-noise surgical slot in shell 0, independent per-shell ranking and
  selection, round-0 baseline pinning, and bit-exact zeroing of frozen dims.

All components obey the strict ParticleStream architectural invariants:
zero normalization layers/ops, zero softmax ops, zero SwiGLU, zero
``nn.Sigmoid``/``nn.Tanh`` modules, zero ``eigh``/``svd``, and zero auxiliary
reconstruction losses.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

__all__ = [
    "BestAnchorState",
    "CrossTargetOscillationDamper",
    "DualAnchorShellConfig",
    "DualAnchorShellScheduler",
    "ProposalBatch",
    "ReplayDensityTrustShrinker",
    "SearchAnchorState",
    "ShellSchedule",
    "compute_epistemic_shrinkage",
    "compute_stagnation_radius_scale",
    "count_cross_target_flips",
    "num_fine_shells",
    "shell_multipliers",
]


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
    allow_neg_inf: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    out = float(value)
    if math.isnan(out) or (math.isinf(out) and not (allow_neg_inf and out < 0.0)):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and (out <= min_value if min_strict else out < min_value):
        op = ">" if min_strict else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {value!r}")
    if max_value is not None and (out >= max_value if max_strict else out > max_value):
        op = "<" if max_strict else "<="
        raise ValueError(f"{name} must be {op} {max_value}, got {value!r}")
    return out


def _validate_floating_tensor(name: str, tensor: Any, *, min_ndim: int = 1) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor, got dtype={tensor.dtype}")
    if tensor.ndim < min_ndim:
        raise ValueError(
            f"{name} must have at least {min_ndim} dimensions, got shape={tuple(tensor.shape)}"
        )
    return tensor


def _prepare_bool_mask(
    tunable_mask: torch.Tensor | None,
    dim: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    if tunable_mask is None:
        return torch.ones((dim,), device=device, dtype=torch.bool)
    if not isinstance(tunable_mask, torch.Tensor):
        raise TypeError(
            f"tunable_mask must be a torch.Tensor or None, got {type(tunable_mask).__name__}"
        )
    if tunable_mask.ndim != 1 or tunable_mask.shape[0] != dim:
        raise ValueError(
            f"tunable_mask must have shape ({dim},), got {tuple(tunable_mask.shape)}"
        )
    return tunable_mask.detach().to(device=device, dtype=torch.bool).clone()


def _default_trust_region_l2(
    n_tunable: int,
    max_step_linf: float = 0.16,
    *,
    min_l2: float = 0.85,
    max_l2: float = 2.25,
    coeff: float = 0.42,
) -> float:
    n_tun = _check_int("n_tunable", n_tunable, minimum=0)
    step_linf = _check_float("max_step_linf", max_step_linf, min_value=0.0)
    lo = _check_float("min_l2", min_l2, min_value=0.0, min_strict=True)
    hi = _check_float("max_l2", max_l2, min_value=lo)
    c = _check_float("coeff", coeff, min_value=0.0)
    return min(hi, max(lo, c * step_linf * math.sqrt(float(n_tun))))


def _broadcast_bound_tensor(
    bound: float | torch.Tensor | None,
    ref: torch.Tensor,
    *,
    name: str,
) -> float | torch.Tensor | None:
    if bound is None:
        return None
    if isinstance(bound, torch.Tensor):
        b = bound.to(device=ref.device, dtype=ref.dtype)
        if b.ndim == ref.ndim - 1 and b.ndim > 0:
            b = b.unsqueeze(-1)
        try:
            torch.broadcast_shapes(tuple(b.shape), tuple(ref.shape))
        except RuntimeError as exc:
            raise ValueError(
                f"{name} with shape {tuple(bound.shape)} is not broadcastable to {tuple(ref.shape)}"
            ) from exc
        return b
    return _check_float(name, bound)


@torch.no_grad()
def _project_trust_region_eval(
    theta_raw: torch.Tensor,
    theta_anchor: torch.Tensor,
    *,
    tunable_mask: torch.Tensor | None = None,
    max_step_linf: float | torch.Tensor | None = 0.16,
    max_step_l2: float | torch.Tensor | None = None,
    max_global_linf: float | torch.Tensor | None = 0.85,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Eval/proposal-boundary hard trust-region projection (never used inside ``G.forward``).

    Matches Primitive 1's ``project_trust_region_eval`` signature for clean
    post-merge deduplication. Supports ``[K]`` or ``[B, K]`` (and arbitrary
    ``[..., K]``) tensors, scalar or batched ``[B]``/``[B, 1]`` bounds,
    disabled caps (``None`` or ``<= 0``), and guarantees bit-exact ``0.0`` on
    frozen dimensions.
    """
    raw = _validate_floating_tensor("theta_raw", theta_raw, min_ndim=1)
    anchor = _validate_floating_tensor("theta_anchor", theta_anchor, min_ndim=1).to(
        device=raw.device, dtype=raw.dtype
    )
    eps_val = _check_float("eps", eps, min_value=0.0, min_strict=True)
    dim = raw.shape[-1]

    if anchor.shape[-1] != dim:
        raise ValueError(
            f"theta_anchor last dim ({anchor.shape[-1]}) must match theta_raw last dim ({dim})"
        )
    try:
        anchor_b = torch.broadcast_to(anchor, raw.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"theta_anchor shape {tuple(anchor.shape)} is not broadcastable to {tuple(raw.shape)}"
        ) from exc

    if tunable_mask is None:
        mask = torch.ones((dim,), device=raw.device, dtype=torch.bool)
    else:
        if not isinstance(tunable_mask, torch.Tensor):
            raise TypeError(
                f"tunable_mask must be a torch.Tensor or None, got {type(tunable_mask).__name__}"
            )
        mask = tunable_mask.to(device=raw.device, dtype=torch.bool)
        if mask.shape[-1] != dim:
            raise ValueError(
                f"tunable_mask last dim ({mask.shape[-1]}) must match theta_raw last dim ({dim})"
            )
    mask_b = torch.broadcast_to(mask, raw.shape)
    zeros = torch.zeros_like(raw)

    delta = torch.where(mask_b, raw - anchor_b, zeros)

    linf_b = _broadcast_bound_tensor(max_step_linf, delta, name="max_step_linf")
    if isinstance(linf_b, torch.Tensor):
        pos_linf = linf_b.clamp_min(0.0)
        clamped = torch.maximum(torch.minimum(delta, pos_linf), -pos_linf)
        delta = torch.where(linf_b > 0.0, clamped, delta)
    elif linf_b is not None and linf_b > 0.0:
        delta = delta.clamp(-linf_b, linf_b)

    l2_b = _broadcast_bound_tensor(max_step_l2, delta, name="max_step_l2")
    if l2_b is not None:
        row_norm = delta.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(eps_val)
        if isinstance(l2_b, torch.Tensor):
            scale = torch.where(
                l2_b > 0.0,
                (l2_b / row_norm).clamp_max(1.0),
                torch.ones_like(row_norm),
            )
            delta = delta * scale
        elif l2_b > 0.0:
            scale = (l2_b / row_norm).clamp_max(1.0)
            delta = delta * scale

    out = anchor_b + delta

    glob_b = _broadcast_bound_tensor(max_global_linf, out, name="max_global_linf")
    if isinstance(glob_b, torch.Tensor):
        pos_glob = glob_b.clamp_min(0.0)
        clamped_out = torch.maximum(torch.minimum(out, pos_glob), -pos_glob)
        out = torch.where(glob_b > 0.0, clamped_out, out)
    elif glob_b is not None and glob_b > 0.0:
        out = out.clamp(-glob_b, glob_b)

    return torch.where(mask_b, out, zeros)


@dataclass(frozen=True)
class DualAnchorShellConfig:
    """Configuration for :class:`DualAnchorShellScheduler` with reference defaults."""

    base_step_linf: float = 0.16
    cap_step_linf: float = 0.30
    base_step_l2: float | None = None
    cap_step_l2: float | None = 3.1
    max_global_linf: float | None = 0.85
    target_signal: float = 0.50
    oscillation_deadband: float = 0.15
    oscillation_window: int = 6
    high_elite_score: float = 0.65
    in_band_tol: float = 0.10
    collapse_band_tol: float = 0.25
    candidates_per_shell: int = 8
    base_noise_std: float = 0.06
    min_noise_std: float = 0.015
    noise_anneal_rate: float = 0.03
    distance_penalty: float = 0.15
    uncertainty_penalty: float = 0.0
    pin_round0_baseline: bool = True
    min_epistemic_scale: float = 0.35
    eps: float = 1e-8

    def __post_init__(self) -> None:
        _check_float("base_step_linf", self.base_step_linf, min_value=0.0, min_strict=True)
        _check_float("cap_step_linf", self.cap_step_linf, min_value=0.0, min_strict=True)
        if self.base_step_l2 is not None:
            _check_float("base_step_l2", self.base_step_l2, min_value=0.0, min_strict=True)
        if self.cap_step_l2 is not None:
            _check_float("cap_step_l2", self.cap_step_l2, min_value=0.0, min_strict=True)
        if self.max_global_linf is not None:
            _check_float("max_global_linf", self.max_global_linf, min_value=0.0)
        _check_float("target_signal", self.target_signal)
        _check_float("oscillation_deadband", self.oscillation_deadband, min_value=0.0)
        _check_int("oscillation_window", self.oscillation_window, minimum=1)
        _check_float("high_elite_score", self.high_elite_score)
        _check_float("in_band_tol", self.in_band_tol, min_value=0.0)
        _check_float("collapse_band_tol", self.collapse_band_tol, min_value=0.0)
        _check_int("candidates_per_shell", self.candidates_per_shell, minimum=1)
        _check_float("base_noise_std", self.base_noise_std, min_value=0.0)
        _check_float("min_noise_std", self.min_noise_std, min_value=0.0)
        _check_float("noise_anneal_rate", self.noise_anneal_rate, min_value=0.0)
        _check_float("distance_penalty", self.distance_penalty, min_value=0.0)
        _check_float("uncertainty_penalty", self.uncertainty_penalty, min_value=0.0)
        if not isinstance(self.pin_round0_baseline, bool):
            raise ValueError(
                f"pin_round0_baseline must be a bool, got {self.pin_round0_baseline!r}"
            )
        _check_float(
            "min_epistemic_scale",
            self.min_epistemic_scale,
            min_value=0.0,
            min_strict=True,
            max_value=1.0,
        )
        _check_float("eps", self.eps, min_value=0.0, min_strict=True)


@dataclass(frozen=True)
class BestAnchorState:
    """Tracked best-scoring anchor state."""

    theta: torch.Tensor
    score: float
    signal: float | None = None


@dataclass(frozen=True)
class SearchAnchorState:
    """Tracked collapse-guarded search anchor state."""

    theta: torch.Tensor
    utility: float
    signal: float | None = None


@dataclass(frozen=True)
class ShellSchedule:
    """Per-shell anchors, radii, and damping telemetry emitted for one proposal round."""

    num_proposals: int
    num_fine_shells: int
    shell_multipliers: tuple[float, ...]
    anchors: torch.Tensor
    shell_linf_bounds: torch.Tensor
    shell_l2_bounds: torch.Tensor
    ref_linf_bounds: torch.Tensor
    ref_l2_bounds: torch.Tensor
    is_fine_shell: tuple[bool, ...]
    stagnation_scale: float
    epistemic_scales: torch.Tensor
    effective_linf: float
    effective_l2: float
    zoom_linf: float
    zoom_l2: float
    base_noise_std: float
    oscillation_flips: int
    round_idx: int


@dataclass(frozen=True)
class ProposalBatch:
    """Stratified candidate pool ready for surrogate scoring and per-shell selection."""

    candidates: torch.Tensor
    shell_ids: torch.Tensor
    slot_ids: torch.Tensor
    anchors: torch.Tensor
    linf_bounds: torch.Tensor
    l2_bounds: torch.Tensor
    noise_scales: torch.Tensor
    schedule: ShellSchedule
    num_proposals: int
    candidates_per_shell: int


def count_cross_target_flips(
    signals: Sequence[float] | torch.Tensor,
    *,
    target: float = 0.50,
    deadband: float = 0.15,
    window: int = 6,
) -> int:
    """Count cross-target sign flips over the trailing ``window`` signals.

    Maps each finite signal ``s`` in ``signals[-window:]`` to ``-1`` if
    ``s < target - deadband``, ``+1`` if ``s > target + deadband``, and ignores
    signals inside the neutral deadband ``[target - deadband, target + deadband]``.
    Counts transitions between consecutive non-neutral sides.
    """
    tgt = _check_float("target", target)
    db = _check_float("deadband", deadband, min_value=0.0)
    win = _check_int("window", window, minimum=1)

    if isinstance(signals, torch.Tensor):
        if signals.ndim > 1:
            raise ValueError(
                f"signals tensor must be 1D (or 0D), got shape={tuple(signals.shape)}"
            )
        seq = signals.detach().reshape(-1).tolist()
    else:
        seq = list(signals)

    recent = seq[-win:]
    low = tgt - db
    high = tgt + db
    flips = 0
    prev_side = 0
    for item in recent:
        val = float(item)
        if not math.isfinite(val):
            continue
        if val < low:
            side = -1
        elif val > high:
            side = 1
        else:
            continue
        if prev_side != 0 and side != prev_side:
            flips += 1
        prev_side = side
    return flips


def compute_stagnation_radius_scale(
    stagnation_rounds: int,
    *,
    oscillation_flips: int = 0,
    best_score: float = 0.0,
    high_elite_score: float = 0.65,
) -> float:
    """Compute adaptive trust-region radius multiplier under damping vs stagnation.

    * **Damping regime** (``oscillation_flips >= 1`` or
      ``best_score >= high_elite_score``):
      - Flip damping: ``0.65`` (``flips >= 2``), ``0.80`` (``flips == 1, s < 2``),
        ``0.72`` (``flips == 1, s >= 2``).
      - High-elite damping: ``0.85`` (``s <= 1``), ``0.75`` (``s == 2``),
        ``0.65`` (``s >= 3``).
      - Returns ``min(active_scales)`` in ``[0.65, 0.85]``.
    * **Calm low-score stagnation expansion** (``flips == 0`` and
      ``best_score < high_elite_score``):
      - ``s < 2 -> 1.0``, ``s == 2 -> 1.35``, ``s == 3 -> 1.75``,
        ``s >= 4 -> min(2.05, 1.75 + 0.15 * (s - 3))``.
    """
    stag = _check_int("stagnation_rounds", stagnation_rounds, minimum=0)
    flips = _check_int("oscillation_flips", oscillation_flips, minimum=0)
    best = _check_float("best_score", best_score, allow_neg_inf=True)
    hi_elite = _check_float("high_elite_score", high_elite_score)

    active_scales: list[float] = []
    if flips >= 2:
        active_scales.append(0.65)
    elif flips == 1:
        active_scales.append(0.80 if stag < 2 else 0.72)

    if best >= hi_elite:
        if stag <= 1:
            active_scales.append(0.85)
        elif stag == 2:
            active_scales.append(0.75)
        else:
            active_scales.append(0.65)

    if active_scales:
        return min(active_scales)

    if stag < 2:
        return 1.0
    if stag == 2:
        return 1.35
    if stag == 3:
        return 1.75
    return min(2.05, 1.75 + 0.15 * float(stag - 3))


class CrossTargetOscillationDamper:
    """Stateful cross-target oscillation detector and stagnation radius damper."""

    def __init__(
        self,
        *,
        target_signal: float = 0.50,
        deadband: float = 0.15,
        window: int = 6,
        high_elite_score: float = 0.65,
    ) -> None:
        self.target_signal = _check_float("target_signal", target_signal)
        self.deadband = _check_float("deadband", deadband, min_value=0.0)
        self.window = _check_int("window", window, minimum=1)
        self.high_elite_score = _check_float("high_elite_score", high_elite_score)
        self.recent_signals: list[float] = []
        self.stagnation_rounds: int = 0
        self.best_score: float = float("-inf")

    @property
    def oscillation_flips(self) -> int:
        return count_cross_target_flips(
            self.recent_signals,
            target=self.target_signal,
            deadband=self.deadband,
            window=self.window,
        )

    def radius_scale(self) -> float:
        return compute_stagnation_radius_scale(
            self.stagnation_rounds,
            oscillation_flips=self.oscillation_flips,
            best_score=self.best_score,
            high_elite_score=self.high_elite_score,
        )

    def observe(
        self,
        signal: float | None,
        score: float | None = None,
        improved: bool | None = None,
    ) -> float:
        """Record one round outcome and return the updated radius scale."""
        if signal is not None:
            sig_val = float(signal)
            if math.isfinite(sig_val):
                self.recent_signals.append(sig_val)
                if len(self.recent_signals) > self.window:
                    self.recent_signals = self.recent_signals[-self.window :]

        score_val: float | None = None
        if score is not None:
            s_float = float(score)
            if math.isfinite(s_float):
                score_val = s_float

        if improved is None:
            did_improve = score_val is not None and score_val > self.best_score
        else:
            did_improve = bool(improved)

        if score_val is not None and score_val > self.best_score:
            self.best_score = score_val

        if did_improve:
            self.stagnation_rounds = 0
        else:
            self.stagnation_rounds += 1

        return self.radius_scale()

    def reset(self) -> None:
        self.recent_signals.clear()
        self.stagnation_rounds = 0
        self.best_score = float("-inf")

    def state_dict(self) -> dict[str, Any]:
        return {
            "target_signal": self.target_signal,
            "deadband": self.deadband,
            "window": self.window,
            "high_elite_score": self.high_elite_score,
            "recent_signals": list(self.recent_signals),
            "stagnation_rounds": int(self.stagnation_rounds),
            "best_score": float(self.best_score),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "target_signal" in state:
            self.target_signal = _check_float("target_signal", state["target_signal"])
        if "deadband" in state:
            self.deadband = _check_float("deadband", state["deadband"], min_value=0.0)
        if "window" in state:
            self.window = _check_int("window", state["window"], minimum=1)
        if "high_elite_score" in state:
            self.high_elite_score = _check_float("high_elite_score", state["high_elite_score"])
        raw_signals = state.get("recent_signals", [])
        self.recent_signals = [float(x) for x in raw_signals if math.isfinite(float(x))][
            -self.window :
        ]
        self.stagnation_rounds = _check_int(
            "stagnation_rounds", int(state.get("stagnation_rounds", 0)), minimum=0
        )
        self.best_score = _check_float(
            "best_score",
            float(state.get("best_score", float("-inf"))),
            allow_neg_inf=True,
        )


def _broadcast_batch_signal(
    value: float | torch.Tensor,
    batch_shape: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = value.to(device=device, dtype=dtype)
        if t.ndim == len(batch_shape) + 1 and t.shape[-1] == 1:
            t = t.squeeze(-1)
        elif len(batch_shape) == 0 and t.ndim == 1 and t.shape[0] == 1:
            t = t.squeeze(0)
        try:
            return torch.broadcast_to(t, batch_shape)
        except RuntimeError as exc:
            raise ValueError(
                f"{name} shape {tuple(value.shape)} is not broadcastable to batch shape {batch_shape}"
            ) from exc
    scalar = _check_float(name, value)
    return torch.full(batch_shape, scalar, device=device, dtype=dtype)


def compute_epistemic_shrinkage(
    query_theta: torch.Tensor,
    replay_thetas: torch.Tensor | None = None,
    *,
    tunable_mask: torch.Tensor | None = None,
    ref_radius: float | torch.Tensor = 1.0,
    k_neighbors: int = 4,
    epistemic_std: float | torch.Tensor | None = None,
    optimism_gap: float | torch.Tensor | None = None,
    density_weight: float = 1.0,
    uncertainty_weight: float = 1.0,
    optimism_weight: float = 1.0,
    min_scale: float = 0.35,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Smooth replay-density and epistemic-uncertainty trust-region shrinkage in ``[min_scale, 1.0]``.

    Uses masked squared Euclidean distances and smooth ``sqrt(sq_d + eps) - sqrt(eps)``
    (zero ``softmax``, zero normalization layers/ops, finite smooth derivatives at
    exact overlap ``q == r``) to compute local k-NN support distance against
    ``replay_thetas``, combined multiplicatively with the smooth epistemic/optimism
    factor:

    .. math::
        \\rho_{\\text{dens}} = \\frac{1}{1 + w_d \\, \\bar{d}_k / R}, \\qquad
        \\rho_{\\text{epi}} = \\frac{1}{1 + w_u \\max(\\sigma_e, 0) + w_o \\operatorname{ReLU}(g_{\\text{opt}})},

    .. math::
        s = s_{\\min} + (1 - s_{\\min}) \\, \\rho_{\\text{dens}} \\, \\rho_{\\text{epi}} \\in [s_{\\min}, 1].

    Differentiable with respect to ``query_theta``, ``replay_thetas``,
    ``epistemic_std``, and ``optimism_gap`` with ``< 1e-10`` FP64 ``fwAD`` vs
    ``revAD`` JVP exactness.
    """
    q = _validate_floating_tensor("query_theta", query_theta, min_ndim=1)
    k_val = _check_int("k_neighbors", k_neighbors, minimum=1)
    w_dens = _check_float("density_weight", density_weight, min_value=0.0)
    w_unc = _check_float("uncertainty_weight", uncertainty_weight, min_value=0.0)
    w_opt = _check_float("optimism_weight", optimism_weight, min_value=0.0)
    s_min = _check_float("min_scale", min_scale, min_value=0.0, min_strict=True, max_value=1.0)
    eps_val = _check_float("eps", eps, min_value=0.0, min_strict=True)

    work_dtype = q.dtype
    for extra in (replay_thetas, ref_radius, epistemic_std, optimism_gap):
        if isinstance(extra, torch.Tensor) and extra.is_floating_point():
            work_dtype = torch.promote_types(work_dtype, extra.dtype)

    q_w = q if q.dtype == work_dtype else q.to(dtype=work_dtype)
    batch_shape = tuple(q_w.shape[:-1])
    dim = q_w.shape[-1]

    if replay_thetas is not None:
        r = _validate_floating_tensor("replay_thetas", replay_thetas, min_ndim=2)
        if r.ndim != 2 or r.shape[-1] != dim:
            raise ValueError(
                f"replay_thetas must have shape [N, {dim}], got {tuple(r.shape)}"
            )
        r_w = r.to(device=q_w.device, dtype=work_dtype)
    else:
        r_w = None

    if r_w is not None and r_w.shape[0] > 0 and w_dens > 0.0:
        diff = q_w.unsqueeze(-2) - r_w
        if tunable_mask is not None:
            mask = _prepare_bool_mask(tunable_mask, dim, device=q_w.device)
            diff = diff * mask.to(dtype=work_dtype)
        sq_d = diff.square().sum(dim=-1)
        eps_t = torch.as_tensor(eps_val, device=q_w.device, dtype=work_dtype)
        smooth_d = (sq_d + eps_t).sqrt() - eps_t.sqrt()
        k_eff = min(k_val, r_w.shape[0])
        knn_dist = torch.topk(smooth_d, k=k_eff, dim=-1, largest=False).values.mean(dim=-1)

        if isinstance(ref_radius, torch.Tensor):
            ref_r = _broadcast_batch_signal(
                ref_radius,
                batch_shape,
                device=q_w.device,
                dtype=work_dtype,
                name="ref_radius",
            ).clamp_min(eps_val)
        else:
            ref_r_val = _check_float("ref_radius", ref_radius, min_value=0.0, min_strict=True)
            ref_r = max(ref_r_val, eps_val)
        density_factor = 1.0 / (1.0 + w_dens * (knn_dist / ref_r))
    else:
        density_factor = torch.ones(batch_shape, device=q_w.device, dtype=work_dtype)

    epi_penalty = torch.zeros(batch_shape, device=q_w.device, dtype=work_dtype)
    if epistemic_std is not None and w_unc > 0.0:
        std_t = _broadcast_batch_signal(
            epistemic_std,
            batch_shape,
            device=q_w.device,
            dtype=work_dtype,
            name="epistemic_std",
        )
        epi_penalty = epi_penalty + w_unc * std_t.clamp_min(0.0)
    if optimism_gap is not None and w_opt > 0.0:
        opt_t = _broadcast_batch_signal(
            optimism_gap,
            batch_shape,
            device=q_w.device,
            dtype=work_dtype,
            name="optimism_gap",
        )
        epi_penalty = epi_penalty + w_opt * F.relu(opt_t)

    epistemic_factor = 1.0 / (1.0 + epi_penalty)
    raw_factor = density_factor * epistemic_factor
    return s_min + (1.0 - s_min) * raw_factor


class ReplayDensityTrustShrinker(nn.Module):
    """Zero-parameter, zero-norm, ``fwAD``-exact replay-density & epistemic trust shrinker."""

    _fwad_path_is_attn_free: bool = True

    def __init__(
        self,
        *,
        tunable_mask: torch.Tensor | None = None,
        ref_radius: float = 1.0,
        k_neighbors: int = 4,
        density_weight: float = 1.0,
        uncertainty_weight: float = 1.0,
        optimism_weight: float = 1.0,
        min_scale: float = 0.35,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.ref_radius = _check_float("ref_radius", ref_radius, min_value=0.0, min_strict=True)
        self.k_neighbors = _check_int("k_neighbors", k_neighbors, minimum=1)
        self.density_weight = _check_float("density_weight", density_weight, min_value=0.0)
        self.uncertainty_weight = _check_float(
            "uncertainty_weight", uncertainty_weight, min_value=0.0
        )
        self.optimism_weight = _check_float("optimism_weight", optimism_weight, min_value=0.0)
        self.min_scale = _check_float(
            "min_scale", min_scale, min_value=0.0, min_strict=True, max_value=1.0
        )
        self.eps = _check_float("eps", eps, min_value=0.0, min_strict=True)

        if tunable_mask is not None:
            if not isinstance(tunable_mask, torch.Tensor) or tunable_mask.ndim != 1:
                raise ValueError("tunable_mask must be a 1D torch.Tensor or None")
            self.register_buffer(
                "tunable_mask", tunable_mask.detach().to(dtype=torch.bool).clone()
            )
        else:
            self.register_buffer("tunable_mask", None)

    def forward(
        self,
        query_theta: torch.Tensor,
        replay_thetas: torch.Tensor | None = None,
        *,
        tunable_mask: torch.Tensor | None = None,
        ref_radius: float | torch.Tensor | None = None,
        epistemic_std: float | torch.Tensor | None = None,
        optimism_gap: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask = self.tunable_mask if tunable_mask is None else tunable_mask
        radius = self.ref_radius if ref_radius is None else ref_radius
        return compute_epistemic_shrinkage(
            query_theta,
            replay_thetas,
            tunable_mask=mask,
            ref_radius=radius,
            k_neighbors=self.k_neighbors,
            epistemic_std=epistemic_std,
            optimism_gap=optimism_gap,
            density_weight=self.density_weight,
            uncertainty_weight=self.uncertainty_weight,
            optimism_weight=self.optimism_weight,
            min_scale=self.min_scale,
            eps=self.eps,
        )


def num_fine_shells(num_proposals: int) -> int:
    """Return number of leading fine-zoom shells anchored on ``best_anchor``."""
    m = _check_int("num_proposals", num_proposals, minimum=1)
    if m <= 1:
        return 0
    if m <= 3:
        return 1
    return 2


def shell_multipliers(num_proposals: int) -> tuple[float, ...]:
    """Return reference multi-scale radius multipliers for ``num_proposals`` shells.

    * ``M = 1``: ``(1.0,)``
    * ``M = 2``: ``(0.30, 1.00)``
    * ``M = 3``: ``(0.28, 0.85, 1.25)``
    * ``M = 4``: ``(0.18, 0.42, 0.85, 1.25)``
    * ``M >= 5``: ``(0.18, 0.42, *linspace(0.85, 1.25, M - 2))``
    """
    m = _check_int("num_proposals", num_proposals, minimum=1)
    if m == 1:
        return (1.0,)
    if m == 2:
        return (0.30, 1.00)
    if m == 3:
        return (0.28, 0.85, 1.25)
    if m == 4:
        return (0.18, 0.42, 0.85, 1.25)
    n_outer = m - 2
    outer = tuple(0.85 + (1.25 - 0.85) * float(i) / float(n_outer - 1) for i in range(n_outer))
    return (0.18, 0.42) + outer


def _slot_noise_scales(
    num_proposals: int,
    n_fine: int,
    per_shell: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for m in range(num_proposals):
        if m == 0:
            lo, hi = 0.0, 0.90
        elif m < n_fine:
            lo, hi = 0.25, 1.00
        elif m == num_proposals - 1:
            lo, hi = 0.90, 1.30
        else:
            lo, hi = 0.45, 1.15
        if per_shell == 1:
            chunks.append(torch.tensor([lo], device=device, dtype=dtype))
        else:
            chunks.append(torch.linspace(lo, hi, steps=per_shell, device=device, dtype=dtype))
    return torch.cat(chunks, dim=0)


class DualAnchorShellScheduler:
    """Checkpointable dual-anchor fine-zoom particle shell controller.

    Maintains a best-scoring anchor (``best_anchor``) for leading fine-zoom
    shells and a collapse-guarded exploration anchor (``search_anchor``) for
    outer shells, modulated by cross-target oscillation damping, high-elite
    shrinkage, and optional :class:`ReplayDensityTrustShrinker`.
    """

    def __init__(
        self,
        dim: int,
        *,
        tunable_mask: torch.Tensor | None = None,
        config: DualAnchorShellConfig | None = None,
        shrinker: ReplayDensityTrustShrinker | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.dim = _check_int("dim", dim, minimum=1)
        self.config = config if config is not None else DualAnchorShellConfig()
        if not dtype.is_floating_point:
            raise ValueError(f"dtype must be a floating-point dtype, got {dtype}")
        if device is None:
            resolved_device = (
                tunable_mask.device if isinstance(tunable_mask, torch.Tensor) else torch.device("cpu")
            )
        else:
            resolved_device = torch.device(device)
        self.device = resolved_device
        self.dtype = dtype
        self.tunable_mask = _prepare_bool_mask(tunable_mask, self.dim, device=self.device)
        self.shrinker = (
            shrinker
            if shrinker is not None
            else ReplayDensityTrustShrinker(
                tunable_mask=self.tunable_mask,
                ref_radius=self.base_step_l2,
                min_scale=self.config.min_epistemic_scale,
                eps=self.config.eps,
            ).to(device=self.device)
        )

        self.best_anchor = BestAnchorState(
            theta=torch.zeros((self.dim,), device=self.device, dtype=self.dtype),
            score=float("-inf"),
            signal=None,
        )
        self.search_anchor: SearchAnchorState | None = None
        self.stagnation_rounds: int = 0
        self.recent_signals: list[float] = []
        self.has_in_band_elite: bool = False
        self.round_idx: int = 0

    @property
    def n_tunable(self) -> int:
        return int(self.tunable_mask.sum().item())

    @property
    def base_step_l2(self) -> float:
        if self.config.base_step_l2 is not None:
            return float(self.config.base_step_l2)
        return _default_trust_region_l2(self.n_tunable, self.config.base_step_linf)

    @property
    def oscillation_flips(self) -> int:
        return count_cross_target_flips(
            self.recent_signals,
            target=self.config.target_signal,
            deadband=self.config.oscillation_deadband,
            window=self.config.oscillation_window,
        )

    @staticmethod
    def num_fine_shells(num_proposals: int) -> int:
        return num_fine_shells(num_proposals)

    @staticmethod
    def shell_multipliers(num_proposals: int) -> tuple[float, ...]:
        return shell_multipliers(num_proposals)

    def pool_size(self, num_proposals: int) -> int:
        m = _check_int("num_proposals", num_proposals, minimum=1)
        return m * self.config.candidates_per_shell

    def to(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> DualAnchorShellScheduler:
        if device is not None:
            self.device = torch.device(device)
        if dtype is not None:
            if not dtype.is_floating_point:
                raise ValueError(f"dtype must be a floating-point dtype, got {dtype}")
            self.dtype = dtype
        self.tunable_mask = self.tunable_mask.to(device=self.device)
        self.best_anchor = BestAnchorState(
            theta=self.best_anchor.theta.to(device=self.device, dtype=self.dtype),
            score=self.best_anchor.score,
            signal=self.best_anchor.signal,
        )
        if self.search_anchor is not None:
            self.search_anchor = SearchAnchorState(
                theta=self.search_anchor.theta.to(device=self.device, dtype=self.dtype),
                utility=self.search_anchor.utility,
                signal=self.search_anchor.signal,
            )
        self.shrinker = self.shrinker.to(device=self.device)
        return self

    def _mask_vector(self, theta: torch.Tensor) -> torch.Tensor:
        t = theta.detach().to(device=self.device, dtype=self.dtype)
        return torch.where(self.tunable_mask, t, torch.zeros_like(t))

    @staticmethod
    def _to_float_list(
        values: Sequence[float] | torch.Tensor,
        batch_size: int,
        *,
        name: str,
    ) -> list[float]:
        if isinstance(values, torch.Tensor):
            flat = values.detach().reshape(-1).tolist()
        else:
            flat = [float(v) for v in values]
        if len(flat) != batch_size:
            raise ValueError(f"{name} length ({len(flat)}) must match batch size ({batch_size})")
        return [float(v) for v in flat]

    @staticmethod
    def _to_bool_list(
        values: Sequence[bool] | torch.Tensor,
        batch_size: int,
        *,
        name: str,
    ) -> list[bool]:
        if isinstance(values, torch.Tensor):
            flat = values.detach().reshape(-1).to(dtype=torch.bool).tolist()
        else:
            flat = [bool(v) for v in values]
        if len(flat) != batch_size:
            raise ValueError(f"{name} length ({len(flat)}) must match batch size ({batch_size})")
        return flat

    def observe_batch(
        self,
        thetas: torch.Tensor,
        scores: Sequence[float] | torch.Tensor,
        *,
        signals: Sequence[float] | torch.Tensor | None = None,
        utilities: Sequence[float] | torch.Tensor | None = None,
        valid_mask: Sequence[bool] | torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Update anchors, stagnation counter, signal history, and collapse guard."""
        th = _validate_floating_tensor("thetas", thetas, min_ndim=1)
        if th.ndim == 1:
            th = th.unsqueeze(0)
        elif th.ndim != 2:
            raise ValueError(f"thetas must have shape [B, D] or [D], got {tuple(th.shape)}")
        if th.shape[1] != self.dim:
            raise ValueError(f"thetas last dim ({th.shape[1]}) must match dim ({self.dim})")

        bsz = th.shape[0]
        score_list = self._to_float_list(scores, bsz, name="scores")
        signal_list: list[float | None]
        if signals is None:
            signal_list = [None] * bsz
        else:
            raw_sig = self._to_float_list(signals, bsz, name="signals")
            signal_list = [s if math.isfinite(s) else None for s in raw_sig]

        if utilities is None:
            util_list = list(score_list)
        else:
            util_list = self._to_float_list(utilities, bsz, name="utilities")

        if valid_mask is None:
            valid_flags = [True] * bsz
        else:
            valid_flags = self._to_bool_list(valid_mask, bsz, name="valid_mask")

        valid_indices: list[int] = []
        for idx in range(bsz):
            if (
                valid_flags[idx]
                and math.isfinite(score_list[idx])
                and bool(torch.isfinite(th[idx]).all().item())
            ):
                valid_indices.append(idx)

        improved_best = False
        updated_search = False
        replaced_collapsed_search = False

        if not valid_indices:
            self.stagnation_rounds += 1
            self.round_idx += 1
            return {
                "improved_best": False,
                "updated_search": False,
                "replaced_collapsed_search": False,
                "stagnation_rounds": self.stagnation_rounds,
                "oscillation_flips": self.oscillation_flips,
                "has_in_band_elite": self.has_in_band_elite,
                "round_idx": self.round_idx,
            }

        best_idx = max(valid_indices, key=lambda idx: score_list[idx])
        batch_best_score = score_list[best_idx]
        if batch_best_score > self.best_anchor.score:
            self.best_anchor = BestAnchorState(
                theta=self._mask_vector(th[best_idx]),
                score=batch_best_score,
                signal=signal_list[best_idx],
            )
            self.stagnation_rounds = 0
            improved_best = True
        else:
            self.stagnation_rounds += 1

        if signal_list[best_idx] is not None:
            self.recent_signals.append(float(signal_list[best_idx]))
            if len(self.recent_signals) > self.config.oscillation_window:
                self.recent_signals = self.recent_signals[-self.config.oscillation_window :]

        target = self.config.target_signal
        in_band_tol = self.config.in_band_tol
        collapse_tol = self.config.collapse_band_tol

        in_band_indices = [
            idx
            for idx in valid_indices
            if signal_list[idx] is not None and abs(float(signal_list[idx]) - target) <= in_band_tol
        ]
        if in_band_indices:
            self.has_in_band_elite = True

        if self.has_in_band_elite:
            eligible_search = [
                idx
                for idx in valid_indices
                if math.isfinite(util_list[idx])
                and (
                    signal_list[idx] is None
                    or abs(float(signal_list[idx]) - target) <= collapse_tol
                )
            ]
        else:
            eligible_search = [idx for idx in valid_indices if math.isfinite(util_list[idx])]

        existing_search_collapsed = (
            self.search_anchor is not None
            and self.search_anchor.signal is not None
            and abs(self.search_anchor.signal - target) > collapse_tol
        )

        if eligible_search:
            if self.has_in_band_elite and existing_search_collapsed and in_band_indices:
                cand_pool = [idx for idx in in_band_indices if math.isfinite(util_list[idx])]
                best_search_idx = max(
                    cand_pool if cand_pool else eligible_search,
                    key=lambda idx: util_list[idx],
                )
                self.search_anchor = SearchAnchorState(
                    theta=self._mask_vector(th[best_search_idx]),
                    utility=util_list[best_search_idx],
                    signal=signal_list[best_search_idx],
                )
                updated_search = True
                replaced_collapsed_search = True
            else:
                best_search_idx = max(eligible_search, key=lambda idx: util_list[idx])
                best_search_util = util_list[best_search_idx]
                should_replace = (
                    self.search_anchor is None
                    or (self.has_in_band_elite and existing_search_collapsed)
                    or best_search_util > self.search_anchor.utility
                )
                if should_replace:
                    replaced_collapsed_search = bool(
                        self.has_in_band_elite and existing_search_collapsed
                    )
                    self.search_anchor = SearchAnchorState(
                        theta=self._mask_vector(th[best_search_idx]),
                        utility=best_search_util,
                        signal=signal_list[best_search_idx],
                    )
                    updated_search = True

        self.round_idx += 1
        return {
            "improved_best": improved_best,
            "updated_search": updated_search,
            "replaced_collapsed_search": replaced_collapsed_search,
            "stagnation_rounds": self.stagnation_rounds,
            "oscillation_flips": self.oscillation_flips,
            "has_in_band_elite": self.has_in_band_elite,
            "round_idx": self.round_idx,
        }

    @torch.no_grad()
    def compute_shell_schedule(
        self,
        num_proposals: int,
        *,
        replay_thetas: torch.Tensor | None = None,
        epistemic_std: float | torch.Tensor | None = None,
        optimism_gap: float | torch.Tensor | None = None,
    ) -> ShellSchedule:
        """Compute per-shell anchors, radii, damping scales, and noise schedule."""
        m = _check_int("num_proposals", num_proposals, minimum=1)
        mults = shell_multipliers(m)
        n_fine = num_fine_shells(m)
        is_fine = tuple(idx < n_fine for idx in range(m))

        flips = self.oscillation_flips
        stag_scale = compute_stagnation_radius_scale(
            self.stagnation_rounds,
            oscillation_flips=flips,
            best_score=self.best_anchor.score,
            high_elite_score=self.config.high_elite_score,
        )

        base_linf = self.config.base_step_linf
        base_l2 = self.base_step_l2
        eff_linf = min(self.config.cap_step_linf, base_linf * stag_scale)
        eff_l2 = base_l2 * (eff_linf / base_linf)
        if self.config.cap_step_l2 is not None:
            eff_l2 = min(self.config.cap_step_l2, eff_l2)

        # Fine-zoom asymmetry: fine shells damp when oscillating/high-elite,
        # and NEVER expand above nominal base_step_linf / base_step_l2.
        zoom_linf = min(eff_linf, base_linf)
        zoom_l2 = min(eff_l2, base_l2)

        best_theta = self._mask_vector(self.best_anchor.theta)
        search_theta = (
            best_theta
            if self.search_anchor is None
            else self._mask_vector(self.search_anchor.theta)
        )
        anchors = torch.stack(
            [best_theta if fine else search_theta for fine in is_fine],
            dim=0,
        )

        if replay_thetas is None and epistemic_std is None and optimism_gap is None:
            epistemic_scales = torch.ones((m,), device=self.device, dtype=self.dtype)
        else:
            epistemic_scales = self.shrinker(
                anchors,
                replay_thetas,
                tunable_mask=self.tunable_mask,
                epistemic_std=epistemic_std,
                optimism_gap=optimism_gap,
            ).to(device=self.device, dtype=self.dtype)

        ref_linf_base = torch.tensor(
            [zoom_linf if fine else eff_linf for fine in is_fine],
            device=self.device,
            dtype=self.dtype,
        )
        ref_l2_base = torch.tensor(
            [zoom_l2 if fine else eff_l2 for fine in is_fine],
            device=self.device,
            dtype=self.dtype,
        )
        ref_linf = ref_linf_base * epistemic_scales
        ref_l2 = ref_l2_base * epistemic_scales

        mult_t = torch.tensor(mults, device=self.device, dtype=self.dtype)
        shell_linf_bounds = ref_linf * mult_t
        shell_l2_bounds = ref_l2 * mult_t

        noise_floor = min(self.config.min_noise_std, self.config.base_noise_std)
        base_noise_std = max(
            noise_floor,
            self.config.base_noise_std
            / (1.0 + self.config.noise_anneal_rate * float(self.round_idx)),
        )

        return ShellSchedule(
            num_proposals=m,
            num_fine_shells=n_fine,
            shell_multipliers=mults,
            anchors=anchors,
            shell_linf_bounds=shell_linf_bounds,
            shell_l2_bounds=shell_l2_bounds,
            ref_linf_bounds=ref_linf,
            ref_l2_bounds=ref_l2,
            is_fine_shell=is_fine,
            stagnation_scale=stag_scale,
            epistemic_scales=epistemic_scales,
            effective_linf=eff_linf,
            effective_l2=eff_l2,
            zoom_linf=zoom_linf,
            zoom_l2=zoom_l2,
            base_noise_std=base_noise_std,
            oscillation_flips=flips,
            round_idx=self.round_idx,
        )

    @torch.no_grad()
    def build_proposal_pool(
        self,
        raw_candidates: torch.Tensor,
        num_proposals: int,
        *,
        schedule: ShellSchedule | None = None,
        generator: torch.Generator | None = None,
        replay_thetas: torch.Tensor | None = None,
        epistemic_std: float | torch.Tensor | None = None,
        optimism_gap: float | torch.Tensor | None = None,
    ) -> ProposalBatch:
        """Construct the stratified multi-shell candidate pool under ``torch.no_grad()``."""
        m = _check_int("num_proposals", num_proposals, minimum=1)
        raw = _validate_floating_tensor("raw_candidates", raw_candidates, min_ndim=2)
        if raw.ndim == 3:
            if raw.shape[0] != m or raw.shape[2] != self.dim or raw.shape[1] < 1:
                raise ValueError(
                    f"3D raw_candidates must have shape ({m}, per_shell >= 1, {self.dim}), "
                    f"got {tuple(raw.shape)}"
                )
            per_shell = int(raw.shape[1])
            raw_flat = raw.reshape(m * per_shell, self.dim)
        elif raw.ndim == 2:
            if raw.shape[1] != self.dim:
                raise ValueError(
                    f"raw_candidates last dim ({raw.shape[1]}) must match dim ({self.dim})"
                )
            if raw.shape[0] == 0 or raw.shape[0] % m != 0:
                raise ValueError(
                    f"raw_candidates batch size ({raw.shape[0]}) must be a positive multiple of "
                    f"num_proposals ({m})"
                )
            per_shell = int(raw.shape[0] // m)
            raw_flat = raw
        else:
            raise ValueError(
                f"raw_candidates must be 2D [M*per_shell, D] or 3D [M, per_shell, D], "
                f"got shape={tuple(raw.shape)}"
            )

        sched = (
            schedule
            if schedule is not None
            else self.compute_shell_schedule(
                m,
                replay_thetas=replay_thetas,
                epistemic_std=epistemic_std,
                optimism_gap=optimism_gap,
            )
        )
        if sched.num_proposals != m:
            raise ValueError(
                f"schedule.num_proposals ({sched.num_proposals}) does not match "
                f"num_proposals ({m})"
            )

        dev = raw_flat.device
        dt = raw_flat.dtype
        mask = self.tunable_mask.to(device=dev)
        pool_n = m * per_shell

        shell_ids = torch.arange(m, device=dev, dtype=torch.long).repeat_interleave(per_shell)
        slot_ids = torch.arange(per_shell, device=dev, dtype=torch.long).repeat(m)

        anchors_pool = sched.anchors.to(device=dev, dtype=dt).index_select(0, shell_ids)
        ref_linf_pool = sched.ref_linf_bounds.to(device=dev, dtype=dt).index_select(0, shell_ids)
        ref_l2_pool = sched.ref_l2_bounds.to(device=dev, dtype=dt).index_select(0, shell_ids)
        cand_linf_pool = sched.shell_linf_bounds.to(device=dev, dtype=dt).index_select(0, shell_ids)
        cand_l2_pool = sched.shell_l2_bounds.to(device=dev, dtype=dt).index_select(0, shell_ids)
        mult_pool = (
            torch.tensor(sched.shell_multipliers, device=dev, dtype=dt)
            .index_select(0, shell_ids)
            .unsqueeze(-1)
        )

        # 1. Project raw generator outputs into each shell's reference trust ball.
        theta_ref = _project_trust_region_eval(
            raw_flat,
            anchors_pool,
            tunable_mask=mask,
            max_step_linf=ref_linf_pool,
            max_step_l2=ref_l2_pool,
            max_global_linf=self.config.max_global_linf,
            eps=self.config.eps,
        )

        # 2. Scale displacement from anchor by shell multiplier.
        theta_scaled = anchors_pool + (theta_ref - anchors_pool) * mult_pool

        # 3. Add annealed stratified per-slot noise (slot 0 of shell 0 has exact 0.0 noise).
        noise_scales = _slot_noise_scales(
            m,
            sched.num_fine_shells,
            per_shell,
            device=dev,
            dtype=dt,
        )
        radius_ratio = cand_linf_pool / self.config.base_step_linf
        noise_std = (sched.base_noise_std * radius_ratio * noise_scales).unsqueeze(-1)

        if sched.base_noise_std > 0.0:
            gen_device = generator.device if generator is not None else dev
            eps_noise = torch.randn(
                (pool_n, self.dim),
                generator=generator,
                device=gen_device,
                dtype=dt,
            ).to(device=dev)
            eps_noise = torch.where(mask.unsqueeze(0), eps_noise, torch.zeros_like(eps_noise))
            theta_noisy = torch.where(
                noise_std > 0.0,
                theta_scaled + eps_noise * noise_std,
                theta_scaled,
            )
        else:
            theta_noisy = theta_scaled

        # 4. Re-project into per-candidate shell bounds & global box; exact 0.0 on frozen dims.
        candidates = _project_trust_region_eval(
            theta_noisy,
            anchors_pool,
            tunable_mask=mask,
            max_step_linf=cand_linf_pool,
            max_step_l2=cand_l2_pool,
            max_global_linf=self.config.max_global_linf,
            eps=self.config.eps,
        )

        return ProposalBatch(
            candidates=candidates,
            shell_ids=shell_ids,
            slot_ids=slot_ids,
            anchors=anchors_pool,
            linf_bounds=cand_linf_pool,
            l2_bounds=cand_l2_pool,
            noise_scales=noise_scales,
            schedule=sched,
            num_proposals=m,
            candidates_per_shell=per_shell,
        )

    @torch.no_grad()
    def select_per_shell(
        self,
        pool_batch: ProposalBatch,
        predicted_scores: torch.Tensor,
        *,
        epistemic_std: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rank candidates within each shell and return ``(selected_thetas, selected_indices)``.

        Ranks with::

            predicted_scores
            - distance_penalty * ||theta - anchor||_2 / l2_pool
            - uncertainty_penalty * clamp_min(epistemic_std, 0)

        Selects ``argmax`` independently within each shell. On ``round_idx == 0``
        when ``num_proposals >= 2`` and ``pin_round0_baseline=True``, pins
        proposal 0 to the exact zero baseline ``theta = 0``.
        """
        scores_in = _validate_floating_tensor("predicted_scores", predicted_scores, min_ndim=1)
        m = pool_batch.num_proposals
        per_shell = pool_batch.candidates_per_shell
        pool_n = m * per_shell
        if scores_in.numel() != pool_n:
            raise ValueError(
                f"predicted_scores has {scores_in.numel()} elements, expected {pool_n} "
                f"({m} shells x {per_shell} candidates)"
            )

        dev = pool_batch.candidates.device
        dt = pool_batch.candidates.dtype
        scores = scores_in.detach().to(device=dev, dtype=dt).reshape(pool_n)

        mask = self.tunable_mask.to(device=dev)
        delta = torch.where(
            mask.unsqueeze(0),
            pool_batch.candidates - pool_batch.anchors,
            torch.zeros_like(pool_batch.candidates),
        )
        dist = delta.square().sum(dim=-1).sqrt()
        l2_denom = pool_batch.l2_bounds.to(device=dev, dtype=dt).clamp_min(self.config.eps)
        rank_scores = scores - self.config.distance_penalty * (dist / l2_denom)

        if epistemic_std is not None and self.config.uncertainty_penalty > 0.0:
            if isinstance(epistemic_std, torch.Tensor):
                if epistemic_std.numel() == 1:
                    std_flat = epistemic_std.detach().to(device=dev, dtype=dt).reshape(1).expand(pool_n)
                elif epistemic_std.numel() == pool_n:
                    std_flat = epistemic_std.detach().to(device=dev, dtype=dt).reshape(pool_n)
                else:
                    raise ValueError(
                        f"epistemic_std has {epistemic_std.numel()} elements, expected 1 or {pool_n}"
                    )
            else:
                std_val = _check_float("epistemic_std", epistemic_std)
                std_flat = torch.full((pool_n,), std_val, device=dev, dtype=dt)
            rank_scores = rank_scores - self.config.uncertainty_penalty * std_flat.clamp_min(0.0)

        neg_inf = torch.full_like(rank_scores, float("-inf"))
        safe_scores = torch.where(torch.isfinite(rank_scores), rank_scores, neg_inf)
        shell_scores = safe_scores.reshape(m, per_shell)
        all_nonfinite = ~torch.isfinite(shell_scores).any(dim=-1)
        local_best = shell_scores.argmax(dim=-1)
        local_best = torch.where(all_nonfinite, torch.zeros_like(local_best), local_best)

        offsets = torch.arange(m, device=dev, dtype=torch.long) * per_shell
        selected_indices = offsets + local_best
        selected_thetas = pool_batch.candidates.index_select(0, selected_indices).clone()

        if self.config.pin_round0_baseline and pool_batch.schedule.round_idx == 0 and m >= 2:
            selected_thetas[0].zero_()

        selected_thetas = torch.where(
            mask.unsqueeze(0), selected_thetas, torch.zeros_like(selected_thetas)
        )
        return selected_thetas, selected_indices

    def state_dict(self) -> dict[str, Any]:
        """Serialize scheduler state for deterministic checkpointing."""
        return {
            "dim": int(self.dim),
            "tunable_mask": self.tunable_mask.detach().clone(),
            "best_theta": self.best_anchor.theta.detach().clone(),
            "best_score": float(self.best_anchor.score),
            "best_signal": (
                None if self.best_anchor.signal is None else float(self.best_anchor.signal)
            ),
            "search_theta": (
                None
                if self.search_anchor is None
                else self.search_anchor.theta.detach().clone()
            ),
            "search_utility": (
                None if self.search_anchor is None else float(self.search_anchor.utility)
            ),
            "search_signal": (
                None
                if self.search_anchor is None or self.search_anchor.signal is None
                else float(self.search_anchor.signal)
            ),
            "stagnation_rounds": int(self.stagnation_rounds),
            "recent_signals": list(self.recent_signals),
            "has_in_band_elite": bool(self.has_in_band_elite),
            "round_idx": int(self.round_idx),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore scheduler state from :meth:`state_dict`."""
        if "dim" in state and int(state["dim"]) != self.dim:
            raise ValueError(
                f"state_dict dim ({state['dim']}) does not match scheduler dim ({self.dim})"
            )
        if "tunable_mask" in state and state["tunable_mask"] is not None:
            self.tunable_mask = _prepare_bool_mask(
                state["tunable_mask"], self.dim, device=self.device
            )
            if self.shrinker.tunable_mask is not None:
                self.shrinker.tunable_mask = self.tunable_mask.clone()

        best_theta = state.get("best_theta")
        if best_theta is None:
            restored_best = torch.zeros((self.dim,), device=self.device, dtype=self.dtype)
        else:
            restored_best = self._mask_vector(best_theta)
        best_score = _check_float(
            "best_score",
            float(state.get("best_score", float("-inf"))),
            allow_neg_inf=True,
        )
        raw_best_sig = state.get("best_signal")
        best_signal = None if raw_best_sig is None else _check_float("best_signal", raw_best_sig)
        self.best_anchor = BestAnchorState(
            theta=restored_best,
            score=best_score,
            signal=best_signal,
        )

        search_theta = state.get("search_theta")
        if search_theta is None:
            self.search_anchor = None
        else:
            raw_search_util = state.get("search_utility", float("-inf"))
            search_util = _check_float(
                "search_utility",
                float(raw_search_util),
                allow_neg_inf=True,
            )
            raw_search_sig = state.get("search_signal")
            search_sig = (
                None if raw_search_sig is None else _check_float("search_signal", raw_search_sig)
            )
            self.search_anchor = SearchAnchorState(
                theta=self._mask_vector(search_theta),
                utility=search_util,
                signal=search_sig,
            )

        self.stagnation_rounds = _check_int(
            "stagnation_rounds", int(state.get("stagnation_rounds", 0)), minimum=0
        )
        raw_recent = state.get("recent_signals", [])
        self.recent_signals = [float(x) for x in raw_recent if math.isfinite(float(x))][
            -self.config.oscillation_window :
        ]
        self.has_in_band_elite = bool(state.get("has_in_band_elite", False))
        self.round_idx = _check_int("round_idx", int(state.get("round_idx", 0)), minimum=0)
