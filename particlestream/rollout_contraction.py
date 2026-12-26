"""Strictly causal self-feeding rollout contraction for streaming GANs.

This module implements domain-agnostic causal self-feeding rollout contraction
(Primitive 4) for pure-adversarial sequential world models and streaming
generators operating on continuous vector sequences ``[B, T, D]`` (or flat
``[B*T, D]`` with ``seq_len=T``).

Pure-Adversarial ``clean_d_self_g`` Dual-Critic Training Contract
-----------------------------------------------------------------
Closed-loop autoregressive rollouts amplify single-step prediction drift unless
the generator learns to contract errors on its own drifted context. Training
uses **zero** auxiliary reconstruction or divergence losses (no CE, KL, MSE,
L1, SmoothL1, or BCE) and **zero** normalization or softmax operators:

1. **Step 2 (No-grad rollout context synthesis):** Generate ``fk_clean`` on clean
   context ``ctx_clean`` under ``torch.no_grad()`` (reusing draw 0 as
   ``fake_d_clean``), build ``ctx_self = build_causal_self_fed_context(...)``
   by shifting detached ``fk_clean[:, :-1]`` into eligible active continuation
   slots ``[:, 1:]``, and recompute downstream local context on ``ctx_self``
   while keeping associative long-range memory clean
   (``keep_memory_clean=True``) so local drift never corrupts stored keys.
2. **Step 3 (Critic ``D`` update — :func:`compute_clean_d_self_g_critic_loss`):**
   * Conditional critic ``D_cond`` is trained **strictly on clean pairs**
     ``(target | ctx_clean)`` vs ``(fake_d_clean | ctx_clean)`` — NEVER on
     ``(target | ctx_self)``.
   * Unconditional manifold critic ``D_man`` (when present) is trained on real
     ``target`` vs self-fed ``fake_d_self`` to detect off-manifold drift.
3. **Step 4 (Generator ``G`` update — :func:`compute_clean_d_self_g_generator_loss`):**
   * Generate ``fake_g_clean = G(z | ctx_clean)`` and
     ``fake_g_self = G(z | ctx_self)``.
   * Conditional contraction uses the detached clean real score
     ``dr_clean = D_cond(target | ctx_clean).detach()`` as the shared
     relativistic anchor for BOTH clean and self-fed fakes:
     ``0.5 * L_rel(D_cond(fake_g_clean | ctx_clean), dr_clean)
     + 0.5 * self_g_weight * L_rel(D_cond(fake_g_self | ctx_self), dr_clean)``.
   * Manifold contraction adds
     ``man_weight * L_man(D_man(fake_g_self), D_man(real).detach())`` when
     ``D_man`` is provided.

Why Alternative Modes Fail (and Are Rejected)
---------------------------------------------
* ``"alt_cond_man"``: Training ``D_cond`` on ``(target | ctx_self)`` as real
  poisons the conditional critic with mismatched ``(drifted_prev -> real_next)``
  transitions.
* ``"clean_d_self_man"``: Critiquing ``fake_g_self`` only with unconditional
  ``D_man`` omits conditional transition fidelity ``P(x_t | ctx_self)``, causing
  closed-loop rollouts to snap drifted prefixes onto arbitrary high-probability
  marginal modes instead of conditionally consistent continuations.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Literal, NamedTuple, overload

import torch
from torch import nn

__all__ = [
    "ALLOWED_ROLLOUT_CONTRACTION_MODES",
    "UNSAFE_ROLLOUT_CONTRACTION_MODES",
    "RolloutContractionSchedule",
    "RolloutContractionLossOutput",
    "CleanDSelfGLossBundle",
    "compute_self_feed_prob",
    "should_run_self_feed",
    "build_causal_self_fed_context",
    "compute_clean_d_self_g_critic_loss",
    "compute_clean_d_self_g_generator_loss",
    "compute_clean_d_self_g_losses",
    "CausalSelfFeedContraction",
]

ALLOWED_ROLLOUT_CONTRACTION_MODES: tuple[str, ...] = ("off", "clean_d_self_g")

UNSAFE_ROLLOUT_CONTRACTION_MODES: dict[str, str] = {
    "clean_d_self_man": (
        "Unsafe rollout contraction mode 'clean_d_self_man' is rejected: critiquing "
        "self-fed generator outputs ONLY with unconditional D_man omits conditional "
        "transition contraction P(x_t | ctx_self), causing closed-loop rollouts to "
        "snap drifted prefixes onto arbitrary high-probability marginal modes. "
        "Use mode='clean_d_self_g' so both conditional (D_cond) and manifold (D_man) "
        "contraction operate together."
    ),
    "alt_cond_man": (
        "Unsafe rollout contraction mode 'alt_cond_man' is rejected: training D_cond "
        "on (target | ctx_self) as real poisons the conditional critic with mismatched "
        "(drifted_prev -> real_next) pairs. Use mode='clean_d_self_g', which keeps "
        "D_cond strictly on clean pairs while contracting both conditional (D_cond) "
        "and manifold (D_man) errors during the generator step."
    ),
}

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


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
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return out


def _validate_mode(mode: str) -> str:
    if type(mode) is not str:
        raise ValueError(
            f"mode must be a string in {ALLOWED_ROLLOUT_CONTRACTION_MODES}, got {mode!r}"
        )
    if mode in UNSAFE_ROLLOUT_CONTRACTION_MODES:
        raise ValueError(UNSAFE_ROLLOUT_CONTRACTION_MODES[mode])
    if mode not in ALLOWED_ROLLOUT_CONTRACTION_MODES:
        raise ValueError(
            f"Unsupported rollout contraction mode {mode!r}; allowed modes are "
            f"{ALLOWED_ROLLOUT_CONTRACTION_MODES}. Joint conditional + manifold "
            "contraction ('clean_d_self_g') is required for safe self-feeding."
        )
    return mode


def _validate_score_tensor(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise ValueError(
            f"{name} must be a floating-point torch.Tensor, got {type(tensor).__name__}"
        )
    return tensor


def _validate_loss_tensor(name: str, value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"{name} must return a torch.Tensor, got {type(value).__name__}"
        )
    return value


def _normalize_step_mask(
    mask: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    *,
    device: torch.device,
    default_value: bool,
    name: str,
) -> torch.Tensor:
    if mask is None:
        return torch.full((batch_size, seq_len), default_value, device=device, dtype=torch.bool)
    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor or None, got {type(mask).__name__}")

    shape = tuple(mask.shape)
    if shape == (batch_size, seq_len):
        m = mask
    elif shape == (batch_size, seq_len, 1):
        m = mask.squeeze(-1)
    elif shape == (batch_size * seq_len,):
        m = mask.reshape(batch_size, seq_len)
    elif shape == (batch_size * seq_len, 1):
        m = mask.reshape(batch_size, seq_len)
    else:
        raise ValueError(
            f"{name} shape {shape} is incompatible with (B={batch_size}, T={seq_len})"
        )

    if m.device != device:
        m = m.to(device=device)
    if m.dtype == torch.bool:
        return m
    if m.is_floating_point():
        return m > 0.5
    return m.bool()


@dataclass(frozen=True)
class RolloutContractionSchedule:
    """Configuration for scheduled strictly causal self-feeding rollout contraction.

    Attributes:
        mode: Contraction mode. Only ``"off"`` and ``"clean_d_self_g"`` are
            permitted; unsafe modes (``"clean_d_self_man"``, ``"alt_cond_man"``)
            are explicitly rejected because joint conditional + manifold
            contraction is required for stable closed-loop rollouts.
        max_p_self: Asymptotic self-feeding probability in ``[0.0, 1.0]``
            reached after warmup + linear ramp.
        warmup_steps: Number of initial steps with ``p_self == 0.0`` (pure
            teacher-forced warmup).
        ramp_steps: Number of steps over which ``p_self`` ramps linearly from
            ``max_p_self / ramp_steps`` to ``max_p_self`` (``0`` jumps directly
            to ``max_p_self`` at ``step == warmup_steps``).
        period: Disjoint phase scheduler period (``>= 1``). Default ``6`` with
            ``phases=(2, 4)`` activates on 33.3% of post-warmup steps (strictly
            even steps, zero collisions with odd-step critics or ``step % 6 == 0``).
        phases: Tuple of step phase residues modulo ``period`` on which
            self-feeding contraction runs.
        clean_prefix_len: Episode prefix length kept strictly clean after every
            reset/inactive boundary via ``pos_in_ep >= clean_prefix_len``
            (``0`` or ``1`` protects only the reset/initial slot; ``k >= 2``
            protects episode positions ``0 .. k - 1``).
        self_g_weight: Weight on the self-fed conditional generator loss term
            inside ``0.5 * L_clean + 0.5 * self_g_weight * L_self``.
        keep_memory_clean: Contract flag reminding trainers to keep long-range
            associative memory reads/writes on clean context so local rollout
            drift never corrupts stored keys.
    """

    mode: str = "clean_d_self_g"
    max_p_self: float = 0.75
    warmup_steps: int = 104
    ramp_steps: int = 150
    period: int = 6
    phases: tuple[int, ...] = (2, 4)
    clean_prefix_len: int = 0
    self_g_weight: float = 1.0
    keep_memory_clean: bool = True

    def __post_init__(self) -> None:
        _validate_mode(self.mode)
        max_p = _check_finite_float("max_p_self", self.max_p_self, min_value=0.0, max_value=1.0)
        object.__setattr__(self, "max_p_self", max_p)
        _check_int("warmup_steps", self.warmup_steps, minimum=0)
        _check_int("ramp_steps", self.ramp_steps, minimum=0)
        _check_int("period", self.period, minimum=1)
        if not isinstance(self.phases, tuple) or any(type(p) is not int for p in self.phases):
            raise ValueError(f"phases must be a tuple of ints, got {self.phases!r}")
        _check_int("clean_prefix_len", self.clean_prefix_len, minimum=0)
        sg_w = _check_finite_float("self_g_weight", self.self_g_weight, min_value=0.0)
        object.__setattr__(self, "self_g_weight", sg_w)
        if type(self.keep_memory_clean) is not bool:
            raise ValueError(
                f"keep_memory_clean must be a bool, got {self.keep_memory_clean!r}"
            )

    @property
    def normalized_phases(self) -> frozenset[int]:
        """Return phase residues normalized into ``[0, period - 1]``."""
        return frozenset(p % self.period for p in self.phases)

    def prob(self, step: int) -> float:
        """Compute the scheduled self-feeding probability at ``step``."""
        return compute_self_feed_prob(
            step,
            max_p_self=self.max_p_self,
            warmup_steps=self.warmup_steps,
            ramp_steps=self.ramp_steps,
        )

    def is_active(self, step: int) -> bool:
        """Return whether self-feeding contraction should run at ``step``."""
        return should_run_self_feed(step, self)


def compute_self_feed_prob(
    step: int,
    *,
    max_p_self: float = 0.75,
    warmup_steps: int = 104,
    ramp_steps: int = 150,
) -> float:
    """Compute the linearly ramped self-feeding probability at ``step``.

    Returns:
        * ``0.0`` when ``max_p_self <= 0.0`` or ``step < warmup_steps``.
        * ``max_p_self`` when ``ramp_steps == 0`` (immediate step after warmup).
        * ``max_p_self * min(1.0, (step - warmup_steps + 1) / ramp_steps)``
          otherwise.
    """
    _check_int("step", step, minimum=0)
    max_p = _check_finite_float("max_p_self", max_p_self, min_value=0.0, max_value=1.0)
    _check_int("warmup_steps", warmup_steps, minimum=0)
    _check_int("ramp_steps", ramp_steps, minimum=0)

    if max_p <= 0.0 or step < warmup_steps:
        return 0.0
    if ramp_steps <= 0:
        return max_p
    progress = min(1.0, float(step - warmup_steps + 1) / float(ramp_steps))
    return max_p * progress


def should_run_self_feed(step: int, schedule: RolloutContractionSchedule) -> bool:
    """Return ``True`` iff self-feeding contraction is active on ``step``.

    Active iff ``schedule.mode != "off"``, ``step >= schedule.warmup_steps``,
    the ramped probability is strictly positive, and
    ``(step % schedule.period) in {p % schedule.period for p in schedule.phases}``.
    """
    _check_int("step", step, minimum=0)
    if not isinstance(schedule, RolloutContractionSchedule):
        raise TypeError(
            "schedule must be a RolloutContractionSchedule, "
            f"got {type(schedule).__name__}"
        )
    if schedule.mode == "off" or step < schedule.warmup_steps:
        return False
    p_self = compute_self_feed_prob(
        step,
        max_p_self=schedule.max_p_self,
        warmup_steps=schedule.warmup_steps,
        ramp_steps=schedule.ramp_steps,
    )
    if p_self <= 0.0:
        return False
    return (step % schedule.period) in schedule.normalized_phases


@overload
def build_causal_self_fed_context(
    ctx: torch.Tensor,
    fake_prev: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    episode_reset: torch.Tensor | None = None,
    seq_len: int | None = None,
    p_self: float = 0.75,
    clean_prefix_len: int = 0,
    generator: torch.Generator | None = None,
    return_mask: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def build_causal_self_fed_context(
    ctx: torch.Tensor,
    fake_prev: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    episode_reset: torch.Tensor | None = None,
    seq_len: int | None = None,
    p_self: float = 0.75,
    clean_prefix_len: int = 0,
    generator: torch.Generator | None = None,
    return_mask: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def build_causal_self_fed_context(
    ctx: torch.Tensor,
    fake_prev: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    episode_reset: torch.Tensor | None = None,
    seq_len: int | None = None,
    p_self: float = 0.75,
    clean_prefix_len: int = 0,
    generator: torch.Generator | None = None,
    return_mask: bool = ...,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def build_causal_self_fed_context(
    ctx: torch.Tensor,
    fake_prev: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    episode_reset: torch.Tensor | None = None,
    seq_len: int | None = None,
    p_self: float = 0.75,
    clean_prefix_len: int = 0,
    generator: torch.Generator | None = None,
    return_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Mix detached previous-step model outputs into eligible causal context slots.

    Constructs a strictly causal, episode-isolated self-fed context tensor with
    exact ``0.0`` future leakage and exact ``0.0`` cross-episode leakage.

    Args:
        ctx: Clean conditioning context tensor of shape ``[B, T, D]`` or flat
            ``[B * T, D]`` (with ``seq_len=T``).
        fake_prev: Generator prediction tensor of identical shape and device as
            ``ctx``. Strictly detached (``fake_prev.detach()``) before shifting
            ``[:, :-1] -> [:, 1:]`` so self-feeding performs single-step
            adversarial contraction with zero BPTT gradient flow.
        active_mask: Optional mask indicating active steps (``bool`` or float
            thresholded at ``> 0.5``), with shape ``[B, T]``, ``[B, T, 1]``,
            ``[B * T]``, or ``[B * T, 1]``. Inactive slots are protected and
            act as episode boundaries. Defaults to all ``True``.
        episode_reset: Optional episode-boundary mask with shape ``[B, T]``,
            ``[B, T, 1]``, ``[B * T]``, or ``[B * T, 1]``. Every flagged slot
            is strictly ineligible for self-feeding (never receives
            ``fake_prev[:, t - 1]`` from a prior episode). Defaults to all
            ``False``.
        seq_len: Sequence length ``T``. Required for flat 2D ``[B * T, D]``
            inputs; if provided for 3D inputs, must equal ``ctx.shape[1]``.
        p_self: Probability of replacing an eligible slot with detached
            ``fake_prev[:, t - 1]``. Values ``<= 0.0`` early-exit returning
            ``ctx`` unchanged; values ``>= 1.0`` deterministically select every
            eligible slot.
        clean_prefix_len: Protects episode prefix positions via vectorized
            ``cummax`` episode-relative indexing ``pos_in_ep = t - last_rst``
            (``0`` at every reset/inactive boundary, ``1, 2, ...`` on active
            continuations, ``t + 1`` before the first reset). For
            ``clean_prefix_len > 1``, only positions with
            ``pos_in_ep >= clean_prefix_len`` remain eligible.
        generator: Optional ``torch.Generator`` for reproducible sampling.
            If ``generator.device != ctx.device``, draws are sampled on
            ``generator.device`` and transferred to ``ctx.device``.
        return_mask: If ``True``, returns ``(ctx_out, use_self)`` where
            ``use_self`` is a ``BoolTensor`` of shape ``ctx.shape[:-1]``
            (``[B, T]`` for 3D or ``[N]`` for flat 2D).

    Returns:
        ``ctx_out`` of identical shape/dtype/device as ``ctx`` (or
        ``(ctx_out, use_self)`` when ``return_mask=True``). Early exits without
        copying when ``T <= 1``, ``p_self <= 0.0``, empty batch, or flat
        ``N % T != 0``.
    """
    if not isinstance(ctx, torch.Tensor) or not ctx.is_floating_point():
        raise ValueError("ctx must be a floating-point torch.Tensor of shape [B, T, D] or [B*T, D]")
    if not isinstance(fake_prev, torch.Tensor) or not fake_prev.is_floating_point():
        raise ValueError("fake_prev must be a floating-point torch.Tensor matching ctx")
    if ctx.ndim not in (2, 3):
        raise ValueError(f"ctx must be 2D [B*T, D] or 3D [B, T, D], got shape {tuple(ctx.shape)}")
    if tuple(fake_prev.shape) != tuple(ctx.shape):
        raise ValueError(
            f"fake_prev shape {tuple(fake_prev.shape)} must match ctx shape {tuple(ctx.shape)}"
        )
    if fake_prev.device != ctx.device:
        raise ValueError(
            f"fake_prev device ({fake_prev.device}) must match ctx device ({ctx.device})"
        )
    p_val = _check_finite_float("p_self", p_self)
    cp_len = _check_int("clean_prefix_len", clean_prefix_len, minimum=0)
    if type(return_mask) is not bool:
        raise ValueError(f"return_mask must be a bool, got {return_mask!r}")
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError(
            f"generator must be a torch.Generator or None, got {type(generator).__name__}"
        )

    is_flat = ctx.ndim == 2
    if is_flat:
        if seq_len is None:
            raise ValueError("seq_len must be provided for flat 2D ctx of shape [B*T, D]")
        t_len = _check_int("seq_len", seq_len, minimum=0)
        n_rows, feat_dim = ctx.shape
        if t_len == 0 and n_rows > 0:
            raise ValueError("seq_len must be >= 1 for non-empty flat 2D ctx")
        if t_len <= 1 or n_rows == 0 or (n_rows % t_len) != 0 or p_val <= 0.0:
            if return_mask:
                return ctx, torch.zeros((n_rows,), device=ctx.device, dtype=torch.bool)
            return ctx
        batch_size = n_rows // t_len
        c3 = ctx.reshape(batch_size, t_len, feat_dim)
    else:
        batch_size, t_len, feat_dim = ctx.shape
        if seq_len is not None:
            checked_t = _check_int("seq_len", seq_len, minimum=0)
            if checked_t != t_len:
                raise ValueError(
                    f"seq_len={checked_t} does not match ctx.shape[1]={t_len}"
                )
        if batch_size == 0 or t_len <= 1 or p_val <= 0.0:
            if return_mask:
                return ctx, torch.zeros((batch_size, t_len), device=ctx.device, dtype=torch.bool)
            return ctx
        c3 = ctx

    # Strictly detach fake_prev before causal shift: zero BPTT and zero fwAD tangent flow.
    f3 = fake_prev.detach().to(dtype=c3.dtype).reshape(batch_size, t_len, feat_dim)

    act = _normalize_step_mask(
        active_mask,
        batch_size,
        t_len,
        device=ctx.device,
        default_value=True,
        name="active_mask",
    )
    er = _normalize_step_mask(
        episode_reset,
        batch_size,
        t_len,
        device=ctx.device,
        default_value=False,
        name="episode_reset",
    )

    # Strictly ineligible at t == 0, every episode reset, and every inactive/BOS slot.
    eligible = torch.zeros((batch_size, t_len), device=ctx.device, dtype=torch.bool)
    eligible[:, 1:] = (~er[:, 1:]) & act[:, 1:]

    if cp_len > 1:
        is_rst = er | (~act)
        t_arange = torch.arange(t_len, device=ctx.device, dtype=torch.long).unsqueeze(0)
        rst_pos = torch.where(is_rst, t_arange, t_arange.new_full((1, 1), -1))
        last_rst, _ = torch.cummax(rst_pos, dim=1)
        pos_in_ep = t_arange - last_rst
        eligible = eligible & (pos_in_ep >= cp_len)

    if p_val >= 1.0:
        use_self = eligible
    else:
        if generator is None:
            draws = torch.rand((batch_size, t_len), device=ctx.device, dtype=torch.float32)
        else:
            gen_device = generator.device
            draws = torch.empty((batch_size, t_len), device=gen_device, dtype=torch.float32).uniform_(
                0.0, 1.0, generator=generator
            )
            if gen_device != ctx.device:
                draws = draws.to(device=ctx.device)
        use_self = eligible & (draws < p_val)

    # Out-of-place causal shift so autograd / fwAD metadata on c3 is never mutated in place.
    shifted = torch.cat((f3.new_zeros((batch_size, 1, feat_dim)), f3[:, :-1, :]), dim=1)
    c_out = torch.where(use_self.unsqueeze(-1), shifted, c3)

    if is_flat:
        out = c_out.reshape(batch_size * t_len, feat_dim)
        mask_out = use_self.reshape(batch_size * t_len)
    else:
        out = c_out
        mask_out = use_self

    if return_mask:
        return out, mask_out
    return out


@dataclass(frozen=True)
class RolloutContractionLossOutput:
    """Pure-adversarial loss decomposition for the ``clean_d_self_g`` contract.

    Attributes:
        total_loss: Combined scalar adversarial loss to minimize.
        cond_loss: Conditional critic ``D_cond`` adversarial loss term.
        man_loss: Optional unconditional manifold critic ``D_man`` loss term
            (``None`` when no manifold critic is supplied).
        cond_clean_loss: Clean-context conditional loss term. For critic steps
            this equals ``cond_loss``; for generator steps this is
            ``L_cond(D_cond(fake_g_clean | ctx_clean), dr_clean)``.
        cond_self_loss: Self-fed-context conditional loss term for generator
            steps (``L_cond(D_cond(fake_g_self | ctx_self), dr_clean)``), or
            ``None`` on critic steps because ``D_cond`` is never trained on
            self-fed pairs.
        role: Either ``"critic"`` or ``"generator"``.
    """

    total_loss: torch.Tensor
    cond_loss: torch.Tensor
    man_loss: torch.Tensor | None = None
    cond_clean_loss: torch.Tensor | None = None
    cond_self_loss: torch.Tensor | None = None
    role: str = "generator"


class CleanDSelfGLossBundle(NamedTuple):
    """Paired critic and generator outputs returned by :func:`compute_clean_d_self_g_losses`."""

    critic: RolloutContractionLossOutput
    generator: RolloutContractionLossOutput


def compute_clean_d_self_g_critic_loss(
    d_cond_real_clean: torch.Tensor,
    d_cond_fake_clean: torch.Tensor,
    cond_d_loss_fn: LossFn,
    *,
    d_man_real: torch.Tensor | None = None,
    d_man_fake_self: torch.Tensor | None = None,
    man_d_loss_fn: LossFn | None = None,
    man_weight: float = 1.0,
) -> RolloutContractionLossOutput:
    """Compute the Step 3 critic loss under the ``clean_d_self_g`` contract.

    ``D_cond`` is trained **strictly on clean context pairs**
    ``(target | ctx_clean)`` vs ``(fake_d_clean | ctx_clean)`` so corrupted
    ``(drifted_prev -> real_next)`` transitions never poison conditional scores.
    When an unconditional manifold critic ``D_man`` is supplied, it is trained
    on real targets vs self-fed fakes ``d_man_fake_self`` to detect off-manifold
    rollout drift.

    Args:
        d_cond_real_clean: ``D_cond(target | ctx_clean)`` scores.
        d_cond_fake_clean: ``D_cond(fake_d_clean.detach() | ctx_clean)`` scores.
        cond_d_loss_fn: Pure-adversarial critic loss callable
            ``(real_scores, fake_scores) -> scalar_loss`` (e.g.
            ``GANLoss("relativistic").d_loss``).
        d_man_real: Optional ``D_man(target)`` real scores.
        d_man_fake_self: Optional ``D_man(fake_d_self.detach())`` self-fed fake
            scores.
        man_d_loss_fn: Optional pure-adversarial manifold critic loss callable
            ``(real_scores, fake_scores) -> scalar_loss``.
        man_weight: Non-negative scalar weight on the ``D_man`` loss term.

    Returns:
        :class:`RolloutContractionLossOutput` with ``role="critic"`` and
        ``cond_self_loss=None``.
    """
    _validate_score_tensor("d_cond_real_clean", d_cond_real_clean)
    _validate_score_tensor("d_cond_fake_clean", d_cond_fake_clean)
    if not callable(cond_d_loss_fn):
        raise TypeError("cond_d_loss_fn must be callable")
    eff_man_weight = _check_finite_float("man_weight", man_weight, min_value=0.0)

    man_args = (d_man_real, d_man_fake_self, man_d_loss_fn)
    has_any_man = any(arg is not None for arg in man_args)
    has_all_man = all(arg is not None for arg in man_args)
    if has_any_man and not has_all_man:
        raise ValueError(
            "d_man_real, d_man_fake_self, and man_d_loss_fn must either all be "
            "provided or all be None"
        )

    cond_loss = _validate_loss_tensor(
        "cond_d_loss_fn",
        cond_d_loss_fn(d_cond_real_clean, d_cond_fake_clean),
    )

    if has_all_man:
        assert d_man_real is not None and d_man_fake_self is not None and man_d_loss_fn is not None
        _validate_score_tensor("d_man_real", d_man_real)
        _validate_score_tensor("d_man_fake_self", d_man_fake_self)
        if not callable(man_d_loss_fn):
            raise TypeError("man_d_loss_fn must be callable")
        man_loss: torch.Tensor | None = _validate_loss_tensor(
            "man_d_loss_fn",
            man_d_loss_fn(d_man_real, d_man_fake_self),
        )
        total_loss = cond_loss + eff_man_weight * man_loss if eff_man_weight > 0.0 else cond_loss
    else:
        man_loss = None
        total_loss = cond_loss

    return RolloutContractionLossOutput(
        total_loss=total_loss,
        cond_loss=cond_loss,
        man_loss=man_loss,
        cond_clean_loss=cond_loss,
        cond_self_loss=None,
        role="critic",
    )


def compute_clean_d_self_g_generator_loss(
    d_cond_real_clean: torch.Tensor,
    d_cond_fake_clean: torch.Tensor,
    d_cond_fake_self: torch.Tensor,
    cond_g_loss_fn: LossFn,
    *,
    d_man_real: torch.Tensor | None = None,
    d_man_fake_self: torch.Tensor | None = None,
    man_g_loss_fn: LossFn | None = None,
    self_g_weight: float = 1.0,
    man_weight: float = 1.0,
) -> RolloutContractionLossOutput:
    """Compute the Step 4 generator loss under the ``clean_d_self_g`` contract.

    Contracts **both** conditional transition error (via ``D_cond``) and marginal
    off-manifold error (via ``D_man``) using strictly pure-adversarial losses:

    .. math::

        \\mathcal{L}_{G,\\text{cond}}
          = \\tfrac{1}{2} L_{\\text{cond}}(D_{\\text{cond}}(\\tilde{x}_{\\text{clean}} \\mid c_{\\text{clean}}),\\, \\bar{r}_{\\text{clean}})
          + \\tfrac{1}{2} w_{\\text{self}} L_{\\text{cond}}(D_{\\text{cond}}(\\tilde{x}_{\\text{self}} \\mid c_{\\text{self}}),\\, \\bar{r}_{\\text{clean}})

    where ``dr_clean = d_cond_real_clean.detach()`` is the strictly detached
    clean relativistic anchor shared by both branches, and when ``D_man`` is
    supplied:

    .. math::

        \\mathcal{L}_{G,\\text{total}}
          = \\mathcal{L}_{G,\\text{cond}}
          + w_{\\text{man}} L_{\\text{man}}(D_{\\text{man}}(\\tilde{x}_{\\text{self}}),\\, D_{\\text{man}}(x_{\\text{real}}).\\text{detach}())

    Args:
        d_cond_real_clean: Clean conditional real scores
            ``D_cond(target | ctx_clean)``. Detached internally so neither
            reverse-mode nor forward-mode AD propagates into real scores.
        d_cond_fake_clean: ``D_cond(fake_g_clean | ctx_clean)`` scores.
        d_cond_fake_self: ``D_cond(fake_g_self | ctx_self)`` scores.
        cond_g_loss_fn: Pure-adversarial conditional generator loss callable
            ``(fake_scores, real_scores) -> scalar_loss`` (e.g.
            ``GANLoss("relativistic").g_loss``).
        d_man_real: Optional ``D_man(target)`` real scores (detached internally).
        d_man_fake_self: Optional ``D_man(fake_g_self)`` self-fed fake scores.
        man_g_loss_fn: Optional pure-adversarial manifold generator loss
            callable ``(fake_scores, real_scores) -> scalar_loss``.
        self_g_weight: Non-negative weight on the self-fed conditional term.
        man_weight: Non-negative weight on the unconditional manifold term.

    Returns:
        :class:`RolloutContractionLossOutput` with ``role="generator"``.
    """
    _validate_score_tensor("d_cond_real_clean", d_cond_real_clean)
    _validate_score_tensor("d_cond_fake_clean", d_cond_fake_clean)
    _validate_score_tensor("d_cond_fake_self", d_cond_fake_self)
    if not callable(cond_g_loss_fn):
        raise TypeError("cond_g_loss_fn must be callable")
    eff_self_weight = _check_finite_float("self_g_weight", self_g_weight, min_value=0.0)
    eff_man_weight = _check_finite_float("man_weight", man_weight, min_value=0.0)

    man_args = (d_man_real, d_man_fake_self, man_g_loss_fn)
    has_any_man = any(arg is not None for arg in man_args)
    has_all_man = all(arg is not None for arg in man_args)
    if has_any_man and not has_all_man:
        raise ValueError(
            "d_man_real, d_man_fake_self, and man_g_loss_fn must either all be "
            "provided or all be None"
        )

    # Strictly detach the clean real relativistic anchor (strips revAD grad and fwAD tangent).
    dr_cond_clean = d_cond_real_clean.detach()
    cond_clean_loss = _validate_loss_tensor(
        "cond_g_loss_fn",
        cond_g_loss_fn(d_cond_fake_clean, dr_cond_clean),
    )
    cond_self_loss = _validate_loss_tensor(
        "cond_g_loss_fn",
        cond_g_loss_fn(d_cond_fake_self, dr_cond_clean),
    )
    if eff_self_weight > 0.0:
        cond_loss = 0.5 * cond_clean_loss + (0.5 * eff_self_weight) * cond_self_loss
    else:
        cond_loss = 0.5 * cond_clean_loss

    if has_all_man:
        assert d_man_real is not None and d_man_fake_self is not None and man_g_loss_fn is not None
        _validate_score_tensor("d_man_real", d_man_real)
        _validate_score_tensor("d_man_fake_self", d_man_fake_self)
        if not callable(man_g_loss_fn):
            raise TypeError("man_g_loss_fn must be callable")
        dr_man = d_man_real.detach()
        man_loss: torch.Tensor | None = _validate_loss_tensor(
            "man_g_loss_fn",
            man_g_loss_fn(d_man_fake_self, dr_man),
        )
        total_loss = cond_loss + eff_man_weight * man_loss if eff_man_weight > 0.0 else cond_loss
    else:
        man_loss = None
        total_loss = cond_loss

    return RolloutContractionLossOutput(
        total_loss=total_loss,
        cond_loss=cond_loss,
        man_loss=man_loss,
        cond_clean_loss=cond_clean_loss,
        cond_self_loss=cond_self_loss,
        role="generator",
    )


def compute_clean_d_self_g_losses(
    *,
    d_cond_real_clean: torch.Tensor,
    d_cond_fake_clean: torch.Tensor,
    d_cond_fake_self: torch.Tensor,
    cond_d_loss_fn: LossFn,
    cond_g_loss_fn: LossFn,
    d_man_real: torch.Tensor | None = None,
    d_man_fake_self: torch.Tensor | None = None,
    man_d_loss_fn: LossFn | None = None,
    man_g_loss_fn: LossFn | None = None,
    d_cond_real_clean_for_g: torch.Tensor | None = None,
    d_cond_fake_clean_for_g: torch.Tensor | None = None,
    d_man_real_for_g: torch.Tensor | None = None,
    d_man_fake_self_for_g: torch.Tensor | None = None,
    self_g_weight: float | None = None,
    man_weight: float = 1.0,
    schedule: RolloutContractionSchedule | None = None,
) -> CleanDSelfGLossBundle:
    """Compute paired critic and generator ``clean_d_self_g`` loss outputs.

    Convenience bundle wrapper around :func:`compute_clean_d_self_g_critic_loss`
    and :func:`compute_clean_d_self_g_generator_loss`. When ``schedule`` is
    provided, enforces ``schedule.mode == "clean_d_self_g"`` and uses
    ``schedule.self_g_weight`` unless ``self_g_weight`` is explicitly passed.

    Note:
        In alternating GAN training, Step 3 updates critics with
        :func:`compute_clean_d_self_g_critic_loss` before Step 4 re-evaluates
        fresh generator fakes with :func:`compute_clean_d_self_g_generator_loss`.
        Pass ``*_for_g`` overrides when critic and generator score tensors come
        from separate forward passes.
    """
    if schedule is not None:
        if not isinstance(schedule, RolloutContractionSchedule):
            raise TypeError(
                "schedule must be a RolloutContractionSchedule or None, "
                f"got {type(schedule).__name__}"
            )
        if schedule.mode != "clean_d_self_g":
            raise ValueError(
                "compute_clean_d_self_g_losses requires schedule.mode == 'clean_d_self_g', "
                f"got {schedule.mode!r}"
            )
        eff_self_weight = schedule.self_g_weight if self_g_weight is None else self_g_weight
    else:
        eff_self_weight = 1.0 if self_g_weight is None else self_g_weight

    critic_out = compute_clean_d_self_g_critic_loss(
        d_cond_real_clean,
        d_cond_fake_clean,
        cond_d_loss_fn,
        d_man_real=d_man_real,
        d_man_fake_self=d_man_fake_self,
        man_d_loss_fn=man_d_loss_fn,
        man_weight=man_weight,
    )

    g_cond_real = (
        d_cond_real_clean_for_g if d_cond_real_clean_for_g is not None else d_cond_real_clean
    )
    g_cond_fake_clean = (
        d_cond_fake_clean_for_g if d_cond_fake_clean_for_g is not None else d_cond_fake_clean
    )
    g_man_real = d_man_real_for_g if d_man_real_for_g is not None else d_man_real
    g_man_fake_self = (
        d_man_fake_self_for_g if d_man_fake_self_for_g is not None else d_man_fake_self
    )

    gen_out = compute_clean_d_self_g_generator_loss(
        g_cond_real,
        g_cond_fake_clean,
        d_cond_fake_self,
        cond_g_loss_fn,
        d_man_real=g_man_real,
        d_man_fake_self=g_man_fake_self,
        man_g_loss_fn=man_g_loss_fn,
        self_g_weight=eff_self_weight,
        man_weight=man_weight,
    )
    return CleanDSelfGLossBundle(critic=critic_out, generator=gen_out)


class CausalSelfFeedContraction(nn.Module):
    """Lightweight, zero-norm ``nn.Module`` wrapper for causal self-feeding contraction.

    Holds zero trainable parameters and zero registered buffers. Declares
    ``_fwad_path_is_attn_free = True`` so ParticleGAN ``unified_v22`` ``fwAD``
    inspection confirms zero attention, normalization, or softmax ops on the
    forward path.

    In ``eval()`` mode (``self.training == False``) or when
    ``schedule.mode == "off"``, :meth:`forward` returns ``ctx`` unchanged (with
    an all-``False`` mask if ``return_mask=True``), since evaluation rollouts
    execute step-by-step causally rather than mixing teacher-forced chunks.
    """

    _fwad_path_is_attn_free: bool = True

    def __init__(self, schedule: RolloutContractionSchedule | None = None) -> None:
        super().__init__()
        if schedule is None:
            schedule = RolloutContractionSchedule()
        if not isinstance(schedule, RolloutContractionSchedule):
            raise TypeError(
                "schedule must be a RolloutContractionSchedule or None, "
                f"got {type(schedule).__name__}"
            )
        self.schedule = schedule

    def self_feed_prob(self, step: int) -> float:
        """Return the scheduled self-feeding probability at ``step``."""
        return self.schedule.prob(step)

    def should_run(self, step: int) -> bool:
        """Return whether self-feeding contraction is scheduled on ``step``."""
        return self.schedule.is_active(step)

    def forward(
        self,
        ctx: torch.Tensor,
        fake_prev: torch.Tensor,
        *,
        step: int | None = None,
        active_mask: torch.Tensor | None = None,
        episode_reset: torch.Tensor | None = None,
        seq_len: int | None = None,
        p_self: float | None = None,
        clean_prefix_len: int | None = None,
        generator: torch.Generator | None = None,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Build a causally self-fed context according to ``self.schedule``.

        When ``p_self`` is omitted, uses ``self.self_feed_prob(step)`` if
        ``step`` is given and active on the disjoint phase schedule (else
        ``0.0``), or ``self.schedule.max_p_self`` if ``step`` is ``None``.
        Disabled automatically in ``eval()`` mode or when
        ``self.schedule.mode == "off"``.
        """
        eff_cp = (
            self.schedule.clean_prefix_len if clean_prefix_len is None else clean_prefix_len
        )
        if not self.training or self.schedule.mode == "off":
            eff_p = 0.0
        elif p_self is not None:
            eff_p = p_self
        elif step is not None:
            eff_p = self.self_feed_prob(step) if self.should_run(step) else 0.0
        else:
            eff_p = self.schedule.max_p_self

        return build_causal_self_fed_context(
            ctx,
            fake_prev,
            active_mask=active_mask,
            episode_reset=episode_reset,
            seq_len=seq_len,
            p_self=eff_p,
            clean_prefix_len=eff_cp,
            generator=generator,
            return_mask=return_mask,
        )

    def critic_loss(
        self,
        d_cond_real_clean: torch.Tensor,
        d_cond_fake_clean: torch.Tensor,
        cond_d_loss_fn: LossFn,
        *,
        d_man_real: torch.Tensor | None = None,
        d_man_fake_self: torch.Tensor | None = None,
        man_d_loss_fn: LossFn | None = None,
        man_weight: float = 1.0,
    ) -> RolloutContractionLossOutput:
        """Delegate to :func:`compute_clean_d_self_g_critic_loss`."""
        if self.schedule.mode != "clean_d_self_g":
            raise ValueError(
                "critic_loss requires schedule.mode == 'clean_d_self_g', "
                f"got {self.schedule.mode!r}"
            )
        return compute_clean_d_self_g_critic_loss(
            d_cond_real_clean,
            d_cond_fake_clean,
            cond_d_loss_fn,
            d_man_real=d_man_real,
            d_man_fake_self=d_man_fake_self,
            man_d_loss_fn=man_d_loss_fn,
            man_weight=man_weight,
        )

    def generator_loss(
        self,
        d_cond_real_clean: torch.Tensor,
        d_cond_fake_clean: torch.Tensor,
        d_cond_fake_self: torch.Tensor,
        cond_g_loss_fn: LossFn,
        *,
        d_man_real: torch.Tensor | None = None,
        d_man_fake_self: torch.Tensor | None = None,
        man_g_loss_fn: LossFn | None = None,
        self_g_weight: float | None = None,
        man_weight: float = 1.0,
    ) -> RolloutContractionLossOutput:
        """Delegate to :func:`compute_clean_d_self_g_generator_loss`."""
        if self.schedule.mode != "clean_d_self_g":
            raise ValueError(
                "generator_loss requires schedule.mode == 'clean_d_self_g', "
                f"got {self.schedule.mode!r}"
            )
        eff_sg_weight = (
            self.schedule.self_g_weight if self_g_weight is None else self_g_weight
        )
        return compute_clean_d_self_g_generator_loss(
            d_cond_real_clean,
            d_cond_fake_clean,
            d_cond_fake_self,
            cond_g_loss_fn,
            d_man_real=d_man_real,
            d_man_fake_self=d_man_fake_self,
            man_g_loss_fn=man_g_loss_fn,
            self_g_weight=eff_sg_weight,
            man_weight=man_weight,
        )
