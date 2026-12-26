"""Vectorized causal decay-reset linear recurrence scans and Hebbian memory scan.

Provides two domain-agnostic, zero-norm, zero-softmax causal scan primitives:

1. :func:`causal_decay_reset_scan` (with sequential reference
   :func:`causal_decay_reset_scan_sequential`): an exact :math:`O(\\log_2 T)`
   Hillis-Steele associative doubling scan for arbitrary scalar, per-channel, or
   time-varying decays ``d in [0, 1]`` over arbitrary state shapes ``[B, T, *S]``
   with ``episode_reset``, ``active_mask``, optional ``init_state``, and optional
   EMA scaling ``(1 - d) * inputs``. Uses no ``log``/``exp`` and no ``cumprod``
   division, so boundary decays ``0.0`` and ``1.0`` stay exact and finite in
   forward, reverse-mode AD, and float64 forward-mode AD (``fwAD``).

2. :func:`scan_hebbian_stream_memory` (with sequential reference
   :func:`scan_hebbian_stream_memory_sequential`, state pack/unpack helpers
   :func:`pack_hebbian_memory_state` / :func:`unpack_hebbian_memory_state`, and
   module wrapper :class:`CausalDecayResetMemoryScan`): a fused ``[B, T, T]``
   ``torch.bmm`` power-kernel specialization for outer-product Hebbian stream
   memory that avoids materializing ``[B, T, d_mem, d_mem]`` tensors while
   preserving exact reset isolation, ``step_count0 == 0`` guards, multi-chunk
   lane-state carry, and ``fwAD`` exactness.
"""
from __future__ import annotations

from collections.abc import Sequence
import math

import torch
import torch.nn.functional as F
from torch import nn


def _check_positive_int(name: str, value: int, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _check_unit_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value!r}")
    return out


def _resolve_scan_dtype(*tensors: torch.Tensor | float | None) -> torch.dtype:
    for item in tensors:
        if isinstance(item, torch.Tensor) and item.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _normalize_episode_reset(
    episode_reset: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor | None:
    if episode_reset is None:
        return None
    if not isinstance(episode_reset, torch.Tensor) or episode_reset.dtype != torch.bool:
        raise ValueError(
            f"episode_reset must be a BoolTensor of shape ({batch_size}, {seq_len}) "
            f"or ({batch_size}, {seq_len}, 1)"
        )
    if tuple(episode_reset.shape) == (batch_size, seq_len):
        rst = episode_reset
    elif tuple(episode_reset.shape) == (batch_size, seq_len, 1):
        rst = episode_reset.squeeze(-1)
    else:
        raise ValueError(
            f"episode_reset shape {tuple(episode_reset.shape)} does not match "
            f"({batch_size}, {seq_len}) or ({batch_size}, {seq_len}, 1)"
        )
    return rst.to(device=device)


def _normalize_active_mask(
    active_mask: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor | None:
    if active_mask is None:
        return None
    if not isinstance(active_mask, torch.Tensor):
        raise ValueError(
            f"active_mask must be a BoolTensor or floating tensor of shape "
            f"({batch_size}, {seq_len}) or ({batch_size}, {seq_len}, 1)"
        )
    if tuple(active_mask.shape) == (batch_size, seq_len):
        raw = active_mask
    elif tuple(active_mask.shape) == (batch_size, seq_len, 1):
        raw = active_mask.squeeze(-1)
    else:
        raise ValueError(
            f"active_mask shape {tuple(active_mask.shape)} does not match "
            f"({batch_size}, {seq_len}) or ({batch_size}, {seq_len}, 1)"
        )
    if raw.dtype == torch.bool:
        return raw.to(device=device)
    if raw.is_floating_point():
        return raw.detach().to(device=device) >= 0.5
    raise ValueError(
        f"active_mask must be a BoolTensor or floating tensor, got dtype={raw.dtype}"
    )


def _validate_scan_inputs(
    inputs: torch.Tensor,
    decay: float | torch.Tensor,
    *,
    episode_reset: torch.Tensor | None,
    active_mask: torch.Tensor | None,
    init_state: torch.Tensor | None,
    ema: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.dtype,
]:
    if not isinstance(inputs, torch.Tensor) or inputs.ndim < 2 or inputs.shape[0] < 1:
        raise ValueError("inputs must be a floating tensor with shape [B, T, *S] and B >= 1")
    if not inputs.is_floating_point():
        raise ValueError(f"inputs must be a floating-point tensor, got dtype={inputs.dtype}")
    if not isinstance(ema, bool):
        raise ValueError(f"ema must be a boolean, got {ema!r}")

    bsz = int(inputs.shape[0])
    t_len = int(inputs.shape[1])
    state_shape = tuple(inputs.shape[2:])
    dev = inputs.device

    if init_state is not None:
        if not isinstance(init_state, torch.Tensor) or not init_state.is_floating_point():
            raise ValueError("init_state must be a floating-point tensor")
        expected_init = (bsz, *state_shape)
        if tuple(init_state.shape) != expected_init:
            raise ValueError(
                f"init_state shape {tuple(init_state.shape)} does not match expected {expected_init}"
            )

    if isinstance(decay, torch.Tensor):
        if not decay.is_floating_point():
            raise ValueError(f"decay tensor must be floating-point, got dtype={decay.dtype}")
    else:
        _check_unit_float("decay", decay)

    scan_dtype = _resolve_scan_dtype(inputs, decay, init_state)
    rst = _normalize_episode_reset(episode_reset, bsz, t_len, dev)
    act = _normalize_active_mask(active_mask, bsz, t_len, dev)

    u_f = inputs.to(device=dev, dtype=scan_dtype)
    if isinstance(decay, torch.Tensor):
        d_raw = decay.to(device=dev, dtype=scan_dtype)
    else:
        d_raw = torch.tensor(float(decay), device=dev, dtype=scan_dtype)

    try:
        d_full = torch.broadcast_to(d_raw, inputs.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"decay with shape {tuple(d_raw.shape)} cannot broadcast to inputs shape {tuple(inputs.shape)}"
        ) from exc

    h0 = init_state.to(device=dev, dtype=scan_dtype) if init_state is not None else None
    return u_f, d_full, rst, act, h0, scan_dtype


def causal_decay_reset_scan(
    inputs: torch.Tensor,
    decay: float | torch.Tensor,
    *,
    episode_reset: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    ema: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized exact causal decay-reset linear recurrence scan over ``[B, T, *S]``.

    Computes the recurrence for ``t = 0 .. T - 1``:

    .. code-block:: text

        h_prev = 0                         if episode_reset[b, t] else h_{t-1}
        u_eff  = (1 - d_{b,t}) * inputs_t  if ema                 else inputs_t
        h_t    = d_{b,t} * h_prev + u_eff  if active_mask[b, t]   else h_prev

    with ``h_{-1} = init_state`` (zeros if ``None``).

    Implemented via an exact :math:`O(\\log_2 T)` Hillis-Steele associative
    doubling scan over affine maps ``(a_t, b_t)`` with autocast disabled inside
    the recurrence (``float64`` if ``inputs``, ``decay``, or ``init_state`` is
    ``float64``, else ``float32``). Avoids ``log``/``exp`` and ``cumprod``
    division so ``decay = 0.0`` and ``decay = 1.0`` remain exact and finite in
    forward, reverse-mode AD, and float64 ``fwAD``.

    Args:
        inputs: Input sequence ``[B, T, *S]`` (arbitrary state shape ``*S``).
        decay: Scalar float in ``[0, 1]`` or tensor broadcastable to
            ``[B, T, *S]`` (scalar, per-channel ``[C]``, or time-varying).
        episode_reset: Optional ``BoolTensor`` of shape ``[B, T]`` or
            ``[B, T, 1]``; ``True`` zeroes carried state before step ``t``.
        active_mask: Optional ``BoolTensor`` (or floating tensor thresholded at
            ``>= 0.5``) of shape ``[B, T]`` or ``[B, T, 1]``; ``False`` skips
            the update at step ``t`` while holding state constant unless
            ``episode_reset[b, t]`` is ``True``.
        init_state: Optional initial carry ``[B, *S]`` (``None`` means zeros).
        ema: When ``True``, scales ``inputs`` by ``(1 - decay)`` before update.

    Returns:
        ``(states, final_state)`` where ``states`` has shape ``[B, T, *S]`` and
        ``final_state`` has shape ``[B, *S]``.
    """
    dev = inputs.device if isinstance(inputs, torch.Tensor) else torch.device("cpu")
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        u_f, a, rst, act, h0, scan_dtype = _validate_scan_inputs(
            inputs,
            decay,
            episode_reset=episode_reset,
            active_mask=active_mask,
            init_state=init_state,
            ema=ema,
        )
        bsz = int(u_f.shape[0])
        t_len = int(u_f.shape[1])
        state_shape = tuple(u_f.shape[2:])

        if t_len == 0:
            final_state = (
                h0
                if h0 is not None
                else torch.zeros((bsz, *state_shape), device=dev, dtype=scan_dtype)
            )
            return u_f, final_state

        b = (1.0 - a) * u_f if ema else u_f
        mask_shape = (bsz, t_len) + (1,) * len(state_shape)

        if act is not None:
            act_m = act.view(mask_shape)
            a = torch.where(act_m, a, torch.ones_like(a))
            b = torch.where(act_m, b, torch.zeros_like(b))

        if rst is not None:
            rst_m = rst.view(mask_shape)
            a = torch.where(rst_m, torch.zeros_like(a), a)

        # Hillis-Steele associative composition of affine maps (a_t, b_t):
        # (a_hi, b_hi) o (a_lo, b_lo) = (a_hi * a_lo, a_hi * b_lo + b_hi).
        shift = 1
        while shift < t_len:
            a_hi = a[:, shift:]
            a_lo = a[:, :-shift]
            b_hi = b[:, shift:]
            b_lo = b[:, :-shift]
            a = torch.cat((a[:, :shift], a_hi * a_lo), dim=1)
            b = torch.cat((b[:, :shift], a_hi * b_lo + b_hi), dim=1)
            shift <<= 1

        if h0 is not None:
            states = a * h0.unsqueeze(1) + b
        elif t_len == 1:
            # Keep `a` connected with exact 0.0 weight for T==1 parity with sequential revAD/fwAD.
            states = a * torch.zeros_like(b) + b
        else:
            states = b

        final_state = states[:, -1]
        return states, final_state


def causal_decay_reset_scan_sequential(
    inputs: torch.Tensor,
    decay: float | torch.Tensor,
    *,
    episode_reset: torch.Tensor | None = None,
    active_mask: torch.Tensor | None = None,
    init_state: torch.Tensor | None = None,
    ema: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential reference for :func:`causal_decay_reset_scan`."""
    dev = inputs.device if isinstance(inputs, torch.Tensor) else torch.device("cpu")
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        u_f, d_full, rst, act, h0, scan_dtype = _validate_scan_inputs(
            inputs,
            decay,
            episode_reset=episode_reset,
            active_mask=active_mask,
            init_state=init_state,
            ema=ema,
        )
        bsz = int(u_f.shape[0])
        t_len = int(u_f.shape[1])
        state_shape = tuple(u_f.shape[2:])

        h = (
            h0
            if h0 is not None
            else torch.zeros((bsz, *state_shape), device=dev, dtype=scan_dtype)
        )
        if t_len == 0:
            return u_f, h

        zero_h = torch.zeros((bsz, *state_shape), device=dev, dtype=scan_dtype)
        step_mask_shape = (bsz,) + (1,) * len(state_shape)
        outputs: list[torch.Tensor] = []

        for t in range(t_len):
            h_prev = (
                torch.where(rst[:, t].view(step_mask_shape), zero_h, h)
                if rst is not None
                else h
            )
            d_t = d_full[:, t]
            u_t = (1.0 - d_t) * u_f[:, t] if ema else u_f[:, t]
            h_upd = d_t * h_prev + u_t
            h = (
                torch.where(act[:, t].view(step_mask_shape), h_upd, h_prev)
                if act is not None
                else h_upd
            )
            outputs.append(h)

        states = torch.stack(outputs, dim=1)
        return states, h


def hebbian_memory_state_dim(mem_dim: int) -> int:
    """Return packed lane state width ``mem_dim * mem_dim + mem_dim + 1``."""
    d_mem = _check_positive_int("mem_dim", mem_dim, minimum=1)
    return d_mem * d_mem + d_mem + 1


def pack_hebbian_memory_state(
    mat: torch.Tensor,
    prev_key: torch.Tensor,
    step_count: torch.Tensor,
) -> torch.Tensor:
    """Pack ``(mat [B, D, D], prev_key [B, D], step_count [B, 1])`` into ``[B, D*D + D + 1]``."""
    if not isinstance(mat, torch.Tensor) or mat.ndim != 3 or mat.shape[0] < 1:
        raise ValueError("mat must be a floating tensor of shape [B, D, D] with B >= 1, D >= 1")
    if not mat.is_floating_point():
        raise ValueError(f"mat must be a floating-point tensor, got dtype={mat.dtype}")
    bsz, d_rows, d_cols = int(mat.shape[0]), int(mat.shape[1]), int(mat.shape[2])
    if d_rows < 1 or d_rows != d_cols:
        raise ValueError(f"mat must be square with D >= 1, got shape {tuple(mat.shape)}")
    d_mem = d_rows

    if not isinstance(prev_key, torch.Tensor) or tuple(prev_key.shape) != (bsz, d_mem):
        raise ValueError(
            f"prev_key must have shape ({bsz}, {d_mem}), got "
            f"{tuple(prev_key.shape) if isinstance(prev_key, torch.Tensor) else type(prev_key)}"
        )
    if not prev_key.is_floating_point():
        raise ValueError(f"prev_key must be a floating-point tensor, got dtype={prev_key.dtype}")

    if not isinstance(step_count, torch.Tensor):
        raise ValueError(f"step_count must be a Tensor of shape ({bsz}, 1) or ({bsz},)")
    if tuple(step_count.shape) == (bsz, 1):
        sc = step_count
    elif tuple(step_count.shape) == (bsz,):
        sc = step_count.unsqueeze(-1)
    else:
        raise ValueError(
            f"step_count shape {tuple(step_count.shape)} does not match ({bsz}, 1) or ({bsz},)"
        )
    if sc.dtype == torch.bool:
        raise ValueError("step_count cannot be a BoolTensor")

    dev = mat.device
    dt = mat.dtype
    return torch.cat(
        (
            mat.reshape(bsz, d_mem * d_mem),
            prev_key.to(device=dev, dtype=dt),
            sc.to(device=dev, dtype=dt),
        ),
        dim=-1,
    )


def unpack_hebbian_memory_state(
    state: torch.Tensor,
    mem_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack ``[B, mem_dim*mem_dim + mem_dim + 1]`` into ``(mat, prev_key, step_count)``."""
    d_mem = _check_positive_int("mem_dim", mem_dim, minimum=1)
    expected_dim = hebbian_memory_state_dim(d_mem)
    if not isinstance(state, torch.Tensor) or state.ndim != 2 or state.shape[0] < 1:
        raise ValueError(f"state must be a floating tensor of shape [B, {expected_dim}] with B >= 1")
    if not state.is_floating_point():
        raise ValueError(f"state must be a floating-point tensor, got dtype={state.dtype}")
    if int(state.shape[1]) != expected_dim:
        raise ValueError(
            f"state trailing dim {int(state.shape[1])} != expected {expected_dim} for mem_dim={d_mem}"
        )
    bsz = int(state.shape[0])
    m_size = d_mem * d_mem
    mat = state[:, :m_size].reshape(bsz, d_mem, d_mem)
    prev_key = state[:, m_size : m_size + d_mem]
    step_count = state[:, m_size + d_mem : m_size + d_mem + 1]
    return mat, prev_key, step_count


def _prepare_hebbian_inputs(
    keys: torch.Tensor,
    values: torch.Tensor,
    decay: float | torch.Tensor,
    *,
    active_mask: torch.Tensor | None,
    episode_reset: torch.Tensor | None,
    init_lane_state: torch.Tensor | None,
    ema: bool,
    detach_state: bool,
    disable_memory: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.dtype,
]:
    if not isinstance(keys, torch.Tensor) or keys.ndim != 3 or keys.shape[0] < 1 or keys.shape[2] < 1:
        raise ValueError("keys must be a floating tensor with shape [B, T, d_mem], B >= 1, d_mem >= 1")
    if not keys.is_floating_point():
        raise ValueError(f"keys must be a floating-point tensor, got dtype={keys.dtype}")
    if not isinstance(values, torch.Tensor) or tuple(values.shape) != tuple(keys.shape):
        raise ValueError(
            f"values must match keys shape {tuple(keys.shape)}, got "
            f"{tuple(values.shape) if isinstance(values, torch.Tensor) else type(values)}"
        )
    if not values.is_floating_point():
        raise ValueError(f"values must be a floating-point tensor, got dtype={values.dtype}")
    if not isinstance(ema, bool):
        raise ValueError(f"ema must be a boolean, got {ema!r}")
    if not isinstance(detach_state, bool):
        raise ValueError(f"detach_state must be a boolean, got {detach_state!r}")
    if not isinstance(disable_memory, bool):
        raise ValueError(f"disable_memory must be a boolean, got {disable_memory!r}")

    bsz, t_len, d_mem = int(keys.shape[0]), int(keys.shape[1]), int(keys.shape[2])
    dev = keys.device

    if isinstance(decay, torch.Tensor):
        if not decay.is_floating_point():
            raise ValueError(f"decay tensor must be floating-point, got dtype={decay.dtype}")
    else:
        _check_unit_float("decay", decay)

    scan_dtype = _resolve_scan_dtype(keys, values, decay, init_lane_state)

    if isinstance(decay, torch.Tensor):
        d_raw = decay.to(device=dev, dtype=scan_dtype)
        if d_raw.ndim == 0:
            decay_1d = d_raw.expand(d_mem)
        elif d_raw.ndim == 1 and int(d_raw.shape[0]) == 1:
            decay_1d = d_raw.expand(d_mem)
        elif d_raw.ndim == 1 and int(d_raw.shape[0]) == d_mem:
            decay_1d = d_raw
        else:
            raise ValueError(
                f"decay tensor must have shape (), (1,), or ({d_mem},), got {tuple(d_raw.shape)}"
            )
    else:
        decay_1d = torch.full((d_mem,), float(decay), device=dev, dtype=scan_dtype)

    act_opt = _normalize_active_mask(active_mask, bsz, t_len, dev)
    act = (
        act_opt
        if act_opt is not None
        else torch.ones((bsz, t_len), device=dev, dtype=torch.bool)
    )
    er_opt = _normalize_episode_reset(episode_reset, bsz, t_len, dev)
    is_reset = (~act) | er_opt if er_opt is not None else (~act)

    if init_lane_state is None:
        mat0 = torch.zeros((bsz, d_mem, d_mem), device=dev, dtype=scan_dtype)
        prev_key0 = torch.zeros((bsz, d_mem), device=dev, dtype=scan_dtype)
        step_count0 = torch.zeros((bsz, 1), device=dev, dtype=scan_dtype)
    else:
        expected_dim = hebbian_memory_state_dim(d_mem)
        if (
            not isinstance(init_lane_state, torch.Tensor)
            or tuple(init_lane_state.shape) != (bsz, expected_dim)
        ):
            raise ValueError(
                f"init_lane_state must have shape ({bsz}, {expected_dim}), got "
                f"{tuple(init_lane_state.shape) if isinstance(init_lane_state, torch.Tensor) else type(init_lane_state)}"
            )
        state_in = init_lane_state.detach() if detach_state else init_lane_state
        mat0, prev_key0, step_count0 = unpack_hebbian_memory_state(
            state_in.to(device=dev, dtype=scan_dtype),
            d_mem,
        )

    k_f = keys.to(device=dev, dtype=scan_dtype)
    v_f = values.to(device=dev, dtype=scan_dtype)
    return k_f, v_f, decay_1d, act, is_reset, mat0, prev_key0, step_count0, scan_dtype


def _safe_nonneg_pow(
    base: torch.Tensor,
    exp_nonneg: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute ``base ** exp_nonneg`` for integer ``exp_nonneg >= 0``.

    Branches ``exp_nonneg == 0`` to exact constant ``1.0`` before ``.pow(...)``
    so that even at ``base == 0.0``, 1st-order ``revAD``, 2nd-order ``revAD``
    (``create_graph=True``), and ``fwAD`` avoid ``0.0 ** (-1)`` singularities.
    """
    is_zero = exp_nonneg <= 0
    safe_exp = exp_nonneg.clamp(min=1).to(dtype=dtype)
    pow_val = base.pow(safe_exp)
    one = torch.ones((), device=base.device, dtype=dtype)
    return torch.where(is_zero, one, pow_val)


def scan_hebbian_stream_memory(
    keys: torch.Tensor,
    values: torch.Tensor,
    decay: float | torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    episode_reset: torch.Tensor | None = None,
    init_lane_state: torch.Tensor | None = None,
    ema: bool = True,
    detach_state: bool = True,
    disable_memory: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``[B, T, T]`` ``torch.bmm`` causal decay-reset Hebbian stream-memory scan.

    Avoids materializing ``[B, T, d_mem, d_mem]`` fast-weight matrices by
    forming the exact segment-isolated power-kernel ``W[b, i, t, s]`` with
    ``delta_c = (c_step[:, :, None] - c_step[:, None, :]).clamp(min=0)``
    applied before ``.pow(...)``, ensuring exact finite ``revAD`` and float64
    ``fwAD`` derivatives even at ``decay = 0.0`` and ``decay = 1.0``.

    Inactive steps (``~active_mask``) trigger a reset (``is_reset = (~act) | er``)
    and emit zero readout, matching the exact episode-boundary contract of
    stream-memory scans. ``step_count0 == 0`` suppresses writing
    ``outer(v_0, prev_key0)`` even when ``prev_key0`` is nonzero.

    Args:
        keys: Projected key sequence ``[B, T, d_mem]``.
        values: Projected value sequence ``[B, T, d_mem]``.
        decay: Scalar float in ``[0, 1]`` or tensor of shape ``()``, ``[1]``,
            or ``[d_mem]``.
        active_mask: Optional ``BoolTensor`` (or floating tensor ``>= 0.5``) of
            shape ``[B, T]`` or ``[B, T, 1]``. Defaults to all active.
        episode_reset: Optional ``BoolTensor`` of shape ``[B, T]`` or
            ``[B, T, 1]``. Defaults to all ``False``.
        init_lane_state: Optional packed lane state
            ``[B, d_mem * d_mem + d_mem + 1]`` containing
            ``(mat0, prev_key0, step_count0)``. ``None`` starts from zeros.
        ema: When ``True`` (default), uses EMA update
            ``d * mat + (1 - d) * outer(v_t, prev_key)``; when ``False``, uses
            unscaled ``d * mat + outer(v_t, prev_key)``.
        detach_state: When ``True`` (default), detaches ``init_lane_state`` and
            ``final_lane_state`` across chunks (truncated carry).
        disable_memory: When ``True``, returns exact ``0.0`` readout and exact
            ``0.0`` final state.

    Returns:
        ``(mem_ctx, final_lane_state)`` where ``mem_ctx`` has shape
        ``[B, T, 2 * d_mem]`` (concatenated ``[recalled, diff]``) and
        ``final_lane_state`` has shape ``[B, d_mem * d_mem + d_mem + 1]``.
    """
    dev = keys.device if isinstance(keys, torch.Tensor) else torch.device("cpu")
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        (
            k_f,
            v_f,
            decay_1d,
            act,
            is_reset,
            mat0,
            prev_key0,
            step_count0,
            scan_dtype,
        ) = _prepare_hebbian_inputs(
            keys,
            values,
            decay,
            active_mask=active_mask,
            episode_reset=episode_reset,
            init_lane_state=init_lane_state,
            ema=ema,
            detach_state=detach_state,
            disable_memory=disable_memory,
        )
        bsz, t_len, d_mem = int(k_f.shape[0]), int(k_f.shape[1]), int(k_f.shape[2])

        if disable_memory:
            empty_out = torch.zeros((bsz, t_len, 2 * d_mem), device=dev, dtype=scan_dtype)
            zero_state = torch.zeros(
                (bsz, hebbian_memory_state_dim(d_mem)), device=dev, dtype=scan_dtype
            )
            return empty_out, zero_state

        if t_len == 0:
            empty_ctx = torch.zeros((bsz, 0, 2 * d_mem), device=dev, dtype=scan_dtype)
            packed0 = pack_hebbian_memory_state(mat0, prev_key0, step_count0)
            return empty_ctx, (packed0.detach() if detach_state else packed0)

        # Exact entering prev_key and has_prev after any reset at step t.
        if t_len == 1:
            raw_prev_key = prev_key0.unsqueeze(1)
            raw_has_prev = step_count0 > 0.5
        else:
            raw_prev_key = torch.cat((prev_key0.unsqueeze(1), k_f[:, :-1, :]), dim=1)
            raw_has_prev = torch.cat((step_count0 > 0.5, act[:, :-1]), dim=1)

        has_prev = raw_has_prev & (~is_reset) & act  # [B, T]
        prev_key_in = torch.where(
            has_prev.unsqueeze(-1), raw_prev_key, torch.zeros_like(raw_prev_key)
        )

        # Segment IDs (increment on every reset) and write counts (only steps that write).
        seg_id = is_reset.to(dtype=torch.long).cumsum(dim=1)  # [B, T]
        c_step = has_prev.to(dtype=torch.long).cumsum(dim=1)  # [B, T]

        t_idx = torch.arange(t_len, device=dev, dtype=torch.long)
        causal_tri = t_idx.unsqueeze(1) >= t_idx.unsqueeze(0)  # [T, T], s <= t
        same_seg = seg_id.unsqueeze(2) == seg_id.unsqueeze(1)  # [B, T, T]
        valid_pair = causal_tri.unsqueeze(0) & same_seg & has_prev.unsqueeze(1)  # [B, T, T]

        # Clamp exponent >= 0 BEFORE .pow(...) so decay == 0.0 never produces 0^(-k) = inf.
        delta_c = (c_step.unsqueeze(2) - c_step.unsqueeze(1)).clamp(min=0)  # [B, T, T]
        write_scale_1d = (1.0 - decay_1d) if ema else torch.ones_like(decay_1d)
        inv_sqrt_d = 1.0 / math.sqrt(float(d_mem))

        decay_pow = _safe_nonneg_pow(
            decay_1d.view(1, d_mem, 1, 1),
            delta_c.unsqueeze(1),
            scan_dtype,
        )  # [B, d_mem, T, T]
        w_decay = torch.where(
            valid_pair.unsqueeze(1),
            decay_pow * write_scale_1d.view(1, d_mem, 1, 1),
            torch.zeros_like(decay_pow),
        )

        # Initial mat0 survival weight: survives to t iff no reset occurred in 0..t.
        init_pow = _safe_nonneg_pow(
            decay_1d.view(1, 1, d_mem),
            c_step.unsqueeze(-1),
            scan_dtype,
        )  # [B, T, d_mem]
        init_weight = torch.where(
            (seg_id == 0).unsqueeze(-1), init_pow, torch.zeros_like(init_pow)
        )

        # Fused readout without materializing [B, T, d_mem, d_mem].
        init_recalled = init_weight * torch.bmm(k_f, mat0.transpose(1, 2))  # [B, T, d_mem]
        dot_kp = torch.bmm(k_f, prev_key_in.transpose(1, 2))  # [B, T, T]
        dot_kp = torch.where(valid_pair, dot_kp, torch.zeros_like(dot_kp))

        w_eff = (w_decay * dot_kp.unsqueeze(1)).reshape(bsz * d_mem, t_len, t_len)
        v_flat = v_f.transpose(1, 2).reshape(bsz * d_mem, t_len, 1)
        dyn_recalled = (
            torch.bmm(w_eff, v_flat).reshape(bsz, d_mem, t_len).transpose(1, 2)
        )  # [B, T, d_mem]

        recalled = torch.tanh((init_recalled + dyn_recalled) * inv_sqrt_d)
        diff = torch.where(has_prev.unsqueeze(-1), k_f - prev_key_in, torch.zeros_like(k_f))
        raw_ctx = torch.cat((recalled, diff), dim=-1)
        mem_ctx_seq = torch.where(act.unsqueeze(-1), raw_ctx, torch.zeros_like(raw_ctx))

        # Exact final lane state at t = T - 1.
        w_last = w_decay[:, :, -1, :]  # [B, d_mem, T]
        wv_last = w_last * v_f.transpose(1, 2)  # [B, d_mem, T]
        mat_final = init_weight[:, -1, :].unsqueeze(-1) * mat0 + torch.bmm(
            wv_last, prev_key_in
        )  # [B, d_mem, d_mem]
        prev_key_final = torch.where(
            act[:, -1:], k_f[:, -1, :], torch.zeros_like(prev_key0)
        )
        last_seg = seg_id[:, -1:]  # [B, 1]
        seg_act_count = (
            ((seg_id == last_seg) & act).to(dtype=scan_dtype).sum(dim=1, keepdim=True)
        )
        step_count_final = torch.where(
            last_seg == 0, step_count0 + seg_act_count, seg_act_count
        )

        final_state = pack_hebbian_memory_state(mat_final, prev_key_final, step_count_final)
        return mem_ctx_seq, (final_state.detach() if detach_state else final_state)


def scan_hebbian_stream_memory_sequential(
    keys: torch.Tensor,
    values: torch.Tensor,
    decay: float | torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    episode_reset: torch.Tensor | None = None,
    init_lane_state: torch.Tensor | None = None,
    ema: bool = True,
    detach_state: bool = True,
    disable_memory: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential ``for t in range(T)`` reference for :func:`scan_hebbian_stream_memory`."""
    dev = keys.device if isinstance(keys, torch.Tensor) else torch.device("cpu")
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        (
            k_f,
            v_f,
            decay_1d,
            act,
            is_reset,
            mat,
            prev_key,
            step_count,
            scan_dtype,
        ) = _prepare_hebbian_inputs(
            keys,
            values,
            decay,
            active_mask=active_mask,
            episode_reset=episode_reset,
            init_lane_state=init_lane_state,
            ema=ema,
            detach_state=detach_state,
            disable_memory=disable_memory,
        )
        bsz, t_len, d_mem = int(k_f.shape[0]), int(k_f.shape[1]), int(k_f.shape[2])

        if disable_memory:
            empty_out = torch.zeros((bsz, t_len, 2 * d_mem), device=dev, dtype=scan_dtype)
            zero_state = torch.zeros(
                (bsz, hebbian_memory_state_dim(d_mem)), device=dev, dtype=scan_dtype
            )
            return empty_out, zero_state

        if t_len == 0:
            empty_ctx = torch.zeros((bsz, 0, 2 * d_mem), device=dev, dtype=scan_dtype)
            packed0 = pack_hebbian_memory_state(mat, prev_key, step_count)
            return empty_ctx, (packed0.detach() if detach_state else packed0)

        decay_v = decay_1d.view(1, d_mem, 1)
        write_scale_v = (1.0 - decay_v) if ema else torch.ones_like(decay_v)
        inv_sqrt_d = 1.0 / math.sqrt(float(d_mem))

        zero_m = torch.zeros_like(mat)
        zero_k = torch.zeros_like(prev_key)
        zero_s = torch.zeros_like(step_count)
        zero_ctx = torch.zeros((bsz, 2 * d_mem), device=dev, dtype=scan_dtype)

        steps_out: list[torch.Tensor] = []
        for t in range(t_len):
            r1 = is_reset[:, t].view(bsz, 1)
            r2 = is_reset[:, t].view(bsz, 1, 1)
            mat = torch.where(r2, zero_m, mat)
            prev_key = torch.where(r1, zero_k, prev_key)
            step_count = torch.where(r1, zero_s, step_count)

            act1 = act[:, t].unsqueeze(1)
            k_t = k_f[:, t, :]
            v_t = v_f[:, t, :]
            has_prev = (step_count > 0.5) & act1
            outer = torch.einsum("bi,bj->bij", v_t, prev_key)
            mat_next = torch.where(
                has_prev.unsqueeze(-1),
                mat * decay_v + write_scale_v * outer,
                mat,
            )
            recalled = torch.tanh(
                torch.bmm(mat_next, k_t.unsqueeze(-1)).squeeze(-1) * inv_sqrt_d
            )
            diff = torch.where(has_prev, k_t - prev_key, zero_k)
            steps_out.append(torch.where(act1, torch.cat((recalled, diff), dim=-1), zero_ctx))

            mat = mat_next
            prev_key = torch.where(act1, k_t, prev_key)
            step_count = torch.where(act1, step_count + 1.0, step_count)

        final_state = pack_hebbian_memory_state(mat, prev_key, step_count)
        return torch.stack(steps_out, dim=1), (
            final_state.detach() if detach_state else final_state
        )


def _make_geometric_decays(
    mem_dim: int,
    decay_min: float,
    decay_max: float,
) -> torch.Tensor:
    if mem_dim == 1:
        return torch.tensor([decay_max], dtype=torch.float32)
    if decay_max >= 1.0 or decay_min >= 1.0 or decay_min == decay_max:
        return torch.linspace(decay_min, decay_max, mem_dim, dtype=torch.float32).clamp(0.0, 1.0)
    om_min = 1.0 - decay_min
    om_max = 1.0 - decay_max
    ratio = om_max / om_min
    vals = [1.0 - om_min * (ratio ** (i / float(mem_dim - 1))) for i in range(mem_dim)]
    return torch.tensor(vals, dtype=torch.float32).clamp(0.0, 1.0)


def _init_orthogonal_cpu(weight: torch.Tensor, generator: torch.Generator) -> None:
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    flat = torch.randn((rows, cols), generator=generator, dtype=torch.float64)
    if rows < cols:
        flat = flat.T
    q, r = torch.linalg.qr(flat, mode="reduced")
    diag = torch.diag(r)
    sign = torch.where(diag >= 0.0, torch.ones_like(diag), -torch.ones_like(diag))
    q = q * sign.unsqueeze(0)
    if rows < cols:
        q = q.T
    with torch.no_grad():
        weight.copy_(q.to(device=weight.device, dtype=weight.dtype))


class CausalDecayResetMemoryScan(nn.Module):
    """Thin ``nn.Module`` wrapper for fused causal decay-reset Hebbian stream memory.

    Projects arbitrary continuous sequences ``[B, T, input_dim]`` into key/value
    streams (zero normalization, zero softmax, zero auxiliary losses) and runs
    :func:`scan_hebbian_stream_memory` over multi-timescale per-channel decay
    buffers. Holds zero mutable temporal buffers; all episodic lane state
    travels explicitly in ``init_lane_state -> final_lane_state``.

    Declares ``_fwad_path_is_attn_free = True`` so ParticleGAN ``unified_v22``
    can execute exact ``fwAD`` without attention-mode overhead.
    """

    _fwad_path_is_attn_free: bool = True

    def __init__(
        self,
        input_dim: int,
        mem_dim: int,
        *,
        decay_min: float = 0.50,
        decay_max: float = 0.99,
        decays: torch.Tensor | Sequence[float] | None = None,
        ema: bool = True,
        tanh_keys_values: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = _check_positive_int("input_dim", input_dim, minimum=1)
        self.mem_dim = _check_positive_int("mem_dim", mem_dim, minimum=1)
        self.output_dim = 2 * self.mem_dim
        self.mem_state_dim = hebbian_memory_state_dim(self.mem_dim)
        self.state_dim = self.mem_state_dim
        if not isinstance(ema, bool):
            raise ValueError(f"ema must be a boolean, got {ema!r}")
        if not isinstance(tanh_keys_values, bool):
            raise ValueError(f"tanh_keys_values must be a boolean, got {tanh_keys_values!r}")
        self.ema = ema
        self.tanh_keys_values = tanh_keys_values

        if decays is None:
            d_min = _check_unit_float("decay_min", decay_min)
            d_max = _check_unit_float("decay_max", decay_max)
            if d_min > d_max:
                raise ValueError(f"decay_min ({d_min}) must be <= decay_max ({d_max})")
            decay_buf = _make_geometric_decays(self.mem_dim, d_min, d_max)
        elif isinstance(decays, torch.Tensor):
            if not decays.is_floating_point():
                raise ValueError(f"decays tensor must be floating-point, got dtype={decays.dtype}")
            d_t = decays.detach().clone()
            if d_t.ndim == 0:
                d_t = d_t.expand(self.mem_dim).clone()
            elif d_t.ndim == 1 and int(d_t.shape[0]) == 1:
                d_t = d_t.expand(self.mem_dim).clone()
            elif d_t.ndim != 1 or int(d_t.shape[0]) != self.mem_dim:
                raise ValueError(
                    f"decays tensor must have shape (), (1,), or ({self.mem_dim},), got {tuple(d_t.shape)}"
                )
            if not bool(torch.isfinite(d_t).all()) or bool(((d_t < 0.0) | (d_t > 1.0)).any()):
                raise ValueError("decays entries must be finite floats in [0, 1]")
            decay_buf = d_t
        else:
            values_list = [_check_unit_float("decays element", v) for v in decays]
            if len(values_list) == 1:
                values_list = values_list * self.mem_dim
            elif len(values_list) != self.mem_dim:
                raise ValueError(
                    f"decays sequence length {len(values_list)} != mem_dim ({self.mem_dim})"
                )
            decay_buf = torch.tensor(values_list, dtype=torch.float32)

        self.register_buffer("decays", decay_buf, persistent=True)
        self.key_proj = nn.Linear(self.input_dim, self.mem_dim, bias=False)
        self.val_proj = nn.Linear(self.input_dim, self.mem_dim, bias=False)

        if seed is not None:
            if type(seed) is not int:
                raise ValueError(f"seed must be an int or None, got {seed!r}")
            gen = torch.Generator(device="cpu").manual_seed(seed)
            _init_orthogonal_cpu(self.key_proj.weight, gen)
            _init_orthogonal_cpu(self.val_proj.weight, gen)

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Create a fresh zero-initialized packed lane state ``[B, mem_state_dim]``."""
        bsz = _check_positive_int("batch_size", batch_size, minimum=1)
        dev = self.key_proj.weight.device if device is None else torch.device(device)
        dt = (
            torch.float64
            if (dtype == torch.float64 or (dtype is None and self.key_proj.weight.dtype == torch.float64))
            else torch.float32
        )
        return torch.zeros((bsz, self.mem_state_dim), device=dev, dtype=dt)

    def reset_slots(self, lane_state: torch.Tensor, episode_reset: torch.Tensor) -> torch.Tensor:
        """Zero only flagged batch slots ``episode_reset[b] == True`` without mutating input."""
        if (
            not isinstance(lane_state, torch.Tensor)
            or lane_state.ndim != 2
            or lane_state.shape[0] < 1
            or int(lane_state.shape[1]) != self.mem_state_dim
        ):
            raise ValueError(
                f"lane_state must have shape (B, {self.mem_state_dim}), got "
                f"{tuple(lane_state.shape) if isinstance(lane_state, torch.Tensor) else type(lane_state)}"
            )
        bsz = int(lane_state.shape[0])
        if (
            not isinstance(episode_reset, torch.Tensor)
            or episode_reset.dtype != torch.bool
            or tuple(episode_reset.shape) != (bsz,)
        ):
            raise ValueError(f"episode_reset must be a BoolTensor of shape ({bsz},)")
        mask = episode_reset.to(device=lane_state.device).unsqueeze(-1)
        raw = lane_state.detach()
        return torch.where(mask, torch.zeros_like(raw), raw).clone()

    def pack_state(
        self,
        mat: torch.Tensor,
        prev_key: torch.Tensor,
        step_count: torch.Tensor,
    ) -> torch.Tensor:
        """Pack ``(mat, prev_key, step_count)`` into ``[B, mem_state_dim]``."""
        return pack_hebbian_memory_state(mat, prev_key, step_count)

    def unpack_state(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unpack ``[B, mem_state_dim]`` into ``(mat, prev_key, step_count)``."""
        return unpack_hebbian_memory_state(state, self.mem_dim)

    def _project_keys_values(self, x_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.dtype]:
        if (
            not isinstance(x_seq, torch.Tensor)
            or x_seq.ndim != 3
            or x_seq.shape[0] < 1
            or int(x_seq.shape[2]) != self.input_dim
        ):
            raise ValueError(
                f"x_seq must be a floating tensor of shape [B, T, {self.input_dim}] with B >= 1"
            )
        if not x_seq.is_floating_point():
            raise ValueError(f"x_seq must be a floating-point tensor, got dtype={x_seq.dtype}")
        dev = x_seq.device
        scan_dtype = _resolve_scan_dtype(
            x_seq, self.key_proj.weight, self.val_proj.weight, self.decays
        )
        x_f = x_seq.to(device=dev, dtype=scan_dtype)
        w_k = self.key_proj.weight.to(device=dev, dtype=scan_dtype)
        w_v = self.val_proj.weight.to(device=dev, dtype=scan_dtype)
        keys = F.linear(x_f, w_k)
        vals = F.linear(x_f, w_v)
        if self.tanh_keys_values:
            keys = torch.tanh(keys)
            vals = torch.tanh(vals)
        return keys, vals, scan_dtype

    def forward(
        self,
        x_seq: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        episode_reset: torch.Tensor | None = None,
        init_lane_state: torch.Tensor | None = None,
        detach_state: bool = True,
        disable_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run vectorized Hebbian memory scan over ``x_seq: [B, T, input_dim]``."""
        dev = x_seq.device if isinstance(x_seq, torch.Tensor) else torch.device("cpu")
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            keys, vals, _ = self._project_keys_values(x_seq)
            return scan_hebbian_stream_memory(
                keys,
                vals,
                self.decays,
                active_mask=active_mask,
                episode_reset=episode_reset,
                init_lane_state=init_lane_state,
                ema=self.ema,
                detach_state=detach_state,
                disable_memory=disable_memory,
            )

    def forward_sequential(
        self,
        x_seq: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        episode_reset: torch.Tensor | None = None,
        init_lane_state: torch.Tensor | None = None,
        detach_state: bool = True,
        disable_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run exact sequential Hebbian memory scan reference over ``x_seq``."""
        dev = x_seq.device if isinstance(x_seq, torch.Tensor) else torch.device("cpu")
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            keys, vals, _ = self._project_keys_values(x_seq)
            return scan_hebbian_stream_memory_sequential(
                keys,
                vals,
                self.decays,
                active_mask=active_mask,
                episode_reset=episode_reset,
                init_lane_state=init_lane_state,
                ema=self.ema,
                detach_state=detach_state,
                disable_memory=disable_memory,
            )


__all__ = [
    "causal_decay_reset_scan",
    "causal_decay_reset_scan_sequential",
    "hebbian_memory_state_dim",
    "pack_hebbian_memory_state",
    "unpack_hebbian_memory_state",
    "scan_hebbian_stream_memory",
    "scan_hebbian_stream_memory_sequential",
    "CausalDecayResetMemoryScan",
]
