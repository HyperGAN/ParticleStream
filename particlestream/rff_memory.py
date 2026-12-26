"""Zero-norm multi-scale phrase-keyed RFF Delta-Rule associative memory.

This module implements a strictly domain-agnostic, zero-norm, zero-softmax,
zero-trainable-parameter associative particle memory and its companion smooth
critic match-feature map:

* :class:`MultiScaleRFFDeltaMemory`: Multi-scale causal window-keyed Random
  Fourier Feature (RFF) Delta-Rule associative memory over continuous vector
  sequences ``x_seq: [B, T, D]`` (auto-associative when ``v_seq is None``, or
  hetero-associative with ``v_seq: [B, T, D_val]``). Uses frozen deterministic
  RFF projections (bounded feature energy ``||phi(u)||_2^2 <= 2``), exact
  causal window unfolding with chunk-boundary tail carry, a 4-op ``T == 1``
  fast path, and a segment-aware unit lower-triangular WY-parallel solve
  (``torch.linalg.solve_triangular``) for ``T >= 2``.
* :func:`rff_match_features`: Smooth :math:`C^\\infty` 1-Lipschitz match
  features comparing candidate vectors against debiased deadzone-gated
  associative recalls, compatible with exact float64 forward-mode AD
  (``fwAD``).
"""
from __future__ import annotations

from collections.abc import Sequence
import contextlib
import math

import torch
from torch import nn
import torch.nn.functional as F

__all__ = [
    "MultiScaleRFFDeltaMemory",
    "rff_match_features",
]


def _check_int(name: str, value: int, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return value


def _check_finite_float(
    name: str,
    value: float,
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


def _validate_k_wins(k_wins: Sequence[int]) -> tuple[int, ...]:
    if isinstance(k_wins, (str, bytes)) or not isinstance(k_wins, Sequence) or len(k_wins) == 0:
        raise ValueError(f"k_wins must be a non-empty sequence of ascending positive ints, got {k_wins!r}")
    parsed: list[int] = []
    for k in k_wins:
        k_int = _check_int("k_wins entry", k, minimum=1)
        if parsed and k_int <= parsed[-1]:
            raise ValueError(f"k_wins must be strictly ascending positive integers, got {k_wins!r}")
        parsed.append(k_int)
    return tuple(parsed)


def _normalize_active_mask(
    active_mask: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    if active_mask is None:
        return torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)
    if not isinstance(active_mask, torch.Tensor):
        raise TypeError(f"active_mask must be a Tensor or None, got {type(active_mask).__name__}")
    mask = active_mask
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask.squeeze(-1)
    if mask.ndim != 2 or tuple(mask.shape) != (batch_size, seq_len):
        raise ValueError(
            f"active_mask must have shape ({batch_size}, {seq_len}) or ({batch_size}, {seq_len}, 1), "
            f"got {tuple(active_mask.shape)}"
        )
    if mask.dtype == torch.bool:
        return mask.to(device=device)
    return (mask.detach().to(device=device) >= 0.5)


def _normalize_episode_reset(
    episode_reset: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    if episode_reset is None:
        return torch.zeros((batch_size, seq_len), device=device, dtype=torch.bool)
    if not isinstance(episode_reset, torch.Tensor):
        raise TypeError(f"episode_reset must be a BoolTensor or None, got {type(episode_reset).__name__}")
    rst = episode_reset
    if rst.ndim == 3 and rst.shape[-1] == 1:
        rst = rst.squeeze(-1)
    if rst.dtype != torch.bool or rst.ndim != 2 or tuple(rst.shape) != (batch_size, seq_len):
        raise ValueError(
            f"episode_reset must be a BoolTensor of shape ({batch_size}, {seq_len}) "
            f"(or ({batch_size}, {seq_len}, 1)), got dtype={episode_reset.dtype}, shape={tuple(episode_reset.shape)}"
        )
    return rst.to(device=device)


class MultiScaleRFFDeltaMemory(nn.Module):
    """Multi-scale causal window-keyed RFF Delta-Rule associative memory.

    Maintains ``H = len(k_wins)`` associative Delta-Rule heads, each keyed on a
    causal rolling window of the ``k_h`` most recent active vectors in the
    current episode mapped through a frozen Random Fourier Feature projection:

    .. math::

        \\phi_h(u) = \\sqrt{\\frac{2}{d_k}} \\cos(u W_h^\\top + b_h),
        \\quad W_h \\sim \\mathcal{N}\\!\\left(0, \\frac{\\omega^2}{k_h D}\\right),
        \\quad b_h \\sim \\mathrm{Uniform}(0, 2\\pi).

    Each head stores a fused state matrix
    :math:`S_h = [M_h; n_h^\\top] \\in \\mathbb{R}^{(D_{\\mathrm{val}}+1) \\times d_k}`
    updated strictly causally by the Delta Rule:

    .. math::

        S_h \\leftarrow \\gamma S_h + (v_{\\mathrm{aug}, t} - S_h k_{w,t}) k_{w,t}^\\top,
        \\quad v_{\\mathrm{aug}, t} = [v_t; 1].

    This module contains zero trainable parameters, zero normalization ops, and
    zero softmax ops, and sets ``_fwad_path_is_attn_free = True`` so ParticleGAN
    ``unified_v22`` critics avoid fallback attention modes.

    Args:
        dim: Key vector dimension ``D``.
        value_dim: Optional stored value dimension ``D_val``. Defaults to
            ``dim`` (auto-associative memory).
        k_wins: Strictly ascending positive integer causal window sizes.
            Defaults to ``(2, 3)``.
        d_k: Number of RFF dimensions per head. Defaults to ``1024``.
        omega: RFF kernel bandwidth scale. Defaults to ``5.0``.
        gamma: Per-write multiplicative decay factor in ``[0.0, 1.0]``.
            Defaults to ``0.999``.
        seed: Deterministic CPU seed for initializing frozen RFF buffers.
            Defaults to ``2026``.
        differentiable: If ``False`` (default), executes detached under
            ``torch.no_grad()`` (stripping both ``revAD`` and ``fwAD`` tangents).
            If ``True``, keeps full differentiability (both ``revAD`` and
            ``fwAD``) through ``x_seq``, ``v_seq``, and ``init_state``.
    """

    _fwad_path_is_attn_free: bool = True

    def __init__(
        self,
        dim: int,
        *,
        value_dim: int | None = None,
        k_wins: tuple[int, ...] = (2, 3),
        d_k: int = 1024,
        omega: float = 5.0,
        gamma: float = 0.999,
        seed: int = 2026,
        differentiable: bool = False,
    ) -> None:
        super().__init__()
        self.dim = _check_int("dim", dim, minimum=1)
        self.value_dim = self.dim if value_dim is None else _check_int("value_dim", value_dim, minimum=1)
        self.k_wins = _validate_k_wins(k_wins)
        self.num_heads = len(self.k_wins)
        self.k_max = self.k_wins[-1]
        self.d_k = _check_int("d_k", d_k, minimum=1)
        self.omega = _check_finite_float("omega", omega, min_value=0.0, min_strict=True)
        self.gamma = _check_finite_float("gamma", gamma, min_value=0.0, max_value=1.0)
        self.seed = _check_int("seed", seed)
        if not isinstance(differentiable, bool):
            raise ValueError(f"differentiable must be a bool, got {differentiable!r}")
        self.differentiable = differentiable

        self.rff_scale = math.sqrt(2.0 / float(self.d_k))
        self.s_mat_numel = self.num_heads * (self.value_dim + 1) * self.d_k
        self.tail_numel = self.k_max * self.dim
        self.state_dim = self.s_mat_numel + self.tail_numel + 1

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.seed)
        for h, k_h in enumerate(self.k_wins):
            d_in = k_h * self.dim
            std = self.omega / math.sqrt(float(d_in))
            w_h = torch.randn((self.d_k, d_in), generator=gen, dtype=torch.float32) * std
            b_h = torch.rand((self.d_k,), generator=gen, dtype=torch.float32) * (2.0 * math.pi)
            self.register_buffer(f"rff_w_{h}", w_h, persistent=True)
            self.register_buffer(f"rff_b_{h}", b_h, persistent=True)

    def _rff_buffers(
        self,
        head_idx: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_h: torch.Tensor = getattr(self, f"rff_w_{head_idx}")
        b_h: torch.Tensor = getattr(self, f"rff_b_{head_idx}")
        if w_h.device != device or w_h.dtype != dtype:
            w_h = w_h.to(device=device, dtype=dtype)
        if b_h.device != device or b_h.dtype != dtype:
            b_h = b_h.to(device=device, dtype=dtype)
        return w_h, b_h

    def _rff_features(
        self,
        head_idx: int,
        u: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        w_h, b_h = self._rff_buffers(head_idx, device, dtype)
        return torch.cos(F.linear(u, w_h, b_h)) * self.rff_scale

    def init_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Create a zero-initialized packed memory state of shape ``[B, state_dim]``."""
        batch = _check_int("batch_size", batch_size, minimum=1)
        ref: torch.Tensor = getattr(self, "rff_w_0")
        eff_device = ref.device if device is None else torch.device(device)
        eff_dtype = ref.dtype if dtype is None else dtype
        return torch.zeros((batch, self.state_dim), device=eff_device, dtype=eff_dtype)

    def pack_state(
        self,
        s_mat: torch.Tensor,
        tail: torch.Tensor,
        tail_len: torch.Tensor,
    ) -> torch.Tensor:
        """Pack ``(S_mat, tail, tail_len)`` into a flat ``[B, state_dim]`` tensor.

        Args:
            s_mat: Fused associative matrices of shape ``[B, H, D_val + 1, d_k]``.
            tail: Right-aligned active window tail of shape ``[B, k_max, D]``.
            tail_len: Valid tail lengths of shape ``[B, 1]`` (or ``[B]``).

        Returns:
            Packed flat state tensor of shape ``[B, state_dim]``.
        """
        if not isinstance(s_mat, torch.Tensor) or s_mat.ndim != 4 or s_mat.shape[0] < 1:
            raise ValueError(
                f"s_mat must be a floating tensor of shape (B, {self.num_heads}, "
                f"{self.value_dim + 1}, {self.d_k}), got {type(s_mat).__name__}"
            )
        if not s_mat.is_floating_point():
            raise ValueError(f"s_mat must be a floating-point tensor, got dtype={s_mat.dtype}")
        batch = s_mat.shape[0]
        if tuple(s_mat.shape[1:]) != (self.num_heads, self.value_dim + 1, self.d_k):
            raise ValueError(
                f"s_mat trailing shape {tuple(s_mat.shape[1:])} != "
                f"({self.num_heads}, {self.value_dim + 1}, {self.d_k})"
            )
        if not isinstance(tail, torch.Tensor) or tuple(tail.shape) != (batch, self.k_max, self.dim):
            raise ValueError(
                f"tail must have shape ({batch}, {self.k_max}, {self.dim}), "
                f"got {tuple(tail.shape) if isinstance(tail, torch.Tensor) else type(tail).__name__}"
            )
        if not tail.is_floating_point():
            raise ValueError(f"tail must be a floating-point tensor, got dtype={tail.dtype}")
        if not isinstance(tail_len, torch.Tensor) or tuple(tail_len.shape) not in ((batch, 1), (batch,)):
            raise ValueError(
                f"tail_len must have shape ({batch}, 1) or ({batch},), "
                f"got {tuple(tail_len.shape) if isinstance(tail_len, torch.Tensor) else type(tail_len).__name__}"
            )
        dev = s_mat.device
        dtype = s_mat.dtype
        s_flat = s_mat.reshape(batch, self.s_mat_numel)
        t_flat = tail.to(device=dev, dtype=dtype).reshape(batch, self.tail_numel)
        l_flat = tail_len.detach().to(device=dev, dtype=dtype).reshape(batch, 1)
        return torch.cat((s_flat, t_flat, l_flat), dim=1)

    def unpack_state(
        self,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Unpack a flat ``[B, state_dim]`` tensor into ``(S_mat, tail, tail_len)``.

        Returns:
            Tuple ``(s_mat, tail, tail_len)`` with shapes
            ``[B, H, D_val + 1, d_k]``, ``[B, k_max, D]``, and ``[B, 1]``
            (``torch.long`` clamped to ``[0, k_max]``).
        """
        if not isinstance(state, torch.Tensor) or state.ndim != 2 or state.shape[0] < 1:
            raise ValueError(f"state must be a 2D tensor of shape (B, {self.state_dim}), got {type(state).__name__}")
        if state.shape[1] != self.state_dim:
            raise ValueError(f"state trailing dim {state.shape[1]} != state_dim={self.state_dim}")
        if not state.is_floating_point():
            raise ValueError(f"state must be a floating-point tensor, got dtype={state.dtype}")
        batch = state.shape[0]
        s_mat = state[:, : self.s_mat_numel].reshape(batch, self.num_heads, self.value_dim + 1, self.d_k)
        tail = state[:, self.s_mat_numel : self.s_mat_numel + self.tail_numel].reshape(batch, self.k_max, self.dim)
        tail_len = state[:, -1:].detach().round().to(dtype=torch.long).clamp(0, self.k_max)
        return s_mat, tail, tail_len

    def _validate_and_prepare(
        self,
        x_seq: torch.Tensor,
        v_seq: torch.Tensor | None,
        active_mask: torch.Tensor | None,
        episode_reset: torch.Tensor | None,
        init_state: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.dtype,
        torch.dtype,
        torch.dtype,
    ]:
        if not isinstance(x_seq, torch.Tensor) or x_seq.ndim != 3 or x_seq.shape[0] < 1:
            raise ValueError("x_seq must be a 3D floating tensor of shape (B, T, D) with B >= 1")
        if not x_seq.is_floating_point():
            raise ValueError(f"x_seq must be a floating-point tensor, got dtype={x_seq.dtype}")
        batch, seq_len, dim = x_seq.shape
        if dim != self.dim:
            raise ValueError(f"x_seq trailing dim {dim} != dim={self.dim}")

        if v_seq is None:
            if self.value_dim != self.dim:
                raise ValueError(
                    f"v_seq must be provided when value_dim ({self.value_dim}) != dim ({self.dim})"
                )
            v_in = x_seq
        else:
            if not isinstance(v_seq, torch.Tensor) or tuple(v_seq.shape) != (batch, seq_len, self.value_dim):
                raise ValueError(
                    f"v_seq must have shape ({batch}, {seq_len}, {self.value_dim}), "
                    f"got {tuple(v_seq.shape) if isinstance(v_seq, torch.Tensor) else type(v_seq).__name__}"
                )
            if not v_seq.is_floating_point():
                raise ValueError(f"v_seq must be a floating-point tensor, got dtype={v_seq.dtype}")
            v_in = v_seq

        dev = x_seq.device
        if v_in.device != dev:
            v_in = v_in.to(device=dev)

        x_out_dtype = x_seq.dtype
        v_out_dtype = v_in.dtype
        work_dtype = (
            torch.float64
            if (
                x_seq.dtype == torch.float64
                or v_in.dtype == torch.float64
                or (init_state is not None and init_state.dtype == torch.float64)
            )
            else torch.float32
        )

        act = _normalize_active_mask(active_mask, batch, seq_len, dev)
        er = _normalize_episode_reset(episode_reset, batch, seq_len, dev)
        is_reset = (~act) | er

        x_work = x_seq if self.differentiable else x_seq.detach()
        v_work = v_in if self.differentiable else v_in.detach()
        x_f = x_work.to(dtype=work_dtype)
        v_f = v_work.to(dtype=work_dtype)

        if init_state is None:
            s_mat0 = torch.zeros(
                (batch, self.num_heads, self.value_dim + 1, self.d_k),
                device=dev,
                dtype=work_dtype,
            )
            tail0 = torch.zeros((batch, self.k_max, self.dim), device=dev, dtype=work_dtype)
            tlen0 = torch.zeros((batch,), device=dev, dtype=torch.long)
        else:
            state_work = init_state if self.differentiable else init_state.detach()
            s_mat0, tail0, tail_len0 = self.unpack_state(state_work)
            if s_mat0.shape[0] != batch:
                raise ValueError(f"init_state batch size {s_mat0.shape[0]} != x_seq batch size {batch}")
            s_mat0 = s_mat0.to(device=dev, dtype=work_dtype)
            tail0 = tail0.to(device=dev, dtype=work_dtype)
            tlen0 = tail_len0.to(device=dev).squeeze(-1)
            k_pos = torch.arange(self.k_max, device=dev, dtype=torch.long)
            init_valid = k_pos.unsqueeze(0) >= (self.k_max - tlen0.unsqueeze(1))
            tail0 = torch.where(init_valid.unsqueeze(-1), tail0, tail0.new_zeros(()))

        return x_f, v_f, act, is_reset, s_mat0, tail0, tlen0, work_dtype, x_out_dtype, v_out_dtype

    def forward(
        self,
        x_seq: torch.Tensor,
        *,
        v_seq: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        episode_reset: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        disable_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run vectorized WY-parallel (or 4-op ``T == 1``) causal RFF Delta-Rule recall.

        Args:
            x_seq: Continuous key sequence of shape ``[B, T, D]``.
            v_seq: Optional continuous value sequence of shape ``[B, T, D_val]``.
                Defaults to ``x_seq`` when ``value_dim == dim``.
            active_mask: Optional ``[B, T]`` (or ``[B, T, 1]``) active mask
                (bool or numeric thresholded at ``>= 0.5``). Inactive positions
                act as episode resets and emit exact ``0.0``.
            episode_reset: Optional ``[B, T]`` (or ``[B, T, 1]``) ``BoolTensor``
                resetting memory state and phrase tail *before* step ``t``.
            init_state: Optional packed state ``[B, state_dim]`` carried from a
                previous chunk.
            disable_memory: If ``True``, returns exact ``0.0`` tensors for
                ``(z_recall, rff_hit, next_state)``.

        Returns:
            Tuple ``(z_recall, rff_hit, next_state)`` with shapes:
            ``z_recall [B, T, H, D_val]``, ``rff_hit [B, T, H]``, and
            ``next_state [B, state_dim]``.
        """
        grad_ctx = contextlib.nullcontext() if self.differentiable else torch.no_grad()
        with grad_ctx:
            (
                x_f,
                v_f,
                act,
                is_reset,
                s_mat0,
                tail0,
                tlen0,
                work_dtype,
                x_out_dtype,
                v_out_dtype,
            ) = self._validate_and_prepare(x_seq, v_seq, active_mask, episode_reset, init_state)

            batch, seq_len, _ = x_f.shape
            dev = x_f.device
            num_heads = self.num_heads
            d_val = self.value_dim
            d_k = self.d_k

            if disable_memory:
                z_zero = torch.zeros((batch, seq_len, num_heads, d_val), device=dev, dtype=v_out_dtype)
                h_zero = torch.zeros((batch, seq_len, num_heads), device=dev, dtype=x_out_dtype)
                s_zero = torch.zeros((batch, self.state_dim), device=dev, dtype=work_dtype)
                return z_zero, h_zero, s_zero

            if seq_len == 0:
                z_empty = torch.zeros((batch, 0, num_heads, d_val), device=dev, dtype=v_out_dtype)
                h_empty = torch.zeros((batch, 0, num_heads), device=dev, dtype=x_out_dtype)
                next_state = self.pack_state(s_mat0, tail0, tlen0.unsqueeze(-1))
                return z_empty, h_empty, next_state

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                # 1. Vectorized causal tail unfolding via unfold + cummax.
                t_arange = torch.arange(seq_len, device=dev, dtype=torch.long)
                neg_one = torch.full((batch, seq_len), -1, device=dev, dtype=torch.long)
                rst_pos = torch.where(is_reset, t_arange.unsqueeze(0), neg_one)
                last_rst, _ = torch.cummax(rst_pos, dim=1)
                act_at_rst = act.gather(1, last_rst.clamp_min(0))
                raw_qlen = torch.where(
                    last_rst < 0,
                    tlen0.unsqueeze(1) + t_arange.unsqueeze(0) + 1,
                    t_arange.unsqueeze(0) - last_rst + act_at_rst.to(dtype=torch.long),
                )
                q_tlen = torch.where(act, raw_qlen.clamp(0, self.k_max), torch.zeros_like(raw_qlen))
                prev_qlen = torch.cat((tlen0.unsqueeze(1), q_tlen[:, :-1]), dim=1)
                w_tlen = torch.where(is_reset, torch.zeros_like(prev_qlen), prev_qlen)

                buf = torch.cat((tail0, x_f), dim=1)  # [B, k_max + T, D]
                raw_windows = buf.unfold(1, self.k_max, 1).transpose(2, 3)  # [B, T + 1, k_max, D]
                all_lens = torch.cat((tlen0.unsqueeze(1), q_tlen), dim=1)  # [B, T + 1]
                k_arange = torch.arange(self.k_max, device=dev, dtype=torch.long)
                win_valid = k_arange[None, None, :] >= (self.k_max - all_lens.unsqueeze(-1))
                tails = torch.where(win_valid.unsqueeze(-1), raw_windows, raw_windows.new_zeros(()))
                cur_tail = tails[:, -1]
                cur_len = q_tlen[:, -1]

                # 2. One batched RFF projection GEMM per head over all T + 1 windows.
                phi_heads: list[torch.Tensor] = []
                for h, k_h in enumerate(self.k_wins):
                    u_h = tails[:, :, self.k_max - k_h :, :].reshape(batch * (seq_len + 1), k_h * self.dim)
                    phi_h = self._rff_features(h, u_h, dev, work_dtype).reshape(batch, seq_len + 1, d_k)
                    phi_heads.append(phi_h)
                bh = batch * num_heads
                phi_bht = torch.stack(phi_heads, dim=1).reshape(bh, seq_len + 1, d_k)

                k_wins_t = torch.tensor(self.k_wins, device=dev, dtype=torch.long).view(1, num_heads, 1)
                w_valid = (act.unsqueeze(1) & (w_tlen.unsqueeze(1) >= k_wins_t)).reshape(bh, seq_len)
                q_valid = (act.unsqueeze(1) & (q_tlen.unsqueeze(1) >= k_wins_t)).reshape(bh, seq_len)
                rst_bh = is_reset.unsqueeze(1).expand(batch, num_heads, seq_len).reshape(bh, seq_len)

                ones_bt1 = torch.ones((batch, seq_len, 1), device=dev, dtype=work_dtype)
                v_aug_raw = (
                    torch.cat((v_f, ones_bt1), dim=-1)
                    .unsqueeze(1)
                    .expand(batch, num_heads, seq_len, d_val + 1)
                    .reshape(bh, seq_len, d_val + 1)
                )
                s_bh = s_mat0.reshape(bh, d_val + 1, d_k)

                if seq_len == 1:
                    # 3a. 4-op single-step fast path (no triangular solve).
                    rst_1 = rst_bh[:, 0].view(bh, 1, 1)
                    wv_1 = w_valid[:, 0].view(bh, 1, 1)
                    s_pre = torch.where(rst_1, s_bh.new_zeros(()), s_bh)
                    kw_0 = phi_bht[:, 0].unsqueeze(-1)  # [BH, d_k, 1]
                    kq_0 = phi_bht[:, 1].unsqueeze(-1)  # [BH, d_k, 1]
                    v_0 = v_aug_raw[:, 0].unsqueeze(-1)  # [BH, D_val + 1, 1]
                    pred = torch.bmm(s_pre, kw_0)
                    s_upd = self.gamma * s_pre + torch.bmm(v_0 - pred, kw_0.transpose(1, 2))
                    s_new = torch.where(wv_1, s_upd, s_pre)
                    reads_bh = torch.bmm(s_new, kq_0).squeeze(-1).unsqueeze(1)  # [BH, 1, D_val + 1]
                else:
                    # 3b. Segment-aware WY-parallel triangular solve for T >= 2.
                    seg_id = rst_bh.to(dtype=torch.long).cumsum(dim=1)  # [BH, T]
                    w_valid_long = w_valid.to(dtype=torch.long)
                    w_pos = w_valid_long.cumsum(dim=1)
                    w_pre = w_pos - w_valid_long

                    same_seg = seg_id.unsqueeze(2) == seg_id.unsqueeze(1)
                    strict_lower = t_arange.unsqueeze(1) > t_arange.unsqueeze(0)
                    lower_eq = t_arange.unsqueeze(1) >= t_arange.unsqueeze(0)

                    if self.gamma == 0.0:
                        g_pows = torch.zeros((seq_len + 1,), device=dev, dtype=work_dtype)
                        g_pows[0] = 1.0
                    else:
                        g_pows = torch.pow(
                            self.gamma,
                            torch.arange(seq_len + 1, device=dev, dtype=work_dtype),
                        )

                    wf = w_valid.unsqueeze(-1).to(dtype=work_dtype)
                    k_w = phi_bht[:, :-1] * wf  # [BH, T, d_k]
                    k_q = phi_bht[:, 1:]  # [BH, T, d_k]
                    v_aug = v_aug_raw * wf  # [BH, T, D_val + 1]

                    zero_s = g_pows.new_zeros(())
                    gram_ww = torch.bmm(k_w, k_w.transpose(1, 2))
                    exp_pre = (w_pre.unsqueeze(2) - w_pos.unsqueeze(1)).clamp(0, seq_len)
                    decay_pre = torch.where(strict_lower.unsqueeze(0) & same_seg, g_pows[exp_pre], zero_s)
                    eye_t = torch.eye(seq_len, device=dev, dtype=work_dtype).unsqueeze(0)
                    tri_l = eye_t + decay_pre * gram_ww

                    init_mask = (seg_id == 0).to(dtype=work_dtype)
                    init_scale_pre = init_mask * g_pows[w_pre.clamp(0, seq_len)]
                    rhs = v_aug - torch.bmm(k_w, s_bh.transpose(1, 2)) * init_scale_pre.unsqueeze(-1)
                    u_mat = torch.linalg.solve_triangular(tri_l, rhs, upper=False, unitriangular=True) * wf

                    exp_post = (w_pos.unsqueeze(2) - w_pos.unsqueeze(1)).clamp(0, seq_len)
                    decay_post = torch.where(lower_eq.unsqueeze(0) & same_seg, g_pows[exp_post], zero_s)
                    gram_qw = torch.bmm(k_q, k_w.transpose(1, 2))
                    init_scale_post = init_mask * g_pows[w_pos.clamp(0, seq_len)]
                    reads_bh = (
                        torch.bmm(decay_post * gram_qw, u_mat)
                        + torch.bmm(k_q, s_bh.transpose(1, 2)) * init_scale_post.unsqueeze(-1)
                    )

                    last_seg = seg_id[:, -1:]
                    last_wpos = w_pos[:, -1:]
                    exp_last = (last_wpos - w_pos).clamp(0, seq_len)
                    coeff_last = torch.where(seg_id == last_seg, g_pows[exp_last], zero_s)
                    init_keep = (last_seg == 0).to(dtype=work_dtype) * g_pows[last_wpos.clamp(0, seq_len)]
                    s_new = (
                        torch.bmm((u_mat * coeff_last.unsqueeze(-1)).transpose(1, 2), k_w)
                        + s_bh * init_keep.unsqueeze(-1)
                    )

                reads = reads_bh.reshape(batch, num_heads, seq_len, d_val + 1).transpose(1, 2)
                qv = q_valid.reshape(batch, num_heads, seq_len).transpose(1, 2)
                reads = torch.where(qv.unsqueeze(-1), reads, reads.new_zeros(()))

                z_recall = reads[..., :d_val].to(dtype=v_out_dtype)
                rff_hit = reads[..., d_val].to(dtype=x_out_dtype)
                s_out = s_new.reshape(batch, num_heads, d_val + 1, d_k)
                next_state = self.pack_state(s_out, cur_tail, cur_len.unsqueeze(-1))
                return z_recall, rff_hit, next_state

    def forward_sequential(
        self,
        x_seq: torch.Tensor,
        *,
        v_seq: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
        episode_reset: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        disable_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact sequential Delta-Rule reference on the same frozen RFF buffers.

        Intended for parity verification and benchmarking against the vectorized
        WY-parallel :meth:`forward` path.
        """
        grad_ctx = contextlib.nullcontext() if self.differentiable else torch.no_grad()
        with grad_ctx:
            (
                x_f,
                v_f,
                act,
                is_reset,
                s_mat,
                tail,
                tail_len,
                work_dtype,
                x_out_dtype,
                v_out_dtype,
            ) = self._validate_and_prepare(x_seq, v_seq, active_mask, episode_reset, init_state)

            batch, seq_len, _ = x_f.shape
            dev = x_f.device
            num_heads = self.num_heads
            d_val = self.value_dim

            if disable_memory:
                z_zero = torch.zeros((batch, seq_len, num_heads, d_val), device=dev, dtype=v_out_dtype)
                h_zero = torch.zeros((batch, seq_len, num_heads), device=dev, dtype=x_out_dtype)
                s_zero = torch.zeros((batch, self.state_dim), device=dev, dtype=work_dtype)
                return z_zero, h_zero, s_zero

            if seq_len == 0:
                z_empty = torch.zeros((batch, 0, num_heads, d_val), device=dev, dtype=v_out_dtype)
                h_empty = torch.zeros((batch, 0, num_heads), device=dev, dtype=x_out_dtype)
                next_state = self.pack_state(s_mat, tail, tail_len.unsqueeze(-1))
                return z_empty, h_empty, next_state

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                ones_b1 = torch.ones((batch, 1), device=dev, dtype=work_dtype)
                zero_s = s_mat.new_zeros(())
                zero_l = torch.zeros((), device=dev, dtype=torch.long)
                reads_steps: list[torch.Tensor] = []

                for t in range(seq_len):
                    rst_t = is_reset[:, t]
                    act_t = act[:, t]

                    # 1. Reset state and tail before step t write.
                    s_mat = torch.where(rst_t[:, None, None, None], zero_s, s_mat)
                    tail = torch.where(rst_t[:, None, None], zero_s, tail)
                    tail_len = torch.where(rst_t, zero_l, tail_len)

                    # 2. Delta-Rule write keyed on pre-step phrase tail.
                    v_aug_t = torch.cat((v_f[:, t, :], ones_b1), dim=-1)  # [B, D_val + 1]
                    s_heads_new: list[torch.Tensor] = []
                    for h, k_h in enumerate(self.k_wins):
                        w_valid_h = act_t & (tail_len >= k_h)
                        u_w = tail[:, self.k_max - k_h :, :].reshape(batch, k_h * self.dim)
                        k_w = self._rff_features(h, u_w, dev, work_dtype)  # [B, d_k]
                        s_h = s_mat[:, h]  # [B, D_val + 1, d_k]
                        pred = torch.bmm(s_h, k_w.unsqueeze(-1)).squeeze(-1)  # [B, D_val + 1]
                        s_upd = self.gamma * s_h + torch.bmm((v_aug_t - pred).unsqueeze(-1), k_w.unsqueeze(1))
                        s_heads_new.append(torch.where(w_valid_h[:, None, None], s_upd, s_h))
                    s_mat = torch.stack(s_heads_new, dim=1)

                    # 3. Shift x_t onto right end of tail if active.
                    if self.k_max > 1:
                        shifted_tail = torch.cat((tail[:, 1:, :], x_f[:, t : t + 1, :]), dim=1)
                    else:
                        shifted_tail = x_f[:, t : t + 1, :]
                    tail = torch.where(act_t[:, None, None], shifted_tail, tail)
                    tail_len = torch.where(act_t, (tail_len + 1).clamp_max(self.k_max), tail_len)

                    # 4. Query updated memory with post-step phrase tail.
                    read_heads: list[torch.Tensor] = []
                    for h, k_h in enumerate(self.k_wins):
                        q_valid_h = act_t & (tail_len >= k_h)
                        u_q = tail[:, self.k_max - k_h :, :].reshape(batch, k_h * self.dim)
                        k_q = self._rff_features(h, u_q, dev, work_dtype)  # [B, d_k]
                        read_h = torch.bmm(s_mat[:, h], k_q.unsqueeze(-1)).squeeze(-1)  # [B, D_val + 1]
                        read_heads.append(torch.where(q_valid_h.unsqueeze(-1), read_h, zero_s))
                    reads_steps.append(torch.stack(read_heads, dim=1))  # [B, H, D_val + 1]

                reads = torch.stack(reads_steps, dim=1)  # [B, T, H, D_val + 1]
                z_recall = reads[..., :d_val].to(dtype=v_out_dtype)
                rff_hit = reads[..., d_val].to(dtype=x_out_dtype)
                next_state = self.pack_state(s_mat, tail, tail_len.unsqueeze(-1))
                return z_recall, rff_hit, next_state


def rff_match_features(
    candidate: torch.Tensor,
    rff_recall: torch.Tensor,
    rff_hit: torch.Tensor,
    *,
    hit_deadzone: float = 0.40,
    hit_full: float = 0.80,
    unbias_clamp: float = 0.85,
) -> torch.Tensor:
    """Compute smooth :math:`C^\\infty` 1-Lipschitz critic match features.

    Given candidate vectors ``candidate`` and associative memory readouts
    ``(rff_recall, rff_hit)``, computes deadzone-gated pseudo-Huber residual and
    mean inner-product match features per scale head without any normalization
    or softmax operations:

    .. math::

        h_{\\mathrm{pos}} = \\min(\\mathrm{ReLU}(h), 1), \\qquad
        h_{\\mathrm{gate}} = \\mathrm{clip}\\!\\left(
            \\frac{h_{\\mathrm{pos}} - \\tau_0}{\\max(\\tau_1 - \\tau_0, 10^{-4})},
            0, 1
        \\right),

    .. math::

        \\hat{r} = \\frac{z_{\\mathrm{recall}}}{\\max(h_{\\mathrm{pos}}, c)}, \\qquad
        \\psi_{\\mathrm{Huber}} = \\sqrt{1 + \\mathrm{mean}((x - \\hat{r})^2)} - 1, \\qquad
        \\psi_{\\mathrm{dot}} = \\mathrm{mean}(x \\odot \\hat{r}).

    Supports both step shapes (``[B, D]``, ``[B, H, D]``, ``[B, H]`` ->
    ``[B, 2*H]``) and sequence shapes (``[B, T, D]``, ``[B, T, H, D]``,
    ``[B, T, H]`` -> ``[B, T, 2*H]``), as well as any higher-rank matching
    leading batch dimensions.

    Args:
        candidate: Candidate vectors of shape ``[*prefix, D]``.
        rff_recall: Recalled vectors of shape ``[*prefix, H, D]``.
        rff_hit: Scalar hit strengths of shape ``[*prefix, H]``.
        hit_deadzone: Lower hit deadzone threshold ``tau_0``. Defaults to ``0.40``.
        hit_full: Upper hit saturation threshold ``tau_1``. Defaults to ``0.80``.
        unbias_clamp: Minimum denominator ``c`` for debiased recall scaling.
            Defaults to ``0.85``.

    Returns:
        Tensor of shape ``[*prefix, 2 * H]`` equal to
        ``cat([h_gate * p_huber, h_gate * dot_m], dim=-1)``.
    """
    deadzone = _check_finite_float("hit_deadzone", hit_deadzone, min_value=0.0, max_value=1.0)
    full = _check_finite_float("hit_full", hit_full, min_value=0.0, max_value=1.0)
    if full < deadzone:
        raise ValueError(f"hit_full ({full}) must be >= hit_deadzone ({deadzone})")
    clamp_c = _check_finite_float("unbias_clamp", unbias_clamp, min_value=0.0, min_strict=True)

    if not isinstance(candidate, torch.Tensor) or candidate.ndim < 2 or not candidate.is_floating_point():
        raise ValueError("candidate must be a floating tensor with ndim >= 2 (e.g. [B, D] or [B, T, D])")
    if not isinstance(rff_recall, torch.Tensor) or not rff_recall.is_floating_point():
        raise ValueError("rff_recall must be a floating tensor")
    if not isinstance(rff_hit, torch.Tensor) or not rff_hit.is_floating_point():
        raise ValueError("rff_hit must be a floating tensor")

    prefix = tuple(candidate.shape[:-1])
    dim = candidate.shape[-1]
    if dim < 1:
        raise ValueError(f"candidate trailing dim must be >= 1, got {dim}")
    if rff_recall.ndim != candidate.ndim + 1 or tuple(rff_recall.shape[:-2]) != prefix or rff_recall.shape[-1] != dim:
        raise ValueError(
            f"rff_recall must have shape {prefix + ('H', dim)}, got {tuple(rff_recall.shape)}"
        )
    num_heads = rff_recall.shape[-2]
    if num_heads < 1:
        raise ValueError(f"rff_recall num_heads dim must be >= 1, got {num_heads}")
    if rff_hit.ndim != candidate.ndim or tuple(rff_hit.shape) != prefix + (num_heads,):
        raise ValueError(
            f"rff_hit must have shape {prefix + (num_heads,)}, got {tuple(rff_hit.shape)}"
        )

    work_dtype = torch.promote_types(candidate.dtype, torch.promote_types(rff_recall.dtype, rff_hit.dtype))
    cand = candidate.to(dtype=work_dtype)
    rec = rff_recall.to(device=cand.device, dtype=work_dtype)
    hit = rff_hit.to(device=cand.device, dtype=work_dtype)

    h_pos = F.relu(hit).clamp_max(1.0)
    span = max(full - deadzone, 1e-4)
    h_gate = ((h_pos - deadzone) / span).clamp(0.0, 1.0)
    r_est = rec / h_pos.clamp_min(clamp_c).unsqueeze(-1)

    cand_exp = cand.unsqueeze(-2)
    diff_sq = (cand_exp - r_est).square().mean(dim=-1)
    p_huber = torch.sqrt(1.0 + diff_sq) - 1.0
    dot_m = (cand_exp * r_est).mean(dim=-1)
    return torch.cat((h_gate * p_huber, h_gate * dot_m), dim=-1)
