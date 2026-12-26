"""Tests for vectorized causal decay-reset linear recurrence and Hebbian memory scans."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
import time

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD

import particlestream.causal_scan as causal_scan_mod
from particlestream.causal_scan import (
    CausalDecayResetMemoryScan,
    causal_decay_reset_scan,
    causal_decay_reset_scan_sequential,
    hebbian_memory_state_dim,
    pack_hebbian_memory_state,
    scan_hebbian_stream_memory,
    scan_hebbian_stream_memory_sequential,
    unpack_hebbian_memory_state,
)


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


DEVICES = _devices()


def _revad_jvp(
    fn,
    primals: tuple[torch.Tensor, ...],
    tangents: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact primal output and full-tensor JVP via double-revAD."""
    req_primals = tuple(p.detach().clone().requires_grad_(True) for p in primals)
    out = fn(*req_primals)
    u = torch.ones_like(out, requires_grad=True)
    grads = torch.autograd.grad(
        (out * u).sum(),
        req_primals,
        create_graph=True,
        allow_unused=True,
    )
    dot = torch.zeros((), device=out.device, dtype=out.dtype)
    for g, t in zip(grads, tangents):
        if g is not None:
            dot = dot + (g * t).sum()
    (jvp,) = torch.autograd.grad(dot, (u,), allow_unused=True)
    if jvp is None:
        jvp = torch.zeros_like(out)
    return out.detach(), jvp.detach()


def _fwad_jvp(
    fn,
    primals: tuple[torch.Tensor, ...],
    tangents: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact primal output and JVP via PyTorch forward-mode AD (fwAD)."""
    with fwAD.dual_level():
        duals = tuple(fwAD.make_dual(p.detach(), t.detach()) for p, t in zip(primals, tangents))
        out_dual = fn(*duals)
        primal, tangent = fwAD.unpack_dual(out_dual)
        if tangent is None:
            tangent = torch.zeros_like(primal)
        return primal.detach(), tangent.detach()


# ---------------------------------------------------------------------------
# 1A. Generalized causal_decay_reset_scan parity, gradients, carry & isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize("t_len", [0, 1, 2, 17, 48])
@pytest.mark.parametrize("decay_val", [0.0, 0.5, 0.999, 1.0])
@pytest.mark.parametrize("ema", [False, True])
def test_causal_scan_scalar_decay_fwd_bwd_parity(
    device: str,
    dtype: torch.dtype,
    tol: float,
    t_len: int,
    decay_val: float,
    ema: bool,
):
    gen = torch.Generator(device="cpu").manual_seed(100 + t_len + int(decay_val * 1000) + int(ema))
    bsz, dim = 3, 7
    # Scale inputs cleanly when ema=False so O(T) cumulative sums stay O(1) in fp32
    # (preventing 1-ULP rounding at |h| ~ 6..15 from dominating absolute fp32 tol).
    scale = 1.0 if ema else 0.25
    u = torch.randn((bsz, t_len, dim), generator=gen, dtype=dtype).to(device) * scale
    h0 = torch.randn((bsz, dim), generator=gen, dtype=dtype).to(device) * scale
    rst = (torch.rand((bsz, t_len), generator=gen) < 0.22).to(device)
    act = (torch.rand((bsz, t_len), generator=gen) > 0.18).to(device)

    # Test with float scalar decay and tensor scalar decay (differentiable)
    d_vec = torch.tensor(decay_val, device=device, dtype=dtype, requires_grad=True)
    d_ref = torch.tensor(decay_val, device=device, dtype=dtype, requires_grad=True)
    u_vec = u.clone().requires_grad_(True)
    u_ref = u.clone().requires_grad_(True)
    h0_vec = h0.clone().requires_grad_(True)
    h0_ref = h0.clone().requires_grad_(True)

    s_vec, f_vec = causal_decay_reset_scan(
        u_vec, d_vec, episode_reset=rst, active_mask=act, init_state=h0_vec, ema=ema
    )
    s_ref, f_ref = causal_decay_reset_scan_sequential(
        u_ref, d_ref, episode_reset=rst, active_mask=act, init_state=h0_ref, ema=ema
    )

    assert s_vec.shape == (bsz, t_len, dim)
    assert f_vec.shape == (bsz, dim)
    assert s_vec.dtype == dtype and f_vec.dtype == dtype
    if t_len > 0:
        assert float((s_vec - s_ref).abs().max().item()) < tol
    assert float((f_vec - f_ref).abs().max().item()) < tol

    # Also check Python float decay matches tensor decay
    s_flt, f_flt = causal_decay_reset_scan(
        u, decay_val, episode_reset=rst, active_mask=act, init_state=h0, ema=ema
    )
    if t_len > 0:
        assert float((s_flt - s_ref).abs().max().item()) < tol
    assert float((f_flt - f_ref).abs().max().item()) < tol

    # Backward parity on inputs, decay, and init_state
    w_s = torch.randn((bsz, t_len, dim), generator=gen, dtype=dtype).to(device)
    w_f = torch.randn((bsz, dim), generator=gen, dtype=dtype).to(device)
    loss_vec = (s_vec * w_s).sum() + (f_vec * w_f).sum()
    loss_ref = (s_ref * w_s).sum() + (f_ref * w_f).sum()
    loss_vec.backward()
    loss_ref.backward()

    if t_len > 0:
        assert u_vec.grad is not None and u_ref.grad is not None
        assert torch.isfinite(u_vec.grad).all()
        assert float((u_vec.grad - u_ref.grad).abs().max().item()) < tol * 20.0

        assert d_vec.grad is not None and d_ref.grad is not None
        assert torch.isfinite(d_vec.grad).all()
        assert float((d_vec.grad - d_ref.grad).abs().max().item()) < tol * 50.0

    assert h0_vec.grad is not None and h0_ref.grad is not None
    assert torch.isfinite(h0_vec.grad).all()
    assert float((h0_vec.grad - h0_ref.grad).abs().max().item()) < tol * 20.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize("decay_kind", ["channel", "time_varying_scalar", "time_varying_full"])
@pytest.mark.parametrize("state_shape", [(), (5,), (3, 4)])
@pytest.mark.parametrize("reset_mode", ["none", "all", "random"])
def test_causal_scan_decay_modes_state_shapes_and_reset_regimes(
    device: str,
    dtype: torch.dtype,
    tol: float,
    decay_kind: str,
    state_shape: tuple[int, ...],
    reset_mode: str,
):
    gen = torch.Generator(device="cpu").manual_seed(2026)
    bsz, t_len = 3, 19
    use_ema = reset_mode == "random"
    scale = 1.0 if use_ema else 0.25
    u = torch.randn((bsz, t_len, *state_shape), generator=gen, dtype=dtype).to(device) * scale

    if decay_kind == "channel":
        d_shape = state_shape
    elif decay_kind == "time_varying_scalar":
        d_shape = (bsz, t_len) + (1,) * len(state_shape)
    else:
        d_shape = (bsz, t_len, *state_shape)

    d = torch.rand(d_shape, generator=gen, dtype=dtype).to(device)
    # Inject exact boundary decays 0.0 and 1.0 when multi-element
    if d.numel() >= 2:
        flat_d = d.reshape(-1)
        flat_d[0] = 0.0
        flat_d[-1] = 1.0

    if reset_mode == "none":
        rst = None
        act = None
    elif reset_mode == "all":
        rst = torch.ones((bsz, t_len), device=device, dtype=torch.bool)
        act = torch.ones((bsz, t_len), device=device, dtype=torch.bool)
    else:
        rst = (torch.rand((bsz, t_len), generator=gen) < 0.25).to(device)
        # Also exercise floating [B, T, 1] active_mask
        act = (torch.rand((bsz, t_len, 1), generator=gen) > 0.20).to(device=device, dtype=dtype)

    for use_init in (False, True):
        h0 = (
            torch.randn((bsz, *state_shape), generator=gen, dtype=dtype).to(device) * scale
            if use_init
            else None
        )
        u_v = u.clone().requires_grad_(True)
        u_r = u.clone().requires_grad_(True)
        d_v = d.clone().requires_grad_(True)
        d_r = d.clone().requires_grad_(True)
        h0_v = h0.clone().requires_grad_(True) if h0 is not None else None
        h0_r = h0.clone().requires_grad_(True) if h0 is not None else None

        s_v, f_v = causal_decay_reset_scan(
            u_v, d_v, episode_reset=rst, active_mask=act, init_state=h0_v, ema=use_ema
        )
        s_r, f_r = causal_decay_reset_scan_sequential(
            u_r, d_r, episode_reset=rst, active_mask=act, init_state=h0_r, ema=use_ema
        )

        assert float((s_v - s_r).abs().max().item()) < tol
        assert float((f_v - f_r).abs().max().item()) < tol

        w = torch.randn_like(s_v)
        (s_v * w).sum().backward()
        (s_r * w).sum().backward()
        assert torch.isfinite(u_v.grad).all() and torch.isfinite(d_v.grad).all()
        assert float((u_v.grad - u_r.grad).abs().max().item()) < tol * 20.0
        assert float((d_v.grad - d_r.grad).abs().max().item()) < tol * 40.0
        if h0_v is not None and h0_r is not None:
            assert float((h0_v.grad - h0_r.grad).abs().max().item()) < tol * 20.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize("ema", [False, True])
def test_causal_scan_multi_chunk_carry(device: str, dtype: torch.dtype, tol: float, ema: bool):
    gen = torch.Generator(device="cpu").manual_seed(303)
    bsz, t_len, dim = 4, 37, 9
    u = torch.randn((bsz, t_len, dim), generator=gen, dtype=dtype).to(device)
    d = torch.rand((bsz, t_len, dim), generator=gen, dtype=dtype).to(device)
    d[:, 5, 0] = 0.0
    d[:, 11, 1] = 1.0
    rst = (torch.rand((bsz, t_len), generator=gen) < 0.2).to(device)
    act = (torch.rand((bsz, t_len), generator=gen) > 0.15).to(device)
    h0 = torch.randn((bsz, dim), generator=gen, dtype=dtype).to(device)

    full_s, full_f = causal_decay_reset_scan(
        u, d, episode_reset=rst, active_mask=act, init_state=h0, ema=ema
    )

    # Split into 3 unequal chunks (including a chunk of length 1)
    cuts = [(0, 14), (14, 15), (15, t_len)]
    carry = h0
    chunks: list[torch.Tensor] = []
    for start, end in cuts:
        cs, carry = causal_decay_reset_scan(
            u[:, start:end],
            d[:, start:end],
            episode_reset=rst[:, start:end],
            active_mask=act[:, start:end],
            init_state=carry,
            ema=ema,
        )
        chunks.append(cs)
    joined = torch.cat(chunks, dim=1)
    assert float((joined - full_s).abs().max().item()) < tol
    assert float((carry - full_f).abs().max().item()) < tol


@pytest.mark.parametrize("device", DEVICES)
def test_causal_scan_exact_zero_future_and_cross_episode_leakage(device: str):
    gen = torch.Generator(device="cpu").manual_seed(404)
    bsz, t_len, dim = 4, 32, 6
    u = torch.randn((bsz, t_len, dim), generator=gen, dtype=torch.float64).to(device)
    d = torch.rand((bsz, t_len, dim), generator=gen, dtype=torch.float64).to(device)
    rst = (torch.rand((bsz, t_len), generator=gen) < 0.15).to(device)
    act = (torch.rand((bsz, t_len), generator=gen) > 0.10).to(device)
    h0 = torch.randn((bsz, dim), generator=gen, dtype=torch.float64).to(device)

    # 1. Exact 0.0 future leakage across multiple cuts
    base_s, _ = causal_decay_reset_scan(u, d, episode_reset=rst, active_mask=act, init_state=h0, ema=True)
    for cut in (1, 7, 16, 31):
        u_fut = u.clone()
        u_fut[:, cut:] = u_fut[:, cut:] * -3.0 + 7.5
        d_fut = d.clone()
        d_fut[:, cut:] = 1.0 - d_fut[:, cut:]
        rst_fut = rst.clone()
        rst_fut[:, cut:] = ~rst_fut[:, cut:]
        act_fut = act.clone()
        act_fut[:, cut:] = ~act_fut[:, cut:]
        fut_s, _ = causal_decay_reset_scan(
            u_fut, d_fut, episode_reset=rst_fut, active_mask=act_fut, init_state=h0, ema=True
        )
        assert float((base_s[:, :cut] - fut_s[:, :cut]).abs().max().item()) == 0.0

    # 2. Exact 0.0 in-block cross-episode leakage
    cut = 13
    rst_mid = torch.zeros((bsz, t_len), device=device, dtype=torch.bool)
    rst_mid[:, cut] = True
    u_past = u.clone()
    u_past[:, :cut] = u_past[:, :cut] * 4.2 - 9.0
    h0_alt = h0 * -5.0 + 2.0

    s_a, f_a = causal_decay_reset_scan(u, d, episode_reset=rst_mid, init_state=h0, ema=True)
    s_b, f_b = causal_decay_reset_scan(u_past, d, episode_reset=rst_mid, init_state=h0_alt, ema=True)
    assert float((s_a[:, cut:] - s_b[:, cut:]).abs().max().item()) == 0.0
    assert float((f_a - f_b).abs().max().item()) == 0.0

    # 3. Exact 0.0 cross-episode leakage across carried init_state when chunk 2 starts with reset
    _, carry_a = causal_decay_reset_scan(u[:, :cut], d[:, :cut], init_state=h0, ema=True)
    _, carry_b = causal_decay_reset_scan(u_past[:, :cut], d[:, :cut], init_state=h0_alt, ema=True)
    rst_c2 = torch.zeros((bsz, t_len - cut), device=device, dtype=torch.bool)
    rst_c2[:, 0] = True
    s2_a, f2_a = causal_decay_reset_scan(
        u[:, cut:], d[:, cut:], episode_reset=rst_c2, init_state=carry_a, ema=True
    )
    s2_b, f2_b = causal_decay_reset_scan(
        u[:, cut:], d[:, cut:], episode_reset=rst_c2, init_state=carry_b, ema=True
    )
    assert float((s2_a - s2_b).abs().max().item()) == 0.0
    assert float((f2_a - f2_b).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_val", [0.0, 0.5, 0.999, 1.0])
@pytest.mark.parametrize("ema", [False, True])
@pytest.mark.parametrize("t_len", [1, 2, 17])
def test_causal_scan_fp64_fwad_vs_revad_jvp(
    device: str, decay_val: float, ema: bool, t_len: int
):
    gen = torch.Generator(device="cpu").manual_seed(505 + t_len)
    bsz, dim = 2, 4
    u = torch.randn((bsz, t_len, dim), generator=gen, dtype=torch.float64).to(device)
    d = torch.full((dim,), decay_val, device=device, dtype=torch.float64)
    h0 = torch.randn((bsz, dim), generator=gen, dtype=torch.float64).to(device)
    rst = (torch.rand((bsz, t_len), generator=gen) < 0.25).to(device)
    act = (torch.rand((bsz, t_len), generator=gen) > 0.20).to(device)

    tu = torch.randn_like(u)
    td = torch.randn_like(d)
    th0 = torch.randn_like(h0)

    def fn(u_in: torch.Tensor, d_in: torch.Tensor, h0_in: torch.Tensor) -> torch.Tensor:
        states, final_s = causal_decay_reset_scan(
            u_in, d_in, episode_reset=rst, active_mask=act, init_state=h0_in, ema=ema
        )
        return torch.cat((states.reshape(bsz, -1), final_s), dim=-1)

    p_fw, j_fw = _fwad_jvp(fn, (u, d, h0), (tu, td, th0))
    p_rv, j_rv = _revad_jvp(fn, (u, d, h0), (tu, td, th0))
    assert torch.isfinite(p_fw).all() and torch.isfinite(j_fw).all()
    assert float((p_fw - p_rv).abs().max().item()) < 1e-13
    assert float((j_fw - j_rv).abs().max().item()) < 1e-10


# ---------------------------------------------------------------------------
# 1B. Fused Hebbian stream-memory scan & CausalDecayResetMemoryScan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize("t_len", [0, 1, 2, 17, 48])
@pytest.mark.parametrize("decay_spec", [0.0, 0.5, 0.999, 1.0, "channel"])
@pytest.mark.parametrize("ema", [True, False])
def test_hebbian_stream_memory_fwd_bwd_parity(
    device: str,
    dtype: torch.dtype,
    tol: float,
    t_len: int,
    decay_spec: float | str,
    ema: bool,
):
    gen = torch.Generator(device="cpu").manual_seed(600 + t_len + int(ema))
    bsz, d_mem = 4, 8
    keys = torch.tanh(torch.randn((bsz, t_len, d_mem), generator=gen, dtype=dtype)).to(device)
    vals = torch.tanh(torch.randn((bsz, t_len, d_mem), generator=gen, dtype=dtype)).to(device)
    act = (torch.rand((bsz, t_len), generator=gen) > 0.15).to(device)
    er = (torch.rand((bsz, t_len), generator=gen) < 0.18).to(device)

    # Guarantee lane 0 starts active w/o reset and lane 1 starts inactive
    if t_len >= 1:
        act[0, : min(4, t_len)] = True
        er[0, : min(4, t_len)] = False
        act[1, 0] = False

    if decay_spec == "channel":
        d_tensor = torch.linspace(0.0, 1.0, d_mem, dtype=dtype).to(device)
    else:
        d_tensor = torch.tensor(float(decay_spec), device=device, dtype=dtype)

    # Non-zero init_lane_state explicitly exercising step_count0 == 0 with NONZERO prev_key0 & mat0!
    mat0 = torch.randn((bsz, d_mem, d_mem), generator=gen, dtype=dtype).to(device) * 0.25
    prev_k0 = torch.tanh(torch.randn((bsz, d_mem), generator=gen, dtype=dtype)).to(device)
    step0 = torch.tensor([[5.0], [3.0], [0.0], [1.0]], device=device, dtype=dtype)
    init_state = pack_hebbian_memory_state(mat0, prev_k0, step0)

    for state_in in (None, init_state):
        k_v = keys.clone().requires_grad_(True)
        v_v = vals.clone().requires_grad_(True)
        d_v = d_tensor.clone().requires_grad_(True)
        k_r = keys.clone().requires_grad_(True)
        v_r = vals.clone().requires_grad_(True)
        d_r = d_tensor.clone().requires_grad_(True)

        out_v, st_v = scan_hebbian_stream_memory(
            k_v, v_v, d_v, active_mask=act, episode_reset=er, init_lane_state=state_in, ema=ema
        )
        out_r, st_r = scan_hebbian_stream_memory_sequential(
            k_r, v_r, d_r, active_mask=act, episode_reset=er, init_lane_state=state_in, ema=ema
        )

        assert out_v.shape == (bsz, t_len, 2 * d_mem)
        assert st_v.shape == (bsz, hebbian_memory_state_dim(d_mem))
        assert not st_v.requires_grad
        if t_len > 0:
            assert float((out_v - out_r).abs().max().item()) < tol
        assert float((st_v - st_r).abs().max().item()) < tol

        if t_len > 0:
            w = torch.randn_like(out_v)
            (out_v * w).sum().backward()
            (out_r * w).sum().backward()
            assert torch.isfinite(k_v.grad).all() and torch.isfinite(v_v.grad).all()
            assert torch.isfinite(d_v.grad).all()
            assert float((k_v.grad - k_r.grad).abs().max().item()) < tol * 25.0
            assert float((v_v.grad - v_r.grad).abs().max().item()) < tol * 25.0
            assert float((d_v.grad - d_r.grad).abs().max().item()) < tol * 50.0


@pytest.mark.parametrize("device", DEVICES)
def test_hebbian_step_count_zero_ignores_nonzero_prev_key0(device: str):
    """step_count0 == 0 must NEVER write outer(v_0, prev_key0) even when prev_key0 != 0."""
    gen = torch.Generator(device="cpu").manual_seed(707)
    bsz, t_len, d_mem = 2, 6, 6
    keys = torch.tanh(torch.randn((bsz, t_len, d_mem), generator=gen, dtype=torch.float64)).to(device)
    vals = torch.tanh(torch.randn((bsz, t_len, d_mem), generator=gen, dtype=torch.float64)).to(device)
    decays = torch.linspace(0.2, 0.95, d_mem, dtype=torch.float64).to(device)
    mat0 = torch.randn((bsz, d_mem, d_mem), generator=gen, dtype=torch.float64).to(device) * 0.2
    step0 = torch.zeros((bsz, 1), device=device, dtype=torch.float64)

    pk_zero = torch.zeros((bsz, d_mem), device=device, dtype=torch.float64)
    pk_huge = torch.full((bsz, d_mem), 123.45, device=device, dtype=torch.float64)
    st_zero = pack_hebbian_memory_state(mat0, pk_zero, step0)
    st_huge = pack_hebbian_memory_state(mat0, pk_huge, step0)

    out_a, fin_a = scan_hebbian_stream_memory(keys, vals, decays, init_lane_state=st_zero)
    out_b, fin_b = scan_hebbian_stream_memory(keys, vals, decays, init_lane_state=st_huge)
    assert float((out_a - out_b).abs().max().item()) == 0.0
    assert float((fin_a - fin_b).abs().max().item()) == 0.0

    # Also verify exact match with sequential reference
    out_ref, fin_ref = scan_hebbian_stream_memory_sequential(keys, vals, decays, init_lane_state=st_huge)
    assert float((out_b - out_ref).abs().max().item()) < 1e-13
    assert float((fin_b - fin_ref).abs().max().item()) < 1e-13


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-6), (torch.float64, 1e-13)])
def test_hebbian_module_multi_chunk_and_step_by_step_carry(
    device: str, dtype: torch.dtype, tol: float
):
    mod = CausalDecayResetMemoryScan(
        input_dim=12, mem_dim=8, decay_min=0.4, decay_max=0.99, seed=77
    ).to(device=device, dtype=dtype)
    gen = torch.Generator(device="cpu").manual_seed(808)
    bsz, t_len = 4, 29
    x = torch.randn((bsz, t_len, 12), generator=gen, dtype=dtype).to(device)
    # Exercise float [B, T, 1] active_mask (like pm_seq) + bool episode_reset
    pm = (torch.rand((bsz, t_len, 1), generator=gen) > 0.14).to(device=device, dtype=dtype)
    er = (torch.rand((bsz, t_len), generator=gen) < 0.18).to(device=device)
    pm[0, :5, 0] = 1.0
    er[0, :5] = False

    # Full vectorized vs sequential
    out_full, st_full = mod(x, active_mask=pm, episode_reset=er)
    out_seq, st_seq = mod.forward_sequential(x, active_mask=pm, episode_reset=er)
    assert float((out_full - out_seq).abs().max().item()) < tol
    assert float((st_full - st_seq).abs().max().item()) < tol

    # Two-chunk carry: [chunk1 | chunk2] == full
    split = 13
    c1_out, c1_st = mod(x[:, :split], active_mask=pm[:, :split], episode_reset=er[:, :split])
    c2_out, c2_st = mod(
        x[:, split:],
        active_mask=pm[:, split:],
        episode_reset=er[:, split:],
        init_lane_state=c1_st,
    )
    assert float((torch.cat((c1_out, c2_out), dim=1) - out_full).abs().max().item()) < tol
    assert float((c2_st - st_full).abs().max().item()) < tol

    # Step-by-step T == 1 carry == full
    carry: torch.Tensor | None = None
    step_outs: list[torch.Tensor] = []
    for t in range(t_len):
        ot, carry = mod(
            x[:, t : t + 1],
            active_mask=pm[:, t : t + 1],
            episode_reset=er[:, t : t + 1],
            init_lane_state=carry,
        )
        step_outs.append(ot)
    assert float((torch.cat(step_outs, dim=1) - out_full).abs().max().item()) < tol
    assert carry is not None
    assert float((carry - st_full).abs().max().item()) < tol


@pytest.mark.parametrize("device", DEVICES)
def test_hebbian_all_reset_no_reset_and_disable_memory(device: str):
    mod = CausalDecayResetMemoryScan(input_dim=10, mem_dim=6, seed=99).to(
        device=device, dtype=torch.float64
    )
    gen = torch.Generator(device="cpu").manual_seed(909)
    bsz, t_len = 3, 15
    x = torch.randn((bsz, t_len, 10), generator=gen, dtype=torch.float64).to(device)

    # All-reset (active=True, episode_reset=True)
    er_all = torch.ones((bsz, t_len), device=device, dtype=torch.bool)
    out_v, st_v = mod(x, episode_reset=er_all)
    out_r, st_r = mod.forward_sequential(x, episode_reset=er_all)
    assert float((out_v - out_r).abs().max().item()) < 1e-13
    assert float((st_v - st_r).abs().max().item()) < 1e-13

    # All-inactive (active_mask=False)
    act_none = torch.zeros((bsz, t_len), device=device, dtype=torch.bool)
    out_inact, st_inact = mod(x, active_mask=act_none)
    assert float(out_inact.abs().max().item()) == 0.0
    assert float(st_inact.abs().max().item()) == 0.0

    # No-reset
    out_nr_v, st_nr_v = mod(x)
    out_nr_r, st_nr_r = mod.forward_sequential(x)
    assert float((out_nr_v - out_nr_r).abs().max().item()) < 1e-13
    assert float((st_nr_v - st_nr_r).abs().max().item()) < 1e-13

    # disable_memory=True yields exact 0.0 readout and state
    out_dis, st_dis = mod(x, init_lane_state=st_nr_v, disable_memory=True)
    assert float(out_dis.abs().max().item()) == 0.0
    assert float(st_dis.abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_hebbian_exact_zero_future_and_cross_episode_leakage(device: str):
    mod = CausalDecayResetMemoryScan(input_dim=14, mem_dim=8, seed=111).to(
        device=device, dtype=torch.float64
    )
    gen = torch.Generator(device="cpu").manual_seed(1010)
    bsz, t_len = 4, 28
    x = torch.randn((bsz, t_len, 14), generator=gen, dtype=torch.float64).to(device)
    act = (torch.rand((bsz, t_len), generator=gen) > 0.12).to(device)
    er = (torch.rand((bsz, t_len), generator=gen) < 0.15).to(device)

    # 1. Exact 0.0 future leakage
    base_out, _ = mod(x, active_mask=act, episode_reset=er)
    for cut in (1, 10, 27):
        x_fut = x.clone()
        x_fut[:, cut:] = x_fut[:, cut:] * -2.0 + 5.0
        fut_out, _ = mod(x_fut, active_mask=act, episode_reset=er)
        assert float((base_out[:, :cut] - fut_out[:, :cut]).abs().max().item()) == 0.0

    # 2. Exact 0.0 in-block cross-episode leakage (via episode_reset AND via inactive slot)
    cut = 12
    er_split = torch.zeros((bsz, t_len), device=device, dtype=torch.bool)
    er_split[:, cut] = True
    x_past = x.clone()
    x_past[:, :cut] = x_past[:, :cut] * -3.0 + 4.0

    out_a, st_a = mod(x, episode_reset=er_split)
    out_b, st_b = mod(x_past, episode_reset=er_split)
    assert float((out_a[:, cut:] - out_b[:, cut:]).abs().max().item()) == 0.0
    assert float((st_a - st_b).abs().max().item()) == 0.0

    act_split = torch.ones((bsz, t_len), device=device, dtype=torch.bool)
    act_split[:, cut] = False
    out_ia, st_ia = mod(x, active_mask=act_split)
    out_ib, st_ib = mod(x_past, active_mask=act_split)
    assert float((out_ia[:, cut:] - out_ib[:, cut:]).abs().max().item()) == 0.0
    assert float((st_ia - st_ib).abs().max().item()) == 0.0

    # 3. Exact 0.0 cross-episode leakage across carried init_lane_state when chunk 2 starts with reset
    _, carry_a = mod(x[:, :cut])
    _, carry_b = mod(x_past[:, :cut])
    er_c2 = torch.zeros((bsz, t_len - cut), device=device, dtype=torch.bool)
    er_c2[:, 0] = True
    out2_a, st2_a = mod(x[:, cut:], episode_reset=er_c2, init_lane_state=carry_a)
    out2_b, st2_b = mod(x[:, cut:], episode_reset=er_c2, init_lane_state=carry_b)
    assert float((out2_a - out2_b).abs().max().item()) == 0.0
    assert float((st2_a - st2_b).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_val", [0.0, 0.5, 0.999, 1.0])
@pytest.mark.parametrize("ema", [True, False])
def test_hebbian_stream_memory_fp64_fwad_vs_revad_jvp(
    device: str, decay_val: float, ema: bool
):
    gen = torch.Generator(device="cpu").manual_seed(1212)
    bsz, t_len, d_mem = 3, 12, 6
    keys = torch.tanh(torch.randn((bsz, t_len, d_mem), generator=gen, dtype=torch.float64)).to(device)
    vals = torch.tanh(torch.randn((bsz, t_len, d_mem), generator=gen, dtype=torch.float64)).to(device)
    dec = torch.full((d_mem,), decay_val, device=device, dtype=torch.float64)
    act = (torch.rand((bsz, t_len), generator=gen) > 0.15).to(device)
    er = (torch.rand((bsz, t_len), generator=gen) < 0.20).to(device)
    mat0 = torch.randn((bsz, d_mem, d_mem), generator=gen, dtype=torch.float64).to(device) * 0.2
    pk0 = torch.tanh(torch.randn((bsz, d_mem), generator=gen, dtype=torch.float64)).to(device)
    sc0 = torch.tensor([[4.0], [0.0], [2.0]], device=device, dtype=torch.float64)
    init_state = pack_hebbian_memory_state(mat0, pk0, sc0)

    tk = torch.randn_like(keys)
    tv = torch.randn_like(vals)
    td = torch.randn_like(dec)

    def fn(k_in: torch.Tensor, v_in: torch.Tensor, d_in: torch.Tensor) -> torch.Tensor:
        out, _ = scan_hebbian_stream_memory(
            k_in,
            v_in,
            d_in,
            active_mask=act,
            episode_reset=er,
            init_lane_state=init_state,
            ema=ema,
            detach_state=True,
        )
        return out

    p_fw, j_fw = _fwad_jvp(fn, (keys, vals, dec), (tk, tv, td))
    p_rv, j_rv = _revad_jvp(fn, (keys, vals, dec), (tk, tv, td))
    assert torch.isfinite(p_fw).all() and torch.isfinite(j_fw).all()
    assert torch.isfinite(j_rv).all()
    assert float((p_fw - p_rv).abs().max().item()) < 1e-13
    assert float((j_fw - j_rv).abs().max().item()) < 1e-10

    # Also verify fwAD vs revAD when detach_state=False (differentiating final_lane_state too)
    def fn_with_state(k_in: torch.Tensor, v_in: torch.Tensor, d_in: torch.Tensor) -> torch.Tensor:
        out, st = scan_hebbian_stream_memory(
            k_in,
            v_in,
            d_in,
            active_mask=act,
            episode_reset=er,
            init_lane_state=init_state,
            ema=ema,
            detach_state=False,
        )
        return torch.cat((out.reshape(bsz, -1), st), dim=-1)

    p_fw2, j_fw2 = _fwad_jvp(fn_with_state, (keys, vals, dec), (tk, tv, td))
    p_rv2, j_rv2 = _revad_jvp(fn_with_state, (keys, vals, dec), (tk, tv, td))
    assert torch.isfinite(p_fw2).all() and torch.isfinite(j_fw2).all() and torch.isfinite(j_rv2).all()
    assert float((p_fw2 - p_rv2).abs().max().item()) < 1e-13
    assert float((j_fw2 - j_rv2).abs().max().item()) < 1e-10

    # Verify detached final_lane_state strips fwAD dual tangent cleanly
    with fwAD.dual_level():
        dk = fwAD.make_dual(keys, tk)
        dv = fwAD.make_dual(vals, tv)
        dd = fwAD.make_dual(dec, td)
        out_dual, st_dual = scan_hebbian_stream_memory(
            dk, dv, dd, active_mask=act, episode_reset=er, init_lane_state=init_state, ema=ema
        )
        _, out_tan = fwAD.unpack_dual(out_dual)
        _, st_tan = fwAD.unpack_dual(st_dual)
        assert out_tan is not None and torch.isfinite(out_tan).all()
        assert st_tan is None


@pytest.mark.parametrize("device", DEVICES)
def test_hebbian_module_fp64_fwad_vs_revad_jvp(device: str):
    mod = CausalDecayResetMemoryScan(
        input_dim=10, mem_dim=6, decays=[0.0, 0.25, 0.5, 0.85, 0.99, 1.0], seed=1313
    ).to(device=device, dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(1414)
    x = torch.randn((2, 11, 10), generator=gen, dtype=torch.float64).to(device)
    tx = torch.randn_like(x)
    act = (torch.rand((2, 11), generator=gen) > 0.15).to(device)
    er = (torch.rand((2, 11), generator=gen) < 0.20).to(device)

    def fn(x_in: torch.Tensor) -> torch.Tensor:
        out, _ = mod(x_in, active_mask=act, episode_reset=er)
        return out

    p_fw, j_fw = _fwad_jvp(fn, (x,), (tx,))
    p_rv, j_rv = _revad_jvp(fn, (x,), (tx,))
    assert torch.isfinite(p_fw).all() and torch.isfinite(j_fw).all() and torch.isfinite(j_rv).all()
    assert float((p_fw - p_rv).abs().max().item()) < 1e-13
    assert float((j_fw - j_rv).abs().max().item()) < 1e-10

    # Joint input + projection weights fwAD vs revAD via functional_call
    wk = mod.key_proj.weight.detach()
    wv = mod.val_proj.weight.detach()
    twk = torch.randn_like(wk)
    twv = torch.randn_like(wv)

    def fn_joint(x_in: torch.Tensor, wk_in: torch.Tensor, wv_in: torch.Tensor) -> torch.Tensor:
        out, _ = torch.func.functional_call(
            mod,
            {"key_proj.weight": wk_in, "val_proj.weight": wv_in},
            (x_in,),
            {"active_mask": act, "episode_reset": er},
        )
        return out

    p_fw_j, j_fw_j = _fwad_jvp(fn_joint, (x, wk, wv), (tx, twk, twv))
    p_rv_j, j_rv_j = _revad_jvp(fn_joint, (x, wk, wv), (tx, twk, twv))
    assert torch.isfinite(p_fw_j).all() and torch.isfinite(j_fw_j).all() and torch.isfinite(j_rv_j).all()
    assert float((p_fw_j - p_rv_j).abs().max().item()) < 1e-13
    assert float((j_fw_j - j_rv_j).abs().max().item()) < 1e-10

    # Also verify module backward gradient parity (vec vs seq) on x_seq, key_proj, val_proj
    x_v = x.clone().requires_grad_(True)
    x_r = x.clone().requires_grad_(True)
    w = torch.randn((2, 11, 12), generator=gen, dtype=torch.float64).to(device)
    out_v, _ = mod(x_v, active_mask=act, episode_reset=er)
    (out_v * w).sum().backward()
    gx_v = x_v.grad.detach().clone()
    gwk_v = mod.key_proj.weight.grad.detach().clone()
    gwv_v = mod.val_proj.weight.grad.detach().clone()
    mod.zero_grad(set_to_none=True)

    out_r, _ = mod.forward_sequential(x_r, active_mask=act, episode_reset=er)
    (out_r * w).sum().backward()
    gx_r = x_r.grad.detach().clone()
    gwk_r = mod.key_proj.weight.grad.detach().clone()
    gwv_r = mod.val_proj.weight.grad.detach().clone()
    mod.zero_grad(set_to_none=True)
    assert float((gx_v - gx_r).abs().max().item()) < 1e-13
    assert float((gwk_v - gwk_r).abs().max().item()) < 1e-13
    assert float((gwv_v - gwv_r).abs().max().item()) < 1e-13

    # Also verify deterministic seed initialization
    mod_a = CausalDecayResetMemoryScan(input_dim=10, mem_dim=6, seed=2026)
    mod_b = CausalDecayResetMemoryScan(input_dim=10, mem_dim=6, seed=2026)
    assert torch.equal(mod_a.key_proj.weight, mod_b.key_proj.weight)
    assert torch.equal(mod_a.val_proj.weight, mod_b.val_proj.weight)
    assert torch.equal(mod_a.decays, mod_b.decays)


# ---------------------------------------------------------------------------
# Autocast safety, state helpers, validation guards & static/runtime audits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_autocast_disabled_inside_recurrence(device: str):
    gen = torch.Generator(device="cpu").manual_seed(1515)
    u = torch.randn((2, 24, 8), generator=gen, dtype=torch.float32).to(device)
    d = torch.full((8,), 0.95, device=device, dtype=torch.float32)

    s_ref, f_ref = causal_decay_reset_scan(u, d, ema=True)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=True):
        s_amp, f_amp = causal_decay_reset_scan(u, d, ema=True)
    assert s_amp.dtype == torch.float32 and f_amp.dtype == torch.float32
    assert float((s_amp - s_ref).abs().max().item()) == 0.0
    assert float((f_amp - f_ref).abs().max().item()) == 0.0

    # Same for CausalDecayResetMemoryScan under active bfloat16 autocast
    mod = CausalDecayResetMemoryScan(input_dim=8, mem_dim=6, seed=1616).to(device=device)
    x = torch.randn((2, 16, 8), generator=gen, dtype=torch.float32).to(device)
    m_ref, st_ref = mod(x)
    with torch.amp.autocast(device_type=device, dtype=torch.bfloat16, enabled=True):
        m_amp, st_amp = mod(x)
    assert m_amp.dtype == torch.float32 and st_amp.dtype == torch.float32
    assert float((m_amp - m_ref).abs().max().item()) == 0.0
    assert float((st_amp - st_ref).abs().max().item()) == 0.0


def test_pack_unpack_reset_slots_and_validation_guards():
    mod = CausalDecayResetMemoryScan(input_dim=10, mem_dim=5, seed=42)
    assert mod.mem_state_dim == 5 * 5 + 5 + 1 == hebbian_memory_state_dim(5)
    assert mod.output_dim == 10

    st0 = mod.initial_state(4)
    assert st0.shape == (4, 31) and torch.count_nonzero(st0) == 0

    mat = torch.randn(4, 5, 5)
    pk = torch.randn(4, 5)
    sc = torch.tensor([[1.0], [2.0], [0.0], [7.0]])
    packed = pack_hebbian_memory_state(mat, pk, sc)
    u_mat, u_pk, u_sc = unpack_hebbian_memory_state(packed, 5)
    assert torch.equal(u_mat, mat)
    assert torch.equal(u_pk, pk)
    assert torch.equal(u_sc, sc)
    # 1D step_count accepted by pack
    assert torch.equal(pack_hebbian_memory_state(mat, pk, sc.squeeze(-1)), packed)

    # reset_slots is bit-exact and non-mutating
    snap = packed.clone()
    mask = torch.tensor([True, False, True, False])
    after = mod.reset_slots(packed, mask)
    assert torch.equal(packed, snap)
    assert torch.count_nonzero(after[mask]) == 0
    assert torch.equal(after[~mask], snap[~mask])

    # Validation guards
    with pytest.raises(ValueError, match="decay"):
        causal_decay_reset_scan(torch.randn(2, 4, 3), -0.1)
    with pytest.raises(ValueError, match="decay"):
        causal_decay_reset_scan(torch.randn(2, 4, 3), 1.1)
    with pytest.raises(ValueError, match="BoolTensor"):
        causal_decay_reset_scan(torch.randn(2, 4, 3), 0.5, episode_reset=torch.ones(2, 4))
    with pytest.raises(ValueError, match="broadcast"):
        causal_decay_reset_scan(torch.randn(2, 4, 3), torch.ones(5))
    with pytest.raises(ValueError, match="mem_dim"):
        unpack_hebbian_memory_state(torch.zeros(2, 10), 5)
    with pytest.raises(ValueError, match="decay_min"):
        CausalDecayResetMemoryScan(input_dim=4, mem_dim=4, decay_min=0.9, decay_max=0.5)


def test_static_ast_and_runtime_zero_norm_zero_softmax_zero_aux_loss_and_fwad_flag():
    """Static AST + runtime audit of particlestream/causal_scan.py invariants."""
    src_path = Path(inspect.getsourcefile(causal_scan_mod) or causal_scan_mod.__file__)
    assert src_path.name == "causal_scan.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    forbidden_attr_names = {
        # Normalization modules & functionals
        "LayerNorm",
        "RMSNorm",
        "BatchNorm1d",
        "BatchNorm2d",
        "BatchNorm3d",
        "SyncBatchNorm",
        "GroupNorm",
        "InstanceNorm1d",
        "InstanceNorm2d",
        "InstanceNorm3d",
        "LocalResponseNorm",
        "layer_norm",
        "rms_norm",
        "batch_norm",
        "group_norm",
        "instance_norm",
        "normalize",
        # Softmax & attention
        "Softmax",
        "LogSoftmax",
        "softmax",
        "log_softmax",
        "scaled_dot_product_attention",
        "MultiheadAttention",
        # Output-head squashing module classes
        "Tanh",
        "Sigmoid",
        # Auxiliary losses
        "cross_entropy",
        "kl_div",
        "mse_loss",
        "l1_loss",
        "smooth_l1_loss",
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
        "nll_loss",
        # Numerically unstable recurrence ops forbidden in causal_scan
        "log",
        "exp",
        "cumprod",
    }

    found_forbidden: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attr_names:
            found_forbidden.append(f"attr:{node.attr}")
        elif isinstance(node, ast.Name) and node.id in forbidden_attr_names:
            found_forbidden.append(f"name:{node.id}")
    assert found_forbidden == [], f"Forbidden ops found in causal_scan.py: {found_forbidden}"

    # Runtime module audit
    mod = CausalDecayResetMemoryScan(input_dim=16, mem_dim=8, seed=7)
    assert getattr(mod, "_fwad_path_is_attn_free", False) is True
    assert getattr(CausalDecayResetMemoryScan, "_fwad_path_is_attn_free", False) is True

    forbidden_mod_types = (
        nn.LayerNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        nn.LocalResponseNorm,
        nn.Softmax,
        nn.LogSoftmax,
        nn.Tanh,
        nn.Sigmoid,
        nn.MultiheadAttention,
    )
    if hasattr(nn, "RMSNorm"):
        forbidden_mod_types = (*forbidden_mod_types, nn.RMSNorm)

    for sub in mod.modules():
        assert not isinstance(sub, forbidden_mod_types), f"Forbidden module {type(sub)}"

    # Confirm ParticleGAN unified_v22 _critic_needs_fwad_attn_mode recognizes attn-free fast path
    from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode

    assert _critic_needs_fwad_attn_mode(mod) is False

    class _DummyCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mem = CausalDecayResetMemoryScan(input_dim=16, mem_dim=8, seed=7)
            self.head = nn.Linear(16, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            ctx, _ = self.mem(x)
            return self.head(ctx).sum(dim=(1, 2))

    # Even without explicit flag on outer critic, bytecode scan finds zero attn/norm/softmax ops
    assert _critic_needs_fwad_attn_mode(_DummyCritic()) is False


@pytest.mark.parametrize("device", DEVICES)
def test_microbenchmark_smoke_vectorized_vs_sequential(device: str):
    """Non-flaky microbenchmark smoke test (logs timings without hard wall-clock assertions)."""
    gen = torch.Generator(device="cpu").manual_seed(2027)
    bsz, t_len, d_mem = 4, 48, 16
    u = torch.randn((bsz, t_len, d_mem), generator=gen, dtype=torch.float32).to(device)
    dec = torch.linspace(0.5, 0.99, d_mem, dtype=torch.float32).to(device)
    rst = (torch.rand((bsz, t_len), generator=gen) < 0.1).to(device)

    mod = CausalDecayResetMemoryScan(input_dim=d_mem, mem_dim=d_mem, seed=5).to(device)

    # Warmup
    _ = causal_decay_reset_scan(u, dec, episode_reset=rst)
    _ = causal_decay_reset_scan_sequential(u, dec, episode_reset=rst)
    _ = mod(u, episode_reset=rst)
    _ = mod.forward_sequential(u, episode_reset=rst)
    if device == "cuda":
        torch.cuda.synchronize()

    iters = 5
    t0 = time.perf_counter()
    for _ in range(iters):
        s_vec, _ = causal_decay_reset_scan(u, dec, episode_reset=rst)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_scan_vec = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        s_seq, _ = causal_decay_reset_scan_sequential(u, dec, episode_reset=rst)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_scan_seq = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        m_vec, _ = mod(u, episode_reset=rst)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_heb_vec = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        m_seq, _ = mod.forward_sequential(u, episode_reset=rst)
    if device == "cuda":
        torch.cuda.synchronize()
    dt_heb_seq = (time.perf_counter() - t0) / iters

    assert float((s_vec - s_seq).abs().max().item()) < 1e-6
    assert float((m_vec - m_seq).abs().max().item()) < 1e-6
    assert dt_scan_vec > 0.0 and dt_scan_seq > 0.0
    assert dt_heb_vec > 0.0 and dt_heb_seq > 0.0
    print(
        f"[microbench {device} B={bsz} T={t_len} D={d_mem}] "
        f"scan vec={dt_scan_vec * 1e3:.3f}ms seq={dt_scan_seq * 1e3:.3f}ms | "
        f"hebbian vec={dt_heb_vec * 1e3:.3f}ms seq={dt_heb_seq * 1e3:.3f}ms"
    )
