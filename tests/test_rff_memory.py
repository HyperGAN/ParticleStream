"""Tests for zero-norm multi-scale phrase-keyed RFF Delta-Rule associative memory."""
from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
import time

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD
import torch.nn.functional as F

import particlestream.rff_memory as rff_mod
from particlestream.rff_memory import MultiScaleRFFDeltaMemory, rff_match_features


def _make_random_masks(
    batch: int,
    seq_len: int,
    gen: torch.Generator,
    *,
    p_inactive: float = 0.15,
    p_reset: float = 0.20,
    force_active_reset: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    active_mask = torch.rand((batch, seq_len), generator=gen) >= p_inactive
    episode_reset = torch.rand((batch, seq_len), generator=gen) < p_reset
    if force_active_reset and seq_len >= 2:
        # Guarantee at least one explicit active+reset step per batch row.
        pos = min(1, seq_len - 1)
        active_mask[:, pos] = True
        episode_reset[:, pos] = True
    return active_mask, episode_reset


def _rms_unit_particles(n: int, dim: int, gen: torch.Generator, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Create distinct continuous OOD particles with unit per-coordinate RMS (||x||_2 = sqrt(D))."""
    raw = torch.randn((n, dim), generator=gen, dtype=dtype)
    rms = (raw.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
    return raw / rms


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    num = (a * b).sum(dim=-1)
    den = (a.square().sum(dim=-1) * b.square().sum(dim=-1)).sqrt().clamp_min(1e-12)
    return num / den


def _fwad_vs_revad_jvp(
    fn,
    inputs: tuple[torch.Tensor, ...],
    tangents: tuple[torch.Tensor, ...],
) -> tuple[float, float, float]:
    """Compare forward-mode JVP against reverse-mode <grad, tangent> on a scalar function."""
    with fwAD.dual_level():
        dual_inputs = tuple(fwAD.make_dual(x, t) for x, t in zip(inputs, tangents))
        dual_out = fn(*dual_inputs)
        _, jvp_fw_t = fwAD.unpack_dual(dual_out)
        assert jvp_fw_t is not None, "fwAD tangent unexpectedly None"
        jvp_fw = float(jvp_fw_t.item())

    rev_inputs = tuple(x.detach().clone().requires_grad_(True) for x in inputs)
    rev_out = fn(*rev_inputs)
    grads = torch.autograd.grad(rev_out, rev_inputs, allow_unused=True)
    jvp_rev = 0.0
    for g, t in zip(grads, tangents):
        if g is not None:
            jvp_rev += float((g * t).sum().item())
    return jvp_fw, jvp_rev, abs(jvp_fw - jvp_rev)


# ---------------------------------------------------------------------------
# 1. Public Exports, Validation, Frozen Buffers & Packed State Layout
# ---------------------------------------------------------------------------


def test_public_exports_and_validation_guards():
    assert rff_mod.__all__ == ["MultiScaleRFFDeltaMemory", "rff_match_features"]

    with pytest.raises(ValueError, match="dim"):
        MultiScaleRFFDeltaMemory(0)
    with pytest.raises(ValueError, match="value_dim"):
        MultiScaleRFFDeltaMemory(8, value_dim=0)
    with pytest.raises(ValueError, match="k_wins"):
        MultiScaleRFFDeltaMemory(8, k_wins=())
    with pytest.raises(ValueError, match="k_wins"):
        MultiScaleRFFDeltaMemory(8, k_wins=(3, 2))
    with pytest.raises(ValueError, match="k_wins"):
        MultiScaleRFFDeltaMemory(8, k_wins=(2, 2))
    with pytest.raises(ValueError, match="k_wins"):
        MultiScaleRFFDeltaMemory(8, k_wins=(0, 2))
    with pytest.raises(ValueError, match="d_k"):
        MultiScaleRFFDeltaMemory(8, d_k=0)
    with pytest.raises(ValueError, match="omega"):
        MultiScaleRFFDeltaMemory(8, omega=0.0)
    with pytest.raises(ValueError, match="gamma"):
        MultiScaleRFFDeltaMemory(8, gamma=1.1)
    with pytest.raises(ValueError, match="gamma"):
        MultiScaleRFFDeltaMemory(8, gamma=-0.1)

    mem_het = MultiScaleRFFDeltaMemory(dim=6, value_dim=10, d_k=32)
    with pytest.raises(ValueError, match="v_seq must be provided"):
        mem_het(torch.randn(2, 4, 6))
    with pytest.raises(ValueError, match="v_seq must have shape"):
        mem_het(torch.randn(2, 4, 6), v_seq=torch.randn(2, 4, 7))
    with pytest.raises(ValueError, match="episode_reset"):
        mem_het(torch.randn(2, 4, 6), v_seq=torch.randn(2, 4, 10), episode_reset=torch.zeros(2, 4))

    with pytest.raises(ValueError, match="hit_full"):
        rff_match_features(torch.randn(2, 4), torch.randn(2, 2, 4), torch.randn(2, 2), hit_deadzone=0.8, hit_full=0.4)
    with pytest.raises(ValueError, match="unbias_clamp"):
        rff_match_features(torch.randn(2, 4), torch.randn(2, 2, 4), torch.randn(2, 2), unbias_clamp=0.0)
    with pytest.raises(ValueError, match="rff_recall"):
        rff_match_features(torch.randn(2, 4), torch.randn(2, 2, 5), torch.randn(2, 2))
    with pytest.raises(ValueError, match="rff_hit"):
        rff_match_features(torch.randn(2, 4), torch.randn(2, 2, 4), torch.randn(2, 3))


def test_deterministic_frozen_rff_buffers_bounded_energy_and_state_packing():
    m1 = MultiScaleRFFDeltaMemory(dim=8, value_dim=5, k_wins=(2, 3), d_k=128, omega=5.0, seed=2026)
    m2 = MultiScaleRFFDeltaMemory(dim=8, value_dim=5, k_wins=(2, 3), d_k=128, omega=5.0, seed=2026)
    m3 = MultiScaleRFFDeltaMemory(dim=8, value_dim=5, k_wins=(2, 3), d_k=128, omega=5.0, seed=9999)

    assert list(m1.parameters()) == []
    sd = m1.state_dict()
    assert set(sd.keys()) == {"rff_w_0", "rff_b_0", "rff_w_1", "rff_b_1"}
    for name, buf in m1.named_buffers():
        assert not buf.requires_grad
        assert torch.equal(buf, dict(m2.named_buffers())[name])
        assert not torch.equal(buf, dict(m3.named_buffers())[name])

    # Verify bounded RFF energy ||phi_h(u)||_2^2 <= 2.0 everywhere.
    u0 = torch.randn(32, 2 * 8) * 10.0
    phi0 = m1._rff_features(0, u0, u0.device, torch.float32)
    energies = phi0.square().sum(dim=-1)
    assert float(energies.max().item()) <= 2.0 + 1e-6

    # Verify packed state layout and exact round-trip.
    expected_state_dim = 2 * (5 + 1) * 128 + 3 * 8 + 1
    assert m1.state_dim == expected_state_dim

    init = m1.init_state(4, dtype=torch.float64)
    assert init.shape == (4, expected_state_dim)
    assert init.dtype == torch.float64
    assert torch.count_nonzero(init) == 0

    gen = torch.Generator().manual_seed(11)
    s_mat = torch.randn(4, 2, 6, 128, generator=gen, dtype=torch.float64)
    tail = torch.randn(4, 3, 8, generator=gen, dtype=torch.float64)
    tail_len = torch.tensor([[0], [1], [2], [3]], dtype=torch.long)
    packed = m1.pack_state(s_mat, tail, tail_len)
    assert packed.shape == (4, expected_state_dim)
    s_u, t_u, l_u = m1.unpack_state(packed)
    assert torch.equal(s_u, s_mat)
    assert torch.equal(t_u, tail)
    assert l_u.dtype == torch.long
    assert l_u.shape == (4, 1)
    assert torch.equal(l_u, tail_len)
    assert torch.equal(m1.pack_state(s_u, t_u, l_u), packed)


# ---------------------------------------------------------------------------
# 2. Static AST & Runtime Zero-Norm / Zero-Softmax / Zero-Aux-Loss Audit
# ---------------------------------------------------------------------------


def test_zero_norm_zero_softmax_zero_aux_loss_and_fwad_attn_free_audit():
    # Runtime module audit
    mem = MultiScaleRFFDeltaMemory(dim=8, k_wins=(2, 3), d_k=64)
    assert MultiScaleRFFDeltaMemory._fwad_path_is_attn_free is True
    assert getattr(mem, "_fwad_path_is_attn_free", False) is True
    assert list(mem.parameters()) == []

    forbidden_module_names = (
        "LayerNorm",
        "RMSNorm",
        "BatchNorm",
        "SyncBatchNorm",
        "GroupNorm",
        "InstanceNorm",
        "LocalResponseNorm",
        "Softmax",
        "LogSoftmax",
        "MultiheadAttention",
        "Tanh",
        "Sigmoid",
    )
    for mod in mem.modules():
        cls_name = type(mod).__name__
        for bad in forbidden_module_names:
            assert bad not in cls_name, f"Forbidden module {cls_name} found inside MultiScaleRFFDeltaMemory"

    # Static AST audit of particlestream/rff_memory.py
    src_path = Path(inspect.getfile(rff_mod))
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    forbidden_symbols = {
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
        "local_response_norm",
        "normalize",
        "vector_norm",
        "matrix_norm",
        "norm",
        "Softmax",
        "LogSoftmax",
        "Softmax2d",
        "softmax",
        "log_softmax",
        "scaled_dot_product_attention",
        "MultiheadAttention",
        "Tanh",
        "Sigmoid",
        "cross_entropy",
        "kl_div",
        "mse_loss",
        "l1_loss",
        "smooth_l1_loss",
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
        "MSELoss",
        "L1Loss",
        "SmoothL1Loss",
        "BCELoss",
        "BCEWithLogitsLoss",
        "CrossEntropyLoss",
        "KLDivLoss",
    }
    found_forbidden: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_symbols:
            found_forbidden.append(f"attr:{node.attr}")
        elif isinstance(node, ast.Name) and node.id in forbidden_symbols:
            found_forbidden.append(f"name:{node.id}")
    assert found_forbidden == [], f"Forbidden norm/softmax/aux-loss symbols in rff_memory.py: {found_forbidden}"

    # Verify ParticleGAN 0.20.0 unified_v22 _critic_needs_fwad_attn_mode fast-path recognizes it.
    try:
        from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode
    except ImportError:
        return

    class _DummyCritic(nn.Module):
        _fwad_path_is_attn_free = True

        def __init__(self) -> None:
            super().__init__()
            self.mem = MultiScaleRFFDeltaMemory(dim=8, d_k=32)
            self.head = nn.Linear(8 + 4, 1)

        def forward(self, x: torch.Tensor, recall: torch.Tensor, hit: torch.Tensor) -> torch.Tensor:
            mf = rff_match_features(x, recall, hit)
            return self.head(torch.cat((x, mf), dim=-1))

    critic = _DummyCritic()
    assert _critic_needs_fwad_attn_mode(critic) is False
    assert _critic_needs_fwad_attn_mode(mem) is False


# ---------------------------------------------------------------------------
# 3. WY-Parallel vs Sequential Parity (CPU, fp32 & fp64, T in {0, 1, 2, 16, 48})
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [0, 1, 2, 16, 48])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize("k_wins", [(2, 3), (1, 2, 4)])
def test_wy_parallel_matches_sequential_cpu(seq_len: int, dtype: torch.dtype, tol: float, k_wins: tuple[int, ...]):
    gen = torch.Generator().manual_seed(100 + seq_len + len(k_wins) * 7)
    batch, dim = 3, 6
    mem = MultiScaleRFFDeltaMemory(dim=dim, k_wins=k_wins, d_k=64, omega=5.0, gamma=0.999, seed=2026)

    x_seq = torch.randn((batch, seq_len, dim), generator=gen, dtype=dtype)
    active_mask, episode_reset = _make_random_masks(batch, seq_len, gen)

    # Carry a realistic nonzero init_state with intentional left-pad garbage in tail.
    init_state = mem.init_state(batch, dtype=dtype)
    s0, t0, _ = mem.unpack_state(init_state)
    s0 = torch.randn_like(s0) * 0.25
    t0 = torch.randn_like(t0) * 0.5
    l0 = torch.tensor([[0], [1], [mem.k_max]], dtype=torch.long)
    init_state = mem.pack_state(s0, t0, l0)

    z_par, h_par, st_par = mem(
        x_seq,
        active_mask=active_mask,
        episode_reset=episode_reset,
        init_state=init_state,
    )
    z_seq, h_seq, st_seq = mem.forward_sequential(
        x_seq,
        active_mask=active_mask,
        episode_reset=episode_reset,
        init_state=init_state,
    )

    assert z_par.shape == (batch, seq_len, len(k_wins), dim)
    assert h_par.shape == (batch, seq_len, len(k_wins))
    assert st_par.shape == (batch, mem.state_dim)
    assert z_par.dtype == dtype and h_par.dtype == dtype and st_par.dtype == dtype

    if seq_len > 0:
        assert float((z_par - z_seq).abs().max().item()) < tol
        assert float((h_par - h_seq).abs().max().item()) < tol
    assert float((st_par - st_seq).abs().max().item()) < tol


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize("gamma", [0.0, 0.999, 1.0])
def test_hetero_associative_gamma_and_float_active_mask_parity(dtype: torch.dtype, tol: float, gamma: float):
    gen = torch.Generator().manual_seed(77 + int(gamma * 1000))
    batch, seq_len, dim, val_dim = 3, 20, 5, 9
    mem = MultiScaleRFFDeltaMemory(
        dim=dim,
        value_dim=val_dim,
        k_wins=(1, 2, 4),
        d_k=64,
        omega=4.0,
        gamma=gamma,
        seed=42,
    )

    x_seq = torch.randn((batch, seq_len, dim), generator=gen, dtype=dtype)
    v_seq = torch.randn((batch, seq_len, val_dim), generator=gen, dtype=dtype)
    act_bool, er = _make_random_masks(batch, seq_len, gen)
    # Add edge rows: all-reset row 0, no-reset active row 1, active+reset mixed row 2.
    er[0, :] = True
    er[1, :] = False
    act_bool[1, :] = True
    # Test [B, T, 1] float pm_seq active mask form as well.
    pm_seq = act_bool.to(dtype=dtype).unsqueeze(-1)

    z_par, h_par, st_par = mem(x_seq, v_seq=v_seq, active_mask=pm_seq, episode_reset=er)
    z_seq, h_seq, st_seq = mem.forward_sequential(x_seq, v_seq=v_seq, active_mask=act_bool, episode_reset=er)

    assert z_par.shape == (batch, seq_len, 3, val_dim)
    assert float((z_par - z_seq).abs().max().item()) < tol
    assert float((h_par - h_seq).abs().max().item()) < tol
    assert float((st_par - st_seq).abs().max().item()) < tol


def test_single_head_k1_and_all_inactive_edge_cases():
    mem = MultiScaleRFFDeltaMemory(dim=4, k_wins=(1,), d_k=32, gamma=0.95, seed=7)
    gen = torch.Generator().manual_seed(19)
    x = torch.randn(2, 12, 4, generator=gen, dtype=torch.float64)
    act, er = _make_random_masks(2, 12, gen)
    act[0, :] = False  # all-inactive row

    z_p, h_p, s_p = mem(x, active_mask=act, episode_reset=er)
    z_s, h_s, s_s = mem.forward_sequential(x, active_mask=act, episode_reset=er)
    assert float((z_p - z_s).abs().max().item()) < 1e-13
    assert float((h_p - h_s).abs().max().item()) < 1e-13
    assert float((s_p - s_s).abs().max().item()) < 1e-13
    assert torch.count_nonzero(z_p[0]) == 0
    assert torch.count_nonzero(h_p[0]) == 0
    assert torch.count_nonzero(s_p[0]) == 0


# ---------------------------------------------------------------------------
# 4. Multi-Chunk Carry & T == 1 Step-by-Step Rollout Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize("k_wins", [(2, 3), (1, 2, 4)])
def test_multi_chunk_carry_exact_phrase_tail_across_boundaries(
    dtype: torch.dtype,
    tol: float,
    k_wins: tuple[int, ...],
):
    gen = torch.Generator().manual_seed(303 + len(k_wins))
    batch, dim, val_dim = 3, 6, 8
    mem = MultiScaleRFFDeltaMemory(dim=dim, value_dim=val_dim, k_wins=k_wins, d_k=64, gamma=0.995, seed=2026)

    # Chunk splits: [11 | 0 | 1 | 15 | 13] -> total T = 40.
    # Keep boundaries around 11 and 27 active without reset so k=3/k=4 phrase tails straddle chunk boundaries!
    splits = (11, 0, 1, 15, 13)
    total_t = sum(splits)
    x_full = torch.randn((batch, total_t, dim), generator=gen, dtype=dtype)
    v_full = torch.randn((batch, total_t, val_dim), generator=gen, dtype=dtype)
    act_full, er_full = _make_random_masks(batch, total_t, gen, p_inactive=0.10, p_reset=0.12)

    # Guarantee continuous active phrases across chunk boundaries 11, 12, and 27.
    for bnd in (11, 12, 27):
        act_full[:, max(0, bnd - 4) : min(total_t, bnd + 4)] = True
        er_full[:, max(0, bnd - 4) : min(total_t, bnd + 4)] = False
    # Also place an active+reset right at chunk boundary on row 2 at t=27 to test cross-chunk reset.
    er_full[2, 27] = True
    act_full[2, 27] = True

    z_full, h_full, s_full = mem(x_full, v_seq=v_full, active_mask=act_full, episode_reset=er_full)

    state = None
    z_chunks: list[torch.Tensor] = []
    h_chunks: list[torch.Tensor] = []
    offset = 0
    for c_len in splits:
        x_c = x_full[:, offset : offset + c_len]
        v_c = v_full[:, offset : offset + c_len]
        a_c = act_full[:, offset : offset + c_len]
        r_c = er_full[:, offset : offset + c_len]
        z_c, h_c, state = mem(x_c, v_seq=v_c, active_mask=a_c, episode_reset=r_c, init_state=state)
        z_chunks.append(z_c)
        h_chunks.append(h_c)
        offset += c_len

    assert state is not None
    z_cat = torch.cat(z_chunks, dim=1)
    h_cat = torch.cat(h_chunks, dim=1)
    assert float((z_cat - z_full).abs().max().item()) < tol
    assert float((h_cat - h_full).abs().max().item()) < tol
    assert float((state - s_full).abs().max().item()) < tol


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.float64, 1e-13)])
@pytest.mark.parametrize("k_wins", [(2, 3), (1, 2, 4)])
def test_t1_step_by_step_rollout_matches_parallel_chunk(dtype: torch.dtype, tol: float, k_wins: tuple[int, ...]):
    gen = torch.Generator().manual_seed(404 + len(k_wins))
    batch, total_t, dim = 3, 24, 6
    mem = MultiScaleRFFDeltaMemory(dim=dim, k_wins=k_wins, d_k=64, gamma=0.999, seed=2026)

    x_full = torch.randn((batch, total_t, dim), generator=gen, dtype=dtype)
    act_full, er_full = _make_random_masks(batch, total_t, gen)

    z_full, h_full, s_full = mem(x_full, active_mask=act_full, episode_reset=er_full)

    state = None
    z_steps: list[torch.Tensor] = []
    h_steps: list[torch.Tensor] = []
    for t in range(total_t):
        z_t, h_t, state = mem(
            x_full[:, t : t + 1],
            active_mask=act_full[:, t : t + 1],
            episode_reset=er_full[:, t : t + 1],
            init_state=state,
        )
        z_steps.append(z_t)
        h_steps.append(h_t)

    assert state is not None
    assert float((torch.cat(z_steps, dim=1) - z_full).abs().max().item()) < tol
    assert float((torch.cat(h_steps, dim=1) - h_full).abs().max().item()) < tol
    assert float((state - s_full).abs().max().item()) < tol


# ---------------------------------------------------------------------------
# 5. Exact 0.0 Future Leakage, Cross-Episode Leakage, and disable_memory=True
# ---------------------------------------------------------------------------


def test_exact_zero_future_leakage():
    gen = torch.Generator().manual_seed(505)
    batch, seq_len, dim, val_dim = 3, 24, 6, 5
    mem = MultiScaleRFFDeltaMemory(dim=dim, value_dim=val_dim, k_wins=(1, 2, 3), d_k=64, seed=2026)

    x_base = torch.randn((batch, seq_len, dim), generator=gen, dtype=torch.float64)
    v_base = torch.randn((batch, seq_len, val_dim), generator=gen, dtype=torch.float64)
    act, er = _make_random_masks(batch, seq_len, gen)
    _, _, warm_state = mem(
        torch.randn((batch, 6, dim), generator=gen, dtype=torch.float64),
        v_seq=torch.randn((batch, 6, val_dim), generator=gen, dtype=torch.float64),
    )

    z_base, h_base, _ = mem(x_base, v_seq=v_base, active_mask=act, episode_reset=er, init_state=warm_state)

    for cut in (1, 5, 12, 23):
        x_pert = x_base.clone()
        v_pert = v_base.clone()
        x_pert[:, cut:] = x_pert[:, cut:] + 50.0 * torch.randn_like(x_pert[:, cut:])
        v_pert[:, cut:] = v_pert[:, cut:] - 50.0 * torch.randn_like(v_pert[:, cut:])
        z_pert, h_pert, _ = mem(x_pert, v_seq=v_pert, active_mask=act, episode_reset=er, init_state=warm_state)

        assert float((z_pert[:, :cut] - z_base[:, :cut]).abs().max().item()) == 0.0
        assert float((h_pert[:, :cut] - h_base[:, :cut]).abs().max().item()) == 0.0


@pytest.mark.parametrize("active_at_reset", [True, False])
def test_exact_zero_cross_episode_leakage_in_block_and_across_carried_state(active_at_reset: bool):
    gen = torch.Generator().manual_seed(606 + int(active_at_reset))
    batch, seq_len, dim = 3, 20, 6
    reset_t = 9
    mem = MultiScaleRFFDeltaMemory(dim=dim, k_wins=(1, 2, 3), d_k=64, seed=2026)

    # --- A. In-block mid-sequence episode reset ---
    x_a = torch.randn((batch, seq_len, dim), generator=gen, dtype=torch.float64)
    x_b = x_a.clone()
    x_b[:, :reset_t] = torch.randn((batch, reset_t, dim), generator=gen, dtype=torch.float64) * 25.0

    act = torch.ones((batch, seq_len), dtype=torch.bool)
    act[:, reset_t] = active_at_reset
    er = torch.zeros((batch, seq_len), dtype=torch.bool)
    er[:, reset_t] = True

    _, _, init_a = mem(torch.randn((batch, 5, dim), generator=gen, dtype=torch.float64))
    _, _, init_b = mem(torch.randn((batch, 5, dim), generator=gen, dtype=torch.float64) * 15.0)

    z_a, h_a, s_a = mem(x_a, active_mask=act, episode_reset=er, init_state=init_a)
    z_b, h_b, s_b = mem(x_b, active_mask=act, episode_reset=er, init_state=init_b)

    assert float((z_a[:, reset_t:] - z_b[:, reset_t:]).abs().max().item()) == 0.0
    assert float((h_a[:, reset_t:] - h_b[:, reset_t:]).abs().max().item()) == 0.0
    assert float((s_a - s_b).abs().max().item()) == 0.0

    # --- B. Across carried init_state when chunk 2 starts with episode_reset[:, 0] = True ---
    x_chunk2 = torch.randn((batch, 12, dim), generator=gen, dtype=torch.float64)
    act2 = torch.ones((batch, 12), dtype=torch.bool)
    act2[:, 0] = active_at_reset
    er2 = torch.zeros((batch, 12), dtype=torch.bool)
    er2[:, 0] = True

    z2_a, h2_a, s2_a = mem(x_chunk2, active_mask=act2, episode_reset=er2, init_state=init_a)
    z2_b, h2_b, s2_b = mem(x_chunk2, active_mask=act2, episode_reset=er2, init_state=init_b)
    z2_0, h2_0, s2_0 = mem(x_chunk2, active_mask=act2, episode_reset=er2, init_state=None)

    assert float((z2_a - z2_b).abs().max().item()) == 0.0
    assert float((h2_a - h2_b).abs().max().item()) == 0.0
    assert float((s2_a - s2_b).abs().max().item()) == 0.0
    assert float((z2_a - z2_0).abs().max().item()) == 0.0
    assert float((h2_a - h2_0).abs().max().item()) == 0.0
    assert float((s2_a - s2_0).abs().max().item()) == 0.0

    # --- C. Batch-slot isolation ---
    x_slot = x_chunk2.clone()
    x_slot[0] = x_slot[0] + 100.0
    z_s1, h_s1, st_s1 = mem(x_chunk2, init_state=init_a)
    z_s2, h_s2, st_s2 = mem(x_slot, init_state=init_a)
    assert float((z_s1[1:] - z_s2[1:]).abs().max().item()) == 0.0
    assert float((h_s1[1:] - h_s2[1:]).abs().max().item()) == 0.0
    assert float((st_s1[1:] - st_s2[1:]).abs().max().item()) == 0.0


@pytest.mark.parametrize("seq_len", [0, 1, 16])
def test_disable_memory_exact_zero(seq_len: int):
    mem = MultiScaleRFFDeltaMemory(dim=6, value_dim=8, k_wins=(2, 3), d_k=64, seed=2026)
    gen = torch.Generator().manual_seed(707 + seq_len)
    _, _, warm = mem(
        torch.randn((2, 8, 6), generator=gen),
        v_seq=torch.randn((2, 8, 8), generator=gen),
    )
    assert torch.count_nonzero(warm) > 0

    x = torch.randn((2, seq_len, 6), generator=gen)
    v = torch.randn((2, seq_len, 8), generator=gen)
    for fn in (mem.forward, mem.forward_sequential):
        z, h, st = fn(x, v_seq=v, init_state=warm, disable_memory=True)
        assert z.shape == (2, seq_len, 2, 8)
        assert h.shape == (2, seq_len, 2)
        assert st.shape == (2, mem.state_dim)
        assert torch.count_nonzero(z) == 0
        assert torch.count_nonzero(h) == 0
        assert torch.count_nonzero(st) == 0


# ---------------------------------------------------------------------------
# 6. OOD Continuous-Particle Exact Recall, Multi-Chunk Ablation Drop, k=3 Disambiguation
# ---------------------------------------------------------------------------


def test_ood_continuous_particle_exact_recall_and_multi_chunk_mem_ablation():
    """Verify 100% OOD unseen continuous-particle recall and >= +0.85 ablation drop."""
    gen = torch.Generator().manual_seed(202601)
    dim = 16
    num_pairs = 12
    mem = MultiScaleRFFDeltaMemory(dim=dim, k_wins=(2, 3), d_k=1024, omega=5.0, gamma=0.999, seed=2026)

    # Unseen OOD continuous particles: keys (sep, p_a[i], p_b[i]) -> value v[i], plus distractor stream.
    p_a = _rms_unit_particles(num_pairs, dim, gen)
    p_b = _rms_unit_particles(num_pairs, dim, gen)
    vals = _rms_unit_particles(num_pairs, dim, gen)
    sep = _rms_unit_particles(1, dim, gen)[0]

    # Chunk 1: Store all 12 associations (sep, p_a[i], p_b[i], vals[i]) -> 48 steps.
    chunk1_list: list[torch.Tensor] = []
    for i in range(num_pairs):
        chunk1_list.extend([sep, p_a[i], p_b[i], vals[i]])
    chunk1 = torch.stack(chunk1_list, dim=0).unsqueeze(0)  # [1, 48, D]

    # Chunk 2: Distractor continuous particles -> 16 steps (no overlap with stored cues).
    chunk2 = _rms_unit_particles(16, dim, gen).unsqueeze(0)  # [1, 16, D]

    # Chunk 3: Query all 12 stored cues (sep, p_a[i], p_b[i]) -> query at p_b[i] predicts vals[i].
    chunk3_list: list[torch.Tensor] = []
    query_positions: list[int] = []
    for i in range(num_pairs):
        chunk3_list.append(sep)
        chunk3_list.append(p_a[i])
        query_positions.append(len(chunk3_list))
        chunk3_list.append(p_b[i])
    chunk3 = torch.stack(chunk3_list, dim=0).unsqueeze(0)  # [1, 36, D]

    # Run multi-chunk with memory enabled vs disabled (causal ablation).
    _, _, st1 = mem(chunk1)
    _, h2_dist, st2 = mem(chunk2, init_state=st1)
    z3_on, h3_on, _ = mem(chunk3, init_state=st2, disable_memory=False)

    _, _, st1_off = mem(chunk1, disable_memory=True)
    _, _, st2_off = mem(chunk2, init_state=st1_off, disable_memory=True)
    z3_off, h3_off, _ = mem(chunk3, init_state=st2_off, disable_memory=True)

    # Evaluate both k=2 and k=3 heads on query_positions.
    q_idx = torch.tensor(query_positions, dtype=torch.long)
    targets = torch.arange(num_pairs)
    for h_idx in range(2):
        rec_on = z3_on[0, q_idx, h_idx]  # [N, D]
        hit_on = h3_on[0, q_idx, h_idx]  # [N]
        r_est_on = rec_on / F.relu(hit_on).clamp_max(1.0).clamp_min(0.85).unsqueeze(-1)

        cos_on = _cosine_sim(r_est_on, vals)
        rmse_on = (r_est_on - vals).square().mean(dim=-1).sqrt()
        nn_pred_on = (r_est_on @ vals.transpose(0, 1)).argmax(dim=-1)
        acc_on = float(((nn_pred_on == targets) & (hit_on > 0.40)).float().mean().item())

        rec_off = z3_off[0, q_idx, h_idx]
        hit_off = h3_off[0, q_idx, h_idx]
        acc_off = float(((hit_off > 0.40) & (rec_off.abs().sum(dim=-1) > 0)).float().mean().item())

        assert acc_on == 1.0, f"head={h_idx}: expected 100% OOD recall accuracy, got {acc_on}"
        assert float(hit_on.mean().item()) > 0.80
        assert float(cos_on.mean().item()) > 0.95
        assert float(rmse_on.mean().item()) < 0.30
        assert acc_off == 0.0
        assert (acc_on - acc_off) >= 0.85

    # Confirm distractor queries in Chunk 2 stay overwhelmingly below the 0.40 deadzone.
    dist_h_pos = F.relu(h2_dist[:, 3:, :]).clamp_max(1.0)
    dist_h_gate = ((dist_h_pos - 0.40) / 0.40).clamp(0.0, 1.0)
    assert float(dist_h_gate.mean().item()) < 0.05


def test_k3_disambiguates_when_k2_collides_on_the_k_box_has_v():
    """Verify k=3 head recalls exact values when k=2 collides on shared suffix (box, has)."""
    gen = torch.Generator().manual_seed(202602)
    dim = 16
    mem = MultiScaleRFFDeltaMemory(dim=dim, k_wins=(2, 3), d_k=1024, omega=5.0, gamma=0.999, seed=2026)

    # Distinct continuous particle vectors representing "The", "box", "has", keys k_i, values v_i.
    num_facts = 4
    shared = _rms_unit_particles(3, dim, gen)
    p_the, p_box, p_has = shared[0], shared[1], shared[2]
    keys = _rms_unit_particles(num_facts, dim, gen)
    vals = _rms_unit_particles(num_facts, dim, gen)

    # Context writes: "The [k_i] box has [v_i]" for i = 0..num_facts-1.
    # Preceding k=2 phrase before [v_i] is ALWAYS (box, has) -> collides across all facts!
    # Preceding k=3 phrase before [v_i] is (k_i, box, has) -> unique per fact!
    store_seq: list[torch.Tensor] = []
    for i in range(num_facts):
        store_seq.extend([p_the, keys[i], p_box, p_has, vals[i]])
    x_store = torch.stack(store_seq, dim=0).unsqueeze(0)
    _, _, state = mem(x_store)

    # Query every fact independently from the stored state: "The [k_i] box has" -> recall at "has".
    k2_correct = 0
    k3_correct = 0
    for i in range(num_facts):
        x_q = torch.stack([p_the, keys[i], p_box, p_has], dim=0).unsqueeze(0)
        z_q, h_q, _ = mem(x_q, init_state=state)
        # Position 3 is "has"; head 0 is k=2, head 1 is k=3.
        rec_k2 = z_q[0, 3, 0]
        rec_k3 = z_q[0, 3, 1]
        hit_k3 = float(h_q[0, 3, 1].item())
        r_est_k3 = rec_k3 / max(min(max(hit_k3, 0.0), 1.0), 0.85)

        pred_k2 = int((vals @ rec_k2).argmax().item())
        pred_k3 = int((vals @ r_est_k3).argmax().item())
        if pred_k2 == i:
            k2_correct += 1
        if pred_k3 == i:
            k3_correct += 1
        assert hit_k3 > 0.80
        assert float(_cosine_sim(r_est_k3, vals[i]).item()) > 0.95

    # k=2 collides on (box, has) and overwrites earlier facts (can only match the last fact!).
    assert k2_correct == 1
    # k=3 disambiguates every fact cleanly with 100% accuracy!
    assert k3_correct == num_facts


# ---------------------------------------------------------------------------
# 7. fp64 fwAD vs revAD Exactness (< 1e-10) on WY-Parallel RFF & rff_match_features
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [1, 10])
@pytest.mark.parametrize("hetero", [False, True])
def test_fp64_fwad_vs_revad_differentiable_rff_memory_cpu(seq_len: int, hetero: bool):
    gen = torch.Generator().manual_seed(808 + seq_len + int(hetero) * 17)
    batch, dim = 2, 5
    val_dim = 7 if hetero else dim
    mem = MultiScaleRFFDeltaMemory(
        dim=dim,
        value_dim=val_dim if hetero else None,
        k_wins=(1, 2, 3),
        d_k=32,
        omega=4.0,
        gamma=0.99,
        seed=2026,
        differentiable=True,
    ).double()

    x = torch.randn((batch, seq_len, dim), generator=gen, dtype=torch.float64)
    tx = torch.randn((batch, seq_len, dim), generator=gen, dtype=torch.float64)
    v = torch.randn((batch, seq_len, val_dim), generator=gen, dtype=torch.float64)
    tv = torch.randn((batch, seq_len, val_dim), generator=gen, dtype=torch.float64)

    s0 = torch.randn((batch, 3, val_dim + 1, 32), generator=gen, dtype=torch.float64) * 0.1
    t0 = torch.randn((batch, 3, dim), generator=gen, dtype=torch.float64) * 0.2
    l0 = torch.tensor([[2], [3]], dtype=torch.long)
    st = mem.pack_state(s0, t0, l0)
    tst = torch.randn_like(st)

    act, er = _make_random_masks(batch, seq_len, gen, p_inactive=0.1, p_reset=0.15)
    if seq_len == 1:
        # Exercise a live write + query on row 0 and a reset on row 1.
        act[:] = True
        er[0, 0] = False
        er[1, 0] = True

    wz = torch.randn((batch, seq_len, 3, val_dim), generator=gen, dtype=torch.float64)
    wh = torch.randn((batch, seq_len, 3), generator=gen, dtype=torch.float64)
    ws = torch.randn((batch, mem.state_dim), generator=gen, dtype=torch.float64)

    if hetero:
        def fn(x_in, v_in, st_in):
            z, h, nxt = mem(x_in, v_seq=v_in, active_mask=act, episode_reset=er, init_state=st_in)
            return (z * wz).sum() + (h * wh).sum() + (nxt * ws).sum()

        _, _, diff = _fwad_vs_revad_jvp(fn, (x, v, st), (tx, tv, tst))
    else:
        def fn(x_in, st_in):
            z, h, nxt = mem(x_in, active_mask=act, episode_reset=er, init_state=st_in)
            return (z * wz).sum() + (h * wh).sum() + (nxt * ws).sum()

        _, _, diff = _fwad_vs_revad_jvp(fn, (x, st), (tx, tst))

    assert diff < 1e-10, f"fp64 fwAD vs revAD diff={diff:.3e} exceeded 1e-10 (seq_len={seq_len}, hetero={hetero})"

    # Also verify revAD gradients of WY-parallel forward match forward_sequential to < 1e-11 in fp64.
    x_p = x.clone().requires_grad_(True)
    x_s = x.clone().requires_grad_(True)
    st_p = st.clone().requires_grad_(True)
    st_s = st.clone().requires_grad_(True)
    if hetero:
        v_p = v.clone().requires_grad_(True)
        v_s = v.clone().requires_grad_(True)
        zp, hp, np_ = mem(x_p, v_seq=v_p, active_mask=act, episode_reset=er, init_state=st_p)
        zs, hs, ns_ = mem.forward_sequential(x_s, v_seq=v_s, active_mask=act, episode_reset=er, init_state=st_s)
        ((zp * wz).sum() + (hp * wh).sum() + (np_ * ws).sum()).backward()
        ((zs * wz).sum() + (hs * wh).sum() + (ns_ * ws).sum()).backward()
        assert v_p.grad is not None and v_s.grad is not None
        assert float((v_p.grad - v_s.grad).abs().max().item()) < 1e-11
    else:
        zp, hp, np_ = mem(x_p, active_mask=act, episode_reset=er, init_state=st_p)
        zs, hs, ns_ = mem.forward_sequential(x_s, active_mask=act, episode_reset=er, init_state=st_s)
        ((zp * wz).sum() + (hp * wh).sum() + (np_ * ws).sum()).backward()
        ((zs * wz).sum() + (hs * wh).sum() + (ns_ * ws).sum()).backward()
    assert x_p.grad is not None and x_s.grad is not None
    assert st_p.grad is not None and st_s.grad is not None
    assert float((x_p.grad - x_s.grad).abs().max().item()) < 1e-11
    assert float((st_p.grad - st_s.grad).abs().max().item()) < 1e-11

    # Also confirm default differentiable=False strips both revAD and fwAD tangents cleanly.
    mem_det = MultiScaleRFFDeltaMemory(dim=dim, k_wins=(2, 3), d_k=32, differentiable=False).double()
    x_req = x.clone().requires_grad_(True)
    z_d, h_d, s_d = mem_det(x_req)
    assert not z_d.requires_grad and not h_d.requires_grad and not s_d.requires_grad
    with fwAD.dual_level():
        dx = fwAD.make_dual(x, tx)
        z_f, h_f, s_f = mem_det(dx)
        assert fwAD.unpack_dual(z_f)[1] is None
        assert fwAD.unpack_dual(h_f)[1] is None
        assert fwAD.unpack_dual(s_f)[1] is None


@pytest.mark.parametrize("shape_mode", ["step_2d", "seq_3d"])
def test_rff_match_features_properties_and_fp64_fwad_exactness(shape_mode: str):
    gen = torch.Generator().manual_seed(909 if shape_mode == "step_2d" else 910)
    batch, seq_len, num_heads, dim = 4, 7, 3, 8
    prefix = (batch,) if shape_mode == "step_2d" else (batch, seq_len)

    cand = torch.randn((*prefix, dim), generator=gen, dtype=torch.float64)
    tcand = torch.randn((*prefix, dim), generator=gen, dtype=torch.float64)
    rec = torch.randn((*prefix, num_heads, dim), generator=gen, dtype=torch.float64)
    trec = torch.randn((*prefix, num_heads, dim), generator=gen, dtype=torch.float64)
    # Keep hits away from piecewise kinks {0.0, 0.40, 0.80, 0.85, 1.0} for full-arg diff check.
    hit = torch.empty((*prefix, num_heads), dtype=torch.float64).uniform_(0.55, 0.75, generator=gen)
    thit = torch.randn((*prefix, num_heads), generator=gen, dtype=torch.float64)
    w_out = torch.randn((*prefix, 2 * num_heads), generator=gen, dtype=torch.float64)

    feats = rff_match_features(cand, rec, hit)
    assert feats.shape == (*prefix, 2 * num_heads)
    assert feats.dtype == torch.float64

    # 1. Exact < 1e-15 fwAD vs revAD wrt candidate (typical critic differentiation path).
    def fn_cand(c_in):
        return (rff_match_features(c_in, rec, hit) * w_out).mean()

    _, _, diff_cand = _fwad_vs_revad_jvp(fn_cand, (cand,), (tcand,))
    assert diff_cand < 1e-15, f"rff_match_features cand fwAD diff={diff_cand:.3e}"

    # 2. Smoothness AT candidate == r_est (where Euclidean norm has undefined gradient / NaN).
    h_pos = F.relu(hit).clamp_max(1.0)
    r_est = rec / h_pos.clamp_min(0.85).unsqueeze(-1)
    cand_exact = r_est[..., 0, :].clone()

    def fn_exact(c_in):
        return (rff_match_features(c_in, rec, hit) * w_out).mean()

    jvp_fw_ex, jvp_rev_ex, diff_ex = _fwad_vs_revad_jvp(fn_exact, (cand_exact,), (tcand,))
    assert math.isfinite(jvp_fw_ex) and math.isfinite(jvp_rev_ex)
    assert diff_ex < 1e-15

    # Also verify empty T=0 sequence shape handling in seq_3d mode.
    if shape_mode == "seq_3d":
        empty_mf = rff_match_features(
            torch.zeros((batch, 0, dim), dtype=torch.float64),
            torch.zeros((batch, 0, num_heads, dim), dtype=torch.float64),
            torch.zeros((batch, 0, num_heads), dtype=torch.float64),
        )
        assert empty_mf.shape == (batch, 0, 2 * num_heads)

    # 3. Full differentiation wrt (candidate, rff_recall, rff_hit) away from clamp kinks.
    def fn_all(c_in, r_in, h_in):
        return (rff_match_features(c_in, r_in, h_in) * w_out).sum()

    _, _, diff_all = _fwad_vs_revad_jvp(fn_all, (cand, rec, hit), (tcand, trec, thit))
    assert diff_all < 1e-12

    # 4. Deadzone exact 0.0 when hit <= hit_deadzone, and 1-Lipschitz bound on p_huber.
    hit_low = torch.full((*prefix, num_heads), 0.40, dtype=torch.float64)
    assert torch.count_nonzero(rff_match_features(cand, rec, hit_low)) == 0
    hit_neg = torch.full((*prefix, num_heads), -0.50, dtype=torch.float64)
    assert torch.count_nonzero(rff_match_features(cand, rec, hit_neg)) == 0

    cand_lip = (cand * 100.0).detach().requires_grad_(True)
    hit_full = torch.ones((*prefix, num_heads), dtype=torch.float64)
    mf_full = rff_match_features(cand_lip, rec, hit_full)
    # Sum p_huber for head 0 over first element to check per-sample gradient L2 norm <= 1 / sqrt(D) <= 1.
    sample_idx = (0,) * len(prefix)
    p_huber_0 = mf_full[sample_idx][0]
    (g_c,) = torch.autograd.grad(p_huber_0, cand_lip)
    grad_l2 = float(g_c[sample_idx].square().sum().sqrt().item())
    assert grad_l2 <= (1.0 / math.sqrt(dim)) + 1e-12


# ---------------------------------------------------------------------------
# 8. CUDA Parity, AMP/bfloat16 Safety, CUDA fwAD, & Non-Flaky Microbenchmark
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.float64, 1e-13)])
def test_cuda_parity_and_multi_chunk_carry(dtype: torch.dtype, tol: float):
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(1010)
    batch, seq_len, dim, val_dim = 3, 32, 8, 6
    mem_cpu = MultiScaleRFFDeltaMemory(dim=dim, value_dim=val_dim, k_wins=(2, 3), d_k=128, gamma=0.999, seed=2026)
    mem_gpu = MultiScaleRFFDeltaMemory(dim=dim, value_dim=val_dim, k_wins=(2, 3), d_k=128, gamma=0.999, seed=2026).to(
        device=device
    )

    x_cpu = torch.randn((batch, seq_len, dim), generator=gen, dtype=dtype)
    v_cpu = torch.randn((batch, seq_len, val_dim), generator=gen, dtype=dtype)
    act_cpu, er_cpu = _make_random_masks(batch, seq_len, gen)

    x_gpu = x_cpu.to(device=device)
    v_gpu = v_cpu.to(device=device)
    act_gpu = act_cpu.to(device=device)
    er_gpu = er_cpu.to(device=device)

    z_cpu, h_cpu, s_cpu = mem_cpu(x_cpu, v_seq=v_cpu, active_mask=act_cpu, episode_reset=er_cpu)
    z_gpu, h_gpu, s_gpu = mem_gpu(x_gpu, v_seq=v_gpu, active_mask=act_gpu, episode_reset=er_gpu)
    z_seq_gpu, h_seq_gpu, s_seq_gpu = mem_gpu.forward_sequential(
        x_gpu, v_seq=v_gpu, active_mask=act_gpu, episode_reset=er_gpu
    )

    # CUDA WY vs CUDA sequential
    assert float((z_gpu - z_seq_gpu).abs().max().item()) < tol
    assert float((h_gpu - h_seq_gpu).abs().max().item()) < tol
    assert float((s_gpu - s_seq_gpu).abs().max().item()) < tol

    # CUDA WY vs CPU WY
    assert float((z_gpu.cpu() - z_cpu).abs().max().item()) < tol
    assert float((h_gpu.cpu() - h_cpu).abs().max().item()) < tol
    assert float((s_gpu.cpu() - s_cpu).abs().max().item()) < tol

    # CUDA multi-chunk carry [13 | 1 | 18] == full
    z1, h1, st1 = mem_gpu(x_gpu[:, :13], v_seq=v_gpu[:, :13], active_mask=act_gpu[:, :13], episode_reset=er_gpu[:, :13])
    z2, h2, st2 = mem_gpu(
        x_gpu[:, 13:14],
        v_seq=v_gpu[:, 13:14],
        active_mask=act_gpu[:, 13:14],
        episode_reset=er_gpu[:, 13:14],
        init_state=st1,
    )
    z3, h3, st3 = mem_gpu(
        x_gpu[:, 14:],
        v_seq=v_gpu[:, 14:],
        active_mask=act_gpu[:, 14:],
        episode_reset=er_gpu[:, 14:],
        init_state=st2,
    )
    assert float((torch.cat((z1, z2, z3), dim=1) - z_gpu).abs().max().item()) < tol
    assert float((torch.cat((h1, h2, h3), dim=1) - h_gpu).abs().max().item()) < tol
    assert float((st3 - s_gpu).abs().max().item()) < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("seq_len", [1, 12])
def test_cuda_fp64_fwad_and_amp_bfloat16_safety(seq_len: int):
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(1111 + seq_len)
    batch, dim = 2, 6

    mem = MultiScaleRFFDeltaMemory(
        dim=dim,
        k_wins=(2, 3),
        d_k=64,
        gamma=0.995,
        seed=2026,
        differentiable=True,
    ).to(device=device, dtype=torch.float64)

    x = torch.randn((batch, seq_len, dim), generator=gen, dtype=torch.float64).to(device=device)
    tx = torch.randn((batch, seq_len, dim), generator=gen, dtype=torch.float64).to(device=device)
    s0 = torch.randn((batch, 2, dim + 1, 64), generator=gen, dtype=torch.float64) * 0.1
    t0 = torch.randn((batch, 3, dim), generator=gen, dtype=torch.float64) * 0.2
    l0 = torch.tensor([[2], [3]], dtype=torch.long)
    st = mem.pack_state(s0, t0, l0).to(device=device)
    tst = torch.randn_like(st)

    act, er = _make_random_masks(batch, seq_len, gen)
    if seq_len == 1:
        act[:] = True
        er[0, 0] = False
        er[1, 0] = True
    act_g, er_g = act.to(device=device), er.to(device=device)
    wz = torch.randn((batch, seq_len, 2, dim), generator=gen, dtype=torch.float64).to(device=device)
    wh = torch.randn((batch, seq_len, 2), generator=gen, dtype=torch.float64).to(device=device)
    ws = torch.randn((batch, mem.state_dim), generator=gen, dtype=torch.float64).to(device=device)

    def fn_mem(x_in, st_in):
        z, h, nxt = mem(x_in, active_mask=act_g, episode_reset=er_g, init_state=st_in)
        return (z * wz).sum() + (h * wh).sum() + (nxt * ws).sum()

    _, _, diff_mem = _fwad_vs_revad_jvp(fn_mem, (x, st), (tx, tst))
    assert diff_mem < 1e-10, f"CUDA fp64 fwAD diff={diff_mem:.3e} (seq_len={seq_len})"

    # CUDA rff_match_features fp64 fwAD
    rec = torch.randn((batch, seq_len, 2, dim), generator=gen, dtype=torch.float64).to(device=device)
    hit = torch.empty((batch, seq_len, 2), dtype=torch.float64).uniform_(0.5, 0.9, generator=gen).to(device=device)
    wm = torch.randn((batch, seq_len, 4), generator=gen, dtype=torch.float64).to(device=device)

    def fn_mf(c_in):
        return (rff_match_features(c_in, rec, hit) * wm).mean()

    _, _, diff_mf = _fwad_vs_revad_jvp(fn_mf, (x,), (tx,))
    assert diff_mf < 1e-15, f"CUDA rff_match_features fp64 fwAD diff={diff_mf:.3e}"

    # AMP bfloat16 autocast safety: recurrence internally disables autocast and stays finite.
    mem_bf = MultiScaleRFFDeltaMemory(dim=dim, k_wins=(2, 3), d_k=128, seed=2026).to(device=device)
    x_bf = torch.randn((batch, seq_len, dim), device=device, dtype=torch.bfloat16)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        z_bf, h_bf, st_bf = mem_bf(x_bf, active_mask=act_g, episode_reset=er_g)
    assert z_bf.dtype == torch.bfloat16 and h_bf.dtype == torch.bfloat16 and st_bf.dtype == torch.float32
    assert torch.isfinite(z_bf).all() and torch.isfinite(h_bf).all() and torch.isfinite(st_bf).all()


def test_microbenchmark_smoke_cpu_and_cuda():
    """Non-flaky microbenchmark smoke test logging WY-parallel vs sequential timings (no wall-clock asserts)."""
    batch, seq_len, dim, d_k = 4, 48, 16, 1024
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for device in devices:
        mem = MultiScaleRFFDeltaMemory(dim=dim, k_wins=(2, 3), d_k=d_k, gamma=0.999, seed=2026).to(device=device)
        gen = torch.Generator().manual_seed(1212)
        x = torch.randn((batch, seq_len, dim), generator=gen, dtype=torch.float32).to(device=device)
        act, er = _make_random_masks(batch, seq_len, gen)
        act_d, er_d = act.to(device=device), er.to(device=device)

        # Warmup
        z_par, h_par, s_par = mem(x, active_mask=act_d, episode_reset=er_d)
        z_seq, h_seq, s_seq = mem.forward_sequential(x, active_mask=act_d, episode_reset=er_d)
        assert float((z_par - z_seq).abs().max().item()) < 2e-6
        assert float((h_par - h_seq).abs().max().item()) < 2e-6
        assert float((s_par - s_seq).abs().max().item()) < 2e-6

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        iters = 3
        for _ in range(iters):
            mem(x, active_mask=act_d, episode_reset=er_d)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        par_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t1 = time.perf_counter()
        mem.forward_sequential(x, active_mask=act_d, episode_reset=er_d)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seq_ms = (time.perf_counter() - t1) * 1000.0
        print(f"[rff_memory microbench {device.type}] B={batch} T={seq_len} D={dim} d_k={d_k}: "
              f"WY={par_ms:.2f}ms vs seq={seq_ms:.2f}ms ({seq_ms / max(par_ms, 1e-6):.1f}x)")
