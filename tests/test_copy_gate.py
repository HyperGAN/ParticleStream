"""Tests for bounded stick-breaking convex-complement copy gate & Dirac thermostat."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD

import particlestream
import particlestream.copy_gate as copy_gate_mod
from particlestream.copy_gate import (
    CopyGateOutput,
    DiracThermostatStats,
    SelfRegulatingDiracThermostat,
    StickBreakingCopyGate,
    apply_stick_breaking_copy,
    compute_dirac_copy_drop_prob,
    compute_rff_gate_and_est,
    compute_rff_hit_gate,
    mask_rff_hit_dirac,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _fwad_vs_revad_max_diff(
    fn,
    primals: tuple[torch.Tensor, ...],
    tangents: tuple[torch.Tensor, ...],
) -> float:
    """Compute max |JVP_fwAD - JVP_revAD| across every output element in float64."""
    with fwAD.dual_level():
        duals = tuple(fwAD.make_dual(p, t) for p, t in zip(primals, tangents))
        out_dual = fn(*duals)
        _, jvp_fw = fwAD.unpack_dual(out_dual)
        if jvp_fw is None:
            jvp_fw = torch.zeros_like(out_dual)

    out_rev = fn(*primals)
    cotangent = torch.zeros_like(out_rev, requires_grad=True)
    grads = torch.autograd.grad(
        out_rev,
        primals,
        grad_outputs=cotangent,
        create_graph=True,
        allow_unused=True,
    )
    active_grads = []
    active_tangents = []
    for g, t in zip(grads, tangents):
        if g is not None:
            active_grads.append(g)
            active_tangents.append(t)
    if active_grads:
        (jvp_rev,) = torch.autograd.grad(
            active_grads,
            (cotangent,),
            grad_outputs=active_tangents,
            allow_unused=True,
        )
        if jvp_rev is None:
            jvp_rev = torch.zeros_like(out_rev)
    else:
        jvp_rev = torch.zeros_like(out_rev)

    return float((jvp_fw.detach() - jvp_rev.detach()).abs().max().item())


def test_workspace_import_and_public_exports():
    repo_root = Path(__file__).resolve().parents[1]
    pkg_file = Path(particlestream.__file__).resolve()
    mod_file = Path(copy_gate_mod.__file__).resolve()
    assert pkg_file.is_relative_to(repo_root), f"particlestream resolved outside workspace: {pkg_file}"
    assert mod_file.is_relative_to(repo_root), f"copy_gate resolved outside workspace: {mod_file}"

    expected = {
        "CopyGateOutput",
        "DiracThermostatStats",
        "SelfRegulatingDiracThermostat",
        "StickBreakingCopyGate",
        "apply_stick_breaking_copy",
        "compute_dirac_copy_drop_prob",
        "compute_rff_gate_and_est",
        "compute_rff_hit_gate",
        "mask_rff_hit_dirac",
    }
    assert expected.issubset(set(copy_gate_mod.__all__))
    for name in copy_gate_mod.__all__:
        assert hasattr(copy_gate_mod, name)


@pytest.mark.parametrize("device", DEVICES)
def test_compute_rff_gate_and_est_deadzone_ramp_and_debias(device: str):
    dev = torch.device(device)
    hits = torch.tensor(
        [-1.0, -0.05, 0.0, 0.20, 0.3999, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.92, 1.0, 1.25],
        device=dev,
        dtype=torch.float32,
    )
    # Test [B, H, D] with H = 2 and [B, T, H, D]
    hits_bh = hits.reshape(7, 2)
    true_vals = torch.randn(7, 2, 6, device=dev, generator=torch.Generator(device=dev).manual_seed(11))
    # Recall magnitude bounded by h_pos * true_vals
    h_pos_ref = torch.relu(hits_bh).clamp_max(1.0)
    rff_recall = true_vals * h_pos_ref.unsqueeze(-1)

    h_gate, r_est = compute_rff_gate_and_est(rff_recall, hits_bh)
    h_gate_only = compute_rff_hit_gate(hits_bh)
    assert torch.equal(h_gate, h_gate_only)
    assert h_gate.shape == (7, 2)
    assert r_est.shape == (7, 2, 6)

    # Exact deadzone zeroing for all h_pos <= 0.40
    dead_mask = hits_bh <= 0.40
    assert dead_mask.any()
    assert torch.equal(h_gate[dead_mask], torch.zeros_like(h_gate[dead_mask]))

    # Linear ramp and upper saturation
    flat_hg = h_gate.reshape(-1)
    assert torch.allclose(flat_hg[6:10], torch.tensor([0.25, 0.50, 0.75, 1.0], device=dev), atol=1e-6)
    assert torch.equal(flat_hg[9:], torch.ones_like(flat_hg[9:]))

    # Bounded debiased recall: loop gain <= 1.0 everywhere, exact recovery for h in [0.85, 1.0]
    assert torch.isfinite(r_est).all()
    assert (r_est.abs() <= true_vals.abs() + 1e-6).all()
    high_mask = (hits_bh >= 0.85) & (hits_bh <= 1.0)
    assert torch.allclose(r_est[high_mask], true_vals[high_mask], atol=1e-6)

    # Arbitrary leading dimensions: [B, T, H, D], [H, D], and empty T=0
    rec_bthd = torch.randn(3, 5, 4, 8, device=dev)
    hit_bth = torch.rand(3, 5, 4, device=dev)
    hg_3d, est_3d = compute_rff_gate_and_est(rec_bthd, hit_bth)
    assert hg_3d.shape == (3, 5, 4)
    assert est_3d.shape == (3, 5, 4, 8)

    hg_1d, est_1d = compute_rff_gate_and_est(rec_bthd[0, 0], hit_bth[0, 0])
    assert hg_1d.shape == (4,)
    assert est_1d.shape == (4, 8)
    assert torch.allclose(hg_1d, hg_3d[0, 0], atol=0.0)
    assert torch.allclose(est_1d, est_3d[0, 0], atol=0.0)

    hg_empty, est_empty = compute_rff_gate_and_est(
        torch.empty(2, 0, 3, 5, device=dev),
        torch.empty(2, 0, 3, device=dev),
    )
    assert hg_empty.shape == (2, 0, 3)
    assert est_empty.shape == (2, 0, 3, 5)


@pytest.mark.parametrize("device", DEVICES)
def test_apply_stick_breaking_copy_miss_and_disable_memory_bit_exact(device: str):
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(17)

    for lead in ((6,), (3, 5)):
        d_ctx, d_out, num_heads = 40, 12, 2
        p_head = torch.randn((*lead, d_out), device=dev, generator=gen, requires_grad=True)
        h_ctx = torch.randn((*lead, d_ctx), device=dev, generator=gen)
        rff_recall = torch.randn((*lead, num_heads, d_out), device=dev, generator=gen) * 25.0
        # Sub-deadzone hits: must yield bit-exact p_head
        rff_hit_miss = torch.tensor([-0.3, 0.40], device=dev).expand(*lead, num_heads).clone()
        rff_hit_full = torch.ones((*lead, num_heads), device=dev)

        gate = StickBreakingCopyGate(d_ctx=d_ctx, num_heads=num_heads).to(dev)
        out_miss = gate(p_head, h_ctx, rff_recall, rff_hit_miss)
        assert torch.equal(out_miss, p_head)
        assert float((out_miss - p_head).abs().max().item()) == 0.0

        # Direct functional call with h_gate == 0 and huge logits
        h_gate_zero = torch.zeros((*lead, num_heads), device=dev)
        big_logits = torch.full((*lead, num_heads), 40.0, device=dev)
        out_fn_miss = apply_stick_breaking_copy(p_head, rff_recall, h_gate_zero, big_logits)
        assert torch.equal(out_fn_miss, p_head)

        # disable_memory=True must return bit-exact p_head and zero grad to gate params
        out_disabled = gate(p_head, h_ctx, rff_recall, rff_hit_full, disable_memory=True)
        assert torch.equal(out_disabled, p_head)
        assert out_disabled is p_head

        details_disabled = gate(
            p_head,
            h_ctx,
            rff_recall,
            rff_hit_full,
            disable_memory=True,
            return_details=True,
        )
        assert isinstance(details_disabled, CopyGateOutput)
        assert details_disabled.p_out is p_head
        assert torch.count_nonzero(details_disabled.head_weights) == 0
        assert torch.equal(details_disabled.base_weight, torch.ones(lead, device=dev))

        gate.zero_grad(set_to_none=True)
        out_disabled.square().sum().backward()
        for param in gate.parameters():
            assert param.grad is None

        out_fn_disabled = apply_stick_breaking_copy(
            p_head, rff_recall, torch.ones_like(h_gate_zero), big_logits, disable_memory=True
        )
        assert out_fn_disabled is p_head


@pytest.mark.parametrize("device", DEVICES)
def test_stick_breaking_priority_longest_scale_silences_shorter_collision(device: str):
    dev = torch.device(device)
    B, D = 8, 10
    gen = torch.Generator(device=dev).manual_seed(23)

    p_head = torch.randn(B, D, device=dev, generator=gen)
    r_short_wrong = torch.full((B, D), -99.0, device=dev)
    r_long_true = torch.randn(B, D, device=dev, generator=gen)
    r_est = torch.stack([r_short_wrong, r_long_true], dim=1)  # head 0: k=2 (colliding), head 1: k=3 (exact)

    # Both heads hit at 1.0 and both logits are strongly open (+25.0):
    # descending priority (h=1 before h=0) must completely silence colliding k=2.
    h_gate = torch.ones(B, 2, device=dev)
    gate_logits = torch.full((B, 2), 25.0, device=dev)
    p_out = apply_stick_breaking_copy(p_head, r_est, h_gate, gate_logits)
    assert torch.allclose(p_out, r_long_true, atol=1e-5)

    # Verify H=3 cascade: head 2 overrides heads 1 & 0; when head 2 misses, head 1 overrides head 0.
    r0 = torch.full((B, D), -50.0, device=dev)
    r1 = torch.full((B, D), 7.5, device=dev)
    r2 = torch.full((B, D), 3.25, device=dev)
    r_est3 = torch.stack([r0, r1, r2], dim=1)
    logits3 = torch.full((B, 3), 25.0, device=dev)

    hg_all = torch.ones(B, 3, device=dev)
    out_top = apply_stick_breaking_copy(p_head, r_est3, hg_all, logits3)
    assert torch.allclose(out_top, r2, atol=1e-5)

    hg_mid = torch.tensor([[1.0, 1.0, 0.0]], device=dev).expand(B, 3)
    out_mid = apply_stick_breaking_copy(p_head, r_est3, hg_mid, logits3)
    assert torch.allclose(out_mid, r1, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_heads", [1, 2, 3, 4])
def test_stick_breaking_general_num_heads_convex_weights(device: str, num_heads: int):
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(31 + num_heads)

    d_ctx, d_out = 48, 9
    gate = StickBreakingCopyGate(d_ctx=d_ctx, num_heads=num_heads).to(dev).double()

    for lead in ((5,), (2, 7)):
        p_head = torch.randn((*lead, d_out), device=dev, dtype=torch.float64, generator=gen)
        h_ctx = torch.randn((*lead, d_ctx), device=dev, dtype=torch.float64, generator=gen)
        rff_recall = torch.randn((*lead, num_heads, d_out), device=dev, dtype=torch.float64, generator=gen)
        rff_hit = torch.rand((*lead, num_heads), device=dev, dtype=torch.float64, generator=gen) * 1.15 - 0.1

        details = gate(p_head, h_ctx, rff_recall, rff_hit, return_details=True)
        out_plain = gate(p_head, h_ctx, rff_recall, rff_hit, return_details=False)
        assert torch.equal(details.p_out, out_plain)
        assert details.head_weights.shape == (*lead, num_heads)
        assert details.base_weight.shape == lead

        # Strict convexity: every weight >= 0 and total sum == 1.0
        assert (details.head_weights >= 0.0).all()
        assert (details.base_weight >= 0.0).all()
        total_w = details.head_weights.sum(dim=-1) + details.base_weight
        assert torch.allclose(total_w, torch.ones_like(total_w), atol=1e-14, rtol=0.0)

        # Exact convex combination identity
        manual = details.base_weight.unsqueeze(-1) * p_head + (
            details.head_weights.unsqueeze(-1) * details.r_est
        ).sum(dim=-2)
        assert torch.allclose(details.p_out, manual, atol=1e-13, rtol=0.0)


def test_stick_breaking_copy_gate_architecture_and_init():
    expected_hids = [(0, 32), (16, 32), (64, 32), (128, 32), (200, 50), (256, 64), (512, 64)]
    for d_ctx, exp_hid in expected_hids:
        g = StickBreakingCopyGate(d_ctx=d_ctx, num_heads=2)
        assert g.gate_hidden_dim == exp_hid
        assert g.copy_gate_pre.in_features == d_ctx + 2
        assert g.copy_gate_pre.out_features == exp_hid
        assert g.copy_gate.in_features == exp_hid
        assert g.copy_gate.out_features == 2
        assert torch.count_nonzero(g.copy_gate_pre.bias) == 0
        assert torch.allclose(g.copy_gate.bias, torch.tensor([-1.5, 0.0]), atol=0.0)
        assert list(g.buffers()) == []

    # General H default fallback bias (-0.5, ...)
    for num_heads in (1, 3, 4):
        g_h = StickBreakingCopyGate(d_ctx=64, num_heads=num_heads)
        assert torch.allclose(g_h.copy_gate.bias, torch.full((num_heads,), -0.5), atol=0.0)

    # Custom scalar and per-head init_bias
    g_scalar = StickBreakingCopyGate(d_ctx=64, num_heads=3, init_bias=-0.25)
    assert torch.allclose(g_scalar.copy_gate.bias, torch.full((3,), -0.25), atol=0.0)

    g_seq = StickBreakingCopyGate(d_ctx=64, num_heads=3, init_bias=(-2.0, -0.5, 0.5))
    assert torch.allclose(g_seq.copy_gate.bias, torch.tensor([-2.0, -0.5, 0.5]), atol=0.0)

    # d_ctx == 0 forward smoke check
    g0 = StickBreakingCopyGate(d_ctx=0, num_heads=2)
    out0 = g0(torch.randn(4, 3), torch.empty(4, 0), torch.randn(4, 2, 3), torch.ones(4, 2))
    assert out0.shape == (4, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_closed_loop_repeating_stream_bounded_vs_additive_explosion(device: str):
    """Verify closed-loop gain <= 1.0 under high-hit repeating feedback vs additive blowup."""
    dev = torch.device(device)
    B, D, H, steps = 4, 8, 2, 64
    gen = torch.Generator(device=dev).manual_seed(41)

    # Worst-case bounded base prediction in [-1, 1] and extreme open gate logits (+10.0)
    p_head_seq = torch.rand(steps, B, D, device=dev, generator=gen) * 2.0 - 1.0
    rff_hit = torch.tensor([[0.92, 0.96]], device=dev).expand(B, H)
    gate_logits = torch.full((B, H), 10.0, device=dev)

    # 1) Convex stick-breaking closed-loop rollout: memory echoes decayed/noisy prior emissions
    z_convex = torch.randn(B, D, device=dev, generator=gen).clamp(-1.0, 1.0)
    max_convex = float(z_convex.abs().max().item())
    # Also model a unit-norm Delta-Rule memory echo along a repeating key
    mem_state = z_convex.clone()
    gamma = 0.99
    for t in range(steps):
        # Memory recalls previous written state with hit h_t (simulating high-hit repeating stream)
        r_recall = torch.stack([rff_hit[:, 0:1] * mem_state, rff_hit[:, 1:2] * z_convex], dim=1)
        h_gate, r_est = compute_rff_gate_and_est(r_recall, rff_hit)
        z_convex = apply_stick_breaking_copy(p_head_seq[t], r_est, h_gate, gate_logits)
        # Delta-rule update on repeating key: S <- gamma * S + (z - S) = (gamma - 1) * S + z
        mem_state = (gamma - 1.0) * mem_state + z_convex
        max_convex = max(max_convex, float(z_convex.abs().max().item()))

    assert torch.isfinite(z_convex).all()
    assert max_convex <= 2.0, f"Convex stick-breaking exceeded bound: max|z|={max_convex}"

    # 2) Contrast against unbounded additive injection z_t = p_head + alpha0 * r0 + alpha1 * r1
    # (unbounded open additive scale alpha > 1 on high-hit repeating stream)
    z_add = torch.ones(B, D, device=dev) * 0.5
    alpha = 1.6  # per head; combined feedback > 2.5x per step -> rapid explosion
    max_add = 0.0
    for t in range(steps):
        r0 = rff_hit[:, 0:1] * z_add
        r1 = rff_hit[:, 1:2] * z_add
        z_add = p_head_seq[t] + alpha * r0 + alpha * r1
        cur = float(z_add.abs().max().item())
        if cur > max_add or not torch.isfinite(z_add).all():
            max_add = cur
            if not torch.isfinite(z_add).all():
                break

    assert (not torch.isfinite(z_add).all()) or (max_add > 1e6), (
        f"Expected additive feedback explosion > 1e6 / inf, got max_add={max_add}"
    )


@pytest.mark.parametrize("device", DEVICES)
def test_dirac_thermostat_activation_suppression_and_edge_cases(device: str):
    dev = torch.device(device)
    thermostat = SelfRegulatingDiracThermostat()

    # 1) Constant Dirac stream ([B, D], [B, T, D], and B=1 sequence [1, T, D]):
    #    rff_hit = 0.76 -> h_gate = (0.76 - 0.40) / 0.40 = 0.90 exactly -> p_drop = 0.25 * 0.81 = 0.2025
    x0 = torch.tensor([0.5, -1.2, 0.3, 0.8, -0.4, 1.1, 0.0, -0.7], device=dev)
    for shape_prefix in ((32,), (4, 16), (1, 32)):
        target_const = x0.expand(*shape_prefix, 8).clone()
        hit_90 = torch.full((*shape_prefix, 2), 0.76, device=dev)
        stats = thermostat.compute_drop_prob(
            target_const,
            hit_90,
            generator=torch.Generator(device=dev).manual_seed(7),
        )
        assert isinstance(stats, DiracThermostatStats)
        assert stats.diff_frac == 0.0
        assert abs(stats.mean_hg - 0.90) < 1e-5
        assert 0.15 < stats.p_drop < 0.25
        assert abs(stats.p_drop - 0.2025) < 1e-5

    # 2) Diverse stream (diff_frac >= 0.85) with saturated hits (mean_hg = 1.0):
    #    p_drop <= 1e-3 -> mask_rff_hit_dirac returns exact identity
    gen = torch.Generator(device=dev).manual_seed(13)
    target_diverse = torch.randn(64, 8, device=dev, generator=gen)
    hit_sat = torch.ones(64, 2, device=dev)
    stats_div = compute_dirac_copy_drop_prob(
        target_diverse,
        hit_sat,
        generator=torch.Generator(device=dev).manual_seed(19),
    )
    assert stats_div.diff_frac >= 0.85
    assert stats_div.p_drop <= 1e-3
    masked_div = mask_rff_hit_dirac(hit_sat, stats_div.p_drop, training=True)
    assert masked_div is hit_sat
    assert torch.equal(masked_div, hit_sat)

    # 3) Repeating multi-mode periodic cycle (period 12, diff_frac >= 0.85): suppressed to identity
    modes = torch.randn(12, 8, device=dev, generator=gen) * 3.0
    cycle_idx = torch.arange(96, device=dev) % 12
    target_cycle = modes[cycle_idx].reshape(4, 24, 8)
    hit_cycle = torch.ones(4, 24, 2, device=dev)
    stats_cyc = compute_dirac_copy_drop_prob(
        target_cycle,
        hit_cycle,
        generator=torch.Generator(device=dev).manual_seed(29),
    )
    assert stats_cyc.diff_frac >= 0.85
    assert stats_cyc.p_drop <= 1e-3
    assert thermostat.mask_hit(hit_cycle, stats_cyc) is hit_cycle

    # 4) Sub-deadzone hits on a constant Dirac stream: mean_hg == 0.0 -> p_drop == 0.0
    target_const = x0.expand(32, 8).clone()
    hit_sub = torch.full((32, 2), 0.38, device=dev)
    stats_sub = compute_dirac_copy_drop_prob(target_const, hit_sub)
    assert stats_sub.mean_hg == 0.0
    assert stats_sub.p_drop == 0.0
    assert mask_rff_hit_dirac(hit_sub, stats_sub.p_drop, training=True) is hit_sub

    # 5) B < 2 and empty inputs -> p_drop == 0.0
    for small_prefix in ((1,), (1, 1), (0,)):
        st_small = compute_dirac_copy_drop_prob(
            torch.ones((*small_prefix, 8), device=dev),
            torch.ones((*small_prefix, 2), device=dev),
        )
        assert st_small.p_drop == 0.0

    # 6) Non-finite target_x or rff_hit -> p_drop == 0.0 (never triggers false Dirac drop)
    bad_x = target_const.clone()
    bad_x[0, 0] = float("nan")
    assert compute_dirac_copy_drop_prob(bad_x, torch.ones(32, 2, device=dev)).p_drop == 0.0

    bad_x_inf = target_const.clone()
    bad_x_inf[3, 2] = float("inf")
    assert compute_dirac_copy_drop_prob(bad_x_inf, torch.ones(32, 2, device=dev)).p_drop == 0.0

    bad_hit = torch.ones(32, 2, device=dev)
    bad_hit[1, 0] = float("nan")
    assert compute_dirac_copy_drop_prob(target_const, bad_hit).p_drop == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_dirac_mask_all_heads_simultaneous_eval_identity_and_generator_repro(device: str):
    dev = torch.device(device)
    thermostat = SelfRegulatingDiracThermostat()

    for shape in ((256, 3), (8, 32, 3)):
        rff_hit = torch.linspace(0.5, 1.0, steps=torch.Size(shape).numel(), device=dev).reshape(shape)
        rff_hit_orig = rff_hit.clone()

        # Reproducibility with native-device generator AND CPU generator on CUDA
        g1 = torch.Generator(device=dev).manual_seed(101)
        g2 = torch.Generator(device=dev).manual_seed(101)
        m1 = mask_rff_hit_dirac(rff_hit, 0.25, training=True, generator=g1)
        m2 = mask_rff_hit_dirac(rff_hit, 0.25, training=True, generator=g2)
        assert torch.equal(m1, m2)

        # Must not mutate original rff_hit (scoping contract: h_ctx and D_cond stay unmasked)
        assert torch.equal(rff_hit, rff_hit_orig)

        # Every row must drop ALL heads simultaneously or keep ALL heads simultaneously
        zero_heads = (m1 == 0.0).sum(dim=-1)
        num_heads = shape[-1]
        assert ((zero_heads == 0) | (zero_heads == num_heads)).all()
        kept_rows = zero_heads == 0
        assert torch.equal(m1[kept_rows], rff_hit[kept_rows])
        drop_rate = float((zero_heads == num_heads).float().mean().item())
        assert 0.12 < drop_rate < 0.38

        # Different seed gives different mask
        g3 = torch.Generator(device=dev).manual_seed(202)
        m3 = mask_rff_hit_dirac(rff_hit, 0.25, training=True, generator=g3)
        assert not torch.equal(m1, m3)

        # CPU generator works seamlessly on CUDA tensors too
        g_cpu_a = torch.Generator(device="cpu").manual_seed(303)
        g_cpu_b = torch.Generator(device="cpu").manual_seed(303)
        m_cpu_a = mask_rff_hit_dirac(rff_hit, 0.25, training=True, generator=g_cpu_a)
        m_cpu_b = mask_rff_hit_dirac(rff_hit, 0.25, training=True, generator=g_cpu_b)
        assert torch.equal(m_cpu_a, m_cpu_b)

        # eval() / training=False must be exact identity even at p_drop=0.99
        assert mask_rff_hit_dirac(rff_hit, 0.99, training=False) is rff_hit
        thermostat.eval()
        assert thermostat.mask_hit(rff_hit, 0.99) is rff_hit
        assert thermostat(rff_hit, 0.99) is rff_hit
        thermostat.train()


@pytest.mark.parametrize("device", DEVICES)
def test_dirac_closed_loop_integrator_drift_reduction(device: str):
    """Prove thermostat keeps p_head supervised and slashes closed-loop drift by >= 10x."""
    dev = torch.device(device)
    B, d_ctx, D, H = 32, 32, 8, 2
    x0 = torch.tensor([0.8, -0.6, 0.4, 0.9, -0.5, 0.7, -0.3, 0.6], device=dev)
    h_ctx = torch.ones(B, d_ctx, device=dev) * 0.25
    target = x0.unsqueeze(0).expand(B, D)
    rff_hit_tf = torch.full((B, H), 0.95, device=dev)
    rff_recall_tf = rff_hit_tf.unsqueeze(-1) * target.unsqueeze(1).expand(B, H, D)

    def _train_and_rollout(use_thermostat: bool) -> tuple[float, float]:
        torch.manual_seed(2026)
        p_head_param = nn.Parameter(
            x0.clone() + torch.tensor([0.5, -0.4, 0.45, -0.35, 0.5, -0.45, 0.4, -0.5], device=dev)
        )
        # Sharp gate mimicking Dirac copy-gate lock-in (effective g ~ 0.96 on high-hit constant stream)
        gate = StickBreakingCopyGate(d_ctx=d_ctx, num_heads=H, init_bias=(0.0, 2.5)).to(dev)
        thermostat = SelfRegulatingDiracThermostat()
        opt = torch.optim.SGD([p_head_param, *gate.parameters()], lr=0.15)
        gen_perm = torch.Generator(device=dev).manual_seed(55)
        gen_drop = torch.Generator(device=dev).manual_seed(77)

        for _ in range(120):
            opt.zero_grad(set_to_none=True)
            hit_in = rff_hit_tf
            if use_thermostat:
                stats = thermostat.compute_drop_prob(target, rff_hit_tf, generator=gen_perm)
                hit_in = thermostat.mask_hit(rff_hit_tf, stats, generator=gen_drop)
            p_head = p_head_param.unsqueeze(0).expand(B, D)
            p_out = gate(p_head, h_ctx, rff_recall_tf, hit_in)
            # Per-sample squared L2 distance for deterministic unit-test convergence verification
            loss = (p_out - target).square().sum(dim=-1).mean()
            loss.backward()
            opt.step()

        # Closed-loop evaluation (eval mode, thermostat strictly OFF):
        # Delta-Rule integrator writes emitted z_t back into memory and reads it at t+1.
        gate.eval()
        thermostat.eval()
        with torch.no_grad():
            head_err = float((p_head_param - x0).abs().max().item())
            z_cur = x0.unsqueeze(0).clone()
            mem_k2 = x0.unsqueeze(0).clone()
            mem_k3 = x0.unsqueeze(0).clone()
            ctx_1 = h_ctx[:1]
            hit_1 = rff_hit_tf[:1]
            # Verify thermostat is exact identity in eval
            assert thermostat.mask_hit(hit_1, 0.25) is hit_1
            for _ in range(64):
                r_rec = torch.stack([hit_1[:, 0:1] * mem_k2, hit_1[:, 1:2] * mem_k3], dim=1)
                z_cur = gate(p_head_param.unsqueeze(0), ctx_1, r_rec, hit_1)
                # Delta-rule overwrite on repeating constant key integrates p_head bias
                mem_k2 = 0.01 * mem_k2 + 0.99 * z_cur
                mem_k3 = 0.005 * mem_k3 + 0.995 * z_cur
            drift = float((z_cur[0] - x0).abs().max().item())
        return head_err, drift

    head_err_off, drift_off = _train_and_rollout(use_thermostat=False)
    head_err_on, drift_on = _train_and_rollout(use_thermostat=True)

    assert head_err_off > 0.25, f"Expected starved p_head without thermostat, got {head_err_off}"
    assert drift_off > 0.20, f"Expected large closed-loop drift without thermostat, got {drift_off}"
    assert head_err_on < 0.01, f"Expected tightly supervised p_head with thermostat, got {head_err_on}"
    assert drift_on < 0.01, f"Expected tiny closed-loop drift with thermostat, got {drift_on}"
    assert drift_off / max(drift_on, 1e-12) >= 10.0, (
        f"Expected >= 10x drift reduction, got off={drift_off:.6f}, on={drift_on:.6f}"
    )


@pytest.mark.parametrize("device", DEVICES)
def test_detach_gate_cond_only_gradient_isolation(device: str):
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(89)
    B, d_ctx, D, H = 6, 40, 8, 2

    gate = StickBreakingCopyGate(d_ctx=d_ctx, num_heads=H).to(dev)
    p_head = torch.randn(B, D, device=dev, generator=gen, requires_grad=True)
    h_ctx = torch.randn(B, d_ctx, device=dev, generator=gen, requires_grad=True)
    rff_recall = torch.randn(B, H, D, device=dev, generator=gen)
    rff_hit = torch.full((B, H), 0.90, device=dev)
    target = torch.randn(B, D, device=dev, generator=gen)

    # 1) Detached branch (unconditional critic path): exact 0.0 grad on BOTH copy_gate_pre & copy_gate
    gate.zero_grad(set_to_none=True)
    p_out_det = gate(p_head, h_ctx, rff_recall, rff_hit, detach_gate=True)
    loss_uncond = (p_out_det - target).square().mean()
    loss_uncond.backward()
    assert p_head.grad is not None and float(p_head.grad.abs().max().item()) > 0.0
    for name, param in gate.named_parameters():
        assert param.grad is None, f"Expected exact 0.0 (None) grad for {name} under detach_gate=True"

    # Explicit autograd.grad verification
    out_det_check = gate(p_head, h_ctx, rff_recall, rff_hit, detach_gate=True)
    gate_params = (
        gate.copy_gate_pre.weight,
        gate.copy_gate_pre.bias,
        gate.copy_gate.weight,
        gate.copy_gate.bias,
    )
    det_grads = torch.autograd.grad(out_det_check.square().sum(), gate_params, allow_unused=True)
    assert all(g is None for g in det_grads)

    # 2) Live branch (conditional critic path): nonzero grad on ALL 4 gate params
    gate.zero_grad(set_to_none=True)
    p_out_live = gate(p_head, h_ctx, rff_recall, rff_hit, detach_gate=False)
    loss_cond = (p_out_live - target).square().mean()
    loss_cond.backward()
    cond_only_grads = {}
    for name, param in gate.named_parameters():
        assert param.grad is not None, f"Expected live grad for {name} under detach_gate=False"
        assert float(param.grad.abs().max().item()) > 0.0
        cond_only_grads[name] = param.grad.clone()

    # 3) Combined dual-critic pass: huge unconditional loss with detach_gate=True changes gate grads by exact 0.0
    gate.zero_grad(set_to_none=True)
    out_c = gate(p_head, h_ctx, rff_recall, rff_hit, detach_gate=False)
    out_u = gate(p_head, h_ctx, rff_recall, rff_hit, detach_gate=True)
    total_loss = (out_c - target).square().mean() + 1000.0 * (out_u + 5.0 * target).square().mean()
    total_loss.backward()
    for name, param in gate.named_parameters():
        assert param.grad is not None
        assert float((param.grad - cond_only_grads[name]).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_fp64_fwad_vs_revad_jvp_parity(device: str):
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(131)

    # 1) compute_rff_gate_and_est (smooth interior hit values avoiding piecewise kinks)
    r_rec = torch.randn(4, 3, 2, 6, device=dev, dtype=torch.float64, generator=gen, requires_grad=True)
    # Interior points in (0.40, 0.80) and (0.85, 1.0)
    r_hit = torch.tensor(
        [[[0.55, 0.91], [0.68, 0.88], [0.47, 0.94]]] * 4,
        device=dev,
        dtype=torch.float64,
        requires_grad=True,
    )
    t_rec = torch.randn_like(r_rec)
    t_hit = torch.randn_like(r_hit)
    diff_est = _fwad_vs_revad_max_diff(
        lambda rec, hit: compute_rff_gate_and_est(rec, hit)[1],
        (r_rec, r_hit),
        (t_rec, t_hit),
    )
    diff_hg = _fwad_vs_revad_max_diff(
        lambda rec, hit: compute_rff_gate_and_est(rec, hit)[0],
        (r_rec, r_hit),
        (t_rec, t_hit),
    )
    assert diff_est < 1e-10
    assert diff_hg < 1e-10

    # 2) apply_stick_breaking_copy across H in {1, 2, 3, 4}
    for num_heads in (1, 2, 3, 4):
        p_h = torch.randn(3, 5, 6, device=dev, dtype=torch.float64, generator=gen, requires_grad=True)
        r_e = torch.randn(3, 5, num_heads, 6, device=dev, dtype=torch.float64, generator=gen, requires_grad=True)
        h_g = (torch.rand(3, 5, num_heads, device=dev, dtype=torch.float64, generator=gen) * 0.7 + 0.15).requires_grad_(True)
        g_l = torch.randn(3, 5, num_heads, device=dev, dtype=torch.float64, generator=gen, requires_grad=True)
        primals = (p_h, r_e, h_g, g_l)
        tangents = tuple(torch.randn_like(x) for x in primals)
        diff_sb = _fwad_vs_revad_max_diff(apply_stick_breaking_copy, primals, tangents)
        assert diff_sb < 1e-10, f"H={num_heads}: fwAD vs revAD diff={diff_sb}"

    # 3) StickBreakingCopyGate wrt ALL inputs + ALL weights (both detach_gate=False and True, 2D & 3D)
    for lead in ((4,), (2, 3)):
        for detach_gate in (False, True):
            gate = StickBreakingCopyGate(d_ctx=24, num_heads=2).to(dev).double()
            p_h = torch.randn((*lead, 6), device=dev, dtype=torch.float64, generator=gen, requires_grad=True)
            h_c = torch.randn((*lead, 24), device=dev, dtype=torch.float64, generator=gen, requires_grad=True)
            r_r = torch.randn((*lead, 2, 6), device=dev, dtype=torch.float64, generator=gen, requires_grad=True)
            r_h = (torch.rand((*lead, 2), device=dev, dtype=torch.float64, generator=gen) * 0.25 + 0.50).requires_grad_(True)

            w1 = gate.copy_gate_pre.weight.detach().clone().requires_grad_(True)
            b1 = gate.copy_gate_pre.bias.detach().clone().requires_grad_(True)
            w2 = gate.copy_gate.weight.detach().clone().requires_grad_(True)
            b2 = gate.copy_gate.bias.detach().clone().requires_grad_(True)

            def _run_gate_functional(ph, hc, rr, rh, _w1, _b1, _w2, _b2):
                params = {
                    "copy_gate_pre.weight": _w1,
                    "copy_gate_pre.bias": _b1,
                    "copy_gate.weight": _w2,
                    "copy_gate.bias": _b2,
                }
                return torch.func.functional_call(
                    gate,
                    params,
                    (ph, hc, rr, rh),
                    {"detach_gate": detach_gate},
                )

            primals = (p_h, h_c, r_r, r_h, w1, b1, w2, b2)
            tangents = tuple(torch.randn_like(x) for x in primals)
            diff_fn = _fwad_vs_revad_max_diff(_run_gate_functional, primals, tangents)
            assert diff_fn < 1e-10

            # Direct module call differentiating wrt inputs
            diff_mod = _fwad_vs_revad_max_diff(
                lambda ph, hc, rr, rh: gate(ph, hc, rr, rh, detach_gate=detach_gate),
                (p_h, h_c, r_r, r_h),
                tuple(torch.randn_like(x) for x in (p_h, h_c, r_r, r_h)),
            )
            assert diff_mod < 1e-10

    # 4) mask_rff_hit_dirac in fp64 (active and identity)
    rh_m = torch.rand(6, 2, device=dev, dtype=torch.float64, generator=gen, requires_grad=True)
    th_m = torch.randn_like(rh_m)
    diff_mask_active = _fwad_vs_revad_max_diff(
        lambda rh: mask_rff_hit_dirac(
            rh, 0.25, training=True, generator=torch.Generator(device=dev).manual_seed(9)
        ),
        (rh_m,),
        (th_m,),
    )
    diff_mask_eval = _fwad_vs_revad_max_diff(
        lambda rh: mask_rff_hit_dirac(rh, 0.25, training=False),
        (rh_m,),
        (th_m,),
    )
    assert diff_mask_active < 1e-10
    assert diff_mask_eval < 1e-10


def test_static_ast_and_runtime_architectural_audit():
    source_path = Path(copy_gate_mod.__file__).resolve()
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))

    forbidden_identifiers = {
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
        "vector_norm",
        # Softmax & output-squashing modules
        "Softmax",
        "LogSoftmax",
        "Softmax2d",
        "softmax",
        "log_softmax",
        "Sigmoid",
        "Tanh",
        "tanh",
        # Auxiliary losses
        "mse_loss",
        "l1_loss",
        "smooth_l1_loss",
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
        "cross_entropy",
        "nll_loss",
        "kl_div",
        "MSELoss",
        "L1Loss",
        "SmoothL1Loss",
        "BCELoss",
        "BCEWithLogitsLoss",
        "CrossEntropyLoss",
        "NLLLoss",
        "KLDivLoss",
    }

    violations: list[str] = []
    sigmoid_call_owners: list[str] = []

    def _walk(node: ast.AST, current_fn: str = "<module>") -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            current_fn = node.name
        if isinstance(node, ast.Name) and node.id in forbidden_identifiers:
            violations.append(f"Name {node.id} in {current_fn}")
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_identifiers:
                violations.append(f"Attribute .{node.attr} in {current_fn}")
            if node.attr == "sigmoid":
                sigmoid_call_owners.append(current_fn)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in forbidden_identifiers:
                    violations.append(f"ImportFrom {alias.name}")
        for child in ast.iter_child_nodes(node):
            _walk(child, current_fn)

    _walk(tree)
    assert violations == [], f"Forbidden AST references found: {violations}"
    # Functional torch.sigmoid is permitted strictly inside _stick_breaking_blend on scalar weights
    assert sigmoid_call_owners == ["_stick_breaking_blend"]

    # Runtime module audit + _fwad_path_is_attn_free + ParticleGAN fast-path check
    forbidden_module_types = (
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
        nn.Sigmoid,
        nn.Tanh,
    )
    if hasattr(nn, "RMSNorm"):
        forbidden_module_types = (*forbidden_module_types, nn.RMSNorm)

    gate = StickBreakingCopyGate(d_ctx=64, num_heads=2)
    thermostat = SelfRegulatingDiracThermostat()

    for mod_root in (gate, thermostat):
        assert getattr(mod_root, "_fwad_path_is_attn_free", False) is True
        for sub in mod_root.modules():
            assert not isinstance(sub, forbidden_module_types), f"Forbidden module: {type(sub)}"

    from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode

    assert _critic_needs_fwad_attn_mode(gate) is False
    assert _critic_needs_fwad_attn_mode(thermostat) is False


def test_validation_errors():
    with pytest.raises(ValueError):
        compute_rff_gate_and_est(torch.randn(2, 2, 4), torch.randn(2, 3))
    with pytest.raises(ValueError):
        compute_rff_gate_and_est(torch.randn(2, 2, 4), torch.randn(2, 2), hit_deadzone=0.9, hit_full=0.5)
    with pytest.raises(ValueError):
        compute_rff_gate_and_est(torch.randn(2, 2, 4), torch.randn(2, 2), unbias_clamp=0.0)
    with pytest.raises(ValueError):
        apply_stick_breaking_copy(torch.randn(2, 4), torch.randn(2, 2, 5), torch.ones(2, 2), torch.zeros(2, 2))
    with pytest.raises(ValueError):
        StickBreakingCopyGate(d_ctx=32, num_heads=2, init_bias=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        compute_dirac_copy_drop_prob(torch.randn(4, 3), torch.randn(5, 2))
    with pytest.raises(ValueError):
        mask_rff_hit_dirac(torch.randn(4, 2), p_drop=1.5)
    with pytest.raises(TypeError):
        compute_rff_hit_gate([0.5, 0.9])  # type: ignore[arg-type]
