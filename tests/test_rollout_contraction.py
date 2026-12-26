"""Tests for Primitive 4: strictly causal self-feeding rollout contraction."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD
import torch.nn.functional as F
from particlegan import GANLoss
from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode

import particlestream
import particlestream.rollout_contraction as rc
from particlestream.rollout_contraction import (
    ALLOWED_ROLLOUT_CONTRACTION_MODES,
    UNSAFE_ROLLOUT_CONTRACTION_MODES,
    CausalSelfFeedContraction,
    CleanDSelfGLossBundle,
    RolloutContractionLossOutput,
    RolloutContractionSchedule,
    build_causal_self_fed_context,
    compute_clean_d_self_g_critic_loss,
    compute_clean_d_self_g_generator_loss,
    compute_clean_d_self_g_losses,
    compute_self_feed_prob,
    should_run_self_feed,
)


DEVICES = [torch.device("cpu")] + (
    [torch.device("cuda")] if torch.cuda.is_available() else []
)


def _sequential_reference_eligibility(
    active_mask: torch.Tensor,
    episode_reset: torch.Tensor,
    clean_prefix_len: int,
) -> torch.Tensor:
    """Reference sequential loop matching Primitive 4A eligibility semantics."""
    batch_size, seq_len = active_mask.shape
    eligible = torch.zeros((batch_size, seq_len), device=active_mask.device, dtype=torch.bool)
    pos = torch.zeros((batch_size,), device=active_mask.device, dtype=torch.long)
    for t in range(seq_len):
        is_rst_t = episode_reset[:, t] | (~active_mask[:, t])
        pos = torch.where(is_rst_t, torch.zeros_like(pos), pos + 1)
        if t >= 1:
            elig_t = (~episode_reset[:, t]) & active_mask[:, t]
            if clean_prefix_len > 1:
                elig_t = elig_t & (pos >= clean_prefix_len)
            eligible[:, t] = elig_t
    return eligible


class _TinyZeroNormGenerator(nn.Module):
    _fwad_path_is_attn_free = True

    def __init__(self, z_dim: int, ctx_dim: int, out_dim: int, hidden: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(z_dim + ctx_dim, hidden)
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, z: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(torch.cat((z, ctx), dim=-1))))


class _TinyZeroNormCondCritic(nn.Module):
    _fwad_path_is_attn_free = True

    def __init__(self, x_dim: int, ctx_dim: int, hidden: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(x_dim + ctx_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(torch.cat((x, ctx), dim=-1)))).squeeze(-1)


class _TinyZeroNormManCritic(nn.Module):
    _fwad_path_is_attn_free = True

    def __init__(self, x_dim: int, hidden: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(x_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x))).squeeze(-1)


def test_workspace_import_resolution_and_public_exports():
    repo_root = Path(__file__).resolve().parents[1]
    resolved_pkg = Path(particlestream.__file__).resolve()
    assert repo_root in resolved_pkg.parents, (repo_root, resolved_pkg)

    expected = {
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
    }
    assert set(rc.__all__) == expected
    for name in rc.__all__:
        assert hasattr(rc, name)
    assert ALLOWED_ROLLOUT_CONTRACTION_MODES == ("off", "clean_d_self_g")
    assert set(UNSAFE_ROLLOUT_CONTRACTION_MODES) == {"clean_d_self_man", "alt_cond_man"}


def test_schedule_validation_and_unsafe_mode_rejection():
    default = RolloutContractionSchedule()
    assert default.mode == "clean_d_self_g"
    assert default.max_p_self == 0.75
    assert default.warmup_steps == 104
    assert default.ramp_steps == 150
    assert default.period == 6
    assert default.phases == (2, 4)
    assert default.clean_prefix_len == 0
    assert default.self_g_weight == 1.0
    assert default.keep_memory_clean is True

    off_sched = RolloutContractionSchedule(mode="off")
    assert off_sched.mode == "off"

    # Explicitly reject unsafe modes with clear explanations of why conditional + manifold contraction is required.
    with pytest.raises(ValueError, match="clean_d_self_man") as exc_man:
        RolloutContractionSchedule(mode="clean_d_self_man")
    msg_man = str(exc_man.value).lower()
    assert "conditional" in msg_man and "manifold" in msg_man and "clean_d_self_g" in msg_man

    with pytest.raises(ValueError, match="alt_cond_man") as exc_alt:
        RolloutContractionSchedule(mode="alt_cond_man")
    msg_alt = str(exc_alt.value).lower()
    assert "d_cond" in msg_alt and "clean_d_self_g" in msg_alt

    with pytest.raises(ValueError, match="Unsupported rollout contraction mode"):
        RolloutContractionSchedule(mode="self_d_self_g")

    with pytest.raises(ValueError, match="mode"):
        RolloutContractionSchedule(mode=123)  # type: ignore[arg-type]

    # Invalid numeric / type parameters.
    with pytest.raises(ValueError, match="max_p_self"):
        RolloutContractionSchedule(max_p_self=-0.1)
    with pytest.raises(ValueError, match="max_p_self"):
        RolloutContractionSchedule(max_p_self=1.1)
    with pytest.raises(ValueError, match="max_p_self"):
        RolloutContractionSchedule(max_p_self=float("nan"))
    with pytest.raises(ValueError, match="max_p_self"):
        RolloutContractionSchedule(max_p_self=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="warmup_steps"):
        RolloutContractionSchedule(warmup_steps=-1)
    with pytest.raises(ValueError, match="ramp_steps"):
        RolloutContractionSchedule(ramp_steps=-1)
    with pytest.raises(ValueError, match="period"):
        RolloutContractionSchedule(period=0)
    with pytest.raises(ValueError, match="phases"):
        RolloutContractionSchedule(phases=[2, 4])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="phases"):
        RolloutContractionSchedule(phases=(True,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="clean_prefix_len"):
        RolloutContractionSchedule(clean_prefix_len=-1)
    with pytest.raises(ValueError, match="self_g_weight"):
        RolloutContractionSchedule(self_g_weight=-0.5)
    with pytest.raises(ValueError, match="keep_memory_clean"):
        RolloutContractionSchedule(keep_memory_clean=1)  # type: ignore[arg-type]


def test_schedule_ramp_and_disjoint_phase_zero_collisions():
    # Default ramp: warmup=104, ramp=150, max_p_self=0.75.
    assert compute_self_feed_prob(0) == 0.0
    assert compute_self_feed_prob(103) == 0.0
    assert compute_self_feed_prob(104) == pytest.approx(0.75 * (1.0 / 150.0))
    # Exact ramp midpoint: step = 104 + 74 = 178 -> (178 - 104 + 1) / 150 = 75 / 150 = 0.5.
    assert compute_self_feed_prob(178) == pytest.approx(0.75 * 0.5)
    # Exact saturation at step = 104 + 150 - 1 = 253 and beyond.
    assert compute_self_feed_prob(253) == pytest.approx(0.75)
    assert compute_self_feed_prob(500) == pytest.approx(0.75)

    # ramp_steps=0 jumps immediately to max_p_self at warmup_steps.
    assert compute_self_feed_prob(9, max_p_self=0.6, warmup_steps=10, ramp_steps=0) == 0.0
    assert compute_self_feed_prob(10, max_p_self=0.6, warmup_steps=10, ramp_steps=0) == pytest.approx(0.6)
    assert compute_self_feed_prob(50, max_p_self=0.6, warmup_steps=10, ramp_steps=0) == pytest.approx(0.6)

    # max_p_self=0 always returns 0.0.
    for step in (0, 104, 178, 300):
        assert compute_self_feed_prob(step, max_p_self=0.0) == 0.0

    # Disjoint phase schedule verification: default period=6, phases=(2, 4).
    sched = RolloutContractionSchedule()
    for step in range(0, 104):
        assert not should_run_self_feed(step, sched)

    active_steps = [s for s in range(104, 104 + 600) if should_run_self_feed(s, sched)]
    # Exactly 2 out of every 6 steps = 33.333%.
    assert len(active_steps) == 200
    # Zero collisions with odd-step critics (step % 2 == 1) and zero collisions with step % 6 == 0.
    assert all(s % 2 == 0 for s in active_steps)
    assert all(s % 6 in (2, 4) for s in active_steps)
    assert not any(s % 2 == 1 for s in active_steps)
    assert not any(s % 6 == 0 for s in active_steps)

    # mode="off", max_p_self=0.0, and empty phases never activate.
    assert not any(should_run_self_feed(s, RolloutContractionSchedule(mode="off")) for s in range(300))
    assert not any(should_run_self_feed(s, RolloutContractionSchedule(max_p_self=0.0)) for s in range(300))
    assert not any(should_run_self_feed(s, RolloutContractionSchedule(phases=())) for s in range(300))

    # Modulo normalization for phases >= period or negative phases.
    wrapped = RolloutContractionSchedule(warmup_steps=0, period=6, phases=(-4, 10))
    assert wrapped.normalized_phases == frozenset({2, 4})
    assert [s for s in range(12) if should_run_self_feed(s, wrapped)] == [2, 4, 8, 10]
    assert wrapped.prob(0) == pytest.approx(compute_self_feed_prob(0, warmup_steps=0))
    assert wrapped.is_active(2) is True
    assert wrapped.is_active(3) is False


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("clean_prefix_len", (0, 1, 2, 3, 5))
def test_bos_reset_clean_prefix_and_sequential_reference_parity(device, clean_prefix_len):
    gen = torch.Generator(device="cpu").manual_seed(2026 + clean_prefix_len)
    batch_size, seq_len, dim = 6, 20, 7
    ctx = torch.randn((batch_size, seq_len, dim), generator=gen).to(device)
    fake_prev = torch.randn((batch_size, seq_len, dim), generator=gen).to(device) + 5.0

    # Construct rich multi-episode patterns:
    # b=0: BOS inactive at t=0, mid-sequence reset at t=7 and t=14
    # b=1: no reset at t=0, active throughout, single reset at t=10
    # b=2: multiple inactive gaps and resets
    # b=3: all resets
    # b=4: all inactive
    # b=5: no resets and all active
    active = torch.ones((batch_size, seq_len), dtype=torch.bool)
    reset = torch.zeros((batch_size, seq_len), dtype=torch.bool)

    active[0, 0] = False
    reset[0, 7] = True
    reset[0, 14] = True

    reset[1, 10] = True

    active[2, 0] = False
    active[2, 5] = False
    reset[2, 5] = True
    active[2, 11] = False
    reset[2, 16] = True

    reset[3, :] = True
    active[4, :] = False

    active = active.to(device)
    reset = reset.to(device)

    out, use_self = build_causal_self_fed_context(
        ctx,
        fake_prev,
        active_mask=active,
        episode_reset=reset,
        p_self=1.0,
        clean_prefix_len=clean_prefix_len,
        return_mask=True,
    )

    ref_eligible = _sequential_reference_eligibility(active, reset, clean_prefix_len)
    assert torch.equal(use_self, ref_eligible)

    # t == 0, every reset, and every inactive/BOS slot are strictly preserved.
    assert not use_self[:, 0].any()
    assert not use_self[reset].any()
    assert not use_self[~active].any()
    assert torch.equal(out[:, 0], ctx[:, 0])
    assert torch.equal(out[reset], ctx[reset])
    assert torch.equal(out[~active], ctx[~active])

    # Every protected slot is bit-identical to ctx; every self-fed slot equals fake_prev[:, t - 1].
    assert torch.equal(out[~use_self], ctx[~use_self])
    shifted_ref = torch.cat((torch.zeros_like(fake_prev[:, :1, :]), fake_prev[:, :-1, :]), dim=1)
    assert torch.equal(out[use_self], shifted_ref[use_self])


@pytest.mark.parametrize("device", DEVICES)
def test_exact_detached_fake_prev_injection_and_grad_routing(device):
    gen = torch.Generator(device="cpu").manual_seed(17)
    batch_size, seq_len, dim = 4, 12, 5
    ctx = torch.randn((batch_size, seq_len, dim), generator=gen, device="cpu").to(device).requires_grad_(True)
    fake_prev = (
        torch.randn((batch_size, seq_len, dim), generator=gen, device="cpu")
        .to(device)
        .requires_grad_(True)
    )
    reset = torch.zeros((batch_size, seq_len), device=device, dtype=torch.bool)
    reset[:, 6] = True
    active = torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)
    active[:, 0] = False

    draw_gen = torch.Generator(device=device).manual_seed(99)
    out, use_self = build_causal_self_fed_context(
        ctx,
        fake_prev,
        active_mask=active,
        episode_reset=reset,
        p_self=0.75,
        clean_prefix_len=0,
        generator=draw_gen,
        return_mask=True,
    )
    assert use_self.any() and (~use_self).any()

    # Exact values on injected slots.
    for b in range(batch_size):
        for t in range(seq_len):
            if use_self[b, t]:
                assert t >= 1
                assert torch.equal(out[b, t], fake_prev.detach()[b, t - 1])
            else:
                assert torch.equal(out[b, t], ctx[b, t])

    # Backward: fake_prev MUST stay strictly detached (grad is None); ctx gets 1 on clean, 0 on self-fed.
    weights = torch.randn((batch_size, seq_len, dim), generator=gen, device="cpu").to(device)
    (out * weights).sum().backward()

    assert fake_prev.grad is None
    assert ctx.grad is not None
    expected_ctx_grad = torch.where(use_self.unsqueeze(-1), torch.zeros_like(weights), weights)
    assert torch.equal(ctx.grad, expected_ctx_grad)


@pytest.mark.parametrize("device", DEVICES)
def test_3d_and_flat_2d_equivalence_and_early_exits(device):
    gen = torch.Generator(device="cpu").manual_seed(31)
    batch_size, seq_len, dim = 3, 10, 6
    ctx_3d = torch.randn((batch_size, seq_len, dim), generator=gen).to(device)
    fake_3d = torch.randn((batch_size, seq_len, dim), generator=gen).to(device)
    active_3d = (torch.rand((batch_size, seq_len, 1), generator=gen) > 0.15).float().to(device)
    reset_3d = (torch.rand((batch_size, seq_len), generator=gen) < 0.2).to(device)

    g3 = torch.Generator(device="cpu").manual_seed(1234)
    out_3d, mask_3d = build_causal_self_fed_context(
        ctx_3d,
        fake_3d,
        active_mask=active_3d,
        episode_reset=reset_3d,
        seq_len=seq_len,
        p_self=0.65,
        clean_prefix_len=2,
        generator=g3,
        return_mask=True,
    )

    # Flat 2D with flat masks [B*T, 1] and [B*T].
    ctx_2d = ctx_3d.reshape(batch_size * seq_len, dim)
    fake_2d = fake_3d.reshape(batch_size * seq_len, dim)
    g2 = torch.Generator(device="cpu").manual_seed(1234)
    out_2d, mask_2d = build_causal_self_fed_context(
        ctx_2d,
        fake_2d,
        active_mask=active_3d.reshape(batch_size * seq_len, 1),
        episode_reset=reset_3d.reshape(batch_size * seq_len),
        seq_len=seq_len,
        p_self=0.65,
        clean_prefix_len=2,
        generator=g2,
        return_mask=True,
    )

    assert out_2d.shape == (batch_size * seq_len, dim)
    assert mask_2d.shape == (batch_size * seq_len,)
    assert torch.equal(out_2d.reshape(batch_size, seq_len, dim), out_3d)
    assert torch.equal(mask_2d.reshape(batch_size, seq_len), mask_3d)

    # Early exits: T <= 1, p_self <= 0.0, flat N % T != 0, empty batch.
    ctx_t1 = torch.randn((2, 1, dim), device=device)
    out_t1, mask_t1 = build_causal_self_fed_context(
        ctx_t1, torch.randn_like(ctx_t1), p_self=1.0, return_mask=True
    )
    assert out_t1 is ctx_t1
    assert mask_t1.shape == (2, 1) and not mask_t1.any()

    ctx_t0 = torch.empty((2, 0, dim), device=device)
    out_t0, mask_t0 = build_causal_self_fed_context(
        ctx_t0, torch.empty_like(ctx_t0), p_self=1.0, return_mask=True
    )
    assert out_t0 is ctx_t0
    assert mask_t0.shape == (2, 0)

    out_p0, mask_p0 = build_causal_self_fed_context(
        ctx_3d, fake_3d, p_self=0.0, return_mask=True
    )
    assert out_p0 is ctx_3d
    assert mask_p0.shape == (batch_size, seq_len) and not mask_p0.any()

    ctx_indivisible = torch.randn((11, dim), device=device)
    out_ind, mask_ind = build_causal_self_fed_context(
        ctx_indivisible,
        torch.randn_like(ctx_indivisible),
        seq_len=4,
        p_self=1.0,
        return_mask=True,
    )
    assert out_ind is ctx_indivisible
    assert mask_ind.shape == (11,) and not mask_ind.any()

    # Input validation guards.
    with pytest.raises(ValueError, match="seq_len"):
        build_causal_self_fed_context(ctx_2d, fake_2d)
    with pytest.raises(ValueError, match="seq_len"):
        build_causal_self_fed_context(ctx_3d, fake_3d, seq_len=seq_len + 1)
    with pytest.raises(ValueError, match="fake_prev shape"):
        build_causal_self_fed_context(ctx_3d, fake_3d[:, :-1, :])


@pytest.mark.parametrize("device", DEVICES)
def test_exact_zero_future_leakage_every_cut(device):
    gen = torch.Generator(device="cpu").manual_seed(77)
    batch_size, seq_len, dim = 4, 14, 5
    ctx = torch.randn((batch_size, seq_len, dim), generator=gen).to(device)
    fake_prev = torch.randn((batch_size, seq_len, dim), generator=gen).to(device)
    active = (torch.rand((batch_size, seq_len), generator=gen) > 0.1).to(device)
    reset = (torch.rand((batch_size, seq_len), generator=gen) < 0.2).to(device)

    for clean_prefix_len in (0, 2, 3):
        g_base = torch.Generator(device="cpu").manual_seed(555)
        base_out, base_mask = build_causal_self_fed_context(
            ctx,
            fake_prev,
            active_mask=active,
            episode_reset=reset,
            p_self=0.75,
            clean_prefix_len=clean_prefix_len,
            generator=g_base,
            return_mask=True,
        )

        # Perturb future [c:] for EVERY cut c in 1..T-1 (both ctx and fake_prev, plus future masks).
        for cut in range(1, seq_len):
            ctx_pert = ctx.clone()
            fake_pert = fake_prev.clone()
            active_pert = active.clone()
            reset_pert = reset.clone()
            ctx_pert[:, cut:] = ctx_pert[:, cut:] + 100.0
            fake_pert[:, cut:] = fake_pert[:, cut:] - 77.0
            active_pert[:, cut:] = ~active_pert[:, cut:]
            reset_pert[:, cut:] = ~reset_pert[:, cut:]

            g_pert = torch.Generator(device="cpu").manual_seed(555)
            pert_out, pert_mask = build_causal_self_fed_context(
                ctx_pert,
                fake_pert,
                active_mask=active_pert,
                episode_reset=reset_pert,
                p_self=0.75,
                clean_prefix_len=clean_prefix_len,
                generator=g_pert,
                return_mask=True,
            )
            max_abs = float((pert_out[:, :cut] - base_out[:, :cut]).abs().max().item())
            assert max_abs == 0.0, f"future leakage at cut={cut}, cp={clean_prefix_len}: {max_abs}"
            assert torch.equal(pert_mask[:, :cut], base_mask[:, :cut])


@pytest.mark.parametrize("device", DEVICES)
def test_exact_zero_cross_episode_leakage_random_resets(device):
    gen = torch.Generator(device="cpu").manual_seed(88)
    batch_size, seq_len, dim = 5, 24, 6
    ctx = torch.randn((batch_size, seq_len, dim), generator=gen).to(device)
    fake_prev = torch.randn((batch_size, seq_len, dim), generator=gen).to(device)
    # Random resets + inactive boundaries across every batch lane.
    reset = (torch.rand((batch_size, seq_len), generator=gen) < 0.25).to(device)
    active = (torch.rand((batch_size, seq_len), generator=gen) > 0.15).to(device)
    # Guarantee at least one mid-sequence reset in every lane.
    reset[:, 8] = True
    reset[:, 16] = True

    for clean_prefix_len in (0, 2, 4):
        g_base = torch.Generator(device="cpu").manual_seed(909)
        base_out, base_mask = build_causal_self_fed_context(
            ctx,
            fake_prev,
            active_mask=active,
            episode_reset=reset,
            p_self=0.8,
            clean_prefix_len=clean_prefix_len,
            generator=g_base,
            return_mask=True,
        )

        is_boundary = reset | (~active)
        for b in range(batch_size):
            boundaries = torch.nonzero(is_boundary[b], as_tuple=False).squeeze(-1).tolist()
            for r in boundaries:
                # Boundary slot itself NEVER receives fake_prev from prior episode.
                assert not bool(base_mask[b, r].item())
                assert torch.equal(base_out[b, r], ctx[b, r])
                if r == 0:
                    continue

                # Perturb ENTIRE prior history [0:r] in lane b: ctx, fake_prev, active, reset.
                ctx_pert = ctx.clone()
                fake_pert = fake_prev.clone()
                active_pert = active.clone()
                reset_pert = reset.clone()
                ctx_pert[b, :r] = ctx_pert[b, :r] + 50.0
                fake_pert[b, :r] = fake_pert[b, :r] - 90.0
                active_pert[b, :r] = ~active_pert[b, :r]
                reset_pert[b, :r] = ~reset_pert[b, :r]

                g_pert = torch.Generator(device="cpu").manual_seed(909)
                pert_out, pert_mask = build_causal_self_fed_context(
                    ctx_pert,
                    fake_pert,
                    active_mask=active_pert,
                    episode_reset=reset_pert,
                    p_self=0.8,
                    clean_prefix_len=clean_prefix_len,
                    generator=g_pert,
                    return_mask=True,
                )
                max_abs = float((pert_out[b, r:] - base_out[b, r:]).abs().max().item())
                assert max_abs == 0.0, (
                    f"cross-episode leakage at lane={b}, reset={r}, cp={clean_prefix_len}: {max_abs}"
                )
                assert torch.equal(pert_mask[b, r:], base_mask[b, r:])


@pytest.mark.parametrize("device", DEVICES)
def test_clean_d_self_g_dual_critic_gradient_routing(device):
    torch.manual_seed(42)
    z_dim, ctx_dim, x_dim = 4, 6, 6
    batch_size, seq_len = 3, 8

    gen_net = _TinyZeroNormGenerator(z_dim, ctx_dim, x_dim).to(device)
    d_cond = _TinyZeroNormCondCritic(x_dim, ctx_dim).to(device)
    d_man = _TinyZeroNormManCritic(x_dim).to(device)
    loss_cond = GANLoss("relativistic")
    loss_man = GANLoss("relativistic")

    ctx_clean = torch.randn((batch_size, seq_len, ctx_dim), device=device)
    target = torch.randn((batch_size, seq_len, x_dim), device=device)
    z_d = torch.randn((batch_size, seq_len, z_dim), device=device)
    z_d_self = torch.randn((batch_size, seq_len, z_dim), device=device)
    z_g_clean = torch.randn((batch_size, seq_len, z_dim), device=device)
    z_g_self = torch.randn((batch_size, seq_len, z_dim), device=device)

    # Step 2 (no_grad): synthesize self-fed context from detached fk_clean.
    with torch.no_grad():
        fk_clean = gen_net(z_d, ctx_clean)
        ctx_self = build_causal_self_fed_context(
            ctx_clean,
            fk_clean,
            p_self=1.0,
        )
        fake_d_self = gen_net(z_d_self, ctx_self)

    # Step 3: Critic update — D_cond strictly on clean pairs, D_man on self-fed fakes.
    d_cond.zero_grad()
    d_man.zero_grad()
    gen_net.zero_grad()
    dc_real_clean = d_cond(target, ctx_clean)
    dc_fake_clean = d_cond(fk_clean.detach(), ctx_clean)
    dm_real = d_man(target)
    dm_fake_self = d_man(fake_d_self.detach())

    critic_out = compute_clean_d_self_g_critic_loss(
        dc_real_clean,
        dc_fake_clean,
        loss_cond.d_loss,
        d_man_real=dm_real,
        d_man_fake_self=dm_fake_self,
        man_d_loss_fn=loss_man.d_loss,
        man_weight=0.7,
    )
    assert isinstance(critic_out, RolloutContractionLossOutput)
    assert critic_out.role == "critic"
    assert critic_out.cond_self_loss is None
    assert critic_out.man_loss is not None
    assert torch.allclose(
        critic_out.total_loss,
        critic_out.cond_loss + 0.7 * critic_out.man_loss,
        atol=1e-7,
    )
    critic_out.total_loss.backward()
    # Relativistic differences D(real) - D(fake) are invariant to final scalar bias,
    # so verify nonzero gradients on fc1.weight, fc1.bias, fc2.weight (and zero on fc2.bias).
    for critic in (d_cond, d_man):
        assert critic.fc1.weight.grad is not None and critic.fc1.weight.grad.abs().sum() > 0
        assert critic.fc1.bias.grad is not None and critic.fc1.bias.grad.abs().sum() > 0
        assert critic.fc2.weight.grad is not None and critic.fc2.weight.grad.abs().sum() > 0
        assert critic.fc2.bias.grad is not None
        assert float(critic.fc2.bias.grad.abs().max().item()) < 1e-6
    assert all(p.grad is None for p in gen_net.parameters())

    # Verify D_cond critic loss is strictly isolated from ctx_self / fake_d_self:
    # perturbing fake_d_self does NOT affect critic_out.cond_loss at all.
    dm_fake_self_pert = d_man(fake_d_self.detach() + 5.0)
    critic_out_pert = compute_clean_d_self_g_critic_loss(
        d_cond(target, ctx_clean),
        d_cond(fk_clean.detach(), ctx_clean),
        loss_cond.d_loss,
        d_man_real=d_man(target),
        d_man_fake_self=dm_fake_self_pert,
        man_d_loss_fn=loss_man.d_loss,
        man_weight=0.7,
    )
    assert torch.equal(critic_out_pert.cond_loss, critic_out.cond_loss)
    assert not torch.equal(critic_out_pert.man_loss, critic_out.man_loss)

    # Step 4: Generator update — verify BOTH D_cond AND D_man provide nonzero contraction grads
    # to fake_g_self, and real clean scores are strictly detached.
    fake_g_clean = gen_net(z_g_clean, ctx_clean).detach().requires_grad_(True)
    fake_g_self = gen_net(z_g_self, ctx_self).detach().requires_grad_(True)

    # Pass requires_grad=True real scores to prove internal .detach() blocks all real-score grad.
    dc_real_for_g = d_cond(target, ctx_clean).detach().requires_grad_(True)
    dm_real_for_g = d_man(target).detach().requires_grad_(True)

    # 4a. Conditional-only contribution on fake_g_self (no D_man).
    g_cond_only = compute_clean_d_self_g_generator_loss(
        dc_real_for_g,
        d_cond(fake_g_clean, ctx_clean),
        d_cond(fake_g_self, ctx_self),
        loss_cond.g_loss,
        self_g_weight=1.25,
    )
    grad_self_from_dcond = torch.autograd.grad(
        g_cond_only.total_loss, fake_g_self, retain_graph=False
    )[0]
    assert grad_self_from_dcond.abs().sum() > 0

    # 4b. Manifold-only contribution on fake_g_self (self_g_weight=0.0 isolates D_man on fake_g_self).
    g_man_only = compute_clean_d_self_g_generator_loss(
        dc_real_for_g,
        d_cond(fake_g_clean, ctx_clean),
        d_cond(fake_g_self, ctx_self),
        loss_cond.g_loss,
        d_man_real=dm_real_for_g,
        d_man_fake_self=d_man(fake_g_self),
        man_g_loss_fn=loss_man.g_loss,
        self_g_weight=0.0,
        man_weight=0.8,
    )
    grad_self_from_dman = torch.autograd.grad(
        g_man_only.total_loss, fake_g_self, retain_graph=False
    )[0]
    assert grad_self_from_dman.abs().sum() > 0

    # 4c. Full clean_d_self_g: exact sum of D_cond + D_man grads on fake_g_self, detached real anchors.
    fake_g_clean_full = fake_g_clean.detach().requires_grad_(True)
    fake_g_self_full = fake_g_self.detach().requires_grad_(True)
    dc_real_live = d_cond(target, ctx_clean).detach().requires_grad_(True)
    dm_real_live = d_man(target).detach().requires_grad_(True)

    gen_out = compute_clean_d_self_g_generator_loss(
        dc_real_live,
        d_cond(fake_g_clean_full, ctx_clean),
        d_cond(fake_g_self_full, ctx_self),
        loss_cond.g_loss,
        d_man_real=dm_real_live,
        d_man_fake_self=d_man(fake_g_self_full),
        man_g_loss_fn=loss_man.g_loss,
        self_g_weight=1.25,
        man_weight=0.8,
    )
    assert gen_out.role == "generator"
    assert gen_out.cond_clean_loss is not None
    assert gen_out.cond_self_loss is not None
    assert gen_out.man_loss is not None
    assert torch.allclose(
        gen_out.cond_loss,
        0.5 * gen_out.cond_clean_loss + 0.5 * 1.25 * gen_out.cond_self_loss,
        atol=1e-7,
    )
    assert torch.allclose(
        gen_out.total_loss,
        gen_out.cond_loss + 0.8 * gen_out.man_loss,
        atol=1e-7,
    )

    gen_out.total_loss.backward()
    assert dc_real_live.grad is None, "d_cond_real_clean must be strictly detached"
    assert dm_real_live.grad is None, "d_man_real must be strictly detached"
    assert fake_g_clean_full.grad is not None and fake_g_clean_full.grad.abs().sum() > 0
    assert fake_g_self_full.grad is not None and fake_g_self_full.grad.abs().sum() > 0
    # Verify exact additive dual-critic contraction gradient on fake_g_self.
    assert torch.allclose(
        fake_g_self_full.grad,
        grad_self_from_dcond + grad_self_from_dman,
        atol=1e-6,
    )

    # 4d. End-to-end generator parameter gradient check under clean_d_self_g.
    gen_net.zero_grad()
    live_g_clean = gen_net(z_g_clean, ctx_clean)
    live_g_self = gen_net(z_g_self, ctx_self)
    end_to_end_g = compute_clean_d_self_g_generator_loss(
        d_cond(target, ctx_clean),
        d_cond(live_g_clean, ctx_clean),
        d_cond(live_g_self, ctx_self),
        loss_cond.g_loss,
        d_man_real=d_man(target),
        d_man_fake_self=d_man(live_g_self),
        man_g_loss_fn=loss_man.g_loss,
        self_g_weight=1.0,
        man_weight=1.0,
    )
    end_to_end_g.total_loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in gen_net.parameters())

    # Also test compute_clean_d_self_g_losses bundle and error guards.
    bundle = compute_clean_d_self_g_losses(
        d_cond_real_clean=dc_real_clean.detach(),
        d_cond_fake_clean=dc_fake_clean.detach(),
        d_cond_fake_self=d_cond(fake_g_self.detach(), ctx_self),
        cond_d_loss_fn=loss_cond.d_loss,
        cond_g_loss_fn=loss_cond.g_loss,
        d_man_real=dm_real.detach(),
        d_man_fake_self=dm_fake_self.detach(),
        man_d_loss_fn=loss_man.d_loss,
        man_g_loss_fn=loss_man.g_loss,
        schedule=RolloutContractionSchedule(self_g_weight=1.5),
        man_weight=0.5,
    )
    assert isinstance(bundle, CleanDSelfGLossBundle)
    critic_b, gen_b = bundle
    assert critic_b.role == "critic" and gen_b.role == "generator"
    assert torch.isfinite(critic_b.total_loss) and torch.isfinite(gen_b.total_loss)

    with pytest.raises(ValueError, match="clean_d_self_g"):
        compute_clean_d_self_g_losses(
            d_cond_real_clean=dc_real_clean.detach(),
            d_cond_fake_clean=dc_fake_clean.detach(),
            d_cond_fake_self=dc_fake_clean.detach(),
            cond_d_loss_fn=loss_cond.d_loss,
            cond_g_loss_fn=loss_cond.g_loss,
            schedule=RolloutContractionSchedule(mode="off"),
        )
    with pytest.raises(ValueError, match="all be provided or all be None"):
        compute_clean_d_self_g_critic_loss(
            dc_real_clean.detach(),
            dc_fake_clean.detach(),
            loss_cond.d_loss,
            d_man_real=dm_real.detach(),
        )
    with pytest.raises(ValueError, match="all be provided or all be None"):
        compute_clean_d_self_g_generator_loss(
            dc_real_clean.detach(),
            dc_fake_clean.detach(),
            dc_fake_clean.detach(),
            loss_cond.g_loss,
            d_man_fake_self=dm_fake_self.detach(),
        )


@pytest.mark.parametrize("device", DEVICES)
def test_fp64_fwad_vs_revad_parity_under_1e10(device):
    gen = torch.Generator(device="cpu").manual_seed(2027)
    loss_cond = GANLoss("relativistic")
    loss_man = GANLoss("relativistic")

    def _randn(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float64).to(device)

    # 1. compute_clean_d_self_g_critic_loss fp64 fwAD vs revAD (with and without D_man).
    for use_man in (False, True):
        dr_c = _randn((6, 8))
        df_c = _randn((6, 8))
        dr_m = _randn((6, 8))
        df_m = _randn((6, 8))
        t_dr_c = _randn((6, 8))
        t_df_c = _randn((6, 8))
        t_dr_m = _randn((6, 8))
        t_df_m = _randn((6, 8))

        with fwAD.dual_level():
            dual_dr_c = fwAD.make_dual(dr_c, t_dr_c)
            dual_df_c = fwAD.make_dual(df_c, t_df_c)
            if use_man:
                dual_dr_m = fwAD.make_dual(dr_m, t_dr_m)
                dual_df_m = fwAD.make_dual(df_m, t_df_m)
                out_dual = compute_clean_d_self_g_critic_loss(
                    dual_dr_c,
                    dual_df_c,
                    loss_cond.d_loss,
                    d_man_real=dual_dr_m,
                    d_man_fake_self=dual_df_m,
                    man_d_loss_fn=loss_man.d_loss,
                    man_weight=0.85,
                )
            else:
                out_dual = compute_clean_d_self_g_critic_loss(
                    dual_dr_c, dual_df_c, loss_cond.d_loss
                )
            primal_fw, jvp_fw = fwAD.unpack_dual(out_dual.total_loss)

        dr_c_r = dr_c.clone().requires_grad_(True)
        df_c_r = df_c.clone().requires_grad_(True)
        if use_man:
            dr_m_r = dr_m.clone().requires_grad_(True)
            df_m_r = df_m.clone().requires_grad_(True)
            out_rev = compute_clean_d_self_g_critic_loss(
                dr_c_r,
                df_c_r,
                loss_cond.d_loss,
                d_man_real=dr_m_r,
                d_man_fake_self=df_m_r,
                man_d_loss_fn=loss_man.d_loss,
                man_weight=0.85,
            )
            grads = torch.autograd.grad(out_rev.total_loss, (dr_c_r, df_c_r, dr_m_r, df_m_r))
            jvp_rev = (
                (grads[0] * t_dr_c).sum()
                + (grads[1] * t_df_c).sum()
                + (grads[2] * t_dr_m).sum()
                + (grads[3] * t_df_m).sum()
            )
        else:
            out_rev = compute_clean_d_self_g_critic_loss(dr_c_r, df_c_r, loss_cond.d_loss)
            grads = torch.autograd.grad(out_rev.total_loss, (dr_c_r, df_c_r))
            jvp_rev = (grads[0] * t_dr_c).sum() + (grads[1] * t_df_c).sum()

        assert jvp_fw is not None
        assert float((primal_fw - out_rev.total_loss).abs().max().item()) < 1e-13
        assert float((jvp_fw - jvp_rev).abs().max().item()) < 1e-10

    # 2. compute_clean_d_self_g_generator_loss fp64 fwAD vs revAD (including nonzero tangents
    #    on real scores to prove .detach() zeroes real-score fwAD tangents identically to revAD).
    for use_man in (False, True):
        dr_c = _randn((6, 8))
        df_c = _randn((6, 8))
        df_s = _randn((6, 8))
        dr_m = _randn((6, 8))
        df_m = _randn((6, 8))
        t_dr_c = _randn((6, 8))
        t_df_c = _randn((6, 8))
        t_df_s = _randn((6, 8))
        t_dr_m = _randn((6, 8))
        t_df_m = _randn((6, 8))

        with fwAD.dual_level():
            dual_dr_c = fwAD.make_dual(dr_c, t_dr_c)
            dual_df_c = fwAD.make_dual(df_c, t_df_c)
            dual_df_s = fwAD.make_dual(df_s, t_df_s)
            if use_man:
                dual_dr_m = fwAD.make_dual(dr_m, t_dr_m)
                dual_df_m = fwAD.make_dual(df_m, t_df_m)
                out_dual = compute_clean_d_self_g_generator_loss(
                    dual_dr_c,
                    dual_df_c,
                    dual_df_s,
                    loss_cond.g_loss,
                    d_man_real=dual_dr_m,
                    d_man_fake_self=dual_df_m,
                    man_g_loss_fn=loss_man.g_loss,
                    self_g_weight=1.3,
                    man_weight=0.9,
                )
            else:
                out_dual = compute_clean_d_self_g_generator_loss(
                    dual_dr_c,
                    dual_df_c,
                    dual_df_s,
                    loss_cond.g_loss,
                    self_g_weight=1.3,
                )
            primal_fw, jvp_fw = fwAD.unpack_dual(out_dual.total_loss)

        dr_c_r = dr_c.clone().requires_grad_(True)
        df_c_r = df_c.clone().requires_grad_(True)
        df_s_r = df_s.clone().requires_grad_(True)
        if use_man:
            dr_m_r = dr_m.clone().requires_grad_(True)
            df_m_r = df_m.clone().requires_grad_(True)
            out_rev = compute_clean_d_self_g_generator_loss(
                dr_c_r,
                df_c_r,
                df_s_r,
                loss_cond.g_loss,
                d_man_real=dr_m_r,
                d_man_fake_self=df_m_r,
                man_g_loss_fn=loss_man.g_loss,
                self_g_weight=1.3,
                man_weight=0.9,
            )
            grads = torch.autograd.grad(
                out_rev.total_loss,
                (dr_c_r, df_c_r, df_s_r, dr_m_r, df_m_r),
                allow_unused=True,
            )
            assert grads[0] is None and grads[3] is None
            jvp_rev = (
                (grads[1] * t_df_c).sum()
                + (grads[2] * t_df_s).sum()
                + (grads[4] * t_df_m).sum()
            )
        else:
            out_rev = compute_clean_d_self_g_generator_loss(
                dr_c_r, df_c_r, df_s_r, loss_cond.g_loss, self_g_weight=1.3
            )
            grads = torch.autograd.grad(
                out_rev.total_loss, (dr_c_r, df_c_r, df_s_r), allow_unused=True
            )
            assert grads[0] is None
            jvp_rev = (grads[1] * t_df_c).sum() + (grads[2] * t_df_s).sum()

        assert jvp_fw is not None
        assert float((primal_fw - out_rev.total_loss).abs().max().item()) < 1e-13
        assert float((jvp_fw - jvp_rev).abs().max().item()) < 1e-10

    # 3. build_causal_self_fed_context fp64 fwAD vs revAD (fake_prev tangent strictly detached).
    ctx64 = _randn((3, 10, 5))
    fake64 = _randn((3, 10, 5))
    t_ctx64 = _randn((3, 10, 5))
    t_fake64 = _randn((3, 10, 5))
    probe = _randn((3, 10, 5))
    reset = torch.zeros((3, 10), device=device, dtype=torch.bool)
    reset[:, 5] = True

    with fwAD.dual_level():
        g_fw = torch.Generator(device="cpu").manual_seed(321)
        dual_ctx = fwAD.make_dual(ctx64, t_ctx64)
        dual_fake = fwAD.make_dual(fake64, t_fake64)
        dual_out = build_causal_self_fed_context(
            dual_ctx,
            dual_fake,
            episode_reset=reset,
            p_self=0.7,
            clean_prefix_len=2,
            generator=g_fw,
        )
        scalar_dual = (dual_out * probe).sum()
        _, ctx_jvp_fw = fwAD.unpack_dual(scalar_dual)

    ctx64_r = ctx64.clone().requires_grad_(True)
    fake64_r = fake64.clone().requires_grad_(True)
    g_rev = torch.Generator(device="cpu").manual_seed(321)
    out_rev = build_causal_self_fed_context(
        ctx64_r,
        fake64_r,
        episode_reset=reset,
        p_self=0.7,
        clean_prefix_len=2,
        generator=g_rev,
    )
    g_ctx, g_fake = torch.autograd.grad((out_rev * probe).sum(), (ctx64_r, fake64_r), allow_unused=True)
    assert g_fake is None
    assert g_ctx is not None and ctx_jvp_fw is not None
    ctx_jvp_rev = (g_ctx * t_ctx64).sum()
    assert float((ctx_jvp_fw - ctx_jvp_rev).abs().max().item()) < 1e-10

    # 4. compute_clean_d_self_g_losses bundle fp64 fwAD vs revAD parity.
    b_dr_c = _randn((4, 6))
    b_df_c = _randn((4, 6))
    b_df_s = _randn((4, 6))
    b_dr_m = _randn((4, 6))
    b_df_m = _randn((4, 6))
    tb_dr_c = _randn((4, 6))
    tb_df_c = _randn((4, 6))
    tb_df_s = _randn((4, 6))
    tb_dr_m = _randn((4, 6))
    tb_df_m = _randn((4, 6))

    with fwAD.dual_level():
        bundle_dual = compute_clean_d_self_g_losses(
            d_cond_real_clean=fwAD.make_dual(b_dr_c, tb_dr_c),
            d_cond_fake_clean=fwAD.make_dual(b_df_c, tb_df_c),
            d_cond_fake_self=fwAD.make_dual(b_df_s, tb_df_s),
            cond_d_loss_fn=loss_cond.d_loss,
            cond_g_loss_fn=loss_cond.g_loss,
            d_man_real=fwAD.make_dual(b_dr_m, tb_dr_m),
            d_man_fake_self=fwAD.make_dual(b_df_m, tb_df_m),
            man_d_loss_fn=loss_man.d_loss,
            man_g_loss_fn=loss_man.g_loss,
            self_g_weight=1.15,
            man_weight=0.75,
        )
        _, jvp_d_fw = fwAD.unpack_dual(bundle_dual.critic.total_loss)
        _, jvp_g_fw = fwAD.unpack_dual(bundle_dual.generator.total_loss)

    r_dr_c = b_dr_c.clone().requires_grad_(True)
    r_df_c = b_df_c.clone().requires_grad_(True)
    r_df_s = b_df_s.clone().requires_grad_(True)
    r_dr_m = b_dr_m.clone().requires_grad_(True)
    r_df_m = b_df_m.clone().requires_grad_(True)
    bundle_rev = compute_clean_d_self_g_losses(
        d_cond_real_clean=r_dr_c,
        d_cond_fake_clean=r_df_c,
        d_cond_fake_self=r_df_s,
        cond_d_loss_fn=loss_cond.d_loss,
        cond_g_loss_fn=loss_cond.g_loss,
        d_man_real=r_dr_m,
        d_man_fake_self=r_df_m,
        man_d_loss_fn=loss_man.d_loss,
        man_g_loss_fn=loss_man.g_loss,
        self_g_weight=1.15,
        man_weight=0.75,
    )
    gd = torch.autograd.grad(
        bundle_rev.critic.total_loss, (r_dr_c, r_df_c, r_dr_m, r_df_m), retain_graph=True
    )
    jvp_d_rev = (
        (gd[0] * tb_dr_c).sum()
        + (gd[1] * tb_df_c).sum()
        + (gd[2] * tb_dr_m).sum()
        + (gd[3] * tb_df_m).sum()
    )
    gg = torch.autograd.grad(
        bundle_rev.generator.total_loss,
        (r_dr_c, r_df_c, r_df_s, r_dr_m, r_df_m),
        allow_unused=True,
    )
    assert gg[0] is None and gg[3] is None
    jvp_g_rev = (
        (gg[1] * tb_df_c).sum()
        + (gg[2] * tb_df_s).sum()
        + (gg[4] * tb_df_m).sum()
    )
    assert jvp_d_fw is not None and jvp_g_fw is not None
    assert float((jvp_d_fw - jvp_d_rev).abs().max().item()) < 1e-10
    assert float((jvp_g_fw - jvp_g_rev).abs().max().item()) < 1e-10


@pytest.mark.parametrize("device", DEVICES)
def test_reproducibility_and_empirical_self_feed_rate(device):
    batch_size, seq_len, dim = 64, 32, 3
    ctx = torch.zeros((batch_size, seq_len, dim), device=device)
    fake = torch.ones((batch_size, seq_len, dim), device=device)

    g1 = torch.Generator(device="cpu").manual_seed(777)
    out1, mask1 = build_causal_self_fed_context(ctx, fake, p_self=0.5, generator=g1, return_mask=True)
    g2 = torch.Generator(device="cpu").manual_seed(777)
    out2, mask2 = build_causal_self_fed_context(ctx, fake, p_self=0.5, generator=g2, return_mask=True)
    assert torch.equal(out1, out2)
    assert torch.equal(mask1, mask2)

    # Empirical rate across eligible slots (t >= 1) should be close to 0.5.
    emp_rate = float(mask1[:, 1:].float().mean().item())
    assert 0.42 < emp_rate < 0.58, f"unexpected empirical self-feed rate: {emp_rate}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64, torch.bfloat16))
def test_dtypes_and_single_stream_batch_size_one(device, dtype):
    ctx = torch.randn((1, 8, 4), device=device, dtype=dtype)
    fake = torch.randn((1, 8, 4), device=device, dtype=dtype)
    reset = torch.tensor([[False, False, False, True, False, False, False, False]], device=device)
    out, mask = build_causal_self_fed_context(
        ctx, fake, episode_reset=reset, p_self=1.0, clean_prefix_len=2, return_mask=True
    )
    assert out.dtype == dtype and out.device == ctx.device and out.shape == (1, 8, 4)
    # pos_in_ep = [1, 2, 3, 0, 1, 2, 3, 4] -> eligible (t>=1, ~reset, pos>=2) = [F, T, T, F, F, T, T, T]
    expected_mask = torch.tensor([[False, True, True, False, False, True, True, True]], device=device)
    assert torch.equal(mask, expected_mask)
    assert torch.equal(out[~mask], ctx[~mask])
    assert torch.equal(out[0, 1], fake[0, 0])
    assert torch.equal(out[0, 5], fake[0, 4])


@pytest.mark.parametrize("device", DEVICES)
def test_causal_self_feed_contraction_module_behavior(device):
    sched = RolloutContractionSchedule(
        warmup_steps=10, ramp_steps=10, max_p_self=1.0, period=6, phases=(2, 4), clean_prefix_len=2
    )
    mod = CausalSelfFeedContraction(sched).to(device)
    assert mod._fwad_path_is_attn_free is True
    assert _critic_needs_fwad_attn_mode(mod) is False
    assert list(mod.parameters()) == []
    assert list(mod.buffers()) == []

    ctx = torch.randn((2, 8, 4), device=device)
    fake = torch.randn((2, 8, 4), device=device)

    # In train mode on an active phase (14 % 6 == 2, >= warmup 10), mixing activates.
    mod.train()
    out_active, mask_active = mod(ctx, fake, step=14, return_mask=True)
    assert mask_active.any()
    assert not torch.equal(out_active, ctx)

    # Inactive phase (15 % 6 == 3) or pre-warmup step returns ctx unchanged.
    out_skip, mask_skip = mod(ctx, fake, step=15, return_mask=True)
    assert out_skip is ctx and not mask_skip.any()
    out_warm, mask_warm = mod(ctx, fake, step=5, return_mask=True)
    assert out_warm is ctx and not mask_warm.any()

    # Eval mode disables chunk-level self-feed mixing.
    mod.eval()
    out_eval, mask_eval = mod(ctx, fake, step=14, return_mask=True)
    assert out_eval is ctx and not mask_eval.any()

    # mode="off" disables mixing and rejects clean_d_self_g loss calls.
    mod_off = CausalSelfFeedContraction(RolloutContractionSchedule(mode="off")).to(device)
    mod_off.train()
    out_off, mask_off = mod_off(ctx, fake, p_self=1.0, return_mask=True)
    assert out_off is ctx and not mask_off.any()
    loss_fn = GANLoss("relativistic")
    scores = torch.randn((4,), device=device)
    with pytest.raises(ValueError, match="clean_d_self_g"):
        mod_off.critic_loss(scores, scores, loss_fn.d_loss)
    with pytest.raises(ValueError, match="clean_d_self_g"):
        mod_off.generator_loss(scores, scores, scores, loss_fn.g_loss)

    # Active module delegates critic_loss and generator_loss cleanly.
    c_out = mod.critic_loss(scores, scores, loss_fn.d_loss)
    g_out = mod.generator_loss(scores, scores, scores, loss_fn.g_loss)
    assert c_out.role == "critic" and g_out.role == "generator"


def test_static_ast_and_runtime_zero_norm_zero_softmax_zero_aux_loss_audit():
    module_path = Path(rc.__file__).resolve()
    source = module_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(module_path))

    forbidden_identifiers = {
        # Normalization modules / functional norms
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
        # Softmax / output squashing
        "Softmax",
        "LogSoftmax",
        "Softmax2d",
        "softmax",
        "log_softmax",
        "Tanh",
        "Sigmoid",
        # Auxiliary non-adversarial losses
        "CrossEntropyLoss",
        "KLDivLoss",
        "MSELoss",
        "L1Loss",
        "SmoothL1Loss",
        "BCELoss",
        "BCEWithLogitsLoss",
        "NLLLoss",
        "HuberLoss",
        "cross_entropy",
        "kl_div",
        "mse_loss",
        "l1_loss",
        "smooth_l1_loss",
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
        "nll_loss",
        "huber_loss",
    }

    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in forbidden_identifiers:
            found.append(f"Name:{node.id}@L{node.lineno}")
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_identifiers:
            found.append(f"Attr:{node.attr}@L{node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in forbidden_identifiers:
                    found.append(f"Import:{alias.name}@L{node.lineno}")

    assert found == [], f"Forbidden norm/softmax/aux-loss AST references found: {found}"

    # Runtime module audit on CausalSelfFeedContraction.
    mod = CausalSelfFeedContraction()
    norm_and_softmax_types = (
        nn.LayerNorm,
        nn.GroupNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        nn.LocalResponseNorm,
        nn.Softmax,
        nn.LogSoftmax,
        nn.Tanh,
        nn.Sigmoid,
    )
    if hasattr(nn, "RMSNorm"):
        norm_and_softmax_types = (*norm_and_softmax_types, nn.RMSNorm)

    for sub in mod.modules():
        assert not isinstance(sub, norm_and_softmax_types)
    assert list(mod.parameters()) == []
    assert list(mod.buffers()) == []
    assert mod._fwad_path_is_attn_free is True
    assert _critic_needs_fwad_attn_mode(mod) is False
