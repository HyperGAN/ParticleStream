"""Tests for Primitive 3: dual-anchor fine-zoom shells, oscillation damping, collapse guard, and epistemic shrinkage."""
from __future__ import annotations

import ast
import io
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD

from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode

import particlestream.surrogate_proposals as sp
from particlestream.surrogate_proposals import (
    BestAnchorState,
    CrossTargetOscillationDamper,
    DualAnchorShellConfig,
    DualAnchorShellScheduler,
    ProposalBatch,
    ReplayDensityTrustShrinker,
    SearchAnchorState,
    ShellSchedule,
    compute_epistemic_shrinkage,
    compute_stagnation_radius_scale,
    count_cross_target_flips,
    num_fine_shells,
    shell_multipliers,
)
from particlestream.surrogate_trust_region import (
    default_trust_region_l2,
    project_trust_region_eval,
)

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

FORBIDDEN_MODULE_TYPES = (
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
    nn.SiLU,
) + ((nn.RMSNorm,) if hasattr(nn, "RMSNorm") else ())

FORBIDDEN_AST_SYMBOLS = frozenset({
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
    "Softmax",
    "LogSoftmax",
    "softmax",
    "log_softmax",
    "layer_norm",
    "rms_norm",
    "batch_norm",
    "group_norm",
    "instance_norm",
    "normalize",
    "SiLU",
    "silu",
    "eigh",
    "svd",
    "cross_entropy",
    "nll_loss",
    "kl_div",
    "mse_loss",
    "l1_loss",
    "smooth_l1_loss",
    "huber_loss",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "CrossEntropyLoss",
    "NLLLoss",
    "KLDivLoss",
    "MSELoss",
    "L1Loss",
    "SmoothL1Loss",
    "HuberLoss",
    "BCELoss",
    "BCEWithLogitsLoss",
})


def test_static_ast_and_runtime_pure_zero_norm_invariants():
    src_path = ROOT / "particlestream" / "surrogate_proposals.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in FORBIDDEN_AST_SYMBOLS, f"Forbidden AST symbol {node.id!r}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in FORBIDDEN_AST_SYMBOLS, f"Forbidden AST attr {node.attr!r}"
            if node.attr in ("Sigmoid", "Tanh", "SiLU"):
                assert not (isinstance(node.value, ast.Name) and node.value.id == "nn"), (
                    f"Forbidden nn.{node.attr} module"
                )

    shrinker = ReplayDensityTrustShrinker(tunable_mask=torch.tensor([True, False, True, True]))
    assert getattr(shrinker, "_fwad_path_is_attn_free", False) is True
    assert _critic_needs_fwad_attn_mode(shrinker) is False
    assert sum(p.numel() for p in shrinker.parameters()) == 0
    for sub in shrinker.modules():
        assert not isinstance(sub, FORBIDDEN_MODULE_TYPES)

    # All declared __all__ symbols exist on the module.
    for sym in sp.__all__:
        assert hasattr(sp, sym), f"{sym} missing from particlestream.surrogate_proposals"


def test_count_cross_target_flips_and_deadband_windowing():
    # Ping-pong 0.0 <-> 1.0 detection
    assert count_cross_target_flips([0.0, 1.0]) == 1
    assert count_cross_target_flips([0.0, 1.0, 0.0]) == 2
    assert count_cross_target_flips([0.0, 1.0, 0.0, 1.0, 0.0, 1.0]) == 5

    # Neutral deadband [0.35, 0.65] is ignored, including boundary values
    assert count_cross_target_flips([0.35, 0.50, 0.65, 0.40, 0.60]) == 0
    assert count_cross_target_flips([0.10, 0.50, 0.45, 0.90]) == 1
    assert count_cross_target_flips([0.10, 0.20, 0.30, 0.05]) == 0

    # Trailing window truncation allows recovery after calm rounds
    history = [0.0, 1.0, 0.0, 0.50, 0.48, 0.52, 0.51, 0.49, 0.50]
    assert count_cross_target_flips(history, window=6) == 0
    assert count_cross_target_flips(history, window=9) == 2

    # Tensor input and non-finite entries
    assert count_cross_target_flips(torch.tensor([0.0, float("nan"), 1.0, float("inf"), 0.0])) == 2
    assert count_cross_target_flips([]) == 0


def test_stagnation_radius_scale_damping_vs_calm_expansion():
    # Calm low-score stagnation expansion: 1.0 -> 1.35 -> 1.75 -> 1.90 -> 2.05 (capped)
    assert compute_stagnation_radius_scale(0, oscillation_flips=0, best_score=0.20) == pytest.approx(1.0)
    assert compute_stagnation_radius_scale(1, oscillation_flips=0, best_score=0.20) == pytest.approx(1.0)
    assert compute_stagnation_radius_scale(2, oscillation_flips=0, best_score=0.20) == pytest.approx(1.35)
    assert compute_stagnation_radius_scale(3, oscillation_flips=0, best_score=0.20) == pytest.approx(1.75)
    assert compute_stagnation_radius_scale(4, oscillation_flips=0, best_score=0.20) == pytest.approx(1.90)
    assert compute_stagnation_radius_scale(5, oscillation_flips=0, best_score=0.20) == pytest.approx(2.05)
    assert compute_stagnation_radius_scale(9, oscillation_flips=0, best_score=0.20) == pytest.approx(2.05)
    assert compute_stagnation_radius_scale(0, oscillation_flips=0, best_score=float("-inf")) == pytest.approx(1.0)

    # Oscillation flip damping strictly in [0.65, 0.85]
    assert compute_stagnation_radius_scale(0, oscillation_flips=1, best_score=0.20) == pytest.approx(0.80)
    assert compute_stagnation_radius_scale(1, oscillation_flips=1, best_score=0.20) == pytest.approx(0.80)
    assert compute_stagnation_radius_scale(2, oscillation_flips=1, best_score=0.20) == pytest.approx(0.72)
    assert compute_stagnation_radius_scale(5, oscillation_flips=1, best_score=0.20) == pytest.approx(0.72)
    assert compute_stagnation_radius_scale(0, oscillation_flips=2, best_score=0.20) == pytest.approx(0.65)
    assert compute_stagnation_radius_scale(4, oscillation_flips=3, best_score=0.20) == pytest.approx(0.65)

    # High-elite damping strictly in [0.65, 0.85]
    assert compute_stagnation_radius_scale(0, oscillation_flips=0, best_score=0.65) == pytest.approx(0.85)
    assert compute_stagnation_radius_scale(1, oscillation_flips=0, best_score=0.80) == pytest.approx(0.85)
    assert compute_stagnation_radius_scale(2, oscillation_flips=0, best_score=0.80) == pytest.approx(0.75)
    assert compute_stagnation_radius_scale(3, oscillation_flips=0, best_score=0.80) == pytest.approx(0.65)
    assert compute_stagnation_radius_scale(6, oscillation_flips=0, best_score=0.80) == pytest.approx(0.65)

    # Combined oscillation + high-elite takes min(active_scales)
    assert compute_stagnation_radius_scale(0, oscillation_flips=1, best_score=0.80) == pytest.approx(0.80)
    assert compute_stagnation_radius_scale(2, oscillation_flips=1, best_score=0.80) == pytest.approx(0.72)
    assert compute_stagnation_radius_scale(3, oscillation_flips=1, best_score=0.80) == pytest.approx(0.65)


def test_cross_target_oscillation_damper_state_and_roundtrip():
    damper = CrossTargetOscillationDamper(target_signal=0.50, deadband=0.15, window=6, high_elite_score=0.65)
    assert damper.oscillation_flips == 0
    assert damper.radius_scale() == pytest.approx(1.0)

    # Calm stagnation expansion
    assert damper.observe(0.10, 0.20, improved=True) == pytest.approx(1.0)
    assert damper.observe(0.12, 0.18, improved=False) == pytest.approx(1.0)
    assert damper.observe(0.15, 0.19, improved=False) == pytest.approx(1.35)
    assert damper.observe(0.18, 0.17, improved=False) == pytest.approx(1.75)

    # Flip across target immediately damps radius instead of expanding
    scale = damper.observe(0.95, 0.16, improved=False)
    assert damper.oscillation_flips == 1
    assert scale == pytest.approx(0.72)

    # Second flip damps further to 0.65
    scale = damper.observe(0.05, 0.15, improved=False)
    assert damper.oscillation_flips == 2
    assert scale == pytest.approx(0.65)

    # Round-trip state_dict
    saved = damper.state_dict()
    restored = CrossTargetOscillationDamper()
    restored.load_state_dict(saved)
    assert restored.oscillation_flips == damper.oscillation_flips
    assert restored.stagnation_rounds == damper.stagnation_rounds
    assert restored.best_score == pytest.approx(damper.best_score)
    assert restored.recent_signals == damper.recent_signals
    assert restored.radius_scale() == pytest.approx(damper.radius_scale())


def test_fine_zoom_asymmetry_never_exceeds_base_step_linf():
    cfg = DualAnchorShellConfig(base_step_linf=0.16, cap_step_linf=0.30, cap_step_l2=3.1)
    sched_ctrl = DualAnchorShellScheduler(dim=32, config=cfg)

    # Drive 5 calm low-score stagnation rounds (no flips, best_score=0.20 < 0.65)
    base = torch.zeros(1, 32)
    sched_ctrl.observe_batch(base, [0.20], signals=[0.10])
    for _ in range(5):
        sched_ctrl.observe_batch(base + 0.01, [0.15], signals=[0.12])

    assert sched_ctrl.stagnation_rounds == 5
    assert sched_ctrl.oscillation_flips == 0
    schedule = sched_ctrl.compute_shell_schedule(4)
    assert schedule.stagnation_scale == pytest.approx(2.05)
    assert schedule.effective_linf == pytest.approx(0.30)  # min(0.30, 0.16 * 2.05)
    assert schedule.zoom_linf == pytest.approx(0.16)  # NEVER exceeds base_step_linf!
    assert schedule.zoom_l2 == pytest.approx(sched_ctrl.base_step_l2)

    for idx, is_fine in enumerate(schedule.is_fine_shell):
        if is_fine:
            assert float(schedule.ref_linf_bounds[idx].item()) <= cfg.base_step_linf + 1e-12
            assert float(schedule.shell_linf_bounds[idx].item()) < cfg.base_step_linf
        else:
            assert float(schedule.ref_linf_bounds[idx].item()) == pytest.approx(0.30)

    # Now induce cross-target flip -> fine zoom damps BELOW base_step_linf
    sched_ctrl.observe_batch(base - 0.01, [0.15], signals=[0.95])
    damped = sched_ctrl.compute_shell_schedule(4)
    assert damped.oscillation_flips == 1
    assert 0.65 <= damped.stagnation_scale <= 0.85
    assert damped.zoom_linf == pytest.approx(cfg.base_step_linf * damped.stagnation_scale)
    assert damped.zoom_linf < cfg.base_step_linf


def test_shell_multipliers_and_num_fine_shells_exact():
    assert num_fine_shells(1) == 0
    assert num_fine_shells(2) == 1
    assert num_fine_shells(3) == 1
    assert num_fine_shells(4) == 2
    assert num_fine_shells(6) == 2

    assert shell_multipliers(1) == pytest.approx((1.0,))
    assert shell_multipliers(2) == pytest.approx((0.30, 1.00))
    assert shell_multipliers(3) == pytest.approx((0.28, 0.85, 1.25))
    assert shell_multipliers(4) == pytest.approx((0.18, 0.42, 0.85, 1.25))
    assert shell_multipliers(5) == pytest.approx((0.18, 0.42, 0.85, 1.05, 1.25))
    assert shell_multipliers(6) == pytest.approx(
        (0.18, 0.42, 0.85, 0.85 + 0.40 / 3.0, 0.85 + 0.80 / 3.0, 1.25)
    )
    assert DualAnchorShellScheduler.shell_multipliers(4) == shell_multipliers(4)
    assert DualAnchorShellScheduler.num_fine_shells(4) == num_fine_shells(4)


def test_dual_anchor_pool_surgical_slot_baseline_pin_frozen_dims_and_rng():
    dim = 16
    mask = torch.tensor([True, False] * 8, dtype=torch.bool)
    cfg = DualAnchorShellConfig(candidates_per_shell=8, pin_round0_baseline=True)
    ctrl = DualAnchorShellScheduler(dim=dim, tunable_mask=mask, config=cfg)

    m = 4
    pool_n = ctrl.pool_size(m)
    assert pool_n == 32

    raw = torch.randn(pool_n, dim, generator=torch.Generator().manual_seed(7)) * 3.0

    # Round 0: pool build with two different generators -> slot 0 of shell 0 is BIT-EXACT identical!
    batch_a = ctrl.build_proposal_pool(raw, m, generator=torch.Generator().manual_seed(11))
    batch_b = ctrl.build_proposal_pool(raw, m, generator=torch.Generator().manual_seed(999))
    assert isinstance(batch_a, ProposalBatch)
    assert batch_a.candidates.shape == (pool_n, dim)
    assert float(batch_a.noise_scales[0].item()) == 0.0
    assert torch.equal(batch_a.candidates[0], batch_b.candidates[0])
    # Other slots differ across seeds
    assert not torch.allclose(batch_a.candidates[1:], batch_b.candidates[1:])

    # Exact RNG determinism with same seed even when global RNG state changes
    torch.manual_seed(123456)
    batch_a2 = ctrl.build_proposal_pool(raw, m, generator=torch.Generator().manual_seed(11))
    assert torch.equal(batch_a.candidates, batch_a2.candidates)

    # Verify per-shell noise scale endpoints for M=4
    ns = batch_a.noise_scales.reshape(m, 8)
    assert float(ns[0, 0]) == pytest.approx(0.0) and float(ns[0, -1]) == pytest.approx(0.90)
    assert float(ns[1, 0]) == pytest.approx(0.25) and float(ns[1, -1]) == pytest.approx(1.00)
    assert float(ns[2, 0]) == pytest.approx(0.45) and float(ns[2, -1]) == pytest.approx(1.15)
    assert float(ns[3, 0]) == pytest.approx(0.90) and float(ns[3, -1]) == pytest.approx(1.30)

    # Bit-exact 0.0 on all frozen dims and strict shell trust-region bounds
    assert torch.equal(batch_a.candidates[:, ~mask], torch.zeros((pool_n, 8)))
    deltas = batch_a.candidates - batch_a.anchors
    assert (deltas.abs().amax(dim=-1) <= batch_a.linf_bounds + 1e-6).all()
    assert (deltas.square().sum(dim=-1).sqrt() <= batch_a.l2_bounds + 1e-6).all()
    assert (batch_a.candidates.abs().amax(dim=-1) <= cfg.max_global_linf + 1e-6).all()

    # Round-0 baseline pin (M >= 2) pins proposal 0 to exact 0.0
    pred_scores = torch.linspace(0.1, 1.0, steps=pool_n)
    selected_r0, indices_r0 = ctrl.select_per_shell(batch_a, pred_scores)
    assert selected_r0.shape == (m, dim)
    assert indices_r0.shape == (m,)
    assert torch.equal(selected_r0[0], torch.zeros(dim))
    assert torch.equal(selected_r0[:, ~mask], torch.zeros((m, 8)))
    assert torch.equal(batch_a.shell_ids[indices_r0], torch.arange(m))

    # M == 1 does NOT pin proposal 0 even at round 0
    raw_m1 = torch.full((8, dim), 0.20)
    batch_m1 = ctrl.build_proposal_pool(raw_m1, 1, generator=torch.Generator().manual_seed(5))
    sel_m1, _ = ctrl.select_per_shell(batch_m1, torch.ones(8))
    assert sel_m1[0, mask].abs().sum() > 0.0

    # Observe distinct best_anchor (high score) and search_anchor (high utility) -> round_idx becomes 1
    theta_best = torch.full((dim,), 0.20)
    theta_search = torch.full((dim,), -0.30)
    ctrl.observe_batch(
        torch.stack([theta_best, theta_search], dim=0),
        scores=[0.80, 0.40],
        signals=[0.50, 0.48],
        utilities=[0.30, 0.90],
    )
    assert ctrl.round_idx == 1
    sched_r1 = ctrl.compute_shell_schedule(m)
    assert torch.allclose(sched_r1.anchors[:2], torch.where(mask, theta_best, 0.0).unsqueeze(0))
    assert torch.allclose(sched_r1.anchors[2:], torch.where(mask, theta_search, 0.0).unsqueeze(0))

    # Round >= 1 no longer pins candidate 0 to baseline zero
    batch_r1 = ctrl.build_proposal_pool(raw, m, schedule=sched_r1, generator=torch.Generator().manual_seed(13))
    sel_r1, _ = ctrl.select_per_shell(batch_r1, pred_scores)
    assert not torch.equal(sel_r1[0], torch.zeros(dim))
    assert torch.equal(sel_r1[:, ~mask], torch.zeros((m, 8)))


def test_select_per_shell_distance_and_uncertainty_penalties_and_nonfinite():
    dim = 8
    cfg = DualAnchorShellConfig(
        candidates_per_shell=4,
        distance_penalty=0.50,
        uncertainty_penalty=0.40,
        pin_round0_baseline=False,
        base_noise_std=0.0,
    )
    ctrl = DualAnchorShellScheduler(dim=dim, config=cfg)

    # Construct shell 0 with 4 candidates: slot 0 close to anchor, slot 1 further, slot 2 high unc, slot 3 NaN
    raw = torch.zeros(8, dim)
    raw[0] = 0.0
    raw[1] = 0.16
    raw[2] = 0.0
    raw[3] = 0.0
    raw[4:] = 0.05
    batch = ctrl.build_proposal_pool(raw, num_proposals=2)

    # Equal predicted scores, slot 0 wins over slot 1 because of distance_penalty,
    # and over slot 2 because of uncertainty_penalty, and over slot 3 because NaN is masked.
    scores = torch.tensor([0.50, 0.50, 0.55, float("nan"), 0.10, 0.90, 0.20, 0.30])
    epi_std = torch.tensor([0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0])
    _, idxs = ctrl.select_per_shell(batch, scores, epistemic_std=epi_std)
    assert int(idxs[0].item()) == 0
    assert int(idxs[1].item()) == 5


def test_collapse_guard_latching_and_anchor_replacement():
    dim = 10
    ctrl = DualAnchorShellScheduler(
        dim=dim,
        config=DualAnchorShellConfig(target_signal=0.50, in_band_tol=0.10, collapse_band_tol=0.25),
    )

    # Round 0: invalid in-band candidate MUST NOT latch has_in_band_elite;
    # valid collapsed candidate sets initial search_anchor (before latch).
    t_invalid = torch.full((dim,), 0.40)
    t_collapsed_0 = torch.full((dim,), -0.50)
    info0 = ctrl.observe_batch(
        torch.stack([t_invalid, t_collapsed_0], dim=0),
        scores=[0.99, 0.30],
        signals=[0.50, 0.02],
        utilities=[0.99, 0.90],
        valid_mask=[False, True],
    )
    assert info0["has_in_band_elite"] is False
    assert ctrl.has_in_band_elite is False
    assert ctrl.search_anchor is not None
    assert torch.allclose(ctrl.search_anchor.theta, t_collapsed_0)
    assert ctrl.search_anchor.utility == pytest.approx(0.90)

    # Round 1: an in-band candidate arrives (with LOWER utility 0.45 < 0.90) alongside
    # a collapsed candidate (utility 0.99). Collapse guard latches and IMMEDIATELY
    # replaces the previously collapsed search_anchor!
    t_inband = torch.full((dim,), 0.15)
    t_collapsed_1 = torch.full((dim,), 0.70)
    info1 = ctrl.observe_batch(
        torch.stack([t_inband, t_collapsed_1], dim=0),
        scores=[0.60, 0.25],
        signals=[0.52, 0.98],
        utilities=[0.45, 0.99],
    )
    assert info1["has_in_band_elite"] is True
    assert info1["replaced_collapsed_search"] is True
    assert ctrl.has_in_band_elite is True
    assert ctrl.search_anchor is not None
    assert torch.allclose(ctrl.search_anchor.theta, t_inband)
    assert ctrl.search_anchor.utility == pytest.approx(0.45)

    # Round 2: another collapsed candidate with huge utility is REJECTED from search_anchor.
    t_collapsed_2 = torch.full((dim,), -0.75)
    info2 = ctrl.observe_batch(
        t_collapsed_2.unsqueeze(0),
        scores=[0.10],
        signals=[0.05],
        utilities=[10.0],
    )
    assert info2["updated_search"] is False
    assert torch.allclose(ctrl.search_anchor.theta, t_inband)

    # Round 3: a non-collapsed candidate (|0.70 - 0.50| = 0.20 <= 0.25) with higher utility CAN update search_anchor.
    t_ok = torch.full((dim,), 0.22)
    info3 = ctrl.observe_batch(
        t_ok.unsqueeze(0),
        scores=[0.55],
        signals=[0.70],
        utilities=[0.80],
    )
    assert info3["updated_search"] is True
    assert torch.allclose(ctrl.search_anchor.theta, t_ok)


def test_scheduler_state_dict_full_checkpoint_roundtrip():
    dim = 12
    mask = torch.tensor([True, True, False, True] * 3, dtype=torch.bool)
    ctrl = DualAnchorShellScheduler(dim=dim, tunable_mask=mask)

    for r, (sig, sc, ut) in enumerate([(0.05, 0.30, 0.40), (0.95, 0.25, 0.50), (0.48, 0.72, 0.60)]):
        t = torch.full((1, dim), 0.1 * (r + 1))
        ctrl.observe_batch(t, [sc], signals=[sig], utilities=[ut])

    buf = io.BytesIO()
    torch.save(ctrl.state_dict(), buf)
    buf.seek(0)
    loaded_state = torch.load(buf, weights_only=False)

    restored = DualAnchorShellScheduler(dim=dim)
    restored.load_state_dict(loaded_state)

    assert restored.round_idx == ctrl.round_idx
    assert restored.stagnation_rounds == ctrl.stagnation_rounds
    assert restored.has_in_band_elite == ctrl.has_in_band_elite
    assert restored.recent_signals == ctrl.recent_signals
    assert torch.equal(restored.tunable_mask, ctrl.tunable_mask)
    assert torch.equal(restored.best_anchor.theta, ctrl.best_anchor.theta)
    assert restored.best_anchor.score == pytest.approx(ctrl.best_anchor.score)
    assert restored.search_anchor is not None and ctrl.search_anchor is not None
    assert torch.equal(restored.search_anchor.theta, ctrl.search_anchor.theta)
    assert restored.search_anchor.utility == pytest.approx(ctrl.search_anchor.utility)

    raw = torch.randn(32, dim, generator=torch.Generator().manual_seed(41))
    b1 = ctrl.build_proposal_pool(raw, 4, generator=torch.Generator().manual_seed(77))
    b2 = restored.build_proposal_pool(raw, 4, generator=torch.Generator().manual_seed(77))
    assert torch.equal(b1.candidates, b2.candidates)
    s1, i1 = ctrl.select_per_shell(b1, torch.arange(32, dtype=torch.float32))
    s2, i2 = restored.select_per_shell(b2, torch.arange(32, dtype=torch.float32))
    assert torch.equal(s1, s2)
    assert torch.equal(i1, i2)

    # High-D (931D: 559 tunable / 372 frozen) load_state_dict must sync default shrinker ref_radius
    # so compute_shell_schedule(..., replay_thetas=...) matches bit-for-bit even when restored from
    # a default-mask instance, while leaving user-supplied custom shrinkers untouched.
    dim_hi = 931
    mask_559 = torch.zeros(dim_hi, dtype=torch.bool)
    mask_559[:559] = True
    ctrl_hi = DualAnchorShellScheduler(dim=dim_hi, tunable_mask=mask_559)
    replay_hi = torch.randn((12, dim_hi), generator=torch.Generator().manual_seed(88)) * 0.25
    ctrl_hi.observe_batch(replay_hi[:2], scores=[0.70, 0.40], signals=[0.50, 0.45], utilities=[0.50, 0.85])

    restored_hi = DualAnchorShellScheduler(dim=dim_hi)
    assert restored_hi.shrinker.ref_radius != pytest.approx(ctrl_hi.shrinker.ref_radius)
    restored_hi.load_state_dict(ctrl_hi.state_dict())
    assert restored_hi.shrinker.ref_radius == pytest.approx(ctrl_hi.shrinker.ref_radius, rel=0.0, abs=1e-12)
    assert torch.equal(restored_hi.shrinker.tunable_mask, ctrl_hi.shrinker.tunable_mask)

    sched_orig = ctrl_hi.compute_shell_schedule(4, replay_thetas=replay_hi)
    sched_rest = restored_hi.compute_shell_schedule(4, replay_thetas=replay_hi)
    assert torch.equal(sched_orig.epistemic_scales, sched_rest.epistemic_scales)
    assert torch.equal(sched_orig.shell_linf_bounds, sched_rest.shell_linf_bounds)
    assert torch.equal(sched_orig.shell_l2_bounds, sched_rest.shell_l2_bounds)

    # User-supplied custom shrinker must remain untouched by load_state_dict.
    custom_shrinker = ReplayDensityTrustShrinker(ref_radius=3.25)
    restored_custom = DualAnchorShellScheduler(dim=dim_hi, shrinker=custom_shrinker)
    restored_custom.load_state_dict(ctrl_hi.state_dict())
    assert restored_custom.shrinker is custom_shrinker
    assert restored_custom.shrinker.ref_radius == pytest.approx(3.25)
    assert restored_custom.shrinker.tunable_mask is None


def test_replay_density_trust_shrinker_behavior_and_scheduler_integration():
    dim = 16
    mask = torch.tensor([True] * 12 + [False] * 4, dtype=torch.bool)
    shrinker = ReplayDensityTrustShrinker(
        tunable_mask=mask,
        ref_radius=0.5,
        k_neighbors=4,
        min_scale=0.35,
    )

    # Dense replay cluster around 0.0
    gen = torch.Generator().manual_seed(19)
    replay = torch.randn((24, dim), generator=gen) * 0.03
    replay[:4] = 0.0  # 4 exact copies at origin

    q_exact = torch.zeros(1, dim)
    q_near = torch.full((1, dim), 0.05)
    q_far = torch.full((1, dim), 2.5)
    queries = torch.cat([q_exact, q_near, q_far], dim=0)

    scales = shrinker(queries, replay)
    assert scales.shape == (3,)
    assert float(scales[0].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(scales[0].item()) > float(scales[1].item()) > float(scales[2].item())
    assert 0.35 < float(scales[2].item()) < 0.45

    # Large number of faraway replay points must NOT look dense
    far_replay = torch.full((256, dim), 5.0)
    far_scale = shrinker(q_exact, far_replay)
    assert float(far_scale.item()) < 0.40

    # Frozen dims have zero impact
    q_frozen_pert = q_exact.clone()
    q_frozen_pert[:, ~mask] = 100.0
    assert torch.allclose(shrinker(q_exact, replay), shrinker(q_frozen_pert, replay))

    # Epistemic std and positive optimism gap shrink smoothly; negative optimism gap does NOT shrink
    s_base = shrinker(q_exact, replay)
    s_unc = shrinker(q_exact, replay, epistemic_std=2.0)
    s_opt_pos = shrinker(q_exact, replay, optimism_gap=2.0)
    s_opt_neg = shrinker(q_exact, replay, optimism_gap=-2.0)
    assert float(s_unc.item()) < float(s_base.item())
    assert float(s_opt_pos.item()) < float(s_base.item())
    assert float(s_opt_neg.item()) == pytest.approx(float(s_base.item()), abs=1e-7)
    assert float(s_unc.item()) > 0.35

    # Scheduler integration: well-supported best_anchor vs sparse search_anchor
    ctrl = DualAnchorShellScheduler(dim=dim, tunable_mask=mask, shrinker=shrinker)
    ctrl.observe_batch(
        torch.stack([torch.zeros(dim), torch.full((dim,), 2.0)], dim=0),
        scores=[0.80, 0.30],
        signals=[0.50, 0.50],
        utilities=[0.40, 0.90],
    )
    sched_shrunk = ctrl.compute_shell_schedule(4, replay_thetas=replay)
    # Fine shells (0, 1) anchored at 0.0 keep scale ~1.0; outer shells (2, 3) anchored at 2.0 shrink strongly
    assert float(sched_shrunk.epistemic_scales[0].item()) > 0.95
    assert float(sched_shrunk.epistemic_scales[2].item()) < 0.45
    assert float(sched_shrunk.epistemic_scales[0].item()) > float(sched_shrunk.epistemic_scales[2].item())


@pytest.mark.parametrize("device", DEVICES)
def test_replay_density_trust_shrinker_fp64_fwad_exactness(device: str):
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(31)
    dim = 12
    mask = torch.tensor([True, True, False, True] * 3, device=dev, dtype=torch.bool)
    shrinker = ReplayDensityTrustShrinker(
        tunable_mask=mask,
        ref_radius=0.75,
        k_neighbors=4,
        density_weight=1.2,
        uncertainty_weight=0.8,
        optimism_weight=1.5,
        min_scale=0.35,
        eps=1e-8,
    ).to(device=dev)

    replay = torch.randn((10, dim), generator=gen, dtype=torch.float64).to(dev)
    query = torch.randn((5, dim), generator=gen, dtype=torch.float64).to(dev)
    # Force exact overlap on row 0 to test smooth sqrt(sq + eps) at sq == 0!
    query[0] = replay[0].clone()
    epi_std = torch.tensor([0.2, 0.0, 1.5, 0.4, 0.9], device=dev, dtype=torch.float64)
    opt_gap = torch.tensor([0.5, -0.3, 1.2, 0.0, 0.7], device=dev, dtype=torch.float64)
    weights = torch.randn((5,), generator=gen, dtype=torch.float64).to(dev)

    tq = torch.randn_like(query)
    tr = torch.randn_like(replay)
    ts = torch.randn_like(epi_std)
    to = torch.randn_like(opt_gap)

    def scalar_fn(q_in, r_in, s_in, o_in):
        out = shrinker(q_in, r_in, epistemic_std=s_in, optimism_gap=o_in)
        return (out * weights).sum()

    q_rev = query.detach().clone().requires_grad_(True)
    r_rev = replay.detach().clone().requires_grad_(True)
    s_rev = epi_std.detach().clone().requires_grad_(True)
    o_rev = opt_gap.detach().clone().requires_grad_(True)
    gq, gr, gs, go = torch.autograd.grad(scalar_fn(q_rev, r_rev, s_rev, o_rev), (q_rev, r_rev, s_rev, o_rev))
    jvp_rev = (gq * tq).sum() + (gr * tr).sum() + (gs * ts).sum() + (go * to).sum()

    # Frozen dims must have exact 0.0 gradient
    assert float(gq[:, ~mask].abs().max().item()) == 0.0

    with fwAD.dual_level():
        dq = fwAD.make_dual(query, tq)
        dr = fwAD.make_dual(replay, tr)
        ds = fwAD.make_dual(epi_std, ts)
        do = fwAD.make_dual(opt_gap, to)
        _, jvp_fw = fwAD.unpack_dual(scalar_fn(dq, dr, ds, do))

    assert jvp_fw is not None
    assert torch.isfinite(jvp_fw)
    assert float((jvp_fw - jvp_rev).abs().item()) < 1e-10

    # Also verify 1D [D] query and N < k_neighbors and empty replay
    q1 = query[1].detach().clone()
    tq1 = tq[1].detach().clone()
    q1_rev = q1.clone().requires_grad_(True)
    g1 = torch.autograd.grad(
        compute_epistemic_shrinkage(q1_rev, replay[:2], tunable_mask=mask, k_neighbors=4),
        (q1_rev,),
    )[0]
    with fwAD.dual_level():
        _, j1_fw = fwAD.unpack_dual(
            compute_epistemic_shrinkage(fwAD.make_dual(q1, tq1), replay[:2], tunable_mask=mask, k_neighbors=4)
        )
    assert j1_fw is not None
    assert float((j1_fw - (g1 * tq1).sum()).abs().item()) < 1e-10

    empty_out = compute_epistemic_shrinkage(query, replay[:0], epistemic_std=epi_std)
    assert empty_out.shape == (5,) and torch.isfinite(empty_out).all()


def test_edge_cases_zero_tunable_per_shell_1_3d_raw_and_noise_annealing():
    # All dims frozen (N_tun == 0)
    ctrl_frozen = DualAnchorShellScheduler(dim=6, tunable_mask=torch.zeros(6, dtype=torch.bool))
    assert ctrl_frozen.n_tunable == 0
    raw = torch.randn(16, 6, generator=torch.Generator().manual_seed(3))
    batch = ctrl_frozen.build_proposal_pool(raw, num_proposals=2, generator=torch.Generator().manual_seed(4))
    assert torch.equal(batch.candidates, torch.zeros_like(batch.candidates))
    sel, _ = ctrl_frozen.select_per_shell(batch, torch.ones(16))
    assert torch.equal(sel, torch.zeros((2, 6)))

    # 3D raw_candidates [M, per_shell=1, D] and noise annealing floor
    cfg = DualAnchorShellConfig(base_noise_std=0.06, min_noise_std=0.015, noise_anneal_rate=0.03)
    ctrl = DualAnchorShellScheduler(dim=8, config=cfg)
    raw3d = torch.randn(4, 1, 8, generator=torch.Generator().manual_seed(5))
    b3d = ctrl.build_proposal_pool(raw3d, num_proposals=4, generator=torch.Generator().manual_seed(6))
    assert b3d.candidates.shape == (4, 8)
    assert b3d.candidates_per_shell == 1

    ctrl.round_idx = 0
    s0 = ctrl.compute_shell_schedule(4)
    ctrl.round_idx = 50
    s50 = ctrl.compute_shell_schedule(4)
    ctrl.round_idx = 1000
    s1000 = ctrl.compute_shell_schedule(4)
    assert s0.base_noise_std == pytest.approx(0.06)
    assert s0.base_noise_std > s50.base_noise_std > s1000.base_noise_std
    assert s1000.base_noise_std == pytest.approx(0.015)

    # All-invalid observe_batch increments stagnation & round_idx cleanly
    prev_stag = ctrl.stagnation_rounds
    prev_round = ctrl.round_idx
    info = ctrl.observe_batch(
        torch.full((2, 8), float("nan")),
        scores=[float("nan"), 0.5],
        valid_mask=[True, False],
    )
    assert info["improved_best"] is False
    assert ctrl.stagnation_rounds == prev_stag + 1
    assert ctrl.round_idx == prev_round + 1


def test_synthetic_high_d_anti_ping_pong_endgame_convergence():
    """High-D (256D, 180 tunable / 76 frozen) anti-ping-pong endgame test.

    Models the steep cross-target cliff near a 0.50 balance ridge where an
    over-confident surrogate proposes step magnitudes that overshoot from one
    collapsed side (0.0) to the other (1.0). Verifies:
      1. Naive uniform stagnation expansion oscillates across 0.0 <-> 1.0 and
         fails to converge.
      2. DualAnchorShellScheduler (dual-anchor fine-zoom + oscillation damping
         + collapse guard) achieves monotonic best-score convergence into the
         target band while keeping all 76 frozen dims bit-exact 0.0.
    """
    dim = 256
    n_tun = 180
    mask = torch.zeros(dim, dtype=torch.bool)
    mask[:n_tun] = True

    gen = torch.Generator().manual_seed(2026)

    # Sparse high-leverage cliff axis supported strictly on tunable dims
    cliff_dir = torch.zeros(dim)
    cliff_dir[:4] = torch.tensor([0.5, -0.5, 0.5, -0.5])

    theta_star = torch.zeros(dim)
    theta_star[:n_tun] = torch.randn(n_tun, generator=gen) * 0.05
    theta_star = theta_star.clamp(-0.35, 0.35)

    # Steep balance cliff: entire [0.0, 1.0] transition spans width 0.10 along cliff_dir
    # (narrower than a full 0.16 L_inf step -> 0.32 L2 along cliff_dir!).
    cliff_gain = 10.0

    def evaluate(thetas: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        diff = (thetas - theta_star) * mask.to(dtype=thetas.dtype)
        proj = (diff * cliff_dir).sum(dim=-1)
        orth = diff - proj.unsqueeze(-1) * cliff_dir
        orth_err = orth.square().sum(dim=-1).sqrt()
        sig = (0.50 + cliff_gain * proj).clamp(0.0, 1.0)
        score = 1.0 - 1.5 * (sig - 0.50).abs() - 0.12 * orth_err
        return score, sig

    # Over-optimistic surrogate generator: predicts the right sign along cliff_dir
    # at an aggressive 0.50 step scale (so naive full-radius steps always overshoot
    # across the 0.10-wide cliff from 0.0 <-> 1.0 unless damped & zoomed into fine shells).
    def propose_raw(anchor: torch.Tensor, count: int, step_gen: torch.Generator) -> torch.Tensor:
        diff = (theta_star - anchor) * mask.to(dtype=anchor.dtype)
        proj = float((diff * cliff_dir).sum().item())
        sign = 1.0 if proj >= 0.0 else -1.0
        orth_pull = (diff - proj * cliff_dir) * 0.5
        base_step = sign * 0.50 * cliff_dir + orth_pull
        jitter = torch.randn((count, dim), generator=step_gen) * 0.01
        return anchor.unsqueeze(0) + base_step.unsqueeze(0) + jitter

    def surrogate_predict(cands: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        true_score, _ = evaluate(cands)
        diff = (cands - theta_star) * mask.to(dtype=cands.dtype)
        proj = (diff * cliff_dir).sum(dim=-1)
        optimistic_bias = 0.20 * proj.abs().clamp_max(0.25)
        return true_score + optimistic_bias

    # Start collapsed on the low side (proj = -0.06 -> sig = 0.0)
    theta_init = theta_star - 0.06 * cliff_dir
    theta_init = torch.where(mask, theta_init, torch.zeros_like(theta_init))
    init_score, init_sig = evaluate(theta_init.unsqueeze(0))
    assert float(init_sig.item()) < 0.10  # starts collapsed below target band

    # --- 1. Naive uniform stagnation expansion baseline (no damping, no fine shells) ---
    naive_anchor = theta_init.clone()
    naive_best = float(init_score.item())
    naive_stag = 0
    naive_signals = [float(init_sig.item())]
    naive_gen = torch.Generator().manual_seed(101)
    for _ in range(18):
        scale = compute_stagnation_radius_scale(naive_stag, oscillation_flips=0, best_score=0.0)
        eff_linf = min(0.30, 0.16 * scale)
        eff_l2 = min(3.1, 1.0 * scale)
        raw_naive = propose_raw(naive_anchor, 4, naive_gen)
        # Naive takes aggressive full-radius steps without fine zoom or damping
        cand_naive = project_trust_region_eval(
            raw_naive,
            naive_anchor,
            tunable_mask=mask,
            max_step_linf=eff_linf,
            max_step_l2=eff_l2,
            max_global_linf=0.85,
        )
        sc_n, sig_n = evaluate(cand_naive)
        idx = int(sc_n.argmax().item())
        naive_signals.append(float(sig_n[idx].item()))
        naive_anchor = cand_naive[idx].clone()
        if float(sc_n[idx].item()) > naive_best:
            naive_best = float(sc_n[idx].item())
            naive_stag = 0
        else:
            naive_stag += 1

    naive_flips = count_cross_target_flips(naive_signals, window=len(naive_signals))
    assert naive_flips >= 12, f"Expected naive baseline to ping-pong, got {naive_flips} flips: {naive_signals}"
    assert naive_best < 0.35

    # --- 2. DualAnchorShellScheduler (dual-anchor fine-zoom + oscillation damping + collapse guard) ---
    cfg = DualAnchorShellConfig(
        candidates_per_shell=8,
        pin_round0_baseline=False,
        distance_penalty=0.15,
    )
    ctrl = DualAnchorShellScheduler(dim=dim, tunable_mask=mask, config=cfg)
    ctrl.observe_batch(theta_init.unsqueeze(0), init_score, signals=init_sig)

    sched_best_history = [ctrl.best_anchor.score]
    sched_gen = torch.Generator().manual_seed(101)
    for _ in range(18):
        sched = ctrl.compute_shell_schedule(4)
        # Generate raw proposals anchored around each shell's anchor
        raw_chunks = [
            propose_raw(sched.anchors[m_idx], cfg.candidates_per_shell, sched_gen)
            for m_idx in range(4)
        ]
        raw_pool = torch.cat(raw_chunks, dim=0)
        pool_batch = ctrl.build_proposal_pool(raw_pool, 4, schedule=sched, generator=sched_gen)
        pred = surrogate_predict(pool_batch.candidates, ctrl.best_anchor.theta)
        selected, _ = ctrl.select_per_shell(pool_batch, pred)

        # Frozen dims stay bit-exact 0.0 every single round
        assert torch.equal(selected[:, ~mask], torch.zeros((4, dim - n_tun)))

        scores, sigs = evaluate(selected)
        ctrl.observe_batch(selected, scores, signals=sigs)
        sched_best_history.append(ctrl.best_anchor.score)

    # Monotonic non-decreasing best_score trajectory
    for prev_s, next_s in zip(sched_best_history, sched_best_history[1:]):
        assert next_s >= prev_s - 1e-12

    assert ctrl.has_in_band_elite is True
    assert ctrl.best_anchor.signal is not None
    assert abs(ctrl.best_anchor.signal - 0.50) <= 0.05
    assert ctrl.best_anchor.score > 0.90
    assert ctrl.best_anchor.score > naive_best + 0.50
    assert ctrl.oscillation_flips == 0  # settled calmly inside target band
    assert torch.equal(ctrl.best_anchor.theta[~mask], torch.zeros(dim - n_tun))


@pytest.mark.parametrize("device", DEVICES)
def test_scheduler_device_smoke_and_replay_shrinkage(device: str):
    dev = torch.device(device)
    dim = 16
    mask = torch.tensor([True] * 10 + [False] * 6, device=dev, dtype=torch.bool)
    ctrl = DualAnchorShellScheduler(dim=dim, tunable_mask=mask, device=dev)
    replay = torch.randn((12, dim), generator=torch.Generator().manual_seed(55)).to(dev) * 0.1
    raw = torch.randn((32, dim), generator=torch.Generator().manual_seed(56)).to(dev) * 2.0

    # CPU generator works seamlessly on both CPU and CUDA tensors
    batch = ctrl.build_proposal_pool(
        raw,
        4,
        generator=torch.Generator(device="cpu").manual_seed(77),
        replay_thetas=replay,
        epistemic_std=torch.tensor([0.0, 0.2, 0.5, 1.0], device=dev),
        optimism_gap=0.3,
    )
    assert batch.candidates.device == raw.device
    assert torch.equal(batch.candidates[:, ~mask], torch.zeros((32, 6), device=dev))
    scores = torch.linspace(0.0, 1.0, steps=32, device=dev)
    selected, indices = ctrl.select_per_shell(batch, scores)
    assert selected.device == raw.device
    assert indices.device == raw.device
    assert torch.equal(selected[0], torch.zeros(dim, device=dev))
    assert torch.equal(selected[:, ~mask], torch.zeros((4, 6), device=dev))


def test_config_reference_defaults_and_projection_validation():
    cfg = DualAnchorShellConfig()
    assert cfg.base_step_linf == pytest.approx(0.16)
    assert cfg.cap_step_linf == pytest.approx(0.30)
    assert cfg.base_step_l2 is None
    assert cfg.cap_step_l2 == pytest.approx(3.1)
    assert cfg.max_global_linf == pytest.approx(0.85)
    assert cfg.target_signal == pytest.approx(0.50)
    assert cfg.oscillation_deadband == pytest.approx(0.15)
    assert cfg.oscillation_window == 6
    assert cfg.high_elite_score == pytest.approx(0.65)
    assert cfg.in_band_tol == pytest.approx(0.10)
    assert cfg.collapse_band_tol == pytest.approx(0.25)
    assert cfg.candidates_per_shell == 8
    assert cfg.base_noise_std == pytest.approx(0.06)
    assert cfg.min_noise_std == pytest.approx(0.015)
    assert cfg.noise_anneal_rate == pytest.approx(0.03)
    assert cfg.distance_penalty == pytest.approx(0.15)
    assert cfg.uncertainty_penalty == pytest.approx(0.0)
    assert cfg.pin_round0_baseline is True
    assert cfg.min_epistemic_scale == pytest.approx(0.35)
    assert cfg.eps == pytest.approx(1e-8)

    # project_trust_region_eval (shared from surrogate_trust_region): 1D [K], batched [B, K],
    # batched [B]/[B,1] bounds, disabled <= 0 caps, and deduplicated default_trust_region_l2.
    assert sp.project_trust_region_eval is project_trust_region_eval
    assert sp.default_trust_region_l2 is default_trust_region_l2
    mask = torch.tensor([True, True, False, True])
    raw_1d = torch.tensor([2.0, -2.0, 9.0, 0.5])
    anc_1d = torch.tensor([0.1, 0.0, 5.0, -0.1])
    proj_1d = project_trust_region_eval(
        raw_1d, anc_1d, tunable_mask=mask, max_step_linf=0.2, max_step_l2=0.25, max_global_linf=0.85
    )
    assert proj_1d.shape == (4,)
    assert float(proj_1d[2].item()) == 0.0
    assert float((proj_1d - torch.where(mask, anc_1d, 0.0)).square().sum().sqrt().item()) <= 0.25 + 1e-6

    # Disabled caps (<= 0.0) leave tunable raw untouched while zeroing frozen dims
    raw_2d = torch.tensor([[3.0, -3.0, 7.0, 1.0], [-4.0, 2.0, -8.0, 0.5]])
    anc_2d = torch.zeros_like(raw_2d)
    proj_unclamped = project_trust_region_eval(
        raw_2d, anc_2d, tunable_mask=mask, max_step_linf=0.0, max_step_l2=0.0, max_global_linf=0.0
    )
    assert torch.equal(proj_unclamped[:, mask], raw_2d[:, mask])
    assert torch.equal(proj_unclamped[:, ~mask], torch.zeros((2, 1)))

    # Per-row tensor bounds [B] and [B, 1]
    proj_batched = project_trust_region_eval(
        raw_2d,
        anc_2d,
        tunable_mask=mask,
        max_step_linf=torch.tensor([0.1, 0.5]),
        max_step_l2=torch.tensor([[0.15], [0.0]]),
        max_global_linf=torch.tensor([0.85, 0.85]),
    )
    assert float(proj_batched[0].abs().max().item()) <= 0.1 + 1e-6
    assert float(proj_batched[0].square().sum().sqrt().item()) <= 0.15 + 1e-6
    assert float(proj_batched[1].abs().max().item()) <= 0.5 + 1e-6

    # DualAnchorShellConfig(max_global_linf=None) disables global box cleanly through shared projection
    ctrl_nobox = DualAnchorShellScheduler(
        dim=4,
        tunable_mask=mask,
        config=DualAnchorShellConfig(max_global_linf=None, base_noise_std=0.0),
    )
    ctrl_nobox.observe_batch(torch.tensor([[2.0, -2.0, 5.0, 1.5]]), scores=[0.5])
    nobox_pool = ctrl_nobox.build_proposal_pool(torch.full((8, 4), 2.5), num_proposals=1)
    assert float(nobox_pool.candidates[:, 0].amax().item()) > 1.0
    assert torch.equal(nobox_pool.candidates[:, ~mask], torch.zeros((8, 1)))

    with pytest.raises(ValueError):
        DualAnchorShellConfig(base_step_linf=0.0)
    with pytest.raises(ValueError):
        DualAnchorShellConfig(min_epistemic_scale=0.0)
    with pytest.raises(ValueError):
        shell_multipliers(0)
    with pytest.raises(ValueError):
        num_fine_shells(0)

