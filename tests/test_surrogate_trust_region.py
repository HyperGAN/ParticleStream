"""Tests for Primitive 1: trust-region, replay-confidence-scaled inner ascent & step-norm gating."""
from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD
import torch.nn.functional as F

from particlegan import UnifiedV22Optimizer
from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode

import particlestream.surrogate_trust_region as tr_mod
from particlestream.surrogate_trust_region import (
    ReplayConfidenceSchedule,
    SoftTrustRegionLoss,
    TrustRegionConfig,
    TrustRegionGeneratorStep,
    TrustRegionStepStats,
    compute_inner_grad_steps,
    compute_replay_confidence,
    default_trust_region_l2,
    make_surrogate_generator_optimizer,
    project_parameter_trust_region,
    project_trust_region_eval,
    soft_trust_region_loss,
    step_norm_gated_update,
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
    "Sigmoid",
    "Tanh",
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


class _ZeroNormGenerator(nn.Module):
    """Pure zero-norm MLP generator with unbounded nn.Linear head (0 norms, 0 SwiGLU, 0 Tanh/Sigmoid)."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, z_dim: int, hidden_dim: int, out_dim: int, *, head_scale: float = 0.05) -> None:
        super().__init__()
        self.fc1 = nn.Linear(z_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)
        with torch.no_grad():
            self.head.weight.mul_(head_scale)
            self.head.bias.zero_()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(z))
        h = F.gelu(self.fc2(h))
        h = F.gelu(self.fc3(h))
        return self.head(h)


def _assert_zero_norm_module(mod: nn.Module) -> None:
    assert getattr(mod, "_fwad_path_is_attn_free", False) is True
    assert _critic_needs_fwad_attn_mode(mod) is False
    for sub in mod.modules():
        assert not isinstance(sub, FORBIDDEN_MODULE_TYPES), f"Forbidden submodule {type(sub).__name__}"


def _assert_unbounded_linear_head(gen: _ZeroNormGenerator, z: torch.Tensor) -> None:
    """Verify final head is strictly unbounded linear even at 50x hidden scale."""
    with torch.no_grad():
        h = F.gelu(gen.fc3(F.gelu(gen.fc2(F.gelu(gen.fc1(z))))))
        h_scaled = h * 50.0
    h_in = h_scaled.detach().clone().requires_grad_(True)
    out = gen.head(h_in)
    w_probe = torch.randn_like(out)
    grad_h = torch.autograd.grad((out * w_probe).sum(), (h_in,))[0]
    expected = w_probe @ gen.head.weight
    assert torch.allclose(grad_h, expected, atol=1e-5, rtol=1e-5)


def test_static_ast_and_runtime_zero_norm_invariants():
    src_path = ROOT / "particlestream" / "surrogate_trust_region.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in FORBIDDEN_AST_SYMBOLS, f"Forbidden AST symbol {node.id!r}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in FORBIDDEN_AST_SYMBOLS, f"Forbidden AST attr {node.attr!r}"

    loss_mod = SoftTrustRegionLoss()
    _assert_zero_norm_module(loss_mod)
    assert sum(p.numel() for p in loss_mod.parameters()) == 0
    assert len(list(loss_mod.buffers())) == 0

    expected_exports = {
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
    }
    assert expected_exports.issubset(set(tr_mod.__all__))
    for name in tr_mod.__all__:
        assert hasattr(tr_mod, name)


def test_config_and_schedule_defaults_and_validation():
    cfg = TrustRegionConfig()
    assert cfg.max_step_linf == 0.16
    assert cfg.max_step_l2 is None
    assert cfg.max_global_linf == 0.85
    assert cfg.w_tr == 6.0
    assert cfg.w_box == 4.0
    assert cfg.w_div == 0.10
    assert cfg.w_non_tunable == 0.05
    assert cfg.w_anchor_pull == 0.08
    assert cfg.w_prior_var == 0.02
    assert cfg.w_prior_mean == 0.01
    assert cfg.grad_clip_norm == 1.0
    assert cfg.step_gate_mult == 1.25
    assert cfg.max_param_step_norm is None
    assert cfg.eps == 1e-8
    assert cfg.recommended_lr == 1.75e-4
    assert cfg.recommended_betas == (0.5, 0.99)

    with pytest.raises(FrozenInstanceError):
        cfg.w_tr = 1.0  # type: ignore[misc]

    with pytest.raises(ValueError):
        TrustRegionConfig(w_tr=-1.0)
    with pytest.raises(ValueError):
        TrustRegionConfig(eps=0.0)
    with pytest.raises(ValueError):
        TrustRegionConfig(recommended_betas=(1.0, 0.99))
    with pytest.raises(ValueError):
        TrustRegionConfig(max_step_linf=float("nan"))

    # Replay confidence exact formulas + replay_size == 0 edge case.
    assert compute_replay_confidence(0) == pytest.approx(0.35)
    assert compute_replay_confidence(4) == pytest.approx(0.35)
    assert compute_replay_confidence(8) == pytest.approx(0.50)
    assert compute_replay_confidence(12) == pytest.approx(0.75)
    assert compute_replay_confidence(16) == pytest.approx(1.0)
    assert compute_replay_confidence(64) == pytest.approx(1.0)
    assert compute_replay_confidence(0, min_conf=0.20, full_replay_size=10.0) == pytest.approx(0.20)

    # Inner grad steps exact formulas + oscillation halving + edge cases.
    assert compute_inner_grad_steps(0, 8) == 2
    assert compute_inner_grad_steps(0, 0) == 0
    assert compute_inner_grad_steps(4, 8) == 2
    assert compute_inner_grad_steps(10, 8) == 5
    assert compute_inner_grad_steps(16, 8) == 8
    assert compute_inner_grad_steps(32, 8) == 8
    assert compute_inner_grad_steps(16, 8, oscillation_flips=1) == 4
    assert compute_inner_grad_steps(16, 8, oscillation_flips=3) == 4
    assert compute_inner_grad_steps(10, 8, oscillation_flips=1) == 2
    assert compute_inner_grad_steps(4, 8, oscillation_flips=1) == 2
    assert compute_inner_grad_steps(0, 1, min_inner_steps=2, oscillation_flips=1) == 1

    sched = ReplayConfidenceSchedule()
    with pytest.raises(FrozenInstanceError):
        sched.min_conf = 0.5  # type: ignore[misc]
    assert sched.resolve(0) == (pytest.approx(0.35), 2)
    assert sched.resolve(16, oscillation_flips=0) == (pytest.approx(1.0), 8)
    assert sched.resolve(16, oscillation_flips=2) == (pytest.approx(1.0), 4)
    sched_no_halve = ReplayConfidenceSchedule(halve_on_oscillation=False)
    assert sched_no_halve.inner_steps(16, oscillation_flips=2) == 8

    with pytest.raises(ValueError):
        compute_replay_confidence(-1)
    with pytest.raises(ValueError):
        compute_inner_grad_steps(-1, 8)
    with pytest.raises(ValueError):
        compute_inner_grad_steps(4, 8, oscillation_flips=-1)


def test_default_trust_region_l2():
    assert default_trust_region_l2(0, 0.16) == pytest.approx(0.85)
    assert default_trust_region_l2(10, 0.16) == pytest.approx(0.85)
    assert default_trust_region_l2(542, 0.16) == pytest.approx(0.42 * 0.16 * math.sqrt(542))
    assert default_trust_region_l2(5000, 0.16) == pytest.approx(2.25)
    assert default_trust_region_l2(542, 0.0) == pytest.approx(0.85)
    with pytest.raises(ValueError):
        default_trust_region_l2(-1)


@pytest.mark.parametrize("device", DEVICES)
def test_project_trust_region_eval_shapes_bounds_and_frozen_dims(device: str):
    dev = torch.device(device)
    torch.manual_seed(7)
    bsz, dim = 4, 64
    mask = torch.zeros(dim, device=dev, dtype=torch.bool)
    mask[:40] = True

    raw = (torch.randn((bsz, dim), device=dev, dtype=torch.float64) * 2.5).requires_grad_(True)
    # In-box anchors so L_inf, L_2, and global box bounds all hold simultaneously against anchor.
    anchor_1d = torch.randn(dim, device=dev, dtype=torch.float64).clamp(-0.6, 0.6)
    anchor_2d = torch.randn((bsz, dim), device=dev, dtype=torch.float64).clamp(-0.5, 0.5)

    # 1. [K] anchor, scalar bounds, default L2.
    proj = project_trust_region_eval(
        raw, anchor_1d, tunable_mask=mask, max_step_linf=0.16, max_step_l2=None, max_global_linf=0.85
    )
    assert proj.shape == (bsz, dim)
    assert not proj.requires_grad
    assert torch.equal(proj[:, 40:], torch.zeros((bsz, 24), device=dev, dtype=torch.float64))
    assert float(proj.abs().max().item()) <= 0.85 + 1e-12
    delta = proj[:, :40] - anchor_1d[:40]
    assert float(delta.abs().max().item()) <= 0.16 + 1e-12
    expected_l2 = default_trust_region_l2(40, 0.16)
    assert float(torch.linalg.vector_norm(delta, dim=-1).max().item()) <= expected_l2 + 1e-9

    # 1b. Out-of-box anchor still gets pulled inside [-max_global_linf, +max_global_linf].
    anchor_oob = torch.full((dim,), 1.4, device=dev, dtype=torch.float64)
    proj_oob = project_trust_region_eval(
        raw, anchor_oob, tunable_mask=mask, max_step_linf=0.16, max_step_l2=0.85, max_global_linf=0.85
    )
    assert float(proj_oob[:, :40].abs().max().item()) <= 0.85 + 1e-12
    assert torch.equal(proj_oob[:, 40:], torch.zeros((bsz, 24), device=dev, dtype=torch.float64))

    # 2. [B, K] anchor + batched [B] and [B, 1] bounds (including a disabled row <= 0).
    linf_b = torch.tensor([0.10, 0.25, 0.0, 0.15], device=dev, dtype=torch.float64)
    l2_b = torch.tensor([[0.40], [1.20], [0.0], [0.50]], device=dev, dtype=torch.float64)
    box_b = torch.tensor([0.70, 0.90, 0.0, 0.80], device=dev, dtype=torch.float64)
    proj_b = project_trust_region_eval(
        raw, anchor_2d, tunable_mask=mask, max_step_linf=linf_b, max_step_l2=l2_b, max_global_linf=box_b
    )
    assert torch.equal(proj_b[:, 40:], torch.zeros((bsz, 24), device=dev, dtype=torch.float64))
    # Row 0: linf <= 0.10, l2 <= 0.40, box <= 0.70
    assert float(proj_b[0, :40].abs().max().item()) <= 0.70 + 1e-12
    assert float((proj_b[0, :40] - anchor_2d[0, :40]).abs().max().item()) <= 0.10 + 1e-12
    assert float(torch.linalg.vector_norm(proj_b[0, :40] - anchor_2d[0, :40]).item()) <= 0.40 + 1e-9
    # Row 2: all caps disabled -> exact raw on tunable dims, exact 0.0 on frozen dims.
    assert torch.allclose(proj_b[2, :40], raw.detach()[2, :40], atol=1e-12)
    assert torch.equal(proj_b[2, 40:], torch.zeros(24, device=dev, dtype=torch.float64))

    # 3. 1D [K] theta_raw + [K] anchor.
    proj_1d = project_trust_region_eval(
        raw[0], anchor_1d, tunable_mask=mask, max_step_linf=0.16, max_step_l2=0.50, max_global_linf=0.85
    )
    assert proj_1d.shape == (dim,)
    assert torch.equal(proj_1d[40:], torch.zeros(24, device=dev, dtype=torch.float64))
    assert float(proj_1d.abs().max().item()) <= 0.85 + 1e-12

    # 4. N_tun == 0 -> exact all zeros even with huge/NaN values on frozen dims.
    raw_nan = raw.detach().clone()
    raw_nan[:, :] = float("nan")
    all_frozen = torch.zeros(dim, device=dev, dtype=torch.bool)
    proj_zero = project_trust_region_eval(raw_nan, anchor_1d, tunable_mask=all_frozen)
    assert torch.equal(proj_zero, torch.zeros_like(raw_nan))


@pytest.mark.parametrize("device", DEVICES)
def test_soft_trust_region_loss_exact_formula_and_no_1_over_k_dilution(device: str):
    dev = torch.device(device)
    torch.manual_seed(13)
    bsz, k_small = 4, 12
    mask_small = torch.zeros(k_small, device=dev, dtype=torch.bool)
    mask_small[:8] = True
    anchor_small = torch.zeros(k_small, device=dev, dtype=torch.float64)
    theta_small = torch.zeros((bsz, k_small), device=dev, dtype=torch.float64)
    # Create explicit L_inf violation on dim 0, OOB violation on dim 1, frozen violation on dim 10.
    theta_small[:, 0] = 0.40
    theta_small[:, 1] = 1.10
    theta_small[:, 2] = torch.linspace(-0.02, 0.02, bsz, device=dev, dtype=torch.float64)
    theta_small[:, 10] = 0.50
    z = torch.randn((bsz, 6), device=dev, dtype=torch.float64)
    surr = torch.tensor(-0.75, device=dev, dtype=torch.float64)

    cfg = TrustRegionConfig()
    loss_small, stats_small = soft_trust_region_loss(
        theta_small,
        anchor_small,
        z=z,
        tunable_mask=mask_small,
        max_step_linf=0.16,
        max_step_l2=0.85,
        max_global_linf=0.85,
        surrogate_loss=surr,
        surrogate_conf=0.5,
        config=cfg,
    )

    # Hand-compute exact reference formula from #5.
    mf = mask_small.to(dtype=torch.float64).unsqueeze(0)
    delta = (theta_small - anchor_small) * mf
    exp_tr_linf = F.relu(delta.abs() - 0.16).square().sum(dim=-1).mean()
    exp_l2 = torch.sqrt(delta.square().sum(dim=-1) + cfg.eps)
    exp_tr_l2 = F.relu(exp_l2 - 0.85).square().mean()
    exp_anchor = (delta.square().sum(dim=-1) / (0.85 ** 2)).mean()
    exp_oob = F.relu(theta_small.abs() - 0.85).square().sum(dim=-1).mean()
    exp_non_tun = (theta_small * (1.0 - mf)).square().mean()
    centered = theta_small - theta_small.mean(dim=0, keepdim=True)
    std_dim = torch.sqrt(centered.square().mean(dim=0) + cfg.eps)
    exp_div = (F.relu(min(0.05, 0.40 * 0.16) - std_dim).square() * mf[0]).sum() / 8.0
    exp_prior = 0.02 * (z.square().mean() - 1.0).square() + 0.01 * z.mean(dim=0).square().mean()
    exp_total = (
        0.5 * surr
        + 6.0 * (exp_tr_linf + 0.5 * exp_tr_l2 + 0.08 * exp_anchor)
        + 4.0 * exp_oob
        + 0.10 * exp_div
        + 0.05 * exp_non_tun
        + exp_prior
    )
    assert torch.allclose(loss_small, exp_total, atol=1e-12, rtol=1e-12)
    assert torch.allclose(stats_small["tr_linf"], exp_tr_linf, atol=1e-12)
    assert torch.allclose(stats_small["oob"], exp_oob, atol=1e-12)

    # Prove NO 1/K dilution: pad with 500 extra in-bounds zero tunable coordinates.
    k_big = k_small + 500
    mask_big = torch.ones(k_big, device=dev, dtype=torch.bool)
    mask_big[:k_small] = mask_small
    anchor_big = torch.zeros(k_big, device=dev, dtype=torch.float64)
    theta_big = torch.zeros((bsz, k_big), device=dev, dtype=torch.float64)
    theta_big[:, :k_small] = theta_small
    _, stats_big = soft_trust_region_loss(
        theta_big,
        anchor_big,
        tunable_mask=mask_big,
        max_step_linf=0.16,
        max_step_l2=0.85,
        max_global_linf=0.85,
    )
    assert torch.allclose(stats_big["tr_linf"], stats_small["tr_linf"], atol=1e-12)
    assert torch.allclose(stats_big["oob"], stats_small["oob"], atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_soft_trust_region_loss_edge_cases(device: str):
    dev = torch.device(device)
    dim = 16
    mask = torch.zeros(dim, device=dev, dtype=torch.bool)
    mask[:10] = True
    anchor = torch.randn(dim, device=dev, dtype=torch.float64) * 0.2

    # 1. B == 1 -> div_loss == 0.0 and finite grads.
    theta_b1 = (anchor.unsqueeze(0) + 0.3).clone().requires_grad_(True)
    loss_b1, stats_b1 = soft_trust_region_loss(theta_b1, anchor, tunable_mask=mask)
    assert float(stats_b1["div_loss"].item()) == 0.0
    g_b1 = torch.autograd.grad(loss_b1, (theta_b1,))[0]
    assert torch.isfinite(g_b1).all()

    # 2. 1D [K] input.
    theta_1d = (anchor + 0.3).clone().requires_grad_(True)
    loss_1d, stats_1d = soft_trust_region_loss(theta_1d, anchor, tunable_mask=mask)
    assert torch.allclose(loss_1d, loss_b1, atol=1e-12)
    assert float(stats_1d["div_loss"].item()) == 0.0

    # 3. N_tun == 0 (all frozen) -> tr_linf, tr_l2, anchor_pull, div_loss all exact 0.0.
    all_frozen = torch.zeros(dim, device=dev, dtype=torch.bool)
    theta_f = (torch.randn((4, dim), device=dev, dtype=torch.float64) * 0.5).requires_grad_(True)
    loss_f, stats_f = soft_trust_region_loss(
        theta_f, anchor, tunable_mask=all_frozen, max_step_linf=0.16, max_step_l2=1e-5
    )
    assert float(stats_f["tr_linf"].item()) == 0.0
    assert float(stats_f["tr_l2"].item()) == 0.0
    assert float(stats_f["anchor_pull"].item()) == 0.0
    assert float(stats_f["div_loss"].item()) == 0.0
    assert float(stats_f["non_tunable"].item()) > 0.0
    gf = torch.autograd.grad(loss_f, (theta_f,))[0]
    assert torch.isfinite(gf).all()

    # 4. Disabled caps (<= 0) -> zero tr_linf, tr_l2, anchor_pull, oob, div_loss.
    theta_d = (torch.randn((4, dim), device=dev, dtype=torch.float64) * 5.0).requires_grad_(True)
    loss_d, stats_d = soft_trust_region_loss(
        theta_d,
        anchor,
        tunable_mask=mask,
        max_step_linf=0.0,
        max_step_l2=-1.0,
        max_global_linf=0.0,
    )
    assert float(stats_d["tr_linf"].item()) == 0.0
    assert float(stats_d["tr_l2"].item()) == 0.0
    assert float(stats_d["anchor_pull"].item()) == 0.0
    assert float(stats_d["oob"].item()) == 0.0
    assert float(stats_d["div_loss"].item()) == 0.0
    gd = torch.autograd.grad(loss_d, (theta_d,))[0]
    assert torch.isfinite(gd).all()

    # 5. Config defaults propagate through SoftTrustRegionLoss and can be overridden per-call.
    custom_cfg = TrustRegionConfig(max_step_linf=0.50, max_global_linf=2.0, w_tr=10.0)
    mod = SoftTrustRegionLoss(custom_cfg)
    t_mid = torch.full((2, dim), 0.30, device=dev, dtype=torch.float64)
    _, st_cfg = mod(t_mid, torch.zeros(dim, device=dev, dtype=torch.float64))
    assert float(st_cfg["tr_linf"].item()) == 0.0
    _, st_ovr = mod(t_mid, torch.zeros(dim, device=dev, dtype=torch.float64), max_step_linf=0.10)
    assert float(st_ovr["tr_linf"].item()) > 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "case_name,bsz,delta_mode,n_tun_zero,batched_bounds",
    [
        ("interior_b4", 4, "interior", False, False),
        ("interior_b1", 1, "interior", False, False),
        ("exact_zero_delta_b4", 4, "zero", False, False),
        ("exact_zero_delta_b1", 1, "zero", False, False),
        ("boundary_hinge_b4", 4, "hinge", False, False),
        ("all_frozen_b4", 4, "interior", True, False),
        ("batched_bounds_b4", 4, "interior", False, True),
    ],
)
def test_soft_trust_region_loss_fp64_fwad_parity(
    device: str,
    case_name: str,
    bsz: int,
    delta_mode: str,
    n_tun_zero: bool,
    batched_bounds: bool,
):
    torch.manual_seed(101 + bsz)
    dev = torch.device(device)
    dim, z_dim = 20, 6
    loss_mod = SoftTrustRegionLoss()

    mask = torch.zeros(dim, device=dev, dtype=torch.bool)
    if not n_tun_zero:
        mask[:14] = True

    anchor = torch.randn((bsz, dim), device=dev, dtype=torch.float64) * 0.4
    if delta_mode == "zero":
        # Identical rows + exact delta == 0 stresses both sqrt(delta^2 + eps) and sqrt(var + eps).
        anchor_row = torch.randn(dim, device=dev, dtype=torch.float64) * 0.3
        anchor = anchor_row.unsqueeze(0).expand(bsz, dim).clone()
        theta = anchor.clone()
    elif delta_mode == "hinge":
        theta = anchor + 0.16
    else:
        theta = anchor + torch.randn((bsz, dim), device=dev, dtype=torch.float64) * 0.6

    z = torch.randn((bsz, z_dim), device=dev, dtype=torch.float64)
    w_surr = torch.randn(dim, device=dev, dtype=torch.float64) * 0.5

    if batched_bounds:
        linf_arg: float | torch.Tensor = torch.linspace(0.10, 0.22, bsz, device=dev, dtype=torch.float64).unsqueeze(-1)
        l2_arg: float | torch.Tensor | None = torch.linspace(0.60, 1.10, bsz, device=dev, dtype=torch.float64)
        box_arg: float | torch.Tensor = torch.linspace(0.75, 0.95, bsz, device=dev, dtype=torch.float64).unsqueeze(-1)
    else:
        linf_arg = 0.16
        l2_arg = None
        box_arg = 0.85

    def eval_loss(th: torch.Tensor, z_in: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        s_loss = -(th @ w_surr).mean() + 0.1 * (th.square().sum(dim=-1)).mean()
        return loss_mod(
            th,
            anchor,
            z=z_in,
            tunable_mask=mask,
            max_step_linf=linf_arg,
            max_step_l2=l2_arg,
            max_global_linf=box_arg,
            surrogate_loss=s_loss,
            surrogate_conf=0.65,
        )

    t_theta = torch.randn_like(theta)
    t_z = torch.randn_like(z)

    th_rev = theta.detach().clone().requires_grad_(True)
    z_rev = z.detach().clone().requires_grad_(True)
    out_rev, _ = eval_loss(th_rev, z_rev)
    g_th, g_z = torch.autograd.grad(out_rev, (th_rev, z_rev))
    assert torch.isfinite(g_th).all() and torch.isfinite(g_z).all(), case_name
    jvp_rev = (g_th * t_theta).sum() + (g_z * t_z).sum()

    with fwAD.dual_level():
        d_th = fwAD.make_dual(theta, t_theta)
        d_z = fwAD.make_dual(z, t_z)
        out_dual, stats_out = eval_loss(d_th, d_z)
        primal, jvp_fw = fwAD.unpack_dual(out_dual)

    assert torch.isfinite(primal)
    # Stats returned inside dual_level must remain safely readable outside dual_level.
    for key, val in stats_out.items():
        assert torch.isfinite(val), f"{case_name}:{key}"
        _ = float(val.item())

    jvp_fw_val = 0.0 if jvp_fw is None else float(jvp_fw.item())
    err = abs(jvp_fw_val - float(jvp_rev.item()))
    assert err < 1e-10, f"{case_name}: fwAD={jvp_fw_val} vs revAD={float(jvp_rev.item())} (err={err:.3e})"


def test_step_norm_gated_update_rollback_and_gating():
    torch.manual_seed(21)
    z_dim, hidden, out_dim = 8, 32, 24
    mask = torch.zeros(out_dim, dtype=torch.bool)
    mask[:16] = True
    anchor = torch.zeros(out_dim)
    z_probe = torch.randn(4, z_dim)

    gen = _ZeroNormGenerator(z_dim, hidden, out_dim, head_scale=0.02)
    opt = make_surrogate_generator_optimizer(gen)
    assert opt.defaults["lr"] == pytest.approx(1.75e-4)
    assert opt.defaults["betas"] == (0.5, 0.99)

    # 1. Non-finite loss rolls back cleanly without touching params or optimizer state.
    pre_snap = [p.detach().clone() for p in gen.parameters()]
    nan_loss = gen(z_probe).sum() * float("nan")
    st_nan = step_norm_gated_update(gen, opt, loss=nan_loss, z_probe=z_probe, theta_anchor=anchor)
    assert st_nan.applied is False
    assert st_nan.rolled_back is True
    assert st_nan.reason == "non_finite_loss"
    assert len(opt.state) == 0
    for p, s in zip(gen.parameters(), pre_snap):
        assert torch.equal(p.detach(), s)

    # 2. Non-finite grad rolls back cleanly without touching params or optimizer state.
    opt.zero_grad(set_to_none=True)
    for p in gen.parameters():
        p.grad = torch.full_like(p, float("inf"))
    st_inf_g = step_norm_gated_update(
        gen, opt, loss=None, backward=False, z_probe=z_probe, theta_anchor=anchor
    )
    assert st_inf_g.applied is False
    assert st_inf_g.rolled_back is True
    assert st_inf_g.reason == "non_finite_grad"
    assert len(opt.state) == 0
    for p, s in zip(gen.parameters(), pre_snap):
        assert torch.equal(p.detach(), s)

    # 3. Non-finite post-step parameter rolls back bit-identically.
    opt_huge = torch.optim.SGD(gen.parameters(), lr=1e38)
    opt_huge.zero_grad(set_to_none=True)
    for p in gen.parameters():
        p.grad = torch.full_like(p, 1e10)
    st_post_inf = step_norm_gated_update(
        gen,
        opt_huge,
        loss=None,
        backward=False,
        grad_clip_norm=0.0,
        z_probe=z_probe,
        theta_anchor=anchor,
    )
    assert st_post_inf.applied is False
    assert st_post_inf.rolled_back is True
    assert st_post_inf.reason == "non_finite_post_step"
    for p, s in zip(gen.parameters(), pre_snap):
        assert torch.equal(p.detach(), s)

    # 4. Gradient clipping + parameter step-norm cap + probe output trust gate firing together.
    opt_aggr = torch.optim.SGD(gen.parameters(), lr=3.0)
    loss_big = -gen(z_probe)[:, :16].sum() * 10.0
    st_gate = step_norm_gated_update(
        gen,
        opt_aggr,
        loss=loss_big,
        z_probe=z_probe,
        theta_anchor=anchor,
        tunable_mask=mask,
        max_step_linf=0.16,
        max_step_l2=0.85,
        grad_clip_norm=1.0,
        step_gate_mult=1.25,
        max_param_step_norm=1.50,
    )
    assert isinstance(st_gate, TrustRegionStepStats)
    assert st_gate.grad_clipped is True
    assert st_gate.param_gate_triggered is True
    assert st_gate.probe_gate_triggered is True
    assert st_gate.reason == "param_and_probe_gate_scaled"
    assert st_gate.applied is True
    assert st_gate.rolled_back is False
    assert 0.0 < st_gate.step_scale < 1.0
    assert st_gate.param_step_norm <= 1.50 + 1e-6
    assert st_gate.probe_linf_after is not None
    assert st_gate.probe_l2_after is not None
    assert st_gate.probe_linf_after <= 1.25 * 0.16 + 1e-6
    assert st_gate.probe_l2_after <= 1.25 * 0.85 + 1e-6

    # Confirm actual live G(z_probe) obeys the exact same bound.
    with torch.no_grad():
        live_delta = gen(z_probe)[:, :16] - anchor[:16]
        assert float(live_delta.abs().max().item()) <= 1.25 * 0.16 + 1e-6
        assert float(torch.linalg.vector_norm(live_delta, dim=-1).max().item()) <= 1.25 * 0.85 + 1e-6

    # 4b. Probe gate alone (max_param_step_norm=None) -> reason == "probe_gate_scaled".
    gen_probe_only = _ZeroNormGenerator(z_dim, hidden, out_dim, head_scale=0.02)
    loss_po = -gen_probe_only(z_probe)[:, :16].sum() * 10.0
    st_po = step_norm_gated_update(
        gen_probe_only,
        torch.optim.SGD(gen_probe_only.parameters(), lr=2.5),
        loss=loss_po,
        z_probe=z_probe,
        theta_anchor=anchor,
        tunable_mask=mask,
        max_step_linf=0.16,
        max_step_l2=0.85,
        grad_clip_norm=1.0,
        step_gate_mult=1.25,
        max_param_step_norm=None,
    )
    assert st_po.param_gate_triggered is False
    assert st_po.probe_gate_triggered is True
    assert st_po.reason == "probe_gate_scaled"
    assert st_po.probe_linf_after is not None and st_po.probe_linf_after <= 1.25 * 0.16 + 1e-6

    # 4c. Disabled probe gate (step_gate_mult=0.0) and parameter-only update (no z_probe).
    loss_no_probe = gen_probe_only(z_probe)[:, :16].square().mean()
    st_no_probe = step_norm_gated_update(
        gen_probe_only,
        torch.optim.SGD(gen_probe_only.parameters(), lr=0.1),
        loss=loss_no_probe,
        z_probe=None,
        max_param_step_norm=0.05,
    )
    assert st_no_probe.applied is True
    assert st_no_probe.probe_linf_after is None

    loss_all_frozen = gen_probe_only(z_probe).square().mean()
    st_frozen = step_norm_gated_update(
        gen_probe_only,
        torch.optim.SGD(gen_probe_only.parameters(), lr=0.01),
        loss=loss_all_frozen,
        z_probe=z_probe,
        theta_anchor=anchor,
        tunable_mask=torch.zeros(out_dim, dtype=torch.bool),
    )
    assert st_frozen.applied is True
    assert st_frozen.probe_linf_after == 0.0
    assert st_frozen.probe_l2_after == 0.0

    # 5. Probe gate with theta_anchor=None bounds single-step output jump directly.
    with torch.no_grad():
        before_jump = gen(z_probe).clone()
    loss_jump = gen(z_probe)[:, :16].sum() * 5.0
    st_jump = step_norm_gated_update(
        gen,
        torch.optim.SGD(gen.parameters(), lr=1.0),
        loss=loss_jump,
        probe_fn=lambda: gen(z_probe),
        theta_anchor=None,
        tunable_mask=mask,
        max_step_linf=0.10,
        max_step_l2=0.40,
        step_gate_mult=1.0,
    )
    assert st_jump.probe_gate_triggered is True
    assert st_jump.probe_jump_linf is not None and st_jump.probe_jump_linf <= 0.10 + 1e-6
    assert st_jump.probe_jump_l2 is not None and st_jump.probe_jump_l2 <= 0.40 + 1e-6
    with torch.no_grad():
        actual_jump = (gen(z_probe) - before_jump)[:, :16]
        assert float(actual_jump.abs().max().item()) <= 0.10 + 1e-6

    # 6. Direct project_parameter_trust_region helper.
    snap = [p.detach().clone() for p in gen.parameters()]
    with torch.no_grad():
        for p in gen.parameters():
            p.add_(0.2)
    raw_n, final_n, sc = project_parameter_trust_region(gen, snap, max_param_step_norm=0.25)
    assert raw_n > 0.25
    assert final_n == pytest.approx(0.25, rel=1e-5)
    assert 0.0 < sc < 1.0


def test_step_norm_gated_update_starting_outside_anchor_allows_inward_contraction():
    """If anchor moves so G(z_probe) starts outside the gate, helpful inward steps are accepted."""
    torch.manual_seed(33)
    gen = _ZeroNormGenerator(6, 24, 16, head_scale=0.05)
    z_probe = torch.randn(4, 6)
    new_anchor = torch.full((16,), 0.50)

    with torch.no_grad():
        pre_dist = float((gen(z_probe) - new_anchor).abs().max().item())
    assert pre_dist > 0.25

    stepper = TrustRegionGeneratorStep()
    opt = stepper.make_optimizer(gen, lr=2e-4)
    theta_pred = gen(z_probe)
    loss, _ = stepper.compute_loss(theta_pred, new_anchor, z=z_probe)
    st = stepper.step(gen, opt, loss=loss, z_probe=z_probe, theta_anchor=new_anchor)
    assert st.applied is True
    assert st.rolled_back is False
    assert st.probe_linf_after is not None and st.probe_linf_before is not None
    assert st.probe_linf_after < st.probe_linf_before


def test_optimizer_agnostic_unified_v22_optimizer_compatibility():
    torch.manual_seed(42)
    gen = _ZeroNormGenerator(8, 32, 32, head_scale=0.03)
    _assert_zero_norm_module(gen)
    opt = UnifiedV22Optimizer(gen.parameters(), lr=2e-4)
    stepper = TrustRegionGeneratorStep()

    anchor = torch.zeros(32)
    mask = torch.zeros(32, dtype=torch.bool)
    mask[:20] = True
    z = torch.randn(4, 8)
    target = torch.zeros(32)
    target[:20] = 0.12

    losses = []
    for _ in range(6):
        theta_pred = gen(z)
        surr_loss = (theta_pred - target).square().sum(dim=-1).mean()
        total_loss, _ = stepper.compute_loss(
            theta_pred, anchor, z=z, tunable_mask=mask, surrogate_loss=surr_loss, replay_size=8
        )
        st = stepper.step(gen, opt, loss=total_loss, z_probe=z, theta_anchor=anchor, tunable_mask=mask)
        assert st.applied is True
        assert st.rolled_back is False
        assert st.probe_linf_after is not None and st.probe_linf_after <= 1.25 * 0.16 + 1e-6
        losses.append(float(total_loss.item()))

    assert all(math.isfinite(x) for x in losses)
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("device", DEVICES)
def test_zero_norm_compounding_regression_4_sample_low_data_surrogate(device: str):
    """Regression test reproducing zero-norm compounding under naive Adam(lr=1e-3, betas=(0, 0.99)).

    On a 4-sample low-data surrogate with a pure zero-norm MLP (D=256, 160 tunable,
    unbounded nn.Linear head):
    * Naive Adam(lr=1e-3, betas=(0.0, 0.99)) + 8 unclipped inner steps + mean-diluted
      OOB penalty compounds layer norms multiplicatively and explodes ||theta||_2.
    * TrustRegionGeneratorStep + SoftTrustRegionLoss + ReplayConfidenceSchedule keeps
      ||theta||_2 and ||theta - anchor||_inf strictly bounded with finite norms and
      monotonic improvement on the surrogate objective inside the trust region.
    """
    dev = torch.device(device)
    torch.manual_seed(0)

    z_dim, hidden_dim, dim, n_tun = 16, 128, 256, 160
    mask = torch.zeros(dim, device=dev, dtype=torch.bool)
    mask[:n_tun] = True
    mask_f = mask.to(dtype=torch.float32)

    # Synthetic 4-sample low-data replay + linear/quadratic surrogate fitted on 4 samples.
    # Because 4 samples severely underdetermine 160 dims, the fitted surrogate has a strong
    # unbounded ascent slope along the fitted direction w_surr (with true optimum inside TR).
    replay_size = 4
    w_true = torch.zeros(dim, device=dev)
    w_true[:n_tun] = torch.randn(n_tun, device=dev)
    w_true = w_true / (w_true.norm() + 1e-8)

    # Fit minimal 4-sample ridge-like surrogate weights from 4 replay points.
    replay_x = torch.randn((replay_size, dim), device=dev) * 0.10 * mask_f
    replay_y = (replay_x @ w_true) * 2.0 + 0.05 * torch.randn(replay_size, device=dev)
    # Pseudo-inverse linear surrogate score s(theta) = theta @ w_hat (over-optimistic far away).
    gram = replay_x @ replay_x.T + 1e-2 * torch.eye(replay_size, device=dev)
    w_surr = replay_x.T @ torch.linalg.solve(gram, replay_y)
    w_surr = (w_surr * mask_f) / (w_surr.norm() + 1e-8) * 1.5

    def surrogate_score(theta: torch.Tensor) -> torch.Tensor:
        return theta @ w_surr

    # Identical initial zero-norm generators for naive vs trust-region-protected runs.
    torch.manual_seed(7)
    gen_naive = _ZeroNormGenerator(z_dim, hidden_dim, dim, head_scale=0.05).to(dev)
    gen_safe = _ZeroNormGenerator(z_dim, hidden_dim, dim, head_scale=0.05).to(dev)
    gen_safe.load_state_dict(gen_naive.state_dict())

    _assert_zero_norm_module(gen_naive)
    _assert_zero_norm_module(gen_safe)

    z_eval = torch.randn((8, z_dim), device=dev)
    _assert_unbounded_linear_head(gen_safe, z_eval)

    anchor = torch.zeros(dim, device=dev)
    with torch.no_grad():
        init_l2 = float(torch.linalg.vector_norm(gen_naive(z_eval) * mask_f, dim=-1).mean().item())
        init_score = float(surrogate_score(gen_safe(z_eval)).mean().item())

    # --- 1. Naive loop: Adam(lr=1e-3, betas=(0.0, 0.99)), 8 unclipped inner steps, mean-diluted OOB.
    opt_naive = torch.optim.Adam(gen_naive.parameters(), lr=1e-3, betas=(0.0, 0.99))
    for round_idx in range(3):
        z_batch = torch.randn((8, z_dim), device=dev, generator=torch.Generator(device="cpu").manual_seed(100 + round_idx)).to(dev) if device == "cpu" else torch.randn((8, z_dim), device=dev)
        for _ in range(8):
            opt_naive.zero_grad(set_to_none=True)
            th = gen_naive(z_batch)
            # Mean-diluted OOB (1/256 dilution) + unscaled surrogate ascent.
            oob_diluted = F.relu(th.abs() - 0.85).square().mean()
            loss_naive = -surrogate_score(th).mean() + 0.1 * oob_diluted
            loss_naive.backward()
            opt_naive.step()

    with torch.no_grad():
        naive_l2 = float(torch.linalg.vector_norm(gen_naive(z_eval) * mask_f, dim=-1).mean().item())

    # --- 2. Protected loop: TrustRegionGeneratorStep + SoftTrustRegionLoss + ReplayConfidenceSchedule.
    cfg = TrustRegionConfig(max_step_linf=0.16, max_step_l2=None, max_global_linf=0.85)
    sched = ReplayConfidenceSchedule(min_conf=0.35, full_replay_size=16.0, max_inner_steps=8, min_inner_steps=2)
    stepper = TrustRegionGeneratorStep(config=cfg, schedule=sched)
    opt_safe = stepper.make_optimizer(gen_safe)

    expected_l2_cap = default_trust_region_l2(n_tun, cfg.max_step_linf)
    gate_linf_cap = float(cfg.step_gate_mult) * cfg.max_step_linf
    gate_l2_cap = float(cfg.step_gate_mult) * expected_l2_cap

    round_scores: list[float] = [init_score]
    for round_idx in range(3):
        conf, n_inner = sched.resolve(replay_size)
        assert conf == pytest.approx(0.35)
        assert n_inner == 2
        for step_idx in range(n_inner):
            torch.manual_seed(500 + round_idx * 16 + step_idx)
            z_batch = torch.randn((8, z_dim), device=dev)
            th = gen_safe(z_batch)
            s_loss = -surrogate_score(th).mean()
            total_loss, loss_stats = stepper.compute_loss(
                th,
                anchor,
                z=z_batch,
                tunable_mask=mask,
                surrogate_loss=s_loss,
                replay_size=replay_size,
            )
            assert torch.isfinite(total_loss)
            assert all(torch.isfinite(v) for v in loss_stats.values())
            st = stepper.step(
                gen_safe,
                opt_safe,
                loss=total_loss,
                z_probe=z_eval,
                theta_anchor=anchor,
                tunable_mask=mask,
            )
            assert st.rolled_back is False
            assert st.probe_linf_after is not None and st.probe_linf_after <= gate_linf_cap + 1e-5
            assert st.probe_l2_after is not None and st.probe_l2_after <= gate_l2_cap + 1e-5

        with torch.no_grad():
            proj_eval = stepper.project_eval(gen_safe(z_eval), anchor, tunable_mask=mask)
            assert torch.equal(proj_eval[:, n_tun:], torch.zeros((8, dim - n_tun), device=dev))
            round_scores.append(float(surrogate_score(proj_eval).mean().item()))

    with torch.no_grad():
        safe_out = gen_safe(z_eval)
        assert torch.isfinite(safe_out).all()
        safe_l2 = float(torch.linalg.vector_norm(safe_out * mask_f, dim=-1).mean().item())
        safe_linf = float((safe_out * mask_f).abs().max().item())

    # Naive run explodes ||theta||_2 far beyond the trust region (>10x initial norm & >5x L2 cap).
    assert naive_l2 > max(5.0 * expected_l2_cap, 10.0 * init_l2), (
        f"Expected naive zero-norm compounding explosion, got naive_l2={naive_l2:.3f}, init_l2={init_l2:.3f}"
    )
    # Protected run stays strictly bounded inside the trust gate and improves monotonically.
    assert safe_l2 <= gate_l2_cap + 1e-5
    assert safe_linf <= gate_linf_cap + 1e-5
    assert safe_l2 < 0.25 * naive_l2
    for prev_s, next_s in zip(round_scores, round_scores[1:]):
        assert next_s > prev_s, f"Expected monotonic surrogate progress, got {round_scores}"


def test_step_norm_gated_update_rejects_z_probe_without_generator_or_probe_fn():
    torch.manual_seed(7)
    gen = _ZeroNormGenerator(z_dim=4, hidden_dim=16, out_dim=8)
    opt = make_surrogate_generator_optimizer(gen.parameters())
    z = torch.randn((4, 4))
    anchor = torch.zeros(8)
    loss = gen(z).square().mean()
    snap = [p.detach().clone() for p in gen.parameters()]

    with pytest.raises(ValueError, match="z_probe requires"):
        step_norm_gated_update(
            gen.parameters(),
            opt,
            loss=loss,
            z_probe=z,
            theta_anchor=anchor,
        )
    # Parameters must remain completely untouched when validation raises.
    for p, s in zip(gen.parameters(), snap):
        assert torch.equal(p.detach(), s)

    # Providing generator=gen or probe_fn=... with gen.parameters() evaluates the probe gate cleanly.
    stats_gen = step_norm_gated_update(
        gen.parameters(),
        opt,
        loss=gen(z).square().mean(),
        generator=gen,
        z_probe=z,
        theta_anchor=anchor,
    )
    assert stats_gen.applied and stats_gen.probe_linf_after is not None

    stats_fn = step_norm_gated_update(
        gen.parameters(),
        opt,
        loss=gen(z).square().mean(),
        probe_fn=lambda: gen(z),
        theta_anchor=anchor,
    )
    assert stats_fn.applied and stats_fn.probe_linf_after is not None
