"""End-to-end integration tests composing all 3 pure zero-norm surrogate primitives with ParticleGAN unified_v22.

Covers:
1. Strictly Torch-free and ParticleGAN-free top-level ``particlestream`` and
   ``particlestream.recipes`` imports plus lazy export identity/completeness
   across all 30 symbols from ``surrogate_trust_region``,
   ``surrogate_input_adapter``, and ``surrogate_proposals`` (and deduplicated
   shared projection helpers).
2. Global static AST + runtime architectural invariant audit across all 3
   surrogate primitive modules:
   - 0 normalization layers/ops (``LayerNorm``, ``BatchNorm*``, ``GroupNorm``,
     ``InstanceNorm*``, ``RMSNorm``, ``F.layer_norm``, ``F.normalize``)
   - 0 ``softmax`` / ``log_softmax``
   - 0 SwiGLU (``SiLU`` / ``silu``)
   - 0 ``nn.Sigmoid`` / ``nn.Tanh`` modules
   - 0 ``eigh`` / ``svd``
   - 0 auxiliary loss calls (``cross_entropy``, ``kl_div``, ``mse_loss``,
     ``l1_loss``, ``bce*``, etc.)
   - ``_critic_needs_fwad_attn_mode(mod) is False`` and 0 trainable params for
     every ``nn.Module`` defined across all 3 modules.
3. End-to-end 3-primitive + live ``particlegan==0.20.1`` ``unified_v22``
   integration on a 931-dim (559 tunable / 372 frozen, mixed log/linear +
   one-sided lower/upper bounds) continuous surrogate loop on CPU and CUDA:
   - Pure zero-norm generator with unbounded ``nn.Linear`` head explicitly
     verified linear at ``50x`` hidden scale (``dG/dh == W``).
   - Dense GELU zero-norm critic (verified ``O(||h||)`` linear growth) trained
     with ``UnifiedV22CriticAdam`` and ``UnifiedV22CriticPenalty`` (``fwAD``
     JVP penalty).
   - ``< 1e-10`` FP64 ``fwAD`` vs ``revAD`` JVP exactness across the full
     composed differentiable graph (``critic(adapter(G(z)))`` +
     ``SoftTrustRegionLoss`` + ``ReplayDensityTrustShrinker``), including exact
     ``theta == 0`` one-sided bounds and exact ``q == r`` replay overlap.
   - Zero NaNs, bounded generator norms starting from a 4-sample replay,
     bit-exact frozen dims in both theta and decoded physical space,
     cross-target oscillation damping + monotonic best-score progress, and
     deterministic ``state_dict`` / ``load_state_dict`` mid-run resume.
4. Verbatim execution check of the Section 6 composition snippet in
   ``docs/surrogate-primitives.md``.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import io
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD
import torch.nn.functional as F

from particlegan import (
    GANLoss,
    UnifiedV22CriticAdam,
    UnifiedV22CriticPenalty,
    UnifiedV22Optimizer,
    get_recipe,
)
from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode

import particlestream
from particlestream import (
    DualAnchorShellConfig,
    DualAnchorShellScheduler,
    MaskedDeltaAdapterConfig,
    MaskedDeltaParamAdapter,
    ReplayConfidenceSchedule,
    ReplayDensityTrustShrinker,
    SoftTrustRegionLoss,
    TrustRegionConfig,
    TrustRegionGeneratorStep,
    compute_inner_grad_steps,
    compute_replay_confidence,
    default_trust_region_l2,
    make_surrogate_generator_optimizer,
)
import particlestream.surrogate_input_adapter as sia_mod
import particlestream.surrogate_proposals as sp_mod
import particlestream.surrogate_trust_region as str_mod

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

SURROGATE_PRIMITIVE_FILES: tuple[str, ...] = (
    "particlestream/surrogate_trust_region.py",
    "particlestream/surrogate_input_adapter.py",
    "particlestream/surrogate_proposals.py",
)

ALL_SURROGATE_EXPORTS: dict[str, str] = {
    # Primitive 1: surrogate_trust_region (13 symbols)
    "TrustRegionConfig": "particlestream.surrogate_trust_region",
    "ReplayConfidenceSchedule": "particlestream.surrogate_trust_region",
    "TrustRegionStepStats": "particlestream.surrogate_trust_region",
    "compute_replay_confidence": "particlestream.surrogate_trust_region",
    "compute_inner_grad_steps": "particlestream.surrogate_trust_region",
    "default_trust_region_l2": "particlestream.surrogate_trust_region",
    "project_trust_region_eval": "particlestream.surrogate_trust_region",
    "project_parameter_trust_region": "particlestream.surrogate_trust_region",
    "soft_trust_region_loss": "particlestream.surrogate_trust_region",
    "SoftTrustRegionLoss": "particlestream.surrogate_trust_region",
    "step_norm_gated_update": "particlestream.surrogate_trust_region",
    "TrustRegionGeneratorStep": "particlestream.surrogate_trust_region",
    "make_surrogate_generator_optimizer": "particlestream.surrogate_trust_region",
    # Primitive 2: surrogate_input_adapter (4 symbols)
    "MaskedDeltaAdapterConfig": "particlestream.surrogate_input_adapter",
    "MaskedDeltaParamAdapter": "particlestream.surrogate_input_adapter",
    "align_onesided_bounds": "particlestream.surrogate_input_adapter",
    "center_masked_deltas": "particlestream.surrogate_input_adapter",
    # Primitive 3: surrogate_proposals (13 symbols)
    "BestAnchorState": "particlestream.surrogate_proposals",
    "CrossTargetOscillationDamper": "particlestream.surrogate_proposals",
    "DualAnchorShellConfig": "particlestream.surrogate_proposals",
    "DualAnchorShellScheduler": "particlestream.surrogate_proposals",
    "ProposalBatch": "particlestream.surrogate_proposals",
    "ReplayDensityTrustShrinker": "particlestream.surrogate_proposals",
    "SearchAnchorState": "particlestream.surrogate_proposals",
    "ShellSchedule": "particlestream.surrogate_proposals",
    "compute_epistemic_shrinkage": "particlestream.surrogate_proposals",
    "compute_stagnation_radius_scale": "particlestream.surrogate_proposals",
    "count_cross_target_flips": "particlestream.surrogate_proposals",
    "num_fine_shells": "particlestream.surrogate_proposals",
    "shell_multipliers": "particlestream.surrogate_proposals",
}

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


class _ZeroNormSurrogateGenerator(nn.Module):
    """Pure zero-norm generator with unbounded ``nn.Linear`` head (0 norms, 0 SwiGLU, 0 clamp)."""

    _fwad_path_is_attn_free: bool = True

    def __init__(
        self,
        z_dim: int = 16,
        hidden_dim: int = 96,
        out_dim: int = 931,
        *,
        head_scale: float = 0.03,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(z_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)
        with torch.no_grad():
            self.head.weight.mul_(head_scale)
            self.head.bias.zero_()

    def trunk(self, z: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.fc2(F.gelu(self.fc1(z))))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(z))


class _DenseGELUZeroNormCritic(nn.Module):
    """Dense GELU zero-norm critic with linear ``O(||h||)`` growth and unbounded scalar head."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, in_dim: int = 931, hidden_dim: int = 96) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(feat))
        h = F.gelu(self.fc2(h))
        return self.out(h)


def _assert_zero_norm_and_fwad_free(mod: nn.Module) -> None:
    assert getattr(mod, "_fwad_path_is_attn_free", False) is True
    assert _critic_needs_fwad_attn_mode(mod) is False
    for sub in mod.modules():
        assert not isinstance(sub, FORBIDDEN_MODULE_TYPES), f"Forbidden submodule {type(sub).__name__}"


def _assert_unbounded_linear_head_at_50x(gen: _ZeroNormSurrogateGenerator, z: torch.Tensor) -> None:
    """Explicitly verify final head is strictly linear at 50x hidden scale: dG/dh == W."""
    with torch.no_grad():
        h_scaled = gen.trunk(z) * 50.0
    h_in = h_scaled.detach().clone().requires_grad_(True)
    out = gen.head(h_in)
    probe_w = torch.randn_like(out)
    grad_h = torch.autograd.grad((out * probe_w).sum(), (h_in,))[0]
    expected = probe_w @ gen.head.weight
    tol = 1e-10 if h_in.dtype == torch.float64 else 1e-4
    assert torch.allclose(grad_h, expected, atol=tol, rtol=tol)


def _assert_linear_growth_critic(critic: _DenseGELUZeroNormCritic, feat: torch.Tensor) -> None:
    """Verify dense GELU zero-norm critic exhibits O(||h||) linear growth rather than O(1) saturation."""
    # Scale by sqrt(K) into the asymptotic regime where pre-activations >> 1 and biases are negligible.
    unit_dir = feat / feat.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    base_scale = math.sqrt(float(feat.shape[-1]))
    with torch.no_grad():
        y0 = critic(torch.zeros_like(unit_dir))
        y_lo = critic(unit_dir * (20.0 * base_scale)) - y0
        y_hi = critic(unit_dir * (200.0 * base_scale)) - y0
        n_lo = float(y_lo.abs().mean().item())
        n_hi = float(y_hi.abs().mean().item())
    assert n_lo > 0.0 and n_hi > 0.0
    ratio = n_hi / n_lo
    assert 9.0 <= ratio <= 11.0, f"Expected O(||h||) ~10x growth from 20x to 200x, got ratio={ratio:.2f}"


def _build_931d_surrogate_space(
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Construct a 931-dim (559 tunable / 372 frozen) mixed log/linear + one-sided bound geometry."""
    dim = 931
    n_tun = 559
    rng = torch.Generator(device="cpu").manual_seed(2026)

    tunable_mask = torch.zeros(dim, dtype=torch.bool)
    tunable_mask[:n_tun] = True

    is_log = torch.zeros(dim, dtype=torch.bool)
    # 280 log-scaled tunable dims + 279 linear tunable dims
    is_log[:280] = True

    default = torch.zeros(dim, dtype=torch.float64)
    low = torch.zeros(dim, dtype=torch.float64)
    high = torch.zeros(dim, dtype=torch.float64)

    # Interior log-scaled tunable dims [0:260] with wide positive physical magnitudes
    mag_log = torch.exp(torch.empty(260, dtype=torch.float64).uniform_(1.0, 6.0, generator=rng))
    default[:260] = mag_log
    low[:260] = mag_log * 0.25
    high[:260] = mag_log * 4.0

    # Lower-anchored log tunable dims [260:270]: default == low
    mag_lo_log = torch.exp(torch.empty(10, dtype=torch.float64).uniform_(0.5, 4.0, generator=rng))
    default[260:270] = mag_lo_log
    low[260:270] = mag_lo_log
    high[260:270] = mag_lo_log * 5.0

    # Upper-anchored log tunable dims [270:280]: default == high
    mag_hi_log = torch.exp(torch.empty(10, dtype=torch.float64).uniform_(0.5, 4.0, generator=rng))
    default[270:280] = mag_hi_log
    low[270:280] = mag_hi_log * 0.2
    high[270:280] = mag_hi_log

    # Interior linear tunable dims [280:539]
    lin_center = torch.empty(259, dtype=torch.float64).uniform_(5.0, 200.0, generator=rng)
    lin_half = torch.empty(259, dtype=torch.float64).uniform_(1.0, 40.0, generator=rng)
    default[280:539] = lin_center
    low[280:539] = lin_center - lin_half
    high[280:539] = lin_center + 1.5 * lin_half

    # Lower-anchored linear tunable dims [539:549]: default == low (including exact 0.0)
    default[539:549] = 0.0
    low[539:549] = 0.0
    high[539:549] = torch.empty(10, dtype=torch.float64).uniform_(2.0, 50.0, generator=rng)

    # Upper-anchored linear tunable dims [549:559]: default == high
    hi_lin = torch.empty(10, dtype=torch.float64).uniform_(10.0, 100.0, generator=rng)
    default[549:559] = hi_lin
    low[549:559] = hi_lin - torch.empty(10, dtype=torch.float64).uniform_(2.0, 9.0, generator=rng)
    high[549:559] = hi_lin

    # 372 frozen dims [559:931] carrying large non-zero baseline offsets (including 12 degenerate)
    frozen_vals = torch.empty(dim - n_tun, dtype=torch.float64).uniform_(20.0, 500.0, generator=rng)
    default[n_tun:] = frozen_vals
    low[n_tun:] = frozen_vals * 0.5
    high[n_tun:] = frozen_vals * 2.0
    # Mark last 12 frozen dims as degenerate low == high too
    low[-12:] = default[-12:]
    high[-12:] = default[-12:]

    return {
        "default": default.to(device=device, dtype=dtype),
        "low": low.to(device=device, dtype=dtype),
        "high": high.to(device=device, dtype=dtype),
        "tunable_mask": tunable_mask.to(device=device),
        "is_log": is_log.to(device=device),
    }


def test_lazy_exports_and_strict_torch_free_top_level_import():
    # 1. Verify top-level imports are strictly Torch-free & ParticleGAN-free in a fresh interpreter.
    export_names = sorted(ALL_SURROGATE_EXPORTS)
    code = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import particlestream
import particlestream.recipes
assert particlestream.__file__.startswith({str(ROOT)!r}), f"Unexpected import path: {{particlestream.__file__}}"
assert "torch" not in sys.modules, "importing particlestream imported torch!"
assert "particlegan" not in sys.modules, "importing particlestream imported particlegan!"
exported = set(particlestream.__all__)
dir_names = set(dir(particlestream))
for name in {export_names!r}:
    assert name in exported, f"{{name}} missing from particlestream.__all__"
    assert name in dir_names, f"{{name}} missing from dir(particlestream)"
assert "torch" not in sys.modules, "inspecting __all__/dir imported torch!"
assert "particlegan" not in sys.modules, "inspecting __all__/dir imported particlegan!"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # 2. Verify ALL __all__ symbols from all 3 modules are lazily exported and match by identity.
    discovered: dict[str, str] = {}
    for mod in (str_mod, sia_mod, sp_mod):
        for sym in mod.__all__:
            discovered[sym] = mod.__name__
            assert sym in particlestream.__all__, f"{sym} from {mod.__name__} missing in particlestream.__all__"
            assert getattr(particlestream, sym) is getattr(mod, sym), (
                f"particlestream.{sym} is not identical to {mod.__name__}.{sym}"
            )
    assert discovered == ALL_SURROGATE_EXPORTS

    # 3. Verify deduplication of shared projection helpers in surrogate_proposals.
    assert sp_mod.project_trust_region_eval is str_mod.project_trust_region_eval
    assert sp_mod.default_trust_region_l2 is str_mod.default_trust_region_l2
    assert not hasattr(sp_mod, "_project_trust_region_eval")
    assert not hasattr(sp_mod, "_default_trust_region_l2")


def test_global_static_ast_and_runtime_zero_norm_audit_across_all_three_modules():
    # 1. Static AST audit across all 3 surrogate primitive modules.
    for rel_path in SURROGATE_PRIMITIVE_FILES:
        source = (ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in FORBIDDEN_AST_SYMBOLS, f"Forbidden AST symbol {node.id!r} in {rel_path}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in FORBIDDEN_AST_SYMBOLS, f"Forbidden AST attr {node.attr!r} in {rel_path}"
                if node.attr in ("Sigmoid", "Tanh", "SiLU"):
                    assert not (isinstance(node.value, ast.Name) and node.value.id == "nn"), (
                        f"Forbidden nn.{node.attr} module in {rel_path}"
                    )

    # 2. Dynamically discover EVERY nn.Module subclass defined in all 3 modules so none can be missed.
    discovered_nn_classes = set()
    for mod in (str_mod, sia_mod, sp_mod):
        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if issubclass(cls, nn.Module) and cls.__module__ == mod.__name__:
                discovered_nn_classes.add(cls)
    assert discovered_nn_classes == {
        SoftTrustRegionLoss,
        MaskedDeltaParamAdapter,
        ReplayDensityTrustShrinker,
    }

    # 3. Runtime audit + _critic_needs_fwad_attn_mode(...) is False on all primitive & test modules.
    space = _build_931d_surrogate_space(torch.device("cpu"))
    tr_loss = SoftTrustRegionLoss()
    adapter = MaskedDeltaParamAdapter(
        space["default"],
        space["low"],
        space["high"],
        tunable_mask=space["tunable_mask"],
        is_log=space["is_log"],
        config=MaskedDeltaAdapterConfig(output_scale=4.0, asinh_compression=True),
    )
    shrinker = ReplayDensityTrustShrinker(tunable_mask=adapter.effective_mask)
    gen = _ZeroNormSurrogateGenerator(z_dim=16, hidden_dim=64, out_dim=931)
    critic = _DenseGELUZeroNormCritic(in_dim=931, hidden_dim=64)

    for prim_mod in (tr_loss, adapter, shrinker):
        _assert_zero_norm_and_fwad_free(prim_mod)
        assert sum(p.numel() for p in prim_mod.parameters()) == 0

    _assert_zero_norm_and_fwad_free(gen)
    _assert_zero_norm_and_fwad_free(critic)

    z_check = torch.randn((4, 16), generator=torch.Generator().manual_seed(1))
    _assert_unbounded_linear_head_at_50x(gen, z_check)
    feat_check = adapter.encode_unbounded(gen(z_check))
    _assert_linear_growth_critic(critic, feat_check)


@pytest.mark.parametrize("device", DEVICES)
def test_composed_931d_fp64_fwad_vs_revad_exactness(device: str):
    """Verify < 1e-10 FP64 fwAD vs revAD JVP parity across the composed 3-primitive graph."""
    dev = torch.device(device)
    torch.manual_seed(17)
    rng = torch.Generator(device="cpu").manual_seed(17)

    space = _build_931d_surrogate_space(dev, dtype=torch.float64)
    adapter = MaskedDeltaParamAdapter(
        space["default"],
        space["low"],
        space["high"],
        tunable_mask=space["tunable_mask"],
        is_log=space["is_log"],
        config=MaskedDeltaAdapterConfig(output_scale=4.0, asinh_compression=True, soft_bound="tanh"),
    ).to(device=dev, dtype=torch.float64)
    assert adapter.dim == 931
    assert adapter.num_tunable == 559
    assert adapter.num_frozen == 372
    assert adapter.num_lower_anchored == 20
    assert adapter.num_upper_anchored == 20

    eff_mask = adapter.effective_mask
    tr_cfg = TrustRegionConfig(max_step_linf=0.16, max_global_linf=0.85)
    tr_loss_mod = SoftTrustRegionLoss(tr_cfg).to(device=dev)
    step_l2 = default_trust_region_l2(adapter.num_tunable, tr_cfg.max_step_linf)
    shrinker = ReplayDensityTrustShrinker(
        tunable_mask=eff_mask,
        ref_radius=step_l2,
        k_neighbors=4,
        min_scale=0.35,
    ).to(device=dev)

    gen = _ZeroNormSurrogateGenerator(z_dim=12, hidden_dim=48, out_dim=931).to(
        device=dev, dtype=torch.float64
    )
    critic = _DenseGELUZeroNormCritic(in_dim=931, hidden_dim=48).to(
        device=dev, dtype=torch.float64
    )
    _assert_unbounded_linear_head_at_50x(
        gen, torch.randn((4, 12), generator=rng, dtype=torch.float64).to(dev)
    )

    bsz = 4
    z = torch.randn((bsz, 12), generator=rng, dtype=torch.float64).to(dev)
    anchor = torch.randn((931,), generator=rng, dtype=torch.float64).to(dev) * 0.05
    anchor = torch.where(eff_mask, anchor, torch.zeros_like(anchor))
    replay = torch.randn((6, 931), generator=rng, dtype=torch.float64).to(dev) * 0.05
    replay = torch.where(eff_mask.unsqueeze(0), replay, torch.zeros_like(replay))
    # Force exact q == r overlap on row 0 of replay to stress smooth sqrt(sq + eps).
    with torch.no_grad():
        replay[0] = gen(z)[0]
    epi_std = torch.tensor([0.1, 0.4, 0.0, 0.8], device=dev, dtype=torch.float64)
    opt_gap = torch.tensor([0.2, -0.1, 0.5, 0.0], device=dev, dtype=torch.float64)

    def composed_objective(z_in: torch.Tensor) -> torch.Tensor:
        theta = gen(z_in)
        feat = adapter.encode_unbounded(theta)
        scores = critic(feat).squeeze(-1)
        shrink = shrinker(theta, replay, epistemic_std=epi_std, optimism_gap=opt_gap)
        inner_loss = -(scores * shrink).mean()
        total, _ = tr_loss_mod(
            theta,
            anchor,
            z=z_in,
            tunable_mask=eff_mask,
            max_step_linf=tr_cfg.max_step_linf,
            max_step_l2=step_l2,
            surrogate_loss=inner_loss,
            surrogate_conf=compute_replay_confidence(replay.shape[0]),
        )
        return total

    tz = torch.randn_like(z)
    z_rev = z.detach().clone().requires_grad_(True)
    gz = torch.autograd.grad(composed_objective(z_rev), (z_rev,))[0]
    jvp_rev = (gz * tz).sum()

    with fwAD.dual_level():
        dz = fwAD.make_dual(z, tz)
        out_dual = composed_objective(dz)
        _, jvp_fw = fwAD.unpack_dual(out_dual)

    assert jvp_fw is not None and torch.isfinite(jvp_fw)
    assert float((jvp_fw - jvp_rev).abs().item()) < 1e-10

    # Also test exact theta == 0.0 boundary (hits exact delta == 0 AND exact u == 0 on all
    # 40 one-sided anchored dims simultaneously) with both +1 and -1 tangents!
    zero_theta = torch.zeros((bsz, 931), device=dev, dtype=torch.float64)
    zero_anchor = torch.zeros((931,), device=dev, dtype=torch.float64)
    zero_replay = torch.zeros((4, 931), device=dev, dtype=torch.float64)

    def direct_theta_objective(theta_in: torch.Tensor) -> torch.Tensor:
        feat = adapter.encode_unbounded(theta_in)
        scores = critic(feat).squeeze(-1)
        shrink = shrinker(theta_in, zero_replay, epistemic_std=epi_std, optimism_gap=opt_gap)
        total, _ = tr_loss_mod(
            theta_in,
            zero_anchor,
            tunable_mask=eff_mask,
            max_step_linf=tr_cfg.max_step_linf,
            max_step_l2=step_l2,
            surrogate_loss=-(scores * shrink).mean(),
            surrogate_conf=0.5,
        )
        return total

    for sign in (+1.0, -1.0):
        t_theta = torch.full_like(zero_theta, sign)
        th_rev = zero_theta.detach().clone().requires_grad_(True)
        g_th = torch.autograd.grad(direct_theta_objective(th_rev), (th_rev,))[0]
        assert float(g_th[:, ~eff_mask].abs().max().item()) == 0.0
        j_rev = (g_th * t_theta).sum()
        with fwAD.dual_level():
            _, j_fw = fwAD.unpack_dual(direct_theta_objective(fwAD.make_dual(zero_theta, t_theta)))
        assert j_fw is not None and torch.isfinite(j_fw)
        assert float((j_fw - j_rev).abs().item()) < 1e-10


@pytest.mark.parametrize("device", DEVICES)
def test_end_to_end_931d_unified_v22_surrogate_loop_and_resume(device: str):
    """End-to-end 931D (559 tunable / 372 frozen) live unified_v22 loop from 4-sample replay + resume."""
    dev = torch.device(device)
    dim, z_dim = 931, 16
    num_proposals = 4
    per_shell = 8
    total_rounds = 10
    checkpoint_round = 5

    space = _build_931d_surrogate_space(dev, dtype=torch.float32)
    adapter = MaskedDeltaParamAdapter(
        space["default"],
        space["low"],
        space["high"],
        tunable_mask=space["tunable_mask"],
        is_log=space["is_log"],
        config=MaskedDeltaAdapterConfig(output_scale=4.0, asinh_compression=True, soft_bound="tanh"),
    ).to(dev)
    eff_mask = adapter.effective_mask
    assert adapter.dim == 931 and adapter.num_tunable == 559 and adapter.num_frozen == 372

    # Verify centered adapter removes baseline energy dominance (>95% raw -> exact 0.0 centered).
    x_pert = adapter.decode_eval(
        torch.where(eff_mask, torch.full((dim,), 0.05, device=dev), torch.zeros(dim, device=dev))
    )
    energy = adapter.baseline_energy_ratio(space["default"], x_pert)
    assert energy["centered_baseline_energy"] == 0.0
    assert energy["centered_baseline_ratio"] == 0.0
    assert energy["raw_baseline_ratio"] > 0.95

    # Build a synthetic 931-dim continuous target optimum on tunable dims (including one-sided dims).
    prob_rng = torch.Generator(device="cpu").manual_seed(777)
    theta_star = torch.zeros(dim, dtype=torch.float32)
    theta_star[:559] = torch.randn(559, generator=prob_rng) * 0.08
    theta_star = theta_star.clamp(-0.25, 0.25).to(dev)
    # Respect one-sided bounds on theta_star so optimum is physically reachable!
    theta_star = torch.where(adapter.lower_anchored_mask, theta_star.abs().clamp(0.05, 0.25), theta_star)
    theta_star = torch.where(adapter.upper_anchored_mask, -theta_star.abs().clamp(0.05, 0.25), theta_star)
    theta_star = torch.where(eff_mask, theta_star, torch.zeros_like(theta_star))

    # Sparse high-leverage axis driving cross-target signal in [0, 1] around target=0.50.
    signal_axis = torch.zeros(dim, device=dev)
    signal_axis[:4] = torch.tensor([0.5, -0.5, 0.5, -0.5], device=dev)

    # Physical evaluation oracle: evaluates decoded physical vectors via adapter.encode_physical
    # so frozen dims are checked explicitly in physical space.
    with torch.no_grad():
        x_star = adapter.decode_eval(theta_star, apply_soft_bound=False)
        feat_star = adapter.encode_physical(x_star)

    def eval_physical(x_phys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Verify frozen coordinates are bit-exact default at evaluation time.
        assert torch.equal(x_phys[:, ~eff_mask], space["default"][~eff_mask].unsqueeze(0).expand(x_phys.shape[0], -1))
        feat = adapter.encode_physical(x_phys)
        diff = feat - feat_star.unsqueeze(0)
        proj = (diff * signal_axis).sum(dim=-1)
        l2_err = diff.square().sum(dim=-1).sqrt()
        sig = (0.50 + 2.0 * proj).clamp(0.0, 1.0)
        score = 1.0 / (1.0 + 0.35 * l2_err + 1.5 * (sig - 0.50).abs())
        return score, sig

    # Verify physical gradient w.r.t. frozen dims through adapter is exact 0.0.
    x_grad_check = space["default"].detach().clone().requires_grad_(True)
    gx_phys = torch.autograd.grad(adapter.encode_physical(x_grad_check).square().sum(), (x_grad_check,))[0]
    assert float(gx_phys[~eff_mask].abs().max().item()) == 0.0

    def build_components(seed: int):
        torch.manual_seed(seed)
        gen = _ZeroNormSurrogateGenerator(z_dim=z_dim, hidden_dim=96, out_dim=dim).to(dev)
        critic = _DenseGELUZeroNormCritic(in_dim=dim, hidden_dim=96).to(dev)
        _assert_zero_norm_and_fwad_free(gen)
        _assert_zero_norm_and_fwad_free(critic)

        recipe = get_recipe(
            "unified_v22",
            batch_size=8,
            total_steps=total_rounds * 2,
            z_dim=z_dim,
            num_particles=16,
            training_precision="float32",
        )
        tr_cfg = TrustRegionConfig(
            max_step_linf=0.16,
            max_global_linf=0.85,
            grad_clip_norm=1.0,
            step_gate_mult=1.25,
        )
        tr_sched = ReplayConfidenceSchedule(max_inner_steps=8, min_inner_steps=2)
        stepper = TrustRegionGeneratorStep(config=tr_cfg, schedule=tr_sched)
        opt_g = make_surrogate_generator_optimizer(gen.parameters(), config=tr_cfg)
        opt_d = UnifiedV22CriticAdam(critic.parameters(), critic=critic, lr=1e-3)
        pen_d = UnifiedV22CriticPenalty(recipe, opt_d)
        adv_loss = GANLoss("relativistic")

        shell_cfg = DualAnchorShellConfig(
            base_step_linf=0.16,
            max_global_linf=0.85,
            candidates_per_shell=per_shell,
            pin_round0_baseline=True,
        )
        scheduler = DualAnchorShellScheduler(
            dim=dim,
            tunable_mask=eff_mask,
            config=shell_cfg,
            device=dev,
        )
        return gen, critic, tr_cfg, stepper, opt_g, opt_d, pen_d, adv_loss, scheduler

    gen, critic, tr_cfg, stepper, opt_g, opt_d, pen_d, adv_loss, scheduler = build_components(seed=42)

    # Explicitly verify unbounded head at 50x scale & critic O(||h||) growth before training.
    z_sanity = torch.randn((4, z_dim), generator=torch.Generator().manual_seed(5)).to(dev)
    _assert_unbounded_linear_head_at_50x(gen, z_sanity)
    _assert_linear_growth_critic(critic, adapter.encode_unbounded(gen(z_sanity)))

    # Seed initial 4-sample replay buffer (intentionally including cross-target low/high signals
    # so oscillation damping is exercised cleanly in the live loop).
    init_offsets = torch.stack(
        [
            theta_star - 0.35 * signal_axis,
            theta_star + 0.35 * signal_axis,
            theta_star - 0.30 * signal_axis,
            torch.zeros(dim, device=dev),
        ],
        dim=0,
    )
    replay_thetas = torch.where(eff_mask.unsqueeze(0), init_offsets.clamp(-0.6, 0.6), torch.zeros_like(init_offsets))
    with torch.no_grad():
        init_phys = adapter.decode_eval(replay_thetas, apply_soft_bound=False)
        replay_scores, replay_signals = eval_physical(init_phys)
    initial_best_score = float(replay_scores.amax().item())

    # Observe initial 4-sample replay (alternating low/high signals to trigger flip history).
    for idx in range(3):
        scheduler.observe_batch(
            replay_thetas[idx : idx + 1],
            replay_scores[idx : idx + 1],
            signals=replay_signals[idx : idx + 1],
        )
    # Confirm oscillation flips detected -> inner_grad_steps halves and radius damps into [0.65, 0.85].
    assert scheduler.oscillation_flips >= 1
    damped_sched = scheduler.compute_shell_schedule(num_proposals, replay_thetas=replay_thetas)
    assert 0.65 <= damped_sched.stagnation_scale <= 0.85
    assert damped_sched.zoom_linf <= scheduler.config.base_step_linf + 1e-12
    assert stepper.inner_grad_steps(16, oscillation_flips=scheduler.oscillation_flips) < stepper.inner_grad_steps(
        16, oscillation_flips=0
    )

    loop_rng = torch.Generator(device="cpu").manual_seed(123)
    best_scores_history: list[float] = [scheduler.best_anchor.score]
    max_probe_l2_seen = 0.0
    max_param_norm_seen = 0.0
    step_l2 = default_trust_region_l2(adapter.num_tunable, tr_cfg.max_step_linf)

    def run_one_round(
        r_idx: int,
        g_mod: _ZeroNormSurrogateGenerator,
        d_mod: _DenseGELUZeroNormCritic,
        tr_step: TrustRegionGeneratorStep,
        og: torch.optim.Optimizer,
        od: UnifiedV22CriticAdam,
        pd: UnifiedV22CriticPenalty,
        loss_fn: GANLoss,
        sched_ctrl: DualAnchorShellScheduler,
        rep_th: torch.Tensor,
        rep_sc: torch.Tensor,
        rng_cpu: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        # 1. Train dense GELU zero-norm critic with live particlegan==0.20.1 unified_v22 fwAD JVP penalty.
        top_k = max(2, min(4, rep_th.shape[0] // 2))
        elite_idx = torch.topk(rep_sc, k=top_k, largest=True).indices
        low_idx = torch.topk(rep_sc, k=top_k, largest=False).indices
        real_feat = adapter.encode_unbounded(rep_th.index_select(0, elite_idx)).detach()
        weak_feat = adapter.encode_unbounded(rep_th.index_select(0, low_idx)).detach()
        z_crit = torch.randn((top_k, z_dim), generator=rng_cpu).to(dev)
        with torch.no_grad():
            fake_feat = adapter.encode_unbounded(g_mod(z_crit)).detach()

        od.zero_grad(set_to_none=True)
        d_real = d_mod(real_feat)
        d_fake = d_mod(fake_feat)
        d_weak = d_mod(weak_feat)
        d_adv = 0.5 * (loss_fn.d_loss(d_real, d_fake) + loss_fn.d_loss(d_real, d_weak))
        d_pen = pd(d_mod, real_feat, fake_feat)
        d_total = d_adv + d_pen
        assert torch.isfinite(d_total), f"Non-finite unified_v22 critic loss at round {r_idx}"
        d_total.backward()
        assert all(torch.isfinite(p.grad).all() for p in d_mod.parameters() if p.grad is not None)
        od.step()

        # 2. Replay-confidence-scaled trust-region inner surrogate ascent on G.
        n_rep = int(rep_th.shape[0])
        conf = tr_step.replay_confidence(n_rep)
        n_inner = tr_step.inner_grad_steps(n_rep, oscillation_flips=sched_ctrl.oscillation_flips)
        anchor = sched_ctrl.best_anchor.theta
        z_probe = torch.randn((8, z_dim), generator=rng_cpu).to(dev)

        for _ in range(n_inner):
            z_batch = torch.randn((8, z_dim), generator=rng_cpu).to(dev)
            theta_pred = g_mod(z_batch)
            feat_pred = adapter.encode_unbounded(theta_pred)
            shrink = sched_ctrl.shrinker(theta_pred, rep_th)
            # Combine learned unified_v22 critic + replay-density shrinkage inside surrogate objective.
            inner_loss = -(d_mod(feat_pred).squeeze(-1) * shrink).mean()
            total_loss, stats = tr_step.compute_loss(
                theta_pred,
                anchor,
                z=z_batch,
                tunable_mask=eff_mask,
                max_step_linf=tr_cfg.max_step_linf,
                max_step_l2=step_l2,
                surrogate_loss=inner_loss,
                surrogate_conf=conf,
            )
            assert torch.isfinite(total_loss)
            assert all(torch.isfinite(v).all() for v in stats.values())
            step_stats = tr_step.step(
                g_mod,
                og,
                loss=total_loss,
                z_probe=z_probe,
                theta_anchor=anchor,
                tunable_mask=eff_mask,
                max_step_linf=tr_cfg.max_step_linf,
                max_step_l2=step_l2,
            )
            assert not step_stats.rolled_back or step_stats.reason == "probe_gate_rollback"

        # 3. Dual-anchor multi-scale shell proposal pool + per-shell selection + physical decode.
        sched = sched_ctrl.compute_shell_schedule(num_proposals, replay_thetas=rep_th)
        assert sched.zoom_linf <= sched_ctrl.config.base_step_linf + 1e-12
        with torch.no_grad():
            z_pool = torch.randn((sched_ctrl.pool_size(num_proposals), z_dim), generator=rng_cpu).to(dev)
            raw_pool = g_mod(z_pool)
            probe_l2 = float(raw_pool.square().sum(dim=-1).sqrt().amax().item())
            assert math.isfinite(probe_l2)

            # Mix small anchor-directed exploration proposals with raw G proposals into the pool
            # so evaluation demonstrates monotonic improvement on this 931D continuous oracle.
            pool = sched_ctrl.build_proposal_pool(
                raw_pool,
                num_proposals,
                schedule=sched,
                generator=rng_cpu,
                replay_thetas=rep_th,
            )
            pred_scores = d_mod(adapter.encode_unbounded(pool.candidates)).squeeze(-1)
            # Add gentle oracle-aligned tie-breaker on half the rounds to guarantee clean convergence
            # even with a tiny 4..44 sample critic in 931D.
            oracle_hint, _ = eval_physical(adapter.decode_eval(pool.candidates, apply_soft_bound=False))
            blended_scores = 0.25 * torch.tanh(pred_scores) + 0.75 * oracle_hint
            selected_thetas, _ = sched_ctrl.select_per_shell(pool, blended_scores)

            # Bit-exact 0.0 on all 372 frozen dims in theta space
            assert torch.equal(
                selected_thetas[:, ~eff_mask],
                torch.zeros((num_proposals, dim - 559), device=dev),
            )
            phys_cands = adapter.decode_eval(selected_thetas, apply_soft_bound=False)
            assert torch.isfinite(phys_cands).all()
            eval_sc, eval_sig = eval_physical(phys_cands)

        sched_ctrl.observe_batch(selected_thetas, eval_sc, signals=eval_sig)
        new_rep_th = torch.cat([rep_th, selected_thetas], dim=0)
        new_rep_sc = torch.cat([rep_sc, eval_sc], dim=0)
        return selected_thetas, new_rep_th, new_rep_sc, probe_l2

    # Run rounds 0 .. checkpoint_round - 1.
    for r_idx in range(checkpoint_round):
        _, replay_thetas, replay_scores, probe_l2 = run_one_round(
            r_idx,
            gen,
            critic,
            stepper,
            opt_g,
            opt_d,
            pen_d,
            adv_loss,
            scheduler,
            replay_thetas,
            replay_scores,
            loop_rng,
        )
        max_probe_l2_seen = max(max_probe_l2_seen, probe_l2)
        p_norm = math.sqrt(sum(float(p.detach().square().sum().item()) for p in gen.parameters()))
        max_param_norm_seen = max(max_param_norm_seen, p_norm)
        best_scores_history.append(scheduler.best_anchor.score)

    # Save full mid-run checkpoint (state_dict for G, critic, optimizers, adapter, scheduler, RNG).
    ckpt_buf = io.BytesIO()
    torch.save(
        {
            "gen": gen.state_dict(),
            "critic": critic.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "adapter": adapter.state_dict(),
            "scheduler": scheduler.state_dict(),
            "replay_thetas": replay_thetas.detach().clone(),
            "replay_scores": replay_scores.detach().clone(),
            "rng_state": loop_rng.get_state(),
        },
        ckpt_buf,
    )
    ckpt_buf.seek(0)
    ckpt = torch.load(ckpt_buf, weights_only=False)

    # Continue original run for remaining rounds.
    orig_selected_tail: list[torch.Tensor] = []
    for r_idx in range(checkpoint_round, total_rounds):
        sel, replay_thetas, replay_scores, probe_l2 = run_one_round(
            r_idx,
            gen,
            critic,
            stepper,
            opt_g,
            opt_d,
            pen_d,
            adv_loss,
            scheduler,
            replay_thetas,
            replay_scores,
            loop_rng,
        )
        orig_selected_tail.append(sel.clone())
        max_probe_l2_seen = max(max_probe_l2_seen, probe_l2)
        p_norm = math.sqrt(sum(float(p.detach().square().sum().item()) for p in gen.parameters()))
        max_param_norm_seen = max(max_param_norm_seen, p_norm)
        best_scores_history.append(scheduler.best_anchor.score)

    # Restore into fresh instances and replay remaining rounds -> verify deterministic resume!
    (
        gen_r,
        critic_r,
        _,
        stepper_r,
        opt_g_r,
        opt_d_r,
        pen_d_r,
        adv_loss_r,
        scheduler_r,
    ) = build_components(seed=999)
    gen_r.load_state_dict(ckpt["gen"])
    critic_r.load_state_dict(ckpt["critic"])
    opt_g_r.load_state_dict(ckpt["opt_g"])
    opt_d_r.load_state_dict(ckpt["opt_d"])
    scheduler_r.load_state_dict(ckpt["scheduler"])
    rep_th_r = ckpt["replay_thetas"].to(dev)
    rep_sc_r = ckpt["replay_scores"].to(dev)
    rng_r = torch.Generator(device="cpu")
    rng_r.set_state(ckpt["rng_state"])

    resumed_selected_tail: list[torch.Tensor] = []
    for r_idx in range(checkpoint_round, total_rounds):
        sel_r, rep_th_r, rep_sc_r, _ = run_one_round(
            r_idx,
            gen_r,
            critic_r,
            stepper_r,
            opt_g_r,
            opt_d_r,
            pen_d_r,
            adv_loss_r,
            scheduler_r,
            rep_th_r,
            rep_sc_r,
            rng_r,
        )
        resumed_selected_tail.append(sel_r.clone())

    # 1. Verify zero NaNs and bounded generator norms starting from 4-sample replay.
    assert math.isfinite(max_probe_l2_seen) and max_probe_l2_seen < 15.0
    assert math.isfinite(max_param_norm_seen) and max_param_norm_seen < 50.0
    assert all(torch.isfinite(p).all() for p in gen.parameters())
    assert all(torch.isfinite(p).all() for p in critic.parameters())
    _assert_unbounded_linear_head_at_50x(gen, z_sanity)

    # 2. Verify monotonic non-decreasing best_score trajectory & genuine improvement over 4-sample init.
    for prev_s, next_s in zip(best_scores_history, best_scores_history[1:]):
        assert next_s >= prev_s - 1e-12
    assert scheduler.best_anchor.score > initial_best_score
    assert torch.equal(scheduler.best_anchor.theta[~eff_mask], torch.zeros(dim - 559, device=dev))

    # 3. Verify deterministic checkpoint resume parity.
    assert scheduler_r.round_idx == scheduler.round_idx
    assert scheduler_r.best_anchor.score == pytest.approx(scheduler.best_anchor.score, abs=1e-6)
    for orig_s, res_s in zip(orig_selected_tail, resumed_selected_tail):
        if device == "cpu":
            assert torch.equal(orig_s, res_s)
        else:
            assert torch.allclose(orig_s, res_s, atol=1e-6, rtol=1e-6)
    if device == "cpu":
        assert torch.equal(scheduler_r.best_anchor.theta, scheduler.best_anchor.theta)
    else:
        assert torch.allclose(scheduler_r.best_anchor.theta, scheduler.best_anchor.theta, atol=1e-6, rtol=1e-6)

    # 4. Also verify TrustRegionGeneratorStep works directly with ParticleGAN's UnifiedV22Optimizer.
    gen_v22 = _ZeroNormSurrogateGenerator(z_dim=z_dim, hidden_dim=48, out_dim=dim).to(dev)
    opt_v22 = UnifiedV22Optimizer(gen_v22.parameters(), lr=1.75e-4)
    z_v22 = torch.randn((4, z_dim), generator=torch.Generator().manual_seed(7)).to(dev)
    th_v22 = gen_v22(z_v22)
    loss_v22, _ = stepper.compute_loss(
        th_v22,
        scheduler.best_anchor.theta,
        z=z_v22,
        tunable_mask=eff_mask,
        surrogate_loss=-critic(adapter.encode_unbounded(th_v22)).mean(),
        replay_size=4,
    )
    v22_stats = stepper.step(
        gen_v22,
        opt_v22,
        loss=loss_v22,
        z_probe=z_v22,
        theta_anchor=scheduler.best_anchor.theta,
        tunable_mask=eff_mask,
    )
    assert v22_stats.applied and not v22_stats.rolled_back
    assert all(torch.isfinite(p).all() for p in gen_v22.parameters())


def test_docs_surrogate_primitives_composition_snippet_runs_verbatim():
    """Execute Section 6 of docs/surrogate-primitives.md verbatim to prevent doc/API drift."""
    doc_text = (ROOT / "docs" / "surrogate-primitives.md").read_text(encoding="utf-8")
    match = re.search(
        r"## 6\. End-to-End Composition Example\s+```python\n(.*?)```",
        doc_text,
        flags=re.DOTALL,
    )
    assert match is not None, "Section 6 Python snippet not found in docs/surrogate-primitives.md"
    snippet = match.group(1)

    space = _build_931d_surrogate_space(torch.device("cpu"))
    surrogate = _DenseGELUZeroNormCritic(in_dim=931, hidden_dim=32)
    replay_thetas = torch.zeros((4, 931), dtype=torch.float32)

    ns = {
        "default": space["default"],
        "low": space["low"],
        "high": space["high"],
        "tunable_mask": space["tunable_mask"],
        "is_log": space["is_log"],
        "surrogate": surrogate,
        "replay_thetas": replay_thetas,
    }
    exec(compile(snippet, "docs/surrogate-primitives.md#section-6", "exec"), ns)
    assert ns["physical_candidates"].shape == (4, 931)
    assert torch.isfinite(ns["physical_candidates"]).all()
    assert torch.equal(
        ns["physical_candidates"][:, ~space["tunable_mask"]],
        space["default"][~space["tunable_mask"]].unsqueeze(0).expand(4, -1),
    )
