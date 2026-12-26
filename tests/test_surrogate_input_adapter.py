"""Unit and FP64 fwAD parity tests for ``particlestream.surrogate_input_adapter``."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD

from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode

from particlestream.surrogate_input_adapter import (
    MaskedDeltaAdapterConfig,
    MaskedDeltaParamAdapter,
    align_onesided_bounds,
    center_masked_deltas,
)


ROOT = Path(__file__).resolve().parents[1]
ADAPTER_MODULE_PATH = ROOT / "particlestream" / "surrogate_input_adapter.py"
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
    "SiLU",
    "silu",
    "softmax",
    "log_softmax",
    "layer_norm",
    "rms_norm",
    "batch_norm",
    "group_norm",
    "instance_norm",
    "normalize",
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


def _make_hard_labor_931_spec(
    *,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    seed: int = 2026,
) -> dict[str, torch.Tensor]:
    """Synthetic 931-dim parameter spec matching Hard Labor geometry.

    Layout (total K = 931):
      - [0:372]   : 372 explicitly frozen dims (``tunable_mask=False``), spanning
                    zero-cost and high-magnitude physical values (0..5000).
      - [372:384] : 12 degenerate dims with ``tunable_mask=True`` that must be
                    auto-frozen (6 with ``high == low``, 4 with ``high < low``,
                    2 with non-finite bounds/defaults).
      - [384:404] : 20 lower-anchored (``default == low``) tunable dims (10 log, 10 linear).
      - [404:424] : 20 upper-anchored (``default == high``) tunable dims (10 log, 10 linear).
      - [424:874] : 450 two-sided log tunable dims (strictly positive ranges).
      - [874:931] : 57 two-sided linear tunable dims (mixed positive & signed ranges).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    k = 931

    default = torch.empty(k, dtype=torch.float64)
    low = torch.empty(k, dtype=torch.float64)
    high = torch.empty(k, dtype=torch.float64)
    tunable_mask = torch.ones(k, dtype=torch.bool)
    is_log = torch.zeros(k, dtype=torch.bool)

    # 372 explicitly frozen dims (includes zero values and large magnitudes up to ~5000).
    tunable_mask[:372] = False
    frozen_vals = torch.exp(torch.rand(372, generator=gen, dtype=torch.float64) * 7.5 + 1.0)
    frozen_vals[:40] = 0.0
    default[:372] = frozen_vals
    low[:372] = torch.clamp_min(frozen_vals * 0.5, 0.0)
    high[:372] = frozen_vals * 2.0 + 1.0
    is_log[40:250] = True

    # 12 degenerate dims marked tunable=True -> must auto-freeze.
    # 6 equal bounds (high == low)
    default[372:378] = torch.tensor([0.0, 1.0, 10.0, 50.0, 100.0, 500.0], dtype=torch.float64)
    low[372:378] = default[372:378]
    high[372:378] = default[372:378]
    is_log[373:376] = True
    # 4 inverted bounds (high < low)
    low[378:382] = torch.tensor([10.0, 5.0, 20.0, 1.0], dtype=torch.float64)
    high[378:382] = torch.tensor([2.0, 1.0, 19.0, 0.5], dtype=torch.float64)
    default[378:382] = torch.tensor([6.0, 3.0, 19.5, 0.75], dtype=torch.float64)
    is_log[378:380] = True
    # 2 non-finite bounds/defaults
    low[382] = float("nan")
    high[382] = 10.0
    default[382] = 5.0
    low[383] = 1.0
    high[383] = float("inf")
    default[383] = 5.0

    # 20 lower-anchored tunable dims (default == low): 10 log + 10 linear.
    lo_log = torch.exp(torch.rand(10, generator=gen, dtype=torch.float64) * 4.0 + 0.5)
    hi_log = lo_log * (2.0 + torch.rand(10, generator=gen, dtype=torch.float64) * 6.0)
    low[384:394] = lo_log
    default[384:394] = lo_log
    high[384:394] = hi_log
    is_log[384:394] = True

    lo_lin = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0, -10.0, 25.0, 100.0], dtype=torch.float64)
    hi_lin = lo_lin + torch.tensor([10.0, 25.0, 50.0, 100.0, 250.0, 20.0, 80.0, 40.0, 200.0, 500.0], dtype=torch.float64)
    low[394:404] = lo_lin
    default[394:404] = lo_lin
    high[394:404] = hi_lin
    is_log[394:404] = False

    # 20 upper-anchored tunable dims (default == high): 10 log + 10 linear.
    lo_u_log = torch.exp(torch.rand(10, generator=gen, dtype=torch.float64) * 3.5 + 0.5)
    hi_u_log = lo_u_log * (2.5 + torch.rand(10, generator=gen, dtype=torch.float64) * 5.0)
    low[404:414] = lo_u_log
    high[404:414] = hi_u_log
    default[404:414] = hi_u_log
    is_log[404:414] = True

    lo_u_lin = torch.tensor([-20.0, 0.0, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0], dtype=torch.float64)
    hi_u_lin = lo_u_lin + torch.tensor([20.0, 30.0, 49.0, 95.0, 90.0, 180.0, 250.0, 400.0, 800.0, 1500.0], dtype=torch.float64)
    low[414:424] = lo_u_lin
    high[414:424] = hi_u_lin
    default[414:424] = hi_u_lin
    is_log[414:424] = False

    # 450 two-sided log tunable dims (high-magnitude realistic ranges so raw asinh has huge baseline energy).
    n_log2 = 450
    df_log2 = torch.exp(torch.rand(n_log2, generator=gen, dtype=torch.float64) * 5.0 + 2.0)
    low_mult = 0.25 + torch.rand(n_log2, generator=gen, dtype=torch.float64) * 0.45
    high_mult = 1.5 + torch.rand(n_log2, generator=gen, dtype=torch.float64) * 3.5
    default[424:874] = df_log2
    low[424:874] = df_log2 * low_mult
    high[424:874] = df_log2 * high_mult
    is_log[424:874] = True

    # 57 two-sided linear tunable dims (bounds proportional to scale, matching real linear specs).
    n_lin2 = 57
    df_lin2 = torch.rand(n_lin2, generator=gen, dtype=torch.float64) * 300.0 + 20.0
    df_lin2[:10] = torch.linspace(-15.0, 15.0, 10, dtype=torch.float64)
    span_lo = (0.35 + torch.rand(n_lin2, generator=gen, dtype=torch.float64) * 0.50) * df_lin2.abs() + 5.0
    span_hi = (0.40 + torch.rand(n_lin2, generator=gen, dtype=torch.float64) * 0.80) * df_lin2.abs() + 10.0
    default[874:931] = df_lin2
    low[874:931] = df_lin2 - span_lo
    high[874:931] = df_lin2 + span_hi
    is_log[874:931] = False

    dev = torch.device(device)
    return {
        "default": default.to(device=dev, dtype=dtype),
        "low": low.to(device=dev, dtype=dtype),
        "high": high.to(device=dev, dtype=dtype),
        "tunable_mask": tunable_mask.to(device=dev),
        "is_log": is_log.to(device=dev),
    }


def _check_fwad_revad_parity_fp64(
    fn,
    primal: torch.Tensor,
    tangent: torch.Tensor,
    *,
    tol: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assert FP64 forward-mode AD and reverse-mode AD JVP agree within ``tol``."""
    assert primal.dtype == torch.float64
    assert tangent.dtype == torch.float64

    x_rev = primal.detach().clone().requires_grad_(True)
    y_rev = fn(x_rev)
    weight = torch.randn_like(y_rev)
    (grad_x,) = torch.autograd.grad((y_rev * weight).sum(), (x_rev,))
    jvp_rev = (grad_x * tangent).sum()

    with fwAD.dual_level():
        dual_x = fwAD.make_dual(primal.detach().clone(), tangent.detach().clone())
        dual_y = fn(dual_x)
        y_fwd, dy_fwd = fwAD.unpack_dual(dual_y)

    if dy_fwd is None:
        dy_fwd = torch.zeros_like(y_fwd)
    jvp_fwd = (dy_fwd * weight).sum()

    assert torch.isfinite(y_fwd).all()
    assert torch.isfinite(dy_fwd).all()
    assert torch.isfinite(grad_x).all()
    primal_err = float((y_fwd - y_rev.detach()).abs().max().item())
    jvp_err = float((jvp_fwd - jvp_rev).abs().item())
    assert primal_err < tol, f"FP64 primal mismatch: {primal_err:.3e}"
    assert jvp_err < tol, f"FP64 fwAD vs revAD JVP mismatch: {jvp_err:.3e} >= {tol:.3e}"
    return dy_fwd, grad_x


def test_hard_labor_931_baseline_energy_and_exact_zero_centering():
    spec = _make_hard_labor_931_spec(dtype=torch.float32)
    for asinh_compression in (False, True):
        cfg = MaskedDeltaAdapterConfig(asinh_compression=asinh_compression)
        adapter = MaskedDeltaParamAdapter(
            spec["default"],
            spec["low"],
            spec["high"],
            tunable_mask=spec["tunable_mask"],
            is_log=spec["is_log"],
            config=cfg,
        )
        assert adapter.dim == 931
        # 372 explicitly frozen + 12 degenerate auto-frozen = 384 frozen, 547 tunable
        assert adapter.num_frozen == 384
        assert adapter.num_tunable == 547
        assert adapter.num_lower_anchored == 20
        assert adapter.num_upper_anchored == 20

        # Baseline maps to exact 0.0 (1D and batched)
        y_base_1d = adapter.encode_physical(spec["default"])
        assert y_base_1d.shape == (931,)
        assert torch.equal(y_base_1d, torch.zeros_like(y_base_1d))

        x_base_batch = spec["default"].unsqueeze(0).expand(4, -1)
        y_base_batch = adapter.encode_physical(x_base_batch)
        assert y_base_batch.shape == (4, 931)
        assert torch.equal(y_base_batch, torch.zeros_like(y_base_batch))

        # Zero theta maps to exact 0.0
        y_zero_theta = adapter(torch.zeros((4, 931), dtype=torch.float32))
        assert torch.equal(y_zero_theta, torch.zeros_like(y_zero_theta))

        # +-0.05 normalized perturbations: centered baseline energy is 0.0 vs >98% raw asinh
        gen = torch.Generator().manual_seed(7)
        theta_small = (torch.rand((16, 931), generator=gen) * 2.0 - 1.0) * 0.05
        x_pert = adapter.decode_eval(theta_small, apply_soft_bound=False)
        diag = adapter.baseline_energy_ratio(spec["default"], x_pert)
        assert diag["centered_baseline_energy"] == 0.0
        assert diag["centered_baseline_ratio"] == 0.0
        assert diag["centered_delta_energy"] > 0.0
        assert diag["raw_baseline_ratio"] > 0.98, f"Expected >0.98 raw baseline ratio, got {diag}"


def test_frozen_and_degenerate_dims_exact_zero_and_bit_exact_decode():
    spec = _make_hard_labor_931_spec(dtype=torch.float32)
    adapter = MaskedDeltaParamAdapter(
        spec["default"],
        spec["low"],
        spec["high"],
        tunable_mask=spec["tunable_mask"],
        is_log=spec["is_log"],
    )
    frozen_mask = ~adapter.effective_mask
    assert int(frozen_mask.sum().item()) == 384

    # Corrupt frozen coordinates in physical space (including huge values and NaN).
    x = spec["default"].unsqueeze(0).repeat(3, 1).requires_grad_(True)
    with torch.no_grad():
        x_corrupt = x.clone()
        x_corrupt[:, frozen_mask] = 1e6
        x_corrupt[0, 0] = float("nan")
        x_corrupt[1, 372] = -999.0
    x_corrupt.requires_grad_(True)

    y_phys = adapter.encode_physical(x_corrupt)
    assert torch.isfinite(y_phys).all()
    assert torch.equal(y_phys[:, frozen_mask], torch.zeros_like(y_phys[:, frozen_mask]))
    y_phys.square().sum().backward()
    assert torch.isfinite(x_corrupt.grad).all()
    assert torch.equal(x_corrupt.grad[:, frozen_mask], torch.zeros_like(x_corrupt.grad[:, frozen_mask]))

    # Corrupt frozen coordinates in unbounded theta space.
    theta = torch.randn((5, 931), dtype=torch.float32, requires_grad=True)
    y_unb = adapter.encode_unbounded(theta)
    assert torch.isfinite(y_unb).all()
    assert torch.equal(y_unb[:, frozen_mask], torch.zeros_like(y_unb[:, frozen_mask]))
    y_unb.sum().backward()
    assert torch.isfinite(theta.grad).all()
    assert torch.equal(theta.grad[:, frozen_mask], torch.zeros_like(theta.grad[:, frozen_mask]))

    # decode_eval restores bit-exact default on every frozen dim (including NaN-safe check).
    decoded = adapter.decode_eval(theta.detach(), apply_soft_bound=True)
    assert torch.equal(decoded[:, frozen_mask], spec["default"][frozen_mask].unsqueeze(0).expand(5, -1))
    # All effective tunable dims are strictly finite and inside [low, high].
    eff = adapter.effective_mask
    assert torch.isfinite(decoded[:, eff]).all()
    assert (decoded[:, eff] >= spec["low"][eff]).all()
    assert (decoded[:, eff] <= spec["high"][eff]).all()


@pytest.mark.parametrize("asinh_compression", [False, True])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.float64, 1e-12)])
def test_encode_unbounded_vs_encode_physical_decode_eval_parity_931(
    asinh_compression: bool,
    dtype: torch.dtype,
    tol: float,
):
    spec = _make_hard_labor_931_spec(dtype=dtype)
    cfg = MaskedDeltaAdapterConfig(
        output_scale=4.0,
        asinh_compression=asinh_compression,
        soft_bound="tanh",
    )
    adapter = MaskedDeltaParamAdapter(
        spec["default"],
        spec["low"],
        spec["high"],
        tunable_mask=spec["tunable_mask"],
        is_log=spec["is_log"],
        config=cfg,
    )

    gen = torch.Generator().manual_seed(123)
    theta = torch.randn((12, 931), generator=gen, dtype=dtype) * 1.5
    # Explicitly test exact zero row and extreme positive/negative rows across all 931 dims.
    theta[0].zero_()
    theta[1].fill_(3.0)
    theta[2].fill_(-3.0)

    y_unbounded = adapter.encode_unbounded(theta)
    x_decoded = adapter.decode_eval(theta, apply_soft_bound=True)
    y_roundtrip = adapter.encode_physical(x_decoded)

    max_err = float((y_unbounded - y_roundtrip).abs().max().item())
    assert max_err < tol, (
        f"Parity failed (dtype={dtype}, asinh={asinh_compression}): "
        f"max_err={max_err:.3e} >= {tol:.3e}"
    )

    # forward() delegates identically to encode_unbounded()
    assert torch.equal(adapter(theta), y_unbounded)

    # Functional helper center_masked_deltas matches encode_physical bit-for-bit
    y_func = center_masked_deltas(
        x_decoded,
        spec["default"],
        spec["low"],
        spec["high"],
        is_log=spec["is_log"],
        tunable_mask=spec["tunable_mask"],
        output_scale=cfg.output_scale,
        asinh_compression=cfg.asinh_compression,
        eps=cfg.eps,
    )
    assert torch.equal(y_func, y_roundtrip)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 2e-6), (torch.float64, 1e-12)])
def test_soft_bound_none_parity_and_asinh_external_composition(dtype: torch.dtype, tol: float):
    spec = _make_hard_labor_931_spec(dtype=dtype)
    adapter_raw = MaskedDeltaParamAdapter(
        spec["default"],
        spec["low"],
        spec["high"],
        tunable_mask=spec["tunable_mask"],
        is_log=spec["is_log"],
        config=MaskedDeltaAdapterConfig(output_scale=4.0, asinh_compression=False, soft_bound="none"),
    )
    adapter_asinh = MaskedDeltaParamAdapter(
        spec["default"],
        spec["low"],
        spec["high"],
        tunable_mask=spec["tunable_mask"],
        is_log=spec["is_log"],
        config=MaskedDeltaAdapterConfig(output_scale=4.0, asinh_compression=True, soft_bound="none"),
    )

    gen = torch.Generator().manual_seed(42)
    theta = (torch.rand((6, 931), generator=gen, dtype=dtype) * 2.0 - 1.0) * 0.95
    theta[0].zero_()

    x_dec = adapter_raw.decode_eval(theta, apply_soft_bound=False)
    err_raw = float((adapter_raw.encode_unbounded(theta) - adapter_raw.encode_physical(x_dec)).abs().max().item())
    assert err_raw < tol

    # Applying external asinh(y) / output_scale to asinh_compression=False equals asinh_compression=True
    y_ext = torch.asinh(adapter_raw.encode_unbounded(theta)) / 4.0
    y_int = adapter_asinh.encode_unbounded(theta)
    assert float((y_ext - y_int).abs().max().item()) < (1e-14 if dtype == torch.float64 else 1e-6)


@pytest.mark.parametrize("soft_bound", ["tanh", "none"])
def test_asinh_compression_unit_jacobian_at_zero_fp64(soft_bound: str):
    spec = _make_hard_labor_931_spec(dtype=torch.float64)
    cfg = MaskedDeltaAdapterConfig(
        output_scale=4.0,
        asinh_compression=True,
        soft_bound=soft_bound,
    )
    adapter = MaskedDeltaParamAdapter(
        spec["default"],
        spec["low"],
        spec["high"],
        tunable_mask=spec["tunable_mask"],
        is_log=spec["is_log"],
        config=cfg,
    )

    theta_zero = torch.zeros(931, dtype=torch.float64, requires_grad=True)
    y = adapter.encode_unbounded(theta_zero)
    assert torch.equal(y, torch.zeros_like(y))
    (grad,) = torch.autograd.grad(y.sum(), (theta_zero,))

    eff = adapter.effective_mask
    # Exact unit Jacobian 1.0 on ALL effective tunable dims (including one-sided lower & upper!)
    max_jac_err = float((grad[eff] - 1.0).abs().max().item())
    assert max_jac_err < 1e-12, f"Unit Jacobian error at u=0: {max_jac_err:.3e}"
    assert torch.equal(grad[~eff], torch.zeros_like(grad[~eff]))

    # Check exact O(log) tail value at u = +1 on two-sided tunable dims
    if soft_bound == "none":
        ones = torch.ones(931, dtype=torch.float64)
        y_ones = adapter.encode_unbounded(ones)
        expected_tail = math.asinh(4.0) / 4.0
        two_sided = eff & ~adapter.upper_anchored_mask
        assert float((y_ones[two_sided] - expected_tail).abs().max().item()) < 1e-12


def test_align_onesided_bounds_behavior_and_exact_zero_subgradient():
    lower = torch.tensor([True, False, False, True], dtype=torch.bool)
    upper = torch.tensor([False, True, False, True], dtype=torch.bool)

    u_vals = torch.tensor([-0.5, 0.5, -0.5, 0.5], dtype=torch.float64)
    out = align_onesided_bounds(u_vals, lower_anchored_mask=lower, upper_anchored_mask=upper)
    assert torch.equal(out, torch.tensor([0.0, 0.0, -0.5, 0.0], dtype=torch.float64))

    u_valid = torch.tensor([0.4, -0.4, 0.4, -0.4], dtype=torch.float64)
    out_v = align_onesided_bounds(u_valid, lower_anchored_mask=lower, upper_anchored_mask=upper)
    assert torch.equal(out_v, torch.tensor([0.4, -0.4, 0.4, 0.0], dtype=torch.float64))

    # Exact u == 0.0 keeps unit subgradient 1.0 on lower/upper-anchored dims and 0.0 on both-anchored
    u_zero = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    y_zero = align_onesided_bounds(u_zero, lower_anchored_mask=lower, upper_anchored_mask=upper)
    (g_zero,) = torch.autograd.grad(y_zero.sum(), (u_zero,))
    assert torch.equal(g_zero, torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64))


def test_default_outside_bounds_and_out_of_range_physical_no_explosion():
    # Tunable dims with default < low or default > high should stay well-conditioned
    default = torch.tensor([-1.0, 15.0, 5.0, 0.0], dtype=torch.float64)
    low = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    high = torch.tensor([10.0, 10.0, 9.0, 10.0], dtype=torch.float64)
    adapter = MaskedDeltaParamAdapter(default, low, high)

    assert adapter.lower_anchored_mask.tolist() == [True, False, False, True]
    assert adapter.upper_anchored_mask.tolist() == [False, True, False, False]

    # Encoding baseline maps to exact 0.0 even when raw default sits outside [low, high]
    y_base = adapter.encode_physical(default)
    assert torch.equal(y_base, torch.zeros_like(y_base))

    # Out-of-bounds physical values on one-sided dims zero cleanly without 1e8 explosion
    x_oob = torch.tensor([-5.0, 25.0, 5.0, -3.0], dtype=torch.float64, requires_grad=True)
    y_oob = adapter.encode_physical(x_oob)
    assert torch.isfinite(y_oob).all()
    assert torch.equal(y_oob, torch.zeros_like(y_oob))
    y_oob.sum().backward()
    assert torch.isfinite(x_oob.grad).all()
    assert float(x_oob.grad.abs().max().item()) < 10.0

    # Parity still holds across all 4 dims
    theta = torch.tensor([-0.7, 0.7, 0.3, -0.4], dtype=torch.float64)
    y_u = adapter.encode_unbounded(theta)
    y_p = adapter.encode_physical(adapter.decode_eval(theta, apply_soft_bound=True))
    assert float((y_u - y_p).abs().max().item()) < 1e-12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("asinh_compression", [False, True])
@pytest.mark.parametrize("soft_bound", ["tanh", "none"])
def test_fp64_fwad_vs_revad_parity_encode_unbounded_interior_and_exact_zero(
    device: str,
    asinh_compression: bool,
    soft_bound: str,
):
    torch.manual_seed(17)
    spec = _make_hard_labor_931_spec(dtype=torch.float64, device=device)
    cfg = MaskedDeltaAdapterConfig(
        output_scale=4.0,
        asinh_compression=asinh_compression,
        soft_bound=soft_bound,
    )
    adapter = MaskedDeltaParamAdapter(
        spec["default"],
        spec["low"],
        spec["high"],
        tunable_mask=spec["tunable_mask"],
        is_log=spec["is_log"],
        config=cfg,
    ).to(device=device, dtype=torch.float64)

    # 1. Interior random batch across all 931 dims
    theta_int = torch.randn((4, 931), device=device, dtype=torch.float64) * 1.2
    tangent_int = torch.randn_like(theta_int)
    _check_fwad_revad_parity_fp64(adapter.encode_unbounded, theta_int, tangent_int, tol=1e-10)

    # 2. Exact theta == 0.0 on all 931 dims (including one-sided lower & upper bounds)
    #    with BOTH +1 and -1 tangents!
    theta_zero = torch.zeros((2, 931), device=device, dtype=torch.float64)
    for sign in (+1.0, -1.0):
        tangent = torch.full_like(theta_zero, sign)
        dy_fwd, grad_rev = _check_fwad_revad_parity_fp64(
            adapter.encode_unbounded, theta_zero, tangent, tol=1e-10
        )
        # Confirm non-zero subgradient at theta == 0.0 on one-sided bounds (no baseline stall)
        expected_slope = 1.0 if asinh_compression else cfg.output_scale
        onesided = adapter.lower_anchored_mask | adapter.upper_anchored_mask
        assert float((dy_fwd[:, onesided] - sign * expected_slope).abs().max().item()) < 1e-12
        assert torch.equal(dy_fwd[:, ~adapter.effective_mask], torch.zeros_like(dy_fwd[:, ~adapter.effective_mask]))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("asinh_compression", [False, True])
def test_fp64_fwad_vs_revad_parity_encode_physical_interior_and_exact_baseline(
    device: str,
    asinh_compression: bool,
):
    torch.manual_seed(29)
    spec = _make_hard_labor_931_spec(dtype=torch.float64, device=device)
    cfg = MaskedDeltaAdapterConfig(
        output_scale=4.0,
        asinh_compression=asinh_compression,
    )
    adapter = MaskedDeltaParamAdapter(
        spec["default"],
        spec["low"],
        spec["high"],
        tunable_mask=spec["tunable_mask"],
        is_log=spec["is_log"],
        config=cfg,
    ).to(device=device, dtype=torch.float64)

    # 1. Interior random physical points decoded from interior theta (including deep log low tail < 0.5*default)
    theta_sample = torch.randn((4, 931), device=device, dtype=torch.float64) * 0.6
    theta_sample[3].fill_(-1.8)
    x_int = adapter.decode_eval(theta_sample, apply_soft_bound=True)
    # Ensure exact interior on one-sided dims too
    x_int[:, adapter.lower_anchored_mask] = (
        spec["low"][adapter.lower_anchored_mask]
        + 0.25 * (spec["high"][adapter.lower_anchored_mask] - spec["low"][adapter.lower_anchored_mask])
    )
    x_int[:, adapter.upper_anchored_mask] = (
        spec["high"][adapter.upper_anchored_mask]
        - 0.25 * (spec["high"][adapter.upper_anchored_mask] - spec["low"][adapter.upper_anchored_mask])
    )
    t_int = torch.randn_like(x_int)
    _check_fwad_revad_parity_fp64(adapter.encode_physical, x_int, t_int, tol=1e-10)

    # Standalone align_onesided_bounds FP64 fwAD parity at exact 0.0 and interior points
    u_mix = torch.zeros((2, 931), device=device, dtype=torch.float64)
    u_mix[1] = torch.randn(931, device=device, dtype=torch.float64)
    for sign in (+1.0, -1.0):
        _check_fwad_revad_parity_fp64(
            lambda u_in: align_onesided_bounds(
                u_in,
                lower_anchored_mask=adapter.lower_anchored_mask,
                upper_anchored_mask=adapter.upper_anchored_mask,
            ),
            u_mix,
            torch.full_like(u_mix, sign),
            tol=1e-10,
        )

    # 2. Exact baseline x == default (including one-sided lower & upper bounds) with +1 and -1 tangents
    x_base = spec["default"].unsqueeze(0).expand(2, -1).clone()
    for sign in (+1.0, -1.0):
        t_base = torch.full_like(x_base, sign)
        dy_fwd, _ = _check_fwad_revad_parity_fp64(
            adapter.encode_physical, x_base, t_base, tol=1e-10
        )
        onesided = adapter.lower_anchored_mask | adapter.upper_anchored_mask
        assert (dy_fwd[:, onesided].abs() > 0.0).all()

    # 3. Functional center_masked_deltas standalone FP64 fwAD parity
    def fn_center(x_in: torch.Tensor) -> torch.Tensor:
        return center_masked_deltas(
            x_in,
            spec["default"],
            spec["low"],
            spec["high"],
            is_log=spec["is_log"],
            tunable_mask=spec["tunable_mask"],
            output_scale=cfg.output_scale,
            asinh_compression=cfg.asinh_compression,
            eps=cfg.eps,
        )

    _check_fwad_revad_parity_fp64(fn_center, x_int, t_int, tol=1e-10)


def test_zero_norm_fwad_contract_ast_and_runtime_invariants():
    # 1. Static AST audit
    source = ADAPTER_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ADAPTER_MODULE_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in FORBIDDEN_AST_SYMBOLS, f"Forbidden symbol {node.id!r}"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in FORBIDDEN_AST_SYMBOLS, f"Forbidden attribute {node.attr!r}"
            if node.attr in ("Sigmoid", "Tanh", "SiLU"):
                assert not (isinstance(node.value, ast.Name) and node.value.id == "nn"), (
                    f"Forbidden nn.{node.attr} module"
                )

    # 2. Runtime module audit
    spec = _make_hard_labor_931_spec(dtype=torch.float32)
    adapter = MaskedDeltaParamAdapter(
        spec["default"],
        spec["low"],
        spec["high"],
        tunable_mask=spec["tunable_mask"],
        is_log=spec["is_log"],
    )
    assert getattr(adapter, "_fwad_path_is_attn_free", False) is True
    assert _critic_needs_fwad_attn_mode(adapter) is False
    assert sum(p.numel() for p in adapter.parameters()) == 0
    for sub in adapter.modules():
        assert not isinstance(sub, FORBIDDEN_MODULE_TYPES), f"Forbidden submodule {type(sub).__name__}"

    # 3. Frozen buffers remain bit-identical across all calls
    before = {k: v.clone() for k, v in adapter.named_buffers()}
    theta = torch.randn((3, 931))
    _ = adapter.encode_unbounded(theta)
    x_dec = adapter.decode_eval(theta, apply_soft_bound=True)
    _ = adapter.encode_physical(x_dec)
    _ = adapter.baseline_energy_ratio(spec["default"], x_dec)
    for k, v in adapter.named_buffers():
        torch.testing.assert_close(v, before[k], rtol=0.0, atol=0.0, equal_nan=True)


def test_multidim_shapes_and_clamp_decode_toggle():
    spec = _make_hard_labor_931_spec(dtype=torch.float32)
    adapter = MaskedDeltaParamAdapter(
        spec["default"],
        spec["low"],
        spec["high"],
        tunable_mask=spec["tunable_mask"],
        is_log=spec["is_log"],
        config=MaskedDeltaAdapterConfig(clamp_decode=False),
    )
    theta_3d = torch.randn((2, 3, 931), dtype=torch.float32)
    y_3d = adapter.encode_unbounded(theta_3d)
    x_3d = adapter.decode_eval(theta_3d, apply_soft_bound=True)
    y_rt = adapter.encode_physical(x_3d)
    assert y_3d.shape == (2, 3, 931)
    assert x_3d.shape == (2, 3, 931)
    assert float((y_3d - y_rt).abs().max().item()) < 2e-6


def test_validation_errors():
    with pytest.raises(ValueError, match="output_scale"):
        MaskedDeltaAdapterConfig(output_scale=0.0)
    with pytest.raises(ValueError, match="soft_bound"):
        MaskedDeltaAdapterConfig(soft_bound="sigmoid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="eps"):
        MaskedDeltaAdapterConfig(eps=-1e-8)

    d = torch.tensor([1.0, 2.0])
    lo = torch.tensor([0.0, 1.0])
    hi = torch.tensor([2.0, 3.0])
    adapter = MaskedDeltaParamAdapter(d, lo, hi)

    with pytest.raises(ValueError, match="last dimension"):
        adapter.encode_unbounded(torch.zeros((2, 3)))
    with pytest.raises(ValueError, match="last dimension"):
        adapter.encode_physical(torch.zeros((2, 3)))
    with pytest.raises(ValueError, match="last dimension"):
        adapter.decode_eval(torch.zeros((2, 3)))
    with pytest.raises(ValueError, match="1D tensor"):
        MaskedDeltaParamAdapter(d.unsqueeze(0), lo, hi)
    with pytest.raises(ValueError, match="torch.bool"):
        MaskedDeltaParamAdapter(d, lo, hi, tunable_mask=torch.ones(2))
    with pytest.raises(ValueError, match="broadcast"):
        align_onesided_bounds(torch.zeros((2, 3)), lower_anchored_mask=torch.ones(4, dtype=torch.bool))
