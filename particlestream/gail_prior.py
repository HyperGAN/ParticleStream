"""Stabilized GAIL conditional prior with prioritized survival, bounded style bonus, and associative fast weights.

Adapts the converging control mechanisms of ``43.gailcart.py`` to strict single-arrival
(`batch_size=1`, `replay_policy="none"`) ParticleGAN world modeling:
1. Prioritized survival/reconstruction anchor paired with a bounded sigmoid critic
   style bonus ``1.0 + alpha * sigmoid(D)`` (replacing unbounded linear Hinge generator
   slopes so uncalibrated or saturated critic scores cannot destabilize valid trajectories).
2. Causal discounted return trace ``R_t = gamma * R_{t-1} + (1 - gamma) * r_t`` and running
   moment standardization into a bounded advantage gain ``1 + beta_A * tanh(A_{t-1})``.
3. Entropy-regularized categorical policy quantiles over observed context outcomes.
4. Detached recursive associative fast-weight operator ``M_assoc`` mapping homogeneous
   context vectors to latent feature expectations — via radial distance-gated blending,
   precision-weighted Mahalanobis spike-and-slab prototype transport, optional causally
   anchored two-pass Gram-Schmidt innovation subspaces, Matérn-3/2 kernel ridge regression
   over unquantized per-bucket latent means, Markov context-bypass regularization, and
   primal-dual polynomial Schedule-Free generator iterate averaging — without storing or
   replaying frames.
"""
from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F
from torch import nn

from .feature_prior import FeatureConditionalReconstruction
from .memory import is_wavepacket_frame, wavepacket_moments
from .transport import CompetitiveReconstruction


class GAILConditionalReconstruction(FeatureConditionalReconstruction):
    """Causal GAIL style-modulated posterior, return advantage, and associative fast weights."""

    additive_transform = True
    config_fields = FeatureConditionalReconstruction.config_fields + (
        "style_bonus_weight",
        "cancel_linear_gan",
        "return_discount",
        "advantage_scale",
        "policy_entropy_bonus",
        "assoc_ridge",
        "assoc_forgetting",
        "assoc_blend_scale",
        "assoc_max_blend",
        "spike_slab_scale",
        "covariance_ema",
        "covariance_eps",
        "variance_ratio_scale",
        "visit_shrinkage",
        "kernel_bandwidth",
        "context_bypass_weight",
        "subspace_dims",
        "subspace_abs_tol",
        "subspace_rel_tol",
        "subspace_nu0",
        "residual_kernel",
        "residual_bandwidth",
        "residual_ridge",
        "krr_capacity",
        "adaptive_bandwidth",
        "loo_calibrate",
        "loo_ridge_floor",
        "ood_support_gate",
        "local_regime_ridge",
        "subspace_jl_fill",
        "subspace_birth_debias",
        "consistent_fork_branch",
        "disc_gate_style",
        "sobolev_weight",
        "sobolev_sigma",
        "dirichlet_bypass_weight",
        "boundary_quartic_gain",
        "dirichlet_c_boost",
        "wavepacket_equiv_weight",
        "wavepacket_moment_weight",
        "wavepacket_mse_weight",
        "wavepacket_bypass_weight",
        "wavepacket_snr_scale",
        "wavepacket_shifts",
        "wavepacket_c_boost",
        "schedule_free_beta",
        "schedule_free_poly_k",
        "schedule_free_c_min",
        "gail_style_law",
        "gail_return_law",
        "assoc_extrapolation_law",
        "schedule_free_law",
    )

    def __new__(cls, *args, **kwargs):
        if cls is GAILConditionalReconstruction and kwargs.get("contraction_prior") is True:
            from .contraction_prior import CausalContractionPrior

            filtered = {k: v for k, v in kwargs.items() if k != "contraction_prior"}
            return CausalContractionPrior(*args, **filtered)
        if cls is GAILConditionalReconstruction and kwargs.get("hybrid_contraction_prior") is True:
            from .hybrid_contraction_prior import HybridCausalContractionPrior

            return object.__new__(HybridCausalContractionPrior)
        return super().__new__(cls)

    def __init__(
        self,
        generator,
        *,
        style_bonus_weight: float = 0.1,
        cancel_linear_gan: bool = True,
        return_discount: float = 0.99,
        advantage_scale: float = 0.25,
        policy_entropy_bonus: float = 0.01,
        assoc_ridge: float = 0.05,
        assoc_forgetting: float = 1.0,
        assoc_blend_scale: float = 0.25,
        assoc_max_blend: float = 1.0,
        spike_slab_scale: float = 0.0,
        covariance_ema: float = 0.05,
        covariance_eps: float = 1e-4,
        variance_ratio_scale: float = 0.15,
        visit_shrinkage: float = 0.25,
        kernel_bandwidth: float = 0.35,
        context_bypass_weight: float = 0.0,
        subspace_dims: int = 0,
        subspace_abs_tol: float = 0.008,
        subspace_rel_tol: float = 0.12,
        subspace_nu0: float = 0.10,
        residual_kernel: str = "none",
        residual_bandwidth: float = 1.15,
        residual_ridge: float = 0.06,
        krr_capacity: int = 0,
        adaptive_bandwidth: bool = False,
        loo_calibrate: bool = False,
        loo_ridge_floor: bool = False,
        ood_support_gate: bool = False,
        local_regime_ridge: float = 0.5,
        subspace_jl_fill: bool = False,
        subspace_birth_debias: bool = False,
        consistent_fork_branch: bool = False,
        disc_gate_style: bool = False,
        sobolev_weight: float = 0.0,
        sobolev_sigma: float = 1e-7,
        dirichlet_bypass_weight: float = 0.0,
        boundary_quartic_gain: float = 0.0,
        dirichlet_c_boost: float = 0.0,
        wavepacket_equiv_weight: float = 0.0,
        wavepacket_moment_weight: float = 0.0,
        wavepacket_mse_weight: float = 0.0,
        wavepacket_bypass_weight: float = 0.0,
        wavepacket_snr_scale: float = 1.0,
        wavepacket_shifts: int = 0,
        wavepacket_c_boost: float = 0.0,
        schedule_free_beta: float = 0.0,
        schedule_free_poly_k: float = 4.0,
        schedule_free_c_min: float = 0.0,
        **kwargs,
    ):
        if not isinstance(cancel_linear_gan, bool):
            raise ValueError("cancel_linear_gan must be a boolean")
        if not isinstance(subspace_birth_debias, bool):
            raise ValueError("subspace_birth_debias must be a boolean")
        if not isinstance(consistent_fork_branch, bool):
            raise ValueError("consistent_fork_branch must be a boolean")
        if not isinstance(disc_gate_style, bool):
            raise ValueError("disc_gate_style must be a boolean")
        if not isinstance(adaptive_bandwidth, bool):
            raise ValueError("adaptive_bandwidth must be a boolean")
        if not isinstance(loo_calibrate, bool):
            raise ValueError("loo_calibrate must be a boolean")
        if not isinstance(loo_ridge_floor, bool):
            raise ValueError("loo_ridge_floor must be a boolean")
        if not isinstance(ood_support_gate, bool):
            raise ValueError("ood_support_gate must be a boolean")
        if not isinstance(subspace_jl_fill, bool):
            raise ValueError("subspace_jl_fill must be a boolean")
        if type(subspace_dims) is not int or not 0 <= subspace_dims <= 64:
            raise ValueError("subspace_dims must be an integer in [0, 64]")
        if type(krr_capacity) is not int or not 0 <= krr_capacity <= 2048:
            raise ValueError("krr_capacity must be an integer in [0, 2048]")
        if type(wavepacket_shifts) is not int or not 0 <= wavepacket_shifts <= 14:
            raise ValueError("wavepacket_shifts must be an integer in [0, 14]")
        if residual_kernel not in ("none", "nw", "matern32_krr", "matern12_krr", "local_linear_regime"):
            raise ValueError(
                "residual_kernel must be 'none', 'nw', 'matern32_krr', 'matern12_krr', or 'local_linear_regime'"
            )
        if krr_capacity > 0 and residual_kernel not in ("matern32_krr", "matern12_krr", "local_linear_regime"):
            raise ValueError(
                "krr_capacity > 0 requires residual_kernel in ('matern32_krr', 'matern12_krr', 'local_linear_regime')"
            )
        if ood_support_gate and not loo_calibrate:
            raise ValueError("ood_support_gate requires loo_calibrate=True")
        if loo_ridge_floor and not loo_calibrate:
            raise ValueError("loo_ridge_floor requires loo_calibrate=True")
        if (loo_calibrate or adaptive_bandwidth or residual_kernel == "local_linear_regime") and (
            krr_capacity <= 0 or spike_slab_scale <= 0.0
        ):
            raise ValueError("adaptive LOO / local-regime residual kernels require krr_capacity > 0 and spike_slab_scale > 0")
        for name, value in (
            ("style_bonus_weight", style_bonus_weight),
            ("return_discount", return_discount),
            ("advantage_scale", advantage_scale),
            ("policy_entropy_bonus", policy_entropy_bonus),
            ("assoc_ridge", assoc_ridge),
            ("assoc_forgetting", assoc_forgetting),
            ("assoc_blend_scale", assoc_blend_scale),
            ("assoc_max_blend", assoc_max_blend),
            ("spike_slab_scale", spike_slab_scale),
            ("covariance_ema", covariance_ema),
            ("covariance_eps", covariance_eps),
            ("variance_ratio_scale", variance_ratio_scale),
            ("visit_shrinkage", visit_shrinkage),
            ("kernel_bandwidth", kernel_bandwidth),
            ("context_bypass_weight", context_bypass_weight),
            ("subspace_abs_tol", subspace_abs_tol),
            ("subspace_rel_tol", subspace_rel_tol),
            ("subspace_nu0", subspace_nu0),
            ("residual_bandwidth", residual_bandwidth),
            ("residual_ridge", residual_ridge),
            ("local_regime_ridge", local_regime_ridge),
            ("sobolev_weight", sobolev_weight),
            ("sobolev_sigma", sobolev_sigma),
            ("dirichlet_bypass_weight", dirichlet_bypass_weight),
            ("boundary_quartic_gain", boundary_quartic_gain),
            ("dirichlet_c_boost", dirichlet_c_boost),
            ("wavepacket_equiv_weight", wavepacket_equiv_weight),
            ("wavepacket_moment_weight", wavepacket_moment_weight),
            ("wavepacket_mse_weight", wavepacket_mse_weight),
            ("wavepacket_bypass_weight", wavepacket_bypass_weight),
            ("wavepacket_snr_scale", wavepacket_snr_scale),
            ("wavepacket_c_boost", wavepacket_c_boost),
            ("schedule_free_beta", schedule_free_beta),
            ("schedule_free_poly_k", schedule_free_poly_k),
            ("schedule_free_c_min", schedule_free_c_min),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if style_bonus_weight < 0:
            raise ValueError("style_bonus_weight must be nonnegative")
        if not 0.0 <= return_discount < 1.0:
            raise ValueError("return_discount must be in [0, 1)")
        if not 0.0 <= advantage_scale < 1.0:
            raise ValueError("advantage_scale must be in [0, 1)")
        if not 0.0 <= policy_entropy_bonus <= 0.5:
            raise ValueError("policy_entropy_bonus must be in [0, 0.5]")
        if assoc_ridge < 0.0:
            raise ValueError("assoc_ridge must be nonnegative")
        if not 0.0 < assoc_forgetting <= 1.0:
            raise ValueError("assoc_forgetting must be in (0, 1]")
        if assoc_blend_scale <= 0.0:
            raise ValueError("assoc_blend_scale must be positive")
        if not 0.0 <= assoc_max_blend <= 1.0:
            raise ValueError("assoc_max_blend must be in [0, 1]")
        if spike_slab_scale < 0.0:
            raise ValueError("spike_slab_scale must be nonnegative")
        if spike_slab_scale > 0.0 and assoc_ridge <= 0.0:
            raise ValueError("spike_slab_scale > 0 requires positive assoc_ridge")
        if subspace_birth_debias and (spike_slab_scale <= 0.0 or assoc_ridge <= 0.0):
            raise ValueError("subspace_birth_debias requires positive spike_slab_scale and assoc_ridge")
        if residual_kernel != "none" and spike_slab_scale <= 0.0:
            raise ValueError("continuous residual_kernel requires spike_slab_scale > 0")
        if not 0.0 < covariance_ema <= 1.0:
            raise ValueError("covariance_ema must be in (0, 1]")
        if covariance_eps <= 0.0:
            raise ValueError("covariance_eps must be positive")
        if variance_ratio_scale <= 0.0:
            raise ValueError("variance_ratio_scale must be positive")
        if visit_shrinkage < 0.0:
            raise ValueError("visit_shrinkage must be nonnegative")
        if kernel_bandwidth <= 0.0:
            raise ValueError("kernel_bandwidth must be positive")
        if context_bypass_weight < 0.0:
            raise ValueError("context_bypass_weight must be nonnegative")
        if sobolev_weight < 0.0 or dirichlet_bypass_weight < 0.0 or boundary_quartic_gain < 0.0:
            raise ValueError("Dirichlet Sobolev and calibration weights must be nonnegative")
        if (
            wavepacket_equiv_weight < 0.0
            or wavepacket_moment_weight < 0.0
            or wavepacket_mse_weight < 0.0
            or wavepacket_bypass_weight < 0.0
        ):
            raise ValueError("wavepacket regularization weights must be nonnegative")
        if not 0.0 <= dirichlet_c_boost <= 1.0:
            raise ValueError("dirichlet_c_boost must be in [0, 1]")
        if not 0.0 <= wavepacket_c_boost <= 1.0:
            raise ValueError("wavepacket_c_boost must be in [0, 1]")
        for name, value in (
            ("subspace_abs_tol", subspace_abs_tol),
            ("subspace_rel_tol", subspace_rel_tol),
            ("subspace_nu0", subspace_nu0),
            ("residual_bandwidth", residual_bandwidth),
            ("residual_ridge", residual_ridge),
            ("local_regime_ridge", local_regime_ridge),
            ("sobolev_sigma", sobolev_sigma),
            ("wavepacket_snr_scale", wavepacket_snr_scale),
            ("schedule_free_poly_k", schedule_free_poly_k),
        ):
            if value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= schedule_free_beta < 1.0:
            raise ValueError("schedule_free_beta must be in [0, 1)")
        if not 0.0 <= schedule_free_c_min <= 1.0:
            raise ValueError("schedule_free_c_min must be in [0, 1]")

        super().__init__(generator, **kwargs)
        if cancel_linear_gan and self.penalty_weight <= 0.0:
            raise ValueError("cancel_linear_gan requires positive reconstruction_weight")

        self.style_bonus_weight = float(style_bonus_weight)
        self.cancel_linear_gan = cancel_linear_gan
        self.return_discount = float(return_discount)
        self.advantage_scale = float(advantage_scale)
        self.policy_entropy_bonus = float(policy_entropy_bonus)
        self.assoc_ridge = float(assoc_ridge)
        self.assoc_forgetting = float(assoc_forgetting)
        self.assoc_blend_scale = float(assoc_blend_scale)
        self.assoc_max_blend = float(assoc_max_blend)
        self.spike_slab_scale = float(spike_slab_scale)
        self.covariance_ema = float(covariance_ema)
        self.covariance_eps = float(covariance_eps)
        self.variance_ratio_scale = float(variance_ratio_scale)
        self.visit_shrinkage = float(visit_shrinkage)
        self.kernel_bandwidth = float(kernel_bandwidth)
        self.context_bypass_weight = float(context_bypass_weight)
        self.subspace_dims = subspace_dims
        self.subspace_abs_tol = float(subspace_abs_tol)
        self.subspace_rel_tol = float(subspace_rel_tol)
        self.subspace_nu0 = float(subspace_nu0)
        self.residual_kernel = residual_kernel
        self.residual_bandwidth = float(residual_bandwidth)
        self.residual_ridge = float(residual_ridge)
        self.krr_capacity = krr_capacity
        self.adaptive_bandwidth = adaptive_bandwidth
        self.loo_calibrate = loo_calibrate
        self.loo_ridge_floor = loo_ridge_floor
        self.ood_support_gate = ood_support_gate
        self.local_regime_ridge = float(local_regime_ridge)
        self.subspace_jl_fill = subspace_jl_fill
        self.subspace_birth_debias = subspace_birth_debias
        self.consistent_fork_branch = consistent_fork_branch
        self.disc_gate_style = disc_gate_style
        self.sobolev_weight = float(sobolev_weight)
        self.sobolev_sigma = float(sobolev_sigma)
        self.dirichlet_bypass_weight = float(dirichlet_bypass_weight)
        self.boundary_quartic_gain = float(boundary_quartic_gain)
        self.dirichlet_c_boost = float(dirichlet_c_boost)
        self.wavepacket_equiv_weight = float(wavepacket_equiv_weight)
        self.wavepacket_moment_weight = float(wavepacket_moment_weight)
        self.wavepacket_mse_weight = float(wavepacket_mse_weight)
        self.wavepacket_bypass_weight = float(wavepacket_bypass_weight)
        self.wavepacket_snr_scale = float(wavepacket_snr_scale)
        self.wavepacket_shifts = wavepacket_shifts
        self.wavepacket_c_boost = float(wavepacket_c_boost)
        self.schedule_free_beta = float(schedule_free_beta)
        self.schedule_free_poly_k = float(schedule_free_poly_k)
        self.schedule_free_c_min = float(schedule_free_c_min)
        has_wavepacket = self._has_wavepacket_mode()
        if has_wavepacket and self.subspace_dims > 0:
            self.encoder_law = "precision_whitened_subspace_or_barycentric_harmonic_lift_v1"
        elif self.subspace_dims > 0:
            self.encoder_law = "precision_whitened_gram_schmidt_subspace_plus_jl_v1"
        has_dirichlet = (
            self.sobolev_weight > 0.0
            or self.dirichlet_bypass_weight > 0.0
            or self.boundary_quartic_gain > 0.0
        )
        if has_wavepacket and has_dirichlet:
            self.gail_style_law = (
                "dirichlet_sobolev_wavepacket_equivariant_survival_style_hinge_cancel_v1"
                if cancel_linear_gan
                else "dirichlet_sobolev_wavepacket_equivariant_survival_additive_style_v1"
            )
        elif has_dirichlet:
            self.gail_style_law = (
                "dirichlet_sobolev_quartic_survival_sigmoid_style_hinge_cancel_v1"
                if cancel_linear_gan
                else "dirichlet_sobolev_quartic_survival_additive_sigmoid_style_v1"
            )
        else:
            self.gail_style_law = (
                "prioritized_survival_sigmoid_style_hinge_cancel_v1"
                if cancel_linear_gan
                else "prioritized_survival_additive_sigmoid_style_v1"
            )
        self.gail_return_law = "causal_ema_standardized_advantage_tanh_v1"
        if self.spike_slab_scale > 0.0:
            if self.residual_kernel == "local_linear_regime":
                self.assoc_extrapolation_law = (
                    "loo_calibrated_support_gated_local_linear_regime_v1"
                    if self.ood_support_gate
                    else "loo_calibrated_local_linear_regime_v1"
                )
            elif self.residual_kernel == "matern12_krr":
                self.assoc_extrapolation_law = (
                    "loo_calibrated_support_gated_matern12_krr_v1"
                    if self.ood_support_gate
                    else "loo_calibrated_matern12_krr_v1"
                    if self.loo_calibrate
                    else "debiased_subspace_rls_unbucketed_matern12_krr_v1"
                )
            elif self.residual_kernel == "matern32_krr":
                if self.loo_calibrate or self.adaptive_bandwidth or self.ood_support_gate:
                    self.assoc_extrapolation_law = (
                        "loo_calibrated_support_gated_matern32_krr_v1"
                        if self.ood_support_gate
                        else "loo_calibrated_matern32_krr_v1"
                    )
                elif has_wavepacket:
                    self.assoc_extrapolation_law = (
                        "debiased_subspace_rls_barycentric_harmonic_unbucketed_matern32_krr_v1"
                    )
                elif self.krr_capacity > 0 or self.subspace_birth_debias:
                    self.assoc_extrapolation_law = "debiased_subspace_rls_spike_slab_unbucketed_matern32_krr_v1"
                else:
                    self.assoc_extrapolation_law = "sherman_morrison_spike_slab_matern32_krr_v1"
            elif self.residual_kernel == "nw":
                self.assoc_extrapolation_law = "sherman_morrison_spike_slab_nw_residual_v1"
            else:
                self.assoc_extrapolation_law = "sherman_morrison_spike_slab_kernel_residual_v1"
        elif self.assoc_ridge > 0.0 and self.assoc_max_blend > 0.0:
            self.assoc_extrapolation_law = "recursive_ridge_fast_weight_radial_bound_v1"
        else:
            self.assoc_extrapolation_law = "disabled_v1"
        if self.schedule_free_beta > 0.0 and self.wavepacket_c_boost > 0.0 and self.dirichlet_c_boost > 0.0:
            self.schedule_free_law = "dirichlet_wavepacket_gated_primal_dual_polynomial_schedule_free_v1"
        elif self.schedule_free_beta > 0.0 and self.dirichlet_c_boost > 0.0:
            self.schedule_free_law = "dirichlet_gated_primal_dual_polynomial_schedule_free_v1"
        else:
            self.schedule_free_law = (
                "primal_dual_polynomial_schedule_free_v1"
                if self.schedule_free_beta > 0.0
                else "live_weights_v1"
            )

        use_f64 = self.spike_slab_scale > 0.0 or has_dirichlet or self.dirichlet_c_boost > 0.0 or has_wavepacket
        buf_dtype = torch.float64 if use_f64 else torch.float32
        self.register_buffer("return_trace", torch.zeros(()))
        self.register_buffer("return_mean", torch.zeros(()))
        self.register_buffer("return_var", torch.zeros(()))
        self.register_buffer("gail_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("last_style_bonus", torch.zeros(()))
        self.register_buffer("last_advantage_gain", torch.ones(()))
        self.register_buffer("assoc_weights", torch.empty(0, 0, dtype=buf_dtype))
        self.register_buffer("assoc_cov_inv", torch.empty(0, 0, dtype=buf_dtype))
        self.register_buffer("residual_cov", torch.empty(0, 0, dtype=buf_dtype))
        self.register_buffer("quantization_ema", torch.zeros((), dtype=buf_dtype))
        self.register_buffer("assoc_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("subspace_basis", torch.empty(0, 0))
        self.register_buffer("subspace_gains", torch.empty(0))
        self.register_buffer("subspace_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("context_features", torch.empty(0, 0, dtype=buf_dtype))
        self.register_buffer("krr_keys", torch.empty(0, 0, dtype=buf_dtype))
        self.register_buffer("krr_vals", torch.empty(0, 0, dtype=buf_dtype))
        self.register_buffer("krr_sub_k", torch.empty(0, dtype=torch.long))
        self.register_buffer("krr_step", torch.empty(0, dtype=torch.long))
        self.register_buffer("krr_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("row_cov_inv", torch.empty(0, 0, 0, dtype=buf_dtype))
        self.register_buffer("dirichlet_ema", torch.zeros((), dtype=buf_dtype))
        self.register_buffer("dirichlet_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("wavepacket_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("sf_steps", torch.zeros((), dtype=torch.long))
        self._sf_param_count = 0
        if self.schedule_free_beta > 0.0:
            g_params = [p for p in generator.parameters() if p.requires_grad]
            self._sf_param_count = len(g_params)
            for idx_p, param in enumerate(g_params):
                self.register_buffer(f"sf_z_{idx_p}", param.detach().clone())
                self.register_buffer(f"sf_x_{idx_p}", param.detach().clone())
        self._pending_reward = None
        self._pending_style = None
        self._pending_gain = None
        self._pending_basis_row = None
        self._pending_basis_gain = None
        self._pending_dirichlet_energy = None
        self._pending_wavepacket = False
        self._loo_cache = None
        self._last_loo_stats = {}

    def _has_wavepacket_mode(self) -> bool:
        return (
            self.wavepacket_equiv_weight > 0.0
            or self.wavepacket_moment_weight > 0.0
            or self.wavepacket_mse_weight > 0.0
            or self.wavepacket_bypass_weight > 0.0
            or self.wavepacket_shifts > 0
            or self.wavepacket_c_boost > 0.0
        )

    @staticmethod
    def _barycentric_harmonic_lift(
        ux: torch.Tensor,
        uy: torch.Tensor,
        *,
        eff_scale: float,
        z_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        z = torch.zeros((1, z_dim), dtype=dtype, device=device)
        ux_f = float(ux.item())
        uy_f = float(uy.item())
        z[0, 0] = eff_scale * ux_f
        if z_dim > 1:
            z[0, 1] = eff_scale * uy_f
        s_p = ux_f + uy_f
        s_m = ux_f - uy_f
        harmonics = (
            0.50 * math.sin(2.0 * math.pi * s_p),
            0.50 * math.cos(2.0 * math.pi * s_m),
            0.40 * math.sin(7.0 * math.pi * s_p),
            0.40 * math.cos(7.0 * math.pi * s_m),
            0.30 * math.sin(14.0 * math.pi * s_p),
            0.30 * math.cos(14.0 * math.pi * s_m),
        )
        for idx_h, val in enumerate(harmonics):
            if 2 + idx_h < z_dim:
                z[0, 2 + idx_h] = eff_scale * val
        return z

    @torch.no_grad()
    def causal_wavepacket_gate(self, target: torch.Tensor) -> float:
        """Return 1.0 on localized mass-conserving wavepackets when wavepacket mode is enabled, else 0.0."""
        if not self._has_wavepacket_mode():
            return 0.0
        return 1.0 if is_wavepacket_frame(target) else 0.0

    def bind(self, base_prior):
        super().bind(base_prior)
        dimension = base_prior.z_dim
        if self.subspace_dims > dimension:
            raise ValueError("subspace_dims cannot exceed z_dim")
        context_dimension = self._current_context().numel()
        aug_dim = context_dimension + 1 if context_dimension > 0 else 0
        z_ref = base_prior.z
        device = z_ref.device
        self.return_trace = self.return_trace.to(z_ref)
        self.return_mean = self.return_mean.to(z_ref)
        self.return_var = self.return_var.to(z_ref)
        self.gail_updates = self.gail_updates.to(device)
        self.last_style_bonus = self.last_style_bonus.to(z_ref)
        self.last_advantage_gain = self.last_advantage_gain.to(z_ref)
        self.assoc_updates = self.assoc_updates.to(device)
        self.subspace_count = self.subspace_count.to(device)
        self.krr_count = self.krr_count.to(device)
        self.dirichlet_steps = self.dirichlet_steps.to(device)
        self.wavepacket_steps = self.wavepacket_steps.to(device)
        self.sf_steps = self.sf_steps.to(device)
        self._loo_cache = None
        use_f64 = (
            self.spike_slab_scale > 0.0
            or self.sobolev_weight > 0.0
            or self.dirichlet_bypass_weight > 0.0
            or self.boundary_quartic_gain > 0.0
            or self.dirichlet_c_boost > 0.0
            or self._has_wavepacket_mode()
        )
        dir_dtype = torch.float64 if use_f64 else z_ref.dtype
        self.dirichlet_ema = self.dirichlet_ema.to(device=device, dtype=dir_dtype)

        if self.subspace_dims > 0:
            if self.subspace_basis.numel():
                if (
                    tuple(self.subspace_basis.shape) != (self.subspace_dims, 64)
                    or tuple(self.subspace_gains.shape) != (self.subspace_dims,)
                ):
                    raise ValueError("GAIL subspace capacity differs from bound configuration")
                self.subspace_basis = self.subspace_basis.to(z_ref)
                self.subspace_gains = self.subspace_gains.to(z_ref)
            else:
                self.subspace_basis = z_ref.new_zeros(self.subspace_dims, 64)
                self.subspace_gains = z_ref.new_ones(self.subspace_dims)
        else:
            self.subspace_basis = self.subspace_basis.to(z_ref)
            self.subspace_gains = self.subspace_gains.to(z_ref)

        if self.residual_kernel != "none":
            if self.context_features.numel():
                if tuple(self.context_features.shape) != (self.context_capacity, dimension):
                    raise ValueError("GAIL context_features capacity differs from task prior")
                self.context_features = self.context_features.to(device=device, dtype=torch.float64)
            else:
                self.context_features = torch.zeros(
                    self.context_capacity, dimension, device=device, dtype=torch.float64
                )
        else:
            self.context_features = self.context_features.to(device=device, dtype=dir_dtype)

        if self.krr_capacity > 0:
            k_dim = max(1, context_dimension)
            if self.krr_keys.numel():
                if (
                    tuple(self.krr_keys.shape) != (self.krr_capacity, k_dim)
                    or tuple(self.krr_vals.shape) != (self.krr_capacity, dimension)
                    or tuple(self.krr_sub_k.shape) != (self.krr_capacity,)
                    or tuple(self.krr_step.shape) != (self.krr_capacity,)
                ):
                    raise ValueError("GAIL KRR buffer capacity differs from bound configuration")
                self.krr_keys = self.krr_keys.to(device=device, dtype=torch.float64)
                self.krr_vals = self.krr_vals.to(device=device, dtype=torch.float64)
                self.krr_sub_k = self.krr_sub_k.to(device=device)
                self.krr_step = self.krr_step.to(device=device)
            else:
                self.krr_keys = torch.zeros(self.krr_capacity, k_dim, device=device, dtype=torch.float64)
                self.krr_vals = torch.zeros(self.krr_capacity, dimension, device=device, dtype=torch.float64)
                self.krr_sub_k = torch.zeros(self.krr_capacity, device=device, dtype=torch.long)
                self.krr_step = torch.zeros(self.krr_capacity, device=device, dtype=torch.long)
        else:
            self.krr_keys = self.krr_keys.to(device=device, dtype=dir_dtype)
            self.krr_vals = self.krr_vals.to(device=device, dtype=dir_dtype)
            self.krr_sub_k = self.krr_sub_k.to(device=device)
            self.krr_step = self.krr_step.to(device=device)

        if self.subspace_birth_debias and self.spike_slab_scale > 0.0 and aug_dim > 0:
            expected_rc = (dimension, aug_dim, aug_dim)
            if self.row_cov_inv.numel():
                if tuple(self.row_cov_inv.shape) != expected_rc:
                    raise ValueError("GAIL row_cov_inv shape differs from bound configuration")
                self.row_cov_inv = self.row_cov_inv.to(device=device, dtype=torch.float64)
            else:
                base_eye = (1.0 / self.assoc_ridge) * torch.eye(aug_dim, device=device, dtype=torch.float64)
                self.row_cov_inv = base_eye.unsqueeze(0).repeat(dimension, 1, 1)
        else:
            self.row_cov_inv = self.row_cov_inv.to(device=device, dtype=dir_dtype)

        if self.schedule_free_beta > 0.0:
            model = self._generator()
            g_params = [] if model is None else [p for p in model.parameters() if p.requires_grad]
            if g_params and len(g_params) != self._sf_param_count:
                raise ValueError("generator trainable parameter count differs from Schedule-Free buffers")
            for idx_p in range(self._sf_param_count):
                ref = g_params[idx_p] if g_params else z_ref
                z_buf = getattr(self, f"sf_z_{idx_p}")
                x_buf = getattr(self, f"sf_x_{idx_p}")
                if g_params and tuple(z_buf.shape) != tuple(ref.shape):
                    raise ValueError("generator parameter shape differs from Schedule-Free buffer")
                setattr(self, f"sf_z_{idx_p}", z_buf.to(ref))
                setattr(self, f"sf_x_{idx_p}", x_buf.to(ref))

        if self.spike_slab_scale > 0.0:
            if aug_dim > 0:
                expected_w = (dimension, aug_dim)
                expected_p = (aug_dim, aug_dim)
                if self.assoc_weights.numel():
                    if tuple(self.assoc_weights.shape) != expected_w or tuple(self.assoc_cov_inv.shape) != expected_p:
                        raise ValueError("GAIL associative fast-weight shape differs from bound context/latent dims")
                    self.assoc_weights = self.assoc_weights.to(device=device, dtype=torch.float64)
                    self.assoc_cov_inv = self.assoc_cov_inv.to(device=device, dtype=torch.float64)
                    self.residual_cov = self.residual_cov.to(device=device, dtype=torch.float64)
                    self.quantization_ema = self.quantization_ema.to(device=device, dtype=torch.float64)
                else:
                    self.assoc_weights = torch.zeros(expected_w, device=device, dtype=torch.float64)
                    self.assoc_cov_inv = (1.0 / self.assoc_ridge) * torch.eye(
                        aug_dim, device=device, dtype=torch.float64
                    )
                    self.residual_cov = 1e-2 * torch.eye(dimension, device=device, dtype=torch.float64)
                    self.quantization_ema = torch.zeros((), device=device, dtype=torch.float64)
            else:
                self.assoc_weights = torch.empty(0, 0, device=device, dtype=torch.float64)
                self.assoc_cov_inv = torch.empty(0, 0, device=device, dtype=torch.float64)
                self.residual_cov = 1e-2 * torch.eye(dimension, device=device, dtype=torch.float64)
                self.quantization_ema = torch.zeros((), device=device, dtype=torch.float64)
            return

        self.assoc_weights = self.assoc_weights.to(z_ref)
        self.assoc_cov_inv = self.assoc_cov_inv.to(z_ref)
        self.residual_cov = self.residual_cov.to(z_ref)
        self.quantization_ema = self.quantization_ema.to(z_ref)
        if aug_dim > 0 and self.assoc_ridge > 0.0:
            expected_w = (dimension, aug_dim)
            expected_p = (aug_dim, aug_dim)
            if self.assoc_weights.numel():
                if tuple(self.assoc_weights.shape) != expected_w or tuple(self.assoc_cov_inv.shape) != expected_p:
                    raise ValueError("GAIL associative fast-weight shape differs from bound context/latent dims")
            else:
                self.assoc_weights = z_ref.new_zeros(expected_w)
                self.assoc_cov_inv = (1.0 / self.assoc_ridge) * torch.eye(
                    aug_dim, device=device, dtype=z_ref.dtype
                )

    @torch.no_grad()
    def _candidate_innovation(self, frame: torch.Tensor) -> tuple[torch.Tensor, float] | None:
        if self._has_wavepacket_mode() and is_wavepacket_frame(frame):
            return None
        k = int(self.subspace_count.item())
        if k >= self.subspace_dims:
            return None
        v = frame.detach().reshape(64).to(device=self.encoder.device, dtype=torch.float64) - self.image_center
        v_norm = float(torch.linalg.vector_norm(v).item())
        r = v.clone()
        if k > 0:
            basis64 = self.subspace_basis[:k].to(dtype=torch.float64)
            proj1 = basis64 @ r
            r = r - basis64.t() @ proj1
            proj2 = basis64 @ r
            r = r - basis64.t() @ proj2
        r_norm = float(torch.linalg.vector_norm(r).item())
        if r_norm > self.subspace_abs_tol and (r_norm / (v_norm + 1e-3)) > self.subspace_rel_tol:
            unit = (r / r_norm).to(self.subspace_basis.dtype)
            gain = 1.0 / math.sqrt(r_norm * r_norm + self.subspace_nu0 * self.subspace_nu0)
            return unit, gain
        return None

    @torch.no_grad()
    def encode(self, frame):
        if (
            not isinstance(frame, torch.Tensor)
            or tuple(frame.shape) != (1, 1, 8, 8)
            or not frame.is_floating_point()
            or not bool(torch.isfinite(frame).all())
        ):
            raise ValueError("feature encoder requires one finite image")
        if self._has_wavepacket_mode() and is_wavepacket_frame(frame):
            _, mx, my, _, _, _ = wavepacket_moments(frame, mask_rel=0.0)
            return self._barycentric_harmonic_lift(
                mx[0],
                my[0],
                eff_scale=self.wavepacket_snr_scale * self.feature_scale,
                z_dim=self.encoder.shape[0],
                dtype=self.encoder.dtype,
                device=self.encoder.device,
            )
        if self.subspace_dims == 0:
            return super().encode(frame)
        v = frame.detach().reshape(1, 64).to(self.encoder) - self.image_center
        k = int(self.subspace_count.item())
        rows = self.encoder.clone()
        zero_end = min(self.subspace_dims, max(0, rows.shape[0] - 2)) if self.subspace_jl_fill else self.subspace_dims
        if zero_end > 0:
            rows[:zero_end].zero_()
        if k > 0:
            rows[:k].copy_(self.subspace_basis[:k] * self.subspace_gains[:k].unsqueeze(1))
        if self._pending_basis_row is not None and k < self.subspace_dims:
            rows[k].copy_(self._pending_basis_row * float(self._pending_basis_gain))
        return self.feature_scale * (v @ rows.t())

    def _causal_advantage_gain(self) -> float:
        if self.advantage_scale == 0.0 or int(self.gail_updates.item()) < 2:
            return 1.0
        std = float(self.return_var.clamp_min(0.0).sqrt().item())
        adv = float((self.return_trace - self.return_mean).item()) / (std + 1e-5)
        return 1.0 + self.advantage_scale * math.tanh(adv)

    @torch.no_grad()
    def _disc_gate(self) -> float:
        """Dimensionless variance-ratio gate separating discrete vs continuous manifolds."""
        if self._has_wavepacket_mode() and (self._pending_wavepacket or int(self.wavepacket_steps.item()) > 0):
            return 0.0
        tr_s = float(torch.diagonal(self.residual_cov).sum().clamp_min(0.0).item())
        q_val = float(self.quantization_ema.clamp_min(0.0).item())
        ratio = q_val / (self.variance_ratio_scale * tr_s + 1e-5)
        return math.exp(-min(ratio * ratio, 80.0))

    @torch.no_grad()
    def _prior_mean_with_branch(
        self, context: torch.Tensor, *, forced_branch: int | None = None
    ) -> tuple[torch.Tensor, int]:
        """Compute precision-gated spike-and-slab prior mean and active prototype branch."""
        c64 = context.detach().to(device=self.assoc_weights.device, dtype=torch.float64)
        cbar = torch.cat((c64, c64.new_ones(1)), dim=0)
        z_lin = self.assoc_weights @ cbar
        m_count = int(self.feature_count.item())
        updates = int(self.assoc_updates.item())
        if m_count == 0 or updates <= c64.numel():
            return z_lin, -1
        d_z = z_lin.numel()
        eye = torch.eye(d_z, device=z_lin.device, dtype=torch.float64)
        s_reg = 0.5 * (self.residual_cov + self.residual_cov.t()) + self.covariance_eps * eye
        protos = self.feature_centroids[:m_count].to(dtype=torch.float64)
        diff = protos - z_lin.unsqueeze(0)
        solved = torch.linalg.solve(s_reg, diff.t()).t()
        maha = (diff * solved).sum(dim=-1).clamp_min(0.0)
        branch = (
            int(maha.argmin().item())
            if forced_branch is None or forced_branch < 0 or forced_branch >= m_count
            else forced_branch
        )
        disc_gate = self._disc_gate()
        slab_var = self.spike_slab_scale * self.spike_slab_scale
        log_bf = (
            0.5 * float((torch.linalg.slogdet(s_reg + slab_var * eye)[1] - torch.linalg.slogdet(s_reg)[1]).item())
            - 0.5 * float(maha[branch].item())
        )
        slab_gate = 1.0 / (1.0 + math.exp(-max(min(log_bf, 60.0), -60.0)))
        beta = disc_gate * slab_gate
        return (1.0 - beta) * z_lin + beta * protos[branch], branch

    @torch.no_grad()
    def _prior_mean(self, context: torch.Tensor) -> torch.Tensor:
        """Compute precision-gated spike-and-slab prior mean for one 1D context."""
        return self._prior_mean_with_branch(context)[0]

    @torch.no_grad()
    def causal_dirichlet_precision(self, target: torch.Tensor) -> float:
        """Empirical-Bayes smoothness precision separating spatially constant vs structured streams."""
        t_row = target[:, :, 1:, :] - target[:, :, :-1, :]
        t_col = target[:, :, :, 1:] - target[:, :, :, :-1]
        e_now = 0.5 * (float(t_row.square().mean().item()) + float(t_col.square().mean().item()))
        e_ema = float(self.dirichlet_ema.item()) if int(self.dirichlet_steps.item()) > 0 else e_now
        e_eff = max(e_now, e_ema)
        return 1.0 / (1.0 + e_eff / (self.sobolev_sigma * self.sobolev_sigma))

    @staticmethod
    def _fisher_sobolev_seminorm(generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Bernoulli-Fisher preconditioned discrete Sobolev H^1 spatial gradient seminorm."""
        t_row = target[:, :, 1:, :] - target[:, :, :-1, :]
        t_col = target[:, :, :, 1:] - target[:, :, :, :-1]
        with torch.no_grad():
            slope = (generated.detach() * (1.0 - generated.detach())).clamp_min(0.0)
            w_row = 0.25 / (0.5 * (slope[:, :, 1:, :] + slope[:, :, :-1, :]) + 0.015)
            w_col = 0.25 / (0.5 * (slope[:, :, :, 1:] + slope[:, :, :, :-1]) + 0.015)
        d_row = (generated[:, :, 1:, :] - generated[:, :, :-1, :]) - t_row
        d_col = (generated[:, :, :, 1:] - generated[:, :, :, :-1]) - t_col
        return 0.5 * ((w_row * d_row.square()).mean() + (w_col * d_col.square()).mean())

    def _active_quantile_indices(self, counts: torch.Tensor, idx: torch.Tensor, num_particles: int):
        total = counts.sum()
        if int(total.item()) == 0:
            return None
        active = counts > 0
        last_active = int(torch.nonzero(active, as_tuple=False)[-1].item())
        probs = counts.double() / total
        if self.policy_entropy_bonus > 0.0:
            active_count = int(active.sum().item())
            if active_count > 1:
                uniform_active = active.double() / active_count
                probs = (1.0 - self.policy_entropy_bonus) * probs + self.policy_entropy_bonus * uniform_active
        cdf = probs.cumsum(0)
        cdf[last_active:] = 1.0
        quantiles = (idx.double() + 0.5) / num_particles
        return torch.searchsorted(cdf, quantiles, right=True).clamp_max(last_active)

    @contextmanager
    def training_target(self, frame):
        if self._target is not None:
            raise RuntimeError("a GAIL-prior update is already active")
        self._pending_reward = self._pending_style = self._pending_gain = None
        self._pending_basis_row = self._pending_basis_gain = None
        self._pending_dirichlet_energy = None
        self._pending_wavepacket = False
        self._loo_cache = None
        self._last_loo_stats = {}
        try:
            with CompetitiveReconstruction.training_target(self, frame):
                self._pending_context = self._current_context()
                if self._has_wavepacket_mode():
                    self._pending_wavepacket = is_wavepacket_frame(frame)
                if (
                    self.sobolev_weight > 0.0
                    or self.dirichlet_bypass_weight > 0.0
                    or self.boundary_quartic_gain > 0.0
                    or self.dirichlet_c_boost > 0.0
                ):
                    with torch.no_grad():
                        t_row = frame[:, :, 1:, :] - frame[:, :, :-1, :]
                        t_col = frame[:, :, :, 1:] - frame[:, :, :, :-1]
                        self._pending_dirichlet_energy = 0.5 * (
                            float(t_row.square().mean().item()) + float(t_col.square().mean().item())
                        )
                if self.subspace_dims > 0:
                    cand = self._candidate_innovation(frame)
                    if cand is not None:
                        self._pending_basis_row, self._pending_basis_gain = cand
                self._pending_feature = self.encode(frame)[0]
                yield
            self._commit_observation(self._pending_context, self._pending_feature)
        finally:
            self._pending_context = self._pending_feature = None
            self._pending_reward = self._pending_style = self._pending_gain = None
            self._pending_basis_row = self._pending_basis_gain = None
            self._pending_dirichlet_energy = None
            self._pending_wavepacket = False

    @staticmethod
    @torch.no_grad()
    def _coalesce_distinct_krr(
        keys64: torch.Tensor, vals64: torch.Tensor, tol: float = 1e-4
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Coalesce near-identical context rows so repeated discrete states do not leak into LOO-CV."""
        n_pts = len(keys64)
        pw = torch.cdist(keys64, keys64)
        if n_pts <= 1:
            return keys64, vals64, pw
        eye_big = torch.eye(n_pts, device=pw.device, dtype=torch.float64) * 1e9
        if float((pw + eye_big).min().item()) >= tol:
            return keys64, vals64, pw
        # Greedy coalescing in chronological order
        assigned = torch.zeros(n_pts, dtype=torch.bool, device=pw.device)
        k_groups, v_groups = [], []
        for idx_i in range(n_pts):
            if bool(assigned[idx_i].item()):
                continue
            members = (~assigned) & (pw[idx_i] < tol)
            assigned |= members
            k_groups.append(keys64[members].mean(dim=0))
            v_groups.append(vals64[members].mean(dim=0))
        keys_u = torch.stack(k_groups, dim=0)
        vals_u = torch.stack(v_groups, dim=0)
        return keys_u, vals_u, torch.cdist(keys_u, keys_u)

    @torch.no_grad()
    def _get_loo_fit(
        self,
        keys64: torch.Tensor,
        vals64: torch.Tensor,
        c_dim: int,
        cache_key: tuple,
    ) -> dict | None:
        """Fit (or fetch cached) exact Rifkin-Lippert LOO-CV linear + kernel residual model."""
        if self._loo_cache is not None and self._loo_cache[0] == cache_key:
            return self._loo_cache[1]
        keys_u, vals_u, pw_u = self._coalesce_distinct_krr(keys64, vals64)
        n_u = len(keys_u)
        if n_u <= c_dim + 2:
            self._loo_cache = (cache_key, None)
            return None
        pw_pos = pw_u[pw_u > 1e-9]
        if pw_pos.numel() == 0:
            self._loo_cache = (cache_key, None)
            return None
        med = float(pw_pos.median().item())
        bw_eff = max(med * self.residual_bandwidth, 1e-4) if self.adaptive_bandwidth else self.residual_bandwidth

        # 1. Exact closed-form LOO over linear ridge via SVD of augmented distinct keys
        k_aug = torch.cat((keys_u, keys_u.new_ones(n_u, 1)), dim=-1)
        u_svd, s_svd, vt_svd = torch.linalg.svd(k_aug, full_matrices=False)
        ut_v = u_svd.t() @ vals_u
        u2 = u_svd.square()
        s2 = s_svd.square()
        best_lin_lam = self.assoc_ridge
        lin_loo = float("inf")
        lin_grid = (
            tuple(sorted({self.assoc_ridge, *(lam for lam in (0.08, 0.25, 0.8, 2.5, 8.0, 25.0) if lam >= self.assoc_ridge)}))
            if self.loo_ridge_floor
            else (0.005, 0.02, 0.08, 0.3, 1.0, 3.0, 10.0, 30.0)
        )
        for lam in lin_grid:
            h_f = s2 / (s2 + lam)
            h_diag = (u2 @ h_f).clamp_max(1.0 - 1e-6)
            v_hat = u_svd @ (h_f.unsqueeze(-1) * ut_v)
            loo_mse = float(((vals_u - v_hat) / (1.0 - h_diag).unsqueeze(-1)).square().mean().item())
            if loo_mse < lin_loo:
                lin_loo = loo_mse
                best_lin_lam = lam
        if self.loo_ridge_floor and best_lin_lam <= self.assoc_ridge + 1e-12 and self.assoc_weights.numel() > 0:
            w_loo = self.assoc_weights.to(dtype=torch.float64)
        else:
            w_loo = ((vt_svd.t() * (s_svd / (s2 + best_lin_lam)).unsqueeze(0)) @ ut_v).t()
        res_u = vals_u - (k_aug @ w_loo.t())
        y_var = float((vals_u - vals_u.mean(dim=0, keepdim=True)).square().mean().item())

        # 2. Exact closed-form LOO over kernel residual ridge via eigendecomposition
        if self.residual_kernel == "matern32_krr":
            scaled_pw = math.sqrt(3.0) * pw_u / bw_eff
            k_mat = (1.0 + scaled_pw) * torch.exp(-scaled_pw.clamp_max(80.0))
        else:
            k_mat = torch.exp(-(pw_u / bw_eff).clamp_max(80.0))
        k_mat = 0.5 * (k_mat + k_mat.t())
        evals, evecs = torch.linalg.eigh(k_mat)
        evals = evals.clamp_min(0.0)
        ut_r = evecs.t() @ res_u
        e2 = evecs.square()
        best_res_lam = self.residual_ridge
        res_loo = float("inf")
        alpha_loo = None
        res_grid = (
            tuple(sorted({self.residual_ridge, *(lam for lam in (0.025, 0.08, 0.25, 1.0, 4.0, 20.0, 100.0) if lam >= self.residual_ridge)}))
            if self.loo_ridge_floor
            else (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0)
        )
        for lam in res_grid:
            inv_e = 1.0 / (evals + lam)
            alpha_cand = evecs @ (inv_e.unsqueeze(-1) * ut_r)
            diag_inv = (e2 @ inv_e).clamp_min(1e-9)
            loo_mse = float((alpha_cand / diag_inv.unsqueeze(-1)).square().mean().item())
            if loo_mse < res_loo:
                res_loo = loo_mse
                best_res_lam = lam
                alpha_loo = alpha_cand

        eye_big = torch.eye(n_u, device=pw_u.device, dtype=torch.float64) * 1e9
        r_p95 = float(torch.quantile((pw_u + eye_big).min(dim=1).values, 0.95).item())
        nl_rel = (
            max(0.0, 1.0 - res_loo / max(lin_loo, 1e-12))
            if (lin_loo / max(y_var, 1e-12)) > 1e-3
            else 0.0
        )
        fit = {
            "keys_u": keys_u,
            "k_aug": k_aug,
            "res_u": res_u,
            "w_loo": w_loo,
            "alpha_loo": alpha_loo,
            "bw_eff": bw_eff,
            "r_p95": r_p95,
            "nl_rel": nl_rel,
            "best_lin_lam": best_lin_lam,
            "best_res_lam": best_res_lam,
            "lin_loo": lin_loo,
            "res_loo": res_loo,
            "n_unique": n_u,
        }
        self._loo_cache = (cache_key, fit)
        self._last_loo_stats = {
            "loo_lin_ridge": best_lin_lam,
            "loo_res_ridge": best_res_lam,
            "loo_bw_eff": bw_eff,
            "loo_r_p95": r_p95,
            "loo_nl_rel": nl_rel,
            "loo_n_unique": n_u,
        }
        return fit

    def transform(self, codes, idx=None, *, base_prior, generator=None, training=True):
        if idx is None:
            raise ValueError("GAIL prior requires the task's particle row indices")
        centers = base_prior.means() if hasattr(base_prior, "means") else base_prior.z
        perturbation = codes - centers[idx]
        if training and self._target is not None and self._phase == 2:
            return self._pending_feature.unsqueeze(0) + perturbation
        context = self._pending_context if self._target is not None else self._current_context()
        if (
            self._has_wavepacket_mode()
            and int(self.wavepacket_steps.item()) > 0
            and context.numel() > 0
            and int(self.assoc_updates.item()) > 4
            and self.assoc_weights.numel() > 0
        ):
            with torch.no_grad():
                c64 = context.detach().to(device=self.assoc_weights.device, dtype=torch.float64)
                cbar = torch.cat((c64, c64.new_ones(1)), dim=0)
                z_lin = self.assoc_weights @ cbar
                eff = self.wavepacket_snr_scale * self.feature_scale
                ux = (z_lin[0] / eff).clamp(-0.5, 0.5)
                uy = (z_lin[1] / eff).clamp(-0.5, 0.5) if z_lin.numel() > 1 else z_lin.new_zeros(())
                z_lifted = self._barycentric_harmonic_lift(
                    ux,
                    uy,
                    eff_scale=eff,
                    z_dim=codes.shape[-1],
                    dtype=codes.dtype,
                    device=codes.device,
                )
            return z_lifted + perturbation

        if self.spike_slab_scale > 0.0 and context.numel() > 0:
            updates = int(self.assoc_updates.item())
            c_dim = context.numel()
            if self.krr_capacity > 0:
                k_cnt = int(self.krr_count.item())
                if updates == 0 or k_cnt == 0:
                    return codes
                with torch.no_grad():
                    z_ctx, branch_c = self._prior_mean_with_branch(context)
                    g_disc = self._disc_gate()
                    z_base = z_ctx
                    if (
                        self.residual_kernel in ("matern32_krr", "matern12_krr", "local_linear_regime")
                        and updates > c_dim
                        and (1.0 - g_disc) > 1e-6
                    ):
                        if self.subspace_birth_debias:
                            now_k = int(self.subspace_count.item())
                            valid = self.krr_sub_k[:k_cnt] >= now_k
                            if int(valid.sum().item()) > c_dim:
                                keys64 = self.krr_keys[:k_cnt, :c_dim][valid]
                                vals64 = self.krr_vals[:k_cnt][valid]
                            else:
                                keys64 = self.krr_keys[:k_cnt, :c_dim]
                                vals64 = self.krr_vals[:k_cnt]
                        else:
                            now_k = int(self.subspace_count.item())
                            keys64 = self.krr_keys[:k_cnt, :c_dim]
                            vals64 = self.krr_vals[:k_cnt]
                        n_pts = len(keys64)
                        c64 = context.detach().to(device=keys64.device, dtype=torch.float64)
                        fit = None
                        if self.loo_calibrate and n_pts > c_dim + 2:
                            cache_key = (
                                updates,
                                k_cnt,
                                now_k,
                                n_pts,
                                int(self.krr_step[:k_cnt].sum().item()),
                                round(float(vals64.sum().item()), 6),
                            )
                            fit = self._get_loo_fit(keys64, vals64, c_dim, cache_key)
                        if fit is not None:
                            cbar = torch.cat((c64, c64.new_ones(1)), dim=0)
                            d_c = torch.linalg.vector_norm(fit["keys_u"] - c64.unsqueeze(0), dim=-1)
                            z_lin_loo = fit["w_loo"] @ cbar
                            if self.ood_support_gate:
                                d_min = float(d_c.min().item())
                                s_sup = math.exp(-min(max(d_min - fit["r_p95"], 0.0) / fit["bw_eff"], 80.0))
                                gate = (1.0 - fit["nl_rel"]) + fit["nl_rel"] * s_sup
                            else:
                                gate = 1.0
                            if self.residual_kernel == "local_linear_regime":
                                w_loc = torch.exp(-(d_c / fit["bw_eff"]).clamp_max(80.0))
                                a_mat = fit["k_aug"]
                                aw = a_mat * w_loc.unsqueeze(-1)
                                eye_c = torch.eye(a_mat.shape[1], device=a_mat.device, dtype=torch.float64)
                                dw = torch.linalg.solve(
                                    aw.t() @ a_mat + self.local_regime_ridge * eye_c,
                                    aw.t() @ fit["res_u"],
                                )
                                z_res = cbar @ dw
                            elif self.residual_kernel == "matern12_krr":
                                k_vec = torch.exp(-(d_c / fit["bw_eff"]).clamp_max(80.0))
                                z_res = k_vec @ fit["alpha_loo"]
                            else:
                                scaled_dc = math.sqrt(3.0) * d_c / fit["bw_eff"]
                                k_vec = (1.0 + scaled_dc) * torch.exp(-scaled_dc.clamp_max(80.0))
                                z_res = k_vec @ fit["alpha_loo"]
                            z_cont = gate * z_lin_loo + z_res
                            z_base = g_disc * z_ctx + (1.0 - g_disc) * z_cont
                        else:
                            k_aug = torch.cat((keys64, keys64.new_ones(n_pts, 1)), dim=-1)
                            res_keys = vals64 - (k_aug @ self.assoc_weights.t())
                            pw_raw = torch.cdist(keys64, keys64)
                            if self.adaptive_bandwidth:
                                pw_pos = pw_raw[pw_raw > 1e-9]
                                bw_eff = (
                                    max(float(pw_pos.median().item()) * self.residual_bandwidth, 1e-4)
                                    if pw_pos.numel() > 0
                                    else self.residual_bandwidth
                                )
                            else:
                                bw_eff = self.residual_bandwidth
                            d_c = torch.linalg.vector_norm(keys64 - c64.unsqueeze(0), dim=-1)
                            if self.residual_kernel == "matern12_krr":
                                k_mat = torch.exp(-(pw_raw / bw_eff).clamp_max(80.0))
                                k_vec = torch.exp(-(d_c / bw_eff).clamp_max(80.0))
                            else:
                                s3 = math.sqrt(3.0)
                                pw = s3 * pw_raw / bw_eff
                                k_mat = (1.0 + pw) * torch.exp(-pw.clamp_max(80.0))
                                dc = s3 * d_c / bw_eff
                                k_vec = (1.0 + dc) * torch.exp(-dc.clamp_max(80.0))
                            alpha = torch.linalg.solve(
                                k_mat + self.residual_ridge * torch.eye(n_pts, device=keys64.device, dtype=torch.float64),
                                res_keys,
                            )
                            z_base = z_ctx + (1.0 - g_disc) * (k_vec @ alpha)

                    bucket = self._lookup_context(context, require_match=False)
                    if bucket is None:
                        return z_base.to(codes).unsqueeze(0) + perturbation
                    counts = self.context_outcomes[bucket]
                    features = self._active_quantile_indices(counts, idx, base_prior.num_particles)
                    if features is None:
                        return z_base.to(codes).unsqueeze(0) + perturbation
                    empirical = self.feature_centroids[features].to(dtype=torch.float64)
                    key = self.context_keys[bucket]
                    dist_sq = float((context.double() - key.double()).square().sum().item())
                    kernel = math.exp(-min(dist_sq / (self.kernel_bandwidth * self.kernel_bandwidth), 80.0))
                    excess_visits = max(int(self.context_visits[bucket].item()) - 1, 0)
                    visit_gate = (
                        1.0
                        if self.visit_shrinkage == 0.0 and excess_visits > 0
                        else excess_visits / (excess_visits + self.visit_shrinkage)
                        if excess_visits > 0
                        else 0.0
                    )
                    gamma = visit_gate * g_disc * kernel
                    if gamma <= 1e-8:
                        return z_base.to(codes).unsqueeze(0) + perturbation
                    if (
                        self.consistent_fork_branch
                        and updates > 2 * c_dim
                        and int(self.feature_count.item()) < len(self.feature_centroids)
                        and g_disc > 0.5
                        and int((counts > 0).sum().item()) >= 2
                    ):
                        z_key, _ = self._prior_mean_with_branch(key, forced_branch=branch_c)
                    else:
                        z_key = self._prior_mean(key)
                    combined = z_base.unsqueeze(0) + gamma * (empirical - z_key.unsqueeze(0))
                    return combined.to(codes) + perturbation

            b_count = int(self.context_count.item())
            if updates == 0 or b_count == 0:
                return codes
            with torch.no_grad():
                z_ctx, branch_c = self._prior_mean_with_branch(context)
                g_disc = self._disc_gate()
                z_base = z_ctx
                if self.residual_kernel != "none" and updates > c_dim and (1.0 - g_disc) > 1e-6:
                    keys64 = self.context_keys[:b_count].to(dtype=torch.float64)
                    c64 = context.detach().to(device=keys64.device, dtype=torch.float64)
                    k_aug = torch.cat((keys64, keys64.new_ones(b_count, 1)), dim=-1)
                    res_keys = self.context_features[:b_count] - (k_aug @ self.assoc_weights.t())
                    visit_cap = self.context_visits[:b_count].to(dtype=torch.float64).clamp(min=1.0, max=4.0)
                    if self.residual_kernel == "matern32_krr":
                        pw_dist = torch.cdist(keys64, keys64)
                        s3 = math.sqrt(3.0)
                        scaled_pw = s3 * pw_dist / self.residual_bandwidth
                        k_mat = (1.0 + scaled_pw) * torch.exp(-scaled_pw.clamp_max(80.0))
                        alpha = torch.linalg.solve(
                            k_mat + torch.diag(self.residual_ridge / visit_cap), res_keys
                        )
                        d_c = torch.linalg.vector_norm(keys64 - c64.unsqueeze(0), dim=-1)
                        scaled_dc = s3 * d_c / self.residual_bandwidth
                        k_vec = (1.0 + scaled_dc) * torch.exp(-scaled_dc.clamp_max(80.0))
                        z_base = z_ctx + (1.0 - g_disc) * (k_vec @ alpha)
                    else:
                        dist_sq_all = (keys64 - c64.unsqueeze(0)).square().sum(dim=-1)
                        weights = visit_cap * torch.exp(
                            -(dist_sq_all / (2.0 * self.residual_bandwidth * self.residual_bandwidth)).clamp_max(80.0)
                        )
                        w_sum = float(weights.sum().item())
                        if w_sum > 1e-12:
                            r_nw = (weights.unsqueeze(-1) * res_keys).sum(dim=0) / (self.residual_ridge + w_sum)
                            z_base = z_ctx + (1.0 - g_disc) * r_nw

                bucket = self._lookup_context(context, require_match=False)
                if bucket is None:
                    return z_base.to(codes).unsqueeze(0) + perturbation
                counts = self.context_outcomes[bucket]
                features = self._active_quantile_indices(
                    counts, idx, base_prior.num_particles
                )
                if features is None:
                    return z_base.to(codes).unsqueeze(0) + perturbation
                empirical = self.feature_centroids[features].to(dtype=torch.float64)
                key = self.context_keys[bucket]
                dist_sq = float((context.double() - key.double()).square().sum().item())
                kernel = math.exp(-min(dist_sq / (self.kernel_bandwidth * self.kernel_bandwidth), 80.0))
                excess_visits = max(int(self.context_visits[bucket].item()) - 1, 0)
                visit_gate = (
                    1.0
                    if self.visit_shrinkage == 0.0 and excess_visits > 0
                    else excess_visits / (excess_visits + self.visit_shrinkage)
                    if excess_visits > 0
                    else 0.0
                )
                gamma = visit_gate * g_disc * kernel
                if gamma <= 1e-8:
                    return z_base.to(codes).unsqueeze(0) + perturbation
                if (
                    self.consistent_fork_branch
                    and updates > 2 * c_dim
                    and int(self.feature_count.item()) < len(self.feature_centroids)
                    and g_disc > 0.5
                    and int((counts > 0).sum().item()) >= 2
                ):
                    z_key, _ = self._prior_mean_with_branch(key, forced_branch=branch_c)
                else:
                    z_key = self._prior_mean(key)
                combined = z_base.unsqueeze(0) + gamma * (empirical - z_key.unsqueeze(0))
                return combined.to(codes) + perturbation

        count = int(self.context_count.item())
        if count == 0:
            return codes
        if context.numel() > 0:
            distances = torch.linalg.vector_norm(self.context_keys[:count] - context, dim=1)
            bucket = int(distances.argmin().item())
            min_dist = float(distances[bucket].item())
        else:
            bucket = 0
            min_dist = 0.0
        features = self._active_quantile_indices(
            self.context_outcomes[bucket], idx, base_prior.num_particles
        )
        if features is None:
            return codes
        selected_centers = self.feature_centroids[features]

        if (
            context.numel() > 0
            and self.assoc_ridge > 0.0
            and self.assoc_max_blend > 0.0
            and self.assoc_weights.numel() > 0
            and min_dist > self.context_tolerance
        ):
            gate = min(1.0, (min_dist - self.context_tolerance) / self.assoc_blend_scale) * self.assoc_max_blend
            aug = torch.cat([context.double(), context.new_ones(1, dtype=torch.float64)])
            assoc_pred = (self.assoc_weights.double() @ aug).to(selected_centers)
            max_norm = 4.0 * self.feature_scale
            pred_norm = float(torch.linalg.vector_norm(assoc_pred).item())
            if pred_norm > max_norm:
                assoc_pred = assoc_pred * (max_norm / pred_norm)
            selected_centers = (1.0 - gate) * selected_centers + gate * assoc_pred.unsqueeze(0)

        return selected_centers + perturbation

    def regularize(self, raw_rows, *, sampled_codes=None, indices=None, generated=None, logits=None):
        raw_anchor = super().regularize(raw_rows, generated=generated)
        has_dirichlet = (
            self.sobolev_weight > 0.0
            or self.dirichlet_bypass_weight > 0.0
            or self.boundary_quartic_gain > 0.0
        )
        alpha_dir = 0.0
        if has_dirichlet and self._target is not None and generated is not None:
            alpha_dir = self.causal_dirichlet_precision(self._target)
            if alpha_dir > 1e-6:
                with torch.no_grad():
                    t_bar = float(self._target.mean().item())
                    w_bnd = 1.0 + self.boundary_quartic_gain * ((2.0 * t_bar - 1.0) ** 4)
                bce_scale = (1.0 - alpha_dir) + alpha_dir * w_bnd
                anchor_loss = bce_scale * raw_anchor
                if self.sobolev_weight > 0.0:
                    anchor_loss = anchor_loss + (alpha_dir * self.sobolev_weight) * self._fisher_sobolev_seminorm(
                        generated, self._target
                    )
            else:
                anchor_loss = raw_anchor
        else:
            anchor_loss = raw_anchor

        if logits is None:
            if self.style_bonus_weight == 0.0 and not self.cancel_linear_gan:
                total = anchor_loss
            else:
                raise ValueError("GAIL style regularization requires critic logits")
        else:
            if not isinstance(logits, torch.Tensor) or not logits.is_floating_point() or not bool(torch.isfinite(logits).all()):
                raise ValueError("GAIL style regularization requires finite floating critic logits")
            style_bonus = torch.sigmoid(logits).mean()
            gain = self._causal_advantage_gain()
            style_gate = (
                max(self._disc_gate(), alpha_dir)
                if (self.disc_gate_style and int(self.assoc_updates.item()) > 0 and self.spike_slab_scale > 0.0)
                else 1.0
            )
            eff_style_weight = self.style_bonus_weight * style_gate
            total = anchor_loss - (eff_style_weight * gain) * style_bonus
            if self.cancel_linear_gan:
                total = total + logits.mean() / self.penalty_weight
            with torch.no_grad():
                survival = math.exp(-min(50.0, float(raw_anchor.detach().item())))
                style_val = float(style_bonus.detach().item())
                self._pending_reward = survival + eff_style_weight * style_val
                self._pending_style = style_val
                self._pending_gain = gain
        is_wp_step = self._has_wavepacket_mode() and self._pending_wavepacket
        eff_cbw = (
            self.context_bypass_weight
            + (alpha_dir * self.dirichlet_bypass_weight if alpha_dir > 1e-6 else 0.0)
            + (self.wavepacket_bypass_weight if is_wp_step else 0.0)
        )
        model = self._generator()
        if eff_cbw > 0.0 and self.penalty_weight > 0.0:
            fc = getattr(model, "fc", None)
            z_dim = int(getattr(model, "z_dim", 0))
            c_dim = int(getattr(model, "context_dim", 0))
            if c_dim > 0 and isinstance(fc, nn.Linear) and fc.weight.shape[1] == z_dim + c_dim:
                w_ctx = fc.weight[:, z_dim:]
                total = total + (eff_cbw / self.penalty_weight) * w_ctx.square().sum()

        if is_wp_step and self._target is not None and generated is not None:
            def _wp_loss(pred: torch.Tensor, targ: torch.Tensor) -> torch.Tensor:
                m_p, mx_p, my_p, vx_p, vy_p, _ = wavepacket_moments(pred, mask_rel=0.0)
                m_t, mx_t, my_t, vx_t, vy_t, _ = wavepacket_moments(targ, mask_rel=0.0)
                mom = (
                    (m_p - m_t).square().mean()
                    + 4.0 * ((mx_p - mx_t).square().mean() + (my_p - my_t).square().mean())
                    + 25.0 * ((vx_p - vx_t).square().mean() + (vy_p - vy_t).square().mean())
                )
                mse = (pred - targ).square().mean()
                return self.wavepacket_moment_weight * mom + self.wavepacket_mse_weight * mse

            total = total + _wp_loss(generated, self._target)
            if (
                self.wavepacket_equiv_weight > 0.0
                and self.wavepacket_shifts > 0
                and model is not None
                and type(model).forward is not nn.Module.forward
            ):
                ctx_cur = self._pending_context if self._pending_context is not None else self._current_context()
                vert_dom = ctx_cur.numel() >= 4 and abs(float(ctx_cur[3].item())) > abs(float(ctx_cur[2].item()))
                spatial_dim = -2 if vert_dom else -1
                sum_other = -1 if vert_dom else -2
                line_mass = self._target[0, 0].sum(dim=sum_other)
                nz = torch.nonzero(line_mass > 1e-6, as_tuple=False).flatten()
                if nz.numel() > 0:
                    c_min, c_max = int(nz.min().item()), int(nz.max().item())
                    width = int(self._target.shape[spatial_dim])
                    shifts = [dc for dc in range(-c_min, width - c_max) if dc != 0]
                    if shifts:
                        st_idx = int(self.wavepacket_steps.item()) + 1
                        eps = torch.finfo(generated.dtype).eps
                        chosen = [
                            shifts[(st_idx * 2 + k_s) % len(shifts)]
                            for k_s in range(min(self.wavepacket_shifts, len(shifts)))
                        ]
                        c_dim_m = int(getattr(model, "context_dim", 0))
                        z_ctx_zero = torch.zeros_like(model.active_context) if c_dim_m > 0 else None
                        eq_loss = generated.new_zeros(())
                        for dc in chosen:
                            t_s = torch.zeros_like(self._target)
                            if spatial_dim == -1:
                                if dc > 0:
                                    t_s[:, :, :, dc:] = self._target[:, :, :, : width - dc]
                                else:
                                    t_s[:, :, :, : width + dc] = self._target[:, :, :, -dc:]
                            else:
                                if dc > 0:
                                    t_s[:, :, dc:, :] = self._target[:, :, : width - dc, :]
                                else:
                                    t_s[:, :, : width + dc, :] = self._target[:, :, -dc:, :]
                            z_s = self.encode(t_s)
                            p_s = model(z_s, context=z_ctx_zero) if c_dim_m > 0 else model(z_s)
                            bce_s = F.binary_cross_entropy(p_s.clamp(eps, 1.0 - eps), t_s)
                            eq_loss = eq_loss + bce_s + _wp_loss(p_s, t_s)
                        total = total + self.wavepacket_equiv_weight * (eq_loss / len(chosen))
        return total

    @torch.no_grad()
    def _commit_observation(self, context, feature):
        if self._pending_wavepacket:
            self.wavepacket_steps.add_(1)
            if self.subspace_dims >= 2 and int(self.subspace_count.item()) < 2:
                self.subspace_count.fill_(2)
        born_k = int(self.subspace_count.item()) if self._pending_basis_row is not None else -1
        prev_w = (
            self.assoc_weights.clone()
            if self.subspace_birth_debias and self.assoc_weights.numel() > 0
            else None
        )
        if self._pending_dirichlet_energy is not None:
            e_grad = float(self._pending_dirichlet_energy)
            if int(self.dirichlet_steps.item()) == 0:
                self.dirichlet_ema.fill_(e_grad)
            else:
                self.dirichlet_ema.mul_(0.9).add_(0.1 * e_grad)
            self.dirichlet_steps.add_(1)

        k = int(self.subspace_count.item())
        if self._pending_basis_row is not None and k < self.subspace_dims:
            self.subspace_basis[k].copy_(self._pending_basis_row)
            self.subspace_gains[k].fill_(float(self._pending_basis_gain))
            self.subspace_count.add_(1)
        super()._commit_observation(context, feature)
        if self.residual_kernel != "none":
            b_count = int(self.context_count.item())
            if context.numel() > 0 and b_count > 0:
                bucket = int(self.context_last_update[:b_count].argmax().item())
                c_visits = int(self.context_visits[bucket].item())
                z64 = feature.detach().to(device=self.context_features.device, dtype=torch.float64)
                if c_visits <= 1:
                    self.context_features[bucket].copy_(z64)
                else:
                    self.context_features[bucket].add_((z64 - self.context_features[bucket]) / c_visits)

        if self._pending_reward is not None:
            reward = float(self._pending_reward)
            n = int(self.gail_updates.item())
            alpha = 1.0 - self.return_discount
            if n == 0:
                self.return_trace.fill_(reward)
                self.return_mean.fill_(reward)
                self.return_var.zero_()
            else:
                r_new = self.return_discount * float(self.return_trace.item()) + alpha * reward
                mean_old = float(self.return_mean.item())
                diff = r_new - mean_old
                mean_new = mean_old + alpha * diff
                var_new = (1.0 - alpha) * (float(self.return_var.item()) + alpha * diff * diff)
                self.return_trace.fill_(r_new)
                self.return_mean.fill_(mean_new)
                self.return_var.fill_(var_new)
            self.last_style_bonus.fill_(float(self._pending_style))
            self.last_advantage_gain.fill_(float(self._pending_gain))
            self.gail_updates.add_(1)

        self.assoc_updates.add_(1)
        step = int(self.assoc_updates.item())
        if context.numel() == 0 or self.assoc_ridge <= 0.0 or self.assoc_weights.numel() == 0:
            return
        aug = torch.cat([context.double(), context.new_ones(1, dtype=torch.float64)])
        cov = self.assoc_cov_inv.double()
        weights = self.assoc_weights.double()
        p_aug = cov @ aug
        denom = 1.0 + float((aug @ p_aug).clamp_min(0.0).item())
        kalman = p_aug / denom
        residual = feature.double() - (weights @ aug)
        weights = weights + torch.outer(residual, kalman)
        cov_next = cov - torch.outer(kalman, p_aug)
        if self.assoc_forgetting < 1.0:
            p0 = (1.0 / self.assoc_ridge) * torch.eye(len(aug), device=aug.device, dtype=torch.float64)
            cov_next = self.assoc_forgetting * cov_next + (1.0 - self.assoc_forgetting) * p0
        cov_next = 0.5 * (cov_next + cov_next.t())
        self.assoc_weights.copy_(weights.to(self.assoc_weights))
        self.assoc_cov_inv.copy_(cov_next.to(self.assoc_cov_inv))

        if self.spike_slab_scale > 0.0 and step > context.numel():
            post_err = feature.double() - (self.assoc_weights @ aug)
            self.residual_cov.mul_(1.0 - self.covariance_ema).add_(
                torch.outer(post_err, post_err), alpha=self.covariance_ema
            )
            f_count = int(self.feature_count.item())
            nearest_proto = int(
                torch.linalg.vector_norm(self.feature_centroids[:f_count] - feature, dim=1).argmin().item()
            )
            proto64 = self.feature_centroids[nearest_proto].to(dtype=torch.float64)
            q_err = (feature.double() - proto64).square().sum()
            self.quantization_ema.mul_(1.0 - self.covariance_ema).add_(q_err, alpha=self.covariance_ema)

        now_k = int(self.subspace_count.item())
        if self.subspace_birth_debias and prev_w is not None and self.row_cov_inv.numel() > 0:
            d_z = self.assoc_weights.shape[0]
            if 0 <= born_k < self.subspace_dims:
                prev_w[born_k].zero_()
                self.row_cov_inv[born_k].copy_(
                    (1.0 / self.assoc_ridge) * torch.eye(len(aug), device=aug.device, dtype=torch.float64)
                )
            zero_end = min(self.subspace_dims, max(0, d_z - 2)) if self.subspace_jl_fill else self.subspace_dims
            for row_i in range(d_z):
                if row_i < zero_end and row_i >= now_k:
                    self.assoc_weights[row_i].zero_()
                    continue
                cov_i = self.row_cov_inv[row_i]
                p_aug_i = cov_i @ aug
                denom_i = 1.0 + float((aug @ p_aug_i).clamp_min(0.0).item())
                kalman_i = p_aug_i / denom_i
                res_i = float(feature[row_i].double().item()) - float((prev_w[row_i] @ aug).item())
                self.assoc_weights[row_i].copy_(prev_w[row_i] + res_i * kalman_i)
                cov_i_raw = cov_i - torch.outer(kalman_i, p_aug_i)
                if self.assoc_forgetting < 1.0:
                    p0 = (1.0 / self.assoc_ridge) * torch.eye(len(aug), device=aug.device, dtype=torch.float64)
                    cov_i_raw = self.assoc_forgetting * cov_i_raw + (1.0 - self.assoc_forgetting) * p0
                self.row_cov_inv[row_i].copy_(0.5 * (cov_i_raw + cov_i_raw.t()))

        if self.krr_capacity > 0:
            cnt = int(self.krr_count.item())
            c64 = context.detach().to(device=self.krr_keys.device, dtype=torch.float64)
            z64 = feature.detach().to(device=self.krr_vals.device, dtype=torch.float64)
            slot = cnt if cnt < self.krr_capacity else int(self.krr_step.argmin().item())
            if cnt < self.krr_capacity:
                self.krr_count.add_(1)
            self.krr_keys[slot, : len(c64)].copy_(c64)
            self.krr_vals[slot].copy_(z64)
            self.krr_sub_k[slot].fill_(now_k)
            self.krr_step[slot].copy_(self.assoc_updates)
            self._loo_cache = None

    def diagnostics(self):
        result = super().diagnostics()
        k = int(self.subspace_count.item())
        result.update(
            critic_sampling="gail_context_conditional_prior",
            generator_sampling="current_observation_gail_posterior",
            gail_style_law=self.gail_style_law,
            gail_return_law=self.gail_return_law,
            assoc_extrapolation_law=self.assoc_extrapolation_law,
            schedule_free_law=self.schedule_free_law,
            gail_updates=int(self.gail_updates.item()),
            assoc_updates=int(self.assoc_updates.item()),
            subspace_count=k,
            subspace_gains=self.subspace_gains[:k].detach().cpu().tolist(),
            krr_count=int(self.krr_count.item()),
            dirichlet_steps=int(self.dirichlet_steps.item()),
            dirichlet_ema=float(self.dirichlet_ema.item()),
            wavepacket_steps=int(self.wavepacket_steps.item()),
            schedule_free_steps=int(self.sf_steps.item()),
            return_trace=float(self.return_trace.item()),
            return_mean=float(self.return_mean.item()),
            return_std=float(self.return_var.clamp_min(0.0).sqrt().item()),
            last_style_bonus=float(self.last_style_bonus.item()),
            last_advantage_gain=float(self.last_advantage_gain.item()),
            assoc_active=bool(
                self.assoc_weights.numel() > 0 and (self.assoc_max_blend > 0.0 or self.spike_slab_scale > 0.0)
            ),
            assoc_weight_norm=(
                float(torch.linalg.vector_norm(self.assoc_weights).item())
                if self.assoc_weights.numel()
                else 0.0
            ),
            quantization_ema=float(self.quantization_ema.item()),
            residual_cov_trace=(
                float(torch.diagonal(self.residual_cov).sum().item())
                if self.residual_cov.numel()
                else 0.0
            ),
            **self._last_loo_stats,
            observation_state_retained=(
                self._pending_context is not None
                or self._pending_feature is not None
                or self._pending_reward is not None
                or self._pending_basis_row is not None
                or self._pending_basis_gain is not None
                or self._pending_dirichlet_energy is not None
                or bool(self._pending_wavepacket)
            ),
        )
        return result
