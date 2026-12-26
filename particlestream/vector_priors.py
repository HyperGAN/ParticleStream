"""Domain-agnostic batched conditional prior manipulators for ParticleGAN.

Generalizes ParticleStream's ``FeatureConditionalReconstruction`` and
``GAILConditionalReconstruction`` to:
  * Arbitrary target tensor shapes ``[B, *target_shape]`` and any batch size
    ``B >= 1`` (where ``B = 1`` is simply the 1-slot case).
  * Arbitrary latent dimension ``z_dim >= 1`` (supporting both
    ``z_dim <= flat_dim`` and ``z_dim > flat_dim`` via deterministic
    semi-orthogonal projection with unit singular values).
  * Arbitrary conditioning context ``[B, C]`` (including ``C = 0``).
  * Configurable reconstruction losses (``"mse"``, ``"l1"``,
    ``"binary_cross_entropy"``, ``"none"``).
  * Split observation capture / commitment (``extract_pending_observations`` +
    ``commit_observations``) for exact multi-GPU ``all_gather`` parity.
  * Federated island stats export and merge (``export_stats_state`` +
    ``merge_stats_state`` with ``mode`` in ``"merge" | "master" | "local"``).

No 8x8 image, wavepacket, or 2D-conv Sobolev assumptions appear anywhere here.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
from contextlib import contextmanager
import math
from typing import Any, Literal, overload

import torch
from torch import nn
import torch.nn.functional as F

from particlegan import _qr
from particlegan.priors import PriorManipulator

from .causal_scan import causal_decay_reset_scan
from .copy_gate import (
    CopyGateOutput,
    DiracThermostatStats,
    SelfRegulatingDiracThermostat,
    StickBreakingCopyGate,
    compute_rff_gate_and_est,
)
from .rff_memory import MultiScaleRFFDeltaMemory, rff_match_features
from .rollout_contraction import (
    CausalSelfFeedContraction,
    CleanDSelfGLossBundle,
    LossFn,
    RolloutContractionLossOutput,
    RolloutContractionSchedule,
    compute_clean_d_self_g_critic_loss,
    compute_clean_d_self_g_generator_loss,
    compute_clean_d_self_g_losses,
    should_run_self_feed,
)


VALID_RECONSTRUCTION_LOSSES = ("mse", "l1", "binary_cross_entropy", "none")
VALID_SYNC_MODES = ("merge", "master", "local")


def _check_int(name: str, value: Any, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _check_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    min_strict: bool = False,
    max_value: float | None = None,
    max_strict: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if min_value is not None and (out <= min_value if min_strict else out < min_value):
        op = ">" if min_strict else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {value!r}")
    if max_value is not None and (out >= max_value if max_strict else out > max_value):
        op = "<" if max_strict else "<="
        raise ValueError(f"{name} must be {op} {max_value}, got {value!r}")
    return out


class VectorFeatureConditionalPrior(PriorManipulator):
    """Batched, domain-agnostic observed-feature conditional prior manipulator.

    Every prior row retains its underlying base-prior perturbation
    ``codes - centers[idx]``. During the generator phase of an active
    ``training_target(...)`` scope, rows are shifted to the deterministic
    semi-orthogonal encoding of the current arriving batch targets. During the
    critic phase and serving/evaluation, rows are shifted to deterministic
    empirical quantiles over previously committed feature prototypes for each
    slot's nearest observed context bucket.
    """

    additive_transform = True
    config_fields = (
        "target_dim",
        "context_dim",
        "reconstruction_loss",
        "encoder_seed",
        "feature_scale",
        "target_center",
        "feature_tolerance",
        "context_capacity",
        "context_tolerance",
        "context_clip",
        "encoder_law",
        "prototype_law",
        "conditional_sampling_law",
    )

    def __init__(
        self,
        *,
        target_dim: int | None = None,
        context_dim: int = 0,
        reconstruction_weight: float = 10.0,
        reconstruction_loss: str = "mse",
        encoder_seed: int = 0,
        feature_scale: float = 2.0,
        target_center: float = 0.0,
        feature_tolerance: float = 0.15,
        context_capacity: int = 64,
        context_tolerance: float = 0.25,
        context_clip: float = 8.0,
    ) -> None:
        super().__init__(penalty_weight=reconstruction_weight)
        if target_dim is not None:
            target_dim = _check_int("target_dim", target_dim, minimum=1)
        self.target_dim = target_dim
        self.context_dim = _check_int("context_dim", context_dim, minimum=0)
        if reconstruction_loss not in VALID_RECONSTRUCTION_LOSSES:
            raise ValueError(
                f"reconstruction_loss must be one of {VALID_RECONSTRUCTION_LOSSES}, got {reconstruction_loss!r}"
            )
        self.reconstruction_loss = reconstruction_loss
        self.encoder_seed = _check_int("encoder_seed", encoder_seed, minimum=0)
        self.feature_scale = _check_float("feature_scale", feature_scale, min_value=0.0, min_strict=True)
        self.target_center = _check_float("target_center", target_center)
        self.feature_tolerance = _check_float("feature_tolerance", feature_tolerance, min_value=0.0)
        self.context_capacity = _check_int("context_capacity", context_capacity, minimum=1)
        self.context_tolerance = _check_float("context_tolerance", context_tolerance, min_value=0.0)
        self.context_clip = _check_float("context_clip", context_clip, min_value=0.0, min_strict=True)

        self.encoder_law = "deterministic_semi_orthogonal_v1"
        self.prototype_law = "bounded_nearest_mean_v1"
        self.conditional_sampling_law = "row_midpoint_empirical_quantiles_v1"

        # Fixed-shape buffers (all sized deterministically in bind() so GANTrainer EMA
        # `averaged.copy_(current)` never hits a shape mismatch).
        self.register_buffer("feature_centroids", torch.empty(0, 0))
        self.register_buffer("feature_visits", torch.empty(0, dtype=torch.long))
        self.register_buffer("feature_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("context_keys", torch.empty(0, 0))
        self.register_buffer("context_outcomes", torch.empty(0, 0, dtype=torch.long))
        self.register_buffer("context_visits", torch.empty(0, dtype=torch.long))
        self.register_buffer("context_last_update", torch.empty(0, dtype=torch.long))
        self.register_buffer("context_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("context_evictions", torch.zeros((), dtype=torch.long))
        self.register_buffer("assignment_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("last_reconstruction", torch.zeros(()))

        # Dynamic-shape tensor persisted in state_dict() via _save_to_state_dict /
        # _load_from_state_dict so lazy target_dim=None stays safe with GANTrainer EMA.
        self._encoder: torch.Tensor = torch.empty(0, 0)

        self._num_particles: int | None = None
        self._z_dim: int | None = None
        self._target: torch.Tensor | None = None
        self._pending_context: torch.Tensor | None = None
        self._pending_feature: torch.Tensor | None = None
        self._pending_episode_reset: torch.Tensor | None = None
        self._phase: int = 0
        self._explicit_phase: str | None = None
        self._active_phase: str | None = None
        self._eval_context: torch.Tensor | None = None

    @property
    def encoder(self) -> torch.Tensor:
        return self._encoder

    @encoder.setter
    def encoder(self, value: torch.Tensor) -> None:
        self._encoder = value

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if isinstance(self._encoder, torch.Tensor):
            self._encoder = fn(self._encoder)
        return self

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        destination[prefix + "encoder"] = self._encoder if keep_vars else self._encoder.detach()

    def _build_encoder(
        self,
        z_dim: int,
        flat_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = _qr.key("VectorFeatureConditionalPrior", self.encoder_seed, z_dim, flat_dim)
        proj = _qr.semi_orthogonal(key, z_dim, flat_dim)
        return proj.to(device=device, dtype=dtype).contiguous()

    def bind(self, base_prior: torch.nn.Module) -> None:
        count = int(base_prior.num_particles)
        z_dim = int(base_prior.z_dim)
        z_ref = base_prior.z
        device = z_ref.device
        dtype = z_ref.dtype
        self._num_particles = count
        self._z_dim = z_dim

        if self.feature_centroids.numel():
            if tuple(self.feature_centroids.shape) != (count, z_dim):
                raise ValueError(
                    f"VectorFeatureConditionalPrior bound to ({count}, {z_dim}) "
                    f"but buffers hold {tuple(self.feature_centroids.shape)}"
                )
            self.feature_centroids = self.feature_centroids.to(device=device, dtype=dtype)
            self.feature_visits = self.feature_visits.to(device=device)
            self.context_keys = self.context_keys.to(device=device, dtype=dtype)
            self.context_outcomes = self.context_outcomes.to(device=device)
            self.context_visits = self.context_visits.to(device=device)
            self.context_last_update = self.context_last_update.to(device=device)
        else:
            self.feature_centroids = torch.zeros((count, z_dim), device=device, dtype=dtype)
            self.feature_visits = torch.zeros(count, device=device, dtype=torch.long)
            self.context_keys = torch.zeros((self.context_capacity, self.context_dim), device=device, dtype=dtype)
            self.context_outcomes = torch.zeros((self.context_capacity, count), device=device, dtype=torch.long)
            self.context_visits = torch.zeros(self.context_capacity, device=device, dtype=torch.long)
            self.context_last_update = torch.zeros(self.context_capacity, device=device, dtype=torch.long)

        if self.encoder.numel():
            if self.encoder.shape[0] != z_dim:
                raise ValueError(f"encoder output dim {self.encoder.shape[0]} != base_prior z_dim {z_dim}")
            if self.target_dim is not None and self.encoder.shape[1] != self.target_dim:
                raise ValueError(f"encoder input dim {self.encoder.shape[1]} != target_dim {self.target_dim}")
            self.encoder = self.encoder.to(device=device, dtype=dtype)
        elif self.target_dim is not None:
            self.encoder = self._build_encoder(z_dim, self.target_dim, device=device, dtype=dtype)
        else:
            self.encoder = self.encoder.to(device=device, dtype=dtype)

        self.feature_count = self.feature_count.to(device=device)
        self.context_count = self.context_count.to(device=device)
        self.context_evictions = self.context_evictions.to(device=device)
        self.assignment_updates = self.assignment_updates.to(device=device)
        self.last_reconstruction = self.last_reconstruction.to(device=device, dtype=dtype)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        ref_device = self.feature_count.device
        enc_key = prefix + "encoder"
        has_enc = enc_key in state_dict
        if has_enc:
            incoming = state_dict[enc_key]
            if isinstance(incoming, torch.Tensor):
                self._encoder = incoming.detach().to(device=ref_device).clone()
        elif strict:
            missing_keys.append(enc_key)

        for name, buf in list(self._buffers.items()):
            key = prefix + name
            if buf is not None and buf.numel() == 0 and key in state_dict:
                incoming = state_dict[key]
                if isinstance(incoming, torch.Tensor) and incoming.shape != buf.shape:
                    self._buffers[name] = torch.empty(incoming.shape, device=ref_device, dtype=incoming.dtype)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if has_enc and enc_key in unexpected_keys:
            unexpected_keys.remove(enc_key)
        if self.feature_centroids.ndim == 2 and self.feature_centroids.numel() > 0:
            self._num_particles, self._z_dim = int(self.feature_centroids.shape[0]), int(self.feature_centroids.shape[1])

    def _require_bound(self) -> tuple[int, int]:
        if self._num_particles is None or self._z_dim is None:
            if self.feature_centroids.ndim == 2 and self.feature_centroids.numel() > 0:
                self._num_particles = int(self.feature_centroids.shape[0])
                self._z_dim = int(self.feature_centroids.shape[1])
            else:
                raise RuntimeError("VectorFeatureConditionalPrior must be bound to a base prior before use")
        return self._num_particles, self._z_dim

    @torch.no_grad()
    def encode(self, target: torch.Tensor) -> torch.Tensor:
        """Deterministically project ``target[B, *target_shape]`` into ``[B, z_dim]``."""
        _, z_dim = self._require_bound()
        if (
            not isinstance(target, torch.Tensor)
            or target.ndim < 2
            or target.shape[0] < 1
            or not target.is_floating_point()
            or not bool(torch.isfinite(target.detach()).all())
        ):
            raise ValueError("target must be a nonempty finite floating tensor with shape [B, ...]")
        flat = target.detach().reshape(target.shape[0], -1)
        flat_dim = int(flat.shape[1])
        if self.encoder.numel() == 0:
            if self.target_dim is not None and flat_dim != self.target_dim:
                raise ValueError(f"target flattened dim {flat_dim} != configured target_dim={self.target_dim}")
            self.encoder = self._build_encoder(
                z_dim,
                flat_dim,
                device=self.feature_centroids.device,
                dtype=self.feature_centroids.dtype,
            )
        elif flat_dim != int(self.encoder.shape[1]):
            raise ValueError(f"target flattened dim {flat_dim} != bound encoder input dim {self.encoder.shape[1]}")
        rows = flat.to(device=self.encoder.device, dtype=self.encoder.dtype)
        # Batched GEMM can change its reduction order with the local shard size.
        # Center each row separately so even odd widths have identical alignment
        # before projection. All ranks must commit bit-identical feature values.
        projected = [F.linear(row - self.target_center, self.encoder) for row in rows.unbind(0)]
        return self.feature_scale * torch.stack(projected)

    def _normalize_context(self, context: torch.Tensor | None, batch_size: int) -> torch.Tensor:
        device = self.context_keys.device
        dtype = self.context_keys.dtype
        if self.context_dim == 0:
            if context is not None:
                if not isinstance(context, torch.Tensor) or context.ndim != 2 or context.shape[1] != 0:
                    raise ValueError("context must be None or shape [B, 0] when context_dim=0")
                if context.shape[0] not in (1, batch_size):
                    raise ValueError(f"context batch size {context.shape[0]} != {batch_size}")
            return torch.empty((batch_size, 0), device=device, dtype=dtype)
        if context is None:
            raise ValueError(f"context tensor of shape ({batch_size}, {self.context_dim}) is required")
        if (
            not isinstance(context, torch.Tensor)
            or context.ndim != 2
            or context.shape[1] != self.context_dim
            or not context.is_floating_point()
            or not bool(torch.isfinite(context.detach()).all())
        ):
            raise ValueError(f"context must be a finite floating tensor of shape (B, {self.context_dim})")
        if context.shape[0] == 1 and batch_size > 1:
            ctx = context.detach().expand(batch_size, self.context_dim)
        elif context.shape[0] == batch_size:
            ctx = context.detach()
        else:
            raise ValueError(f"context batch size {context.shape[0]} incompatible with batch_size={batch_size}")
        return ctx.to(device=device, dtype=dtype).clamp(-self.context_clip, self.context_clip).clone()

    def set_phase(self, phase: str | None) -> None:
        """Explicitly set ``'critic'`` or ``'generator'`` phase, or ``None`` for auto D-then-G."""
        if phase not in (None, "critic", "generator"):
            raise ValueError(f"phase must be None, 'critic', or 'generator', got {phase!r}")
        self._explicit_phase = phase

    @contextmanager
    def phase(self, name: str):
        """Scoped override of critic vs generator phase (useful for multi-draw or grad-accum steps)."""
        prev = self._explicit_phase
        self.set_phase(name)
        try:
            yield
        finally:
            self._explicit_phase = prev

    def set_eval_context(self, context: torch.Tensor | None) -> None:
        """Set or clear the conditioning context used outside ``training_target``."""
        if context is None:
            self._eval_context = None
            return
        if not isinstance(context, torch.Tensor) or context.ndim != 2 or context.shape[0] < 1:
            raise ValueError("eval context must be a 2D tensor with shape [B, C]")
        self._eval_context = self._normalize_context(context, context.shape[0])

    @contextmanager
    def eval_context(self, context: torch.Tensor | None):
        """Scoped conditioning context for serving / ``online_predict`` / evaluation."""
        prev = self._eval_context
        self.set_eval_context(context)
        try:
            yield
        finally:
            self._eval_context = prev

    @contextmanager
    def training_target(
        self,
        target: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        episode_reset: torch.Tensor | None = None,
        auto_commit: bool = True,
    ):
        """Scope one batched online step around D and G phases.

        Pass ``auto_commit=False`` in ``ReplicatedStreamTrainer`` to extract
        ``(contexts, features) = extract_pending_observations()``, ``all_gather``
        across ranks, and call ``commit_observations(global_contexts, global_features)``.
        """
        self._require_bound()
        if self._target is not None:
            raise RuntimeError("a VectorFeatureConditionalPrior training_target update is already active")
        if (
            not isinstance(target, torch.Tensor)
            or target.ndim < 2
            or target.shape[0] < 1
            or not target.is_floating_point()
            or not bool(torch.isfinite(target.detach()).all())
        ):
            raise ValueError("training_target requires a nonempty finite floating target tensor [B, ...]")
        if self.reconstruction_loss == "binary_cross_entropy":
            t_det = target.detach()
            if bool(((t_det < 0.0) | (t_det > 1.0)).any()):
                raise ValueError("binary_cross_entropy reconstruction_loss requires target values in [0, 1]")
        batch_size = int(target.shape[0])
        if episode_reset is not None:
            if (
                not isinstance(episode_reset, torch.Tensor)
                or episode_reset.dtype != torch.bool
                or tuple(episode_reset.shape) != (batch_size,)
            ):
                raise ValueError(f"episode_reset must be a BoolTensor of shape ({batch_size},)")

        self._target = target.detach().clone()
        self._pending_context = self._normalize_context(context, batch_size)
        self._pending_feature = self.encode(target)
        self._pending_episode_reset = None if episode_reset is None else episode_reset.detach().clone()
        self._phase = 0
        self._active_phase = None
        try:
            self._on_enter_training_target(batch_size)
            yield
            self._on_exit_training_target()
            if auto_commit:
                self.commit_observations(self._pending_context, self._pending_feature)
        finally:
            self._clear_pending_state()

    def _on_enter_training_target(self, batch_size: int) -> None:
        del batch_size

    def _on_exit_training_target(self) -> None:
        pass

    def _clear_pending_state(self) -> None:
        self._target = None
        self._pending_context = None
        self._pending_feature = None
        self._pending_episode_reset = None
        self._phase = 0
        self._active_phase = None

    def extract_pending_observations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detached cloned ``(contexts[B, C], features[B, Z])`` for the active step."""
        if self._pending_context is None or self._pending_feature is None:
            raise RuntimeError("no pending observations available; call inside training_target(...)")
        return self._pending_context.detach().clone(), self._pending_feature.detach().clone()

    def sample_indices(self, base_prior, batch_size, *, generator=None):
        del base_prior, batch_size, generator
        if self._target is None:
            return None
        if self._explicit_phase is not None:
            self._active_phase = self._explicit_phase
            return None
        self._phase += 1
        if self._phase == 1:
            self._active_phase = "critic"
            return None
        if self._phase == 2:
            self._active_phase = "generator"
            return None
        raise RuntimeError(
            "unexpected extra optimizer sampling phase; use set_phase('critic' | 'generator') for multi-draw steps"
        )

    @staticmethod
    @torch.no_grad()
    def _empirical_quantile_features(
        counts_2d: torch.Tensor,
        idx: torch.Tensor,
        num_particles: int,
        *,
        entropy_bonus: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized row-wise empirical quantile selection over ``counts_2d[B, num_particles]``."""
        totals = counts_2d.sum(dim=1)
        valid = totals > 0
        probs = counts_2d.double() / totals.clamp_min(1).unsqueeze(1).double()
        if entropy_bonus > 0.0:
            active = counts_2d > 0
            active_count = active.sum(dim=1)
            mix_mask = (active_count > 1).unsqueeze(1)
            uniform_active = active.double() / active_count.clamp_min(1).unsqueeze(1).double()
            probs = torch.where(mix_mask, (1.0 - entropy_bonus) * probs + entropy_bonus * uniform_active, probs)
        cdf = probs.cumsum(dim=1)
        col_idx = torch.arange(num_particles, device=counts_2d.device).unsqueeze(0)
        last_active = torch.where(counts_2d > 0, col_idx, torch.zeros_like(col_idx)).max(dim=1).values
        cdf = torch.where(col_idx >= last_active.unsqueeze(1), torch.ones_like(cdf), cdf)
        quantiles = ((idx.to(device=counts_2d.device, dtype=torch.float64) + 0.5) / float(num_particles)).unsqueeze(1)
        feat_idx = torch.searchsorted(cdf, quantiles, right=True).squeeze(1)
        feat_idx = torch.minimum(feat_idx, last_active)
        return feat_idx, valid

    def _is_generator_phase(self, training: bool) -> bool:
        if not training or self._target is None:
            return False
        if self._explicit_phase is not None:
            return self._explicit_phase == "generator"
        return self._active_phase == "generator"

    def _resolve_query_context(self, batch_size: int) -> torch.Tensor | None:
        if self._target is not None:
            return self._normalize_context(self._pending_context, batch_size)
        if self._eval_context is not None:
            return self._normalize_context(self._eval_context, batch_size)
        if self.context_dim == 0:
            return self.feature_centroids.new_empty((batch_size, 0))
        return None

    def _lookup_buckets_and_dists(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_count = int(self.context_count.item())
        batch = ctx.shape[0]
        if self.context_dim > 0:
            dists = torch.cdist(ctx.to(dtype=self.context_keys.dtype), self.context_keys[:c_count])
            buckets = dists.argmin(dim=1)
            min_dists = dists.gather(1, buckets.unsqueeze(1)).squeeze(1)
            return buckets, min_dists
        return (
            torch.zeros(batch, device=ctx.device, dtype=torch.long),
            torch.zeros(batch, device=ctx.device, dtype=self.context_keys.dtype),
        )

    def _unconditional_centers(
        self,
        codes: torch.Tensor,
        centers_idx: torch.Tensor,
        idx: torch.Tensor,
        num_particles: int,
        *,
        entropy_bonus: float = 0.0,
    ) -> torch.Tensor:
        f_count = int(self.feature_count.item())
        if f_count == 0 or int(self.feature_visits[:f_count].sum().item()) == 0:
            return centers_idx
        global_counts = self.feature_visits.unsqueeze(0).expand(len(codes), -1)
        feat_idx, valid = self._empirical_quantile_features(
            global_counts, idx, num_particles, entropy_bonus=entropy_bonus
        )
        picked = self.feature_centroids[feat_idx].to(device=codes.device, dtype=codes.dtype)
        return torch.where(valid.to(codes.device).unsqueeze(1), picked, centers_idx)

    def transform(self, codes, idx=None, *, base_prior, generator=None, training=True):
        del generator
        if idx is None:
            raise ValueError("VectorFeatureConditionalPrior requires particle row indices")
        centers = base_prior.means() if hasattr(base_prior, "means") else base_prior.z
        centers_idx = centers[idx]
        perturbation = codes - centers_idx

        if self._is_generator_phase(training):
            assert self._pending_feature is not None
            if len(codes) != len(self._pending_feature):
                raise ValueError(
                    f"latent batch size {len(codes)} differs from pending target batch size {len(self._pending_feature)}"
                )
            return self._pending_feature.to(device=codes.device, dtype=codes.dtype) + perturbation

        if int(self.feature_count.item()) == 0 or int(self.context_count.item()) == 0:
            return codes

        ctx = self._resolve_query_context(len(codes))
        if ctx is None:
            selected = self._unconditional_centers(codes, centers_idx, idx, base_prior.num_particles)
            return selected + perturbation

        buckets, _ = self._lookup_buckets_and_dists(ctx)
        counts_2d = self.context_outcomes[buckets]
        feat_idx, valid = self._empirical_quantile_features(counts_2d, idx, base_prior.num_particles)
        picked = self.feature_centroids[feat_idx].to(device=codes.device, dtype=codes.dtype)
        selected = torch.where(valid.to(codes.device).unsqueeze(1), picked, centers_idx)
        return selected + perturbation

    def _per_sample_reconstruction(self, generated: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not isinstance(generated, torch.Tensor) or tuple(generated.shape) != tuple(target.shape):
            raise ValueError(f"generated shape {getattr(generated, 'shape', None)} != target shape {tuple(target.shape)}")
        if not generated.is_floating_point() or not bool(torch.isfinite(generated.detach()).all()):
            raise ValueError("reconstruction requires finite floating predictions")
        reduce_dims = tuple(range(1, generated.ndim))
        if self.reconstruction_loss == "none":
            return torch.zeros((generated.shape[0],), device=generated.device, dtype=generated.dtype)
        if self.reconstruction_loss == "mse":
            diff2 = (generated - target).square()
            return diff2.mean(dim=reduce_dims) if reduce_dims else diff2
        if self.reconstruction_loss == "l1":
            adiff = (generated - target).abs()
            return adiff.mean(dim=reduce_dims) if reduce_dims else adiff
        eps = torch.finfo(generated.dtype).eps
        bce = F.binary_cross_entropy(generated.clamp(eps, 1.0 - eps), target, reduction="none")
        return bce.mean(dim=reduce_dims) if reduce_dims else bce

    def regularize(self, raw_rows, *, sampled_codes=None, indices=None, generated=None, logits=None):
        del sampled_codes, indices, logits
        if self.reconstruction_loss == "none":
            return torch.zeros((), device=raw_rows.device, dtype=raw_rows.dtype)
        if self._target is None or generated is None:
            raise RuntimeError("reconstruction regularization requires an active training_target and generated tensor")
        target = self._target.to(device=generated.device, dtype=generated.dtype)
        per_sample = self._per_sample_reconstruction(generated, target)
        loss = per_sample.mean()
        with torch.no_grad():
            self.last_reconstruction.copy_(loss.detach().to(self.last_reconstruction))
        return loss

    @torch.no_grad()
    def commit_observations(self, contexts: torch.Tensor, features: torch.Tensor) -> None:
        """Deterministically commit a batch of ``(contexts[N, C], features[N, Z])`` observations."""
        num_particles, z_dim = self._require_bound()
        if not isinstance(contexts, torch.Tensor) or not isinstance(features, torch.Tensor):
            raise TypeError("contexts and features must be torch.Tensors")
        if contexts.ndim != 2 or features.ndim != 2:
            raise ValueError("contexts must have shape [N, C] and features must have shape [N, Z]")
        n_obs = int(features.shape[0])
        if int(contexts.shape[0]) != n_obs:
            raise ValueError(f"contexts batch size {contexts.shape[0]} != features batch size {n_obs}")
        if int(contexts.shape[1]) != self.context_dim:
            raise ValueError(f"contexts width {contexts.shape[1]} != context_dim={self.context_dim}")
        if int(features.shape[1]) != z_dim:
            raise ValueError(f"features width {features.shape[1]} != z_dim={z_dim}")
        if n_obs == 0:
            return
        if not bool(torch.isfinite(features).all()) or (self.context_dim > 0 and not bool(torch.isfinite(contexts).all())):
            raise ValueError("commit_observations requires finite contexts and features")

        device = self.feature_centroids.device
        dtype = self.feature_centroids.dtype
        feat_all = features.detach().to(device=device, dtype=dtype)
        ctx_all = contexts.detach().to(device=device, dtype=dtype)
        if self.context_dim > 0:
            ctx_all = ctx_all.clamp(-self.context_clip, self.context_clip)

        f_count = int(self.feature_count.item())
        c_count = int(self.context_count.item())
        updates = int(self.assignment_updates.item())

        for i in range(n_obs):
            feat = feat_all[i]
            ctx = ctx_all[i]
            updates += 1

            if f_count > 0:
                f_dists = torch.linalg.vector_norm(self.feature_centroids[:f_count] - feat, dim=1)
                nearest = int(f_dists.argmin().item())
                min_f_dist = float(f_dists[nearest].item())
            else:
                nearest = 0
                min_f_dist = float("inf")
            if f_count < num_particles and (f_count == 0 or min_f_dist > self.feature_tolerance):
                nearest = f_count
                f_count += 1
            f_visits = int(self.feature_visits[nearest].item()) + 1
            self.feature_centroids[nearest].add_((feat - self.feature_centroids[nearest]) / float(f_visits))
            self.feature_visits[nearest].fill_(f_visits)

            if c_count == 0:
                bucket = None
            elif self.context_dim == 0:
                bucket = 0
            else:
                c_dists = torch.linalg.vector_norm(self.context_keys[:c_count] - ctx, dim=1)
                c_nearest = int(c_dists.argmin().item())
                bucket = c_nearest if float(c_dists[c_nearest].item()) <= self.context_tolerance else None

            if bucket is None:
                if c_count < self.context_capacity:
                    bucket = c_count
                    c_count += 1
                else:
                    bucket = int(self.context_last_update.argmin().item())
                    self.context_evictions.add_(1)
                if self.context_dim > 0:
                    self.context_keys[bucket].copy_(ctx)
                self.context_outcomes[bucket].zero_()
                self.context_visits[bucket].zero_()

            c_visits = int(self.context_visits[bucket].item()) + 1
            if self.context_dim > 0:
                self.context_keys[bucket].add_((ctx - self.context_keys[bucket]) / float(c_visits))
            self.context_outcomes[bucket, nearest].add_(1)
            self.context_visits[bucket].fill_(c_visits)
            self.context_last_update[bucket].fill_(updates)

        self.feature_count.fill_(f_count)
        self.context_count.fill_(c_count)
        self.assignment_updates.fill_(updates)

    @torch.no_grad()
    def export_stats_state(self) -> dict[str, Any]:
        """Export a detached CPU serializable snapshot of prior statistics for federation."""
        num_particles, z_dim = self._require_bound()
        f_count = int(self.feature_count.item())
        c_count = int(self.context_count.item())
        return {
            "format": "vector_feature_prior_stats_v1",
            "z_dim": z_dim,
            "context_dim": self.context_dim,
            "num_particles": num_particles,
            "context_capacity": self.context_capacity,
            "feature_count": f_count,
            "feature_centroids": self.feature_centroids[:f_count].detach().cpu().contiguous().clone(),
            "feature_visits": self.feature_visits[:f_count].detach().cpu().contiguous().clone(),
            "context_count": c_count,
            "context_keys": self.context_keys[:c_count].detach().cpu().contiguous().clone(),
            "context_outcomes": self.context_outcomes[:c_count, :f_count].detach().cpu().contiguous().clone(),
            "context_visits": self.context_visits[:c_count].detach().cpu().contiguous().clone(),
            "context_last_update": self.context_last_update[:c_count].detach().cpu().contiguous().clone(),
            "context_evictions": int(self.context_evictions.item()),
            "assignment_updates": int(self.assignment_updates.item()),
        }

    def _validate_peer_stats(self, peer_stats: Mapping[str, Any]) -> None:
        num_particles, z_dim = self._require_bound()
        if not isinstance(peer_stats, Mapping):
            raise TypeError("peer_stats must be a mapping returned by export_stats_state()")
        if int(peer_stats.get("z_dim", -1)) != z_dim:
            raise ValueError(f"peer z_dim {peer_stats.get('z_dim')} != local z_dim {z_dim}")
        if int(peer_stats.get("context_dim", -1)) != self.context_dim:
            raise ValueError(f"peer context_dim {peer_stats.get('context_dim')} != local context_dim {self.context_dim}")
        if int(peer_stats.get("num_particles", -1)) != num_particles:
            raise ValueError(
                f"peer num_particles {peer_stats.get('num_particles')} != local num_particles {num_particles}"
            )

    @torch.no_grad()
    def merge_stats_state(self, peer_stats: Mapping[str, Any], mode: str = "merge") -> dict[str, Any]:
        """Synchronize prior statistics against ``peer_stats`` under ``mode``.

        Modes:
          * ``"local"``: keep local stats untouched.
          * ``"master"``: overwrite local stats with ``peer_stats``.
          * ``"merge"``: visit-weighted merge of feature centroids, context
            keys, and remapped outcome histograms.
        """
        if mode not in VALID_SYNC_MODES:
            raise ValueError(f"mode must be one of {VALID_SYNC_MODES}, got {mode!r}")
        self._validate_peer_stats(peer_stats)
        if mode == "local":
            return self.export_stats_state()

        num_particles, z_dim = self._require_bound()
        device = self.feature_centroids.device
        dtype = self.feature_centroids.dtype

        p_f_count = int(peer_stats["feature_count"])
        p_c_count = int(peer_stats["context_count"])
        p_centroids = peer_stats["feature_centroids"].to(device=device, dtype=dtype)
        p_f_visits = peer_stats["feature_visits"].to(device=device, dtype=torch.long)
        p_keys = peer_stats["context_keys"].to(device=device, dtype=dtype)
        p_outcomes = peer_stats["context_outcomes"].to(device=device, dtype=torch.long)
        p_c_visits = peer_stats["context_visits"].to(device=device, dtype=torch.long)
        p_c_last = peer_stats["context_last_update"].to(device=device, dtype=torch.long)

        if mode == "master":
            if p_f_count > num_particles or p_c_count > self.context_capacity:
                raise ValueError("peer_stats counts exceed local capacity")
            self.feature_centroids.zero_()
            self.feature_visits.zero_()
            if p_f_count > 0:
                self.feature_centroids[:p_f_count].copy_(p_centroids[:p_f_count])
                self.feature_visits[:p_f_count].copy_(p_f_visits[:p_f_count])
            self.feature_count.fill_(p_f_count)

            self.context_keys.zero_()
            self.context_outcomes.zero_()
            self.context_visits.zero_()
            self.context_last_update.zero_()
            if p_c_count > 0:
                if self.context_dim > 0:
                    self.context_keys[:p_c_count].copy_(p_keys[:p_c_count])
                if p_f_count > 0:
                    self.context_outcomes[:p_c_count, :p_f_count].copy_(p_outcomes[:p_c_count, :p_f_count])
                self.context_visits[:p_c_count].copy_(p_c_visits[:p_c_count])
                self.context_last_update[:p_c_count].copy_(p_c_last[:p_c_count])
            self.context_count.fill_(p_c_count)
            self.context_evictions.fill_(int(peer_stats.get("context_evictions", 0)))
            self.assignment_updates.fill_(int(peer_stats.get("assignment_updates", 0)))
            return self.export_stats_state()

        # mode == "merge": visit-weighted merge of centroids and context buckets
        f_cur = int(self.feature_count.item())
        c_cur = int(self.context_count.item())
        peer_to_merged = torch.zeros(p_f_count, device=device, dtype=torch.long)

        for j in range(p_f_count):
            vj = int(p_f_visits[j].item())
            if vj <= 0:
                continue
            cj = p_centroids[j]
            if f_cur > 0:
                dists = torch.linalg.vector_norm(self.feature_centroids[:f_cur] - cj, dim=1)
                nearest = int(dists.argmin().item())
                min_d = float(dists[nearest].item())
            else:
                nearest = 0
                min_d = float("inf")
            if f_cur < num_particles and (f_cur == 0 or min_d > self.feature_tolerance):
                target_slot = f_cur
                f_cur += 1
                self.feature_centroids[target_slot].copy_(cj)
                self.feature_visits[target_slot].fill_(vj)
            else:
                target_slot = nearest
                v_old = int(self.feature_visits[target_slot].item())
                v_new = v_old + vj
                merged_c = (v_old * self.feature_centroids[target_slot].double() + vj * cj.double()) / float(v_new)
                self.feature_centroids[target_slot].copy_(merged_c.to(dtype=dtype))
                self.feature_visits[target_slot].fill_(v_new)
            peer_to_merged[j] = target_slot

        for b in range(p_c_count):
            vb = int(p_c_visits[b].item())
            if vb <= 0:
                continue
            kb = p_keys[b]
            remapped = torch.zeros(num_particles, device=device, dtype=torch.long)
            if p_f_count > 0:
                remapped.scatter_add_(0, peer_to_merged, p_outcomes[b, :p_f_count])

            if c_cur == 0:
                match_idx = None
                nearest_idx = 0
            elif self.context_dim == 0:
                match_idx = 0
                nearest_idx = 0
            else:
                c_dists = torch.linalg.vector_norm(self.context_keys[:c_cur] - kb, dim=1)
                nearest_idx = int(c_dists.argmin().item())
                match_idx = nearest_idx if float(c_dists[nearest_idx].item()) <= self.context_tolerance else None

            if match_idx is not None:
                target_b = match_idx
                v_old = int(self.context_visits[target_b].item())
                v_new = v_old + vb
                if self.context_dim > 0:
                    merged_k = (v_old * self.context_keys[target_b].double() + vb * kb.double()) / float(v_new)
                    self.context_keys[target_b].copy_(merged_k.to(dtype=dtype))
                self.context_outcomes[target_b].add_(remapped)
                self.context_visits[target_b].fill_(v_new)
                self.context_last_update[target_b].fill_(
                    max(int(self.context_last_update[target_b].item()), int(p_c_last[b].item()))
                )
            elif c_cur < self.context_capacity:
                target_b = c_cur
                c_cur += 1
                if self.context_dim > 0:
                    self.context_keys[target_b].copy_(kb)
                self.context_outcomes[target_b].copy_(remapped)
                self.context_visits[target_b].fill_(vb)
                self.context_last_update[target_b].copy_(p_c_last[b])
            else:
                # At capacity: visit-weighted merge into the nearest bucket to preserve total visit mass.
                target_b = nearest_idx
                v_old = int(self.context_visits[target_b].item())
                v_new = v_old + vb
                if self.context_dim > 0:
                    merged_k = (v_old * self.context_keys[target_b].double() + vb * kb.double()) / float(v_new)
                    self.context_keys[target_b].copy_(merged_k.to(dtype=dtype))
                self.context_outcomes[target_b].add_(remapped)
                self.context_visits[target_b].fill_(v_new)
                self.context_last_update[target_b].fill_(
                    max(int(self.context_last_update[target_b].item()), int(p_c_last[b].item()))
                )

        self.feature_count.fill_(f_cur)
        self.context_count.fill_(c_cur)
        self.context_evictions.add_(int(peer_stats.get("context_evictions", 0)))
        self.assignment_updates.add_(int(peer_stats.get("assignment_updates", 0)))
        return self.export_stats_state()

    def diagnostics(self) -> dict[str, Any]:
        c_count = int(self.context_count.item())
        f_count = int(self.feature_count.item())
        return {
            "manipulator": self.manipulator_spec(),
            "feature_count": f_count,
            "context_count": c_count,
            "context_evictions": int(self.context_evictions.item()),
            "assignment_updates": int(self.assignment_updates.item()),
            f"last_reconstruction_{self.reconstruction_loss}": float(self.last_reconstruction.item()),
            "observation_state_retained": (
                self._target is not None
                or self._pending_context is not None
                or self._pending_feature is not None
            ),
        }


class VectorGAILConditionalPrior(VectorFeatureConditionalPrior):
    """Domain-agnostic batched GAIL core conditional prior manipulator.

    Extends :class:`VectorFeatureConditionalPrior` with:
      1. Prioritized survival/reconstruction anchor paired with a bounded
         sigmoid critic style bonus ``1 + alpha * sigmoid(D)`` (optional linear
         GAN hinge cancellation when ``cancel_linear_gan=True``).
      2. Per-slot ``[B]`` causal discounted return trace and running-moment
         standardized advantage gain ``1 + beta * tanh(A)``, respecting
         per-slot ``episode_reset[B]``.
      3. Entropy-regularized empirical quantile policy over observed context
         outcomes.
      4. Detached Sherman-Morrison / Woodbury RLS associative fast-weight
         operator ``M_assoc`` mapping homogeneous context ``[c, 1]`` to latent
         feature expectations, with exact multi-GPU ``commit_observations``
         parity and exact precision-weighted federated ``merge_stats_state``.
    """

    additive_transform = True
    config_fields = VectorFeatureConditionalPrior.config_fields + (
        "style_bonus_weight",
        "cancel_linear_gan",
        "return_discount",
        "advantage_scale",
        "policy_entropy_bonus",
        "assoc_ridge",
        "assoc_forgetting",
        "assoc_blend_scale",
        "assoc_max_blend",
    )

    def __init__(
        self,
        *,
        style_bonus_weight: float = 0.1,
        cancel_linear_gan: bool = False,
        return_discount: float = 0.99,
        advantage_scale: float = 0.25,
        policy_entropy_bonus: float = 0.01,
        assoc_ridge: float = 0.05,
        assoc_forgetting: float = 1.0,
        assoc_blend_scale: float = 0.25,
        assoc_max_blend: float = 1.0,
        **kwargs: Any,
    ) -> None:
        if not isinstance(cancel_linear_gan, bool):
            raise ValueError("cancel_linear_gan must be a boolean")
        self.style_bonus_weight = _check_float("style_bonus_weight", style_bonus_weight, min_value=0.0)
        self.cancel_linear_gan = cancel_linear_gan
        self.return_discount = _check_float("return_discount", return_discount, min_value=0.0, max_value=1.0, max_strict=True)
        self.advantage_scale = _check_float("advantage_scale", advantage_scale, min_value=0.0, max_value=1.0, max_strict=True)
        self.policy_entropy_bonus = _check_float("policy_entropy_bonus", policy_entropy_bonus, min_value=0.0, max_value=0.5)
        self.assoc_ridge = _check_float("assoc_ridge", assoc_ridge, min_value=0.0)
        self.assoc_forgetting = _check_float(
            "assoc_forgetting", assoc_forgetting, min_value=0.0, min_strict=True, max_value=1.0
        )
        self.assoc_blend_scale = _check_float("assoc_blend_scale", assoc_blend_scale, min_value=0.0, min_strict=True)
        self.assoc_max_blend = _check_float("assoc_max_blend", assoc_max_blend, min_value=0.0, max_value=1.0)
        super().__init__(**kwargs)
        if self.cancel_linear_gan and self.penalty_weight <= 0.0:
            raise ValueError("cancel_linear_gan=True requires positive reconstruction_weight")

        # Per-slot return trace tensors (dynamically sized to batch_size B; stored outside
        # _buffers so GANTrainer EMA buffer copying never fails on batch-sized slots, while
        # still participating in _apply() and strict state_dict() round-trips).
        self._return_trace: torch.Tensor = torch.empty(0)
        self._return_mean: torch.Tensor = torch.empty(0)
        self._return_var: torch.Tensor = torch.empty(0)
        self._slot_gail_updates: torch.Tensor = torch.empty(0, dtype=torch.long)
        self.register_buffer("gail_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("last_style_bonus", torch.zeros(()))
        self.register_buffer("last_advantage_gain", torch.ones(()))

        # Detached float64 RLS associative fast-weight operator M_assoc
        self.register_buffer("assoc_weights", torch.empty(0, 0, dtype=torch.float64))
        self.register_buffer("assoc_cov_inv", torch.empty(0, 0, dtype=torch.float64))
        self.register_buffer("assoc_updates", torch.zeros((), dtype=torch.long))

        self._pending_rewards: torch.Tensor | None = None
        self._pending_style: float | None = None
        self._pending_gain: float | None = None

    @property
    def return_trace(self) -> torch.Tensor:
        return self._return_trace

    @return_trace.setter
    def return_trace(self, value: torch.Tensor) -> None:
        self._return_trace = value

    @property
    def return_mean(self) -> torch.Tensor:
        return self._return_mean

    @return_mean.setter
    def return_mean(self, value: torch.Tensor) -> None:
        self._return_mean = value

    @property
    def return_var(self) -> torch.Tensor:
        return self._return_var

    @return_var.setter
    def return_var(self, value: torch.Tensor) -> None:
        self._return_var = value

    @property
    def slot_gail_updates(self) -> torch.Tensor:
        return self._slot_gail_updates

    @slot_gail_updates.setter
    def slot_gail_updates(self, value: torch.Tensor) -> None:
        self._slot_gail_updates = value

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._return_trace = fn(self._return_trace)
        self._return_mean = fn(self._return_mean)
        self._return_var = fn(self._return_var)
        self._slot_gail_updates = fn(self._slot_gail_updates)
        return self

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        for name in ("return_trace", "return_mean", "return_var", "slot_gail_updates"):
            tensor = getattr(self, f"_{name}")
            destination[prefix + name] = tensor if keep_vars else tensor.detach()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        ref_device = self.gail_updates.device
        handled: list[str] = []
        for name in ("return_trace", "return_mean", "return_var", "slot_gail_updates"):
            key = prefix + name
            if key in state_dict:
                handled.append(key)
                incoming = state_dict[key]
                if isinstance(incoming, torch.Tensor):
                    setattr(self, f"_{name}", incoming.detach().to(device=ref_device).clone())
            elif strict:
                missing_keys.append(key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        for key in handled:
            if key in unexpected_keys:
                unexpected_keys.remove(key)

    def bind(self, base_prior: torch.nn.Module) -> None:
        super().bind(base_prior)
        _, z_dim = self._require_bound()
        z_ref = base_prior.z
        device = z_ref.device
        dtype = z_ref.dtype

        self.return_trace = self.return_trace.to(device=device, dtype=dtype)
        self.return_mean = self.return_mean.to(device=device, dtype=dtype)
        self.return_var = self.return_var.to(device=device, dtype=dtype)
        self.slot_gail_updates = self.slot_gail_updates.to(device=device)
        self.gail_updates = self.gail_updates.to(device=device)
        self.last_style_bonus = self.last_style_bonus.to(device=device, dtype=dtype)
        self.last_advantage_gain = self.last_advantage_gain.to(device=device, dtype=dtype)
        self.assoc_updates = self.assoc_updates.to(device=device)

        aug_dim = self.context_dim + 1 if self.context_dim > 0 else 0
        if aug_dim > 0 and self.assoc_ridge > 0.0:
            expected_w = (z_dim, aug_dim)
            expected_p = (aug_dim, aug_dim)
            if self.assoc_weights.numel():
                if tuple(self.assoc_weights.shape) != expected_w or tuple(self.assoc_cov_inv.shape) != expected_p:
                    raise ValueError(
                        f"GAIL RLS shapes {tuple(self.assoc_weights.shape)}, {tuple(self.assoc_cov_inv.shape)} "
                        f"mismatch bound {expected_w}, {expected_p}"
                    )
                self.assoc_weights = self.assoc_weights.to(device=device, dtype=torch.float64)
                self.assoc_cov_inv = self.assoc_cov_inv.to(device=device, dtype=torch.float64)
            else:
                self.assoc_weights = torch.zeros(expected_w, device=device, dtype=torch.float64)
                self.assoc_cov_inv = (1.0 / self.assoc_ridge) * torch.eye(
                    aug_dim, device=device, dtype=torch.float64
                )
        else:
            self.assoc_weights = torch.empty(0, 0, device=device, dtype=torch.float64)
            self.assoc_cov_inv = torch.empty(0, 0, device=device, dtype=torch.float64)

    def _ensure_slot_buffers(self, batch_size: int) -> None:
        if self.return_trace.numel() == batch_size:
            return
        device = self.feature_centroids.device
        dtype = self.feature_centroids.dtype
        self.return_trace = torch.zeros(batch_size, device=device, dtype=dtype)
        self.return_mean = torch.zeros(batch_size, device=device, dtype=dtype)
        self.return_var = torch.zeros(batch_size, device=device, dtype=dtype)
        self.slot_gail_updates = torch.zeros(batch_size, device=device, dtype=torch.long)

    @torch.no_grad()
    def reset_return_slots(self, episode_reset: torch.Tensor) -> None:
        """Reset causal return trace and running moments only for flagged slots."""
        if not isinstance(episode_reset, torch.Tensor) or episode_reset.dtype != torch.bool or episode_reset.ndim != 1:
            raise ValueError("episode_reset must be a 1D BoolTensor")
        batch_size = int(episode_reset.shape[0])
        self._ensure_slot_buffers(batch_size)
        mask = episode_reset.to(device=self.return_trace.device)
        if not bool(mask.any()):
            return
        self.return_trace = torch.where(mask, torch.zeros_like(self.return_trace), self.return_trace)
        self.return_mean = torch.where(mask, torch.zeros_like(self.return_mean), self.return_mean)
        self.return_var = torch.where(mask, torch.zeros_like(self.return_var), self.return_var)
        self.slot_gail_updates = torch.where(mask, torch.zeros_like(self.slot_gail_updates), self.slot_gail_updates)

    def _on_enter_training_target(self, batch_size: int) -> None:
        self._pending_rewards = None
        self._pending_style = None
        self._pending_gain = None
        self._ensure_slot_buffers(batch_size)
        if self._pending_episode_reset is not None:
            self.reset_return_slots(self._pending_episode_reset)

    @torch.no_grad()
    def _on_exit_training_target(self) -> None:
        if self._pending_rewards is None:
            return
        rewards = self._pending_rewards.to(device=self.return_trace.device, dtype=self.return_trace.dtype)
        batch_size = int(rewards.shape[0])
        self._ensure_slot_buffers(batch_size)
        alpha = 1.0 - self.return_discount
        first = self.slot_gail_updates == 0

        r_cont = self.return_discount * self.return_trace + alpha * rewards
        r_new = torch.where(first, rewards, r_cont)

        diff = r_new - self.return_mean
        mean_cont = self.return_mean + alpha * diff
        var_cont = (1.0 - alpha) * (self.return_var + alpha * diff.square())

        self.return_trace.copy_(r_new)
        self.return_mean.copy_(torch.where(first, rewards, mean_cont))
        self.return_var.copy_(torch.where(first, torch.zeros_like(self.return_var), var_cont))
        self.slot_gail_updates.add_(1)
        self.gail_updates.add_(1)
        if self._pending_style is not None:
            self.last_style_bonus.fill_(self._pending_style)
        if self._pending_gain is not None:
            self.last_advantage_gain.fill_(self._pending_gain)

    def _clear_pending_state(self) -> None:
        super()._clear_pending_state()
        self._pending_rewards = None
        self._pending_style = None
        self._pending_gain = None

    @torch.no_grad()
    def _causal_advantage_gain(self, batch_size: int) -> torch.Tensor:
        self._ensure_slot_buffers(batch_size)
        ones = torch.ones(batch_size, device=self.return_trace.device, dtype=self.return_trace.dtype)
        if self.advantage_scale == 0.0:
            return ones
        ready = self.slot_gail_updates >= 2
        if not bool(ready.any()):
            return ones
        std = self.return_var.clamp_min(0.0).sqrt()
        adv = (self.return_trace - self.return_mean) / (std + 1e-5)
        gain = 1.0 + self.advantage_scale * torch.tanh(adv)
        return torch.where(ready, gain, ones)

    def transform(self, codes, idx=None, *, base_prior, generator=None, training=True):
        del generator
        if idx is None:
            raise ValueError("VectorGAILConditionalPrior requires particle row indices")
        centers = base_prior.means() if hasattr(base_prior, "means") else base_prior.z
        centers_idx = centers[idx]
        perturbation = codes - centers_idx

        if self._is_generator_phase(training):
            assert self._pending_feature is not None
            if len(codes) != len(self._pending_feature):
                raise ValueError(
                    f"latent batch size {len(codes)} differs from pending target batch size {len(self._pending_feature)}"
                )
            return self._pending_feature.to(device=codes.device, dtype=codes.dtype) + perturbation

        f_count = int(self.feature_count.item())
        c_count = int(self.context_count.item())
        if f_count == 0 or c_count == 0:
            return codes

        ctx = self._resolve_query_context(len(codes))
        if ctx is None:
            selected = self._unconditional_centers(
                codes, centers_idx, idx, base_prior.num_particles, entropy_bonus=self.policy_entropy_bonus
            )
            return selected + perturbation

        buckets, min_dists = self._lookup_buckets_and_dists(ctx)
        counts_2d = self.context_outcomes[buckets]
        feat_idx, valid = self._empirical_quantile_features(
            counts_2d, idx, base_prior.num_particles, entropy_bonus=self.policy_entropy_bonus
        )
        picked = self.feature_centroids[feat_idx].to(device=codes.device, dtype=codes.dtype)
        selected_centers = torch.where(valid.to(codes.device).unsqueeze(1), picked, centers_idx)

        if (
            self.context_dim > 0
            and self.assoc_ridge > 0.0
            and self.assoc_max_blend > 0.0
            and self.assoc_weights.numel() > 0
            and int(self.assoc_updates.item()) > 0
        ):
            with torch.no_grad():
                gate = (
                    (min_dists - self.context_tolerance).clamp_min(0.0) / self.assoc_blend_scale
                ).clamp_max(1.0) * self.assoc_max_blend
                if bool((gate > 0.0).any()):
                    ctx64 = ctx.to(device=self.assoc_weights.device, dtype=torch.float64)
                    aug = torch.cat(
                        (ctx64, torch.ones((ctx64.shape[0], 1), device=ctx64.device, dtype=torch.float64)),
                        dim=1,
                    )
                    assoc_pred = aug @ self.assoc_weights.t()
                    centroid_max = float(
                        torch.linalg.vector_norm(self.feature_centroids[:f_count].double(), dim=1).max().item()
                    )
                    max_norm = max(4.0 * self.feature_scale, 2.0 * centroid_max)
                    pred_norms = torch.linalg.vector_norm(assoc_pred, dim=1, keepdim=True).clamp_min(1e-12)
                    scale = (max_norm / pred_norms).clamp_max(1.0)
                    assoc_pred = (assoc_pred * scale).to(device=selected_centers.device, dtype=selected_centers.dtype)
                    g = gate.to(device=selected_centers.device, dtype=selected_centers.dtype).unsqueeze(1)
                    selected_centers = (1.0 - g) * selected_centers + g * assoc_pred

        return selected_centers + perturbation

    def regularize(self, raw_rows, *, sampled_codes=None, indices=None, generated=None, logits=None):
        del sampled_codes, indices
        if self.reconstruction_loss == "none":
            batch = int(generated.shape[0]) if isinstance(generated, torch.Tensor) else (
                int(logits.shape[0]) if isinstance(logits, torch.Tensor) else 1
            )
            per_sample_recon = torch.zeros((batch,), device=raw_rows.device, dtype=raw_rows.dtype)
            anchor_loss = torch.zeros((), device=raw_rows.device, dtype=raw_rows.dtype)
        else:
            if self._target is None or generated is None:
                raise RuntimeError("GAIL anchor regularization requires active training_target and generated tensor")
            target = self._target.to(device=generated.device, dtype=generated.dtype)
            per_sample_recon = self._per_sample_reconstruction(generated, target)
            anchor_loss = per_sample_recon.mean()
            with torch.no_grad():
                self.last_reconstruction.copy_(anchor_loss.detach().to(self.last_reconstruction))

        if logits is None:
            if self.style_bonus_weight == 0.0 and not self.cancel_linear_gan:
                return anchor_loss
            raise ValueError("VectorGAILConditionalPrior requires critic logits when style_bonus_weight > 0 or cancel_linear_gan is True")

        if (
            not isinstance(logits, torch.Tensor)
            or logits.ndim < 1
            or logits.shape[0] < 1
            or not logits.is_floating_point()
            or not bool(torch.isfinite(logits.detach()).all())
        ):
            raise ValueError("GAIL style regularization requires finite floating critic logits [B, ...]")
        logits_vec = logits.reshape(logits.shape[0], -1).mean(dim=1)
        if logits_vec.shape[0] != per_sample_recon.shape[0]:
            raise ValueError(
                f"critic logits batch size {logits_vec.shape[0]} != generated batch size {per_sample_recon.shape[0]}"
            )

        style_bonus = torch.sigmoid(logits_vec)
        gain = self._causal_advantage_gain(logits_vec.shape[0]).to(device=logits_vec.device, dtype=logits_vec.dtype)
        total = anchor_loss - self.style_bonus_weight * (gain * style_bonus).mean()
        if self.cancel_linear_gan:
            total = total + logits_vec.mean() / self.penalty_weight

        with torch.no_grad():
            survival = torch.exp(-per_sample_recon.detach().clamp(min=0.0, max=50.0))
            style_det = style_bonus.detach()
            self._pending_rewards = survival * (1.0 + self.style_bonus_weight * style_det)
            self._pending_style = float(style_det.mean().item())
            self._pending_gain = float(gain.detach().mean().item())
        return total

    @torch.no_grad()
    def commit_observations(self, contexts: torch.Tensor, features: torch.Tensor) -> None:
        """Commit prototype/context stats and apply exact Woodbury RLS batch update."""
        super().commit_observations(contexts, features)
        n_obs = int(features.shape[0])
        if n_obs == 0:
            return
        self.assoc_updates.add_(n_obs)
        if self.context_dim == 0 or self.assoc_ridge <= 0.0 or self.assoc_weights.numel() == 0:
            return

        dev = self.assoc_weights.device
        ctx64 = contexts.detach().to(device=dev, dtype=torch.float64).clamp(-self.context_clip, self.context_clip)
        feat64 = features.detach().to(device=dev, dtype=torch.float64)
        aug = torch.cat((ctx64, torch.ones((n_obs, 1), device=dev, dtype=torch.float64)), dim=1)

        cov = self.assoc_cov_inv
        weights = self.assoc_weights
        xp = aug @ cov  # [N, C+1]
        gram = torch.eye(n_obs, device=dev, dtype=torch.float64) + xp @ aug.t()
        gram = 0.5 * (gram + gram.t())
        kt = torch.linalg.solve(gram, xp)  # [N, C+1]
        residual = feat64 - aug @ weights.t()  # [N, Z]

        w_next = weights + residual.t() @ kt
        cov_next = cov - xp.t() @ kt
        if self.assoc_forgetting < 1.0:
            decay = self.assoc_forgetting ** n_obs
            p0 = (1.0 / self.assoc_ridge) * torch.eye(aug.shape[1], device=dev, dtype=torch.float64)
            cov_next = decay * cov_next + (1.0 - decay) * p0
        cov_next = 0.5 * (cov_next + cov_next.t())
        self.assoc_weights.copy_(w_next)
        self.assoc_cov_inv.copy_(cov_next)

    @torch.no_grad()
    def export_stats_state(self) -> dict[str, Any]:
        state = super().export_stats_state()
        state.update(
            format="vector_gail_prior_stats_v1",
            assoc_ridge=self.assoc_ridge,
            assoc_updates=int(self.assoc_updates.item()),
            assoc_weights=self.assoc_weights.detach().cpu().contiguous().clone(),
            assoc_cov_inv=self.assoc_cov_inv.detach().cpu().contiguous().clone(),
        )
        return state

    @torch.no_grad()
    def merge_stats_state(self, peer_stats: Mapping[str, Any], mode: str = "merge") -> dict[str, Any]:
        super().merge_stats_state(peer_stats, mode=mode)
        if mode == "local":
            return self.export_stats_state()
        if self.context_dim == 0 or self.assoc_ridge <= 0.0 or self.assoc_weights.numel() == 0:
            return self.export_stats_state()
        if "assoc_weights" not in peer_stats or "assoc_cov_inv" not in peer_stats:
            return self.export_stats_state()

        dev = self.assoc_weights.device
        p_w = peer_stats["assoc_weights"].to(device=dev, dtype=torch.float64)
        p_cov = peer_stats["assoc_cov_inv"].to(device=dev, dtype=torch.float64)
        p_upd = int(peer_stats.get("assoc_updates", 0))
        if p_w.shape != self.assoc_weights.shape or p_cov.shape != self.assoc_cov_inv.shape:
            raise ValueError(
                f"peer RLS shapes {tuple(p_w.shape)}, {tuple(p_cov.shape)} "
                f"mismatch local {tuple(self.assoc_weights.shape)}, {tuple(self.assoc_cov_inv.shape)}"
            )

        if mode == "master":
            self.assoc_weights.copy_(p_w)
            self.assoc_cov_inv.copy_(0.5 * (p_cov + p_cov.t()))
            self.assoc_updates.fill_(p_upd)
            return self.export_stats_state()

        # Exact precision-weighted Bayesian / RLS merge:
        #   Lambda_merged = Lambda_local + Lambda_peer - Lambda_0
        #   S_merged      = W_local @ Lambda_local + W_peer @ Lambda_peer
        #   P_merged      = Lambda_merged^{-1},   W_merged = S_merged @ P_merged
        loc_upd = int(self.assoc_updates.item())
        if p_upd == 0:
            return self.export_stats_state()
        if loc_upd == 0:
            self.assoc_weights.copy_(p_w)
            self.assoc_cov_inv.copy_(0.5 * (p_cov + p_cov.t()))
            self.assoc_updates.fill_(p_upd)
            return self.export_stats_state()

        aug_dim = self.assoc_cov_inv.shape[0]
        eye = torch.eye(aug_dim, device=dev, dtype=torch.float64)
        lam0 = self.assoc_ridge * eye
        cov_loc = 0.5 * (self.assoc_cov_inv + self.assoc_cov_inv.t())
        cov_peer = 0.5 * (p_cov + p_cov.t())
        lam_loc = torch.linalg.solve(cov_loc, eye)
        lam_peer = torch.linalg.solve(cov_peer, eye)
        lam_merged = 0.5 * ((lam_loc + lam_peer - lam0) + (lam_loc + lam_peer - lam0).t())
        # Enforce strict SPD floor >= assoc_ridge in case forgetting shrunk precision.
        evals, evecs = torch.linalg.eigh(lam_merged)
        evals_clamped = evals.clamp_min(self.assoc_ridge)
        lam_merged = (evecs * evals_clamped.unsqueeze(0)) @ evecs.t()
        cov_merged = (evecs * (1.0 / evals_clamped).unsqueeze(0)) @ evecs.t()
        cov_merged = 0.5 * (cov_merged + cov_merged.t())

        s_merged = self.assoc_weights @ lam_loc + p_w @ lam_peer
        w_merged = s_merged @ cov_merged
        self.assoc_weights.copy_(w_merged)
        self.assoc_cov_inv.copy_(cov_merged)
        self.assoc_updates.add_(p_upd)
        return self.export_stats_state()

    def diagnostics(self) -> dict[str, Any]:
        result = super().diagnostics()
        result.update(
            gail_updates=int(self.gail_updates.item()),
            assoc_updates=int(self.assoc_updates.item()),
            last_style_bonus=float(self.last_style_bonus.item()),
            last_advantage_gain=float(self.last_advantage_gain.item()),
            assoc_active=bool(self.assoc_weights.numel() > 0 and self.assoc_max_blend > 0.0),
            assoc_weight_norm=(
                float(torch.linalg.vector_norm(self.assoc_weights).item())
                if self.assoc_weights.numel()
                else 0.0
            ),
            observation_state_retained=bool(
                result["observation_state_retained"]
                or self._pending_rewards is not None
                or self._pending_style is not None
                or self._pending_gain is not None
            ),
        )
        return result


def _validate_positive_ascending_ints(name: str, values: Sequence[int]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of strictly ascending positive ints, got {values!r}")
    out: list[int] = []
    for item in values:
        val = _check_int(f"{name} entry", item, minimum=1)
        if out and val <= out[-1]:
            raise ValueError(f"{name} must be strictly ascending positive ints, got {values!r}")
        out.append(val)
    return tuple(out)


def _validate_positive_floats(name: str, values: Sequence[float]) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of positive finite floats, got {values!r}")
    return tuple(_check_float(f"{name} entry", item, min_value=0.0, min_strict=True) for item in values)


def _validate_int_tuple(name: str, values: Sequence[int]) -> tuple[int, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of ints, got {values!r}")
    out: list[int] = []
    for item in values:
        if type(item) is not int:
            raise ValueError(f"{name} entries must be ints, got {item!r}")
        out.append(item)
    return tuple(out)


def _validate_gate_init_bias(
    value: float | Sequence[float] | None,
) -> float | tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _check_float("gate_init_bias", value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(_check_float(f"gate_init_bias[{i}]", v) for i, v in enumerate(value))
    raise ValueError(f"invalid gate_init_bias: {value!r}")


def _make_orthogonal_rff_weights(
    num_freqs: int,
    in_dim: int,
    omega: float,
    seed: int,
) -> torch.Tensor:
    """Construct seeded orthogonal Gaussian RFF frequencies [num_freqs, in_dim] without norms."""
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        blocks: list[torch.Tensor] = []
        n_blocks = (num_freqs + in_dim - 1) // in_dim
        scale = omega / math.sqrt(float(in_dim))
        for _ in range(n_blocks):
            raw = torch.randn((in_dim, in_dim), generator=gen, dtype=torch.float64)
            q_mat, r_mat = torch.linalg.qr(raw, mode="reduced")
            signs = torch.where(torch.diagonal(r_mat) >= 0.0, 1.0, -1.0)
            q_orth = q_mat * signs.unsqueeze(0)
            radii = (
                torch.randn((in_dim, in_dim), generator=gen, dtype=torch.float64)
                .square()
                .sum(dim=-1, keepdim=True)
                .sqrt()
            )
            blocks.append((q_orth * radii * scale).to(dtype=torch.float32))
        return torch.cat(blocks, dim=0)[:num_freqs].contiguous()


class VectorCausalContractionPrior(PriorManipulator):
    """Pure-adversarial generalized batched ``[B, T, D]`` and ``B=1`` causal contraction prior.

    Composes all four ParticleStream pure-adversarial causal memory primitives
    into a single domain-agnostic :class:`PriorManipulator`:

    1. **Causal decay-reset scans** (:mod:`particlestream.causal_scan`) for
       episode-isolated context EMA traces and online prediction-drift
       accumulation with exact ``0.0`` future and cross-episode leakage.
    2. **Multi-scale zero-norm RFF Delta-Rule memory**
       (:mod:`particlestream.rff_memory`) supporting both multi-bandwidth banks
       (``rff_omegas``) and multi-window scales (``rff_k_wins``), written
       strictly post-commit on clean context-target pairs and queried read-only
       during generation and evaluation.
    3. **Bounded stick-breaking copy gate & self-regulating Dirac thermostat**
       (:mod:`particlestream.copy_gate`) blending generator outputs with
       debiased associative recalls at closed-loop gain ``<= 1.0`` and bit-exact
       pass-through on memory miss or ``disable_memory=True``. Trainable gate
       parameters update strictly through pure-adversarial critic gradients
       under ``particlegan`` ``unified_v22`` (``penalty_weight=0.0``).
    4. **Causal self-feeding rollout contraction**
       (:mod:`particlestream.rollout_contraction`) enforcing the
       ``clean_d_self_g`` contract: conditional critic ``D_cond`` stays strictly
       on clean pairs while generator ``G`` contracts both clean and drifted
       self-fed trajectories (with optional unconditional manifold critic
       ``D_man``).

    Architectural invariants:
      * ``_fwad_path_is_attn_free = True``
      * Zero normalization layers or ops, zero softmax ops, zero ``nn.Sigmoid``
        or ``nn.Tanh`` modules, zero output squashing.
      * Strictly zero auxiliary losses (``penalty_weight == 0.0`` always; no
        CE, KL, MSE, L1, SmoothL1, Huber, or BCE terms).
    """

    _fwad_path_is_attn_free: bool = True
    additive_transform: bool = True
    config_fields = (
        "target_dim",
        "context_dim",
        "encoder_seed",
        "context_clip",
        "disable_memory",
        "scan_decay",
        "drift_decay",
        "drift_scale",
        "drift_clip",
        "rff_update_mode",
        "rff_k_wins",
        "rff_omegas",
        "rff_d_k",
        "rff_gamma",
        "rls_reg",
        "rls_p_cap_mult",
        "rls_clamp_recall",
        "rls_var_tau",
        "rls_var_power",
        "rls_var_min_leverage",
        "value_center",
        "differentiable_rff",
        "hit_deadzone",
        "hit_full",
        "unbias_clamp",
        "gate_hidden_dim",
        "gate_init_bias",
        "train_copy_drop_prob",
        "thermostat_max_drop",
        "thermostat_tol",
        "thermostat_drop_threshold",
        "contraction_mode",
        "contraction_max_p_self",
        "contraction_warmup_steps",
        "contraction_ramp_steps",
        "contraction_period",
        "contraction_phases",
        "contraction_clean_prefix_len",
        "contraction_self_g_weight",
        "keep_memory_clean",
    )

    def __init__(
        self,
        *,
        target_dim: int | None = None,
        context_dim: int = 0,
        encoder_seed: int = 0,
        context_clip: float = 8.0,
        disable_memory: bool = False,
        scan_decay: float = 0.5,
        drift_decay: float = 0.85,
        drift_scale: float = 0.25,
        drift_clip: float = 4.0,
        rff_update_mode: str = "delta",
        rff_k_wins: Sequence[int] = (1,),
        rff_omegas: Sequence[float] = (1.5, 3.5),
        rff_d_k: int = 512,
        rff_gamma: float = 0.999,
        rls_reg: float = 0.01,
        rls_p_cap_mult: float = 10.0,
        rls_clamp_recall: bool = False,
        rls_var_tau: float = 0.0,
        rls_var_power: int = 2,
        rls_var_min_leverage: float = 0.5,
        value_center: float = 0.0,
        differentiable_rff: bool = False,
        hit_deadzone: float = 0.25,
        hit_full: float = 0.80,
        unbias_clamp: float = 0.85,
        gate_hidden_dim: int | None = None,
        gate_init_bias: float | Sequence[float] | None = None,
        train_copy_drop_prob: float = 0.0,
        thermostat_max_drop: float = 0.25,
        thermostat_tol: float = 1e-4,
        thermostat_drop_threshold: float = 1e-3,
        contraction_mode: str = "clean_d_self_g",
        contraction_max_p_self: float = 0.75,
        contraction_warmup_steps: int = 80,
        contraction_ramp_steps: int = 160,
        contraction_period: int = 6,
        contraction_phases: Sequence[int] = (2, 4),
        contraction_clean_prefix_len: int = 1,
        contraction_self_g_weight: float = 1.0,
        keep_memory_clean: bool = True,
    ) -> None:
        super().__init__(penalty_weight=0.0)
        if target_dim is not None:
            target_dim = _check_int("target_dim", target_dim, minimum=1)
        self.target_dim = target_dim
        self.context_dim = _check_int("context_dim", context_dim, minimum=0)
        self.encoder_seed = _check_int("encoder_seed", encoder_seed, minimum=0)
        self.context_clip = _check_float("context_clip", context_clip, min_value=0.0, min_strict=True)
        if not isinstance(disable_memory, bool):
            raise ValueError(f"disable_memory must be a bool, got {disable_memory!r}")
        self.disable_memory = disable_memory
        self.scan_decay = _check_float("scan_decay", scan_decay, min_value=0.0, max_value=1.0)
        self.drift_decay = _check_float("drift_decay", drift_decay, min_value=0.0, max_value=1.0)
        self.drift_scale = _check_float("drift_scale", drift_scale, min_value=0.0)
        self.drift_clip = _check_float("drift_clip", drift_clip, min_value=0.0, min_strict=True)
        if rff_update_mode not in ("delta", "rls"):
            raise ValueError(f"rff_update_mode must be 'delta' or 'rls', got {rff_update_mode!r}")
        self.rff_update_mode = rff_update_mode
        self.rff_k_wins = _validate_positive_ascending_ints("rff_k_wins", rff_k_wins)
        self.rff_omegas = _validate_positive_floats("rff_omegas", rff_omegas)
        self.rff_d_k = _check_int("rff_d_k", rff_d_k, minimum=1)
        if self.rff_update_mode == "rls" and (self.rff_d_k < 2 or self.rff_d_k % 2 != 0):
            raise ValueError(
                f"rff_d_k must be an even integer >= 2 for rff_update_mode='rls', got {self.rff_d_k!r}"
            )
        self.rff_gamma = _check_float("rff_gamma", rff_gamma, min_value=0.0, max_value=1.0)
        if self.rff_update_mode == "rls" and self.rff_gamma <= 0.0:
            raise ValueError(f"rff_gamma must be > 0.0 for rff_update_mode='rls', got {self.rff_gamma!r}")
        self.rls_reg = _check_float("rls_reg", rls_reg, min_value=0.0, min_strict=True)
        self.rls_p_cap_mult = _check_float("rls_p_cap_mult", rls_p_cap_mult, min_value=1.0)
        if not isinstance(rls_clamp_recall, bool):
            raise ValueError(f"rls_clamp_recall must be a bool, got {rls_clamp_recall!r}")
        self.rls_clamp_recall = rls_clamp_recall
        self.rls_var_tau = _check_float("rls_var_tau", rls_var_tau, min_value=0.0)
        self.rls_var_power = _check_int("rls_var_power", rls_var_power, minimum=1)
        self.rls_var_min_leverage = _check_float(
            "rls_var_min_leverage", rls_var_min_leverage, min_value=0.0, max_value=1.0
        )
        self.value_center = _check_float("value_center", value_center)
        if not isinstance(differentiable_rff, bool):
            raise ValueError(f"differentiable_rff must be a bool, got {differentiable_rff!r}")
        self.differentiable_rff = differentiable_rff
        self.hit_deadzone = _check_float("hit_deadzone", hit_deadzone, min_value=0.0, max_value=1.0)
        self.hit_full = _check_float("hit_full", hit_full, min_value=self.hit_deadzone, max_value=1.0)
        self.unbias_clamp = _check_float("unbias_clamp", unbias_clamp, min_value=0.0, min_strict=True)
        self.gate_hidden_dim = (
            None if gate_hidden_dim is None else _check_int("gate_hidden_dim", gate_hidden_dim, minimum=1)
        )
        self.gate_init_bias = _validate_gate_init_bias(gate_init_bias)
        self.train_copy_drop_prob = _check_float(
            "train_copy_drop_prob", train_copy_drop_prob, min_value=0.0, max_value=1.0
        )
        self.thermostat_max_drop = _check_float("thermostat_max_drop", thermostat_max_drop, min_value=0.0, max_value=1.0)
        self.thermostat_tol = _check_float("thermostat_tol", thermostat_tol, min_value=0.0)
        self.thermostat_drop_threshold = _check_float(
            "thermostat_drop_threshold", thermostat_drop_threshold, min_value=0.0
        )

        phases_tuple = _validate_int_tuple("contraction_phases", contraction_phases)
        self.contraction_schedule = RolloutContractionSchedule(
            mode=contraction_mode,
            max_p_self=contraction_max_p_self,
            warmup_steps=contraction_warmup_steps,
            ramp_steps=contraction_ramp_steps,
            period=contraction_period,
            phases=phases_tuple,
            clean_prefix_len=contraction_clean_prefix_len,
            self_g_weight=contraction_self_g_weight,
            keep_memory_clean=keep_memory_clean,
        )
        self.contraction_mode = self.contraction_schedule.mode
        self.contraction_max_p_self = self.contraction_schedule.max_p_self
        self.contraction_warmup_steps = self.contraction_schedule.warmup_steps
        self.contraction_ramp_steps = self.contraction_schedule.ramp_steps
        self.contraction_period = self.contraction_schedule.period
        self.contraction_phases = self.contraction_schedule.phases
        self.contraction_clean_prefix_len = self.contraction_schedule.clean_prefix_len
        self.contraction_self_g_weight = self.contraction_schedule.self_g_weight
        self.keep_memory_clean = self.contraction_schedule.keep_memory_clean

        self.num_banks = len(self.rff_omegas)
        self.heads_per_bank = len(self.rff_k_wins)
        self.num_heads = self.num_banks * self.heads_per_bank
        self.k_max = self.rff_k_wins[-1]
        self.gate_ctx_dim = (2 * self.context_dim + 2 * self.num_heads) if self.context_dim > 0 else 0
        self._rls_num_freqs = self.rff_d_k // 2
        self._rls_scale = 1.0 / math.sqrt(float(max(1, self._rls_num_freqs)))
        self._head_k_wins: tuple[int, ...] = tuple(
            k_h for _ in self.rff_omegas for k_h in self.rff_k_wins
        )

        # Primitive 3: zero-norm stick-breaking copy gate & Dirac thermostat.
        # Copy-gate parameter shapes depend solely on (context_dim, num_heads),
        # never on target_dim, so opt_g registers them immediately even when target_dim=None.
        if self.context_dim > 0:
            self.copy_gate: StickBreakingCopyGate | None = StickBreakingCopyGate(
                d_ctx=self.gate_ctx_dim,
                num_heads=self.num_heads,
                hit_deadzone=self.hit_deadzone,
                hit_full=self.hit_full,
                unbias_clamp=self.unbias_clamp,
                gate_hidden_dim=self.gate_hidden_dim,
                init_bias=self.gate_init_bias,
            )
            if self.rff_update_mode == "rls":
                h_idx = 0
                for b_idx, omega in enumerate(self.rff_omegas):
                    for w_idx, k_h in enumerate(self.rff_k_wins):
                        self.register_buffer(
                            f"rls_w_{h_idx}",
                            _make_orthogonal_rff_weights(
                                self._rls_num_freqs,
                                k_h * self.context_dim,
                                omega,
                                self.encoder_seed + 1009 * (b_idx + 1) + 97 * w_idx,
                            ),
                        )
                        h_idx += 1
        else:
            self.copy_gate = None
        self.thermostat = SelfRegulatingDiracThermostat(
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            max_drop=self.thermostat_max_drop,
            tol=self.thermostat_tol,
            drop_threshold=self.thermostat_drop_threshold,
        )
        # Primitive 4: causal self-feeding rollout contraction module (zero params, zero buffers).
        self.contraction = CausalSelfFeedContraction(self.contraction_schedule)

        # Primitive 2: multi-scale zero-norm RFF Delta-Rule memory bank (zero trainable params).
        self.rff_bank = nn.ModuleList()
        self._resolved_target_dim: int | None = None
        self._error_proj: torch.Tensor = torch.empty(0, 0)
        self._summary_proj: torch.Tensor = torch.empty(0, 0)
        if self.target_dim is not None and self.context_dim > 0:
            self._ensure_memory_bank(self.target_dim, device=torch.device("cpu"), dtype=torch.float32)

        # Fixed-shape diagnostic buffers (safe with GANTrainer EMA buffer copies).
        self.register_buffer("online_updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("self_feed_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("last_mean_hit", torch.zeros(()))
        self.register_buffer("last_copy_weight", torch.zeros(()))
        self.register_buffer("last_thermostat_p_drop", torch.zeros(()))

        # Dynamic-shape online lane state tensors persisted via _save_to_state_dict /
        # _load_from_state_dict so B=1 and B>1 lanes never conflict with EMA buffers.
        self._online_slot_count: int = 0
        self._online_rff_states: list[torch.Tensor] = []
        self._online_scan_state: torch.Tensor = torch.empty(0, 0)
        self._online_drift_state: torch.Tensor = torch.empty(0, 0)
        self._online_prev_ctx: torch.Tensor = torch.empty(0, 0)
        self._online_has_prev: torch.Tensor = torch.empty(0, dtype=torch.bool)
        self._thermo_target_ring: torch.Tensor = torch.empty(0, 0)
        self._thermo_hit_ring: torch.Tensor = torch.empty(0, 0)
        self._thermo_ring_count: int = 0

        self._routing_gen = torch.Generator(device="cpu")
        self._routing_gen.manual_seed(self.encoder_seed + 17)
        self._thermostat_gen = torch.Generator(device="cpu")
        self._thermostat_gen.manual_seed(self.encoder_seed + 31)

        self._target: torch.Tensor | None = None
        self._pending_context: torch.Tensor | None = None
        self._pending_ctx_self: torch.Tensor | None = None
        self._pending_episode_reset: torch.Tensor | None = None
        self._pending_fake_d: torch.Tensor | None = None
        self._step_self_feed_active: bool = False
        self._phase: int = 0
        self._explicit_phase: str | None = None
        self._active_phase: str | None = None
        self._eval_context: torch.Tensor | None = None

    def _ref_device_dtype(self) -> tuple[torch.device, torch.dtype]:
        if self.copy_gate is not None:
            p = self.copy_gate.copy_gate.weight
            return p.device, p.dtype
        return self.last_mean_hit.device, self.last_mean_hit.dtype

    def _build_orthogonal_proj(
        self,
        tag: str,
        out_dim: int,
        in_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        key = _qr.key("VectorCausalContractionPrior", tag, self.encoder_seed, out_dim, in_dim)
        return _qr.semi_orthogonal(key, out_dim, in_dim).to(device=device, dtype=dtype).contiguous()

    def _ensure_memory_bank(
        self,
        flat_target_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if self.target_dim is not None and flat_target_dim != self.target_dim:
            raise ValueError(
                f"target flattened dim {flat_target_dim} != configured target_dim={self.target_dim}"
            )
        if self._resolved_target_dim is not None:
            if flat_target_dim != self._resolved_target_dim:
                raise ValueError(
                    f"target flattened dim {flat_target_dim} != bound target_dim={self._resolved_target_dim}"
                )
            return
        self._resolved_target_dim = flat_target_dim
        if self.context_dim == 0:
            return
        if self.rff_update_mode == "delta":
            self.rff_bank = nn.ModuleList(
                [
                    MultiScaleRFFDeltaMemory(
                        dim=self.context_dim,
                        value_dim=flat_target_dim,
                        k_wins=self.rff_k_wins,
                        d_k=self.rff_d_k,
                        omega=omega,
                        gamma=self.rff_gamma,
                        seed=self.encoder_seed + 1009 * (idx + 1),
                        differentiable=self.differentiable_rff,
                    ).to(device=device, dtype=dtype)
                    for idx, omega in enumerate(self.rff_omegas)
                ]
            )
        self._error_proj = self._build_orthogonal_proj(
            "error_proj", self.context_dim, flat_target_dim, device=device, dtype=dtype
        )
        summary_dim = min(flat_target_dim, 16)
        self._summary_proj = self._build_orthogonal_proj(
            "thermo_summary", summary_dim, flat_target_dim, device=device, dtype=dtype
        )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self._error_proj.numel():
            self._error_proj = fn(self._error_proj)
        if self._summary_proj.numel():
            self._summary_proj = fn(self._summary_proj)
        self._online_rff_states = [fn(st) for st in self._online_rff_states]
        if self._online_scan_state.numel():
            self._online_scan_state = fn(self._online_scan_state)
        if self._online_drift_state.numel():
            self._online_drift_state = fn(self._online_drift_state)
        if self._online_prev_ctx.numel():
            self._online_prev_ctx = fn(self._online_prev_ctx)
        if self._online_has_prev.numel():
            self._online_has_prev = fn(self._online_has_prev)
        if self._thermo_target_ring.numel():
            self._thermo_target_ring = fn(self._thermo_target_ring)
        if self._thermo_hit_ring.numel():
            self._thermo_hit_ring = fn(self._thermo_hit_ring)
        return self

    def bind(self, base_prior: nn.Module) -> None:
        z_ref = base_prior.z
        device = z_ref.device
        dtype = z_ref.dtype
        self.to(device=device, dtype=dtype)
        self.online_updates = self.online_updates.to(device=device)
        self.self_feed_steps = self.self_feed_steps.to(device=device)
        self.last_mean_hit = self.last_mean_hit.to(device=device, dtype=dtype)
        self.last_copy_weight = self.last_copy_weight.to(device=device, dtype=dtype)
        self.last_thermostat_p_drop = self.last_thermostat_p_drop.to(device=device, dtype=dtype)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        ref_dev = self.online_updates.device
        destination[prefix + "_resolved_target_dim"] = torch.tensor(
            -1 if self._resolved_target_dim is None else self._resolved_target_dim,
            device=ref_dev,
            dtype=torch.long,
        )
        destination[prefix + "_online_slot_count"] = torch.tensor(
            self._online_slot_count, device=ref_dev, dtype=torch.long
        )
        destination[prefix + "_thermo_ring_count"] = torch.tensor(
            self._thermo_ring_count, device=ref_dev, dtype=torch.long
        )
        for name, tensor in (
            ("_error_proj", self._error_proj),
            ("_summary_proj", self._summary_proj),
            ("_online_scan_state", self._online_scan_state),
            ("_online_drift_state", self._online_drift_state),
            ("_online_prev_ctx", self._online_prev_ctx),
            ("_online_has_prev", self._online_has_prev),
            ("_thermo_target_ring", self._thermo_target_ring),
            ("_thermo_hit_ring", self._thermo_hit_ring),
        ):
            destination[prefix + name] = tensor if keep_vars else tensor.detach()
        for idx, st in enumerate(self._online_rff_states):
            destination[prefix + f"_online_rff_state_{idx}"] = st if keep_vars else st.detach()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        ref_dev, ref_dtype = self._ref_device_dtype()
        rtd_key = prefix + "_resolved_target_dim"
        handled: list[str] = []
        if rtd_key in state_dict:
            handled.append(rtd_key)
            rtd_val = int(state_dict[rtd_key].item())
            if rtd_val > 0 and self._resolved_target_dim is None and self.context_dim > 0:
                self._ensure_memory_bank(rtd_val, device=ref_dev, dtype=ref_dtype)
            elif rtd_val > 0:
                self._resolved_target_dim = rtd_val
        elif strict:
            missing_keys.append(rtd_key)

        for scalar_name in ("_online_slot_count", "_thermo_ring_count"):
            k = prefix + scalar_name
            if k in state_dict:
                handled.append(k)
                setattr(self, scalar_name, int(state_dict[k].item()))
            elif strict:
                missing_keys.append(k)

        for tensor_name in (
            "_error_proj",
            "_summary_proj",
            "_online_scan_state",
            "_online_drift_state",
            "_online_prev_ctx",
            "_online_has_prev",
            "_thermo_target_ring",
            "_thermo_hit_ring",
        ):
            k = prefix + tensor_name
            if k in state_dict:
                handled.append(k)
                incoming = state_dict[k]
                if isinstance(incoming, torch.Tensor):
                    setattr(self, tensor_name, incoming.detach().to(device=ref_dev).clone())
            elif strict:
                missing_keys.append(k)

        loaded_rff: list[torch.Tensor] = []
        state_count = self.num_heads if self.rff_update_mode == "rls" else self.num_banks
        for idx in range(state_count):
            k = prefix + f"_online_rff_state_{idx}"
            if k in state_dict:
                handled.append(k)
                incoming = state_dict[k]
                if isinstance(incoming, torch.Tensor):
                    loaded_rff.append(incoming.detach().to(device=ref_dev).clone())
        self._online_rff_states = loaded_rff

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        for k in handled:
            if k in unexpected_keys:
                unexpected_keys.remove(k)

    # ------------------------------------------------------------------
    # Zero-norm paired ORF Sherman-Morrison RLS helpers (rff_update_mode="rls")
    # ------------------------------------------------------------------

    def _rls_head_state_dim(self, target_dim: int) -> int:
        d_k = self.rff_d_k
        return target_dim * d_k + d_k * d_k + d_k + self.k_max * self.context_dim + 1

    def _init_rls_head_state(
        self,
        batch_size: int,
        target_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        d_k = self.rff_d_k
        s_mat = torch.zeros((batch_size, target_dim, d_k), device=device, dtype=dtype)
        p_eye = torch.eye(d_k, device=device, dtype=dtype) * (1.0 / self.rls_reg)
        p_mat = p_eye.unsqueeze(0).expand(batch_size, d_k, d_k).clone()
        v_vec = torch.zeros((batch_size, d_k), device=device, dtype=dtype)
        tail = torch.zeros((batch_size, self.k_max, self.context_dim), device=device, dtype=dtype)
        tail_len = torch.zeros((batch_size, 1), device=device, dtype=dtype)
        return self._pack_rls_head_state(s_mat, p_mat, v_vec, tail, tail_len)

    def _pack_rls_head_state(
        self,
        s_mat: torch.Tensor,
        p_mat: torch.Tensor,
        v_vec: torch.Tensor,
        tail: torch.Tensor,
        tail_len: torch.Tensor,
    ) -> torch.Tensor:
        batch = s_mat.shape[0]
        dtype = s_mat.dtype
        dev = s_mat.device
        return torch.cat(
            (
                s_mat.reshape(batch, -1),
                p_mat.to(device=dev, dtype=dtype).reshape(batch, -1),
                v_vec.to(device=dev, dtype=dtype).reshape(batch, -1),
                tail.to(device=dev, dtype=dtype).reshape(batch, -1),
                tail_len.detach().to(device=dev, dtype=dtype).reshape(batch, 1),
            ),
            dim=-1,
        )

    def _unpack_rls_head_state(
        self,
        state: torch.Tensor,
        target_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = state.shape[0]
        d_k = self.rff_d_k
        s_n = target_dim * d_k
        p_n = d_k * d_k
        v_n = d_k
        t_n = self.k_max * self.context_dim
        off = 0
        s_mat = state[:, off : off + s_n].reshape(batch, target_dim, d_k)
        off += s_n
        p_mat = state[:, off : off + p_n].reshape(batch, d_k, d_k)
        off += p_n
        v_vec = state[:, off : off + v_n].reshape(batch, d_k)
        off += v_n
        tail = state[:, off : off + t_n].reshape(batch, self.k_max, self.context_dim)
        tail_len = state[:, -1:].detach().round().to(dtype=torch.long).clamp(0, self.k_max)
        return s_mat, p_mat, v_vec, tail, tail_len

    def _rls_features(
        self,
        head_idx: int,
        u: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        w_h: torch.Tensor = getattr(self, f"rls_w_{head_idx}")
        if w_h.device != device or w_h.dtype != dtype:
            w_h = w_h.to(device=device, dtype=dtype)
        proj = F.linear(u, w_h)
        return torch.cat((torch.cos(proj), torch.sin(proj)), dim=-1) * self._rls_scale

    def _rls_read_head(
        self,
        head_idx: int,
        s_mat: torch.Tensor,
        p_mat: torch.Tensor,
        v_vec: torch.Tensor,
        u_q: torch.Tensor,
        q_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = s_mat.device
        wd = s_mat.dtype
        k_q = self._rls_features(head_idx, u_q, dev, wd)
        rec_h = torch.bmm(s_mat, k_q.unsqueeze(-1)).squeeze(-1)
        if self.rls_clamp_recall:
            lo = 1e-6 - self.value_center
            hi = (1.0 - 1e-6) - self.value_center
            rec_h = rec_h.clamp(lo, hi)
        p_k = torch.bmm(p_mat, k_q.unsqueeze(-1)).squeeze(-1)
        quad = (p_k * k_q).sum(dim=-1)
        hit_h = (1.0 - self.rls_reg * quad).clamp(0.0, 1.0)
        if self.rls_var_tau > 0.0:
            pred_var = F.relu((v_vec * k_q).sum(dim=-1))
            ratio = pred_var / self.rls_var_tau
            if self.rls_var_power == 1:
                denom = 1.0 + ratio
            elif self.rls_var_power == 2:
                denom = 1.0 + ratio * ratio
            else:
                denom = 1.0 + ratio.pow(self.rls_var_power)
            hit_h = hit_h * (1.0 / denom)
        rec_h = torch.where(q_valid.unsqueeze(-1), rec_h, rec_h.new_zeros(()))
        hit_h = torch.where(q_valid, hit_h, hit_h.new_zeros(()))
        return rec_h, hit_h

    def _rls_write_head(
        self,
        head_idx: int,
        s_mat: torch.Tensor,
        p_mat: torch.Tensor,
        v_vec: torch.Tensor,
        u_w: torch.Tensor,
        v_target: torch.Tensor,
        write_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = s_mat.device
        wd = s_mat.dtype
        k_w = self._rls_features(head_idx, u_w, dev, wd)
        q = torch.bmm(p_mat, k_w.unsqueeze(-1)).squeeze(-1)
        quad_prev = (k_w * q).sum(dim=-1)
        lev_prev = (1.0 - self.rls_reg * quad_prev).clamp(0.0, 1.0)
        gain = q / (self.rff_gamma + quad_prev).unsqueeze(-1)
        pred_prev = torch.bmm(s_mat, k_w.unsqueeze(-1)).squeeze(-1)
        err = v_target - pred_prev
        s_upd = s_mat + err.unsqueeze(-1) * gain.unsqueeze(1)
        err_msd = err.square().mean(dim=-1)
        obs_var = torch.where(
            lev_prev >= self.rls_var_min_leverage,
            err_msd,
            err_msd.new_zeros(()),
        )
        pred_var_prev = (v_vec * k_w).sum(dim=-1)
        v_upd = v_vec + (obs_var - pred_var_prev).unsqueeze(-1) * gain
        p_upd = p_mat - gain.unsqueeze(-1) * q.unsqueeze(1)
        if self.rff_gamma < 1.0:
            p_upd = p_upd / self.rff_gamma
            diag_max = torch.diagonal(p_upd, dim1=-2, dim2=-1).amax(dim=-1)
            p_cap = self.rls_p_cap_mult / self.rls_reg
            cap_scale = torch.where(
                diag_max > p_cap,
                p_cap / diag_max.clamp_min(p_cap),
                diag_max.new_ones(()),
            )
            p_upd = p_upd * cap_scale[:, None, None]
        s_next = torch.where(write_mask[:, None, None], s_upd, s_mat)
        p_next = torch.where(write_mask[:, None, None], p_upd, p_mat)
        v_next = torch.where(write_mask[:, None], v_upd, v_vec)
        return s_next, p_next, v_next

    # ------------------------------------------------------------------
    # Chunked [B, T, D] functional API (Primitives 1-4)
    # ------------------------------------------------------------------

    def chunk_state_dim(self, *, target_dim: int | None = None) -> int:
        """Total packed width of ``init_chunk_state(B)`` for ``[B, T, D]`` chunk carry."""
        if self.context_dim == 0:
            return 0
        eff_tdim = target_dim if target_dim is not None else (
            self._resolved_target_dim if self._resolved_target_dim is not None else self.target_dim
        )
        if eff_tdim is None:
            raise ValueError("target_dim must be configured or supplied to compute chunk_state_dim")
        dev, dtype = self._ref_device_dtype()
        self._ensure_memory_bank(eff_tdim, device=dev, dtype=dtype)
        if self.rff_update_mode == "rls":
            rff_total = self.num_heads * self._rls_head_state_dim(eff_tdim)
        else:
            rff_total = sum(int(mem.state_dim) for mem in self.rff_bank)
        # Layout: [scan_state (C), prev_target_carry (D), rff_state_0, ..., rff_state_{M-1}]
        return self.context_dim + eff_tdim + rff_total

    def init_chunk_state(
        self,
        batch_size: int,
        *,
        target_dim: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Return an initialized packed chunk state ``[B, chunk_state_dim]``."""
        batch = _check_int("batch_size", batch_size, minimum=1)
        ref_dev, ref_dtype = self._ref_device_dtype()
        eff_dev = ref_dev if device is None else torch.device(device)
        eff_dtype = ref_dtype if dtype is None else dtype
        if self.context_dim == 0:
            return torch.zeros((batch, 0), device=eff_dev, dtype=eff_dtype)
        eff_tdim = target_dim if target_dim is not None else (
            self._resolved_target_dim if self._resolved_target_dim is not None else self.target_dim
        )
        if eff_tdim is None:
            raise ValueError("target_dim must be configured or supplied to compute init_chunk_state")
        self._ensure_memory_bank(eff_tdim, device=eff_dev, dtype=eff_dtype)
        if self.rff_update_mode == "rls":
            scan0 = torch.zeros((batch, self.context_dim), device=eff_dev, dtype=eff_dtype)
            prev_t0 = torch.zeros((batch, eff_tdim), device=eff_dev, dtype=eff_dtype)
            rff0 = [
                self._init_rls_head_state(batch, eff_tdim, device=eff_dev, dtype=eff_dtype)
                for _ in range(self.num_heads)
            ]
            return self._pack_chunk_state(scan0, prev_t0, rff0)
        width = self.chunk_state_dim(target_dim=eff_tdim)
        return torch.zeros((batch, width), device=eff_dev, dtype=eff_dtype)

    def _unpack_chunk_state(
        self,
        state: torch.Tensor | None,
        batch_size: int,
        target_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        if state is None:
            scan0 = torch.zeros((batch_size, self.context_dim), device=device, dtype=dtype)
            prev_t0 = torch.zeros((batch_size, target_dim), device=device, dtype=dtype)
            if self.rff_update_mode == "rls":
                rff0 = [
                    self._init_rls_head_state(batch_size, target_dim, device=device, dtype=dtype)
                    for _ in range(self.num_heads)
                ]
            else:
                rff0 = [mem.init_state(batch_size, device=device, dtype=dtype) for mem in self.rff_bank]
            return scan0, prev_t0, rff0
        expected_w = self.chunk_state_dim(target_dim=target_dim)
        if not isinstance(state, torch.Tensor) or state.ndim != 2 or tuple(state.shape) != (batch_size, expected_w):
            raise ValueError(
                f"init_state must have shape ({batch_size}, {expected_w}), "
                f"got {tuple(state.shape) if isinstance(state, torch.Tensor) else type(state).__name__}"
            )
        st = state.to(device=device, dtype=dtype)
        offset = 0
        scan0 = st[:, offset : offset + self.context_dim]
        offset += self.context_dim
        prev_t0 = st[:, offset : offset + target_dim]
        offset += target_dim
        rff0: list[torch.Tensor] = []
        if self.rff_update_mode == "rls":
            w = self._rls_head_state_dim(target_dim)
            for _ in range(self.num_heads):
                rff0.append(st[:, offset : offset + w])
                offset += w
        else:
            for mem in self.rff_bank:
                w = int(mem.state_dim)
                rff0.append(st[:, offset : offset + w])
                offset += w
        return scan0, prev_t0, rff0

    def _pack_chunk_state(
        self,
        scan_state: torch.Tensor,
        prev_target: torch.Tensor,
        rff_states: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        dtype = scan_state.dtype
        dev = scan_state.device
        parts = [scan_state, prev_target.to(device=dev, dtype=dtype)]
        parts.extend(st.to(device=dev, dtype=dtype) for st in rff_states)
        return torch.cat(parts, dim=-1)

    def recall_chunk(
        self,
        ctx_seq: torch.Tensor,
        target_seq: torch.Tensor | None = None,
        *,
        active_mask: torch.Tensor | None = None,
        episode_reset: torch.Tensor | None = None,
        init_state: torch.Tensor | None = None,
        disable_memory: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run vectorized causal scan + multi-scale RFF Delta-Rule recall over ``[B, T, ...]``.

        Strict causality & alignment:
          * When ``target_seq`` (``[B, T, D]``) is supplied (hetero-associative),
            step ``t`` writes ``(prev_window -> target_{t-1})`` (or carried
            ``prev_target`` at ``t == 0``), shifts ``ctx_t``, and queries
            ``(cur_window)``. Perturbing ``target_seq[:, t:]`` or
            ``ctx_seq[:, t+1:]`` has exact ``0.0`` effect on step ``t`` outputs.
          * When ``target_seq is None`` and ``context_dim == target_dim``
            (auto-associative), ``MultiScaleRFFDeltaMemory`` associates
            ``(prev_window -> ctx_t)`` and queries ``(cur_window)``.
          * Splitting any sequence into arbitrary chunks and carrying
            ``next_state`` into ``init_state`` reproduces the unsplit pass.

        Returns:
            Tuple ``(scan_ctx, rff_recall, rff_hit, next_state)`` with shapes
            ``[B, T, C]``, ``[B, T, H, D]``, ``[B, T, H]``, and
            ``[B, chunk_state_dim]``.
        """
        if not isinstance(ctx_seq, torch.Tensor) or ctx_seq.ndim != 3 or ctx_seq.shape[0] < 1:
            raise ValueError("ctx_seq must be a 3D floating tensor of shape [B, T, C] with B >= 1")
        if not ctx_seq.is_floating_point():
            raise ValueError(f"ctx_seq must be floating-point, got dtype={ctx_seq.dtype}")
        batch, seq_len, ctx_w = ctx_seq.shape
        if ctx_w != self.context_dim:
            raise ValueError(f"ctx_seq trailing dim {ctx_w} != context_dim={self.context_dim}")

        if target_seq is not None:
            if not isinstance(target_seq, torch.Tensor) or target_seq.ndim != 3 or not target_seq.is_floating_point():
                raise ValueError("target_seq must be a 3D floating tensor of shape [B, T, D]")
            if target_seq.shape[0] != batch or target_seq.shape[1] != seq_len:
                raise ValueError(
                    f"target_seq leading shape {tuple(target_seq.shape[:2])} != ({batch}, {seq_len})"
                )
            d_val = int(target_seq.shape[2])
        else:
            d_val = self._resolved_target_dim if self._resolved_target_dim is not None else (
                self.target_dim if self.target_dim is not None else self.context_dim
            )
            if d_val != self.context_dim:
                raise ValueError(
                    f"target_seq must be provided when target_dim ({d_val}) != context_dim ({self.context_dim})"
                )

        eff_disable = self.disable_memory if disable_memory is None else bool(disable_memory)
        dev = ctx_seq.device
        out_dtype = target_seq.dtype if target_seq is not None else ctx_seq.dtype
        work_dtype = (
            torch.float64
            if (
                ctx_seq.dtype == torch.float64
                or (target_seq is not None and target_seq.dtype == torch.float64)
                or (init_state is not None and init_state.dtype == torch.float64)
            )
            else torch.float32
        )

        if self.context_dim == 0:
            z_zero = torch.zeros((batch, seq_len, self.num_heads, max(d_val, 1)), device=dev, dtype=out_dtype)
            h_zero = torch.zeros((batch, seq_len, self.num_heads), device=dev, dtype=ctx_seq.dtype)
            s_empty = torch.zeros((batch, 0), device=dev, dtype=work_dtype)
            return ctx_seq, z_zero, h_zero, s_empty

        self._ensure_memory_bank(d_val, device=dev, dtype=ctx_seq.dtype)
        scan0, prev_t0, rff0_list = self._unpack_chunk_state(
            init_state, batch, d_val, device=dev, dtype=work_dtype
        )

        if eff_disable:
            z_zero = torch.zeros((batch, seq_len, self.num_heads, d_val), device=dev, dtype=out_dtype)
            h_zero = torch.zeros((batch, seq_len, self.num_heads), device=dev, dtype=ctx_seq.dtype)
            s_zero = torch.zeros((batch, self.chunk_state_dim(target_dim=d_val)), device=dev, dtype=work_dtype)
            return ctx_seq, z_zero, h_zero, s_zero

        if seq_len == 0:
            z_empty = torch.zeros((batch, 0, self.num_heads, d_val), device=dev, dtype=out_dtype)
            h_empty = torch.zeros((batch, 0, self.num_heads), device=dev, dtype=ctx_seq.dtype)
            next_state = self._pack_chunk_state(scan0, prev_t0, rff0_list)
            return ctx_seq, z_empty, h_empty, next_state

        act_b = (
            torch.ones((batch, seq_len), device=dev, dtype=torch.bool)
            if active_mask is None
            else (
                active_mask.squeeze(-1).to(device=dev)
                if active_mask.ndim == 3
                else active_mask.to(device=dev)
            )
        )
        if act_b.dtype != torch.bool:
            act_b = act_b.detach() >= 0.5
        er_b = (
            torch.zeros((batch, seq_len), device=dev, dtype=torch.bool)
            if episode_reset is None
            else (
                episode_reset.squeeze(-1).to(device=dev)
                if episode_reset.ndim == 3
                else episode_reset.to(device=dev)
            )
        )
        eff_reset = er_b | (~act_b)

        # Primitive 1: exact O(log T) causal decay-reset EMA context trace (0 norms, fwAD-exact).
        ctx_clamped = ctx_seq.clamp(-self.context_clip, self.context_clip)
        scan_raw, next_scan = causal_decay_reset_scan(
            ctx_clamped.to(dtype=work_dtype),
            self.scan_decay,
            episode_reset=eff_reset,
            active_mask=act_b,
            init_state=scan0,
            ema=True,
        )
        scan_ctx = scan_raw.to(dtype=ctx_seq.dtype)

        # Primitive 2: strictly causal multi-scale RFF Delta-Rule memory bank.
        if target_seq is not None:
            t_in = target_seq.to(device=dev, dtype=work_dtype)
            if not self.differentiable_rff:
                t_in = t_in.detach()
            v_prev = torch.cat((prev_t0.unsqueeze(1), t_in[:, :-1, :]), dim=1)
            last_act = act_b[:, -1:].to(dtype=work_dtype)
            next_prev_target = t_in[:, -1, :] * last_act
        else:
            v_prev = None
            next_prev_target = prev_t0.new_zeros((batch, d_val))

        recall_parts: list[torch.Tensor] = []
        hit_parts: list[torch.Tensor] = []
        next_rff_states: list[torch.Tensor] = []
        ctx_for_rff = ctx_clamped.to(dtype=work_dtype)
        if self.rff_update_mode == "rls":
            grad_ctx = contextlib.nullcontext() if self.differentiable_rff else torch.no_grad()
            with grad_ctx:
                ctx_rls = ctx_for_rff if self.differentiable_rff else ctx_for_rff.detach()
                v_seq_rls = (
                    (v_prev if self.differentiable_rff else v_prev.detach())
                    if v_prev is not None
                    else ctx_rls
                ) - self.value_center
                p_eye = torch.eye(self.rff_d_k, device=dev, dtype=work_dtype) * (1.0 / self.rls_reg)
                p_reset = p_eye.unsqueeze(0).expand(batch, self.rff_d_k, self.rff_d_k)
                zero_l = torch.zeros((), device=dev, dtype=torch.long)

                for h, (k_h, st0) in enumerate(zip(self._head_k_wins, rff0_list)):
                    st_h = st0 if self.differentiable_rff else st0.detach()
                    s_mat, p_mat, v_vec, tail, tail_len = self._unpack_rls_head_state(st_h, d_val)
                    tlen = tail_len.squeeze(-1)
                    step_recs: list[torch.Tensor] = []
                    step_hits: list[torch.Tensor] = []
                    for t_idx in range(seq_len):
                        rst_t = eff_reset[:, t_idx]
                        act_t = act_b[:, t_idx]
                        if bool(rst_t.any()):
                            s_mat = torch.where(rst_t[:, None, None], s_mat.new_zeros(()), s_mat)
                            p_mat = torch.where(rst_t[:, None, None], p_reset, p_mat)
                            v_vec = torch.where(rst_t[:, None], v_vec.new_zeros(()), v_vec)
                            tail = torch.where(rst_t[:, None, None], tail.new_zeros(()), tail)
                            tlen = torch.where(rst_t, zero_l, tlen)
                        w_valid = act_t & (tlen >= k_h)
                        u_w = tail[:, self.k_max - k_h :, :].reshape(batch, k_h * self.context_dim)
                        s_mat, p_mat, v_vec = self._rls_write_head(
                            h, s_mat, p_mat, v_vec, u_w, v_seq_rls[:, t_idx], w_valid
                        )
                        ctx_t = ctx_rls[:, t_idx]
                        if self.k_max > 1:
                            shifted = torch.cat((tail[:, 1:, :], ctx_t.unsqueeze(1)), dim=1)
                        else:
                            shifted = ctx_t.unsqueeze(1)
                        tail = torch.where(act_t[:, None, None], shifted, tail.new_zeros(()))
                        tlen = torch.where(act_t, (tlen + 1).clamp_max(self.k_max), zero_l)
                        q_valid = act_t & (tlen >= k_h)
                        u_q = tail[:, self.k_max - k_h :, :].reshape(batch, k_h * self.context_dim)
                        rec_t, hit_t = self._rls_read_head(h, s_mat, p_mat, v_vec, u_q, q_valid)
                        step_recs.append(rec_t)
                        step_hits.append(hit_t)
                    recall_parts.append(torch.stack(step_recs, dim=1).unsqueeze(2).to(dtype=out_dtype))
                    hit_parts.append(torch.stack(step_hits, dim=1).unsqueeze(2).to(dtype=ctx_seq.dtype))
                    next_rff_states.append(
                        self._pack_rls_head_state(s_mat, p_mat, v_vec, tail, tlen.unsqueeze(-1))
                    )
        else:
            for mem, st0 in zip(self.rff_bank, rff0_list):
                rec_m, hit_m, st_next = mem(
                    ctx_for_rff,
                    v_seq=v_prev,
                    active_mask=act_b,
                    episode_reset=er_b,
                    init_state=st0,
                    disable_memory=False,
                )
                recall_parts.append(rec_m.to(dtype=out_dtype))
                hit_parts.append(hit_m.to(dtype=ctx_seq.dtype))
                next_rff_states.append(st_next)

        rff_recall = torch.cat(recall_parts, dim=-2)
        rff_hit = torch.cat(hit_parts, dim=-1)
        next_state = self._pack_chunk_state(next_scan, next_prev_target, next_rff_states)
        return scan_ctx, rff_recall, rff_hit, next_state

    def match_features(
        self,
        candidate: torch.Tensor,
        rff_recall: torch.Tensor,
        rff_hit: torch.Tensor,
    ) -> torch.Tensor:
        """Compute smooth :math:`C^\\infty` 1-Lipschitz critic/gate RFF match features."""
        return rff_match_features(
            candidate,
            rff_recall,
            rff_hit,
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            unbias_clamp=self.unbias_clamp,
        )

    @overload
    def apply_copy_gate(
        self,
        p_head: torch.Tensor,
        ctx: torch.Tensor,
        rff_recall: torch.Tensor,
        rff_hit: torch.Tensor,
        *,
        scan_ctx: torch.Tensor | None = None,
        target_x: torch.Tensor | None = None,
        detach_gate: bool = False,
        disable_memory: bool | None = None,
        return_details: Literal[False] = False,
        thermostat_generator: torch.Generator | None = None,
    ) -> torch.Tensor: ...

    @overload
    def apply_copy_gate(
        self,
        p_head: torch.Tensor,
        ctx: torch.Tensor,
        rff_recall: torch.Tensor,
        rff_hit: torch.Tensor,
        *,
        scan_ctx: torch.Tensor | None = None,
        target_x: torch.Tensor | None = None,
        detach_gate: bool = False,
        disable_memory: bool | None = None,
        return_details: Literal[True],
        thermostat_generator: torch.Generator | None = None,
    ) -> CopyGateOutput: ...

    def apply_copy_gate(
        self,
        p_head: torch.Tensor,
        ctx: torch.Tensor,
        rff_recall: torch.Tensor,
        rff_hit: torch.Tensor,
        *,
        scan_ctx: torch.Tensor | None = None,
        target_x: torch.Tensor | None = None,
        detach_gate: bool = False,
        disable_memory: bool | None = None,
        return_details: bool = False,
        thermostat_generator: torch.Generator | None = None,
    ) -> torch.Tensor | CopyGateOutput:
        """Blend ``p_head`` with multi-scale RFF recalls via :class:`StickBreakingCopyGate`.

        Supports arbitrary leading shapes (``[B, D]``, ``[B, T, D]``, etc.).
        Applies :class:`SelfRegulatingDiracThermostat` strictly to the copy-gate
        hit input during training (exact identity in ``eval()`` or when
        ``target_x is None``), leaving ``match_features`` and ``D_cond``
        strictly unmasked.
        """
        eff_disable = self.disable_memory if disable_memory is None else bool(disable_memory)
        if eff_disable or self.copy_gate is None or self.context_dim == 0:
            if not return_details:
                return p_head
            zeros_h = torch.zeros_like(rff_hit)
            zeros_r = torch.zeros_like(rff_recall)
            base_w = torch.ones(p_head.shape[:-1], device=p_head.device, dtype=p_head.dtype)
            return CopyGateOutput(
                p_out=p_head,
                h_gate=zeros_h,
                r_est=zeros_r,
                gate_logits=zeros_h,
                head_weights=zeros_h,
                base_weight=base_w,
            )

        ctx_c = ctx.clamp(-self.context_clip, self.context_clip).to(device=p_head.device, dtype=p_head.dtype)
        scan_c = ctx_c if scan_ctx is None else scan_ctx.to(device=p_head.device, dtype=p_head.dtype)
        p_in = p_head - self.value_center if self.value_center != 0.0 else p_head
        match_feat = self.match_features(p_in.detach(), rff_recall, rff_hit).to(
            device=p_head.device, dtype=p_head.dtype
        )
        gate_ctx = torch.cat((ctx_c, scan_c, match_feat), dim=-1)

        p_drop = 0.0
        rff_hit_for_gate = rff_hit
        if self.training:
            t_gen = self._thermostat_gen if thermostat_generator is None else thermostat_generator
            if self.thermostat_max_drop > 0.0 and target_x is not None:
                stats: DiracThermostatStats = self.thermostat.compute_drop_prob(
                    target_x, rff_hit, generator=t_gen
                )
                p_drop = stats.p_drop
            p_drop = max(p_drop, self.train_copy_drop_prob)
            if p_drop > 0.0:
                rff_hit_for_gate = self.thermostat.mask_hit(
                    rff_hit, p_drop, training=self.training, generator=t_gen
                )
        with torch.no_grad():
            self.last_thermostat_p_drop.fill_(p_drop)

        out = self.copy_gate(
            p_in,
            gate_ctx,
            rff_recall,
            rff_hit_for_gate,
            disable_memory=False,
            detach_gate=detach_gate,
            return_details=True,
        )
        if self.value_center != 0.0:
            any_hit = (out.h_gate > 0.0).any(dim=-1, keepdim=True)
            p_out = torch.where(any_hit, out.p_out + self.value_center, p_head)
            if not return_details:
                return p_out
            return CopyGateOutput(
                p_out=p_out,
                h_gate=out.h_gate,
                r_est=out.r_est + self.value_center,
                gate_logits=out.gate_logits,
                head_weights=out.head_weights,
                base_weight=out.base_weight,
            )
        return out if return_details else out.p_out

    def build_self_fed_context(
        self,
        ctx: torch.Tensor,
        fake_prev: torch.Tensor,
        *,
        step: int | None = None,
        active_mask: torch.Tensor | None = None,
        episode_reset: torch.Tensor | None = None,
        seq_len: int | None = None,
        p_self: float | None = None,
        clean_prefix_len: int | None = None,
        generator: torch.Generator | None = None,
        return_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Construct strictly causal, episode-isolated self-fed context (Primitive 4)."""
        gen = self._routing_gen if generator is None else generator
        return self.contraction(
            ctx,
            fake_prev,
            step=step,
            active_mask=active_mask,
            episode_reset=episode_reset,
            seq_len=seq_len,
            p_self=p_self,
            clean_prefix_len=clean_prefix_len,
            generator=gen,
            return_mask=return_mask,
        )

    def critic_contraction_loss(
        self,
        d_cond_real_clean: torch.Tensor,
        d_cond_fake_clean: torch.Tensor,
        cond_d_loss_fn: LossFn,
        *,
        d_man_real: torch.Tensor | None = None,
        d_man_fake_self: torch.Tensor | None = None,
        man_d_loss_fn: LossFn | None = None,
        man_weight: float = 1.0,
    ) -> RolloutContractionLossOutput:
        """Pure-adversarial Step 3 dual-critic ``clean_d_self_g`` critic loss."""
        if self.contraction_mode != "clean_d_self_g":
            raise ValueError(
                f"critic_contraction_loss requires contraction_mode=='clean_d_self_g', got {self.contraction_mode!r}"
            )
        return compute_clean_d_self_g_critic_loss(
            d_cond_real_clean,
            d_cond_fake_clean,
            cond_d_loss_fn,
            d_man_real=d_man_real,
            d_man_fake_self=d_man_fake_self,
            man_d_loss_fn=man_d_loss_fn,
            man_weight=man_weight,
        )

    def generator_contraction_loss(
        self,
        d_cond_real_clean: torch.Tensor,
        d_cond_fake_clean: torch.Tensor,
        d_cond_fake_self: torch.Tensor,
        cond_g_loss_fn: LossFn,
        *,
        d_man_real: torch.Tensor | None = None,
        d_man_fake_self: torch.Tensor | None = None,
        man_g_loss_fn: LossFn | None = None,
        self_g_weight: float | None = None,
        man_weight: float = 1.0,
    ) -> RolloutContractionLossOutput:
        """Pure-adversarial Step 4 dual-critic ``clean_d_self_g`` generator loss."""
        if self.contraction_mode != "clean_d_self_g":
            raise ValueError(
                "generator_contraction_loss requires contraction_mode=='clean_d_self_g', "
                f"got {self.contraction_mode!r}"
            )
        eff_sg = self.contraction_self_g_weight if self_g_weight is None else self_g_weight
        return compute_clean_d_self_g_generator_loss(
            d_cond_real_clean,
            d_cond_fake_clean,
            d_cond_fake_self,
            cond_g_loss_fn,
            d_man_real=d_man_real,
            d_man_fake_self=d_man_fake_self,
            man_g_loss_fn=man_g_loss_fn,
            self_g_weight=eff_sg,
            man_weight=man_weight,
        )

    def clean_d_self_g_losses(
        self,
        *,
        d_cond_real_clean: torch.Tensor,
        d_cond_fake_clean: torch.Tensor,
        d_cond_fake_self: torch.Tensor,
        cond_d_loss_fn: LossFn,
        cond_g_loss_fn: LossFn,
        d_man_real: torch.Tensor | None = None,
        d_man_fake_self: torch.Tensor | None = None,
        man_d_loss_fn: LossFn | None = None,
        man_g_loss_fn: LossFn | None = None,
        d_cond_real_clean_for_g: torch.Tensor | None = None,
        d_cond_fake_clean_for_g: torch.Tensor | None = None,
        d_man_real_for_g: torch.Tensor | None = None,
        d_man_fake_self_for_g: torch.Tensor | None = None,
        self_g_weight: float | None = None,
        man_weight: float = 1.0,
    ) -> CleanDSelfGLossBundle:
        """Compute paired critic and generator ``clean_d_self_g`` losses."""
        return compute_clean_d_self_g_losses(
            d_cond_real_clean=d_cond_real_clean,
            d_cond_fake_clean=d_cond_fake_clean,
            d_cond_fake_self=d_cond_fake_self,
            cond_d_loss_fn=cond_d_loss_fn,
            cond_g_loss_fn=cond_g_loss_fn,
            d_man_real=d_man_real,
            d_man_fake_self=d_man_fake_self,
            man_d_loss_fn=man_d_loss_fn,
            man_g_loss_fn=man_g_loss_fn,
            d_cond_real_clean_for_g=d_cond_real_clean_for_g,
            d_cond_fake_clean_for_g=d_cond_fake_clean_for_g,
            d_man_real_for_g=d_man_real_for_g,
            d_man_fake_self_for_g=d_man_fake_self_for_g,
            self_g_weight=self_g_weight,
            man_weight=man_weight,
            schedule=self.contraction_schedule,
        )

    # ------------------------------------------------------------------
    # Online B >= 1 (including B=1) GANTrainer / PriorManipulator API
    # ------------------------------------------------------------------

    def _ensure_online_slots(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> None:
        if self.context_dim == 0 or self._resolved_target_dim is None:
            return
        expected_len = self.num_heads if self.rff_update_mode == "rls" else self.num_banks
        if self._online_slot_count == batch_size and len(self._online_rff_states) == expected_len:
            return
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        self._online_slot_count = batch_size
        if self.rff_update_mode == "rls":
            self._online_rff_states = [
                self._init_rls_head_state(
                    batch_size, self._resolved_target_dim, device=device, dtype=work_dtype
                )
                for _ in range(self.num_heads)
            ]
        else:
            self._online_rff_states = [
                mem.init_state(batch_size, device=device, dtype=work_dtype) for mem in self.rff_bank
            ]
        self._online_scan_state = torch.zeros((batch_size, self.context_dim), device=device, dtype=work_dtype)
        self._online_drift_state = torch.zeros((batch_size, self.context_dim), device=device, dtype=work_dtype)
        self._online_prev_ctx = torch.zeros((batch_size, self.context_dim), device=device, dtype=work_dtype)
        self._online_has_prev = torch.zeros((batch_size,), device=device, dtype=torch.bool)

    @torch.no_grad()
    def reset_online_state(self, episode_reset: torch.Tensor | None = None) -> None:
        """Reset online carried memory, scan, and drift state for all or flagged slots."""
        if self._online_slot_count == 0 or self.context_dim == 0:
            return
        if episode_reset is None:
            dev = self._online_scan_state.device
            dtype = self._online_scan_state.dtype
            if self.rff_update_mode == "rls":
                assert self._resolved_target_dim is not None
                self._online_rff_states = [
                    self._init_rls_head_state(
                        self._online_slot_count, self._resolved_target_dim, device=dev, dtype=dtype
                    )
                    for _ in range(self.num_heads)
                ]
            else:
                self._online_rff_states = [
                    mem.init_state(self._online_slot_count, device=dev, dtype=dtype) for mem in self.rff_bank
                ]
            self._online_scan_state.zero_()
            self._online_drift_state.zero_()
            self._online_prev_ctx.zero_()
            self._online_has_prev.zero_()
            self._thermo_ring_count = 0
            if self._thermo_target_ring.numel():
                self._thermo_target_ring.zero_()
            if self._thermo_hit_ring.numel():
                self._thermo_hit_ring.zero_()
            return
        if (
            not isinstance(episode_reset, torch.Tensor)
            or episode_reset.dtype != torch.bool
            or tuple(episode_reset.shape) != (self._online_slot_count,)
        ):
            raise ValueError(f"episode_reset must be a BoolTensor of shape ({self._online_slot_count},)")
        mask = episode_reset.to(device=self._online_scan_state.device)
        if not bool(mask.any()):
            return
        m2 = mask.unsqueeze(1)
        self._online_scan_state = torch.where(m2, torch.zeros_like(self._online_scan_state), self._online_scan_state)
        self._online_drift_state = torch.where(m2, torch.zeros_like(self._online_drift_state), self._online_drift_state)
        self._online_prev_ctx = torch.where(m2, torch.zeros_like(self._online_prev_ctx), self._online_prev_ctx)
        self._online_has_prev = torch.where(mask, torch.zeros_like(self._online_has_prev), self._online_has_prev)
        if self.rff_update_mode == "rls":
            assert self._resolved_target_dim is not None
            fresh = self._init_rls_head_state(
                self._online_slot_count,
                self._resolved_target_dim,
                device=self._online_scan_state.device,
                dtype=self._online_scan_state.dtype,
            )
            self._online_rff_states = [
                torch.where(m2, fresh, st) for st in self._online_rff_states
            ]
        else:
            self._online_rff_states = [
                torch.where(m2, torch.zeros_like(st), st) for st in self._online_rff_states
            ]

    def _normalize_step_context(self, context: torch.Tensor | None, batch_size: int) -> torch.Tensor:
        dev, dtype = self._ref_device_dtype()
        if self.context_dim == 0:
            if context is not None:
                if not isinstance(context, torch.Tensor) or context.ndim != 2 or context.shape[1] != 0:
                    raise ValueError("context must be None or shape [B, 0] when context_dim=0")
                if context.shape[0] not in (1, batch_size):
                    raise ValueError(f"context batch size {context.shape[0]} != {batch_size}")
            return torch.empty((batch_size, 0), device=dev, dtype=dtype)
        if context is None:
            raise ValueError(f"context tensor of shape ({batch_size}, {self.context_dim}) is required")
        if (
            not isinstance(context, torch.Tensor)
            or context.ndim != 2
            or context.shape[1] != self.context_dim
            or not context.is_floating_point()
            or not bool(torch.isfinite(context.detach()).all())
        ):
            raise ValueError(f"context must be a finite floating tensor of shape (B, {self.context_dim})")
        if context.shape[0] == 1 and batch_size > 1:
            ctx = context.detach().expand(batch_size, self.context_dim)
        elif context.shape[0] == batch_size:
            ctx = context.detach()
        else:
            raise ValueError(f"context batch size {context.shape[0]} incompatible with batch_size={batch_size}")
        return ctx.to(device=dev, dtype=dtype).clamp(-self.context_clip, self.context_clip).clone()

    def set_phase(self, phase: str | None) -> None:
        """Explicitly set ``'critic'`` or ``'generator'`` phase, or ``None`` for auto D-then-G."""
        if phase not in (None, "critic", "generator"):
            raise ValueError(f"phase must be None, 'critic', or 'generator', got {phase!r}")
        self._explicit_phase = phase

    @contextmanager
    def phase(self, name: str):
        """Scoped override of critic vs generator phase."""
        prev = self._explicit_phase
        self.set_phase(name)
        try:
            yield
        finally:
            self._explicit_phase = prev

    def set_eval_context(self, context: torch.Tensor | None) -> None:
        """Set or clear the conditioning context used outside ``training_target``."""
        if context is None:
            self._eval_context = None
            return
        if not isinstance(context, torch.Tensor) or context.ndim != 2 or context.shape[0] < 1:
            raise ValueError("eval context must be a 2D tensor with shape [B, C]")
        self._eval_context = self._normalize_step_context(context, context.shape[0])

    @contextmanager
    def eval_context(self, context: torch.Tensor | None):
        """Scoped conditioning context for read-only serving and evaluation."""
        prev = self._eval_context
        self.set_eval_context(context)
        try:
            yield
        finally:
            self._eval_context = prev

    def active_context(self) -> torch.Tensor | None:
        """Return active context: ``ctx_clean`` for critic/eval, ``ctx_self`` for active contracted G."""
        if self._target is not None:
            if self._is_generator_phase() and self._step_self_feed_active and self._pending_ctx_self is not None:
                return self._pending_ctx_self
            return self._pending_context
        return self._eval_context

    def _is_generator_phase(self) -> bool:
        if self._target is None:
            return False
        if self._explicit_phase is not None:
            return self._explicit_phase == "generator"
        return self._active_phase == "generator"

    def _is_critic_phase(self) -> bool:
        if self._target is None:
            return False
        if self._explicit_phase is not None:
            return self._explicit_phase == "critic"
        return self._active_phase == "critic"

    @contextmanager
    def training_target(
        self,
        target: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        episode_reset: torch.Tensor | None = None,
        auto_commit: bool = True,
    ):
        """Scope one online ``GANTrainer`` step around Critic D and Generator G phases.

        During Phase 1 (Critic D), context is strictly clean ``ctx_clean``.
        During Phase 2 (Generator G), when ``contraction_mode == "clean_d_self_g"``
        and the disjoint phase schedule is active, builds a strictly causal
        drifted context ``ctx_self`` via :class:`CausalSelfFeedContraction`.
        On exit (when ``auto_commit=True``), commits strictly clean
        ``(ctx_clean -> target)`` to the RFF memory bank and drift accumulator.
        """
        if self._target is not None:
            raise RuntimeError("a VectorCausalContractionPrior training_target update is already active")
        if (
            not isinstance(target, torch.Tensor)
            or target.ndim < 2
            or target.shape[0] < 1
            or not target.is_floating_point()
            or not bool(torch.isfinite(target.detach()).all())
        ):
            raise ValueError("training_target requires a nonempty finite floating target tensor [B, ...]")
        batch_size = int(target.shape[0])
        flat_dim = math.prod(target.shape[1:])
        if episode_reset is not None:
            if (
                not isinstance(episode_reset, torch.Tensor)
                or episode_reset.dtype != torch.bool
                or tuple(episode_reset.shape) != (batch_size,)
            ):
                raise ValueError(f"episode_reset must be a BoolTensor of shape ({batch_size},)")

        dev, dtype = self._ref_device_dtype()
        self._ensure_memory_bank(flat_dim, device=dev, dtype=dtype)
        self._ensure_online_slots(batch_size, device=dev, dtype=dtype)

        ctx_clean = self._normalize_step_context(context, batch_size)
        self._target = target.detach().to(device=dev, dtype=dtype).clone()
        self._pending_context = ctx_clean
        self._pending_episode_reset = None if episode_reset is None else episode_reset.detach().to(device=dev).clone()
        self._pending_fake_d = None
        self._phase = 0
        self._active_phase = None

        step = int(self.online_updates.item())
        self._step_self_feed_active = False
        self._pending_ctx_self = ctx_clean

        if (
            self.training
            and self.context_dim > 0
            and self.contraction.should_run(step)
            and self._online_slot_count == batch_size
        ):
            er_now = (
                torch.zeros((batch_size,), device=dev, dtype=torch.bool)
                if self._pending_episode_reset is None
                else self._pending_episode_reset
            )
            can_drift = self._online_has_prev & (~er_now)
            if bool(can_drift.any()):
                prev_c = self._online_prev_ctx.to(device=dev, dtype=dtype)
                drift_c = self._online_drift_state.to(device=dev, dtype=dtype)
                ctx_pair = torch.stack((prev_c, ctx_clean), dim=1)
                drifted = (ctx_clean + drift_c).clamp(-self.context_clip, self.context_clip)
                fake_pair = torch.stack((drifted, drifted), dim=1)
                reset_pair = torch.stack((torch.zeros_like(er_now), ~can_drift), dim=1)
                ctx_self_pair, use_mask = self.build_self_fed_context(
                    ctx_pair,
                    fake_pair,
                    step=step,
                    episode_reset=reset_pair,
                    clean_prefix_len=max(1, self.contraction_clean_prefix_len),
                    return_mask=True,
                )
                if bool(use_mask[:, 1].any()):
                    self._pending_ctx_self = ctx_self_pair[:, 1, :].detach()
                    self._step_self_feed_active = True

        try:
            yield
            if self._step_self_feed_active:
                self.self_feed_steps.add_(1)
            if auto_commit:
                self.commit_observations(
                    self._pending_context,
                    self._target,
                    episode_reset=self._pending_episode_reset,
                    fake_d=self._pending_fake_d,
                )
        finally:
            self._target = None
            self._pending_context = None
            self._pending_ctx_self = None
            self._pending_episode_reset = None
            self._pending_fake_d = None
            self._step_self_feed_active = False
            self._phase = 0
            self._active_phase = None

    def extract_pending_observations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return detached cloned ``(contexts[B, C], targets[B, ...])`` for multi-GPU sync."""
        if self._pending_context is None or self._target is None:
            raise RuntimeError("no pending observations available; call inside training_target(...)")
        return self._pending_context.detach().clone(), self._target.detach().clone()

    def sample_indices(self, base_prior, batch_size, *, generator=None):
        del base_prior, batch_size, generator
        if self._target is None:
            return None
        if self._explicit_phase is not None:
            self._active_phase = self._explicit_phase
            return None
        self._phase += 1
        if self._phase == 1:
            self._active_phase = "critic"
            return None
        if self._phase == 2:
            self._active_phase = "generator"
            return None
        raise RuntimeError(
            "unexpected extra optimizer sampling phase; use set_phase('critic' | 'generator') for multi-draw steps"
        )

    def _select_online_lane_views(self, batch_gen: int) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Return read-only lane views of ``(_online_rff_states, _online_scan_state)`` for ``batch_gen``."""
        if batch_gen == self._online_slot_count:
            return self._online_rff_states, self._online_scan_state
        if self._online_slot_count == 1:
            rff_views = [st.expand(batch_gen, -1) for st in self._online_rff_states]
            return rff_views, self._online_scan_state.expand(batch_gen, -1)
        if batch_gen < self._online_slot_count:
            rff_views = [st[:batch_gen] for st in self._online_rff_states]
            return rff_views, self._online_scan_state[:batch_gen]
        idx = torch.arange(batch_gen, device=self._online_scan_state.device) % self._online_slot_count
        rff_views = [st[idx] for st in self._online_rff_states]
        return rff_views, self._online_scan_state[idx]

    @torch.no_grad()
    def query_online_memory(
        self,
        context: torch.Tensor,
        *,
        episode_reset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stateless read-only query of the online RFF memory bank and causal scan state.

        Never mutates ``_online_rff_states``, ``_online_scan_state``, or any
        other module buffer. Immediate query at ``ctx_a`` right after
        ``commit_observations(ctx_a, target_a)`` recalls ``target_a`` with zero
        off-by-one lag.

        Returns:
            Tuple ``(scan_ctx [B, C], rff_recall [B, H, D], rff_hit [B, H])``.
        """
        if self.context_dim == 0:
            raise ValueError("query_online_memory requires context_dim > 0")
        if not isinstance(context, torch.Tensor) or context.ndim != 2 or context.shape[1] != self.context_dim:
            raise ValueError(f"context must have shape [B, {self.context_dim}]")
        batch = int(context.shape[0])
        dev = context.device
        out_dtype = context.dtype
        work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
        ctx_c = context.detach().clamp(-self.context_clip, self.context_clip).to(dtype=work_dtype)

        if self._resolved_target_dim is None or self._online_slot_count == 0 or not self._online_rff_states:
            d_val = self.target_dim if self.target_dim is not None else 1
            er_b = (
                torch.zeros((batch,), device=dev, dtype=torch.bool)
                if episode_reset is None
                else episode_reset.detach().to(device=dev, dtype=torch.bool)
            )
            scan_step, _ = causal_decay_reset_scan(
                ctx_c.unsqueeze(1),
                self.scan_decay,
                episode_reset=er_b.unsqueeze(1),
                ema=True,
            )
            return (
                scan_step[:, 0, :].to(dtype=out_dtype),
                torch.zeros((batch, self.num_heads, d_val), device=dev, dtype=out_dtype),
                torch.zeros((batch, self.num_heads), device=dev, dtype=out_dtype),
            )

        rff_views, scan_view = self._select_online_lane_views(batch)
        scan_prev = scan_view.to(device=dev, dtype=work_dtype)
        er_b = (
            torch.zeros((batch,), device=dev, dtype=torch.bool)
            if episode_reset is None
            else episode_reset.detach().to(device=dev, dtype=torch.bool)
        )
        scan_step, _ = causal_decay_reset_scan(
            ctx_c.unsqueeze(1),
            self.scan_decay,
            episode_reset=er_b.unsqueeze(1),
            init_state=scan_prev,
            ema=True,
        )
        scan_ctx = scan_step[:, 0, :].to(dtype=out_dtype)

        recall_parts: list[torch.Tensor] = []
        hit_parts: list[torch.Tensor] = []
        zero_l = torch.zeros((), device=dev, dtype=torch.long)

        if self.rff_update_mode == "rls":
            p_eye = torch.eye(self.rff_d_k, device=dev, dtype=work_dtype) * (1.0 / self.rls_reg)
            p_reset = p_eye.unsqueeze(0).expand(batch, self.rff_d_k, self.rff_d_k)
            for h, (k_h, st_view) in enumerate(zip(self._head_k_wins, rff_views)):
                s_mat, p_mat, v_vec, tail, tail_len = self._unpack_rls_head_state(
                    st_view.to(device=dev, dtype=work_dtype), self._resolved_target_dim
                )
                tlen = tail_len.squeeze(-1)
                if bool(er_b.any()):
                    s_mat = torch.where(er_b[:, None, None], s_mat.new_zeros(()), s_mat)
                    p_mat = torch.where(er_b[:, None, None], p_reset, p_mat)
                    v_vec = torch.where(er_b[:, None], v_vec.new_zeros(()), v_vec)
                    tail = torch.where(er_b[:, None, None], tail.new_zeros(()), tail)
                    tlen = torch.where(er_b, zero_l, tlen)
                if self.k_max > 1:
                    q_tail = torch.cat((tail[:, 1:, :], ctx_c.unsqueeze(1)), dim=1)
                else:
                    q_tail = ctx_c.unsqueeze(1)
                q_len = (tlen + 1).clamp_max(self.k_max)
                u_q = q_tail[:, self.k_max - k_h :, :].reshape(batch, k_h * self.context_dim)
                rec_h, hit_h = self._rls_read_head(h, s_mat, p_mat, v_vec, u_q, q_len >= k_h)
                recall_parts.append(rec_h.unsqueeze(1).to(dtype=out_dtype))
                hit_parts.append(hit_h.unsqueeze(1).to(dtype=out_dtype))
            return scan_ctx, torch.cat(recall_parts, dim=1), torch.cat(hit_parts, dim=1)

        for mem, st_view in zip(self.rff_bank, rff_views):
            s_mat, tail, tail_len = mem.unpack_state(st_view.to(device=dev, dtype=work_dtype))
            tlen = tail_len.squeeze(-1)
            if bool(er_b.any()):
                s_mat = torch.where(er_b[:, None, None, None], s_mat.new_zeros(()), s_mat)
                tail = torch.where(er_b[:, None, None], tail.new_zeros(()), tail)
                tlen = torch.where(er_b, zero_l, tlen)

            if self.k_max > 1:
                q_tail = torch.cat((tail[:, 1:, :], ctx_c.unsqueeze(1)), dim=1)
            else:
                q_tail = ctx_c.unsqueeze(1)
            q_len = (tlen + 1).clamp_max(self.k_max)

            head_rec: list[torch.Tensor] = []
            head_hit: list[torch.Tensor] = []
            for h, k_h in enumerate(mem.k_wins):
                u_q = q_tail[:, self.k_max - k_h :, :].reshape(batch, k_h * self.context_dim)
                k_q = mem._rff_features(h, u_q, dev, work_dtype)
                read_h = torch.bmm(s_mat[:, h], k_q.unsqueeze(-1)).squeeze(-1)  # [B, D + 1]
                q_valid = q_len >= k_h
                read_h = torch.where(q_valid.unsqueeze(-1), read_h, read_h.new_zeros(()))
                head_rec.append(read_h[:, : self._resolved_target_dim])
                head_hit.append(read_h[:, self._resolved_target_dim])
            recall_parts.append(torch.stack(head_rec, dim=1).to(dtype=out_dtype))
            hit_parts.append(torch.stack(head_hit, dim=1).to(dtype=out_dtype))

        return scan_ctx, torch.cat(recall_parts, dim=1), torch.cat(hit_parts, dim=1)

    def _thermostat_targets_and_hits(
        self,
        rff_hit: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Provide >= 2 target summaries and hits for the Dirac thermostat without replay."""
        if self._target is None or self.thermostat_max_drop <= 0.0:
            return None, rff_hit
        batch = int(self._target.shape[0])
        flat_t = self._target.detach().reshape(batch, -1)
        if batch >= 2:
            return flat_t, rff_hit
        # B == 1: use a 2-row detached orthogonal target-summary ring (zero stored raw frames).
        if not self._summary_proj.numel():
            return None, rff_hit
        proj = self._summary_proj.to(device=flat_t.device, dtype=flat_t.dtype)
        summary = F.linear(flat_t, proj)  # [1, S]
        hit_cur = rff_hit.detach().to(device=flat_t.device, dtype=flat_t.dtype)  # [1, H]
        if self._thermo_ring_count == 0 or not self._thermo_target_ring.numel():
            return None, rff_hit
        prev_s = self._thermo_target_ring[-1:].to(device=flat_t.device, dtype=flat_t.dtype)
        prev_h = self._thermo_hit_ring[-1:].to(device=flat_t.device, dtype=flat_t.dtype)
        return torch.cat((prev_s, summary), dim=0), torch.cat((prev_h, hit_cur), dim=0)

    def postprocess_generated(self, generated: torch.Tensor) -> torch.Tensor:
        """Apply bounded stick-breaking copy gating inside ``GANTrainer`` and ``sample()``.

        Supports arbitrary batch sizes ``B >= 1`` (including ``B=1`` training
        and ``B=32`` evaluation draws), preserves bit-exact ``generated`` when
        ``disable_memory=True``, ``context_dim == 0``, or no observations have
        been committed yet, and keeps ``.eval()`` strictly read-only.
        """
        if not isinstance(generated, torch.Tensor) or generated.ndim < 2 or generated.shape[0] < 1:
            raise ValueError("generated must be a floating tensor with shape [B, ...]")
        orig_shape = generated.shape
        batch_gen = int(orig_shape[0])
        flat_gen = generated.reshape(batch_gen, -1)

        if self._is_critic_phase() and self._pending_fake_d is None:
            self._pending_fake_d = flat_gen.detach().clone()

        if self.disable_memory or self.context_dim == 0 or self.copy_gate is None:
            return generated
        if int(self.online_updates.item()) == 0 or self._resolved_target_dim is None:
            return generated

        if self._target is not None:
            ctx_clean = self._normalize_step_context(self._pending_context, batch_gen)
            if self._is_generator_phase() and self._step_self_feed_active and self._pending_ctx_self is not None:
                ctx_gate = self._normalize_step_context(self._pending_ctx_self, batch_gen)
            else:
                ctx_gate = ctx_clean
            ctx_mem = ctx_clean if self.keep_memory_clean else ctx_gate
            er_query = (
                self._pending_episode_reset
                if (self._pending_episode_reset is not None and self._pending_episode_reset.shape[0] == batch_gen)
                else None
            )
        elif self._eval_context is not None:
            ctx_gate = self._normalize_step_context(self._eval_context, batch_gen)
            ctx_mem = ctx_gate
            er_query = None
        else:
            return generated

        ctx_gate = ctx_gate.to(device=generated.device, dtype=generated.dtype)
        ctx_mem = ctx_mem.to(device=generated.device, dtype=generated.dtype)
        scan_ctx, rff_recall, rff_hit = self.query_online_memory(ctx_mem, episode_reset=er_query)
        rff_recall = rff_recall.to(device=generated.device, dtype=generated.dtype)
        rff_hit = rff_hit.to(device=generated.device, dtype=generated.dtype)
        scan_ctx = scan_ctx.to(device=generated.device, dtype=generated.dtype)

        # Scoping contract: Dirac thermostat & train_copy_drop_prob apply ONLY on
        # Generator G training steps, NEVER on Critic D fakes or during eval() serving.
        rff_hit_for_gate = rff_hit
        p_drop = 0.0
        if self.training and self._is_generator_phase():
            if self.thermostat_max_drop > 0.0:
                t_x, h_x = self._thermostat_targets_and_hits(rff_hit)
                if t_x is not None:
                    stats = self.thermostat.compute_drop_prob(t_x, h_x, generator=self._thermostat_gen)
                    p_drop = stats.p_drop
            p_drop = max(p_drop, self.train_copy_drop_prob)
            if p_drop > 0.0:
                rff_hit_for_gate = self.thermostat.mask_hit(
                    rff_hit, p_drop, training=True, generator=self._thermostat_gen
                )

        flat_in = flat_gen - self.value_center if self.value_center != 0.0 else flat_gen
        match_feat = self.match_features(flat_in.detach(), rff_recall, rff_hit).to(
            device=generated.device, dtype=generated.dtype
        )
        gate_ctx = torch.cat((ctx_gate, scan_ctx, match_feat), dim=-1)
        out = self.copy_gate(
            flat_in,
            gate_ctx,
            rff_recall,
            rff_hit_for_gate,
            disable_memory=False,
            detach_gate=False,
            return_details=True,
        )
        with torch.no_grad():
            self.last_mean_hit.fill_(float(rff_hit.detach().mean().item()))
            self.last_copy_weight.fill_(float(out.head_weights.detach().sum(dim=-1).mean().item()))
            self.last_thermostat_p_drop.fill_(p_drop)
        if self.value_center != 0.0:
            any_hit = (out.h_gate > 0.0).any(dim=-1, keepdim=True)
            p_out = torch.where(any_hit, out.p_out + self.value_center, flat_gen)
            return p_out.reshape(orig_shape)
        return out.p_out.reshape(orig_shape)

    @torch.no_grad()
    def commit_observations(
        self,
        contexts: torch.Tensor,
        targets: torch.Tensor,
        *,
        episode_reset: torch.Tensor | None = None,
        fake_d: torch.Tensor | None = None,
    ) -> None:
        """Strictly post-commit clean ``(ctx_clean -> target)`` writes to RFF & causal scan state."""
        if not isinstance(targets, torch.Tensor) or targets.ndim < 2 or targets.shape[0] < 1:
            raise ValueError("targets must be a nonempty floating tensor with shape [B, ...]")
        if not targets.is_floating_point() or not bool(torch.isfinite(targets).all()):
            raise ValueError("commit_observations requires finite floating targets")
        batch = int(targets.shape[0])
        flat_t = targets.detach().reshape(batch, -1)
        flat_dim = int(flat_t.shape[1])

        dev, dtype = self._ref_device_dtype()
        self._ensure_memory_bank(flat_dim, device=dev, dtype=dtype)
        self.online_updates.add_(1)
        if self.context_dim == 0:
            return

        ctx_c = self._normalize_step_context(contexts, batch)
        self._ensure_online_slots(batch, device=dev, dtype=dtype)
        if episode_reset is not None:
            self.reset_online_state(episode_reset)

        work_dtype = self._online_scan_state.dtype
        ctx_w = ctx_c.to(device=dev, dtype=work_dtype)
        tgt_w = flat_t.to(device=dev, dtype=work_dtype)

        # 1. Update Primitive 1 causal scan trace & episode drift accumulator.
        _, next_scan = causal_decay_reset_scan(
            ctx_w.unsqueeze(1),
            self.scan_decay,
            init_state=self._online_scan_state,
            ema=True,
        )
        self._online_scan_state.copy_(next_scan)

        if fake_d is not None and self.drift_scale > 0.0 and self._error_proj.numel():
            fd_flat = fake_d.detach().reshape(batch, flat_dim).to(device=dev, dtype=work_dtype)
            err = fd_flat - tgt_w
            proj = self._error_proj.to(device=dev, dtype=work_dtype)
            delta_ctx = self.drift_scale * F.linear(err, proj)
            _, next_drift = causal_decay_reset_scan(
                delta_ctx.unsqueeze(1),
                self.drift_decay,
                init_state=self._online_drift_state,
                ema=False,
            )
            self._online_drift_state.copy_(next_drift.clamp(-self.drift_clip, self.drift_clip))

        # 2. Update Primitive 2 multi-scale RFF memory via T=1 fast path or Sherman-Morrison
        #    RLS with exact (ctx_clean -> target) alignment (zero off-by-one lag!).
        new_states: list[torch.Tensor] = []
        hit_parts: list[torch.Tensor] = []
        if self.rff_update_mode == "rls":
            v_tgt_w = tgt_w - self.value_center
            for h, (k_h, st) in enumerate(zip(self._head_k_wins, self._online_rff_states)):
                s_mat, p_mat, v_vec, tail, tail_len = self._unpack_rls_head_state(st, flat_dim)
                if self.k_max > 1:
                    write_tail = torch.cat((tail[:, 1:, :], ctx_w.unsqueeze(1)), dim=1)
                else:
                    write_tail = ctx_w.unsqueeze(1)
                write_tlen = (tail_len.squeeze(-1) + 1).clamp_max(self.k_max)
                u_w = write_tail[:, self.k_max - k_h :, :].reshape(batch, k_h * self.context_dim)
                w_valid = write_tlen >= k_h
                s_new, p_new, v_new = self._rls_write_head(
                    h, s_mat, p_mat, v_vec, u_w, v_tgt_w, w_valid
                )
                _, hit_h = self._rls_read_head(h, s_new, p_new, v_new, u_w, w_valid)
                new_states.append(
                    self._pack_rls_head_state(s_new, p_new, v_new, write_tail, write_tlen.unsqueeze(-1))
                )
                hit_parts.append(hit_h.unsqueeze(-1))
        else:
            for mem, st in zip(self.rff_bank, self._online_rff_states):
                s_mat, tail, tail_len = mem.unpack_state(st)
                if self.k_max > 1:
                    write_tail = torch.cat((tail[:, 1:, :], ctx_w.unsqueeze(1)), dim=1)
                else:
                    write_tail = ctx_w.unsqueeze(1)
                write_tlen = (tail_len + 1).clamp_max(self.k_max)
                write_init = mem.pack_state(s_mat, write_tail, write_tlen)
                _, hit_m, upd_state = mem(
                    ctx_w.unsqueeze(1),
                    v_seq=tgt_w.unsqueeze(1),
                    init_state=write_init,
                    disable_memory=False,
                )
                s_new, _, _ = mem.unpack_state(upd_state)
                new_states.append(mem.pack_state(s_new, write_tail, write_tlen))
                hit_parts.append(hit_m[:, 0, :])
        self._online_rff_states = new_states

        # 3. Update 2-step detached target-summary ring for B=1 Dirac thermostat (zero raw replay).
        if batch == 1 and self._summary_proj.numel():
            s_proj = self._summary_proj.to(device=dev, dtype=dtype)
            s_cur = F.linear(flat_t.to(device=dev, dtype=dtype), s_proj)  # [1, S]
            h_cur = torch.cat(hit_parts, dim=-1).to(device=dev, dtype=dtype)  # [1, H]
            if not self._thermo_target_ring.numel():
                self._thermo_target_ring = torch.zeros((2, s_cur.shape[1]), device=dev, dtype=dtype)
                self._thermo_hit_ring = torch.zeros((2, self.num_heads), device=dev, dtype=dtype)
            self._thermo_target_ring[0].copy_(self._thermo_target_ring[1])
            self._thermo_target_ring[1].copy_(s_cur[0])
            self._thermo_hit_ring[0].copy_(self._thermo_hit_ring[1])
            self._thermo_hit_ring[1].copy_(h_cur[0])
            self._thermo_ring_count = min(2, self._thermo_ring_count + 1)

        self._online_prev_ctx.copy_(ctx_w)
        self._online_has_prev.fill_(True)

    @torch.no_grad()
    def export_stats_state(self) -> dict[str, Any]:
        """Export a detached CPU snapshot of associative memory and causal scan state."""
        return {
            "format": "vector_causal_contraction_stats_v1",
            "target_dim": self._resolved_target_dim,
            "context_dim": self.context_dim,
            "rff_update_mode": self.rff_update_mode,
            "rff_k_wins": self.rff_k_wins,
            "rff_omegas": self.rff_omegas,
            "rff_d_k": self.rff_d_k,
            "online_updates": int(self.online_updates.item()),
            "self_feed_steps": int(self.self_feed_steps.item()),
            "online_slot_count": self._online_slot_count,
            "online_rff_states": [st.detach().cpu().contiguous().clone() for st in self._online_rff_states],
            "online_scan_state": self._online_scan_state.detach().cpu().contiguous().clone(),
            "online_drift_state": self._online_drift_state.detach().cpu().contiguous().clone(),
            "online_prev_ctx": self._online_prev_ctx.detach().cpu().contiguous().clone(),
            "online_has_prev": self._online_has_prev.detach().cpu().contiguous().clone(),
        }

    @torch.no_grad()
    def merge_stats_state(self, peer_stats: Mapping[str, Any], mode: str = "merge") -> dict[str, Any]:
        """Synchronize online associative memory state across federated islands."""
        if mode not in VALID_SYNC_MODES:
            raise ValueError(f"mode must be one of {VALID_SYNC_MODES}, got {mode!r}")
        if not isinstance(peer_stats, Mapping):
            raise TypeError("peer_stats must be a mapping returned by export_stats_state()")
        if int(peer_stats.get("context_dim", -1)) != self.context_dim:
            raise ValueError(f"peer context_dim {peer_stats.get('context_dim')} != local {self.context_dim}")
        if mode == "local":
            return self.export_stats_state()

        peer_tdim = peer_stats.get("target_dim")
        peer_updates = int(peer_stats.get("online_updates", 0))
        peer_rff: list[torch.Tensor] = list(peer_stats.get("online_rff_states", []))
        if peer_tdim is None or self.context_dim == 0 or not peer_rff:
            if mode == "master":
                self.online_updates.fill_(peer_updates)
                self.self_feed_steps.fill_(int(peer_stats.get("self_feed_steps", 0)))
            return self.export_stats_state()

        dev, dtype = self._ref_device_dtype()
        self._ensure_memory_bank(int(peer_tdim), device=dev, dtype=dtype)
        peer_slots = int(peer_stats.get("online_slot_count", 0))
        expected_banks = self.num_heads if self.rff_update_mode == "rls" else self.num_banks
        if len(peer_rff) != expected_banks:
            raise ValueError(f"peer bank count {len(peer_rff)} != local {expected_banks}")

        if mode == "master" or self._online_slot_count == 0 or int(self.online_updates.item()) == 0:
            self._online_slot_count = peer_slots
            self._online_rff_states = [st.to(device=dev).clone() for st in peer_rff]
            self._online_scan_state = peer_stats["online_scan_state"].to(device=dev).clone()
            self._online_drift_state = peer_stats["online_drift_state"].to(device=dev).clone()
            self._online_prev_ctx = peer_stats["online_prev_ctx"].to(device=dev).clone()
            self._online_has_prev = peer_stats["online_has_prev"].to(device=dev).clone()
            self.online_updates.fill_(peer_updates)
            self.self_feed_steps.fill_(int(peer_stats.get("self_feed_steps", 0)))
            return self.export_stats_state()

        if peer_updates == 0:
            return self.export_stats_state()
        if peer_slots != self._online_slot_count:
            raise ValueError(
                f"cannot merge mismatched online_slot_count {peer_slots} != {self._online_slot_count}"
            )

        loc_u = float(int(self.online_updates.item()))
        peer_u = float(peer_updates)
        w_loc = loc_u / (loc_u + peer_u)
        w_peer = peer_u / (loc_u + peer_u)
        merged_states: list[torch.Tensor] = []
        if self.rff_update_mode == "rls":
            assert self._resolved_target_dim is not None
            for loc_st, peer_st in zip(self._online_rff_states, peer_rff):
                s_l, p_l, v_l, tail_l, tlen_l = self._unpack_rls_head_state(loc_st, self._resolved_target_dim)
                s_p, p_p, v_p, _, _ = self._unpack_rls_head_state(
                    peer_st.to(device=loc_st.device, dtype=loc_st.dtype), self._resolved_target_dim
                )
                merged_states.append(
                    self._pack_rls_head_state(
                        w_loc * s_l + w_peer * s_p,
                        w_loc * p_l + w_peer * p_p,
                        w_loc * v_l + w_peer * v_p,
                        tail_l,
                        tlen_l,
                    )
                )
        else:
            for mem, loc_st, peer_st in zip(self.rff_bank, self._online_rff_states, peer_rff):
                s_l, tail_l, tlen_l = mem.unpack_state(loc_st)
                s_p, _, _ = mem.unpack_state(peer_st.to(device=loc_st.device, dtype=loc_st.dtype))
                s_m = w_loc * s_l + w_peer * s_p
                merged_states.append(mem.pack_state(s_m, tail_l, tlen_l))
        self._online_rff_states = merged_states
        self.online_updates.add_(peer_updates)
        self.self_feed_steps.add_(int(peer_stats.get("self_feed_steps", 0)))
        return self.export_stats_state()

    def diagnostics(self) -> dict[str, Any]:
        return {
            "manipulator": self.manipulator_spec(),
            "online_updates": int(self.online_updates.item()),
            "self_feed_steps": int(self.self_feed_steps.item()),
            "last_mean_hit": float(self.last_mean_hit.item()),
            "last_copy_weight": float(self.last_copy_weight.item()),
            "last_thermostat_p_drop": float(self.last_thermostat_p_drop.item()),
            "disable_memory": self.disable_memory,
            "rff_update_mode": self.rff_update_mode,
            "rls_var_tau": self.rls_var_tau,
            "rls_var_power": self.rls_var_power,
            "contraction_mode": self.contraction_mode,
            "pure_adversarial": True,
            "fwad_path_is_attn_free": bool(self._fwad_path_is_attn_free),
            "observation_state_retained": (
                self._target is not None
                or self._pending_context is not None
                or self._pending_fake_d is not None
            ),
        }


class VectorHybridCausalContractionPrior(VectorGAILConditionalPrior):
    """Domain-agnostic batched Unified Frontier hybrid prior (v4-hybrid generalization).

    Composes :class:`VectorGAILConditionalPrior` as the un-starved base ``p_head``
    provider on arbitrary ``[B, *target_shape]`` vector tensors with:

      1. Paired unit-energy Orthogonal Random Fourier Feature (ORF) Sherman-Morrison
         RLS (``rff_omegas=(3.5, 4.0)``, ``rff_d_k=1536``, ``rff_gamma=0.998``,
         ``rls_reg=0.01``) with quadratic conditional residual-variance gating
         (``rls_var_tau=0.007``, ``rls_var_power=2``) so stochastic multimodal forks
         attenuate RLS hit toward ``0`` and fall back bit-exact to base ``p_head``.
      2. :class:`StickBreakingCopyGate` (``gate_init_bias=(1.5, 3.5)``,
         ``hit_deadzone=0.25``, ``hit_full=0.75``, ``unbias_clamp=1.0``) supervised
         via scale-invariant normalized relative-MSE against causal D-phase ``p_head_d``.
      3. Calibrated ``clean_d_self_g`` causal rollout contraction
         (``contraction_warmup_steps=20``, ``contraction_ramp_steps=80``,
         ``contraction_period=3``, ``contraction_phases=(1, 2)``, ``drift_scale=3.5``)
         exposing ``active_context()`` so critic ``D`` stays strictly on ``ctx_clean``
         while generator ``G`` contracts causally drifted ``ctx_self``.

    Defaults to ``reconstruction_loss="mse"`` and unclamped recall
    (``rls_clamp_recall=False``) so arbitrary unbounded vector tensors work
    out-of-the-box; image-like ``[0, 1]`` targets may opt into
    ``reconstruction_loss="binary_cross_entropy"``, ``target_center=0.5``, and
    ``rls_clamp_recall=True``.
    """

    _fwad_path_is_attn_free: bool = True
    additive_transform: bool = True
    config_fields = VectorGAILConditionalPrior.config_fields + (
        "disable_memory",
        "rff_omegas",
        "rff_d_k",
        "rff_gamma",
        "rls_reg",
        "rls_p_cap_mult",
        "rls_clamp_recall",
        "rls_var_tau",
        "rls_var_power",
        "rls_var_min_leverage",
        "hit_deadzone",
        "hit_full",
        "unbias_clamp",
        "gate_hidden_dim",
        "gate_init_bias",
        "gate_loss_weight",
        "gate_tie_penalty",
        "drift_decay",
        "drift_scale",
        "drift_clip",
        "reset_jump_ratio",
        "contraction_mode",
        "contraction_warmup_steps",
        "contraction_ramp_steps",
        "contraction_max_p_self",
        "contraction_period",
        "contraction_phases",
        "contraction_clean_prefix_len",
        "keep_memory_clean",
    )

    def __init__(
        self,
        *,
        disable_memory: bool = False,
        rff_omegas: Sequence[float] = (3.5, 4.0),
        rff_d_k: int = 1536,
        rff_gamma: float = 0.998,
        rls_reg: float = 0.01,
        rls_p_cap_mult: float = 10.0,
        rls_clamp_recall: bool = False,
        rls_var_tau: float = 0.007,
        rls_var_power: int = 2,
        rls_var_min_leverage: float = 0.5,
        hit_deadzone: float = 0.25,
        hit_full: float = 0.75,
        unbias_clamp: float = 1.0,
        gate_hidden_dim: int | None = None,
        gate_init_bias: float | Sequence[float] | None = (1.5, 3.5),
        gate_loss_weight: float = 1.0,
        gate_tie_penalty: float = 0.0,
        drift_decay: float = 0.85,
        drift_scale: float = 3.5,
        drift_clip: float = 4.0,
        reset_jump_ratio: float = 35.0,
        contraction_mode: str = "clean_d_self_g",
        contraction_warmup_steps: int = 20,
        contraction_ramp_steps: int = 80,
        contraction_max_p_self: float = 0.75,
        contraction_period: int = 3,
        contraction_phases: Sequence[int] = (1, 2),
        contraction_clean_prefix_len: int = 1,
        keep_memory_clean: bool = True,
        **gail_kwargs: Any,
    ) -> None:
        if not isinstance(disable_memory, bool):
            raise ValueError(f"disable_memory must be a bool, got {disable_memory!r}")
        if not isinstance(rls_clamp_recall, bool):
            raise ValueError(f"rls_clamp_recall must be a bool, got {rls_clamp_recall!r}")
        if not isinstance(keep_memory_clean, bool):
            raise ValueError(f"keep_memory_clean must be a bool, got {keep_memory_clean!r}")
        if contraction_mode == "clean_d_self_g" and not keep_memory_clean:
            raise ValueError("clean_d_self_g contraction requires keep_memory_clean=True")

        omegas = _validate_positive_floats("rff_omegas", rff_omegas)
        for idx in range(1, len(omegas)):
            if omegas[idx] < omegas[idx - 1]:
                raise ValueError(f"rff_omegas must be in ascending order (coarse -> fine), got {rff_omegas!r}")
        d_k = _check_int("rff_d_k", rff_d_k, minimum=2)
        if d_k % 2 != 0:
            raise ValueError(f"rff_d_k must be an even integer >= 2, got {d_k!r}")
        gamma = _check_float("rff_gamma", rff_gamma, min_value=0.0, min_strict=True, max_value=1.0)
        r_reg = _check_float("rls_reg", rls_reg, min_value=0.0, min_strict=True)
        r_cap_mult = _check_float("rls_p_cap_mult", rls_p_cap_mult, min_value=1.0)
        r_var_tau = _check_float("rls_var_tau", rls_var_tau, min_value=0.0)
        r_var_pow = _check_int("rls_var_power", rls_var_power, minimum=1)
        r_var_min_lev = _check_float(
            "rls_var_min_leverage", rls_var_min_leverage, min_value=0.0, max_value=1.0
        )
        dz = _check_float("hit_deadzone", hit_deadzone, min_value=0.0, max_value=1.0)
        hf = _check_float("hit_full", hit_full, min_value=dz, max_value=1.0)
        uc = _check_float("unbias_clamp", unbias_clamp, min_value=0.0, min_strict=True)
        g_hidden = None if gate_hidden_dim is None else _check_int("gate_hidden_dim", gate_hidden_dim, minimum=1)
        g_bias = _validate_gate_init_bias(gate_init_bias)
        g_loss_w = _check_float("gate_loss_weight", gate_loss_weight, min_value=0.0)
        g_tie_p = _check_float("gate_tie_penalty", gate_tie_penalty, min_value=0.0)
        dr_decay = _check_float("drift_decay", drift_decay, min_value=0.0, max_value=1.0)
        dr_scale = _check_float("drift_scale", drift_scale, min_value=0.0)
        dr_clip = _check_float("drift_clip", drift_clip, min_value=0.0, min_strict=True)
        r_jump = _check_float("reset_jump_ratio", reset_jump_ratio, min_value=0.0, min_strict=True)
        phases_tuple = _validate_int_tuple("contraction_phases", contraction_phases)
        schedule = RolloutContractionSchedule(
            mode=contraction_mode,
            max_p_self=contraction_max_p_self,
            warmup_steps=contraction_warmup_steps,
            ramp_steps=contraction_ramp_steps,
            period=contraction_period,
            phases=phases_tuple,
            clean_prefix_len=contraction_clean_prefix_len,
            self_g_weight=1.0,
            keep_memory_clean=keep_memory_clean,
        )

        super().__init__(**gail_kwargs)

        self.disable_memory = disable_memory
        self.rff_omegas = omegas
        self.num_heads = len(omegas)
        self.rff_d_k = d_k
        self._rls_num_freqs = d_k // 2
        self._rls_scale = 1.0 / math.sqrt(float(max(1, self._rls_num_freqs)))
        self.rff_gamma = gamma
        self.rls_reg = r_reg
        self.rls_p_cap_mult = r_cap_mult
        self.rls_clamp_recall = rls_clamp_recall
        self.rls_var_tau = r_var_tau
        self.rls_var_power = r_var_pow
        self.rls_var_min_leverage = r_var_min_lev
        self.hit_deadzone = dz
        self.hit_full = hf
        self.unbias_clamp = uc
        self.gate_hidden_dim = g_hidden
        self.gate_init_bias = g_bias
        self.gate_loss_weight = g_loss_w
        self.gate_tie_penalty = g_tie_p
        self.drift_decay = dr_decay
        self.drift_scale = dr_scale
        self.drift_clip = dr_clip
        self.reset_jump_ratio = r_jump
        self.contraction_schedule = schedule
        self.contraction_mode = schedule.mode
        self.contraction_warmup_steps = schedule.warmup_steps
        self.contraction_ramp_steps = schedule.ramp_steps
        self.contraction_max_p_self = schedule.max_p_self
        self.contraction_period = schedule.period
        self.contraction_phases = schedule.phases
        self.contraction_clean_prefix_len = schedule.clean_prefix_len
        self.keep_memory_clean = schedule.keep_memory_clean
        self.contraction = CausalSelfFeedContraction(schedule)

        if self.context_dim > 0:
            for h, w in enumerate(self.rff_omegas):
                self.register_buffer(
                    f"rls_w_{h}",
                    _make_orthogonal_rff_weights(
                        self._rls_num_freqs,
                        self.context_dim,
                        w,
                        self.encoder_seed + 1009 * (h + 1),
                    ),
                )
                self.register_buffer(
                    f"rls_p_{h}",
                    torch.eye(self.rff_d_k, dtype=torch.float32) * (1.0 / self.rls_reg),
                )
                self.register_buffer(
                    f"rls_v_{h}",
                    torch.zeros(self.rff_d_k, dtype=torch.float32),
                )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.encoder_seed + 7919)
                self.copy_gate: StickBreakingCopyGate | None = StickBreakingCopyGate(
                    d_ctx=self.context_dim + 2 * self.num_heads,
                    num_heads=self.num_heads,
                    hit_deadzone=self.hit_deadzone,
                    hit_full=self.hit_full,
                    unbias_clamp=self.unbias_clamp,
                    gate_hidden_dim=self.gate_hidden_dim,
                    init_bias=self.gate_init_bias,
                )
        else:
            self.copy_gate = None

        # Fixed-shape scalar diagnostic buffers (safe with GANTrainer EMA copies).
        self.register_buffer("hybrid_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("rff_writes", torch.zeros((), dtype=torch.long))
        self.register_buffer("self_feed_steps", torch.zeros((), dtype=torch.long))
        self.register_buffer("episode_reset_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("last_rff_hit_mean", torch.zeros(()))
        self.register_buffer("last_copy_weight_mean", torch.zeros(()))
        self.register_buffer("last_drift_msd", torch.zeros(()))
        self.register_buffer("last_rls_p_max_diag", torch.zeros(()))
        self.register_buffer("last_rls_var_mean", torch.zeros(()))

        # Dynamic-shape tensors (lazy target_dim / batch_size B), persisted via
        # _save_to_state_dict / _load_from_state_dict and moved in _apply.
        self._resolved_target_dim: int | None = None
        self._rls_s: list[torch.Tensor] = []
        self._drift_proj_ortho: torch.Tensor = torch.empty(0, 0)
        self._drift_state: torch.Tensor = torch.empty(0, 0)
        self._last_ctx_clean: torch.Tensor = torch.empty(0, 0)
        self._has_prev_ctx: torch.Tensor = torch.empty(0, dtype=torch.bool)
        self._explicit_reset: torch.Tensor = torch.empty(0, dtype=torch.bool)
        self._ctx_step_diff_ema: torch.Tensor = torch.empty(0)
        self._ctx_step_count: torch.Tensor = torch.empty(0, dtype=torch.long)

        if self.target_dim is not None and self.context_dim > 0:
            self._ensure_hybrid_target_dim(self.target_dim, device=torch.device("cpu"), dtype=torch.float32)

        self._routing_gen = torch.Generator(device="cpu")
        self._routing_gen.manual_seed(self.encoder_seed + 31337)

        self._pending_p_head_d: torch.Tensor | None = None
        self._pending_p_head_g: torch.Tensor | None = None
        self._pending_fake_d: torch.Tensor | None = None
        self._pending_target_flat: torch.Tensor | None = None
        self._pending_rff_hit: torch.Tensor | None = None
        self._pending_ctx_self: torch.Tensor | None = None
        self._pending_used_self_feed: bool = False
        self._pending_is_reset: torch.Tensor | None = None

    def _ensure_hybrid_target_dim(
        self,
        flat_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if self.target_dim is not None and flat_dim != self.target_dim:
            raise ValueError(f"target flattened dim {flat_dim} != configured target_dim={self.target_dim}")
        if self._resolved_target_dim is not None:
            if flat_dim != self._resolved_target_dim:
                raise ValueError(f"target flattened dim {flat_dim} != bound target_dim={self._resolved_target_dim}")
            return
        self._resolved_target_dim = flat_dim
        if self.context_dim == 0:
            return
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        self._rls_s = [
            torch.zeros((flat_dim, self.rff_d_k), device=device, dtype=work_dtype)
            for _ in range(self.num_heads)
        ]
        key = _qr.key("VectorHybridCausalContractionPrior", "drift_proj", self.encoder_seed + 101, self.context_dim, flat_dim)
        self._drift_proj_ortho = (
            _qr.semi_orthogonal(key, self.context_dim, flat_dim).to(device=device, dtype=work_dtype).contiguous()
        )

    def _ensure_drift_slots(self, batch_size: int) -> None:
        if self.context_dim == 0:
            return
        if self._drift_state.ndim == 2 and int(self._drift_state.shape[0]) == batch_size:
            return
        device = self.rff_writes.device
        dtype = self.last_drift_msd.dtype
        self._drift_state = torch.zeros((batch_size, self.context_dim), device=device, dtype=dtype)
        self._last_ctx_clean = torch.zeros((batch_size, self.context_dim), device=device, dtype=dtype)
        self._has_prev_ctx = torch.zeros((batch_size,), device=device, dtype=torch.bool)
        self._explicit_reset = torch.zeros((batch_size,), device=device, dtype=torch.bool)
        self._ctx_step_diff_ema = torch.zeros((batch_size,), device=device, dtype=dtype)
        self._ctx_step_count = torch.zeros((batch_size,), device=device, dtype=torch.long)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._rls_s = [fn(s) for s in self._rls_s]
        if self._drift_proj_ortho.numel():
            self._drift_proj_ortho = fn(self._drift_proj_ortho)
        if self._drift_state.numel():
            self._drift_state = fn(self._drift_state)
        if self._last_ctx_clean.numel():
            self._last_ctx_clean = fn(self._last_ctx_clean)
        if self._has_prev_ctx.numel():
            self._has_prev_ctx = fn(self._has_prev_ctx)
        if self._explicit_reset.numel():
            self._explicit_reset = fn(self._explicit_reset)
        if self._ctx_step_diff_ema.numel():
            self._ctx_step_diff_ema = fn(self._ctx_step_diff_ema)
        if self._ctx_step_count.numel():
            self._ctx_step_count = fn(self._ctx_step_count)
        return self

    def bind(self, base_prior: nn.Module) -> None:
        super().bind(base_prior)
        self.to(device=base_prior.z.device)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        ref_dev = self.rff_writes.device
        destination[prefix + "_resolved_target_dim"] = torch.tensor(
            -1 if self._resolved_target_dim is None else self._resolved_target_dim,
            device=ref_dev,
            dtype=torch.long,
        )
        for h, s_buf in enumerate(self._rls_s):
            destination[prefix + f"rls_s_{h}"] = s_buf if keep_vars else s_buf.detach()
        for name in (
            "drift_proj_ortho",
            "drift_state",
            "last_ctx_clean",
            "has_prev_ctx",
            "explicit_reset",
            "ctx_step_diff_ema",
            "ctx_step_count",
        ):
            tensor = getattr(self, f"_{name}")
            destination[prefix + name] = tensor if keep_vars else tensor.detach()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        ref_dev = self.rff_writes.device
        handled: list[str] = []
        rtd_key = prefix + "_resolved_target_dim"
        if rtd_key in state_dict:
            handled.append(rtd_key)
            rtd_val = int(state_dict[rtd_key].item())
            if rtd_val > 0:
                self._resolved_target_dim = rtd_val
        elif strict:
            missing_keys.append(rtd_key)

        loaded_s: list[torch.Tensor] = []
        for h in range(self.num_heads):
            k = prefix + f"rls_s_{h}"
            if k in state_dict:
                handled.append(k)
                incoming = state_dict[k]
                if isinstance(incoming, torch.Tensor):
                    loaded_s.append(incoming.detach().to(device=ref_dev).clone())
        if loaded_s:
            self._rls_s = loaded_s

        for name in (
            "drift_proj_ortho",
            "drift_state",
            "last_ctx_clean",
            "has_prev_ctx",
            "explicit_reset",
            "ctx_step_diff_ema",
            "ctx_step_count",
        ):
            k = prefix + name
            if k in state_dict:
                handled.append(k)
                incoming = state_dict[k]
                if isinstance(incoming, torch.Tensor):
                    setattr(self, f"_{name}", incoming.detach().to(device=ref_dev).clone())
            elif strict:
                missing_keys.append(k)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        for k in handled:
            if k in unexpected_keys:
                unexpected_keys.remove(k)

    @torch.no_grad()
    def reset_episode(self, episode_reset: torch.Tensor | None = None) -> None:
        """Signal an explicit causal episode boundary for all or flagged slots."""
        if self.context_dim == 0 or not self._drift_state.numel():
            return
        if episode_reset is None:
            self._explicit_reset.fill_(True)
            self._drift_state.zero_()
            return
        if (
            not isinstance(episode_reset, torch.Tensor)
            or episode_reset.dtype != torch.bool
            or tuple(episode_reset.shape) != (int(self._drift_state.shape[0]),)
        ):
            raise ValueError(f"episode_reset must be a BoolTensor of shape ({self._drift_state.shape[0]},)")
        mask = episode_reset.to(device=self._drift_state.device)
        self._explicit_reset = self._explicit_reset | mask
        self._drift_state = torch.where(mask.unsqueeze(1), torch.zeros_like(self._drift_state), self._drift_state)

    def active_context(self) -> torch.Tensor | None:
        """Return active context: ``ctx_clean`` for critic/eval, ``ctx_self`` for contracted G."""
        if self._target is not None:
            if (
                self._is_generator_phase(self.training)
                and self._pending_used_self_feed
                and self._pending_ctx_self is not None
            ):
                return self._pending_ctx_self
            return self._pending_context
        return self._eval_context

    def _is_critic_phase(self) -> bool:
        if self._target is None:
            return False
        if self._explicit_phase is not None:
            return self._explicit_phase == "critic"
        return self._active_phase == "critic"

    @torch.no_grad()
    def _detect_episode_reset(
        self,
        ctx_clean: torch.Tensor,
        explicit_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = int(ctx_clean.shape[0])
        dev = ctx_clean.device
        if self.context_dim == 0:
            return (
                torch.zeros((batch,), device=dev, dtype=torch.bool),
                torch.zeros((batch,), device=dev, dtype=ctx_clean.dtype),
            )
        self._ensure_drift_slots(batch)
        prev = self._last_ctx_clean.to(device=dev, dtype=ctx_clean.dtype)
        has_prev = self._has_prev_ctx.to(device=dev)
        exp_flag = self._explicit_reset.to(device=dev)
        if explicit_mask is not None:
            exp_flag = exp_flag | explicit_mask.to(device=dev, dtype=torch.bool)
        step_msd = (ctx_clean - prev).square().mean(dim=-1)
        ema = self._ctx_step_diff_ema.to(device=dev, dtype=ctx_clean.dtype)
        cnt = self._ctx_step_count.to(device=dev)
        jump_reset = (cnt >= 4) & (ema > 1e-8) & (step_msd > self.reset_jump_ratio * ema)
        is_reset = (~has_prev) | exp_flag | jump_reset
        return is_reset, step_msd

    def _rls_features(
        self,
        head_idx: int,
        ctx: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        w_h: torch.Tensor = getattr(self, f"rls_w_{head_idx}")
        if w_h.device != device or w_h.dtype != dtype:
            w_h = w_h.to(device=device, dtype=dtype)
        proj = F.linear(ctx, w_h)
        return torch.cat((torch.cos(proj), torch.sin(proj)), dim=-1) * self._rls_scale

    def _query_rff_readonly(
        self,
        ctx: torch.Tensor,
        *,
        work_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stateless read-only query across all H paired ORF-RLS heads."""
        dev = ctx.device
        ctx_w = ctx.detach().to(device=dev, dtype=work_dtype)
        recalls: list[torch.Tensor] = []
        hits: list[torch.Tensor] = []
        lo = 1e-6 - self.target_center
        hi = (1.0 - 1e-6) - self.target_center
        for h in range(self.num_heads):
            k_q = self._rls_features(h, ctx_w, dev, work_dtype)
            s_2d = self._rls_s[h].detach().to(device=dev, dtype=work_dtype)
            p_2d: torch.Tensor = getattr(self, f"rls_p_{h}").detach().to(device=dev, dtype=work_dtype)
            rec_h = k_q @ s_2d.t()
            if self.rls_clamp_recall:
                rec_h = rec_h.clamp(lo, hi)
            recalls.append(rec_h)
            if self.disable_memory or int(self.rff_writes.item()) == 0:
                hits.append(torch.zeros(ctx_w.shape[0], device=dev, dtype=work_dtype))
                continue
            quad = ((k_q @ p_2d) * k_q).sum(dim=-1)
            hit_h = (1.0 - self.rls_reg * quad).clamp(0.0, 1.0)
            if self.rls_var_tau > 0.0:
                v_1d: torch.Tensor = getattr(self, f"rls_v_{h}").detach().to(device=dev, dtype=work_dtype)
                pred_var = F.relu(k_q @ v_1d)
                ratio = pred_var / self.rls_var_tau
                if self.rls_var_power == 1:
                    denom = 1.0 + ratio
                elif self.rls_var_power == 2:
                    denom = 1.0 + ratio * ratio
                else:
                    denom = 1.0 + ratio.pow(self.rls_var_power)
                hit_h = hit_h * (1.0 / denom)
            hits.append(hit_h)
        return torch.stack(recalls, dim=1), torch.stack(hits, dim=1)

    @torch.no_grad()
    def recall_for_context(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read-only recall inspection returning ``(r_est_uncentered, rff_hit, h_gate)``."""
        if self.context_dim == 0 or self.num_heads == 0 or not self._rls_s:
            bsz = int(ctx.shape[0]) if isinstance(ctx, torch.Tensor) and ctx.ndim >= 1 else 1
            tdim = self._resolved_target_dim or self.target_dim or 1
            empty_r = self.last_drift_msd.new_zeros(bsz, 0, tdim)
            empty_h = self.last_drift_msd.new_zeros(bsz, 0)
            return empty_r, empty_h, empty_h
        if ctx.ndim == 1:
            ctx = ctx.unsqueeze(0)
        ctx_c = ctx.detach().to(device=self.rff_writes.device).clamp(-self.context_clip, self.context_clip)
        rec_c, hit = self._query_rff_readonly(ctx_c, work_dtype=ctx_c.dtype)
        h_gate, r_est_c = compute_rff_gate_and_est(
            rec_c,
            hit,
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            unbias_clamp=self.unbias_clamp,
        )
        return r_est_c + self.target_center, hit, h_gate

    def _on_enter_training_target(self, batch_size: int) -> None:
        super()._on_enter_training_target(batch_size)
        self._pending_p_head_d = None
        self._pending_p_head_g = None
        self._pending_fake_d = None
        self._pending_rff_hit = None
        self._pending_ctx_self = self._pending_context
        self._pending_used_self_feed = False
        self._pending_is_reset = None
        assert self._target is not None
        flat_dim = math.prod(self._target.shape[1:])
        dev = self.feature_centroids.device
        dtype = self.feature_centroids.dtype
        self._ensure_hybrid_target_dim(flat_dim, device=dev, dtype=dtype)
        self._pending_target_flat = self._target.detach().reshape(batch_size, flat_dim).to(device=dev, dtype=dtype).clone()
        if self.context_dim > 0 and self._pending_context is not None:
            self._ensure_drift_slots(batch_size)
            is_reset, _ = self._detect_episode_reset(self._pending_context, self._pending_episode_reset)
            self._pending_is_reset = is_reset
            if self._pending_episode_reset is not None and bool(self._pending_episode_reset.any()):
                mask = self._pending_episode_reset.to(device=self._drift_state.device)
                self._drift_state = torch.where(
                    mask.unsqueeze(1), torch.zeros_like(self._drift_state), self._drift_state
                )

    def _clear_pending_state(self) -> None:
        super()._clear_pending_state()
        self._pending_p_head_d = None
        self._pending_p_head_g = None
        self._pending_fake_d = None
        self._pending_target_flat = None
        self._pending_rff_hit = None
        self._pending_ctx_self = None
        self._pending_used_self_feed = False
        self._pending_is_reset = None

    def sample_indices(self, base_prior, batch_size, *, generator=None):
        indices = super().sample_indices(base_prior, batch_size, generator=generator)
        if (
            self._is_generator_phase(self.training)
            and self.training
            and self.context_dim > 0
            and not self.disable_memory
            and self.contraction_mode == "clean_d_self_g"
            and self._pending_context is not None
            and int(self._has_prev_ctx.numel()) == int(self._pending_context.shape[0])
            and should_run_self_feed(int(self.hybrid_steps.item()), self.contraction.schedule)
        ):
            with torch.no_grad():
                ctx_clean = self._pending_context
                er_now = (
                    torch.zeros((ctx_clean.shape[0],), device=ctx_clean.device, dtype=torch.bool)
                    if self._pending_is_reset is None
                    else self._pending_is_reset.to(device=ctx_clean.device)
                )
                can_drift = self._has_prev_ctx.to(device=ctx_clean.device) & (~er_now)
                if bool(can_drift.any()):
                    prev_c = self._last_ctx_clean.to(device=ctx_clean.device, dtype=ctx_clean.dtype)
                    drift_c = self._drift_state.to(device=ctx_clean.device, dtype=ctx_clean.dtype)
                    ctx_drift = (ctx_clean + drift_c).clamp(-self.context_clip, self.context_clip)
                    ctx_pair = torch.stack((prev_c, ctx_clean), dim=1)
                    drift_pair = torch.stack((ctx_drift, ctx_drift), dim=1)
                    reset_pair = torch.stack((torch.zeros_like(er_now), ~can_drift), dim=1)
                    ctx_out, use_mask = self.contraction(
                        ctx_pair,
                        drift_pair,
                        step=int(self.hybrid_steps.item()),
                        episode_reset=reset_pair,
                        generator=self._routing_gen,
                        return_mask=True,
                    )
                    if bool(use_mask[:, 1].any()):
                        self._pending_ctx_self = ctx_out[:, 1].detach().clone()
                        self._pending_used_self_feed = True
        return indices

    def _apply_copy_gate(
        self,
        p_head: torch.Tensor,
        ctx_2d: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.copy_gate is not None
        bsz = int(p_head.shape[0])
        flat_dim = math.prod(p_head.shape[1:])
        gate_dtype = self.copy_gate.copy_gate_pre.weight.dtype
        work_dtype = torch.promote_types(p_head.dtype, gate_dtype)
        p_w = p_head.reshape(bsz, flat_dim).to(dtype=work_dtype)
        p_c = p_w - self.target_center
        ctx_b = ctx_2d.to(device=p_head.device, dtype=work_dtype)
        if ctx_b.shape[0] == 1 and bsz > 1:
            ctx_b = ctx_b.expand(bsz, -1)
        rff_rec, rff_hit = self._query_rff_readonly(ctx_b, work_dtype=work_dtype)
        match_feat = rff_match_features(
            p_c.detach(),
            rff_rec,
            rff_hit,
            hit_deadzone=self.hit_deadzone,
            hit_full=self.hit_full,
            unbias_clamp=self.unbias_clamp,
        )
        h_in = torch.cat((ctx_b, match_feat.to(dtype=work_dtype)), dim=-1)
        gate_out = self.copy_gate(p_c, h_in, rff_rec, rff_hit, disable_memory=False, return_details=True)
        any_hit = (gate_out.h_gate > 0.0).any(dim=-1, keepdim=True)
        p_out = torch.where(any_hit, gate_out.p_out + self.target_center, p_w).to(dtype=p_head.dtype)
        return p_out.reshape_as(p_head), gate_out.head_weights, rff_hit

    def postprocess_generated(self, generated: torch.Tensor) -> torch.Tensor:
        """Apply bounded stick-breaking copy gating during critic D phase and read-only eval."""
        if not isinstance(generated, torch.Tensor) or not generated.is_floating_point() or generated.ndim < 2:
            raise ValueError("postprocess_generated requires a floating tensor with shape [B, ...]")
        bsz = int(generated.shape[0])
        if bsz < 1:
            raise ValueError("generated batch size must be >= 1")
        in_train = self._target is not None
        is_d = in_train and self._is_critic_phase()
        is_g = in_train and self._is_generator_phase(self.training)

        if self.disable_memory or self.context_dim == 0 or self.copy_gate is None:
            if is_d:
                self._pending_p_head_d = generated.detach().clone()
                self._pending_fake_d = generated.detach().reshape(bsz, -1).clone()
            return generated

        if is_g:
            # Keep base VectorGAILConditionalPrior p_head_g 100% un-starved;
            # StickBreakingCopyGate is supervised apples-to-apples against causal D-phase p_head_d.
            self._pending_p_head_g = generated
            return generated

        if is_d:
            self._pending_p_head_d = generated.detach().clone()

        if int(self.rff_writes.item()) == 0 or not self._rls_s:
            if is_d:
                self._pending_fake_d = generated.detach().reshape(bsz, -1).clone()
            return generated

        ctx = self._resolve_query_context(bsz)
        if ctx is None or ctx.numel() == 0:
            if is_d:
                self._pending_fake_d = generated.detach().reshape(bsz, -1).clone()
            return generated

        out, _, rff_hit = self._apply_copy_gate(generated, ctx)
        if is_d:
            self._pending_rff_hit = rff_hit.detach().clone()
            self._pending_fake_d = out.detach().reshape(bsz, -1).clone()
        return out

    def regularize(self, raw_rows, *, sampled_codes=None, indices=None, generated=None, logits=None):
        p_head_g = self._pending_p_head_g if self._pending_p_head_g is not None else generated
        self._pending_p_head_g = None
        total = super().regularize(
            raw_rows,
            sampled_codes=sampled_codes,
            indices=indices,
            generated=p_head_g,
            logits=logits,
        )
        if (
            self.disable_memory
            or self.context_dim == 0
            or self.copy_gate is None
            or not self.training
            or self._target is None
            or self._pending_p_head_d is None
            or self._pending_context is None
            or int(self.rff_writes.item()) == 0
            or not self._rls_s
            or self.gate_loss_weight <= 0.0
        ):
            return total

        target = self._target.to(device=self._pending_p_head_d.device, dtype=self._pending_p_head_d.dtype)
        p_head_det = self._pending_p_head_d.detach()
        e_head = (p_head_det - target).square().mean().detach()
        ctx_clean = self._normalize_context(self._pending_context, int(p_head_det.shape[0]))
        p_gate_clean, w_clean, _ = self._apply_copy_gate(p_head_det, ctx_clean)
        loss_gate = (p_gate_clean - target).square().mean() / (e_head + 1e-6)
        if self.gate_tie_penalty > 0.0:
            loss_gate = loss_gate + self.gate_tie_penalty * w_clean.sum(dim=-1).mean()
        with torch.no_grad():
            self.last_copy_weight_mean.fill_(float(w_clean.detach().sum(dim=-1).mean().item()))
        scale = self.gate_loss_weight / max(self.penalty_weight, 1e-6)
        return total + scale * loss_gate

    @torch.no_grad()
    def _write_rls_clean(self, ctx_clean: torch.Tensor, target_flat: torch.Tensor) -> None:
        dev = ctx_clean.device
        n_obs = int(ctx_clean.shape[0])
        v_centered = target_flat.detach().to(device=dev) - self.target_center
        p_cap = self.rls_p_cap_mult / self.rls_reg
        max_diag = 0.0
        var_sum = 0.0
        for h in range(self.num_heads):
            s_buf = self._rls_s[h]
            p_buf: torch.Tensor = getattr(self, f"rls_p_{h}")
            v_buf: torch.Tensor = getattr(self, f"rls_v_{h}")
            wd = s_buf.dtype
            k_all = self._rls_features(h, ctx_clean.detach().to(device=dev, dtype=wd), dev, wd)
            v_all = v_centered.to(dtype=wd)
            h_var_acc = 0.0
            for i in range(n_obs):
                k_i = k_all[i]
                q = p_buf @ k_i
                quad_prev = torch.dot(k_i, q)
                lev_prev = max(0.0, min(1.0, 1.0 - self.rls_reg * float(quad_prev.item())))
                gain = q / (self.rff_gamma + quad_prev)
                err = v_all[i] - (s_buf @ k_i)
                s_buf.add_(err.unsqueeze(1) * gain.unsqueeze(0))
                obs_var = (
                    err.square().mean()
                    if lev_prev >= self.rls_var_min_leverage
                    else torch.zeros((), device=dev, dtype=wd)
                )
                v_buf.add_((obs_var - torch.dot(v_buf, k_i)) * gain)
                h_var_acc += float(F.relu(torch.dot(v_buf, k_i)).item())
                p_buf.sub_(gain.unsqueeze(1) * q.unsqueeze(0))
                if self.rff_gamma < 1.0:
                    p_buf.div_(self.rff_gamma)
                    dmax = float(torch.diagonal(p_buf).amax().item())
                    if dmax > p_cap:
                        p_buf.mul_(p_cap / dmax)
                        dmax = p_cap
                else:
                    dmax = float(torch.diagonal(p_buf).amax().item())
                if dmax > max_diag:
                    max_diag = dmax
            var_sum += h_var_acc / float(max(1, n_obs))
        self.last_rls_p_max_diag.fill_(max_diag)
        if self.num_heads > 0:
            self.last_rls_var_mean.fill_(var_sum / float(self.num_heads))
        self.rff_writes.add_(n_obs)

    def extract_pending_hybrid_observations(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return detached cloned ``(contexts[B, C], features[B, Z], targets_flat[B, D])``."""
        ctx, feat = self.extract_pending_observations()
        if self._pending_target_flat is None:
            raise RuntimeError("no pending target observations available; call inside training_target(...)")
        return ctx, feat, self._pending_target_flat.detach().clone()

    @torch.no_grad()
    def commit_observations(
        self,
        contexts: torch.Tensor,
        features: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        episode_reset: torch.Tensor | None = None,
        fake_d: torch.Tensor | None = None,
    ) -> None:
        """Commit prototype/context/GAIL stats and update paired ORF-RLS + drift state."""
        super().commit_observations(contexts, features)
        n_obs = int(features.shape[0])
        if n_obs == 0 or self.context_dim == 0:
            return
        tgt_use = targets
        if tgt_use is None and self._pending_target_flat is not None and int(self._pending_target_flat.shape[0]) == n_obs:
            tgt_use = self._pending_target_flat
        if tgt_use is None:
            return

        dev = self.rff_writes.device
        dtype = self.last_drift_msd.dtype
        target_flat = tgt_use.detach().reshape(n_obs, -1).to(device=dev, dtype=dtype)
        flat_dim = int(target_flat.shape[1])
        self._ensure_hybrid_target_dim(flat_dim, device=dev, dtype=dtype)
        self._ensure_drift_slots(n_obs)

        ctx_clean = contexts.detach().to(device=dev, dtype=dtype).clamp(-self.context_clip, self.context_clip)
        er_in = episode_reset if episode_reset is not None else self._pending_episode_reset
        is_reset, step_msd = self._detect_episode_reset(ctx_clean, er_in)
        reset_n = int(is_reset.sum().item())
        if reset_n > 0:
            self.episode_reset_count.add_(reset_n)

        cont_mask = (~is_reset) & self._has_prev_ctx.to(device=dev)
        if bool(cont_mask.any()):
            first_diff = cont_mask & (self._ctx_step_count == 0)
            ema_upd = torch.where(
                first_diff,
                step_msd,
                torch.where(cont_mask, 0.9 * self._ctx_step_diff_ema + 0.1 * step_msd, self._ctx_step_diff_ema),
            )
            self._ctx_step_diff_ema.copy_(ema_upd)
            self._ctx_step_count.add_(cont_mask.to(dtype=torch.long))

        fd_use = fake_d
        if fd_use is None and self._pending_fake_d is not None and int(self._pending_fake_d.shape[0]) == n_obs:
            fd_use = self._pending_fake_d
        if fd_use is not None and self.drift_scale > 0.0 and self._drift_proj_ortho.numel():
            err_flat = fd_use.detach().reshape(n_obs, flat_dim).to(device=dev, dtype=dtype) - target_flat
            delta_drift = self.drift_scale * (err_flat @ self._drift_proj_ortho.to(device=dev, dtype=dtype).t())
        else:
            delta_drift = torch.zeros_like(self._drift_state)

        _, next_drift = causal_decay_reset_scan(
            delta_drift.detach().unsqueeze(1),
            self.drift_decay,
            episode_reset=is_reset.unsqueeze(1),
            init_state=self._drift_state,
            ema=False,
        )
        self._drift_state.copy_(next_drift.clamp(-self.drift_clip, self.drift_clip).to(self._drift_state))
        self.last_drift_msd.fill_(float(self._drift_state.square().mean().item()))

        if not self.disable_memory and self.num_heads > 0:
            self._write_rls_clean(ctx_clean, target_flat)

        if self._pending_rff_hit is not None:
            self.last_rff_hit_mean.fill_(float(self._pending_rff_hit.mean().item()))
        self._last_ctx_clean.copy_(ctx_clean)
        self._has_prev_ctx.fill_(True)
        self._explicit_reset.fill_(False)
        self.hybrid_steps.add_(1)
        if self._pending_used_self_feed:
            self.self_feed_steps.add_(1)

    @torch.no_grad()
    def export_stats_state(self) -> dict[str, Any]:
        state = super().export_stats_state()
        state.update(
            format="vector_hybrid_causal_contraction_stats_v1",
            resolved_target_dim=self._resolved_target_dim,
            rff_omegas=list(self.rff_omegas),
            rff_d_k=self.rff_d_k,
            rls_reg=self.rls_reg,
            rff_writes=int(self.rff_writes.item()),
            self_feed_steps=int(self.self_feed_steps.item()),
            rls_s=[s.detach().cpu().contiguous().clone() for s in self._rls_s],
            rls_p=(
                [getattr(self, f"rls_p_{h}").detach().cpu().contiguous().clone() for h in range(self.num_heads)]
                if self.context_dim > 0
                else []
            ),
            rls_v=(
                [getattr(self, f"rls_v_{h}").detach().cpu().contiguous().clone() for h in range(self.num_heads)]
                if self.context_dim > 0
                else []
            ),
        )
        return state

    @torch.no_grad()
    def merge_stats_state(self, peer_stats: Mapping[str, Any], mode: str = "merge") -> dict[str, Any]:
        super().merge_stats_state(peer_stats, mode=mode)
        if mode == "local" or self.context_dim == 0:
            return self.export_stats_state()
        if "rls_s" not in peer_stats or "rls_p" not in peer_stats or "rls_v" not in peer_stats:
            return self.export_stats_state()

        peer_tdim = peer_stats.get("resolved_target_dim")
        peer_writes = int(peer_stats.get("rff_writes", 0))
        peer_s: list[torch.Tensor] = list(peer_stats["rls_s"])
        peer_p: list[torch.Tensor] = list(peer_stats["rls_p"])
        peer_v: list[torch.Tensor] = list(peer_stats["rls_v"])
        if peer_tdim is None or not peer_s:
            if mode == "master":
                self.rff_writes.fill_(peer_writes)
                self.self_feed_steps.fill_(int(peer_stats.get("self_feed_steps", 0)))
            return self.export_stats_state()

        if len(peer_s) != self.num_heads or len(peer_p) != self.num_heads or len(peer_v) != self.num_heads:
            raise ValueError(f"peer RLS head count {len(peer_s)} != local {self.num_heads}")

        dev = self.rff_writes.device
        dtype = self.last_drift_msd.dtype
        self._ensure_hybrid_target_dim(int(peer_tdim), device=dev, dtype=dtype)

        if mode == "master" or int(self.rff_writes.item()) == 0:
            for h in range(self.num_heads):
                self._rls_s[h].copy_(peer_s[h].to(device=dev, dtype=self._rls_s[h].dtype))
                p_buf: torch.Tensor = getattr(self, f"rls_p_{h}")
                v_buf: torch.Tensor = getattr(self, f"rls_v_{h}")
                p_in = peer_p[h].to(device=dev, dtype=p_buf.dtype)
                p_buf.copy_(0.5 * (p_in + p_in.t()))
                v_buf.copy_(peer_v[h].to(device=dev, dtype=v_buf.dtype))
            self.rff_writes.fill_(peer_writes)
            self.self_feed_steps.fill_(int(peer_stats.get("self_feed_steps", 0)))
            return self.export_stats_state()

        if peer_writes == 0:
            return self.export_stats_state()

        eye = torch.eye(self.rff_d_k, device=dev, dtype=torch.float32)
        lam0 = self.rls_reg * eye
        lam_floor = self.rls_reg / self.rls_p_cap_mult
        for h in range(self.num_heads):
            s_loc = self._rls_s[h].to(device=dev, dtype=torch.float32)
            p_buf = getattr(self, f"rls_p_{h}")
            v_buf = getattr(self, f"rls_v_{h}")
            p_loc = 0.5 * (p_buf.to(device=dev, dtype=torch.float32) + p_buf.to(device=dev, dtype=torch.float32).t())
            v_loc = v_buf.to(device=dev, dtype=torch.float32)
            s_peer = peer_s[h].to(device=dev, dtype=torch.float32)
            p_peer_raw = peer_p[h].to(device=dev, dtype=torch.float32)
            p_peer = 0.5 * (p_peer_raw + p_peer_raw.t())
            v_peer = peer_v[h].to(device=dev, dtype=torch.float32)

            l_loc, info_loc = torch.linalg.cholesky_ex(p_loc)
            l_peer, info_peer = torch.linalg.cholesky_ex(p_peer)
            lam_loc = torch.cholesky_inverse(l_loc) if int(info_loc.item()) == 0 else torch.linalg.solve(p_loc, eye)
            lam_peer = torch.cholesky_inverse(l_peer) if int(info_peer.item()) == 0 else torch.linalg.solve(p_peer, eye)
            lam_m = 0.5 * ((lam_loc + lam_peer - lam0) + (lam_loc + lam_peer - lam0).t())
            l_m, info_m = torch.linalg.cholesky_ex(lam_m)
            if int(info_m.item()) == 0:
                p_m = torch.cholesky_inverse(l_m)
            else:
                evals, evecs = torch.linalg.eigh(lam_m)
                evals_c = evals.clamp_min(lam_floor)
                p_m = (evecs * (1.0 / evals_c).unsqueeze(0)) @ evecs.t()
            p_m = 0.5 * (p_m + p_m.t())
            s_m = (s_loc @ lam_loc + s_peer @ lam_peer) @ p_m
            v_m = p_m @ (lam_loc @ v_loc + lam_peer @ v_peer)

            self._rls_s[h].copy_(s_m.to(dtype=self._rls_s[h].dtype))
            p_buf.copy_(p_m.to(dtype=p_buf.dtype))
            v_buf.copy_(v_m.to(dtype=v_buf.dtype))

        self.rff_writes.add_(peer_writes)
        self.self_feed_steps.add_(int(peer_stats.get("self_feed_steps", 0)))
        return self.export_stats_state()

    def diagnostics(self) -> dict[str, Any]:
        result = super().diagnostics()
        result.update(
            disable_memory=self.disable_memory,
            rls_reg=self.rls_reg,
            rls_clamp_recall=self.rls_clamp_recall,
            rls_var_tau=self.rls_var_tau,
            rls_var_power=self.rls_var_power,
            rls_var_min_leverage=self.rls_var_min_leverage,
            contraction_mode=self.contraction_mode,
            rff_writes=int(self.rff_writes.item()),
            self_feed_steps=int(self.self_feed_steps.item()),
            episode_reset_count=int(self.episode_reset_count.item()),
            last_rff_hit_mean=float(self.last_rff_hit_mean.item()),
            last_copy_weight_mean=float(self.last_copy_weight_mean.item()),
            last_drift_msd=float(self.last_drift_msd.item()),
            last_rls_p_max_diag=float(self.last_rls_p_max_diag.item()),
            last_rls_var_mean=float(self.last_rls_var_mean.item()),
            fwad_path_is_attn_free=bool(self._fwad_path_is_attn_free),
            observation_state_retained=bool(
                result["observation_state_retained"]
                or self._pending_p_head_d is not None
                or self._pending_p_head_g is not None
                or self._pending_fake_d is not None
                or self._pending_target_flat is not None
                or self._pending_rff_hit is not None
                or self._pending_ctx_self is not None
                or bool(self._pending_used_self_feed)
            ),
        )
        return result


__all__ = [
    "VALID_RECONSTRUCTION_LOSSES",
    "VALID_SYNC_MODES",
    "VectorCausalContractionPrior",
    "VectorFeatureConditionalPrior",
    "VectorGAILConditionalPrior",
    "VectorHybridCausalContractionPrior",
]
