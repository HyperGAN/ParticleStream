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

from collections.abc import Mapping
from contextlib import contextmanager
import math
from typing import Any

import torch
import torch.nn.functional as F

from particlegan import _qr
from particlegan.priors import PriorManipulator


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


__all__ = [
    "VALID_RECONSTRUCTION_LOSSES",
    "VALID_SYNC_MODES",
    "VectorFeatureConditionalPrior",
    "VectorGAILConditionalPrior",
]
