"""Pure functional, domain-agnostic batched episode memories for streaming GANs.

Unlike legacy ``FastWeightMemory`` and ``CausalStateMemory`` (which hardcode
``(1, 1, 8, 8)`` frames and hold mutable buffers on the module), every module
here:
  * Operates on arbitrary observation dimensions ``[B, obs_dim]`` (or any
    ``[B, *obs_shape]`` whose trailing dimensions flatten to ``obs_dim``) and
    any batch size ``B >= 1`` (where ``B = 1`` is simply the 1-slot case).
  * Holds **zero** mutable buffers on the module itself. All temporal state
    travels explicitly in detached ``mem_state`` (leading dimension ``B``).
  * Supports exact per-slot episode resets via ``episode_reset: BoolTensor[B]``
    that zero only flagged slots while leaving every other slot bit-identical.
  * Supports both a single packed ``Tensor[B, state_dim]`` representation
    (default, so ``mem_state`` passes directly through HyperGAN ``batch``
    tensor checks, previews, and EMA bundles) and a structured
    ``dict[str, Tensor]`` representation via ``pack_state`` / ``unpack_state``
    or ``initial_state(..., as_dict=True)``.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
import torch.nn.functional as F
from torch import nn


StateType = torch.Tensor | dict[str, torch.Tensor]


def _check_positive_int(name: str, value: int, *, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _check_finite_float(
    name: str,
    value: float,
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


def _validate_obs(obs: torch.Tensor, obs_dim: int) -> torch.Tensor:
    if not isinstance(obs, torch.Tensor) or obs.ndim < 2 or obs.shape[0] < 1:
        raise ValueError("obs must be a nonempty floating tensor with shape [B, ...]")
    if not obs.is_floating_point():
        raise ValueError(f"obs must be a floating-point tensor, got dtype={obs.dtype}")
    flat_dim = math.prod(obs.shape[1:])
    if flat_dim != obs_dim:
        raise ValueError(f"obs trailing dims flatten to {flat_dim}, expected obs_dim={obs_dim}")
    if not bool(torch.isfinite(obs.detach()).all()):
        raise ValueError("obs must be finite")
    return obs.reshape(obs.shape[0], obs_dim)


def _validate_reset_mask(episode_reset: torch.Tensor, batch_size: int) -> torch.Tensor:
    if (
        not isinstance(episode_reset, torch.Tensor)
        or episode_reset.dtype != torch.bool
        or tuple(episode_reset.shape) != (batch_size,)
    ):
        raise ValueError(f"episode_reset must be a BoolTensor of shape ({batch_size},)")
    return episode_reset


class _BaseFunctionalMemory(nn.Module):
    """Shared packed/dict state validation and slot-reset helpers (zero buffers)."""

    obs_dim: int
    context_dim: int
    state_dim: int

    def _state_specs(self) -> tuple[tuple[str, tuple[int, ...], bool], ...]:
        """Return ``(name, inner_shape, is_long_counter)`` entries defining the state layout."""
        raise NotImplementedError

    def _default_device_dtype(
        self,
        device: torch.device | str | None,
        dtype: torch.dtype | None,
    ) -> tuple[torch.device, torch.dtype]:
        ref = self.key_proj.weight
        eff_device = ref.device if device is None else torch.device(device)
        eff_dtype = ref.dtype if dtype is None else dtype
        return eff_device, eff_dtype

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        as_dict: bool = False,
    ) -> StateType:
        """Create a fresh zero-initialized detached state for ``batch_size`` slots.

        Returns a single packed ``Tensor[B, state_dim]`` by default
        (``as_dict=False``), or a ``dict[str, Tensor]`` when ``as_dict=True``.
        """
        batch = _check_positive_int("batch_size", batch_size, minimum=1)
        eff_device, eff_dtype = self._default_device_dtype(device, dtype)
        if not as_dict:
            return torch.zeros((batch, self.state_dim), device=eff_device, dtype=eff_dtype)
        state: dict[str, torch.Tensor] = {}
        for name, inner_shape, is_long in self._state_specs():
            t_dtype = torch.long if is_long else eff_dtype
            state[name] = torch.zeros((batch, *inner_shape), device=eff_device, dtype=t_dtype)
        return state

    def pack_state(self, mem_state: StateType) -> torch.Tensor:
        """Pack a structured state dict into a contiguous ``Tensor[B, state_dim]``."""
        if isinstance(mem_state, torch.Tensor):
            if mem_state.ndim != 2 or mem_state.shape[0] < 1 or mem_state.shape[1] != self.state_dim:
                raise ValueError(f"packed mem_state must have shape (B, {self.state_dim}), got {tuple(mem_state.shape)}")
            if not mem_state.is_floating_point() or not bool(torch.isfinite(mem_state.detach()).all()):
                raise ValueError("packed mem_state must be a finite floating tensor")
            return mem_state.detach().clone()
        validated = self._validate_dict_state(mem_state)
        ref = validated["matrix"]
        batch = ref.shape[0]
        parts = []
        for name, _, _ in self._state_specs():
            part = validated[name].detach().to(device=ref.device, dtype=ref.dtype)
            parts.append(part.reshape(batch, -1))
        return torch.cat(parts, dim=1)

    def unpack_state(self, mem_state: StateType) -> dict[str, torch.Tensor]:
        """Unpack a packed ``Tensor[B, state_dim]`` (or clone a state dict) into named tensors."""
        if isinstance(mem_state, Mapping):
            validated = self._validate_dict_state(mem_state)
            return {k: v.detach().clone() for k, v in validated.items()}
        if not isinstance(mem_state, torch.Tensor):
            raise TypeError("mem_state must be a packed Tensor[B, state_dim] or dict[str, Tensor]")
        if mem_state.ndim != 2 or mem_state.shape[0] < 1 or mem_state.shape[1] != self.state_dim:
            raise ValueError(f"packed mem_state must have shape (B, {self.state_dim}), got {tuple(mem_state.shape)}")
        if not mem_state.is_floating_point() or not bool(torch.isfinite(mem_state.detach()).all()):
            raise ValueError("packed mem_state must be a finite floating tensor")
        raw = mem_state.detach()
        batch = raw.shape[0]
        out: dict[str, torch.Tensor] = {}
        offset = 0
        for name, inner_shape, is_long in self._state_specs():
            width = math.prod(inner_shape) if inner_shape else 1
            chunk = raw[:, offset : offset + width]
            offset += width
            if is_long:
                out[name] = chunk.reshape((batch, *inner_shape)).round().to(dtype=torch.long).clone()
            else:
                out[name] = chunk.reshape((batch, *inner_shape)).clone()
        return out

    def _validate_dict_state(
        self,
        mem_state: Mapping[str, torch.Tensor],
        *,
        batch_size: int | None = None,
    ) -> dict[str, torch.Tensor]:
        specs = self._state_specs()
        expected_keys = {name for name, _, _ in specs}
        if set(mem_state.keys()) != expected_keys:
            raise ValueError(
                f"mem_state keys mismatch: expected {sorted(expected_keys)}, got {sorted(mem_state.keys())}"
            )
        inferred_batch = batch_size
        out: dict[str, torch.Tensor] = {}
        for name, inner_shape, is_long in specs:
            tensor = mem_state[name]
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 1 + len(inner_shape) or tensor.shape[0] < 1:
                raise ValueError(f"mem_state[{name!r}] must have shape (B, *{inner_shape}), got {type(tensor)}")
            if inferred_batch is None:
                inferred_batch = tensor.shape[0]
            elif tensor.shape[0] != inferred_batch:
                raise ValueError(
                    f"mem_state[{name!r}] batch size {tensor.shape[0]} differs from expected {inferred_batch}"
                )
            if tuple(tensor.shape[1:]) != inner_shape:
                raise ValueError(
                    f"mem_state[{name!r}] trailing shape {tuple(tensor.shape[1:])} != {inner_shape}"
                )
            if is_long:
                if tensor.is_floating_point() or tensor.dtype == torch.bool:
                    raise ValueError(f"mem_state[{name!r}] must be an integer tensor, got {tensor.dtype}")
            else:
                if not tensor.is_floating_point() or not bool(torch.isfinite(tensor.detach()).all()):
                    raise ValueError(f"mem_state[{name!r}] must be a finite floating tensor")
            out[name] = tensor
        return out

    def reset_slots(self, mem_state: StateType, episode_reset: torch.Tensor) -> StateType:
        """Reset only slots where ``episode_reset[i]`` is True; leave all other slots bit-identical."""
        if isinstance(mem_state, torch.Tensor):
            if mem_state.ndim != 2 or mem_state.shape[0] < 1 or mem_state.shape[1] != self.state_dim:
                raise ValueError(f"packed mem_state must have shape (B, {self.state_dim}), got {tuple(mem_state.shape)}")
            if not mem_state.is_floating_point() or not bool(torch.isfinite(mem_state.detach()).all()):
                raise ValueError("packed mem_state must be a finite floating tensor")
            mask = _validate_reset_mask(episode_reset, mem_state.shape[0]).to(device=mem_state.device).unsqueeze(-1)
            raw = mem_state.detach()
            return torch.where(mask, torch.zeros_like(raw), raw).clone()
        if not isinstance(mem_state, Mapping):
            raise TypeError("mem_state must be a packed Tensor[B, state_dim] or dict[str, Tensor]")
        validated = self._validate_dict_state(mem_state)
        batch = validated["matrix"].shape[0]
        reset = _validate_reset_mask(episode_reset, batch)
        out: dict[str, torch.Tensor] = {}
        for name, tensor in validated.items():
            raw = tensor.detach()
            view_shape = (batch,) + (1,) * (raw.ndim - 1)
            mask = reset.to(device=raw.device).view(view_shape)
            out[name] = torch.where(mask, torch.zeros_like(raw), raw).clone()
        return out

    def _prepare_state(
        self,
        batch_size: int,
        mem_state: StateType | None,
        episode_reset: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[dict[str, torch.Tensor], bool]:
        if mem_state is None:
            packed_output = True
            state_dict = self.initial_state(batch_size, device=device, dtype=dtype, as_dict=True)
            assert isinstance(state_dict, dict)
        elif isinstance(mem_state, torch.Tensor):
            packed_output = True
            if mem_state.shape[0] != batch_size:
                raise ValueError(f"mem_state batch size {mem_state.shape[0]} != obs batch size {batch_size}")
            state_dict = self.unpack_state(mem_state)
        elif isinstance(mem_state, Mapping):
            packed_output = False
            state_dict = self._validate_dict_state(mem_state, batch_size=batch_size)
        else:
            raise TypeError("mem_state must be None, a packed Tensor[B, state_dim], or dict[str, Tensor]")

        if episode_reset is not None:
            reset_state = self.reset_slots(state_dict, episode_reset)
            assert isinstance(reset_state, dict)
            state_dict = reset_state

        aligned: dict[str, torch.Tensor] = {}
        for name, _, is_long in self._state_specs():
            t = state_dict[name].detach()
            if is_long:
                aligned[name] = t.to(device=device, dtype=torch.long)
            else:
                aligned[name] = t.to(device=device, dtype=dtype)
        return aligned, packed_output

    def read_context(
        self,
        obs: torch.Tensor,
        mem_state: StateType | None = None,
        episode_reset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute context without mutating or returning updated memory state."""
        context, _ = self.forward(obs, mem_state=mem_state, episode_reset=episode_reset)
        return context


class FunctionalFastWeightMemory(_BaseFunctionalMemory):
    """Pure functional Hebbian fast-weight memory over arbitrary ``[B, obs_dim]`` streams.

    State per batch slot ``b in 0..B-1`` consists of:
      * ``matrix``: ``[B, context_dim, context_dim]`` decaying outer-product fast weights.
      * ``prev_key``: ``[B, context_dim]`` previous projected key.
      * ``step_count``: ``[B]`` episode step counter (0 on fresh/reset slots).

    All state is explicit and detached across steps (no hidden module buffers,
    no BPTT across steps). Single-step gradients flow through ``key_proj``,
    ``val_proj``, and ``obs`` into ``context`` unless ``detach_context=True``.
    """

    def __init__(
        self,
        obs_dim: int,
        context_dim: int,
        decay: float = 0.90,
        write_lr: float = 0.35,
        *,
        context_scale: float = 1.0,
        velocity_weight: float = 0.5,
        association_weight: float = 0.25,
        diff_threshold: float = 0.0,
        normalize_key: bool = True,
        detach_context: bool = False,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.obs_dim = _check_positive_int("obs_dim", obs_dim, minimum=1)
        self.context_dim = _check_positive_int("context_dim", context_dim, minimum=1)
        self.decay = _check_finite_float("decay", decay, min_value=0.0, max_value=1.0, max_strict=True)
        self.write_lr = _check_finite_float("write_lr", write_lr, min_value=0.0)
        self.context_scale = _check_finite_float("context_scale", context_scale, min_value=0.0, min_strict=True)
        self.velocity_weight = _check_finite_float("velocity_weight", velocity_weight, min_value=0.0)
        self.association_weight = _check_finite_float("association_weight", association_weight, min_value=0.0)
        self.diff_threshold = _check_finite_float("diff_threshold", diff_threshold, min_value=0.0)
        if not isinstance(normalize_key, bool):
            raise ValueError("normalize_key must be a boolean")
        if not isinstance(detach_context, bool):
            raise ValueError("detach_context must be a boolean")
        self.normalize_key = normalize_key
        self.detach_context = detach_context
        self.eps = _check_finite_float("eps", eps, min_value=0.0, min_strict=True)
        self.state_dim = self.context_dim * self.context_dim + self.context_dim + 1

        self.key_proj = nn.Linear(self.obs_dim, self.context_dim, bias=False)
        self.val_proj = nn.Linear(self.obs_dim, self.context_dim, bias=False)

    def _state_specs(self) -> tuple[tuple[str, tuple[int, ...], bool], ...]:
        return (
            ("matrix", (self.context_dim, self.context_dim), False),
            ("prev_key", (self.context_dim,), False),
            ("step_count", (), True),
        )

    def forward(
        self,
        obs: torch.Tensor,
        mem_state: StateType | None = None,
        episode_reset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, StateType]:
        flat = _validate_obs(obs, self.obs_dim)
        batch = flat.shape[0]
        state, packed_output = self._prepare_state(
            batch, mem_state, episode_reset, device=flat.device, dtype=flat.dtype
        )

        prev_matrix = state["matrix"]
        prev_key = state["prev_key"]
        step_count = state["step_count"]
        initialized = (step_count > 0).unsqueeze(-1)

        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.detach_context):
            raw_k = self.key_proj(flat)
            key = F.normalize(raw_k, dim=-1, eps=self.eps) if self.normalize_key else raw_k
            value = F.normalize(self.val_proj(flat), dim=-1, eps=self.eps)
            assoc = torch.einsum("bi,bj->bij", value, prev_key)
            cur_matrix = prev_matrix * self.decay + self.write_lr * assoc
            diff = torch.where(initialized, key - prev_key, torch.zeros_like(key))
            if self.diff_threshold > 0.0:
                diff_norm = torch.linalg.vector_norm(diff.detach(), dim=-1, keepdim=True)
                diff = torch.where(diff_norm > self.diff_threshold, diff, torch.zeros_like(diff))
            recalled = torch.tanh(torch.bmm(key.unsqueeze(1), cur_matrix.transpose(1, 2)).squeeze(1))
            features = key + self.velocity_weight * diff + self.association_weight * recalled
            context = self.context_scale * features

        if self.detach_context:
            context = context.detach()

        next_dict = {
            "matrix": cur_matrix.detach().clone(),
            "prev_key": key.detach().clone(),
            "step_count": (step_count + 1).detach().clone(),
        }
        next_state: StateType = self.pack_state(next_dict) if packed_output else next_dict
        return context, next_state


class FunctionalCausalStateMemory(_BaseFunctionalMemory):
    """Domain-agnostic causal state memory over arbitrary ``[B, obs_dim]`` streams.

    Generalizes ParticleStream's ``CausalStateMemory`` to arbitrary observation
    dimensions and arbitrary batch sizes ``B >= 1`` while holding zero mutable
    buffers on the module:
      * Appearance projection (centered when ``center_obs=True`` and ``obs_dim > 1``).
      * First-order temporal delta/velocity ``key - prev_key`` on initialized slots.
      * Salient retained key that survives low-contrast/idle observations.
      * Fast-weight associative recall ``tanh(query @ matrix^T)``.
      * Normalized repetition age in the final context coordinate ``context[:, -1]``.

    All state is explicit and detached across steps (no hidden module buffers,
    no 8x8 spatial or wavepacket assumptions).
    """

    def __init__(
        self,
        obs_dim: int,
        context_dim: int,
        decay: float = 0.90,
        write_lr: float = 0.35,
        *,
        contrast_threshold: float = 0.03,
        change_threshold: float = 0.04,
        context_scale: float = 3.0,
        association_weight: float = 0.125,
        age_horizon: int = 8,
        normalize_key: bool = True,
        key_gain: float = 0.5,
        prev_val_weight: float = 0.0,
        center_obs: bool = True,
        detach_context: bool = False,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.obs_dim = _check_positive_int("obs_dim", obs_dim, minimum=1)
        self.context_dim = _check_positive_int("context_dim", context_dim, minimum=2)
        self.decay = _check_finite_float("decay", decay, min_value=0.0, max_value=1.0, max_strict=True)
        self.write_lr = _check_finite_float("write_lr", write_lr, min_value=0.0)
        self.contrast_threshold = _check_finite_float("contrast_threshold", contrast_threshold, min_value=0.0)
        self.change_threshold = _check_finite_float("change_threshold", change_threshold, min_value=0.0)
        self.context_scale = _check_finite_float("context_scale", context_scale, min_value=0.0, min_strict=True)
        self.association_weight = _check_finite_float("association_weight", association_weight, min_value=0.0)
        self.age_horizon = _check_positive_int("age_horizon", age_horizon, minimum=1)
        if not isinstance(normalize_key, bool):
            raise ValueError("normalize_key must be a boolean")
        if not isinstance(center_obs, bool):
            raise ValueError("center_obs must be a boolean")
        if not isinstance(detach_context, bool):
            raise ValueError("detach_context must be a boolean")
        self.normalize_key = normalize_key
        self.key_gain = _check_finite_float("key_gain", key_gain, min_value=0.0, min_strict=True)
        self.prev_val_weight = _check_finite_float("prev_val_weight", prev_val_weight, min_value=0.0)
        self.center_obs = center_obs
        self.detach_context = detach_context
        self.eps = _check_finite_float("eps", eps, min_value=0.0, min_strict=True)
        self.state_dim = self.context_dim * self.context_dim + 3 * self.context_dim + self.obs_dim + 2

        self.key_proj = nn.Linear(self.obs_dim, self.context_dim, bias=False)
        self.val_proj = nn.Linear(self.obs_dim, self.context_dim, bias=False)

    def _state_specs(self) -> tuple[tuple[str, tuple[int, ...], bool], ...]:
        return (
            ("matrix", (self.context_dim, self.context_dim), False),
            ("prev_key", (self.context_dim,), False),
            ("prev_val", (self.context_dim,), False),
            ("retained_key", (self.context_dim,), False),
            ("last_obs", (self.obs_dim,), False),
            ("repetition_age", (), True),
            ("step_count", (), True),
        )

    def forward(
        self,
        obs: torch.Tensor,
        mem_state: StateType | None = None,
        episode_reset: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, StateType]:
        flat = _validate_obs(obs, self.obs_dim)
        batch = flat.shape[0]
        state, packed_output = self._prepare_state(
            batch, mem_state, episode_reset, device=flat.device, dtype=flat.dtype
        )

        prev_matrix = state["matrix"]
        prev_key = state["prev_key"]
        prev_val = state["prev_val"]
        prev_retained = state["retained_key"]
        last_obs = state["last_obs"]
        prev_age = state["repetition_age"]
        step_count = state["step_count"]
        initialized = step_count > 0
        init_col = initialized.unsqueeze(-1)

        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.detach_context):
            centered = flat - flat.mean(dim=-1, keepdim=True) if (self.center_obs and self.obs_dim > 1) else flat
            contrast = centered.detach().square().mean(dim=-1).sqrt()
            salient = contrast >= self.contrast_threshold
            sal_col = salient.unsqueeze(-1)

            proj_key = self.key_proj(centered)
            raw_key = F.normalize(proj_key, dim=-1, eps=self.eps) if self.normalize_key else self.key_gain * proj_key
            key = torch.where(sal_col, raw_key, torch.zeros_like(raw_key))

            proj_val = self.val_proj(centered)
            val_unit = F.normalize(proj_val, dim=-1, eps=self.eps)
            value = torch.where(sal_col, val_unit, torch.zeros_like(val_unit))
            if self.prev_val_weight > 0.0:
                val_raw_inner = val_unit if self.normalize_key else self.key_gain * proj_val
                val_raw = torch.where(sal_col, val_raw_inner, torch.zeros_like(val_raw_inner))
            else:
                val_raw = torch.zeros_like(key)

            difference = torch.where(init_col, key - prev_key, torch.zeros_like(key))
            retained = torch.where(sal_col, key, prev_retained)

            obs_delta = (flat.detach() - last_obs).square().mean(dim=-1).sqrt()
            repeated = initialized & (obs_delta <= self.change_threshold)
            age = torch.where(repeated, (prev_age + 1).clamp_max(self.age_horizon), torch.zeros_like(prev_age))

            assoc = torch.einsum("bi,bj->bij", value, prev_key)
            cur_matrix = prev_matrix * self.decay + self.write_lr * assoc
            query = torch.where(sal_col, key, retained)
            recalled = torch.tanh(torch.bmm(query.unsqueeze(1), cur_matrix.transpose(1, 2)).squeeze(1))
            fallback = torch.where(sal_col, torch.zeros_like(retained), retained)

            features = key + 0.5 * difference + fallback + self.association_weight * recalled
            if self.prev_val_weight > 0.0:
                p_val = torch.where(init_col, prev_val, torch.zeros_like(key))
                features = features + self.prev_val_weight * p_val

            body = self.context_scale * features[:, :-1].clamp(-1.0, 1.0)
            age_feat = (self.context_scale * age.to(dtype=body.dtype) / float(self.age_horizon)).unsqueeze(-1)
            context = torch.cat((body, age_feat), dim=-1)

        if self.detach_context:
            context = context.detach()

        next_dict = {
            "matrix": cur_matrix.detach().clone(),
            "prev_key": key.detach().clone(),
            "prev_val": val_raw.detach().clone(),
            "retained_key": retained.detach().clone(),
            "last_obs": flat.detach().clone(),
            "repetition_age": age.detach().clone(),
            "step_count": (step_count + 1).detach().clone(),
        }
        next_state: StateType = self.pack_state(next_dict) if packed_output else next_dict
        return context, next_state


__all__ = [
    "FunctionalFastWeightMemory",
    "FunctionalCausalStateMemory",
]
