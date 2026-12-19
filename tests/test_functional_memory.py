"""Tests for pure functional, domain-agnostic batched episode memories."""
from __future__ import annotations

import pytest
import torch
from torch.autograd import forward_ad as fwAD

from particlestream import (
    CausalStateMemory,
    FunctionalCausalStateMemory,
    FunctionalFastWeightMemory,
)


@pytest.mark.parametrize("cls", (FunctionalFastWeightMemory, FunctionalCausalStateMemory))
def test_zero_registered_buffers_and_arbitrary_unjev_dims(cls):
    mem = cls(obs_dim=142, context_dim=256)
    assert list(mem.buffers()) == []
    assert dict(mem.named_buffers()) == {}
    assert mem.obs_dim == 142
    assert mem.context_dim == 256
    assert mem.state_dim > 0

    for batch_size in (1, 8):
        state = mem.initial_state(batch_size)
        assert isinstance(state, torch.Tensor)
        assert state.shape == (batch_size, mem.state_dim)
        assert torch.count_nonzero(state) == 0

        obs = torch.randn(batch_size, 142)
        ctx, next_state = mem(obs, state)
        assert ctx.shape == (batch_size, 256)
        assert isinstance(next_state, torch.Tensor)
        assert next_state.shape == (batch_size, mem.state_dim)
        assert torch.isfinite(ctx).all()
        assert torch.isfinite(next_state).all()
        assert not next_state.requires_grad


@pytest.mark.parametrize("cls", (FunctionalFastWeightMemory, FunctionalCausalStateMemory))
def test_packed_and_dict_state_roundtrip_and_format_preservation(cls):
    mem = cls(obs_dim=24, context_dim=12)
    gen = torch.Generator().manual_seed(7)

    packed = mem.initial_state(4)
    as_dict = mem.initial_state(4, as_dict=True)
    assert isinstance(packed, torch.Tensor)
    assert isinstance(as_dict, dict)
    assert torch.equal(mem.pack_state(as_dict), packed)

    for step in range(4):
        obs = torch.randn(4, 24, generator=gen)
        reset = torch.tensor([step == 2, False, step == 3, False])
        ctx_p, packed = mem(obs, packed, episode_reset=reset)
        ctx_d, as_dict = mem(obs, as_dict, episode_reset=reset)
        assert isinstance(packed, torch.Tensor)
        assert isinstance(as_dict, dict)
        assert torch.allclose(ctx_p, ctx_d, atol=1e-6)
        assert torch.allclose(mem.pack_state(as_dict), packed, atol=1e-6)
        unpacked = mem.unpack_state(packed)
        assert set(unpacked.keys()) == set(as_dict.keys())
        for key in as_dict:
            assert torch.allclose(unpacked[key].float(), as_dict[key].float(), atol=1e-6)


@pytest.mark.parametrize("cls", (FunctionalFastWeightMemory, FunctionalCausalStateMemory))
def test_vectorized_b8_matches_independent_b1_under_staggered_resets(cls):
    torch.manual_seed(123)
    mem = cls(obs_dim=32, context_dim=16)
    gen = torch.Generator().manual_seed(42)

    batch = 8
    steps = 12
    obs_seq = torch.randn(steps, batch, 32, generator=gen)
    # Include some repeated and low-contrast observations to exercise every branch.
    obs_seq[4, 2] = obs_seq[3, 2]
    obs_seq[5, 2] = obs_seq[3, 2]
    obs_seq[6, 5] = torch.full((32,), 0.5)

    resets = torch.zeros(steps, batch, dtype=torch.bool)
    resets[0, 1] = True
    resets[3, 0] = True
    resets[5, 4] = True
    resets[7, 2] = True
    resets[7, 7] = True
    resets[10, 5] = True

    batched_state = mem.initial_state(batch)
    single_states = [mem.initial_state(1) for _ in range(batch)]

    for t in range(steps):
        ctx_b, batched_state = mem(obs_seq[t], batched_state, episode_reset=resets[t])
        for b in range(batch):
            ctx_1, single_states[b] = mem(
                obs_seq[t, b : b + 1],
                single_states[b],
                episode_reset=resets[t, b : b + 1],
            )
            assert torch.allclose(ctx_b[b : b + 1], ctx_1, atol=1e-6), f"step={t}, slot={b}"
            assert torch.allclose(batched_state[b : b + 1], single_states[b], atol=1e-6), f"step={t}, slot={b}"


@pytest.mark.parametrize("cls", (FunctionalFastWeightMemory, FunctionalCausalStateMemory))
def test_reset_slots_bit_exact_and_non_mutating(cls):
    mem = cls(obs_dim=16, context_dim=8)
    gen = torch.Generator().manual_seed(99)
    obs1 = torch.randn(5, 16, generator=gen)
    obs2 = torch.randn(5, 16, generator=gen)

    for as_dict in (False, True):
        state = mem.initial_state(5, as_dict=as_dict)
        _, state = mem(obs1, state)
        _, state = mem(obs2, state)
        snapshot = state.clone() if isinstance(state, torch.Tensor) else {k: v.clone() for k, v in state.items()}

        mask = torch.tensor([True, False, True, False, False])
        after = mem.reset_slots(state, mask)

        # Input state must not be mutated in place.
        if isinstance(state, torch.Tensor):
            assert torch.equal(state, snapshot)
            assert torch.count_nonzero(after[mask]) == 0
            assert torch.equal(after[~mask], snapshot[~mask])
        else:
            for k in state:
                assert torch.equal(state[k], snapshot[k])
                assert torch.count_nonzero(after[k][mask]) == 0
                assert torch.equal(after[k][~mask], snapshot[k][~mask])


@pytest.mark.parametrize("cls", (FunctionalFastWeightMemory, FunctionalCausalStateMemory))
def test_single_step_gradients_no_bptt_and_fwad_exactness(cls):
    mem = cls(obs_dim=16, context_dim=8)
    state0 = mem.initial_state(3)

    obs1 = torch.randn(3, 16, requires_grad=True)
    ctx1, state1 = mem(obs1, state0)
    assert not state1.requires_grad

    # Step 2 backward must train key_proj and val_proj on obs2 without backpropagating into obs1.
    obs2 = torch.randn(3, 16, requires_grad=True)
    ctx2, state2 = mem(obs2, state1)
    assert not state2.requires_grad
    loss = ctx2.square().sum()
    loss.backward()

    assert obs1.grad is None
    assert obs2.grad is not None and torch.isfinite(obs2.grad).all()
    assert mem.key_proj.weight.grad is not None and torch.isfinite(mem.key_proj.weight.grad).all()
    assert mem.val_proj.weight.grad is not None and torch.isfinite(mem.val_proj.weight.grad).all()

    # Detach mode blocks gradient flow into context as well.
    mem_det = cls(obs_dim=16, context_dim=8, detach_context=True)
    ctx_det, state_det = mem_det(torch.randn(2, 16, requires_grad=True))
    assert not ctx_det.requires_grad
    assert not state_det.requires_grad

    # Forward-mode AD (used by unified_v20 fwAD) must work cleanly with finite tangents.
    x = torch.randn(2, 16)
    tangent = torch.randn(2, 16)
    _, warm_state = mem(torch.randn(2, 16))
    with fwAD.dual_level():
        dual_x = fwAD.make_dual(x, tangent)
        dual_ctx, next_s = mem(dual_x, warm_state)
        primal, jvp = fwAD.unpack_dual(dual_ctx)
        assert primal.shape == (2, 8)
        assert jvp is not None and torch.isfinite(jvp).all()
        _, state_tangent = fwAD.unpack_dual(next_s)
        assert state_tangent is None


def test_functional_causal_memory_matches_legacy_causal_state_memory_on_8x8():
    torch.manual_seed(0)
    legacy = CausalStateMemory(dim=16, decay=0.90, write_lr=0.35, prev_val_weight=0.25)
    func = FunctionalCausalStateMemory(
        obs_dim=64,
        context_dim=16,
        decay=0.90,
        write_lr=0.35,
        prev_val_weight=0.25,
        detach_context=True,
        eps=1e-12,
    )
    with torch.no_grad():
        func.key_proj.weight.copy_(legacy.key_proj.weight)
        func.val_proj.weight.copy_(legacy.val_proj.weight)

    frames = [
        torch.rand(1, 1, 8, 8),
        torch.rand(1, 1, 8, 8),
        torch.full((1, 1, 8, 8), 0.5),  # low-contrast -> retains salient key
        torch.full((1, 1, 8, 8), 0.5),  # repeated low-contrast -> increments repetition_age
    ]
    frames.append(frames[-1].clone())  # another repetition
    frames.append(torch.rand(1, 1, 8, 8))  # new salient arrival -> resets age

    state = func.initial_state(1, as_dict=True)
    for idx, frame in enumerate(frames):
        ctx_legacy = legacy.write(frame)
        ctx_func, state = func(frame, state)
        assert torch.allclose(ctx_func, ctx_legacy, atol=1e-6), f"mismatch at step {idx}"


def test_minimal_1d_obs_and_validation_guards():
    mem = FunctionalCausalStateMemory(obs_dim=1, context_dim=2, contrast_threshold=0.0)
    obs = torch.tensor([[1.0], [2.0]])
    ctx, state = mem(obs)
    assert ctx.shape == (2, 2)
    assert torch.isfinite(ctx).all()
    assert torch.count_nonzero(ctx[:, :-1]) > 0  # 1-D input not zeroed out by mean-centering

    # Non-2D spatial/sequence obs flattened cleanly.
    mem3d = FunctionalFastWeightMemory(obs_dim=3 * 4 * 5, context_dim=8)
    ctx3d, _ = mem3d(torch.randn(2, 3, 4, 5))
    assert ctx3d.shape == (2, 8)

    with pytest.raises(ValueError, match="obs_dim"):
        FunctionalFastWeightMemory(obs_dim=0, context_dim=4)
    with pytest.raises(ValueError, match="context_dim"):
        FunctionalCausalStateMemory(obs_dim=4, context_dim=1)
    with pytest.raises(ValueError, match="BoolTensor"):
        mem.reset_slots(state, torch.tensor([1, 0]))
    with pytest.raises(ValueError, match="finite"):
        mem(torch.tensor([[float("nan")], [1.0]]))


@pytest.mark.parametrize("cls", (FunctionalFastWeightMemory, FunctionalCausalStateMemory))
@pytest.mark.parametrize("dtype", (torch.float64, torch.bfloat16))
def test_functional_memory_dtypes(cls, dtype):
    mem = cls(obs_dim=12, context_dim=8).to(dtype=dtype)
    state = mem.initial_state(3, dtype=dtype)
    assert state.dtype == dtype
    obs = torch.randn(3, 12, dtype=dtype)
    ctx, next_state = mem(obs, state, episode_reset=torch.tensor([False, True, False]))
    assert ctx.dtype == dtype and next_state.dtype == dtype
    assert torch.isfinite(ctx).all() and torch.isfinite(next_state).all()
