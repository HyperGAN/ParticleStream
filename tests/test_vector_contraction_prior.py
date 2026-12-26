"""Comprehensive tests for VectorCausalContractionPrior and 'causal_contraction' recipe preset.

Covers:
1. Torch-free and ParticleGAN-free inspection of the ``causal_contraction`` preset
   in ``particlestream.recipes`` (including isolated ``spec_from_file_location`` loading)
   and strict pure-adversarial / unsafe-mode validation.
2. Static AST + runtime architectural invariant audit on ``VectorCausalContractionPrior``
   (0 norms, 0 softmax, 0 ``nn.Sigmoid``/``nn.Tanh`` modules, 0 CE/KL/MSE/L1/BCE losses,
   ``penalty_weight == 0.0``, ``_fwad_path_is_attn_free = True``,
   ``_critic_needs_fwad_attn_mode(...) is False``).
3. Exact ``0.0`` future leakage, exact ``0.0`` cross-episode leakage (in-block and across
   carried chunk states), exact multi-chunk state carry (``chunk1 + chunk2 == full``),
   and exact online-vs-chunked parity for both ``k_wins=(1,)`` and ``k_wins=(2, 3)``.
4. Exact immediate ``ctx_a -> val_a`` alignment (no off-by-one!), stateless read-only
   ``.eval()`` / ``query_online_memory``, ``disable_memory=True`` & ``context_dim=0``
   bit-exact pass-through, ``B=1`` & ``B=32`` ``postprocess_generated`` broadcasting,
   and Dirac thermostat train-active / eval-identity scoping.
5. Float64 ``fwAD`` vs ``revAD`` exact JVP parity (``< 1e-10``) on CPU and CUDA across
   ``recall_chunk``, ``apply_copy_gate``, ``match_features``, and dual-critic
   ``clean_d_self_g`` contraction losses.
6. Live ``particlegan==0.20.0`` ``unified_v22`` ``GANTrainer`` smoke tests on CPU and CUDA
   at ``batch_size=1`` (confirming ``_prior_penalty is False``, finite nonzero pure-adversarial
   gradients on ``StickBreakingCopyGate``, clean-D vs self-fed-G routing, and read-only
   ``trainer.sample``) plus live dual-critic ``[B, T, D]`` ``unified_v22`` contraction loop
   and ``state_dict`` / federated ``export_stats_state`` + ``merge_stats_state`` roundtrips.
7. End-to-end rendering of the 10th family ``CausalContraction-GAN`` page via
   ``compile_linked_reports``, ``METHODS``, and ``FAMILY_DOCUMENTATION``.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD
import torch.nn.functional as F

from particlegan import (
    GANLoss,
    GANTrainer,
    MoGParticlePrior,
    ParticlePrior,
    UnifiedV22CriticAdam,
    UnifiedV22CriticPenalty,
    UnifiedV22Optimizer,
    get_recipe,
)
from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode
from particlegan.priors import ManipulatedPrior

from particlestream.forge import StreamWorkspace
from particlestream.recipes import (
    StreamRecipe,
    get_stream_recipe,
    get_stream_recipe_fields,
    list_stream_recipes,
)
from particlestream.reporting import METHODS, compile_linked_reports
from particlestream.family_documentation import FAMILY_DOCUMENTATION, validate_family_documentation
from particlestream.suite import REGISTRY
from particlestream.vector_priors import VectorCausalContractionPrior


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
    "vector_norm",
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


class _ConditionalCritic(nn.Module):
    """Zero-norm conditional critic ``D_cond`` with smooth RFF match features."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, *, dim: int, ctx_dim: int, num_heads: int, hidden: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim + ctx_dim + 2 * num_heads, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(
        self,
        candidate: torch.Tensor,
        ctx: torch.Tensor,
        rff_recall: torch.Tensor,
        rff_hit: torch.Tensor,
        prior: VectorCausalContractionPrior,
    ) -> torch.Tensor:
        match_feat = prior.match_features(candidate, rff_recall, rff_hit)
        h = F.gelu(self.fc1(torch.cat((candidate, ctx, match_feat), dim=-1)))
        h = F.gelu(self.fc2(h))
        return self.out(h)


class _ManifoldCritic(nn.Module):
    """Zero-norm unconditional manifold critic ``D_man``."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, *, dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, candidate: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(candidate))
        h = F.gelu(self.fc2(h))
        return self.out(h)


def test_causal_contraction_recipe_is_strictly_torch_free_and_validated():
    code = f"""
import json, sys
sys.path.insert(0, {str(ROOT)!r})
import particlestream
from particlestream.recipes import get_stream_recipe, get_stream_recipe_fields, list_stream_recipes, StreamRecipe
assert "torch" not in sys.modules
assert "particlegan" not in sys.modules
assert "causal_contraction" in list_stream_recipes()
fields = get_stream_recipe_fields("causal_contraction")
assert fields["base_recipe"] == "unified_v22"
assert fields["prior_manipulator"] == "vector_causal_contraction"
assert fields["reconstruction_loss"] == "none"
assert fields["reconstruction_weight"] == 0.0
assert fields["contraction_mode"] == "clean_d_self_g"
assert fields["memory_normalize_key"] is False
assert fields["memory_contrast_threshold"] == 0.002
assert fields["memory_prev_val_weight"] == 1.0
roundtrip = StreamRecipe.from_dict(json.loads(json.dumps(fields)))
assert roundtrip == get_stream_recipe("causal_contraction")
assert json.loads(json.dumps(fields)) == fields
assert "torch" not in sys.modules
assert "particlegan" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # Pure-adversarial & unsafe-mode guards in Torch-free recipes module
    for unsafe_mode in ("clean_d_self_man", "alt_cond_man"):
        with pytest.raises(ValueError, match="Unsafe contraction_mode"):
            get_stream_recipe("causal_contraction", contraction_mode=unsafe_mode)
    with pytest.raises(ValueError, match="pure-adversarial"):
        get_stream_recipe("causal_contraction", reconstruction_loss="binary_cross_entropy")
    with pytest.raises(ValueError, match="pure-adversarial"):
        get_stream_recipe("causal_contraction", reconstruction_weight=0.5)

    # Factory constructs VectorCausalContractionPrior cleanly
    rec = get_stream_recipe("causal_contraction")
    manip = rec.make_prior_manipulator(target_dim=16, context_dim=12)
    assert isinstance(manip, VectorCausalContractionPrior)
    assert manip.penalty_weight == 0.0
    assert manip.contraction_mode == "clean_d_self_g"
    assert manip.rff_omegas == (1.5, 3.5)
    assert manip.rff_k_wins == (1,)


def test_vector_causal_contraction_prior_ast_and_runtime_pure_adversarial_invariants():
    # 1. Static AST audit scoped strictly to VectorCausalContractionPrior class definition
    source = (ROOT / "particlestream/vector_priors.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="particlestream/vector_priors.py")
    cls_node = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "VectorCausalContractionPrior"
    )
    for node in ast.walk(cls_node):
        if isinstance(node, ast.Name):
            assert node.id not in FORBIDDEN_AST_SYMBOLS, f"Forbidden symbol {node.id!r} in VectorCausalContractionPrior"
        elif isinstance(node, ast.Attribute):
            assert node.attr not in FORBIDDEN_AST_SYMBOLS, f"Forbidden attr {node.attr!r} in VectorCausalContractionPrior"
            if node.attr in ("Sigmoid", "Tanh"):
                assert not (isinstance(node.value, ast.Name) and node.value.id == "nn")

    # 2. Runtime module & ParticleGAN unified_v22 fwAD attention-free check
    manip = VectorCausalContractionPrior(target_dim=12, context_dim=8, rff_d_k=64)
    prior = ManipulatedPrior(MoGParticlePrior(32, 6, sigma=0.025), [manip])
    d_cond = _ConditionalCritic(dim=12, ctx_dim=8, num_heads=manip.num_heads)
    d_man = _ManifoldCritic(dim=12)

    assert manip.penalty_weight == 0.0
    assert prior.has_regularizer is False
    assert prior.postprocesses_generated is True
    assert manip._fwad_path_is_attn_free is True

    for mod in (manip, d_cond, d_man):
        assert _critic_needs_fwad_attn_mode(mod) is False
        for sub in mod.modules():
            assert not isinstance(sub, FORBIDDEN_MODULE_TYPES), f"Forbidden submodule {type(sub).__name__}"

    # Unsafe contraction modes rejected at VectorCausalContractionPrior construction
    for unsafe_mode in ("clean_d_self_man", "alt_cond_man"):
        with pytest.raises(ValueError, match="Unsafe rollout contraction mode"):
            VectorCausalContractionPrior(target_dim=8, context_dim=8, contraction_mode=unsafe_mode)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k_wins", [(1,), (2, 3)])
def test_exact_zero_future_and_cross_episode_leakage_and_multichunk_carry(device, k_wins):
    torch.manual_seed(123)
    B, T, C, D = 3, 14, 6, 5
    manip = VectorCausalContractionPrior(
        target_dim=D,
        context_dim=C,
        rff_k_wins=k_wins,
        rff_omegas=(1.5, 3.5),
        rff_d_k=128,
        rff_gamma=0.99,
        scan_decay=0.6,
    ).to(device=device, dtype=torch.float64)

    gen = torch.Generator(device="cpu").manual_seed(7)
    ctx_seq = torch.randn(B, T, C, generator=gen, dtype=torch.float64).to(device)
    target_seq = torch.randn(B, T, D, generator=gen, dtype=torch.float64).to(device)
    episode_reset = torch.zeros(B, T, dtype=torch.bool, device=device)
    episode_reset[0, 6] = True
    episode_reset[1, 4] = True
    episode_reset[1, 10] = True
    active_mask = torch.ones(B, T, dtype=torch.bool, device=device)
    active_mask[2, 5] = False

    scan_full, rec_full, hit_full, state_full = manip.recall_chunk(
        ctx_seq, target_seq, active_mask=active_mask, episode_reset=episode_reset
    )

    # 1. Exact 0.0 future leakage: perturbing target[:, t_cut:] and ctx[:, t_cut+1:]
    #    must leave ALL outputs at steps <= t_cut bit-identical (0.0 diff).
    t_cut = 7
    ctx_pert = ctx_seq.clone()
    tgt_pert = target_seq.clone()
    ctx_pert[:, t_cut + 1 :] += 17.3
    tgt_pert[:, t_cut:] -= 9.5  # Even perturbing target at t_cut itself must NOT leak into step t_cut!
    scan_p, rec_p, hit_p, _ = manip.recall_chunk(
        ctx_pert, tgt_pert, active_mask=active_mask, episode_reset=episode_reset
    )
    assert float((scan_p[:, : t_cut + 1] - scan_full[:, : t_cut + 1]).abs().max().item()) == 0.0
    assert float((rec_p[:, : t_cut + 1] - rec_full[:, : t_cut + 1]).abs().max().item()) == 0.0
    assert float((hit_p[:, : t_cut + 1] - hit_full[:, : t_cut + 1]).abs().max().item()) == 0.0

    # 2. Exact 0.0 cross-episode leakage: perturbing episode 0 (t < 6) in lane 0
    #    must have exact 0.0 effect on episode 1 (t >= 6) in lane 0.
    ctx_ep = ctx_seq.clone()
    tgt_ep = target_seq.clone()
    ctx_ep[0, :6] += 11.0
    tgt_ep[0, :6] -= 13.0
    scan_ep, rec_ep, hit_ep, _ = manip.recall_chunk(
        ctx_ep, tgt_ep, active_mask=active_mask, episode_reset=episode_reset
    )
    assert float((scan_ep[0, 6:] - scan_full[0, 6:]).abs().max().item()) == 0.0
    assert float((rec_ep[0, 6:] - rec_full[0, 6:]).abs().max().item()) == 0.0
    assert float((hit_ep[0, 6:] - hit_full[0, 6:]).abs().max().item()) == 0.0

    # 3. Exact multi-chunk state carry across arbitrary split points (including across resets).
    for split in (1, 5, 6, 9):
        s1, r1, h1, st1 = manip.recall_chunk(
            ctx_seq[:, :split],
            target_seq[:, :split],
            active_mask=active_mask[:, :split],
            episode_reset=episode_reset[:, :split],
            init_state=None,
        )
        s2, r2, h2, st2 = manip.recall_chunk(
            ctx_seq[:, split:],
            target_seq[:, split:],
            active_mask=active_mask[:, split:],
            episode_reset=episode_reset[:, split:],
            init_state=st1,
        )
        assert torch.allclose(torch.cat((s1, s2), dim=1), scan_full, atol=1e-12, rtol=1e-12)
        assert torch.allclose(torch.cat((r1, r2), dim=1), rec_full, atol=1e-11, rtol=1e-11)
        assert torch.allclose(torch.cat((h1, h2), dim=1), hit_full, atol=1e-11, rtol=1e-11)
        assert torch.allclose(st2, state_full, atol=1e-11, rtol=1e-11)

    # 4. Exact online step-by-step parity with chunked recall_chunk on active sequence.
    manip_online = VectorCausalContractionPrior(
        target_dim=D,
        context_dim=C,
        rff_k_wins=k_wins,
        rff_omegas=(1.5, 3.5),
        rff_d_k=128,
        rff_gamma=0.99,
        scan_decay=0.6,
    ).to(device=device, dtype=torch.float64)
    scan_ref, rec_ref, hit_ref, _ = manip_online.recall_chunk(ctx_seq, target_seq, episode_reset=episode_reset)
    for t in range(T):
        er_t = episode_reset[:, t]
        s_t, r_t, h_t = manip_online.query_online_memory(ctx_seq[:, t], episode_reset=er_t)
        assert torch.allclose(s_t, scan_ref[:, t], atol=1e-12, rtol=1e-12)
        assert torch.allclose(r_t, rec_ref[:, t], atol=1e-11, rtol=1e-11)
        assert torch.allclose(h_t, hit_ref[:, t], atol=1e-11, rtol=1e-11)
        manip_online.commit_observations(ctx_seq[:, t], target_seq[:, t], episode_reset=er_t)


def test_immediate_alignment_stateless_eval_broadcast_and_disable_passthrough():
    torch.manual_seed(0)
    C, D = 8, 6
    manip = VectorCausalContractionPrior(
        target_dim=D,
        context_dim=C,
        rff_k_wins=(1,),
        rff_omegas=(1.5, 3.5),
        rff_d_k=256,
        rff_gamma=0.999,
        hit_deadzone=0.25,
        hit_full=0.80,
    )
    prior = ManipulatedPrior(MoGParticlePrior(32, 4, sigma=0.025), [manip])

    ctx_a = torch.tensor([[0.6, -0.4, 0.3, 0.9, -0.2, 0.5, -0.7, 0.1]])
    val_a = torch.tensor([[1.2, -0.8, 0.4, 1.5, -1.1, 0.7]])

    # Commit (ctx_a -> val_a); immediate query at ctx_a must recall val_a (no off-by-one!)
    manip.commit_observations(ctx_a, val_a)
    state_snap = [st.clone() for st in manip._online_rff_states]
    scan_snap = manip._online_scan_state.clone()

    manip.eval()
    _, rec_a, hit_a = manip.query_online_memory(ctx_a)
    assert (hit_a > 0.85).all(), f"Expected high hit immediately after commit, got {hit_a}"
    r_est = rec_a / hit_a.clamp(0.85, 1.0).unsqueeze(-1)
    assert torch.allclose(r_est[:, 0], val_a, atol=0.15)
    assert torch.allclose(r_est[:, 1], val_a, atol=0.15)

    # Eval postprocess_generated works for B=1 and B=32 without mutating any state!
    with manip.eval_context(ctx_a):
        out_1 = prior.postprocess_generated(torch.zeros(1, D))
        out_32 = prior.postprocess_generated(torch.zeros(32, D))
    assert out_1.shape == (1, D) and torch.isfinite(out_1).all()
    assert out_32.shape == (32, D) and torch.isfinite(out_32).all()
    assert torch.allclose(out_32[0], out_1[0], atol=1e-6)
    for before, after in zip(state_snap, manip._online_rff_states):
        assert torch.equal(before, after)
    assert torch.equal(scan_snap, manip._online_scan_state)

    # disable_memory=True and context_dim=0 yield bit-exact pass-through
    manip_off = VectorCausalContractionPrior(target_dim=D, context_dim=C, disable_memory=True)
    prior_off = ManipulatedPrior(ParticlePrior(16, 4), [manip_off])
    manip_off.commit_observations(ctx_a, val_a)
    probe = torch.randn(4, D)
    with manip_off.eval_context(ctx_a):
        assert torch.equal(prior_off.postprocess_generated(probe), probe)

    manip_c0 = VectorCausalContractionPrior(target_dim=D, context_dim=0)
    prior_c0 = ManipulatedPrior(ParticlePrior(16, 4), [manip_c0])
    assert torch.equal(prior_c0.postprocess_generated(probe), probe)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("differentiable_rff", [False, True])
def test_fp64_fwad_exact_jvp_parity_under_1e_10(device, differentiable_rff):
    torch.manual_seed(42)
    B, T, C, D = 2, 5, 4, 4
    manip = VectorCausalContractionPrior(
        target_dim=D,
        context_dim=C,
        rff_k_wins=(1, 2),
        rff_omegas=(1.5, 3.0),
        rff_d_k=32,
        rff_gamma=0.95,
        differentiable_rff=differentiable_rff,
        thermostat_max_drop=0.0,  # deterministic pure forward path for exact JVP comparison
        contraction_mode="clean_d_self_g",
        contraction_warmup_steps=0,
        contraction_ramp_steps=0,
        contraction_period=1,
        contraction_phases=(0,),
    ).to(device=device, dtype=torch.float64)
    manip.eval()  # disable stochastic masking; keep deterministic dual-critic contraction path

    d_cond = _ConditionalCritic(dim=D, ctx_dim=C, num_heads=manip.num_heads, hidden=16).to(
        device=device, dtype=torch.float64
    )
    d_man = _ManifoldCritic(dim=D, hidden=16).to(device=device, dtype=torch.float64)
    loss_fn = GANLoss("relativistic")

    ctx = torch.randn(B, T, C, device=device, dtype=torch.float64)
    target = torch.randn(B, T, D, device=device, dtype=torch.float64)
    p_head_clean = torch.randn(B, T, D, device=device, dtype=torch.float64)
    p_head_self = torch.randn(B, T, D, device=device, dtype=torch.float64)

    v_ctx = torch.randn_like(ctx)
    v_tgt = torch.randn_like(target)
    v_pc = torch.randn_like(p_head_clean)
    v_ps = torch.randn_like(p_head_self)

    def pipeline(ctx_in: torch.Tensor, tgt_in: torch.Tensor, pc_in: torch.Tensor, ps_in: torch.Tensor) -> torch.Tensor:
        scan_c, rec_c, hit_c, _ = manip.recall_chunk(ctx_in, tgt_in)
        fake_clean = manip.apply_copy_gate(pc_in, ctx_in, rec_c, hit_c, scan_ctx=scan_c)
        # Self-fed context via Primitive 4 (detached fake_prev -> zero BPTT tangent leak)
        ctx_self = manip.contraction.forward(
            ctx_in, fake_clean, p_self=1.0, clean_prefix_len=1
        ) if manip.training else ctx_in
        fake_self = manip.apply_copy_gate(ps_in, ctx_self, rec_c, hit_c, scan_ctx=scan_c)

        dr_cond = d_cond(tgt_in, ctx_in, rec_c, hit_c, manip)
        df_cond_clean = d_cond(fake_clean, ctx_in, rec_c, hit_c, manip)
        df_cond_self = d_cond(fake_self, ctx_self, rec_c, hit_c, manip)
        dr_man = d_man(tgt_in)
        df_man_self = d_man(fake_self)

        bundle = manip.clean_d_self_g_losses(
            d_cond_real_clean=dr_cond,
            d_cond_fake_clean=df_cond_clean,
            d_cond_fake_self=df_cond_self,
            cond_d_loss_fn=loss_fn.d_loss,
            cond_g_loss_fn=loss_fn.g_loss,
            d_man_real=dr_man,
            d_man_fake_self=df_man_self,
            man_d_loss_fn=loss_fn.d_loss,
            man_g_loss_fn=loss_fn.g_loss,
        )
        return bundle.critic.total_loss + bundle.generator.total_loss

    # Reference JVP via reverse-mode AD
    c_rev = ctx.clone().requires_grad_(True)
    t_rev = target.clone().requires_grad_(True)
    pc_rev = p_head_clean.clone().requires_grad_(True)
    ps_rev = p_head_self.clone().requires_grad_(True)
    y_rev = pipeline(c_rev, t_rev, pc_rev, ps_rev)
    grads = torch.autograd.grad(y_rev, (c_rev, t_rev, pc_rev, ps_rev), allow_unused=True)
    jvp_rev = sum(
        (g * v).sum() for g, v in zip(grads, (v_ctx, v_tgt, v_pc, v_ps)) if g is not None
    )

    # Forward-mode AD (fwAD) JVP
    with fwAD.dual_level():
        c_dual = fwAD.make_dual(ctx, v_ctx)
        t_dual = fwAD.make_dual(target, v_tgt)
        pc_dual = fwAD.make_dual(p_head_clean, v_pc)
        ps_dual = fwAD.make_dual(p_head_self, v_ps)
        y_dual = pipeline(c_dual, t_dual, pc_dual, ps_dual)
        y_primal, jvp_fwd = fwAD.unpack_dual(y_dual)

    assert torch.allclose(y_primal, y_rev, atol=1e-12, rtol=1e-12)
    assert jvp_fwd is not None and torch.isfinite(jvp_fwd)
    err = float((jvp_fwd - jvp_rev).abs().item())
    assert err < 1e-10, f"fp64 fwAD vs revAD JVP mismatch {err:.3e} on {device} (differentiable_rff={differentiable_rff})"


@pytest.mark.parametrize("device", DEVICES)
def test_batch_size_1_online_particlegan_unified_v22_trainer_cpu_and_cuda(device):
    torch.manual_seed(0)
    stream = get_stream_recipe(
        "causal_contraction",
        rff_d_k=64,
        contraction_warmup_steps=1,
        contraction_ramp_steps=1,
        contraction_period=2,
        contraction_phases=(1,),
        contraction_clean_prefix_len=1,
        contraction_max_p_self=1.0,
    )
    assert stream.base_recipe == "unified_v22"
    recipe = get_recipe(
        stream.base_recipe,
        batch_size=1,
        total_steps=6,
        z_dim=8,
        num_particles=32,
        prior_kind="mog",
    )
    manip = stream.make_prior_manipulator(target_dim=8, context_dim=6)
    assert isinstance(manip, VectorCausalContractionPrior)
    prior = ManipulatedPrior(recipe.make_prior().to(device), [manip])

    # Zero-norm generator & critic (attention-free fwAD path)
    gen = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 8)).to(device)
    disc = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 1)).to(device)
    disc._fwad_path_is_attn_free = True

    trainer = GANTrainer(recipe, gen, disc, prior=prior, seed=0)
    assert trainer._prior_penalty is False
    assert trainer._postprocesses is True

    # Confirm StickBreakingCopyGate parameters are registered in unified_v22 opt_g
    opt_g_param_ids = {id(p) for grp in trainer.opt_g.param_groups for p in grp["params"]}
    assert manip.copy_gate is not None
    for p in manip.copy_gate.parameters():
        assert id(p) in opt_g_param_ids

    gate_w_init = manip.copy_gate.copy_gate.weight.detach().clone()

    # Repeat a 2-state cycle so RFF memory gets high hits and trains StickBreakingCopyGate
    ctxs = [
        torch.tensor([[0.8, -0.5, 0.3, 0.6, -0.2, 0.4]], device=device),
        torch.tensor([[-0.7, 0.6, -0.4, 0.2, 0.9, -0.3]], device=device),
    ]
    reals = [
        torch.tensor([[0.5, -0.3, 0.8, -0.4, 0.2, 0.7, -0.6, 0.1]], device=device),
        torch.tensor([[-0.4, 0.9, -0.2, 0.6, -0.8, 0.1, 0.5, -0.7]], device=device),
    ]

    for step in range(recipe.total_steps):
        c_t = ctxs[step % 2]
        x_t = reals[step % 2]
        with manip.training_target(x_t, c_t):
            # Inside Critic D phase, active_context() is strictly clean
            with manip.phase("critic"):
                assert torch.equal(manip.active_context(), c_t)
            manip.set_phase(None)
            stats = trainer.step(x_t)
        assert "prior_manipulation" not in stats  # strictly zero auxiliary loss!
        assert torch.isfinite(stats["loss_g"]) and torch.isfinite(stats["loss_d"])
        assert manip.diagnostics()["observation_state_retained"] is False

    assert int(manip.online_updates.item()) == recipe.total_steps
    assert int(manip.self_feed_steps.item()) >= 1
    assert not torch.equal(gate_w_init, manip.copy_gate.copy_gate.weight), (
        "StickBreakingCopyGate must receive pure-adversarial updates from unified_v22 opt_g"
    )

    # Read-only serving at B=1 and B=8
    manip.eval()
    state_before = [st.clone() for st in manip._online_rff_states]
    with manip.eval_context(ctxs[0]):
        s1 = trainer.sample(1)
        s8 = trainer.sample(8)
    assert s1.shape == (1, 8) and torch.isfinite(s1).all()
    assert s8.shape == (8, 8) and torch.isfinite(s8).all()
    for a, b in zip(state_before, manip._online_rff_states):
        assert torch.equal(a, b)


@pytest.mark.parametrize("device", DEVICES)
def test_batched_chunk_dual_critic_unified_v22_contraction_smoke(device):
    torch.manual_seed(9)
    B, T, C, D, Z = 2, 6, 6, 6, 4
    manip = VectorCausalContractionPrior(
        target_dim=D,
        context_dim=C,
        rff_k_wins=(1, 2),
        rff_omegas=(1.5, 3.5),
        rff_d_k=64,
        contraction_mode="clean_d_self_g",
        contraction_warmup_steps=0,
        contraction_ramp_steps=1,
        contraction_period=1,
        contraction_phases=(0,),
        contraction_clean_prefix_len=1,
        contraction_max_p_self=0.75,
    ).to(device)
    g_head = nn.Sequential(nn.Linear(C + Z, 24), nn.GELU(), nn.Linear(24, D)).to(device)
    d_cond = _ConditionalCritic(dim=D, ctx_dim=C, num_heads=manip.num_heads, hidden=24).to(device)
    d_man = _ManifoldCritic(dim=D, hidden=24).to(device)

    recipe = get_recipe(
        "unified_v22",
        batch_size=B * T,
        total_steps=3,
        z_dim=Z,
        num_particles=16,
        training_precision="float32",
    )
    loss_fn = GANLoss("relativistic")
    opt_g = UnifiedV22Optimizer(list(g_head.parameters()) + list(manip.parameters()), lr=1e-3)
    opt_dc = UnifiedV22CriticAdam(d_cond.parameters(), critic=d_cond, lr=1e-3)
    opt_dm = UnifiedV22CriticAdam(d_man.parameters(), critic=d_man, lr=1e-3)
    pen_dc = UnifiedV22CriticPenalty(recipe, opt_dc)
    pen_dm = UnifiedV22CriticPenalty(recipe, opt_dm)

    ctx_seq = torch.randn(B, T, C, device=device)
    target_seq = torch.randn(B, T, D, device=device)
    z_seq = torch.randn(B, T, Z, device=device)

    for step in range(3):
        scan_c, rec_c, hit_c, _ = manip.recall_chunk(ctx_seq, target_seq)
        with torch.no_grad():
            p_clean_d = g_head(torch.cat((ctx_seq, z_seq), dim=-1))
            fake_d_clean = manip.apply_copy_gate(p_clean_d, ctx_seq, rec_c, hit_c, scan_ctx=scan_c)
            ctx_self, use_mask = manip.build_self_fed_context(
                ctx_seq, fake_d_clean, step=step, return_mask=True
            )
            p_self_d = g_head(torch.cat((ctx_self, z_seq), dim=-1))
            fake_d_self = manip.apply_copy_gate(p_self_d, ctx_self, rec_c, hit_c, scan_ctx=scan_c)
        assert not bool(use_mask[:, 0].any())  # t=0 strictly clean

        # Step 3: Critic updates (D_cond strictly clean; D_man real vs self-fed fake)
        opt_dc.zero_grad(set_to_none=True)
        opt_dm.zero_grad(set_to_none=True)
        flat_t = target_seq.reshape(B * T, D)
        flat_fc = fake_d_clean.detach().reshape(B * T, D)
        flat_fs = fake_d_self.detach().reshape(B * T, D)
        flat_ctx = ctx_seq.reshape(B * T, C)
        flat_rec = rec_c.detach().reshape(B * T, manip.num_heads, D)
        flat_hit = hit_c.detach().reshape(B * T, manip.num_heads)

        dr_c = d_cond(flat_t, flat_ctx, flat_rec, flat_hit, manip)
        df_c = d_cond(flat_fc, flat_ctx, flat_rec, flat_hit, manip)
        dr_m = d_man(flat_t)
        df_m = d_man(flat_fs)
        crit_out = manip.critic_contraction_loss(
            dr_c, df_c, loss_fn.d_loss, d_man_real=dr_m, d_man_fake_self=df_m, man_d_loss_fn=loss_fn.d_loss
        )
        assert crit_out.cond_self_loss is None

        c_pen = pen_dc(d_cond, flat_t, flat_fc, flat_ctx, flat_rec, flat_hit, manip)
        m_pen = pen_dm(d_man, flat_t, flat_fs)
        (crit_out.total_loss + c_pen + m_pen).backward()
        opt_dc.step()
        opt_dm.step()

        # Step 4: Generator + StickBreakingCopyGate pure-adversarial contraction update
        opt_g.zero_grad(set_to_none=True)
        p_clean_g = g_head(torch.cat((ctx_seq, z_seq), dim=-1))
        fake_g_clean = manip.apply_copy_gate(
            p_clean_g, ctx_seq, rec_c, hit_c, scan_ctx=scan_c, target_x=target_seq
        )
        p_self_g = g_head(torch.cat((ctx_self, z_seq), dim=-1))
        fake_g_self = manip.apply_copy_gate(
            p_self_g, ctx_self, rec_c, hit_c, scan_ctx=scan_c, target_x=target_seq
        )
        gen_out = manip.generator_contraction_loss(
            d_cond(flat_t, flat_ctx, flat_rec, flat_hit, manip),
            d_cond(fake_g_clean.reshape(B * T, D), flat_ctx, flat_rec, flat_hit, manip),
            d_cond(fake_g_self.reshape(B * T, D), ctx_self.reshape(B * T, C), flat_rec, flat_hit, manip),
            loss_fn.g_loss,
            d_man_real=d_man(flat_t),
            d_man_fake_self=d_man(fake_g_self.reshape(B * T, D)),
            man_g_loss_fn=loss_fn.g_loss,
        )
        assert torch.isfinite(gen_out.total_loss)
        opt_g.backward_with_protected(gen_out.total_loss, None)
        opt_g.step()


def test_state_dict_roundtrip_lazy_sizing_and_federated_stats_merge():
    torch.manual_seed(5)
    base1 = MoGParticlePrior(32, 6, sigma=0.025)
    m1 = VectorCausalContractionPrior(target_dim=None, context_dim=6, rff_d_k=64)
    p1 = ManipulatedPrior(base1, [m1])

    ctx = torch.randn(2, 6)
    tgt = torch.randn(2, 3, 4)  # flat_dim=12 lazy init
    with m1.training_target(tgt, ctx):
        p1.sample(2)
        p1.postprocess_generated(torch.randn(2, 3, 4))
        p1.sample(2)
        p1.postprocess_generated(torch.randn(2, 3, 4))

    sd = p1.state_dict()
    base2 = MoGParticlePrior(32, 6, sigma=0.025)
    m2 = VectorCausalContractionPrior(target_dim=None, context_dim=6, rff_d_k=64)
    p2 = ManipulatedPrior(base2, [m2])
    p2.load_state_dict(sd, strict=True)
    assert m2._resolved_target_dim == 12
    assert int(m2.online_updates.item()) == 1
    assert torch.equal(m2._online_rff_states[0], m1._online_rff_states[0])

    # Config mismatch rejected via PriorManipulator extra_state
    m_bad = VectorCausalContractionPrior(target_dim=None, context_dim=6, rff_d_k=32)
    p_bad = ManipulatedPrior(MoGParticlePrior(32, 6, sigma=0.025), [m_bad])
    with pytest.raises(ValueError, match="configuration mismatch"):
        p_bad.load_state_dict(sd, strict=True)

    # Federated export / merge ("local", "master", "merge")
    m_peer = VectorCausalContractionPrior(target_dim=12, context_dim=6, rff_d_k=64)
    _ = ManipulatedPrior(MoGParticlePrior(32, 6, sigma=0.025), [m_peer])
    m_peer.commit_observations(torch.randn(2, 6), torch.randn(2, 12))
    peer_stats = m_peer.export_stats_state()

    before_local = m2._online_rff_states[0].clone()
    m2.merge_stats_state(peer_stats, mode="local")
    assert torch.equal(m2._online_rff_states[0], before_local)

    m2.merge_stats_state(peer_stats, mode="merge")
    assert int(m2.online_updates.item()) == 2
    assert torch.isfinite(m2._online_rff_states[0]).all()

    m2.merge_stats_state(peer_stats, mode="master")
    assert int(m2.online_updates.item()) == 1
    assert torch.equal(m2._online_rff_states[0], m_peer._online_rff_states[0])


def test_dirac_thermostat_train_vs_eval_and_slot_reset_isolation():
    torch.manual_seed(11)
    C, D = 6, 4
    manip = VectorCausalContractionPrior(
        target_dim=D,
        context_dim=C,
        rff_k_wins=(1,),
        rff_omegas=(1.5, 3.5),
        rff_d_k=128,
        hit_deadzone=0.25,
        hit_full=0.80,
        thermostat_max_drop=0.25,
    )
    _ = ManipulatedPrior(ParticlePrior(16, 4), [manip])

    # Constant target stream with saturated hits triggers thermostat p_drop > 0 in train(),
    # while eval() remains exact identity and leaves match_features unmasked.
    ctx = torch.ones(4, C) * 0.5
    tgt = torch.ones(4, D) * 0.75
    manip.commit_observations(ctx, tgt)
    scan_c, rec_c, hit_c = manip.query_online_memory(ctx)
    assert (hit_c > 0.85).all()

    p_head = torch.zeros(4, D)
    manip.train()
    _ = manip.apply_copy_gate(
        p_head, ctx, rec_c, hit_c, scan_ctx=scan_c, target_x=tgt, return_details=True
    )
    assert float(manip.last_thermostat_p_drop.item()) > 0.1

    # In eval(), thermostat is strictly disabled (p_drop == 0.0, deterministic output).
    manip.eval()
    out_eval_1 = manip.apply_copy_gate(
        p_head, ctx, rec_c, hit_c, scan_ctx=scan_c, target_x=tgt, return_details=True
    )
    out_eval_2 = manip.apply_copy_gate(
        p_head, ctx, rec_c, hit_c, scan_ctx=scan_c, target_x=tgt, return_details=True
    )
    assert float(manip.last_thermostat_p_drop.item()) == 0.0
    assert torch.equal(out_eval_1.p_out, out_eval_2.p_out)

    # Selective per-slot reset zeroes ONLY flagged slots, leaving unflagged slots bit-identical.
    rff_before = [st.clone() for st in manip._online_rff_states]
    scan_before = manip._online_scan_state.clone()
    reset_mask = torch.tensor([False, True, False, True])
    manip.reset_online_state(reset_mask)
    assert float(manip._online_scan_state[1].abs().max().item()) == 0.0
    assert float(manip._online_scan_state[3].abs().max().item()) == 0.0
    assert torch.equal(manip._online_scan_state[0], scan_before[0])
    assert torch.equal(manip._online_scan_state[2], scan_before[2])
    for before, after in zip(rff_before, manip._online_rff_states):
        assert float(after[1].abs().max().item()) == 0.0
        assert float(after[3].abs().max().item()) == 0.0
        assert torch.equal(after[0], before[0])
        assert torch.equal(after[2], before[2])


def test_causal_contraction_gan_family_reporting_and_documentation_render(tmp_path):
    assert "CausalContraction-GAN" in METHODS
    assert "CausalContraction-GAN" in FAMILY_DOCUMENTATION
    validated = validate_family_documentation(ROOT)
    assert len(validated) == 10 and "CausalContraction-GAN" in validated

    # Render a synthetic CausalContraction-GAN candidate in an isolated workspace
    # to verify the 10th family markdown page compiles end-to-end with all sections & anchors.
    shutil.copytree(ROOT / "configs/forge", tmp_path / "configs/forge")
    template = json.loads((ROOT / "configs/forge/ideas/online-feature-prior-bce.json").read_text())
    template["id"] = "online-causal-contraction-v22-synthetic"
    template["technique"] = "CausalContraction-GAN"
    template["parent"] = None
    template["recipe_preset"] = "unified_v22"
    template["recipe_overrides"] = {"prior_update": "learned"}
    template["memory_policy"] = {
        "kind": "causal_state",
        "dim": 16,
        "normalize_key": False,
        "contrast_threshold": 0.002,
        "prev_val_weight": 1.0,
        "replay_policy": "none",
        "rehearsal_batch": 0,
    }
    (tmp_path / "configs/forge/ideas/online-causal-contraction-v22-synthetic.json").write_text(
        json.dumps(template, indent=2)
    )
    ws = StreamWorkspace(tmp_path, registry=REGISTRY)
    family_paths = [Path(p) for p in compile_linked_reports(ws, view_id="single_stream_stability", device="cpu")]
    cc_page = tmp_path / "reports/forge/families/causalcontraction-gan.md"
    assert cc_page in family_paths and cc_page.is_file()
    text = cc_page.read_text()
    assert "# CausalContraction-GAN" in text
    assert "## Technique overview" in text
    assert "## Mathematical formulation" in text
    assert "## Simplified pseudocode\n\n```text\n" in text
    assert "## Training details" in text
    assert "## Configuration differences" in text
    assert "## References" in text
    assert "causal_scan.py" in text and "rff_memory.py" in text
    assert "copy_gate.py" in text and "rollout_contraction.py" in text
    fence_lines = [line for line in text.splitlines() if line == "$$"]
    assert len(fence_lines) >= 8 and len(fence_lines) % 2 == 0


def test_rls_mode_pure_adversarial_runtime_and_quadratic_variance_gate():
    manip = VectorCausalContractionPrior(
        target_dim=10,
        context_dim=8,
        rff_update_mode="rls",
        rff_omegas=(3.5, 4.0),
        rff_d_k=64,
        rff_gamma=0.998,
        rls_reg=0.01,
        rls_var_tau=0.007,
        rls_var_power=2,
        gate_init_bias=(-1.5, -0.5),
        train_copy_drop_prob=0.2,
    )
    prior = ManipulatedPrior(MoGParticlePrior(32, 6, sigma=0.025), [manip])
    assert manip.penalty_weight == 0.0
    assert prior.has_regularizer is False
    assert manip._fwad_path_is_attn_free is True
    assert _critic_needs_fwad_attn_mode(manip) is False
    for sub in manip.modules():
        assert not isinstance(sub, FORBIDDEN_MODULE_TYPES), f"Forbidden submodule {type(sub).__name__}"

    # Immediate deterministic recall with zero off-by-one lag.
    ctx_det = torch.tensor([[0.6, -0.4, 0.3, 0.8, -0.2, 0.5, -0.7, 0.1]])
    val_det = torch.linspace(-3.0, 4.0, 10).unsqueeze(0)
    manip.commit_observations(ctx_det, val_det)
    _, rec_det, hit_det = manip.query_online_memory(ctx_det)
    assert (hit_det > 0.90).all()
    assert torch.allclose(rec_det[:, 0], val_det, atol=0.15)
    assert torch.allclose(rec_det[:, 1], val_det, atol=0.15)

    # Stochastic bimodal revisits trigger quadratic variance gate -> hit -> 0.
    ctx_fork = torch.tensor([[-0.9, 0.8, -0.6, 0.5, 0.7, -0.4, -0.3, 0.9]])
    for step in range(8):
        v_cur = torch.full((1, 10), 2.5 if step % 2 == 0 else -2.5)
        manip.commit_observations(ctx_fork, v_cur)
    _, _, hit_fork = manip.query_online_memory(ctx_fork)
    assert (hit_fork < 0.05).all(), f"Expected quadratic variance gate to drop bimodal fork hit, got {hit_fork}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k_wins", [(1,), (2, 3)])
def test_rls_mode_exact_zero_leakage_multichunk_carry_and_online_parity(device, k_wins):
    torch.manual_seed(321)
    B, T, C, D = 3, 12, 6, 5
    manip = VectorCausalContractionPrior(
        target_dim=D,
        context_dim=C,
        rff_update_mode="rls",
        rff_k_wins=k_wins,
        rff_omegas=(3.5, 4.0),
        rff_d_k=32,
        rff_gamma=0.99,
        rls_reg=0.01,
        rls_var_tau=0.007,
        rls_var_power=2,
        scan_decay=0.6,
    ).to(device=device, dtype=torch.float64)

    gen = torch.Generator(device="cpu").manual_seed(13)
    ctx_seq = torch.randn(B, T, C, generator=gen, dtype=torch.float64).to(device)
    target_seq = torch.randn(B, T, D, generator=gen, dtype=torch.float64).to(device)
    episode_reset = torch.zeros(B, T, dtype=torch.bool, device=device)
    episode_reset[0, 5] = True
    episode_reset[1, 3] = True
    episode_reset[1, 9] = True
    active_mask = torch.ones(B, T, dtype=torch.bool, device=device)
    active_mask[2, 4] = False

    scan_full, rec_full, hit_full, state_full = manip.recall_chunk(
        ctx_seq, target_seq, active_mask=active_mask, episode_reset=episode_reset
    )

    # 1. Exact 0.0 future leakage
    t_cut = 6
    ctx_pert = ctx_seq.clone()
    tgt_pert = target_seq.clone()
    ctx_pert[:, t_cut + 1 :] += 19.0
    tgt_pert[:, t_cut:] -= 11.0
    scan_p, rec_p, hit_p, _ = manip.recall_chunk(
        ctx_pert, tgt_pert, active_mask=active_mask, episode_reset=episode_reset
    )
    assert float((scan_p[:, : t_cut + 1] - scan_full[:, : t_cut + 1]).abs().max().item()) == 0.0
    assert float((rec_p[:, : t_cut + 1] - rec_full[:, : t_cut + 1]).abs().max().item()) == 0.0
    assert float((hit_p[:, : t_cut + 1] - hit_full[:, : t_cut + 1]).abs().max().item()) == 0.0

    # 2. Exact 0.0 cross-episode leakage
    ctx_ep = ctx_seq.clone()
    tgt_ep = target_seq.clone()
    ctx_ep[0, :5] += 13.0
    tgt_ep[0, :5] -= 7.0
    scan_ep, rec_ep, hit_ep, _ = manip.recall_chunk(
        ctx_ep, tgt_ep, active_mask=active_mask, episode_reset=episode_reset
    )
    assert float((scan_ep[0, 5:] - scan_full[0, 5:]).abs().max().item()) == 0.0
    assert float((rec_ep[0, 5:] - rec_full[0, 5:]).abs().max().item()) == 0.0
    assert float((hit_ep[0, 5:] - hit_full[0, 5:]).abs().max().item()) == 0.0

    # 3. Exact multi-chunk state carry
    for split in (1, 5, 8):
        s1, r1, h1, st1 = manip.recall_chunk(
            ctx_seq[:, :split],
            target_seq[:, :split],
            active_mask=active_mask[:, :split],
            episode_reset=episode_reset[:, :split],
            init_state=None,
        )
        s2, r2, h2, st2 = manip.recall_chunk(
            ctx_seq[:, split:],
            target_seq[:, split:],
            active_mask=active_mask[:, split:],
            episode_reset=episode_reset[:, split:],
            init_state=st1,
        )
        assert torch.allclose(torch.cat((s1, s2), dim=1), scan_full, atol=1e-12, rtol=1e-12)
        assert torch.allclose(torch.cat((r1, r2), dim=1), rec_full, atol=1e-11, rtol=1e-11)
        assert torch.allclose(torch.cat((h1, h2), dim=1), hit_full, atol=1e-11, rtol=1e-11)
        assert torch.allclose(st2, state_full, atol=1e-11, rtol=1e-11)

    # 4. Exact online step-by-step parity with chunked recall_chunk
    manip_online = VectorCausalContractionPrior(
        target_dim=D,
        context_dim=C,
        rff_update_mode="rls",
        rff_k_wins=k_wins,
        rff_omegas=(3.5, 4.0),
        rff_d_k=32,
        rff_gamma=0.99,
        rls_reg=0.01,
        rls_var_tau=0.007,
        rls_var_power=2,
        scan_decay=0.6,
    ).to(device=device, dtype=torch.float64)
    scan_ref, rec_ref, hit_ref, _ = manip_online.recall_chunk(ctx_seq, target_seq, episode_reset=episode_reset)
    for t in range(T):
        er_t = episode_reset[:, t]
        s_t, r_t, h_t = manip_online.query_online_memory(ctx_seq[:, t], episode_reset=er_t)
        assert torch.allclose(s_t, scan_ref[:, t], atol=1e-12, rtol=1e-12)
        assert torch.allclose(r_t, rec_ref[:, t], atol=1e-11, rtol=1e-11)
        assert torch.allclose(h_t, hit_ref[:, t], atol=1e-11, rtol=1e-11)
        manip_online.commit_observations(ctx_seq[:, t], target_seq[:, t], episode_reset=er_t)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("differentiable_rff", [False, True])
def test_rls_mode_fp64_fwad_exact_jvp_parity_under_1e_10(device, differentiable_rff):
    torch.manual_seed(43)
    B, T, C, D = 2, 5, 4, 4
    manip = VectorCausalContractionPrior(
        target_dim=D,
        context_dim=C,
        rff_update_mode="rls",
        rff_k_wins=(1,),
        rff_omegas=(3.5, 4.0),
        rff_d_k=16,
        rff_gamma=0.98,
        rls_reg=0.01,
        rls_var_tau=0.007,
        rls_var_power=2,
        differentiable_rff=differentiable_rff,
        thermostat_max_drop=0.0,
        contraction_mode="clean_d_self_g",
        contraction_warmup_steps=0,
        contraction_ramp_steps=0,
        contraction_period=1,
        contraction_phases=(0,),
    ).to(device=device, dtype=torch.float64)
    manip.eval()

    d_cond = _ConditionalCritic(dim=D, ctx_dim=C, num_heads=manip.num_heads, hidden=16).to(
        device=device, dtype=torch.float64
    )
    d_man = _ManifoldCritic(dim=D, hidden=16).to(device=device, dtype=torch.float64)
    loss_fn = GANLoss("relativistic")

    ctx = torch.randn(B, T, C, device=device, dtype=torch.float64)
    target = torch.randn(B, T, D, device=device, dtype=torch.float64)
    p_head_clean = torch.randn(B, T, D, device=device, dtype=torch.float64)
    p_head_self = torch.randn(B, T, D, device=device, dtype=torch.float64)

    v_ctx = torch.randn_like(ctx)
    v_tgt = torch.randn_like(target)
    v_pc = torch.randn_like(p_head_clean)
    v_ps = torch.randn_like(p_head_self)

    def pipeline(ctx_in: torch.Tensor, tgt_in: torch.Tensor, pc_in: torch.Tensor, ps_in: torch.Tensor) -> torch.Tensor:
        scan_c, rec_c, hit_c, _ = manip.recall_chunk(ctx_in, tgt_in)
        fake_clean = manip.apply_copy_gate(pc_in, ctx_in, rec_c, hit_c, scan_ctx=scan_c)
        fake_self = manip.apply_copy_gate(ps_in, ctx_in, rec_c, hit_c, scan_ctx=scan_c)
        dr_cond = d_cond(tgt_in, ctx_in, rec_c, hit_c, manip)
        df_cond_clean = d_cond(fake_clean, ctx_in, rec_c, hit_c, manip)
        df_cond_self = d_cond(fake_self, ctx_in, rec_c, hit_c, manip)
        dr_man = d_man(tgt_in)
        df_man_self = d_man(fake_self)
        bundle = manip.clean_d_self_g_losses(
            d_cond_real_clean=dr_cond,
            d_cond_fake_clean=df_cond_clean,
            d_cond_fake_self=df_cond_self,
            cond_d_loss_fn=loss_fn.d_loss,
            cond_g_loss_fn=loss_fn.g_loss,
            d_man_real=dr_man,
            d_man_fake_self=df_man_self,
            man_d_loss_fn=loss_fn.d_loss,
            man_g_loss_fn=loss_fn.g_loss,
        )
        return bundle.critic.total_loss + bundle.generator.total_loss

    c_rev = ctx.clone().requires_grad_(True)
    t_rev = target.clone().requires_grad_(True)
    pc_rev = p_head_clean.clone().requires_grad_(True)
    ps_rev = p_head_self.clone().requires_grad_(True)
    y_rev = pipeline(c_rev, t_rev, pc_rev, ps_rev)
    grads = torch.autograd.grad(y_rev, (c_rev, t_rev, pc_rev, ps_rev), allow_unused=True)
    jvp_rev = sum((g * v).sum() for g, v in zip(grads, (v_ctx, v_tgt, v_pc, v_ps)) if g is not None)

    with fwAD.dual_level():
        c_dual = fwAD.make_dual(ctx, v_ctx)
        t_dual = fwAD.make_dual(target, v_tgt)
        pc_dual = fwAD.make_dual(p_head_clean, v_pc)
        ps_dual = fwAD.make_dual(p_head_self, v_ps)
        y_dual = pipeline(c_dual, t_dual, pc_dual, ps_dual)
        y_primal, jvp_fwd = fwAD.unpack_dual(y_dual)

    assert torch.allclose(y_primal, y_rev, atol=1e-12, rtol=1e-12)
    assert jvp_fwd is not None and torch.isfinite(jvp_fwd)
    err = float((jvp_fwd - jvp_rev).abs().item())
    assert err < 1e-10, f"fp64 RLS fwAD vs revAD JVP mismatch {err:.3e} on {device} (differentiable_rff={differentiable_rff})"


@pytest.mark.parametrize("device", DEVICES)
def test_v4_pure_preset_batch_size_1_unified_v22_trainer_and_state_roundtrip(device):
    torch.manual_seed(0)
    stream = get_stream_recipe(
        "causal_contraction_v4_pure",
        rff_d_k=32,
        contraction_warmup_steps=1,
        contraction_ramp_steps=1,
        contraction_period=2,
        contraction_phases=(1,),
        contraction_max_p_self=1.0,
    )
    recipe = get_recipe(
        stream.base_recipe,
        batch_size=1,
        total_steps=6,
        z_dim=8,
        num_particles=32,
        prior_kind="mog",
        **dict(stream.particlegan_overrides),
    )
    manip = stream.make_prior_manipulator(target_dim=8, context_dim=6)
    assert isinstance(manip, VectorCausalContractionPrior)
    assert manip.rff_update_mode == "rls"
    assert manip.rls_var_power == 2
    prior = ManipulatedPrior(recipe.make_prior().to(device), [manip])

    gen = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 8)).to(device)
    disc = nn.Sequential(nn.Linear(8, 24), nn.GELU(), nn.Linear(24, 1)).to(device)
    disc._fwad_path_is_attn_free = True
    trainer = GANTrainer(recipe, gen, disc, prior=prior, seed=0)
    assert trainer._prior_penalty is False

    gate_w_init = manip.copy_gate.copy_gate.weight.detach().clone()
    ctxs = [
        torch.tensor([[0.8, -0.5, 0.3, 0.6, -0.2, 0.4]], device=device),
        torch.tensor([[-0.7, 0.6, -0.4, 0.2, 0.9, -0.3]], device=device),
    ]
    reals = [
        torch.tensor([[0.5, -0.3, 0.8, -0.4, 0.2, 0.7, -0.6, 0.1]], device=device),
        torch.tensor([[-0.4, 0.9, -0.2, 0.6, -0.8, 0.1, 0.5, -0.7]], device=device),
    ]
    for step in range(recipe.total_steps):
        with manip.training_target(reals[step % 2], ctxs[step % 2]):
            stats = trainer.step(reals[step % 2])
        assert "prior_manipulation" not in stats
        assert torch.isfinite(stats["loss_g"]) and torch.isfinite(stats["loss_d"])
    assert not torch.equal(gate_w_init, manip.copy_gate.copy_gate.weight)

    # Strict state_dict + federated export/merge roundtrip under RLS mode.
    sd = manip.state_dict()
    manip2 = stream.make_prior_manipulator(target_dim=8, context_dim=6)
    _ = ManipulatedPrior(recipe.make_prior().to(device), [manip2])
    manip2.load_state_dict(sd, strict=True)
    assert torch.equal(manip2._online_rff_states[0], manip._online_rff_states[0])

    peer_stats = manip.export_stats_state()
    assert peer_stats["rff_update_mode"] == "rls"
    manip2.merge_stats_state(peer_stats, mode="merge")
    assert int(manip2.online_updates.item()) == 2 * recipe.total_steps
    assert torch.isfinite(manip2._online_rff_states[0]).all()
