"""Unit, invariant, fwAD, and public particlegan==0.20.0 unified_v22 tests for CausalContractionPrior."""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD

from particlegan import get_recipe
from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode
from particlegan.particle_prior import MoGParticlePrior
from particlegan.priors import ManipulatedPrior
from particlegan_forge import CandidateSpec, NamedStreams

import particlestream.contraction_prior as contraction_mod
from particlestream.contraction_prior import CausalContractionPrior
from particlestream.gail_prior import GAILConditionalReconstruction
from particlestream.minimal_adapter import _build as build_minimal_trainer
from particlestream.minimal_online import PairedOnlineSession, isolated_session
from particlestream.models import StreamImageCritic, StreamImageGenerator
from particlestream.online import OnlineSession, validate_execution_policy
from particlestream.rollout_adapter import RolloutSession
from particlestream.rollout_tasks import encode_delta, encode_source, physics_step, sample_episode_plan
from particlestream.streams import bars4_templates
from particlestream.suite import ALL_TASKS, REGISTRY
from particlestream.tier1 import _build_recipe, _init_module
from particlestream.transport import TransportGANTrainer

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
    "norm",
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

CANDIDATE_JSON_IDS = (
    "online-causal-contraction-v22-base",
    "online-causal-contraction-v22-memory",
    "online-causal-contraction-v22",
)


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class ContextDummyModel(nn.Module):
    def __init__(self, context_dim: int = 16):
        super().__init__()
        self.context_dim = context_dim
        self.z_dim = 8
        self.register_buffer("active_context", torch.zeros(1, max(1, context_dim)))


def _make_prior(*, context_dim: int = 16, device: str = "cpu", **config):
    model = ContextDummyModel(context_dim).to(device)
    base = MoGParticlePrior(
        num_particles=32,
        z_dim=8,
        sigma=0.025,
        standardize=False,
        generator=torch.Generator().manual_seed(0),
    ).to(device)
    router = CausalContractionPrior(model, **config)
    wrapped = ManipulatedPrior(base, [router])
    return model, router, wrapped


def _observe_step(router, prior, target, *, fake_d=None, fake_g=None, seed: int = 0):
    with router.training_target(target):
        gen_rng = torch.Generator(device=target.device).manual_seed(seed)
        prior.sample(1, generator=gen_rng)
        d_in = target.detach().clone() if fake_d is None else fake_d
        _ = prior.postprocess_generated(d_in)
        prior.sample(1, generator=gen_rng)
        g_in = target.detach().clone() if fake_g is None else fake_g
        out_g = prior.postprocess_generated(g_in)
    return out_g


def _fwad_vs_revad_max_diff(
    fn,
    primals: tuple[torch.Tensor, ...],
    tangents: tuple[torch.Tensor, ...],
) -> float:
    with fwAD.dual_level():
        duals = tuple(fwAD.make_dual(p, t) for p, t in zip(primals, tangents))
        out_dual = fn(*duals)
        _, jvp_fw = fwAD.unpack_dual(out_dual)
        if jvp_fw is None:
            jvp_fw = torch.zeros_like(out_dual)

    out_rev = fn(*primals)
    cotangent = torch.zeros_like(out_rev, requires_grad=True)
    grads = torch.autograd.grad(
        out_rev,
        primals,
        grad_outputs=cotangent,
        create_graph=True,
        allow_unused=True,
    )
    active_grads = []
    active_tangents = []
    for g, t in zip(grads, tangents):
        if g is not None:
            active_grads.append(g)
            active_tangents.append(t)
    if active_grads:
        (jvp_rev,) = torch.autograd.grad(
            active_grads,
            (cotangent,),
            grad_outputs=active_tangents,
            allow_unused=True,
        )
        if jvp_rev is None:
            jvp_rev = torch.zeros_like(out_rev)
    else:
        jvp_rev = torch.zeros_like(out_rev)

    return float((jvp_fw.detach() - jvp_rev.detach()).abs().max().item())


def test_ast_and_runtime_invariants_zero_norms_zero_softmax_zero_aux_losses():
    source_path = Path(contraction_mod.__file__).resolve()
    assert source_path.is_relative_to(ROOT)
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_AST_SYMBOLS:
            violations.append(f"Name:{node.id}@L{node.lineno}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_AST_SYMBOLS:
            violations.append(f"Attr:{node.attr}@L{node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in FORBIDDEN_AST_SYMBOLS:
                    violations.append(f"Import:{alias.name}@L{node.lineno}")
    assert violations == [], f"Forbidden AST ops in contraction_prior.py: {violations}"

    model, router, prior = _make_prior(context_dim=16)
    assert router._fwad_path_is_attn_free is True
    assert _critic_needs_fwad_attn_mode(router) is False
    assert _critic_needs_fwad_attn_mode(prior) is False
    assert _critic_needs_fwad_attn_mode(StreamImageCritic(width=16, context_dim=16)) is False

    for mod in router.modules():
        assert not isinstance(mod, FORBIDDEN_MODULE_TYPES), f"Forbidden module type: {type(mod)}"

    assert router.penalty_weight == 0.0
    assert prior.has_regularizer is False
    assert router.probe_law == "no_generator_probes_v1"
    assert float(router.penalty(prior.z).item()) == 0.0
    assert float(router.regularize(prior.z).item()) == 0.0
    assert float(prior.regularize(prior.z).item()) == 0.0


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"reconstruction_weight": 1.0},
        {"penalty_weight": 0.1},
        {"disable_memory": 1},
        {"keep_memory_clean": False, "contraction_mode": "clean_d_self_g"},
        {"drift_proj_mode": "pca"},
        {"contraction_mode": "clean_d_self_man"},
        {"contraction_mode": "alt_cond_man"},
        {"contraction_mode": "unknown"},
        {"rff_omegas": ()},
        {"rff_omegas": (3.5, 1.5)},
        {"rff_omegas": (0.0, 1.5)},
        {"rff_d_k": 0},
        {"rff_gamma": 1.2},
        {"hit_deadzone": 0.9, "hit_full": 0.5},
        {"unbias_clamp": 0.0},
        {"drift_decay": 1.1},
        {"drift_clip": 0.0},
        {"tangent_max_gain": 0.0},
        {"temperature": 0.5},
    ],
)
def test_invalid_hyperparameters_fail_closed(bad_kwargs):
    with pytest.raises(ValueError):
        _make_prior(context_dim=16, **bad_kwargs)


def test_gail_dispatch_hook_manipulator_spec_and_source_sha256():
    gen = StreamImageGenerator(z_dim=8, width=16, context_dim=16)

    # Default GAIL path stays 100% untouched
    gail = GAILConditionalReconstruction(gen)
    assert type(gail) is GAILConditionalReconstruction
    assert gail.manipulator_spec()["class"] == "particlestream.gail_prior.GAILConditionalReconstruction"

    # Minimal __new__ dispatch returns CausalContractionPrior with truthful manipulator_spec & SHA-256 manifest
    dispatched = GAILConditionalReconstruction(
        gen,
        contraction_prior=True,
        reconstruction_weight=0.0,
        penalty_weight=0.0,
        rff_d_k=64,
    )
    assert type(dispatched) is CausalContractionPrior
    assert isinstance(dispatched, CausalContractionPrior)
    spec = dispatched.manipulator_spec()
    assert spec["class"] == "particlestream.contraction_prior.CausalContractionPrior"
    assert spec["config"]["penalty_weight"] == 0.0
    assert spec["config"]["probe_law"] == "no_generator_probes_v1"

    base = MoGParticlePrior(num_particles=32, z_dim=8, sigma=0.025, standardize=False)
    _ = ManipulatedPrior(base, [dispatched])
    diag = dispatched.diagnostics()
    sha_map = diag["source_sha256"]
    expected_files = (
        "contraction_prior.py",
        "causal_scan.py",
        "rff_memory.py",
        "copy_gate.py",
        "rollout_contraction.py",
    )
    assert set(sha_map) == set(expected_files)
    pkg_dir = ROOT / "particlestream"
    for fname in expected_files:
        expected_digest = hashlib.sha256((pkg_dir / fname).read_bytes()).hexdigest()
        assert sha_map[fname] == expected_digest


@pytest.mark.parametrize("device", DEVICES)
def test_exact_ctx_to_val_immediate_recall_no_off_by_one_and_rollback(device: str):
    model, router, prior = _make_prior(
        context_dim=16,
        device=device,
        rff_omegas=(1.5, 3.5),
        rff_d_k=512,
        rff_gamma=0.999,
        hit_deadzone=0.25,
        hit_full=0.80,
        unbias_clamp=0.85,
        gate_init_bias=(2.0, 6.0),
        contraction_mode="off",
    )
    rng = torch.Generator(device="cpu").manual_seed(42)
    ctx_a = torch.randn(1, 16, generator=rng).to(device) * 0.8
    ctx_b = -ctx_a + torch.randn(1, 16, generator=rng).to(device) * 2.5
    val_a = (0.35 + 0.30 * torch.rand(1, 1, 8, 8, generator=rng)).to(device)
    wrong_head = torch.full((1, 1, 8, 8), 0.10, device=device)

    # Before any write: read-only query has zero hit and bit-exact pass-through
    model.active_context.copy_(ctx_a)
    router.eval()
    r_pre, h_pre, g_pre = router.recall_for_context(ctx_a)
    assert torch.equal(h_pre, torch.zeros_like(h_pre))
    assert torch.equal(g_pre, torch.zeros_like(g_pre))
    out_pre = prior.postprocess_generated(wrong_head)
    assert torch.equal(out_pre, wrong_head)

    # Observe (ctx_a -> val_a) ONCE and immediately query ctx_a: ZERO off-by-one lag!
    router.train()
    _observe_step(router, prior, val_a, fake_d=wrong_head, fake_g=wrong_head)
    assert int(router.rff_writes.item()) == 1

    router.eval()
    r_est, hit, h_gate = router.recall_for_context(ctx_a)
    assert float(hit.min().item()) > 0.85
    assert torch.allclose(h_gate, torch.ones_like(h_gate))
    # Both coarse and fine heads immediately recall val_a accurately
    val_a_flat = val_a.reshape(1, 1, 64).expand_as(r_est)
    assert torch.allclose(r_est, val_a_flat, atol=0.04)

    # postprocess_generated immediately pulls wrong_head toward val_a
    out_recall = prior.postprocess_generated(wrong_head)
    err_before = (wrong_head - val_a).abs().mean().item()
    err_after = (out_recall - val_a).abs().mean().item()
    assert err_after < 0.05 * err_before

    # Distant unseen ctx_b produces low hit and leaves wrong_head largely untouched
    _, hit_b, _ = router.recall_for_context(ctx_b)
    assert float(hit_b[0, 1].item()) < 0.25  # fine omega=3.5 rejects distant ctx_b

    # Aborted step inside training_target rolls back 100% of state cleanly
    saved = deepcopy(router.state_dict())
    model.active_context.copy_(ctx_b)
    with pytest.raises(RuntimeError, match="aborted"):
        with router.training_target(val_a):
            prior.sample(1, generator=torch.Generator(device=device).manual_seed(1))
            _ = prior.postprocess_generated(wrong_head)
            raise RuntimeError("aborted")
    for key, tensor in router.state_dict().items():
        if isinstance(tensor, torch.Tensor):
            assert torch.equal(tensor, saved[key]), f"Buffer {key} mutated on aborted step"
    diag = router.diagnostics()
    assert diag["target_retained"] is False
    assert diag["observation_state_retained"] is False


@pytest.mark.parametrize("device", DEVICES)
def test_eval_statelessness_arbitrary_batch_sizes_and_disable_memory_passthrough(device: str):
    # 1. context_dim == 0 -> bit-exact pass-through for B=1 and B=32
    m0, r0, p0 = _make_prior(context_dim=0, device=device)
    assert r0.copy_gate is None
    for bsz in (1, 32):
        g_in = torch.rand(bsz, 1, 8, 8, device=device)
        assert torch.equal(p0.postprocess_generated(g_in), g_in)

    # 2. disable_memory=True -> bit-exact pass-through and zero gate grads
    m_off, r_off, p_off = _make_prior(context_dim=16, device=device, disable_memory=True, contraction_mode="off")
    m_off.active_context.fill_(0.5)
    g_req = torch.rand(1, 1, 8, 8, device=device, requires_grad=True)
    out_off = p_off.postprocess_generated(g_req)
    assert torch.equal(out_off, g_req)
    out_off.sum().backward()
    for p in r_off.copy_gate.parameters():
        assert p.grad is None

    # 3. B=1 and B=32 shapes + stateless .eval() zero buffer mutation
    model, router, prior = _make_prior(context_dim=16, device=device, rff_d_k=128)
    ctx_a = torch.linspace(-1.0, 1.0, 16, device=device).unsqueeze(0)
    val_a = torch.full((1, 1, 8, 8), 0.72, device=device)
    model.active_context.copy_(ctx_a)
    _observe_step(router, prior, val_a)

    saved_before_eval = deepcopy(router.state_dict())
    router.eval()
    for bsz in (1, 32):
        g_batch = torch.rand(bsz, 1, 8, 8, device=device)
        out = prior.postprocess_generated(g_batch)
        assert out.shape == (bsz, 1, 8, 8)
        assert out.dtype == g_batch.dtype
        assert torch.isfinite(out).all()
    for key, val in router.state_dict().items():
        if isinstance(val, torch.Tensor):
            assert torch.equal(val, saved_before_eval[key]), f"Eval mutated buffer {key}"


def test_dirac_thermostat_active_in_train_identity_in_eval_and_zero_on_diverse():
    model, router, prior = _make_prior(
        context_dim=16,
        rff_d_k=256,
        dirac_max_drop=0.95,
        dirac_tol=1e-4,
        contraction_mode="off",
        gate_init_bias=(2.0, 6.0),
    )
    ctx_const = torch.ones(1, 16) * 0.5
    val_const = torch.full((1, 1, 8, 8), 0.80)
    head_zero = torch.full((1, 1, 8, 8), 0.15)
    model.active_context.copy_(ctx_const)

    # Populate 3 constant steps -> saturated hit + identical 2-step target summaries
    for step_i in range(3):
        _observe_step(router, prior, val_const, fake_d=head_zero, fake_g=head_zero, seed=step_i)

    # Thermostat must compute high p_drop > 0 on constant saturated stream
    p_drop_const = router._compute_dirac_drop_prob()
    assert p_drop_const > 0.70

    # Over 20 training G-phase steps with dirac_max_drop=0.95, some steps drop memory to bit-exact head_zero
    dropped_any = False
    for step_i in range(20):
        out = _observe_step(router, prior, val_const, fake_d=head_zero, fake_g=head_zero, seed=100 + step_i)
        if torch.equal(out, head_zero):
            dropped_any = True
    assert dropped_any

    # In eval(), Dirac thermostat is exact identity: 20 calls NEVER drop memory
    router.eval()
    for _ in range(20):
        out_eval = prior.postprocess_generated(head_zero)
        assert (out_eval - val_const).abs().mean().item() < 0.05

    # Diverse target immediately silences Dirac thermostat (p_drop == 0.0)
    router.train()
    val_diverse = torch.full((1, 1, 8, 8), 0.25)
    _observe_step(router, prior, val_diverse, fake_d=head_zero, fake_g=head_zero, seed=200)
    assert router._compute_dirac_drop_prob() == 0.0


@pytest.mark.parametrize("drift_proj_mode", ["orthogonal", "tangent"])
def test_clean_d_self_g_routing_critic_always_clean_generator_self_fed_and_episode_reset(drift_proj_mode: str):
    streams = NamedStreams(seed=0)
    with streams.fork("init", component="models", purpose="construction"):
        gen = StreamImageGenerator(z_dim=8, width=16, context_dim=16)
        critic = StreamImageCritic(width=16, context_dim=16)
        _init_module(gen, streams, "generator")
        _init_module(critic, streams, "discriminator")
    recipe = get_recipe(
        "unified_v22",
        batch_size=1,
        num_particles=32,
        z_dim=8,
        prior_kind="mog",
        sigma_rel=0.0,
        standardize=False,
        total_steps=20,
        prior_update="learned",
        input_noise_std=1e-6,
        input_noise_anneal_end=1.0,
    )
    base = recipe.make_prior(
        device="cpu",
        dtype=torch.float32,
        sigma=0.025,
        generator=streams.generator("init", component="prior", purpose="locations"),
    )
    _init_module(base, streams, "prior")
    trainer = TransportGANTrainer(
        recipe,
        gen,
        critic,
        prior=base,
        max_steps=20,
        router_class=CausalContractionPrior,
        transport={
            "encoder_seed": 0,
            "rff_d_k": 128,
            "drift_proj_mode": drift_proj_mode,
            "drift_decay": 0.85,
            "drift_scale": 1.5,
            "tangent_lr": 0.5,
            "contraction_mode": "clean_d_self_g",
            "contraction_warmup_steps": 2,
            "contraction_ramp_steps": 1,
            "contraction_max_p_self": 1.0,
            "contraction_period": 1,
            "contraction_phases": (0,),
            "contraction_clean_prefix_len": 1,
            "keep_memory_clean": True,
        },
        routing_generator=streams.generator("prior", component="routing", purpose="assignment"),
        latent_generator=streams.generator("prior", component="latent", purpose="indices"),
        penalty_generator=streams.generator("noise", component="penalty", purpose="training"),
        noise_generator=streams.generator("noise", component="generator", purpose="output"),
        prior_noise_generator=streams.generator("noise", component="prior", purpose="gaussian"),
        model_generator=streams.generator("noise", component="models", purpose="stochastic_layers"),
        eval_generator=streams.generator("eval", component="sampler", purpose="samples"),
    )

    g_contexts: list[tuple[int, torch.Tensor]] = []
    d_contexts: list[torch.Tensor] = []

    def hook_g(module, args):
        g_contexts.append((trainer.transport._phase, module.active_context.detach().clone()))

    def hook_d(module, args):
        d_contexts.append(module.active_context.detach().clone())

    hg = gen.register_forward_pre_hook(hook_g)
    hd = critic.register_forward_pre_hook(hook_d)
    try:
        saw_self_fed_g = False
        for step_idx in range(8):
            ctx_clean = torch.linspace(-0.5, 0.5, 16).unsqueeze(0) + 0.12 * step_idx
            target = torch.full((1, 1, 8, 8), 0.2 + 0.08 * (step_idx % 5))
            gen.set_context(ctx_clean)
            critic.set_context(ctx_clean)
            g_contexts.clear()
            d_contexts.clear()

            res = trainer.step(target)
            assert torch.isfinite(res["loss_g"]) and torch.isfinite(res["loss_d"])

            # Critic D MUST ALWAYS see exact clean context on EVERY forward (D-step & G-step)!
            assert len(d_contexts) >= 4
            for dc in d_contexts:
                assert torch.allclose(dc, ctx_clean, atol=1e-6), "Critic D saw non-clean context!"

            # Generator D-phase (_phase == 1) MUST ALWAYS see exact clean context!
            d_phase_g = [c for ph, c in g_contexts if ph == 1]
            g_phase_g = [c for ph, c in g_contexts if ph == 2]
            assert len(d_phase_g) == 1 and len(g_phase_g) >= 1
            assert torch.allclose(d_phase_g[0], ctx_clean, atol=1e-6)
            for probe_ctx in g_phase_g[1:]:
                assert torch.allclose(probe_ctx, ctx_clean, atol=1e-6)

            # Generator G-phase (_phase == 2) post-warmup receives drifted ctx_self != ctx_clean!
            if step_idx >= 3 and not torch.allclose(g_phase_g[0], ctx_clean, atol=1e-6):
                saw_self_fed_g = True

            # Generator active_context MUST be restored strictly to ctx_clean immediately after step!
            assert torch.allclose(gen.active_context, ctx_clean, atol=1e-6)

        assert saw_self_fed_g, f"Expected self-fed G context in drift_proj_mode={drift_proj_mode!r}"
        assert int(trainer.transport.self_feed_steps.item()) >= 4
        if drift_proj_mode == "tangent":
            assert int(trainer.transport.tangent_updates.item()) >= 5
            assert float(trainer.transport.tangent_j.abs().max().item()) <= trainer.transport.tangent_max_gain + 1e-6

        # Episode discontinuity reset zeroes carry and protects the reset step from self-feeding
        ctx_jump = torch.full((1, 16), -6.5)
        target_jump = torch.full((1, 1, 8, 8), 0.6)
        gen.set_context(ctx_jump)
        critic.set_context(ctx_jump)
        g_contexts.clear()
        d_contexts.clear()
        prev_resets = int(trainer.transport.episode_reset_count.item())
        trainer.step(target_jump)
        assert int(trainer.transport.episode_reset_count.item()) == prev_resets + 1
        g_phase_jump = [c for ph, c in g_contexts if ph == 2]
        assert torch.allclose(g_phase_jump[0], ctx_jump, atol=1e-6)
    finally:
        hg.remove()
        hd.remove()

    # Eval disables contraction automatically and keeps all buffers frozen
    saved_state = deepcopy(trainer.transport.state_dict())
    samples = trainer.sample(4, fixed_first_n=True)
    assert samples.shape == (4, 1, 8, 8) and torch.isfinite(samples).all()
    for key, val in trainer.transport.state_dict().items():
        if isinstance(val, torch.Tensor):
            assert torch.equal(val, saved_state[key])


@pytest.mark.parametrize("device", DEVICES)
def test_end_to_end_10_step_unified_v22_trainer_pure_adversarial_grads_and_isolated_session(device: str):
    streams = NamedStreams(seed=0)
    with streams.fork("init", component="models", purpose="construction", device=device):
        gen = StreamImageGenerator(z_dim=8, width=16, context_dim=16).to(device)
        critic = StreamImageCritic(width=16, context_dim=16).to(device)
        _init_module(gen, streams, "generator")
        _init_module(critic, streams, "discriminator")
    recipe = get_recipe(
        "unified_v22",
        batch_size=1,
        num_particles=32,
        z_dim=8,
        prior_kind="mog",
        sigma_rel=0.0,
        standardize=False,
        total_steps=10,
        prior_update="learned",
        input_noise_std=1e-6,
        input_noise_anneal_end=1.0,
    )
    base = recipe.make_prior(
        device=device,
        dtype=torch.float32,
        sigma=0.025,
        generator=streams.generator("init", component="prior", purpose="locations", device=device),
    )
    _init_module(base, streams, "prior")
    trainer = TransportGANTrainer(
        recipe,
        gen,
        critic,
        prior=base,
        seed=0,
        max_steps=10,
        router_class=GAILConditionalReconstruction,
        transport={
            "contraction_prior": True,
            "encoder_seed": streams.seed_for("init", component="feature_encoder", purpose="projection"),
            "rff_d_k": 256,
            "contraction_mode": "clean_d_self_g",
            "contraction_warmup_steps": 3,
            "contraction_ramp_steps": 2,
            "contraction_period": 2,
            "contraction_phases": (0,),
            "hit_deadzone": 0.25,
            "hit_full": 0.80,
            "unbias_clamp": 0.85,
            "penalty_weight": 0.0,
            "reconstruction_weight": 0.0,
        },
        routing_generator=streams.generator("prior", component="routing", purpose="assignment", device=device),
        latent_generator=streams.generator("prior", component="latent", purpose="indices", device=device),
        penalty_generator=streams.generator("noise", component="penalty", purpose="training", device=device),
        noise_generator=streams.generator("noise", component="generator", purpose="output", device=device),
        prior_noise_generator=streams.generator("noise", component="prior", purpose="gaussian", device=device),
        model_generator=streams.generator("noise", component="models", purpose="stochastic_layers", device=device),
        eval_generator=streams.generator("eval", component="sampler", purpose="samples", device=device),
    )

    assert type(trainer.transport) is CausalContractionPrior
    assert trainer._prior_penalty is False
    assert float(trainer.transport.penalty().item()) == 0.0
    assert any(grp.get("role") == "router" for grp in trainer.opt_g.param_groups)

    session = PairedOnlineSession(
        trainer,
        gen,
        critic,
        serving_generator=streams.generator("eval", component="serving", purpose="prediction", device=device),
    )

    init_gate_weights = {
        name: param.detach().clone()
        for name, param in trainer.transport.copy_gate.named_parameters()
    }
    saw_nonzero_gate_grad = False
    frames = bars4_templates().to(device)
    ctxs = [torch.full((1, 16), 0.4 * (k - 1.5), device=device) for k in range(4)]

    for step_idx in range(10):
        c_idx = step_idx % 2  # revisit contexts so RFF hit > deadzone & copy gate trains!
        session.source(frames[c_idx : c_idx + 1])
        gen.set_context(ctxs[c_idx])
        critic.set_context(ctxs[c_idx])
        session.pending_context = ctxs[c_idx].clone()

        with streams.isolated_evaluation():
            pred = session.predict()
        assert streams.last_eval_audit["unintended_rng_deviations"] == 0
        assert pred.shape == (1, 1, 8, 8) and torch.isfinite(pred).all()

        stats = session.observe_target(frames[(c_idx + 1) % 4 : (c_idx + 1) % 4 + 1])
        assert torch.isfinite(stats["loss_g"]) and torch.isfinite(stats["loss_d"])
        assert "prior_manipulation" not in stats
        assert float(trainer.transport.penalty().item()) == 0.0

        for param in trainer.transport.copy_gate.parameters():
            assert torch.isfinite(param).all()
            if param.grad is not None:
                assert torch.isfinite(param.grad).all()
                if float(param.grad.abs().max().item()) > 0.0:
                    saw_nonzero_gate_grad = True

    assert saw_nonzero_gate_grad, "StickBreakingCopyGate must receive finite nonzero pure-adversarial grads"
    assert any(
        not torch.equal(param.detach(), init_gate_weights[name])
        for name, param in trainer.transport.copy_gate.named_parameters()
    )
    assert int(trainer.transport.rff_writes.item()) == 10
    assert int(trainer.transport.self_feed_steps.item()) >= 1

    # Verify isolated_session() + trainer.sample(32) preserve 100% of state and 0 RNG deviations
    saved_transport = deepcopy(trainer.transport.state_dict())
    with streams.isolated_evaluation(), isolated_session(session):
        samples32 = trainer.sample(32, fixed_first_n=True)
    assert streams.last_eval_audit["unintended_rng_deviations"] == 0
    assert samples32.shape == (32, 1, 8, 8) and torch.isfinite(samples32).all()
    for key, val in trainer.transport.state_dict().items():
        if isinstance(val, torch.Tensor):
            assert torch.equal(val, saved_transport[key])


@pytest.mark.parametrize("device", DEVICES)
def test_fp64_fwad_vs_revad_jvp_parity(device: str):
    dev = torch.device(device)
    model, router, prior = _make_prior(
        context_dim=8,
        target_dim=16,
        device=device,
        rff_omegas=(1.5, 3.5),
        rff_d_k=64,
        hit_deadzone=0.25,
        hit_full=0.80,
        unbias_clamp=0.85,
        contraction_mode="off",
    )
    rng = torch.Generator(device="cpu").manual_seed(77)
    ctx_a = (torch.randn(1, 8, generator=rng) * 0.5).to(dev)
    val_a = (0.3 + 0.4 * torch.rand(1, 16, generator=rng)).to(dev)
    model.active_context.copy_(ctx_a)
    _observe_step(router, prior, val_a)

    # Promote router & model to float64 for exact fwAD vs revAD JVP verification
    model.double()
    router.double()
    router.eval()

    gen_in = (0.2 + 0.6 * torch.rand(3, 16, generator=rng, dtype=torch.float64)).to(dev).requires_grad_(True)
    t_gen = torch.randn(3, 16, generator=rng, dtype=torch.float64).to(dev)
    gate_params = tuple(router.copy_gate.parameters())
    t_params = tuple(torch.randn(p.shape, generator=rng, dtype=torch.float64).to(dev) for p in gate_params)

    # 1. Exact JVP parity wrt generated input x_head directly through router.postprocess_generated
    diff_x = _fwad_vs_revad_max_diff(
        lambda x: router.postprocess_generated(x),
        (gen_in,),
        (t_gen,),
    )
    assert diff_x < 1e-10, f"fp64 fwAD vs revAD diff wrt generated input = {diff_x}"

    # 2. Exact JVP parity jointly wrt generated input AND all StickBreakingCopyGate parameters
    def postprocess_with_params(x_head, w_pre, b_pre, w_out, b_out):
        bsz = x_head.shape[0]
        ctx_active = router._current_context()
        p_head_c = x_head - router.value_center
        rff_recall_1, rff_hit_1 = router._query_rff_readonly(ctx_active, work_dtype=torch.float64)
        ctx_b = ctx_active.expand(bsz, -1)
        rec_b = rff_recall_1.expand(bsz, -1, -1)
        hit_b = rff_hit_1.expand(bsz, -1)
        match_feat = contraction_mod.rff_match_features(
            p_head_c.detach(),
            rec_b,
            hit_b,
            hit_deadzone=router.hit_deadzone,
            hit_full=router.hit_full,
            unbias_clamp=router.unbias_clamp,
        )
        h_ctx = torch.cat((ctx_b, match_feat), dim=-1)
        out_c = torch.func.functional_call(
            router.copy_gate,
            {
                "copy_gate_pre.weight": w_pre,
                "copy_gate_pre.bias": b_pre,
                "copy_gate.weight": w_out,
                "copy_gate.bias": b_out,
            },
            (p_head_c, h_ctx, rec_b, hit_b),
        )
        return out_c + router.value_center

    diff_joint = _fwad_vs_revad_max_diff(
        postprocess_with_params,
        (gen_in, *gate_params),
        (t_gen, *t_params),
    )
    assert diff_joint < 1e-10, f"fp64 fwAD vs revAD joint JVP diff = {diff_joint}"


def test_three_candidate_idea_jsons_schema_single_factor_deltas_and_rollout_smoke(tmp_path):
    tasks_by_id = {task.id: task for task in ALL_TASKS}
    rollout_task = tasks_by_id["seq_rollout_planar_body_closed_loop"]
    dense_task = tasks_by_id["seq_minimal_dense4"]
    bars_task = tasks_by_id["seq_img_round_robin_bars4"]

    specs: dict[str, CandidateSpec] = {}
    for cid in CANDIDATE_JSON_IDS:
        path = ROOT / "configs/forge/ideas" / f"{cid}.json"
        assert path.is_file(), f"Missing candidate JSON: {path}"
        raw = json.loads(path.read_text(encoding="utf-8"))
        spec = CandidateSpec.from_dict(raw)
        validate_execution_policy(spec)
        assert spec.id == cid
        assert spec.technique == "CausalContraction-GAN"
        assert spec.recipe_preset == "unified_v22"
        assert spec.recipe_overrides["prior_update"] == "learned"
        assert spec.memory_policy["replay_policy"] == "none"
        assert spec.memory_policy["rehearsal_batch"] == 0
        tr = spec.memory_policy["transport"]
        assert tr["router"] == "gail_conditional"
        assert tr["contraction_prior"] is True
        assert tr["penalty_weight"] == 0.0
        assert tr["reconstruction_weight"] == 0.0
        assert "encoder_seed" not in tr
        # Recipe builds cleanly on every single task in the 21-task suite
        for task in ALL_TASKS:
            recipe = _build_recipe(task, spec, task.steps)
            assert recipe.batch_size == 1
            assert recipe.prior_update == "learned"
        specs[cid] = spec

    # Verify exact single-factor parent chain: base -> memory -> v22
    t_base = specs["online-causal-contraction-v22-base"].memory_policy["transport"]
    t_mem = specs["online-causal-contraction-v22-memory"].memory_policy["transport"]
    t_full = specs["online-causal-contraction-v22"].memory_policy["transport"]
    assert specs["online-causal-contraction-v22-memory"].parent == "online-causal-contraction-v22-base"
    assert specs["online-causal-contraction-v22"].parent == "online-causal-contraction-v22-memory"
    diff_12 = {k for k in set(t_base) | set(t_mem) if t_base.get(k) != t_mem.get(k)}
    diff_23 = {k for k in set(t_mem) | set(t_full) if t_mem.get(k) != t_full.get(k)}
    assert diff_12 == {"disable_memory"}
    assert diff_23 == {"contraction_mode"}
    assert t_base["disable_memory"] is True and t_base["contraction_mode"] == "off"
    assert t_mem["disable_memory"] is False and t_mem["contraction_mode"] == "off"
    assert t_full["disable_memory"] is False and t_full["contraction_mode"] == "clean_d_self_g"

    # End-to-end smoke build + 3-step rollout execution through minimal_adapter._build & RolloutSession
    for cid in CANDIDATE_JSON_IDS:
        streams = NamedStreams(seed=0)
        trainer, g, d, memory, recipe = build_minimal_trainer(
            rollout_task, specs[cid], streams, steps=4, device="cpu"
        )
        assert type(trainer.transport) is CausalContractionPrior
        assert trainer._prior_penalty is False
        session = RolloutSession(
            trainer,
            g,
            d,
            memory,
            serving_generator=streams.generator("eval", component="serving", purpose="prediction", device="cpu"),
        )
        data_rng = streams.generator("data", component="rollout", purpose="smoke", device="cpu")
        state, actions = sample_episode_plan(data_rng, 4)
        for step_i in range(3):
            sf, af = encode_source(state, actions[step_i], device="cpu")
            session.source_pair(sf, af)
            with streams.isolated_evaluation():
                pred = session.predict()
            assert streams.last_eval_audit["unintended_rng_deviations"] == 0
            assert pred.shape == (1, 1, 8, 8) and torch.isfinite(pred).all()
            next_state = physics_step(state, actions[step_i])
            target = encode_delta(next_state - state, device="cpu")
            stats = session.observe_target(target)
            assert torch.isfinite(stats["loss_g"]) and torch.isfinite(stats["loss_d"])
            state = next_state

    # Also verify context_dim=0 task builds and steps cleanly via minimal_adapter AND tier1 seq_image adapter
    streams0 = NamedStreams(seed=0)
    trainer0, g0, d0, mem0, _ = build_minimal_trainer(
        dense_task, specs["online-causal-contraction-v22"], streams0, steps=4, device="cpu"
    )
    assert type(trainer0.transport) is CausalContractionPrior
    assert trainer0.transport.context_dim == 0
    sess0 = OnlineSession(
        trainer0,
        g0,
        d0,
        mem0,
        serving_generator=streams0.generator("eval", component="serving", purpose="prediction", device="cpu"),
    )
    f_bars = bars4_templates()
    for step_i in range(3):
        with streams0.isolated_evaluation():
            p = sess0.predict()
        assert streams0.last_eval_audit["unintended_rng_deviations"] == 0
        assert p.shape == (1, 1, 8, 8) and torch.isfinite(p).all()
        st = sess0.observe(f_bars[step_i : step_i + 1])
        assert torch.isfinite(st["loss_g"]) and torch.isfinite(st["loss_d"])

    # Full adapter smoke on tier1 seq_image (exercises B=32 trainer.sample + goal.gif + transport diagnostics)
    from particlestream.tier1 import run_seq_image_task

    bars_dir = tmp_path / "bars_smoke"
    bars_dir.mkdir(parents=True, exist_ok=True)
    bars_res = run_seq_image_task(
        task=bars_task,
        candidate=specs["online-causal-contraction-v22"],
        streams=NamedStreams(seed=0),
        attempt_dir=bars_dir,
        device="cpu",
        steps_override=4,
    )
    assert bars_res["all_finite"] is True
    assert bars_res["unintended_rng_deviations"] == 0
    assert bars_res["artifacts"]["transport"]["manipulator"]["class"] == (
        "particlestream.contraction_prior.CausalContractionPrior"
    )
    assert (bars_dir / "goal.gif").is_file()

    # Full adapter smoke on physical_rollout (exercises 12-step closed-loop _evaluate + isolated_session)
    from particlestream.rollout_adapter import run_rollout_task

    roll_dir = tmp_path / "rollout_smoke"
    roll_dir.mkdir(parents=True, exist_ok=True)
    roll_res = run_rollout_task(
        task=rollout_task,
        candidate=specs["online-causal-contraction-v22"],
        streams=NamedStreams(seed=0),
        attempt_dir=roll_dir,
        device="cpu",
        steps_override=4,
    )
    assert roll_res["all_finite"] is True
    assert roll_res["unintended_rng_deviations"] == 0
    assert roll_res["artifacts"]["transport"]["manipulator"]["class"] == (
        "particlestream.contraction_prior.CausalContractionPrior"
    )
    assert (roll_dir / "goal.gif").is_file()
