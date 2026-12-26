"""Unit, 3-regime routing, clean_d_self_g, and end-to-end tests for HybridCausalContractionPrior."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from particlegan import get_recipe
from particlegan.particle_prior import MoGParticlePrior
from particlegan.priors import ManipulatedPrior
from particlegan_forge import CandidateSpec, NamedStreams

from particlestream.gail_prior import GAILConditionalReconstruction
from particlestream.hybrid_contraction_prior import HybridCausalContractionPrior
from particlestream.minimal_online import PairedOnlineSession, isolated_session
from particlestream.models import StreamImageCritic, StreamImageGenerator
from particlestream.online import validate_execution_policy
from particlestream.streams import bars4_templates
from particlestream.tier1 import _init_module
from particlestream.transport import TransportGANTrainer

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _base_hybrid_kwargs(**overrides):
    kw = dict(
        hybrid_contraction_prior=True,
        encoder_seed=0,
        reconstruction_weight=100.0,
        reconstruction_loss="binary_cross_entropy",
        cancel_linear_gan=True,
        style_bonus_weight=0.002,
        advantage_scale=0.0,
        assoc_ridge=0.08,
        spike_slab_scale=1.0,
        subspace_dims=8,
        subspace_jl_fill=True,
        subspace_birth_debias=True,
        residual_kernel="matern32_krr",
        krr_capacity=64,
        loo_calibrate=True,
        loo_ridge_floor=True,
        ood_support_gate=True,
        schedule_free_beta=0.88,
        rff_d_k=64,
        rff_omegas=(3.5, 4.0),
        rff_gamma=0.998,
        rls_reg=0.01,
        rls_clamp_recall=True,
        rls_var_tau=0.007,
        rls_var_power=2,
        hit_deadzone=0.25,
        hit_full=0.75,
        unbias_clamp=1.0,
        gate_init_bias=(1.5, 3.5),
        gate_loss_weight=1.0,
        gate_tie_penalty=0.0,
        release_bypass_on_continuous=True,
        contraction_mode="clean_d_self_g",
        contraction_warmup_steps=2,
        contraction_ramp_steps=2,
        contraction_max_p_self=1.0,
        contraction_period=1,
        contraction_phases=(0,),
        contraction_clean_prefix_len=1,
        keep_memory_clean=True,
    )
    kw.update(overrides)
    return kw


def test_gail_dispatch_hook_and_fail_closed_validation():
    gen = StreamImageGenerator(z_dim=8, width=16, context_dim=16)

    # Default GAIL untouched
    gail = GAILConditionalReconstruction(gen)
    assert type(gail) is GAILConditionalReconstruction

    # Dispatch returns HybridCausalContractionPrior cleanly
    hyb = GAILConditionalReconstruction(gen, **_base_hybrid_kwargs())
    assert type(hyb) is HybridCausalContractionPrior
    assert isinstance(hyb, GAILConditionalReconstruction)
    spec = hyb.manipulator_spec()
    assert spec["class"] == "particlestream.hybrid_contraction_prior.HybridCausalContractionPrior"

    base = MoGParticlePrior(num_particles=32, z_dim=8, sigma=0.025, standardize=False)
    _ = ManipulatedPrior(base, [hyb])
    diag = hyb.diagnostics()
    sha = diag["source_sha256"]
    assert "hybrid_contraction_prior.py" in sha
    expected = hashlib.sha256((ROOT / "particlestream/hybrid_contraction_prior.py").read_bytes()).hexdigest()
    assert sha["hybrid_contraction_prior.py"] == expected

    # Fail closed on bad kwargs
    for bad in (
        {"rff_d_k": 3},
        {"rls_var_power": 0},
        {"contraction_mode": "clean_d_self_man"},
        {"keep_memory_clean": False, "contraction_mode": "clean_d_self_g"},
        {"hit_deadzone": 0.9, "hit_full": 0.5},
        {"gate_loss_weight": -1.0},
    ):
        with pytest.raises(ValueError):
            HybridCausalContractionPrior(gen, **_base_hybrid_kwargs(**bad))


@pytest.mark.parametrize("device", DEVICES)
def test_three_regime_routing_and_eval_statelessness(device: str):
    # Regime 1a: context_dim == 0 -> bit-exact p_head pass-through
    gen0 = StreamImageGenerator(z_dim=8, width=16, context_dim=0).to(device)
    hyb0 = HybridCausalContractionPrior(gen0, **_base_hybrid_kwargs()).to(device)
    base0 = MoGParticlePrior(num_particles=32, z_dim=8, sigma=0.025, standardize=False).to(device)
    prior0 = ManipulatedPrior(base0, [hyb0])
    assert hyb0.copy_gate is None
    assert hyb0._cont_manifold_gate() == 0.0
    for bsz in (1, 32):
        g_in = torch.rand(bsz, 1, 8, 8, device=device)
        assert torch.equal(prior0.postprocess_generated(g_in), g_in)

    # Regime 1b (wavepacket) + Regime 3 (continuous deterministic) + eval statelessness
    gen16 = StreamImageGenerator(z_dim=8, width=16, context_dim=16).to(device)
    hyb = HybridCausalContractionPrior(
        gen16,
        **_base_hybrid_kwargs(wavepacket_snr_scale=2.5, wavepacket_mse_weight=2.5),
    ).to(device)
    base = MoGParticlePrior(num_particles=32, z_dim=8, sigma=0.025, standardize=False).to(device)
    prior = ManipulatedPrior(base, [hyb])

    # Before assoc_updates > context_dim: cont_manifold_gate == 0 -> exact pass-through
    ctx = torch.linspace(-0.5, 0.5, 16, device=device).unsqueeze(0)
    gen16.set_context(ctx)
    assert hyb._cont_manifold_gate() == 0.0

    # Simulate continuous manifold (high quantization error -> g_disc -> 0 -> cont_gate -> 1)
    hyb.assoc_updates.fill_(32)
    hyb.quantization_ema.fill_(1.0)
    hyb.residual_cov.copy_(1e-2 * torch.eye(8, device=device, dtype=torch.float64))
    assert hyb._cont_manifold_gate() > 0.99

    # Write clean observation into RLS and verify immediate recall
    tgt = torch.full((1, 1, 8, 8), 0.72, device=device)
    hyb._write_rls_clean(ctx, tgt.reshape(1, 64))
    hyb.eval()
    saved = deepcopy(hyb.state_dict())
    wrong = torch.full((4, 1, 8, 8), 0.20, device=device)
    out = prior.postprocess_generated(wrong)
    assert (out - tgt).abs().mean().item() < 0.08
    for key, val in hyb.state_dict().items():
        if isinstance(val, torch.Tensor):
            assert torch.equal(val, saved[key]), f"Eval mutated buffer {key}"

    # Wavepacket steps > 0 immediately forces cont_manifold_gate == 0 -> bit-exact p_head
    hyb.wavepacket_steps.fill_(1)
    assert hyb._cont_manifold_gate() == 0.0
    assert torch.equal(prior.postprocess_generated(wrong), wrong)


@pytest.mark.parametrize("device", DEVICES)
def test_end_to_end_bcap_adam_clean_d_self_g_schedule_free_and_rollback(device: str):
    streams = NamedStreams(seed=0)
    with streams.fork("init", component="models", purpose="construction", device=device):
        gen = StreamImageGenerator(z_dim=8, width=16, context_dim=16).to(device)
        critic = StreamImageCritic(width=16, context_dim=16).to(device)
        _init_module(gen, streams, "generator")
        _init_module(critic, streams, "discriminator")
    recipe = get_recipe(
        "bcap_adam",
        batch_size=1,
        num_particles=32,
        z_dim=8,
        prior_kind="mog",
        sigma_rel=0.0,
        standardize=False,
        total_steps=25,
        loss="hinge",
        lr=0.016,
        d_lr_mult=0.02,
        betas=(0.0, 0.95),
        lr_schedule="exponential",
        lr_decay_rate=0.58,
        lr_decay_steps=100,
        prior_update="learned",
        prior_regularizer="none",
        prior_reg=0.0,
        prior_lr_mult=2.0,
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
        max_steps=25,
        router_class=GAILConditionalReconstruction,
        transport=_base_hybrid_kwargs(
            encoder_seed=streams.seed_for("init", component="feature_encoder", purpose="projection"),
            contraction_warmup_steps=1,
            contraction_ramp_steps=1,
            covariance_ema=0.5,
            feature_tolerance=3.0,
            rff_omegas=(1.0, 2.0),
        ),
        routing_generator=streams.generator("prior", component="routing", purpose="assignment", device=device),
        latent_generator=streams.generator("prior", component="latent", purpose="indices", device=device),
        penalty_generator=streams.generator("noise", component="penalty", purpose="training", device=device),
        noise_generator=streams.generator("noise", component="generator", purpose="output", device=device),
        prior_noise_generator=streams.generator("noise", component="prior", purpose="gaussian", device=device),
        model_generator=streams.generator("noise", component="models", purpose="stochastic_layers", device=device),
        eval_generator=streams.generator("eval", component="sampler", purpose="samples", device=device),
    )
    assert type(trainer.transport) is HybridCausalContractionPrior
    session = PairedOnlineSession(
        trainer,
        gen,
        critic,
        serving_generator=streams.generator("eval", component="serving", purpose="prediction", device=device),
    )

    d_ctxs: list[torch.Tensor] = []
    g_ctxs: list[tuple[int, torch.Tensor]] = []
    hd = critic.register_forward_pre_hook(lambda mod, _a: d_ctxs.append(mod.active_context.detach().clone()))
    hg = gen.register_forward_pre_hook(
        lambda mod, _a: g_ctxs.append((trainer.transport._phase, mod.active_context.detach().clone()))
    )
    saw_gate_grad = False
    try:
        # Feed 24 deterministic continuous (ctx, tgt) pairs (revisited across 2 passes of 12)
        # so assoc_updates > 16, quantization_ema > 0 -> cont_gate -> 1, and copy_gate trains!
        ramp = torch.linspace(-1.0, 1.0, 64, device=device).reshape(1, 1, 8, 8)
        rng_ctx = torch.Generator(device="cpu").manual_seed(123)
        base_ctxs = [torch.randn(1, 16, generator=rng_ctx).to(device) * 0.25 for _ in range(12)]
        base_tgts = [(0.15 + 0.06 * k + 0.15 * ramp * ((k % 3) - 1)).clamp(0.05, 0.95) for k in range(12)]
        for step_i in range(24):
            idx_k = step_i % 12
            ctx = base_ctxs[idx_k]
            tgt = base_tgts[idx_k]
            session.source(tgt)
            gen.set_context(ctx)
            critic.set_context(ctx)
            session.pending_context = ctx.clone()
            with streams.isolated_evaluation():
                pred = session.predict()
            assert streams.last_eval_audit["unintended_rng_deviations"] == 0
            assert pred.shape == (1, 1, 8, 8) and torch.isfinite(pred).all()
            d_ctxs.clear()
            g_ctxs.clear()
            stats = session.observe_target(tgt)
            assert torch.isfinite(stats["loss_g"]) and torch.isfinite(stats["loss_d"])
            # Critic D must ALWAYS see exact clean context
            for dc in d_ctxs:
                assert torch.allclose(dc, ctx, atol=1e-6)
            # Generator active_context restored strictly to ctx immediately after step
            assert torch.allclose(gen.active_context, ctx, atol=1e-6)
            for p in trainer.transport.copy_gate.parameters():
                if p.grad is not None and float(p.grad.abs().max().item()) > 0.0:
                    saw_gate_grad = True
    finally:
        hd.remove()
        hg.remove()

    assert saw_gate_grad, "StickBreakingCopyGate must receive finite nonzero grads in HybridCausalContractionPrior"
    assert int(trainer.transport.rff_writes.item()) == 24
    assert int(trainer.transport.self_feed_steps.item()) >= 1
    assert trainer.transport.diagnostics()["observation_state_retained"] is False
    assert trainer.transport.diagnostics()["target_retained"] is False

    # Aborted step leaves state untouched
    saved = deepcopy(trainer.transport.state_dict())
    with pytest.raises(RuntimeError, match="abort"):
        with trainer.transport.training_target(bars4_templates()[:1].to(device)):
            raise RuntimeError("abort")
    for key, val in trainer.transport.state_dict().items():
        if isinstance(val, torch.Tensor):
            assert torch.equal(val, saved[key])

    # isolated_session preserves 100% of state and 0 RNG deviations
    with streams.isolated_evaluation(), isolated_session(session):
        samples = trainer.sample(32, fixed_first_n=True)
    assert streams.last_eval_audit["unintended_rng_deviations"] == 0
    assert samples.shape == (32, 1, 8, 8) and torch.isfinite(samples).all()


def test_v4_hybrid_candidate_idea_json_schema():
    path = ROOT / "configs/forge/ideas/online-causal-contraction-v4-hybrid.json"
    assert path.is_file()
    spec = CandidateSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))
    validate_execution_policy(spec)
    assert spec.id == "online-causal-contraction-v4-hybrid"
    assert spec.technique == "GAIL-BCAP"
    assert spec.recipe_preset == "bcap_adam"
    assert spec.recipe_overrides["prior_update"] == "learned"
    assert spec.recipe_overrides["prior_reg"] == 0.0
    assert spec.recipe_overrides["prior_regularizer"] == "none"
    tr = spec.memory_policy["transport"]
    assert tr["router"] == "gail_conditional"
    assert tr["hybrid_contraction_prior"] is True
    assert tr["rff_d_k"] == 1536
    assert tr["rls_var_power"] == 2
    assert tr["rls_var_tau"] == pytest.approx(0.007)
    assert tr["contraction_mode"] == "clean_d_self_g"
    assert tr["contraction_warmup_steps"] == 20
    assert tr["release_bypass_on_continuous"] is True
