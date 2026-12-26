"""Tests for domain-agnostic batched VectorFeatureConditionalPrior and VectorGAILConditionalPrior."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from particlegan import GANTrainer, MoGParticlePrior, ParticlePrior, get_recipe
from particlegan.priors import ManipulatedPrior

from particlestream import (
    VectorFeatureConditionalPrior,
    VectorGAILConditionalPrior,
    VectorHybridCausalContractionPrior,
    get_stream_recipe,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_deterministic_semi_orthogonal_projection_both_z_dim_regimes_and_zero_rng():
    # Case 1: unjev-like z_dim <= flat_dim (128 <= 142) -> orthonormal rows (W @ W^T = I)
    base1 = MoGParticlePrior(1024, 128, sigma=0.05)
    rng_before = torch.get_rng_state()
    manip1 = VectorFeatureConditionalPrior(target_dim=142, context_dim=256)
    prior1 = ManipulatedPrior(base1, [manip1])
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert manip1.encoder.shape == (128, 142)
    eye_rows = manip1.encoder @ manip1.encoder.t()
    assert torch.allclose(eye_rows, torch.eye(128), atol=1e-5)

    # Case 2: z_dim > flat_dim (64 > 16) -> isometric orthonormal columns (W^T @ W = I)
    base2 = ParticlePrior(64, 64)
    manip2 = VectorFeatureConditionalPrior(target_dim=16, context_dim=0)
    _ = ManipulatedPrior(base2, [manip2])
    assert manip2.encoder.shape == (64, 16)
    eye_cols = manip2.encoder.t() @ manip2.encoder
    assert torch.allclose(eye_cols, torch.eye(16), atol=1e-5)
    x = torch.randn(4, 16)
    encoded = manip2.encode(x)
    assert encoded.shape == (4, 64)
    assert torch.allclose(
        torch.linalg.vector_norm(encoded, dim=1),
        manip2.feature_scale * torch.linalg.vector_norm(x, dim=1),
        atol=1e-5,
    )

    # Same seed yields bit-identical encoder regardless of prior state.
    manip1_b = VectorFeatureConditionalPrior(target_dim=142, context_dim=256, encoder_seed=0)
    _ = ManipulatedPrior(ParticlePrior(1024, 128), [manip1_b])
    assert torch.equal(manip1.encoder, manip1_b.encoder)
    assert prior1.transforms_codes and prior1.additive_transforms


@pytest.mark.parametrize("loss_name", ("mse", "l1", "binary_cross_entropy", "none"))
def test_vector_feature_prior_all_losses_arbitrary_shapes_and_phases(loss_name):
    base = MoGParticlePrior(128, 32, sigma=0.05)
    manip = VectorFeatureConditionalPrior(
        target_dim=None,  # lazy sizing from [B, 3, 5]
        context_dim=16,
        reconstruction_loss=loss_name,
        reconstruction_weight=2.0,
    )
    prior = ManipulatedPrior(base, [manip])
    gen = torch.Generator().manual_seed(11)

    target = torch.rand(4, 3, 5, generator=gen)
    ctx = torch.randn(4, 16, generator=gen)

    with manip.training_target(target, ctx):
        # Phase 1: critic draw (no history yet -> base prior codes)
        z_d, idx_d = prior.sample(4, generator=gen)
        assert z_d.shape == (4, 32) and idx_d.shape == (4,)

        # Phase 2: generator posterior -> shifted to encoded current target + perturbation
        z_g, idx_g = prior.sample(4, generator=gen)
        expected_feat = manip.encode(target)
        # Since MoG adds perturbation, check mean shift direction matches expected_feat roughly
        assert z_g.shape == (4, 32)
        assert torch.allclose(z_g - (base(idx_g, eps=torch.zeros_like(z_g)) - base.means()[idx_g]), expected_feat, atol=0.5)

        raw_fake = torch.randn(4, 3, 5, requires_grad=True)
        fake_g = torch.sigmoid(raw_fake)
        reg = prior.regularize(base.z[idx_g], sampled_codes=z_g, indices=idx_g, generated=fake_g)
        assert reg.ndim == 0 and torch.isfinite(reg)
        if loss_name != "none":
            reg.backward()
            assert raw_fake.grad is not None and torch.isfinite(raw_fake.grad).all()
        else:
            assert float(reg.item()) == 0.0

    # Pending observation state must never leak outside training_target.
    assert manip.diagnostics()["observation_state_retained"] is False
    assert int(manip.feature_count.item()) >= 1
    assert int(manip.context_count.item()) >= 1

    # Serving works both with scoped eval_context and unconditionally (preview/artifacts fallback).
    with manip.eval_context(ctx[:1]):
        z_eval, _ = prior.sample(6, generator=gen)
        assert z_eval.shape == (6, 32) and torch.isfinite(z_eval).all()
    z_uncond, _ = prior.sample(6, generator=gen)
    assert z_uncond.shape == (6, 32) and torch.isfinite(z_uncond).all()


def test_explicit_phase_control_and_cleanup_on_exception():
    base = ParticlePrior(32, 16)
    manip = VectorFeatureConditionalPrior(target_dim=20, context_dim=8)
    prior = ManipulatedPrior(base, [manip])
    target = torch.randn(2, 20)
    ctx = torch.randn(2, 8)

    with manip.training_target(target, ctx):
        with manip.phase("critic"):
            z_d1, idx_d1 = prior.sample(2)
            z_d2, idx_d2 = prior.sample(2)
            assert torch.allclose(z_d1, base.z[idx_d1])
            assert torch.allclose(z_d2, base.z[idx_d2])
        with manip.phase("generator"):
            z_g, _ = prior.sample(2)
            assert torch.allclose(z_g, manip.encode(target), atol=1e-6)

    with pytest.raises(RuntimeError, match="boom"):
        with manip.training_target(target, ctx):
            raise RuntimeError("boom")
    assert manip.diagnostics()["observation_state_retained"] is False


@pytest.mark.parametrize("target_dim,z_dim", [(142, 128), (19, 17), (16, 64)])
def test_projection_is_bit_identical_across_uneven_shards(target_dim, z_dim):
    manip = VectorFeatureConditionalPrior(target_dim=target_dim, target_center=0.5)
    _ = ManipulatedPrior(ParticlePrior(64, z_dim), [manip])
    targets = torch.randn(9, target_dim, generator=torch.Generator().manual_seed(0))
    together = manip.encode(targets)
    for size in (1, 2, 4, 7):
        gathered = torch.cat([manip.encode(shard) for shard in targets.split(size)])
        assert torch.equal(gathered, together)


def test_commit_observations_exact_multi_rank_all_gather_parity():
    torch.manual_seed(0)
    B_local = 4
    B_global = 2 * B_local
    target_dim, z_dim, ctx_dim, n_particles = 142, 128, 256, 1024

    def make_pair():
        base = ParticlePrior(n_particles, z_dim)
        manip = VectorGAILConditionalPrior(
            target_dim=target_dim,
            context_dim=ctx_dim,
            assoc_ridge=0.05,
            assoc_forgetting=0.99,
            feature_tolerance=0.15,
            context_tolerance=0.25,
        )
        _ = ManipulatedPrior(base, [manip])
        return manip

    single = make_pair()
    rank0 = make_pair()
    rank1 = make_pair()

    gen = torch.Generator().manual_seed(2026)
    for _ in range(5):
        targets = torch.randn(B_global, target_dim, generator=gen)
        contexts = torch.randn(B_global, ctx_dim, generator=gen)

        # Single-rank step with full batch B=8
        with single.training_target(targets, contexts, auto_commit=True):
            pass

        # Two ranks with B_local=4 each, auto_commit=False + simulated all_gather
        with rank0.training_target(targets[:B_local], contexts[:B_local], auto_commit=False):
            c0, f0 = rank0.extract_pending_observations()
        with rank1.training_target(targets[B_local:], contexts[B_local:], auto_commit=False):
            c1, f1 = rank1.extract_pending_observations()

        gathered_c = torch.cat([c0, c1], dim=0)
        gathered_f = torch.cat([f0, f1], dim=0)
        rank0.commit_observations(gathered_c, gathered_f)
        rank1.commit_observations(gathered_c, gathered_f)

    for peer in (rank0, rank1):
        assert torch.equal(peer.feature_count, single.feature_count)
        assert torch.equal(peer.context_count, single.context_count)
        assert torch.equal(peer.assignment_updates, single.assignment_updates)
        assert torch.equal(peer.assoc_updates, single.assoc_updates)
        assert torch.equal(peer.feature_visits, single.feature_visits)
        assert torch.equal(peer.context_visits, single.context_visits)
        assert torch.equal(peer.context_outcomes, single.context_outcomes)
        assert torch.equal(peer.feature_centroids, single.feature_centroids)
        assert torch.equal(peer.context_keys, single.context_keys)
        assert torch.allclose(peer.assoc_weights, single.assoc_weights, atol=1e-12)
        assert torch.allclose(peer.assoc_cov_inv, single.assoc_cov_inv, atol=1e-12)


def test_woodbury_batch_rls_matches_sequential_sherman_morrison():
    gen = torch.Generator().manual_seed(55)
    z_dim, ctx_dim = 16, 12
    m_batch = VectorGAILConditionalPrior(target_dim=20, context_dim=ctx_dim, assoc_ridge=0.05, assoc_forgetting=1.0)
    m_seq = VectorGAILConditionalPrior(target_dim=20, context_dim=ctx_dim, assoc_ridge=0.05, assoc_forgetting=1.0)
    _ = ManipulatedPrior(ParticlePrior(64, z_dim), [m_batch])
    _ = ManipulatedPrior(ParticlePrior(64, z_dim), [m_seq])

    ctxs = torch.randn(10, ctx_dim, generator=gen)
    feats = torch.randn(10, z_dim, generator=gen)

    m_batch.commit_observations(ctxs, feats)
    for i in range(10):
        m_seq.commit_observations(ctxs[i : i + 1], feats[i : i + 1])

    assert torch.allclose(m_batch.assoc_weights, m_seq.assoc_weights, atol=1e-10)
    assert torch.allclose(m_batch.assoc_cov_inv, m_seq.assoc_cov_inv, atol=1e-10)


def test_federated_merge_stats_state_all_three_modes_and_exact_rls_merge():
    gen = torch.Generator().manual_seed(77)
    z_dim, ctx_dim, n_p = 12, 8, 64

    def build():
        m = VectorGAILConditionalPrior(
            target_dim=16,
            context_dim=ctx_dim,
            feature_tolerance=0.5,
            context_tolerance=0.5,
            assoc_ridge=0.1,
            assoc_forgetting=1.0,
        )
        _ = ManipulatedPrior(ParticlePrior(n_p, z_dim), [m])
        return m

    island_a = build()
    island_b = build()
    combined = build()

    # Exact linear ground truth + clustered features for visit-weighted merge verification.
    true_w = torch.randn(z_dim, ctx_dim + 1, generator=gen)
    ctx_a = torch.randn(12, ctx_dim, generator=gen)
    aug_a = torch.cat([ctx_a, torch.ones(12, 1)], dim=1)
    feat_a = aug_a @ true_w.t()

    ctx_b = torch.randn(10, ctx_dim, generator=gen)
    aug_b = torch.cat([ctx_b, torch.ones(10, 1)], dim=1)
    feat_b = aug_b @ true_w.t()

    island_a.commit_observations(ctx_a, feat_a)
    island_b.commit_observations(ctx_b, feat_b)
    combined.commit_observations(torch.cat([ctx_a, ctx_b], dim=0), torch.cat([feat_a, feat_b], dim=0))

    stats_a = island_a.export_stats_state()
    stats_b = island_b.export_stats_state()

    # 1. mode="local" leaves island_a untouched
    local_copy = build()
    local_copy.merge_stats_state(stats_a, mode="master")
    before_local = local_copy.export_stats_state()
    local_copy.merge_stats_state(stats_b, mode="local")
    after_local = local_copy.export_stats_state()
    assert after_local["feature_count"] == before_local["feature_count"]
    assert torch.equal(after_local["assoc_weights"], before_local["assoc_weights"])

    # 2. mode="master" overwrites with peer stats exactly
    master_copy = build()
    master_copy.merge_stats_state(stats_a, mode="master")
    master_copy.merge_stats_state(stats_b, mode="master")
    assert int(master_copy.feature_count.item()) == stats_b["feature_count"]
    assert int(master_copy.context_count.item()) == stats_b["context_count"]
    assert int(master_copy.assoc_updates.item()) == stats_b["assoc_updates"]
    assert torch.allclose(master_copy.assoc_weights, stats_b["assoc_weights"], atol=1e-12)
    assert torch.allclose(master_copy.assoc_cov_inv, stats_b["assoc_cov_inv"], atol=1e-12)

    # 3. mode="merge" preserves total visit mass and recovers exact combined RLS weights/covariance
    merged = build()
    merged.merge_stats_state(stats_a, mode="master")
    merged.merge_stats_state(stats_b, mode="merge")
    assert int(merged.feature_visits.sum().item()) == 22
    assert int(merged.context_visits.sum().item()) == 22
    assert int(merged.context_outcomes.sum().item()) == 22
    assert int(merged.assoc_updates.item()) == 22
    assert torch.allclose(merged.assoc_weights, combined.assoc_weights, atol=1e-10)
    assert torch.allclose(merged.assoc_cov_inv, combined.assoc_cov_inv, atol=1e-10)

    # Verify exact visit-weighted centroid averaging when both islands observe the same cluster.
    c1 = build()
    c2 = build()
    c1.commit_observations(torch.zeros(3, ctx_dim), torch.full((3, z_dim), 1.0))
    c2.commit_observations(torch.zeros(1, ctx_dim), torch.full((1, z_dim), 1.1))
    c1.merge_stats_state(c2.export_stats_state(), mode="merge")
    assert int(c1.feature_count.item()) == 1
    assert int(c1.feature_visits[0].item()) == 4
    expected_mean = (3.0 * 1.0 + 1.0 * 1.1) / 4.0
    assert torch.allclose(c1.feature_centroids[0], torch.full((z_dim,), expected_mean), atol=1e-6)


def test_gail_per_slot_return_trace_resets_and_style_bonus_and_rls_extrapolation():
    base = ParticlePrior(64, 16)
    manip = VectorGAILConditionalPrior(
        target_dim=20,
        context_dim=8,
        reconstruction_weight=5.0,
        style_bonus_weight=0.2,
        return_discount=0.9,
        advantage_scale=0.25,
        assoc_ridge=0.05,
        assoc_blend_scale=0.25,
        assoc_max_blend=1.0,
    )
    prior = ManipulatedPrior(base, [manip])

    gen = torch.Generator().manual_seed(3)
    for step in range(4):
        target = torch.randn(4, 20, generator=gen)
        ctx = torch.randn(4, 8, generator=gen)
        reset = torch.tensor([False, step == 3, False, False])
        with manip.training_target(target, ctx, episode_reset=reset):
            if step == 3:
                # Reset slot 1 must have zeroed slot_gail_updates and advantage gain == 1.0 immediately.
                assert int(manip.slot_gail_updates[1].item()) == 0
                assert int(manip.slot_gail_updates[0].item()) == 3
                gains = manip._causal_advantage_gain(4)
                assert float(gains[1].item()) == pytest.approx(1.0)
            _, _ = prior.sample(4, generator=gen)
            z_g, idx_g = prior.sample(4, generator=gen)
            fake_g = target + 0.1 * torch.randn(4, 20, generator=gen)
            fake_g.requires_grad_(True)
            logits = torch.randn(4, 1, generator=gen, requires_grad=True)
            reg = prior.regularize(base.z[idx_g], sampled_codes=z_g, indices=idx_g, generated=fake_g, logits=logits)
            reg.backward()
            assert fake_g.grad is not None and torch.isfinite(fake_g.grad).all()
            assert logits.grad is not None and torch.isfinite(logits.grad).all()

    assert int(manip.slot_gail_updates[0].item()) == 4
    assert int(manip.slot_gail_updates[1].item()) == 1  # reset at step 3, then 1 update committed
    assert int(manip.gail_updates.item()) == 4

    # Out-of-bucket context triggers RLS extrapolation cleanly.
    far_ctx = torch.full((3, 8), 5.0)
    with manip.eval_context(far_ctx):
        z_far, _ = prior.sample(3, generator=gen)
        assert z_far.shape == (3, 16) and torch.isfinite(z_far).all()


def test_checkpoint_state_dict_roundtrip_including_lazy_buffers():
    base1 = MoGParticlePrior(64, 32, sigma=0.05)
    m1 = VectorGAILConditionalPrior(target_dim=None, context_dim=12)
    p1 = ManipulatedPrior(base1, [m1])

    target = torch.randn(3, 5, 4)  # flat_dim = 20
    ctx = torch.randn(3, 12)
    with m1.training_target(target, ctx):
        p1.sample(3)
        z_g, idx_g = p1.sample(3)
        p1.regularize(base1.z[idx_g], sampled_codes=z_g, indices=idx_g, generated=target.clone(), logits=torch.zeros(3, 1))

    saved = p1.state_dict()

    # Load into two fresh ManipulatedPrior instances to verify state_dict is not mutated.
    saved_keys_before = set(saved.keys())
    for _ in range(2):
        base2 = MoGParticlePrior(64, 32, sigma=0.05)
        m2 = VectorGAILConditionalPrior(target_dim=None, context_dim=12)
        p2 = ManipulatedPrior(base2, [m2])
        p2.load_state_dict(saved, strict=True)
        assert torch.equal(m2.encoder, m1.encoder)
        assert torch.equal(m2.feature_centroids, m1.feature_centroids)
        assert torch.equal(m2.return_trace, m1.return_trace)
        assert torch.equal(m2.assoc_weights, m1.assoc_weights)
    assert set(saved.keys()) == saved_keys_before

    # Config mismatch must fail closed via PriorManipulator extra_state provenance.
    m_bad = VectorGAILConditionalPrior(target_dim=None, context_dim=12, style_bonus_weight=0.5)
    p_bad = ManipulatedPrior(MoGParticlePrior(64, 32, sigma=0.05), [m_bad])
    with pytest.raises(ValueError, match="configuration mismatch"):
        p_bad.load_state_dict(saved, strict=True)


def test_unconditional_context_dim_zero_and_gail_hinge_cancel_linear_gan():
    base_a = ParticlePrior(32, 16)
    base_b = ParticlePrior(32, 16)
    m_a = VectorGAILConditionalPrior(
        target_dim=None,
        context_dim=0,
        reconstruction_weight=4.0,
        cancel_linear_gan=True,
        style_bonus_weight=0.15,
    )
    m_b = VectorGAILConditionalPrior(
        target_dim=None,
        context_dim=0,
        reconstruction_weight=4.0,
        cancel_linear_gan=True,
        style_bonus_weight=0.15,
    )
    p_a = ManipulatedPrior(base_a, [m_a])
    p_b = ManipulatedPrior(base_b, [m_b])

    t_a = torch.randn(3, 10)
    t_b = torch.randn(2, 10)
    with m_a.training_target(t_a):
        p_a.sample(3)
        z_g, idx_g = p_a.sample(3)
        logits = torch.randn(3, 1, requires_grad=True)
        loss = p_a.regularize(base_a.z[idx_g], sampled_codes=z_g, indices=idx_g, generated=t_a.clone(), logits=logits)
        loss.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
    with m_b.training_target(t_b):
        p_b.sample(2)
        z_g2, idx_g2 = p_b.sample(2)
        p_b.regularize(base_b.z[idx_g2], sampled_codes=z_g2, indices=idx_g2, generated=t_b.clone(), logits=torch.zeros(2, 1))

    m_a.merge_stats_state(m_b.export_stats_state(), mode="merge")
    assert int(m_a.context_count.item()) == 1
    assert int(m_a.context_visits[0].item()) == 5
    assert int(m_a.feature_visits.sum().item()) == 5
    z_eval, _ = p_a.sample(4)
    assert z_eval.shape == (4, 16) and torch.isfinite(z_eval).all()


@pytest.mark.parametrize("preset", ["feature_prior", "gail_core"])
def test_single_arrival_unified_v22_trainer_with_stream_prior(preset):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        stream = get_stream_recipe(preset)
        assert stream.base_recipe == "unified_v22"
        recipe = get_recipe(stream.base_recipe, batch_size=1, total_steps=3,
                            z_dim=8, num_particles=32, prior_kind="mog")
        assert recipe.effective_critic_formulation == "unified_v22"
        manip = stream.make_prior_manipulator(target_dim=16, context_dim=8)
        prior = ManipulatedPrior(recipe.make_prior(), [manip])
        gen = nn.Sequential(nn.Linear(8, 32), nn.LeakyReLU(0.2), nn.Linear(32, 16))
        disc = nn.Sequential(nn.Linear(16, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1))
        trainer = GANTrainer(recipe, gen, disc, prior=prior, seed=0)
        for _ in range(recipe.total_steps):
            real, context = torch.randn(1, 16), torch.randn(1, 8)
            with manip.training_target(real, context):
                stats = trainer.step(real)
            assert stats["prior_manipulation"] is not None
            assert torch.isfinite(stats["loss_g"]) and torch.isfinite(stats["loss_d"])
            assert not manip.diagnostics()["observation_state_retained"]
        assert manip.assignment_updates.item() == recipe.total_steps
        with manip.eval_context(context):
            sample = trainer.sample(1)
        assert sample.shape == real.shape and torch.isfinite(sample).all()


def test_live_particlegan_gantrainer_integration_unjev_dimensions():
    torch.manual_seed(0)
    target_dim, z_dim, ctx_dim, n_particles, batch_size = 142, 128, 256, 1024, 4

    gen_net = nn.Sequential(nn.Linear(z_dim, 64), nn.SiLU(), nn.Linear(64, target_dim))
    disc_net = nn.Sequential(nn.Linear(target_dim, 64), nn.SiLU(), nn.Linear(64, 1))
    base_prior = MoGParticlePrior(n_particles, z_dim, sigma=0.05)
    manip = VectorGAILConditionalPrior(
        target_dim=target_dim,
        context_dim=ctx_dim,
        reconstruction_weight=5.0,
        reconstruction_loss="mse",
        style_bonus_weight=0.1,
    )
    prior = ManipulatedPrior(base_prior, [manip])

    recipe = get_recipe(
        "bcap_adam",
        batch_size=batch_size,
        total_steps=4,
        z_dim=z_dim,
        num_particles=n_particles,
        prior_kind="mog",
    )
    trainer = GANTrainer(recipe, gen_net, disc_net, prior=prior)

    for step in range(3):
        real = torch.randn(batch_size, target_dim)
        ctx = torch.randn(batch_size, ctx_dim)
        reset = torch.tensor([step == 2, False, False, False])
        with manip.training_target(real, ctx, episode_reset=reset):
            stats = trainer.step(real)
        assert stats["prior_manipulation"] is not None
        assert torch.isfinite(torch.tensor(float(stats["loss_g"])))
        assert torch.isfinite(torch.tensor(float(stats["loss_d"])))

    assert int(manip.assignment_updates.item()) == 3 * batch_size
    assert int(manip.assoc_updates.item()) == 3 * batch_size
    with manip.eval_context(torch.randn(2, ctx_dim)):
        samples = trainer.sample(2)
    assert samples.shape == (2, target_dim)
    assert torch.isfinite(samples).all()


def test_vector_hybrid_prior_unbounded_recall_variance_gate_and_image_clamp():
    torch.manual_seed(0)
    z_dim, ctx_dim, target_dim = 16, 8, 12
    manip = VectorHybridCausalContractionPrior(
        target_dim=target_dim,
        context_dim=ctx_dim,
        rff_d_k=64,
        rff_omegas=(3.5, 4.0),
        rls_var_tau=0.007,
        rls_var_power=2,
        rls_clamp_recall=False,
        reconstruction_loss="mse",
    )
    assert manip._fwad_path_is_attn_free is True
    assert manip.reconstruction_loss == "mse"
    assert manip.rls_clamp_recall is False
    prior = ManipulatedPrior(MoGParticlePrior(64, z_dim, sigma=0.025), [manip])

    # Unbounded vector target far outside [0, 1] recalls accurately without clamping.
    ctx_det = torch.tensor([[0.7, -0.4, 0.5, 0.2, -0.8, 0.3, 0.6, -0.1]])
    tgt_det = torch.linspace(-25.0, 30.0, target_dim).unsqueeze(0)
    feat_det = manip.encode(tgt_det)
    manip.commit_observations(ctx_det, feat_det, targets=tgt_det)
    rec, hit, h_gate = manip.recall_for_context(ctx_det)
    assert (hit > 0.90).all()
    assert (h_gate > 0.90).all()
    assert torch.allclose(rec[:, 0], tgt_det, atol=0.5)
    assert torch.allclose(rec[:, 1], tgt_det, atol=0.5)

    # Stochastic bimodal fork at a second context triggers quadratic variance gating -> hit -> 0.
    ctx_fork = torch.tensor([[-0.9, 0.8, -0.6, 0.5, 0.7, -0.4, -0.3, 0.9]])
    tgt_left = torch.full((1, target_dim), 4.0)
    tgt_right = torch.full((1, target_dim), -4.0)
    for k in range(8):
        t_cur = tgt_left if k % 2 == 0 else tgt_right
        manip.commit_observations(ctx_fork, manip.encode(t_cur), targets=t_cur)
    _, hit_fork, h_gate_fork = manip.recall_for_context(ctx_fork)
    assert (hit_fork < 0.05).all(), f"Expected quadratic variance gate to suppress bimodal fork hit, got {hit_fork}"
    assert float(h_gate_fork.max().item()) == 0.0
    # On zero h_gate, postprocess_generated returns bit-exact p_head.
    probe = torch.randn(4, target_dim)
    with manip.eval_context(ctx_fork):
        assert torch.equal(prior.postprocess_generated(probe), probe)

    # Image-like [0, 1] opt-in: binary_cross_entropy + target_center=0.5 + rls_clamp_recall=True.
    manip_img = VectorHybridCausalContractionPrior(
        target_dim=target_dim,
        context_dim=ctx_dim,
        rff_d_k=64,
        reconstruction_loss="binary_cross_entropy",
        target_center=0.5,
        rls_clamp_recall=True,
    )
    _ = ManipulatedPrior(MoGParticlePrior(32, z_dim, sigma=0.025), [manip_img])
    tgt_img = torch.rand(2, target_dim)
    ctx_img = torch.randn(2, ctx_dim)
    manip_img.commit_observations(ctx_img, manip_img.encode(tgt_img), targets=tgt_img)
    rec_img, _, _ = manip_img.recall_for_context(ctx_img)
    assert bool(((rec_img >= 0.0) & (rec_img <= 1.0)).all())

    # context_dim=0 and disable_memory=True yield bit-exact pass-through.
    manip_c0 = VectorHybridCausalContractionPrior(target_dim=target_dim, context_dim=0, rff_d_k=32)
    prior_c0 = ManipulatedPrior(ParticlePrior(16, z_dim), [manip_c0])
    assert torch.equal(prior_c0.postprocess_generated(probe), probe)

    manip_off = VectorHybridCausalContractionPrior(
        target_dim=target_dim, context_dim=ctx_dim, rff_d_k=32, disable_memory=True
    )
    prior_off = ManipulatedPrior(ParticlePrior(16, z_dim), [manip_off])
    manip_off.commit_observations(ctx_det, manip_off.encode(tgt_det), targets=tgt_det)
    with manip_off.eval_context(ctx_det):
        assert torch.equal(prior_off.postprocess_generated(probe), probe)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch_size", [1, 4])
def test_vector_hybrid_prior_gantrainer_smoke_cpu_and_cuda_batched_and_b1(device, batch_size):
    torch.manual_seed(0)
    target_dim, z_dim, ctx_dim = 12, 8, 6
    stream = get_stream_recipe(
        "hybrid_causal_contraction",
        rff_d_k=64,
        contraction_warmup_steps=1,
        contraction_ramp_steps=1,
        contraction_period=2,
        contraction_phases=(1,),
        contraction_max_p_self=1.0,
    )
    recipe = get_recipe(
        stream.base_recipe,
        batch_size=batch_size,
        total_steps=6,
        z_dim=z_dim,
        num_particles=32,
        prior_kind="mog",
        **dict(stream.particlegan_overrides),
    )
    manip = stream.make_prior_manipulator(target_dim=None, context_dim=ctx_dim)  # lazy target_dim=None!
    assert isinstance(manip, VectorHybridCausalContractionPrior)
    prior = ManipulatedPrior(recipe.make_prior().to(device), [manip])

    gen = nn.Sequential(nn.Linear(z_dim, 32), nn.SiLU(), nn.Linear(32, target_dim)).to(device)
    disc = nn.Sequential(nn.Linear(target_dim, 32), nn.SiLU(), nn.Linear(32, 1)).to(device)
    trainer = GANTrainer(recipe, gen, disc, prior=prior, seed=0)
    assert trainer._prior_penalty is True
    assert trainer._postprocesses is True

    opt_g_ids = {id(p) for grp in trainer.opt_g.param_groups for p in grp["params"]}
    assert manip.copy_gate is not None
    for p in manip.copy_gate.parameters():
        assert id(p) in opt_g_ids

    gate_w_before = manip.copy_gate.copy_gate.weight.detach().clone()

    base_ctx = torch.randn(batch_size, ctx_dim, device=device)
    base_real = torch.randn(batch_size, target_dim, device=device) * 5.0  # unbounded targets!

    for step in range(recipe.total_steps):
        c_t = base_ctx if step % 2 == 0 else -base_ctx
        x_t = base_real if step % 2 == 0 else -base_real
        reset = torch.zeros(batch_size, dtype=torch.bool, device=device)
        if step == 4:
            reset[0] = True
        with manip.training_target(x_t, c_t, episode_reset=reset):
            with manip.phase("critic"):
                assert torch.allclose(manip.active_context(), c_t.clamp(-manip.context_clip, manip.context_clip))
            manip.set_phase(None)
            stats = trainer.step(x_t)
        assert stats["prior_manipulation"] is not None
        assert torch.isfinite(stats["loss_g"]) and torch.isfinite(stats["loss_d"])
        assert manip.diagnostics()["observation_state_retained"] is False

    assert int(manip.assignment_updates.item()) == recipe.total_steps * batch_size
    assert int(manip.rff_writes.item()) == recipe.total_steps * batch_size
    assert int(manip.self_feed_steps.item()) >= 1
    assert not torch.equal(gate_w_before, manip.copy_gate.copy_gate.weight)

    # Read-only eval at B=1 and B=8 leaves RLS buffers bit-identical.
    manip.eval()
    rls_s_snap = [s.clone() for s in manip._rls_s]
    rls_p_snap = [getattr(manip, f"rls_p_{h}").clone() for h in range(manip.num_heads)]
    with manip.eval_context(base_ctx[:1]):
        s1 = trainer.sample(1)
        s8 = trainer.sample(8)
    assert s1.shape == (1, target_dim) and torch.isfinite(s1).all()
    assert s8.shape == (8, target_dim) and torch.isfinite(s8).all()
    for a, b in zip(rls_s_snap, manip._rls_s):
        assert torch.equal(a, b)
    for h, snap in enumerate(rls_p_snap):
        assert torch.equal(snap, getattr(manip, f"rls_p_{h}"))


def test_vector_hybrid_prior_state_dict_and_federated_merge_stats_state():
    torch.manual_seed(17)
    z_dim, ctx_dim, target_dim = 8, 6, 10

    def make_hybrid(target_dim_arg=target_dim):
        base = MoGParticlePrior(32, z_dim, sigma=0.025)
        m = VectorHybridCausalContractionPrior(
            target_dim=target_dim_arg,
            context_dim=ctx_dim,
            rff_d_k=64,
            rff_gamma=1.0,
            rls_var_tau=0.007,
            rls_var_power=2,
        )
        p = ManipulatedPrior(base, [m])
        return p, m

    p1, m1 = make_hybrid(target_dim_arg=None)  # lazy sizing
    ctx_a = torch.tensor([[1.0, 0.0, -0.5, 0.3, 0.8, -0.2]])
    tgt_a = torch.linspace(-5.0, 5.0, target_dim).unsqueeze(0)
    with m1.training_target(tgt_a, ctx_a):
        p1.sample(1)
        p1.postprocess_generated(torch.zeros(1, target_dim))
        z_g, idx_g = p1.sample(1)
        p1.postprocess_generated(tgt_a.clone())
        p1.regularize(p1.base.z[idx_g], sampled_codes=z_g, indices=idx_g, generated=tgt_a.clone(), logits=torch.zeros(1, 1))

    # Strict state_dict roundtrip including lazy _rls_s & drift tensors.
    sd = p1.state_dict()
    p2, m2 = make_hybrid(target_dim_arg=None)
    p2.load_state_dict(sd, strict=True)
    assert m2._resolved_target_dim == target_dim
    assert int(m2.rff_writes.item()) == 1
    for a, b in zip(m1._rls_s, m2._rls_s):
        assert torch.equal(a, b)
    assert torch.equal(m2.rls_p_0, m1.rls_p_0)

    # Config mismatch rejected via extra_state provenance.
    m_bad = VectorHybridCausalContractionPrior(target_dim=None, context_dim=ctx_dim, rff_d_k=32)
    p_bad = ManipulatedPrior(MoGParticlePrior(32, z_dim, sigma=0.025), [m_bad])
    with pytest.raises(ValueError, match="configuration mismatch"):
        p_bad.load_state_dict(sd, strict=True)

    # Federated export / merge across disjoint contexts ("local", "merge", "master").
    _, m_peer = make_hybrid(target_dim_arg=target_dim)
    ctx_b = torch.tensor([[-0.9, 0.8, 0.7, -0.6, -0.4, 0.5]])
    tgt_b = torch.linspace(10.0, -2.0, target_dim).unsqueeze(0)
    m_peer.commit_observations(ctx_b, m_peer.encode(tgt_b), targets=tgt_b)
    peer_stats = m_peer.export_stats_state()

    s0_before = m2._rls_s[0].clone()
    m2.merge_stats_state(peer_stats, mode="local")
    assert torch.equal(m2._rls_s[0], s0_before)

    m2.merge_stats_state(peer_stats, mode="merge")
    assert int(m2.rff_writes.item()) == 2
    rec_a, hit_a, _ = m2.recall_for_context(ctx_a)
    rec_b, hit_b, _ = m2.recall_for_context(ctx_b)
    assert (hit_a > 0.85).all() and (hit_b > 0.85).all()
    assert torch.allclose(rec_a[:, 0], tgt_a, atol=0.5)
    assert torch.allclose(rec_b[:, 0], tgt_b, atol=0.5)

    m2.merge_stats_state(peer_stats, mode="master")
    assert int(m2.rff_writes.item()) == 1
    assert torch.allclose(m2._rls_s[0], m_peer._rls_s[0], atol=1e-6)
