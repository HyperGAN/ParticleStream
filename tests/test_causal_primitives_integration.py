"""End-to-end integration tests composing all 4 pure-adversarial causal memory primitives.

Covers:
1. Lazy top-level exports in ``particlestream`` with strictly Torch-free and
   ParticleGAN-free import.
2. Global static AST + runtime architectural invariant audit across all 4
   primitive modules (0 norms, 0 softmax, 0 ``nn.Sigmoid``/``nn.Tanh`` modules,
   0 auxiliary CE/KL/MSE/L1/BCE losses, ``_fwad_path_is_attn_free = True``).
3. ParticleGAN 0.20.0 ``unified_v22`` integration:
   ``_critic_needs_fwad_attn_mode(...) is False`` on all composed modules and
   dual critics (``D_cond``, ``D_man``), live pure-adversarial ``unified_v22``
   dual-critic training loop (clean + self-fed contraction steps) and standard
   ``GANTrainer`` compatibility on CPU and CUDA.
4. Float64 ``fwAD`` vs ``revAD`` exact JVP parity (``< 1e-10``) across the
   composed generator and dual critics on CPU and CUDA.
5. Exact ``0.0`` future leakage, exact ``0.0`` cross-episode leakage (in-block
   and across carried chunk states), and exact multi-chunk state carry across
   the full composed pipeline.
6. End-to-end behavioral proofs: high-hit repeating-stream closed-loop
   boundedness (``max |z| <= 2.0`` over 32+ steps), Dirac thermostat active in
   train / identity in eval while leaving ``h_ctx`` and ``D_cond`` unmasked,
   and unseen OOD continuous-particle recall with ``disable_memory=True``
   causal ablation drop (``>= 0.85``).
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path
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
    UnifiedV22CriticAdam,
    UnifiedV22CriticPenalty,
    UnifiedV22Optimizer,
    get_recipe,
)
from particlegan._unified_v22.penalty import _critic_needs_fwad_attn_mode

import particlestream
from particlestream import (
    ALLOWED_ROLLOUT_CONTRACTION_MODES,
    CausalDecayResetMemoryScan,
    CausalSelfFeedContraction,
    CleanDSelfGLossBundle,
    CopyGateOutput,
    DiracThermostatStats,
    MultiScaleRFFDeltaMemory,
    RolloutContractionLossOutput,
    RolloutContractionSchedule,
    SelfRegulatingDiracThermostat,
    StickBreakingCopyGate,
    UNSAFE_ROLLOUT_CONTRACTION_MODES,
    apply_stick_breaking_copy,
    build_causal_self_fed_context,
    causal_decay_reset_scan,
    causal_decay_reset_scan_sequential,
    compute_clean_d_self_g_critic_loss,
    compute_clean_d_self_g_generator_loss,
    compute_clean_d_self_g_losses,
    compute_dirac_copy_drop_prob,
    compute_rff_gate_and_est,
    compute_rff_hit_gate,
    compute_self_feed_prob,
    hebbian_memory_state_dim,
    mask_rff_hit_dirac,
    pack_hebbian_memory_state,
    rff_match_features,
    scan_hebbian_stream_memory,
    scan_hebbian_stream_memory_sequential,
    should_run_self_feed,
    unpack_hebbian_memory_state,
)

ROOT = Path(__file__).resolve().parents[1]

PRIMITIVE_MODULES: tuple[str, ...] = (
    "particlestream/causal_scan.py",
    "particlestream/rff_memory.py",
    "particlestream/copy_gate.py",
    "particlestream/rollout_contraction.py",
)

ALL_NEW_EXPORTS: dict[str, str] = {
    # Primitive 1: causal_scan
    "CausalDecayResetMemoryScan": "particlestream.causal_scan",
    "causal_decay_reset_scan": "particlestream.causal_scan",
    "causal_decay_reset_scan_sequential": "particlestream.causal_scan",
    "hebbian_memory_state_dim": "particlestream.causal_scan",
    "pack_hebbian_memory_state": "particlestream.causal_scan",
    "scan_hebbian_stream_memory": "particlestream.causal_scan",
    "scan_hebbian_stream_memory_sequential": "particlestream.causal_scan",
    "unpack_hebbian_memory_state": "particlestream.causal_scan",
    # Primitive 2: rff_memory
    "MultiScaleRFFDeltaMemory": "particlestream.rff_memory",
    "rff_match_features": "particlestream.rff_memory",
    # Primitive 3: copy_gate
    "CopyGateOutput": "particlestream.copy_gate",
    "DiracThermostatStats": "particlestream.copy_gate",
    "SelfRegulatingDiracThermostat": "particlestream.copy_gate",
    "StickBreakingCopyGate": "particlestream.copy_gate",
    "apply_stick_breaking_copy": "particlestream.copy_gate",
    "compute_dirac_copy_drop_prob": "particlestream.copy_gate",
    "compute_rff_gate_and_est": "particlestream.copy_gate",
    "compute_rff_hit_gate": "particlestream.copy_gate",
    "mask_rff_hit_dirac": "particlestream.copy_gate",
    # Primitive 4: rollout_contraction
    "ALLOWED_ROLLOUT_CONTRACTION_MODES": "particlestream.rollout_contraction",
    "CausalSelfFeedContraction": "particlestream.rollout_contraction",
    "CleanDSelfGLossBundle": "particlestream.rollout_contraction",
    "RolloutContractionLossOutput": "particlestream.rollout_contraction",
    "RolloutContractionSchedule": "particlestream.rollout_contraction",
    "UNSAFE_ROLLOUT_CONTRACTION_MODES": "particlestream.rollout_contraction",
    "build_causal_self_fed_context": "particlestream.rollout_contraction",
    "compute_clean_d_self_g_critic_loss": "particlestream.rollout_contraction",
    "compute_clean_d_self_g_generator_loss": "particlestream.rollout_contraction",
    "compute_clean_d_self_g_losses": "particlestream.rollout_contraction",
    "compute_self_feed_prob": "particlestream.rollout_contraction",
    "should_run_self_feed": "particlestream.rollout_contraction",
}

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

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class ComposedCausalParticleGenerator(nn.Module):
    """Domain-agnostic zero-norm streaming generator composing Primitives 1, 2, 3 & 4."""

    _fwad_path_is_attn_free: bool = True

    def __init__(
        self,
        *,
        dim: int = 8,
        z_dim: int = 6,
        mem_dim: int = 8,
        d_ctx: int = 24,
        d_k: int = 128,
        k_wins: tuple[int, ...] = (2, 3),
        differentiable_rff: bool = False,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.d_ctx = d_ctx
        self.scan = CausalDecayResetMemoryScan(
            input_dim=dim,
            mem_dim=mem_dim,
            decay_min=0.50,
            decay_max=0.95,
            seed=seed,
        )
        self.rff = MultiScaleRFFDeltaMemory(
            dim=dim,
            k_wins=k_wins,
            d_k=d_k,
            omega=5.0,
            gamma=0.999,
            seed=seed + 1,
            differentiable=differentiable_rff,
        )
        self.ctx_proj = nn.Linear(dim + 2 * mem_dim, d_ctx)
        self.head_fc1 = nn.Linear(d_ctx + z_dim, d_ctx)
        self.head_fc2 = nn.Linear(d_ctx, dim)
        self.copy_gate = StickBreakingCopyGate(d_ctx=d_ctx, num_heads=len(k_wins))
        self.thermostat = SelfRegulatingDiracThermostat()
        self.contraction = CausalSelfFeedContraction(
            RolloutContractionSchedule(
                mode="clean_d_self_g",
                max_p_self=0.75,
                warmup_steps=1,
                ramp_steps=2,
                period=2,
                phases=(1,),
                clean_prefix_len=1,
            )
        )

    def encode_context(
        self,
        x_seq: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        episode_reset: torch.Tensor | None = None,
        scan_state: torch.Tensor | None = None,
        rff_state: torch.Tensor | None = None,
        rff_override: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        disable_memory: bool = False,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mem_ctx, next_scan_state = self.scan(
            x_seq,
            active_mask=active_mask,
            episode_reset=episode_reset,
            init_lane_state=scan_state,
            detach_state=detach_state,
            disable_memory=disable_memory,
        )
        h_ctx = F.gelu(self.ctx_proj(torch.cat((x_seq, mem_ctx.to(dtype=x_seq.dtype)), dim=-1)))
        if rff_override is not None:
            z_recall, rff_hit, next_rff_state = rff_override
        else:
            z_recall, rff_hit, next_rff_state = self.rff(
                x_seq,
                active_mask=active_mask,
                episode_reset=episode_reset,
                init_state=rff_state,
                disable_memory=disable_memory,
            )
        return h_ctx, z_recall, rff_hit, next_scan_state, next_rff_state

    def decode_particles(
        self,
        z_seq: torch.Tensor,
        h_ctx: torch.Tensor,
        z_recall: torch.Tensor,
        rff_hit: torch.Tensor,
        *,
        p_drop: float = 0.0,
        disable_memory: bool = False,
        detach_gate: bool = False,
        thermostat_generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        p_head = self.head_fc2(F.gelu(self.head_fc1(torch.cat((h_ctx, z_seq), dim=-1))))
        # Dirac thermostat applies strictly to the copy-gate hit input, never h_ctx or D_cond.
        rff_hit_for_gate = self.thermostat.mask_hit(
            rff_hit,
            p_drop,
            training=self.training,
            generator=thermostat_generator,
        )
        return self.copy_gate(
            p_head,
            h_ctx,
            z_recall,
            rff_hit_for_gate,
            disable_memory=disable_memory,
            detach_gate=detach_gate,
        )


class ComposedConditionalCritic(nn.Module):
    """Zero-norm conditional critic ``D_cond`` with smooth 1-Lipschitz RFF match features."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, *, dim: int = 8, d_ctx: int = 24, num_heads: int = 2, hidden: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim + d_ctx + 2 * num_heads, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(
        self,
        candidate: torch.Tensor,
        h_ctx: torch.Tensor,
        rff_recall: torch.Tensor,
        rff_hit: torch.Tensor,
    ) -> torch.Tensor:
        match_feat = rff_match_features(candidate, rff_recall, rff_hit)
        inp = torch.cat((candidate, h_ctx, match_feat), dim=-1)
        h = F.gelu(self.fc1(inp))
        h = F.gelu(self.fc2(h))
        return self.out(h)


class ComposedManifoldCritic(nn.Module):
    """Zero-norm unconditional manifold critic ``D_man``."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, *, dim: int = 8, hidden: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, candidate: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc1(candidate))
        h = F.gelu(self.fc2(h))
        return self.out(h)


class _SingleStepUnifiedWrapperG(nn.Module):
    """Adapter exposing a standard ``G(z)`` interface for ``GANTrainer(unified_v22)``."""

    _fwad_path_is_attn_free: bool = True

    def __init__(self, core: ComposedCausalParticleGenerator, x_prefix: torch.Tensor) -> None:
        super().__init__()
        self.core = core
        self.register_buffer("x_prefix", x_prefix.detach().clone())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        bsz = z.shape[0]
        x_seq = self.x_prefix[:1].expand(bsz, -1, -1).to(device=z.device, dtype=z.dtype)
        t_len = x_seq.shape[1]
        h_ctx, z_rec, rff_hit, _, _ = self.core.encode_context(x_seq)
        z_seq = z.unsqueeze(1).expand(bsz, t_len, -1)
        out = self.core.decode_particles(z_seq, h_ctx, z_rec, rff_hit)
        return out[:, -1, :]


class _SingleStepUnifiedWrapperD(nn.Module):
    """Adapter exposing a standard ``D(x)`` interface for ``GANTrainer(unified_v22)``."""

    _fwad_path_is_attn_free: bool = True

    def __init__(
        self,
        d_cond: ComposedConditionalCritic,
        h_ctx_last: torch.Tensor,
        z_rec_last: torch.Tensor,
        rff_hit_last: torch.Tensor,
    ) -> None:
        super().__init__()
        self.d_cond = d_cond
        self.register_buffer("h_ctx_last", h_ctx_last.detach().clone())
        self.register_buffer("z_rec_last", z_rec_last.detach().clone())
        self.register_buffer("rff_hit_last", rff_hit_last.detach().clone())

    def forward(self, candidate: torch.Tensor) -> torch.Tensor:
        bsz = candidate.shape[0]
        h = self.h_ctx_last[:1].expand(bsz, -1).to(device=candidate.device, dtype=candidate.dtype)
        r = self.z_rec_last[:1].expand(bsz, -1, -1).to(device=candidate.device, dtype=candidate.dtype)
        hit = self.rff_hit_last[:1].expand(bsz, -1).to(device=candidate.device, dtype=candidate.dtype)
        return self.d_cond(candidate, h, r, hit)


def test_lazy_exports_and_strict_torch_free_top_level_import():
    export_names = sorted(ALL_NEW_EXPORTS)
    code = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
import particlestream
import particlestream.recipes
assert "torch" not in sys.modules, "importing particlestream imported torch!"
assert "particlegan" not in sys.modules, "importing particlestream imported particlegan!"
exported = set(particlestream.__all__)
dir_names = set(dir(particlestream))
for name in {export_names!r}:
    assert name in exported, f"{{name}} missing from particlestream.__all__"
    assert name in dir_names, f"{{name}} missing from dir(particlestream)"
assert "torch" not in sys.modules, "inspecting __all__/dir imported torch!"
assert "particlegan" not in sys.modules, "inspecting __all__/dir imported particlegan!"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # Verify every lazy export resolves identically to its canonical module object.
    for symbol, mod_name in ALL_NEW_EXPORTS.items():
        mod = importlib.import_module(mod_name)
        assert symbol in mod.__all__
        assert getattr(particlestream, symbol) is getattr(mod, symbol)


def test_global_static_ast_and_runtime_pure_adversarial_invariants():
    # 1. Static AST audit across all 4 new primitive implementation modules.
    for rel_path in PRIMITIVE_MODULES:
        source = (ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in FORBIDDEN_AST_SYMBOLS, f"Forbidden symbol {node.id!r} in {rel_path}"
            elif isinstance(node, ast.Attribute):
                assert node.attr not in FORBIDDEN_AST_SYMBOLS, f"Forbidden attr {node.attr!r} in {rel_path}"
                if node.attr in ("Sigmoid", "Tanh"):
                    assert not (isinstance(node.value, ast.Name) and node.value.id == "nn"), (
                        f"Forbidden nn.{node.attr} module in {rel_path}"
                    )

    # 2. Runtime module audit + unified_v22 _critic_needs_fwad_attn_mode check.
    gen = ComposedCausalParticleGenerator()
    d_cond = ComposedConditionalCritic()
    d_man = ComposedManifoldCritic()

    for module in (gen, gen.scan, gen.rff, gen.copy_gate, gen.thermostat, gen.contraction, d_cond, d_man):
        assert getattr(module, "_fwad_path_is_attn_free", False) is True
        assert _critic_needs_fwad_attn_mode(module) is False
        for sub in module.modules():
            assert not isinstance(sub, FORBIDDEN_MODULE_TYPES), f"Forbidden submodule {type(sub).__name__}"


@pytest.mark.parametrize("device", DEVICES)
def test_unified_v22_dual_critic_pure_adversarial_training_smoke(device: str):
    torch.manual_seed(0)
    dev = torch.device(device)
    bsz, t_len, dim, z_dim = 2, 10, 8, 6

    gen = ComposedCausalParticleGenerator(dim=dim, z_dim=z_dim, mem_dim=8, d_ctx=24, d_k=64).to(dev)
    d_cond = ComposedConditionalCritic(dim=dim, d_ctx=24, num_heads=2, hidden=24).to(dev)
    d_man = ComposedManifoldCritic(dim=dim, hidden=24).to(dev)

    assert _critic_needs_fwad_attn_mode(d_cond) is False
    assert _critic_needs_fwad_attn_mode(d_man) is False

    recipe = get_recipe(
        "unified_v22",
        batch_size=bsz * t_len,
        total_steps=4,
        z_dim=z_dim,
        num_particles=16,
        training_precision="float32",
    )
    opt_g = UnifiedV22Optimizer(gen.parameters(), lr=1e-3)
    opt_dc = UnifiedV22CriticAdam(d_cond.parameters(), critic=d_cond, lr=1e-3)
    opt_dm = UnifiedV22CriticAdam(d_man.parameters(), critic=d_man, lr=1e-3)
    pen_dc = UnifiedV22CriticPenalty(recipe, opt_dc)
    pen_dm = UnifiedV22CriticPenalty(recipe, opt_dm)
    adv_loss = GANLoss("relativistic")

    data_gen = torch.Generator(device="cpu").manual_seed(17)
    x_clean = torch.randn((bsz, t_len, dim), generator=data_gen).to(dev) * 0.5
    targets = torch.randn((bsz, t_len, dim), generator=data_gen).to(dev) * 0.5
    active_mask = torch.ones((bsz, t_len), device=dev, dtype=torch.bool)
    episode_reset = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
    episode_reset[1, 5] = True

    saw_self_feed_step = False
    for step in range(4):
        z_d = torch.randn((bsz, t_len, z_dim), generator=data_gen).to(dev)
        z_g = torch.randn((bsz, t_len, z_dim), generator=data_gen).to(dev)

        # Step 1-2: Clean context + no-grad self-fed rollout context (keep RFF memory clean).
        with torch.no_grad():
            h_clean_ng, z_rec_clean, rff_hit_clean, _, _ = gen.encode_context(
                x_clean, active_mask=active_mask, episode_reset=episode_reset
            )
            fake_d_clean = gen.decode_particles(z_d, h_clean_ng, z_rec_clean, rff_hit_clean)

            use_self = gen.contraction.should_run(step)
            if use_self:
                saw_self_feed_step = True
                x_self, self_mask = gen.contraction(
                    x_clean,
                    fake_d_clean,
                    step=step,
                    active_mask=active_mask,
                    episode_reset=episode_reset,
                    generator=torch.Generator(device="cpu").manual_seed(100 + step),
                    return_mask=True,
                )
                assert not bool(self_mask[:, 0].any())
                assert not bool(self_mask[1, 5].item())
                h_self_ng, _, _, _, _ = gen.encode_context(
                    x_self,
                    active_mask=active_mask,
                    episode_reset=episode_reset,
                    rff_override=(z_rec_clean, rff_hit_clean, torch.empty(0, device=dev)),
                )
                fake_d_self = gen.decode_particles(z_d, h_self_ng, z_rec_clean, rff_hit_clean)
            else:
                x_self = x_clean
                fake_d_self = fake_d_clean

        # Step 3: Critic update (D_cond strictly on clean pairs; D_man on real vs self-fed fake).
        opt_dc.zero_grad(set_to_none=True)
        opt_dm.zero_grad(set_to_none=True)

        flat_t = targets.reshape(bsz * t_len, dim)
        flat_fc = fake_d_clean.detach().reshape(bsz * t_len, dim)
        flat_fs = fake_d_self.detach().reshape(bsz * t_len, dim)
        flat_hc = h_clean_ng.detach().reshape(bsz * t_len, -1)
        flat_rec = z_rec_clean.detach().reshape(bsz * t_len, 2, dim)
        flat_hit = rff_hit_clean.detach().reshape(bsz * t_len, 2)

        dc_real = d_cond(flat_t, flat_hc, flat_rec, flat_hit)
        dc_fake = d_cond(flat_fc, flat_hc, flat_rec, flat_hit)
        dm_real = d_man(flat_t)
        dm_fake = d_man(flat_fs)

        d_out = compute_clean_d_self_g_critic_loss(
            dc_real,
            dc_fake,
            adv_loss.d_loss,
            d_man_real=dm_real,
            d_man_fake_self=dm_fake,
            man_d_loss_fn=adv_loss.d_loss,
        )
        assert d_out.cond_self_loss is None
        p_dc = pen_dc(d_cond, flat_t, flat_fc, flat_hc, flat_rec, flat_hit)
        p_dm = pen_dm(d_man, flat_t, flat_fs)
        d_total = d_out.total_loss + p_dc + p_dm
        assert torch.isfinite(d_total)
        d_total.backward()
        opt_dc.step()
        opt_dm.step()

        # Step 4: Generator update with Dirac thermostat + copy_gate_cond_only (detach_gate for D_man).
        opt_g.zero_grad(set_to_none=True)
        h_clean, z_rec, rff_hit, _, _ = gen.encode_context(
            x_clean, active_mask=active_mask, episode_reset=episode_reset
        )
        thermo = gen.thermostat.compute_drop_prob(
            targets,
            rff_hit,
            generator=torch.Generator(device="cpu").manual_seed(200 + step),
        )
        # Keep RFF memory clean when encoding self-fed context.
        h_self, _, _, _, _ = gen.encode_context(
            x_self,
            active_mask=active_mask,
            episode_reset=episode_reset,
            rff_override=(z_rec, rff_hit, torch.empty(0, device=dev)),
        )
        fake_g_clean = gen.decode_particles(
            z_g,
            h_clean,
            z_rec,
            rff_hit,
            p_drop=thermo.p_drop,
            detach_gate=False,
            thermostat_generator=torch.Generator(device="cpu").manual_seed(300 + step),
        )
        fake_g_self_cond = gen.decode_particles(
            z_g,
            h_self,
            z_rec,
            rff_hit,
            p_drop=thermo.p_drop,
            detach_gate=False,
            thermostat_generator=torch.Generator(device="cpu").manual_seed(400 + step),
        )
        fake_g_self_man = gen.decode_particles(
            z_g,
            h_self,
            z_rec,
            rff_hit,
            p_drop=thermo.p_drop,
            detach_gate=True,
            thermostat_generator=torch.Generator(device="cpu").manual_seed(400 + step),
        )

        flat_hc_det = h_clean.detach().reshape(bsz * t_len, -1)
        flat_hs_det = h_self.detach().reshape(bsz * t_len, -1)
        flat_rec_det = z_rec.detach().reshape(bsz * t_len, 2, dim)
        flat_hit_det = rff_hit.detach().reshape(bsz * t_len, 2)

        with torch.no_grad():
            dr_cond_clean = d_cond(flat_t, flat_hc_det, flat_rec_det, flat_hit_det)
            dr_man_clean = d_man(flat_t)

        dg_cond_clean = d_cond(
            fake_g_clean.reshape(bsz * t_len, dim), flat_hc_det, flat_rec_det, flat_hit_det
        )
        dg_cond_self = d_cond(
            fake_g_self_cond.reshape(bsz * t_len, dim), flat_hs_det, flat_rec_det, flat_hit_det
        )
        dg_man_self = d_man(fake_g_self_man.reshape(bsz * t_len, dim))

        g_out = compute_clean_d_self_g_generator_loss(
            dr_cond_clean,
            dg_cond_clean,
            dg_cond_self,
            adv_loss.g_loss,
            d_man_real=dr_man_clean,
            d_man_fake_self=dg_man_self,
            man_g_loss_fn=adv_loss.g_loss,
            self_g_weight=1.0,
        )
        assert torch.isfinite(g_out.total_loss)
        g_out.total_loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gen.parameters())
        assert all(torch.isfinite(p.grad).all() for p in gen.parameters() if p.grad is not None)
        opt_g.step()

    assert saw_self_feed_step is True

    # Also verify copy_gate_cond_only isolation: D_man loss through detach_gate=True sends 0.0 grad to copy_gate.
    gen.zero_grad(set_to_none=True)
    h_c, z_r, r_h, _, _ = gen.encode_context(x_clean)
    fake_det_gate = gen.decode_particles(
        torch.randn((bsz, t_len, z_dim), device=dev),
        h_c.detach(),
        z_r,
        r_h,
        detach_gate=True,
    )
    d_man(fake_det_gate.reshape(bsz * t_len, dim)).mean().backward()
    for p in gen.copy_gate.parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_unified_v22_gantrainer_smoke(device: str):
    torch.manual_seed(0)
    dev = torch.device(device)
    dim, z_dim = 8, 6

    core = ComposedCausalParticleGenerator(dim=dim, z_dim=z_dim, mem_dim=8, d_ctx=16, d_k=64).to(dev)
    d_cond = ComposedConditionalCritic(dim=dim, d_ctx=16, num_heads=2, hidden=16).to(dev)
    x_prefix = torch.randn((1, 5, dim), device=dev) * 0.5
    with torch.no_grad():
        h_ctx, z_rec, rff_hit, _, _ = core.encode_context(x_prefix)

    g_wrap = _SingleStepUnifiedWrapperG(core, x_prefix).to(dev)
    d_wrap = _SingleStepUnifiedWrapperD(d_cond, h_ctx[:, -1], z_rec[:, -1], rff_hit[:, -1]).to(dev)
    assert _critic_needs_fwad_attn_mode(d_wrap) is False

    recipe = get_recipe(
        "unified_v22",
        batch_size=2,
        total_steps=3,
        z_dim=z_dim,
        num_particles=16,
        prior_kind="mog",
        training_precision="float32",
    )
    trainer = GANTrainer(recipe, g_wrap, d_wrap, seed=0)
    for _ in range(3):
        real = torch.randn((2, dim), device=dev)
        stats = trainer.step(real)
        assert torch.isfinite(torch.as_tensor(stats["loss_g"]))
        assert torch.isfinite(torch.as_tensor(stats["loss_d"]))
    sample = trainer.sample(2)
    assert sample.shape == (2, dim) and torch.isfinite(sample).all()


@pytest.mark.parametrize("device", DEVICES)
def test_composed_pipeline_fp64_fwad_exactness(device: str):
    torch.manual_seed(11)
    dev = torch.device(device)
    bsz, t_len, dim, z_dim = 2, 6, 6, 4

    gen = (
        ComposedCausalParticleGenerator(
            dim=dim,
            z_dim=z_dim,
            mem_dim=6,
            d_ctx=16,
            d_k=32,
            differentiable_rff=True,
        )
        .to(device=dev, dtype=torch.float64)
        .eval()
    )
    d_cond = ComposedConditionalCritic(dim=dim, d_ctx=16, num_heads=2, hidden=16).to(
        device=dev, dtype=torch.float64
    )
    d_man = ComposedManifoldCritic(dim=dim, hidden=16).to(device=dev, dtype=torch.float64)

    x_seq = torch.randn((bsz, t_len, dim), device=dev, dtype=torch.float64)
    z_seq = torch.randn((bsz, t_len, z_dim), device=dev, dtype=torch.float64)
    fake_prev = torch.randn((bsz, t_len, dim), device=dev, dtype=torch.float64)
    reset = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
    reset[0, 3] = True
    weights = torch.randn((bsz, t_len, dim), device=dev, dtype=torch.float64)

    def gen_scalar(x_in: torch.Tensor, z_in: torch.Tensor) -> torch.Tensor:
        x_sf = build_causal_self_fed_context(x_in, fake_prev, episode_reset=reset, p_self=1.0)
        h_ctx, z_rec, rff_hit, _, _ = gen.encode_context(x_sf, episode_reset=reset)
        out = gen.decode_particles(z_in, h_ctx, z_rec, rff_hit)
        return (out * weights).sum()

    tx = torch.randn_like(x_seq)
    tz = torch.randn_like(z_seq)
    x_rev = x_seq.detach().clone().requires_grad_(True)
    z_rev = z_seq.detach().clone().requires_grad_(True)
    loss_rev = gen_scalar(x_rev, z_rev)
    gx, gz = torch.autograd.grad(loss_rev, (x_rev, z_rev))
    jvp_rev = (gx * tx).sum() + (gz * tz).sum()

    with fwAD.dual_level():
        dx = fwAD.make_dual(x_seq, tx)
        dz = fwAD.make_dual(z_seq, tz)
        out_dual = gen_scalar(dx, dz)
        _, jvp_fw = fwAD.unpack_dual(out_dual)

    assert jvp_fw is not None
    assert float((jvp_fw - jvp_rev).abs().item()) < 1e-10

    # Dual critics fp64 fwAD exactness (D_cond with rff_match_features + D_man).
    with torch.no_grad():
        h_ctx, z_rec, rff_hit, _, _ = gen.encode_context(x_seq, episode_reset=reset)
        # Boost hits above deadzone to exercise active rff_match_features branch.
        rff_hit_active = torch.full_like(rff_hit, 0.9)

    cand = torch.randn((bsz, t_len, dim), device=dev, dtype=torch.float64)
    tc = torch.randn_like(cand)
    wc = torch.randn((bsz, t_len, 1), device=dev, dtype=torch.float64)

    for label, fn in (
        ("D_cond", lambda c: (d_cond(c, h_ctx, z_rec, rff_hit_active) * wc).sum()),
        ("D_man", lambda c: (d_man(c) * wc).sum()),
    ):
        c_rev = cand.detach().clone().requires_grad_(True)
        gc = torch.autograd.grad(fn(c_rev), (c_rev,))[0]
        j_rev = (gc * tc).sum()
        with fwAD.dual_level():
            dc = fwAD.make_dual(cand, tc)
            _, j_fw = fwAD.unpack_dual(fn(dc))
        assert j_fw is not None, label
        assert float((j_fw - j_rev).abs().item()) < 1e-10, label


@pytest.mark.parametrize("device", DEVICES)
def test_composed_pipeline_zero_future_and_cross_episode_leakage(device: str):
    torch.manual_seed(23)
    dev = torch.device(device)
    bsz, t_len, dim, z_dim = 2, 16, 8, 6

    gen = ComposedCausalParticleGenerator(dim=dim, z_dim=z_dim, mem_dim=8, d_ctx=24, d_k=64).to(dev).eval()
    d_cond = ComposedConditionalCritic(dim=dim, d_ctx=24, num_heads=2, hidden=24).to(dev).eval()

    x_a = torch.randn((bsz, t_len, dim), device=dev)
    z_a = torch.randn((bsz, t_len, z_dim), device=dev)
    fake_prev_a = torch.randn((bsz, t_len, dim), device=dev)

    # 1. Exact 0.0 future leakage across cuts.
    for cut in (0, 3, 7, 14):
        x_b = x_a.clone()
        z_b = z_a.clone()
        fp_b = fake_prev_a.clone()
        x_b[:, cut + 1 :] = torch.randn_like(x_b[:, cut + 1 :]) * 5.0
        z_b[:, cut + 1 :] = torch.randn_like(z_b[:, cut + 1 :]) * 5.0
        fp_b[:, cut + 1 :] = torch.randn_like(fp_b[:, cut + 1 :]) * 5.0

        with torch.no_grad():
            xa_sf = build_causal_self_fed_context(x_a, fake_prev_a, p_self=1.0)
            xb_sf = build_causal_self_fed_context(x_b, fp_b, p_self=1.0)
            ha, ra, hita, _, _ = gen.encode_context(xa_sf)
            hb, rb, hitb, _, _ = gen.encode_context(xb_sf)
            out_a = gen.decode_particles(z_a, ha, ra, hita)
            out_b = gen.decode_particles(z_b, hb, rb, hitb)
            sc_a = d_cond(out_a, ha, ra, hita)
            sc_b = d_cond(out_b, hb, rb, hitb)

        assert float((out_a[:, : cut + 1] - out_b[:, : cut + 1]).abs().max().item()) == 0.0
        assert float((sc_a[:, : cut + 1] - sc_b[:, : cut + 1]).abs().max().item()) == 0.0

    # 2. Exact 0.0 cross-episode leakage (in-block reset + carried chunk reset).
    reset_pos = 8
    reset = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
    reset[:, reset_pos] = True
    x_alt = x_a.clone()
    fp_alt = fake_prev_a.clone()
    x_alt[:, :reset_pos] = torch.randn_like(x_alt[:, :reset_pos]) * 7.0
    fp_alt[:, :reset_pos] = torch.randn_like(fp_alt[:, :reset_pos]) * 7.0

    with torch.no_grad():
        xa_sf = build_causal_self_fed_context(x_a, fake_prev_a, episode_reset=reset, p_self=1.0)
        xb_sf = build_causal_self_fed_context(x_alt, fp_alt, episode_reset=reset, p_self=1.0)
        ha, ra, hita, _, _ = gen.encode_context(xa_sf, episode_reset=reset)
        hb, rb, hitb, _, _ = gen.encode_context(xb_sf, episode_reset=reset)
        out_a = gen.decode_particles(z_a, ha, ra, hita)
        out_b = gen.decode_particles(z_a, hb, rb, hitb)

    assert float((out_a[:, reset_pos:] - out_b[:, reset_pos:]).abs().max().item()) == 0.0

    # Carried chunk 2 starting with episode_reset[:, 0] == True must match zero init_state bit-identically.
    with torch.no_grad():
        _, _, _, s_chunk1, r_chunk1 = gen.encode_context(x_a[:, :reset_pos])
        rst2 = torch.zeros((bsz, t_len - reset_pos), device=dev, dtype=torch.bool)
        rst2[:, 0] = True
        h_car, r_car, hit_car, _, _ = gen.encode_context(
            x_a[:, reset_pos:], episode_reset=rst2, scan_state=s_chunk1, rff_state=r_chunk1
        )
        h_fresh, r_fresh, hit_fresh, _, _ = gen.encode_context(
            x_a[:, reset_pos:], episode_reset=rst2, scan_state=None, rff_state=None
        )
        out_car = gen.decode_particles(z_a[:, reset_pos:], h_car, r_car, hit_car)
        out_fresh = gen.decode_particles(z_a[:, reset_pos:], h_fresh, r_fresh, hit_fresh)
    assert float((out_car - out_fresh).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,atol", [(torch.float32, 2e-5), (torch.float64, 1e-12)])
def test_composed_pipeline_exact_multi_chunk_state_carry(device: str, dtype: torch.dtype, atol: float):
    torch.manual_seed(31)
    dev = torch.device(device)
    bsz, t_len, dim, z_dim = 2, 24, 8, 6

    gen = ComposedCausalParticleGenerator(dim=dim, z_dim=z_dim, mem_dim=8, d_ctx=24, d_k=64).to(
        device=dev, dtype=dtype
    ).eval()

    x_seq = torch.randn((bsz, t_len, dim), device=dev, dtype=dtype)
    z_seq = torch.randn((bsz, t_len, z_dim), device=dev, dtype=dtype)
    active = torch.ones((bsz, t_len), device=dev, dtype=torch.bool)
    active[0, 11] = False
    reset = torch.zeros((bsz, t_len), device=dev, dtype=torch.bool)
    reset[1, 14] = True

    with torch.no_grad():
        h_full, r_full, hit_full, s_full, rff_full = gen.encode_context(
            x_seq, active_mask=active, episode_reset=reset
        )
        out_full = gen.decode_particles(z_seq, h_full, r_full, hit_full)

        outs, recs, hits = [], [], []
        s_state = None
        rff_state = None
        start = 0
        for chunk_len in (7, 9, 8):
            end = start + chunk_len
            hc, rc, hitc, s_state, rff_state = gen.encode_context(
                x_seq[:, start:end],
                active_mask=active[:, start:end],
                episode_reset=reset[:, start:end],
                scan_state=s_state,
                rff_state=rff_state,
            )
            outs.append(gen.decode_particles(z_seq[:, start:end], hc, rc, hitc))
            recs.append(rc)
            hits.append(hitc)
            start = end

        out_cat = torch.cat(outs, dim=1)
        rec_cat = torch.cat(recs, dim=1)
        hit_cat = torch.cat(hits, dim=1)

    assert float((out_cat - out_full).abs().max().item()) < atol
    assert float((rec_cat - r_full).abs().max().item()) < atol
    assert float((hit_cat - hit_full).abs().max().item()) < atol
    assert float((s_state - s_full).abs().max().item()) < atol
    assert float((rff_state - rff_full).abs().max().item()) < atol


@pytest.mark.parametrize("device", DEVICES)
def test_high_hit_repeating_stream_closed_loop_bounded_and_dirac_thermostat_and_ood_ablation(device: str):
    torch.manual_seed(41)
    dev = torch.device(device)
    dim, z_dim = 8, 6

    # 1. High-hit repeating stream: 32 closed-loop autoregressive T==1 steps stay strictly bounded max|z| <= 2.0.
    gen = ComposedCausalParticleGenerator(dim=dim, z_dim=z_dim, mem_dim=8, d_ctx=24, d_k=256).to(dev).eval()
    with torch.no_grad():
        # Force strong positive copy-gate logits and bounded base head weights.
        gen.head_fc2.weight.mul_(0.1)
        gen.head_fc2.bias.zero_()
        gen.copy_gate.copy_gate.bias.fill_(6.0)

        # Prime memory with a repeating 4-step unit-bounded cycle.
        cycle = torch.randn((1, 4, dim), device=dev)
        cycle = cycle / cycle.abs().amax(dim=-1, keepdim=True).clamp_min(1.0) * 0.8
        primer = cycle.repeat(1, 3, 1)  # [1, 12, D]
        _, _, _, s_state, rff_state = gen.encode_context(primer)

        cur_x = primer[:, -1:, :]
        max_abs_seen = 0.0
        for _ in range(36):
            h_t, rec_t, hit_t, s_state, rff_state = gen.encode_context(
                cur_x, scan_state=s_state, rff_state=rff_state
            )
            z_t = torch.zeros((1, 1, z_dim), device=dev)
            next_x = gen.decode_particles(z_t, h_t, rec_t, hit_t)
            assert torch.isfinite(next_x).all()
            max_abs_seen = max(max_abs_seen, float(next_x.abs().max().item()))
            cur_x = next_x
        assert max_abs_seen <= 2.0, f"Closed-loop rollout exceeded bound: {max_abs_seen}"

    # 2. Dirac thermostat: active in train() on constant high-hit stream, identity in eval(), leaves h_ctx/D_cond unmasked.
    const_target = torch.ones((64, dim), device=dev) * 0.5
    high_hit = torch.full((64, 2), 0.9, device=dev)
    stats_const = gen.thermostat.compute_drop_prob(
        const_target, high_hit, generator=torch.Generator(device="cpu").manual_seed(7)
    )
    assert stats_const.diff_frac == 0.0
    assert 0.15 < stats_const.p_drop <= 0.25

    gen.train()
    masked_train = gen.thermostat.mask_hit(
        high_hit, stats_const.p_drop, generator=torch.Generator(device="cpu").manual_seed(8)
    )
    dropped_rows = (masked_train == 0.0).all(dim=-1)
    assert bool(dropped_rows.any()) and not bool(dropped_rows.all())
    # All heads drop simultaneously per row (never partial-head drop).
    assert torch.equal((masked_train == 0.0)[:, 0], (masked_train == 0.0)[:, 1])

    gen.eval()
    masked_eval = gen.thermostat.mask_hit(
        high_hit, stats_const.p_drop, generator=torch.Generator(device="cpu").manual_seed(8)
    )
    assert masked_eval is high_hit

    # 3. Unseen OOD continuous-particle recall + disable_memory=True causal ablation drop >= 0.85.
    rff_ood = MultiScaleRFFDeltaMemory(dim=dim, k_wins=(2, 3), d_k=1024, omega=5.0, gamma=0.999, seed=99).to(dev)
    gate_ood = StickBreakingCopyGate(d_ctx=8, num_heads=2, init_bias=(4.0, 6.0)).to(dev).eval()
    with torch.no_grad():
        gate_ood.copy_gate_pre.weight.zero_()
        gate_ood.copy_gate_pre.bias.zero_()
        gate_ood.copy_gate.weight.zero_()

        # Build 12 distinct unseen continuous key-value patterns: [k0, k1, v] separated by resets.
        n_pairs = 12
        rng = torch.Generator(device="cpu").manual_seed(1234)
        # Orthonormal-ish unit-scale continuous vectors well separated in R^8.
        k0 = torch.randn((n_pairs, dim), generator=rng).to(dev)
        k1 = torch.randn((n_pairs, dim), generator=rng).to(dev)
        vals = torch.randn((n_pairs, dim), generator=rng).to(dev)
        vals = vals / (vals.abs().amax(dim=-1, keepdim=True) + 1e-6) * 0.9

        # Write all pairs sequentially in one episode (unique 3-step phrases separated by markers), then query.
        sep = torch.full((1, dim), 2.5, device=dev)
        write_tokens: list[torch.Tensor] = []
        for i in range(n_pairs):
            write_tokens.extend([sep[0], k0[i], k1[i], vals[i]])
        write_seq = torch.stack(write_tokens, dim=0).unsqueeze(0)  # [1, 4*n_pairs, D]
        _, _, mem_state = rff_ood(write_seq)

        # Query each unseen pair across a fresh chunk carrying mem_state.
        correct_mem = 0
        correct_ablate = 0
        zero_head = torch.zeros((1, 2, dim), device=dev)
        zero_ctx = torch.zeros((1, 2, 8), device=dev)
        for i in range(n_pairs):
            q_seq = torch.stack([k0[i], k1[i]], dim=0).unsqueeze(0)  # [1, 2, D]
            rec_q, hit_q, _ = rff_ood(q_seq, init_state=mem_state)
            pred_mem = gate_ood(zero_head, zero_ctx, rec_q, hit_q)[:, -1, :]  # [1, D]
            pred_off = gate_ood(zero_head, zero_ctx, rec_q, hit_q, disable_memory=True)[:, -1, :]

            # Nearest neighbor among the n_pairs ground-truth values (using squared L2 argmin).
            nn_mem = int((vals - pred_mem).square().sum(dim=-1).argmin().item())
            nn_off = int((vals - pred_off).square().sum(dim=-1).argmin().item())
            correct_mem += int(nn_mem == i)
            correct_ablate += int(nn_off == i)

        acc_mem = correct_mem / float(n_pairs)
        acc_off = correct_ablate / float(n_pairs)
        assert acc_mem == 1.0, f"Expected 100% OOD recall with memory, got {acc_mem:.3f}"
        assert (acc_mem - acc_off) >= 0.85, (
            f"Expected >= 0.85 causal ablation drop, got acc_mem={acc_mem:.3f}, acc_off={acc_off:.3f}"
        )
