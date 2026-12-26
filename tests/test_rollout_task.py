"""Closed-loop multi-step physical rollout task, controls, isolation, and zero-invalidation tests."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
import torch
from particlegan_forge import CandidateSpec, NamedStreams, stable_hash
from particlegan_forge.tiers import engine_source_digest

from particlestream import rollout_tasks as data
from particlestream.forge import StreamWorkspace, main as forge_main
from particlestream.minimal_adapter import _build, implementation as minimal_implementation
from particlestream.minimal_online import isolated_session
from particlestream.online import validate_execution_policy
from particlestream.robotics_adapter import implementation as robotics_implementation
from particlestream.rollout_adapter import (
    RolloutSession,
    _evaluate,
    implementation as rollout_implementation,
    validate_controls,
)
from particlestream.suite import (
    ALL_TASKS,
    MINIMAL_TASKS,
    PRIMARY_VIEW,
    REGISTRY,
    ROBOTICS_TASKS,
    ROLLOUT_TASKS,
    TIER1_TASKS,
    bootstrap_workspace,
)
from particlestream.theory_graph import audit_theory_graph
from particlestream.tier1 import compute_shared_implementation

ROOT = Path(__file__).resolve().parents[1]


def _streams() -> NamedStreams:
    return NamedStreams(seed=0)


def _eval_cases():
    streams = _streams()
    rng = streams.generator("eval", component="rollout", purpose="heldout_episodes", device="cpu")
    with streams.isolated_evaluation():
        return data.heldout_episodes(rng)


def _workspace(tmp_path: Path) -> StreamWorkspace:
    ws = bootstrap_workspace(tmp_path)
    for cid in ("online-feature-prior-bce", "online-gail-bcap-kinematic-equivariant"):
        src = ROOT / f"configs/forge/ideas/{cid}.json"
        ws.register_candidate(CandidateSpec.from_dict(json.loads(src.read_text(encoding="utf-8"))))
    return ws


def test_task_registration_tier3_stretch_and_view_v11():
    assert len(ROLLOUT_TASKS) == 1
    task = ROLLOUT_TASKS[0]
    assert task.id == data.TASK_ID
    assert task.adapter == "physical_rollout"
    assert task.batch_size == 1
    assert task.steps == data.STEPS == 480
    assert len(task.observation_steps()) == 24
    assert task.minimum_stable_checks == 5

    assert PRIMARY_VIEW.revision == 11
    assignments = {a.task: a for a in PRIMARY_VIEW.assignments}
    assert len(assignments) == len(ALL_TASKS) == 21
    assert sum(a.importance == "required" for a in assignments.values()) == 10
    assert assignments[task.id].importance == "stretch"
    assert assignments[task.id].qualification_tier == 3

    v10_archive = ROOT / "configs/forge/view-history/single_stream_stability-v10.json"
    assert v10_archive.is_file()
    v10_doc = json.loads(v10_archive.read_text(encoding="utf-8"))
    assert v10_doc["revision"] == 10
    assert len(v10_doc["assignments"]) == 20


def test_physical_encoding_roundtrip_push_pull_action_and_finiteness():
    # Invertible atan delta map works for both millimetre and fast high-speed displacements.
    delta = np.array([0.0123, -0.0045, 0.0087, -0.0019, 0.0031, -0.0022, 0.0064, -0.0008])
    decoded = data.decode_delta(data.encode_delta(delta))[0].numpy()
    assert np.allclose(decoded, delta, atol=2e-8)

    fast_delta = np.array([0.18, -0.25, 0.14, -0.19, 0.09, -0.11, 0.07, -0.08])
    decoded_fast = data.decode_delta(data.encode_delta(fast_delta))[0].numpy()
    assert np.allclose(decoded_fast, fast_delta, atol=2e-6)

    # Push-pull action frame keeps mean == 0.5 and non-zero contrast even on diagonal actions.
    diag = data.encode_action(np.array([0.8, 0.8]))
    assert abs(float(diag.mean()) - 0.5) < 1e-6
    assert float((diag - diag.mean()).square().mean().sqrt()) > 0.35

    with pytest.raises(ValueError, match="finite"):
        data.encode_delta(np.array([float("nan")] * 8))
    with pytest.raises(ValueError, match="finite"):
        data.encode_state(np.array([float("inf")] * 8))
    with pytest.raises(ValueError, match="finite"):
        data.encode_action(np.array([float("nan"), 0.0]))


def test_deterministic_physics_contact_and_momentum_transfer():
    cases_a = _eval_cases()
    cases_b = _eval_cases()
    assert len(cases_a) == data.EVAL_EPISODES == 8
    for a, b in zip(cases_a, cases_b):
        assert np.array_equal(a.initial_state, b.initial_state)
        assert np.array_equal(a.actions, b.actions)
        assert np.array_equal(a.states, b.states)

    # Verify balanced contact transitions and zero unphysical penetration in true physics.
    all_pos = np.stack([c.target_states[:, :4] for c in cases_a])
    regimes = data.contact_regime(all_pos)
    assert not bool((regimes == -1).any()), "ground-truth physics must not deeply penetrate"
    contact_frac = float((regimes == 1).mean())
    assert 0.35 <= contact_frac <= 0.75, contact_frac

    # Direct head-on contact transfers forward momentum to puck only when contact is enabled.
    s0 = np.array([-0.072, 0.0, 0.0, 0.0, 0.015, 0.0, 0.0, 0.0])
    u = np.array([1.0, 0.0])
    s_contact = s0.copy()
    s_free = s0.copy()
    for _ in range(4):
        s_contact = data.physics_step(s_contact, u, contact_enabled=True)
        s_free = data.physics_step(s_free, u, contact_enabled=False)
    assert s_contact[2] > 0.015  # puck pushed forward in +x
    assert abs(s_free[2]) < 1e-12  # without contact, puck never moves


def test_oracle_pass_all_destructive_fail_and_compounding_drift_discrimination():
    task = ROLLOUT_TASKS[0]
    results = validate_controls([task])[task.id]

    assert results["oracle"]["verdict"] == "PASS"
    oracle_m = results["oracle"]["metrics"]
    assert oracle_m["rollout_position_rmse_m"] < 1e-5
    assert oracle_m["horizon_relative_mse"] < 1e-6
    assert oracle_m["contact_consistency"] == 1.0
    assert oracle_m["finite_fraction"] == 1.0

    expected_destructive = {
        "static_persistence",
        "open_loop_frozen_state",
        "lagged_state_rollout",
        "one_step_biased_drift",
        "free_space_only",
        "opposite_action",
        "wrong_dynamics_random",
        "shuffled_episodes",
        "nonfinite_output",
    }
    assert expected_destructive <= set(results)
    for name in expected_destructive:
        assert results[name]["verdict"] == "FAIL", (name, results[name])

    # Explicit Theory 7 compounding-drift discrimination:
    # 1) open_loop_frozen_state has ~0 mm 1-step error yet fails closed-loop rollout decisively.
    ol = results["open_loop_frozen_state"]["metrics"]
    assert ol["step1_position_rmse_m"] < 1e-5
    assert ol["rollout_position_rmse_m"] > 0.030
    assert ol["contact_consistency"] < 0.70

    # 2) one_step_biased_drift stays well under a 5 mm 1-step bound yet compounds >10x over H=12.
    bd = results["one_step_biased_drift"]["metrics"]
    assert bd["step1_position_rmse_m"] < 0.005
    assert bd["rollout_position_rmse_m"] > 10.0 * bd["step1_position_rmse_m"]
    assert bd["final_step_position_rmse_m"] > 0.040

    # 3) free_space_only tracks free-space step 1 accurately yet fails contact & penetration gates.
    fs = results["free_space_only"]["metrics"]
    assert fs["step1_position_rmse_m"] < 1e-5
    assert fs["penetration_rate"] > 0.20
    assert fs["contact_consistency"] < 0.70

    # 4) nonfinite_output fails finiteness gate cleanly without crashing.
    assert results["nonfinite_output"]["metrics"]["finite_fraction"] < 1.0


def test_causal_contract_and_isolated_closed_loop_evaluation(tmp_path):
    ws = _workspace(tmp_path)
    task = ROLLOUT_TASKS[0]
    candidate = ws.load_candidates()["online-feature-prior-bce"]
    streams = _streams()
    trainer, g, d, memory, _ = _build(task, candidate, streams, 2, "cpu")
    session = RolloutSession(
        trainer,
        g,
        d,
        memory,
        serving_generator=streams.generator("eval", component="serving", purpose="prediction", device="cpu"),
    )
    cases = _eval_cases()
    s0 = cases[0].initial_state
    u0 = cases[0].actions[0]
    session.source_pair(*data.encode_source(s0, u0))

    # Target update cannot happen before serving a prediction.
    with pytest.raises(RuntimeError, match="prediction"):
        session.observe_target(torch.full((1, 1, 8, 8), 0.5))

    with streams.isolated_evaluation():
        session.predict()
    assert streams.last_eval_audit["unintended_rng_deviations"] == 0

    s1 = data.physics_step(s0, u0)
    session.observe_target(data.encode_delta(s1 - s0))

    roots = [g, d, memory, trainer.prior, trainer.transport]
    before = [deepcopy(m.state_dict()) for m in roots]
    modes = [[m.training for m in root.modules()] for root in roots]
    diagnostics = session.diagnostics()
    context = session.context.clone()

    with streams.isolated_evaluation(), isolated_session(session):
        metrics, samples = _evaluate(session, cases, session.serving_generator, "cpu")

    assert streams.last_eval_audit["unintended_rng_deviations"] == 0
    assert samples.shape == (data.EVAL_EPISODES, 1, 8, 8)
    assert metrics["finite_fraction"] == 1.0
    assert "one_step_position_rmse_m" in metrics
    assert "rollout_amplification_ratio" in metrics

    for root, saved, flags in zip(roots, before, modes):
        for key, value in root.state_dict().items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, saved[key])
            else:
                assert value == saved[key]
        assert [m.training for m in root.modules()] == flags
    assert torch.equal(session.context, context)
    assert session.diagnostics() == diagnostics


def test_short_forge_run_emits_causal_receipt_and_real_goal_gif(tmp_path):
    ws = _workspace(tmp_path)
    task = ROLLOUT_TASKS[0]
    receipt = ws.run_task("online-gail-bcap-kinematic-equivariant", task.id, device="cpu", seed=0, steps_override=4)
    assert receipt["verdict"] == "INCOMPLETE", receipt["error"]
    assert receipt["all_finite"] is True
    assert receipt["unintended_rng_deviations"] == 0

    artifacts = receipt["artifacts"]
    assert set(artifacts["candidate_implementation"]) == {"gail_prior.py"}
    exec_diag = artifacts["online_execution"]
    assert exec_diag["updates"] == exec_diag["live_predictions"] == 4
    assert exec_diag["source_only_arrivals"] == 8
    assert exec_diag["target_arrivals"] == 4
    assert exec_diag["arrivals"] == 12
    assert exec_diag["target_memory_writes"] == 0
    assert exec_diag["max_real_batch"] == exec_diag["max_fake_batch"] == 1
    assert exec_diag["replayed_examples"] == 0
    assert artifacts["compute"]["optimizer_updates"] == 4
    assert artifacts["transport"]["target_retained"] is False

    gif_path = ws.queue_root / "online-gail-bcap-kinematic-equivariant" / task.id / "goal.gif"
    assert gif_path.is_file()
    with Image.open(gif_path) as im:
        assert im.format == "GIF"
        assert im.n_frames == 4


def test_zero_hash_drift_and_all_880_existing_receipts_stay_valid(tmp_path):
    # 1. Editing rollout modules never changes existing 3 adapters' digests.
    pkg = tmp_path / "particlestream"
    shutil.copytree(ROOT / "particlestream", pkg, ignore=shutil.ignore_patterns("__pycache__"))

    def digests(p: Path) -> dict[str, str]:
        base = compute_shared_implementation(p)
        return {
            "seq_image": stable_hash(base),
            "minimal_probe": stable_hash(minimal_implementation(base, package_dir=p)),
            "gym_robotics": stable_hash(robotics_implementation(base, package_dir=p)),
            "physical_rollout": stable_hash(rollout_implementation(base, package_dir=p)),
        }

    before = digests(pkg)
    for fname in ("rollout_adapter.py", "rollout_tasks.py"):
        target = pkg / fname
        target.write_text(target.read_text(encoding="utf-8") + "\n# rollout-only edit\n", encoding="utf-8")
    after = digests(pkg)

    assert after["seq_image"] == before["seq_image"]
    assert after["minimal_probe"] == before["minimal_probe"]
    assert after["gym_robotics"] == before["gym_robotics"]
    assert after["physical_rollout"] != before["physical_rollout"]

    # 2. All 20 existing tasks' on-disk specs exclude rollout modules, and all 880 CUDA receipts stay fresh.
    ws = StreamWorkspace(ROOT, registry=REGISTRY)
    disk_tasks = ws.load_tasks()
    existing_20 = [t.id for t in (*TIER1_TASKS, *MINIMAL_TASKS, *ROBOTICS_TASKS)]
    assert len(existing_20) == 20
    for tid in existing_20:
        impl = disk_tasks[tid].host_definition["implementation"]
        assert "rollout_adapter.py" not in impl
        assert "rollout_tasks.py" not in impl

    audit = json.loads((ROOT / "reports/forge/refresh-audit.json").read_text(encoding="utf-8"))
    audited_candidates = set(audit["candidates"])
    assert len(audited_candidates) == 44

    current_engine_digest = engine_source_digest()
    sample_receipt = json.loads(
        (ROOT / f"reports/forge/receipts/cuda/{audit['candidates'][0]}/{existing_20[0]}.json").read_text(
            encoding="utf-8"
        )
    )
    is_current_engine = sample_receipt["binding"]["engine_source_sha256"] == current_engine_digest

    counts = Counter()
    all_invalid = 0
    for cid, cand in ws.load_candidates().items():
        try:
            validate_execution_policy(cand)
        except ValueError:
            continue
        q = ws.qualify(cid, PRIMARY_VIEW.id, device="cuda")
        for tier_summary in q["tiers"].values():
            for tid, outcome in tier_summary["tasks"].items():
                if outcome["status"] == "INVALID":
                    all_invalid += 1
                if cid in audited_candidates and tid in existing_20:
                    counts[outcome["status"]] += 1
                    if not is_current_engine:
                        assert outcome["reason"] == "stale receipt: engine_source_sha256 differ", (cid, tid, outcome)
                        receipt = json.loads(
                            (ROOT / f"reports/forge/receipts/cuda/{cid}/{tid}.json").read_text(encoding="utf-8")
                        )
                        assert receipt["verdict"] in {"PASS", "FAIL"}, (cid, tid)
                        assert receipt["artifacts"]["implementation"] == disk_tasks[tid].host_definition["implementation"]

    if is_current_engine:
        assert counts["PASS"] + counts["FAIL"] == 880, counts
        assert counts.get("NOT_RUN", 0) == 0, counts
    else:
        assert counts["NOT_RUN"] == 880, counts
    assert counts.get("INVALID", 0) == 0, counts
    assert all_invalid == 0


def test_theory_graph_closes_rollout_capability_and_theory_gaps(capsys):
    audit = audit_theory_graph(ROOT)
    assert audit["ok"] is True, audit["errors"]
    assert audit["errors"] == []
    assert audit["gaps"]["unisolated_capabilities"] == []
    assert audit["gaps"]["unexercised_capabilities"] == []
    assert audit["gaps"]["untested_theories"] == []
    assert "closed-loop-physical-rollout-stability" in audit["deduced_task_theories"][data.TASK_ID]
    assert data.TASK_ID in audit["deduced_theory_tasks"]["closed-loop-physical-rollout-stability"]

    # CLI `rollout --controls-only` succeeds cleanly on CPU.
    assert forge_main(["--root", str(ROOT), "rollout", "--controls-only"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[data.TASK_ID]["oracle"]["verdict"] == "PASS"
    assert all(v["verdict"] == "FAIL" for k, v in out[data.TASK_ID].items() if k != "oracle")
