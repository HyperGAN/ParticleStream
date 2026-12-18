"""The published full comparison must remain current, complete and reproducible."""
from importlib.metadata import version
import json
from pathlib import Path

import pytest
from particlegan_forge import file_hash, grade_sustained_observations
from particlegan_forge.tiers import engine_source_digest

from particlestream.forge import StreamWorkspace
from particlestream.online import validate_execution_policy
from particlestream.suite import REGISTRY
from tests._artifact_check import assert_gif_verified, assert_trace_verified


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def refreshed():
    workspace = StreamWorkspace(ROOT, registry=REGISTRY)
    audit = json.loads((workspace.reports_dir / "refresh-audit.json").read_text())
    assert audit["completed_at"] is not None, "full recipe refresh is unfinished"
    candidates = workspace.load_candidates()
    executable, historical = set(), set()
    for cid, candidate in candidates.items():
        try:
            validate_execution_policy(candidate)
        except ValueError:
            historical.add(cid)
        else:
            executable.add(cid)
    view_id = "single_stream_stability"
    view = workspace.load_views()[view_id]
    tasks = workspace.load_tasks()
    task_ids = {a.task for a in view.assignments}
    required_ids = {a.task for a in view.assignments if a.importance == "required"}
    audited_candidates = set(audit["candidates"])
    audited_tasks = set(audit["tasks"])
    assert audited_candidates and audited_candidates <= executable
    assert set(audit["historical_read_only"]) == historical
    assert required_ids <= audited_tasks <= task_ids
    pairs = {f"{cid}/{tid}" for cid in audited_candidates for tid in audited_tasks}
    assert set(audit["runs"]) == pairs
    assert audit["planned_runs"] == len(pairs)
    assert set(audit["controls"]) == audited_tasks
    for controls in audit["controls"].values():
        assert controls["oracle"]["verdict"] == "PASS"
        assert len(controls) >= 2
        assert all(v["verdict"] == "FAIL" for k, v in controls.items() if k != "oracle")
    qualifications = {cid: workspace.qualify(cid, view_id, device=audit["device"])
                      for cid in audited_candidates}
    return workspace, audit, candidates, tasks, qualifications


def test_full_refresh_receipts_gates_training_artifacts_and_shared_recipes(refreshed):
    workspace, audit, candidates, tasks, qualifications = refreshed
    installed_version = version("particlegan")
    cohort_version = audit["sessions"][-1]["particlegan_version"]
    assert cohort_version in {"0.9.7", "0.18.0", installed_version}
    current_engine_digest = engine_source_digest()
    sample_path = workspace.reports_dir / f"receipts/{audit['device']}/{audit['candidates'][0]}/{audit['tasks'][0]}.json"
    is_current_engine = json.loads(sample_path.read_text())["binding"]["engine_source_sha256"] == current_engine_digest
    for cid in audit["candidates"]:
        outcomes = {tid: outcome for tier in qualifications[cid]["tiers"].values()
                    for tid, outcome in tier["tasks"].items()}
        global_recipe = None
        for tid in audit["tasks"]:
            task = tasks[tid]
            entry = audit["runs"][f"{cid}/{tid}"]
            path = workspace.reports_dir / f"receipts/{audit['device']}/{cid}/{tid}.json"
            assert file_hash(path) == entry["receipt_sha256"], path
            receipt = json.loads(path.read_text())
            if is_current_engine:
                assert outcomes[tid]["status"] == receipt["verdict"] == entry["verdict"]
                assert receipt["binding"]["engine_source_sha256"] == current_engine_digest
            else:
                # Pre-upgrade 0.9.7 receipts must never falsely qualify under 0.18.0.
                assert outcomes[tid]["status"] == "NOT_RUN"
                assert receipt["binding"]["engine_source_sha256"] != current_engine_digest
                assert receipt["verdict"] == entry["verdict"]
            assert receipt["verdict"] in {"PASS", "FAIL"}
            assert receipt["seed"] == audit["seed"] == 0
            assert receipt["error"] is None
            assert isinstance(receipt["all_finite"], bool)
            if receipt["verdict"] == "PASS":
                assert receipt["all_finite"] is True
            assert receipt["unintended_rng_deviations"] == 0
            assert receipt["completed_steps"] == task.steps == entry["completed_steps"]
            assert audit["started_at"] <= receipt["completed_at"] <= audit["completed_at"]
            assert len(receipt["observations"]) == 24
            assert [o["step"] for o in receipt["observations"]] == task.observation_steps()
            grade = grade_sustained_observations(task, receipt["observations"],
                completed_steps=task.steps, all_finite=receipt["all_finite"], unintended_rng_deviations=0)
            assert grade["status"] == receipt["verdict"]
            assert grade["terminal_passing"] == receipt["terminal_passing"]
            artifacts = receipt["artifacts"]
            if is_current_engine:
                assert artifacts["implementation"] == task.host_definition["implementation"]
            assert artifacts["particlegan_version"] == cohort_version
            assert artifacts["memory_policy"] == candidates[cid].memory_policy
            # Budgets belong to tasks. All optimizer/loss/prior choices belong
            # to one unchanged recipe across the complete task suite.
            recipe = {k: v for k, v in artifacts["resolved_recipe"].items() if k != "total_steps"}
            if global_recipe is None:
                global_recipe = recipe
            assert recipe == global_recipe, (cid, tid)
            sessions = [artifacts["online_execution"]]
            if "cyclegan" in artifacts:
                sessions.append(artifacts["cyclegan"]["reverse_online_execution"])
            for session in sessions:
                assert session["max_real_batch"] == session["max_fake_batch"] == 1
                assert session["updates"] == task.steps
                assert session["replayed_examples"] == 0
                assert session["gradient_accumulation_steps"] == 1
            if "transport" in artifacts:
                assert artifacts["transport"]["target_retained"] is False
            assert artifacts["gif_sha256"] == entry["gif_sha256"]
            assert_gif_verified(
                ROOT,
                f"reports/forge/{artifacts['goal_gif']}",
                artifacts["gif_sha256"],
                candidate_id=cid,
                task_id=tid,
                expected_frames=24,
            )
            if "simulator_trace" in artifacts:
                assert_trace_verified(
                    ROOT,
                    f"reports/forge/{artifacts['simulator_trace']}",
                    artifacts["simulator_trace_sha256"],
                )
