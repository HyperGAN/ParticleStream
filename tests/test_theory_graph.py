"""Tests for particlestream.theory_graph and inline task capability bindings."""
from __future__ import annotations

import json
from pathlib import Path

from particlegan_forge import TaskSpec, stable_hash

from particlestream.task_capabilities import TASK_CAPABILITIES
from particlestream.theory_graph import (
    CAPABILITIES_SCHEMA,
    THEORY_SCHEMA,
    audit_theory_graph,
    build_capability_matrix,
    check_mechanism_bleed,
    check_theory_doc_bleed,
    load_capabilities,
    load_task_capability_bindings,
    load_theory,
    markdown_heading_slugs,
    render_capability_matrix_markdown,
    render_theory_hub_markdown,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _make_clean_fixture(tmp_path: Path) -> Path:
    """Create a minimal valid Theory <-> Capability <-> Experiment workspace."""
    _write_json(
        tmp_path / "configs/forge/capabilities.json",
        {
            "schema": CAPABILITIES_SCHEMA,
            "schema_version": 1,
            "epistemic_status": "provisional_evolving",
            "description": "Problem-side capability fixture.",
            "capabilities": [
                {
                    "id": "retain_cyclic_modes",
                    "title": "Cyclic Mode Retention",
                    "description": "Hold all discrete modes across sequential arrivals.",
                    "domain_scope": "online_distribution",
                    "primary_observables": ["hq", "modes"],
                    "bypass_risks": ["Single-check pass hides oscillation."],
                },
                {
                    "id": "track_latent_velocity",
                    "title": "Latent Velocity Tracking",
                    "description": "Infer motion direction from preceding observations.",
                    "domain_scope": "causal_memory",
                    "primary_observables": ["direction_acc"],
                    "bypass_risks": ["Boundary frames leak direction."],
                },
                {
                    "id": "unisolated_demand",
                    "title": "Unisolated Horizon Stability",
                    "description": "Sustain multi-step rollout without drift.",
                    "domain_scope": "physical_dynamics",
                    "primary_observables": ["rollout_rmse"],
                    "bypass_risks": ["One-step error hides compounding drift."],
                },
                {
                    "id": "unexplained_demand",
                    "title": "High-Dimensional Articulated Precision",
                    "description": "Predict coordinated displacements across many joints.",
                    "domain_scope": "physical_dynamics",
                    "primary_observables": ["rmse_m"],
                    "bypass_risks": ["Zero motion gives small raw error."],
                },
            ],
        },
    )
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "docs/theory.md").write_text(
        "# Pure Online Learning Theory\n\n"
        "### Principle A: Single Arrival Causality\n\n"
        "Updates observe one arrival at a time.\n\n"
        "### 1. Measure Retention\n\n"
        "Sequential arrivals require decoupled support memory.\n\n"
        "### 2. Horizon Rollout Stability\n\n"
        "Multi-step rollouts amplify one-step bias.\n",
        encoding="utf-8",
    )
    _write_json(
        tmp_path / "configs/forge/theory.json",
        {
            "schema": THEORY_SCHEMA,
            "schema_version": 1,
            "epistemic_status": "provisional_evolving",
            "doc_path": "docs/theory.md",
            "learnings_doc_path": "docs/theory-learnings.md",
            "principles": [
                {
                    "id": "single-arrival-causality",
                    "title": "Single Arrival Causality",
                    "doc_anchor": "principle-a-single-arrival-causality",
                    "statement": "Every update observes one chronological sample.",
                    "capabilities": ["retain_cyclic_modes", "track_latent_velocity"],
                }
            ],
            "theories": [
                {
                    "id": "measure-retention",
                    "title": "Measure Retention",
                    "status": "active",
                    "doc_anchor": "1-measure-retention",
                    "statement": "Sequential arrivals require frequency-decoupled mode retention.",
                    "falsifier": "Mode count drops below full support during dwell blocks.",
                    "predictions": ["Sharp valid samples are prerequisite to low TV."],
                    "capabilities": ["retain_cyclic_modes", "track_latent_velocity"],
                },
                {
                    "id": "horizon-rollout-stability",
                    "title": "Horizon Rollout Stability",
                    "status": "proposed",
                    "doc_anchor": "2-horizon-rollout-stability",
                    "statement": "Closed-loop rollout error compounds superlinearly.",
                    "falsifier": "One-step accuracy automatically guarantees rollout stability.",
                    "predictions": ["Rollout probes separate tied one-step learners."],
                    "capabilities": ["unisolated_demand"],
                },
            ],
        },
    )
    _write_json(
        tmp_path / "configs/forge/tasks/task_modes.json",
        {
            "id": "task_modes",
            "evaluation": {"thresholds": [["hq", ">=", 0.9], ["modes", "==", 4.0]]},
            "capabilities": {"isolates": ["retain_cyclic_modes"], "exercises": []},
            "isolation_metrics": {"retain_cyclic_modes": ["hq", "modes"]},
        },
    )
    _write_json(
        tmp_path / "configs/forge/tasks/task_velocity.json",
        {
            "id": "task_velocity",
            "evaluation": {"thresholds": [["direction_acc", ">=", 0.9]]},
            "capabilities": {
                "isolates": ["track_latent_velocity"],
                "exercises": ["retain_cyclic_modes"],
            },
            "isolation_metrics": {"track_latent_velocity": ["direction_acc"]},
        },
    )
    _write_json(
        tmp_path / "configs/forge/tasks/task_articulated.json",
        {
            "id": "task_articulated",
            "evaluation": {"thresholds": [["rmse_m", "<=", 0.005]]},
            "capabilities": {
                "isolates": ["unexplained_demand"],
                "exercises": ["track_latent_velocity"],
            },
            "isolation_metrics": {"unexplained_demand": ["rmse_m"]},
        },
    )
    return tmp_path


def test_real_repo_theory_graph_audits_cleanly():
    caps = load_capabilities(REPO_ROOT)
    theory = load_theory(REPO_ROOT)
    bindings = load_task_capability_bindings(REPO_ROOT)

    assert caps["schema"] == CAPABILITIES_SCHEMA
    assert theory["schema"] == THEORY_SCHEMA
    assert len(bindings) == 21
    assert set(bindings) == set(TASK_CAPABILITIES)

    audit = audit_theory_graph(REPO_ROOT)
    assert audit["ok"] is True, f"Unexpected audit errors: {audit['errors']}"
    assert audit["errors"] == []
    assert audit["summary"]["tasks"] == 21
    assert audit["summary"]["capabilities"] == 19
    assert audit["summary"]["principles"] == 3
    assert audit["summary"]["theories"] == 8

    # Every real task deduces at least one theory through its capabilities
    for task_id in TASK_CAPABILITIES:
        assert audit["deduced_task_theories"][task_id], f"{task_id} deduced no theories"
    assert "articulated-kinematic-spectral-bottleneck" in audit["deduced_task_theories"]["seq_robotics_hand_reach"]
    assert "hybrid-contact-regime-switching" in audit["deduced_task_theories"]["seq_robotics_fetch_push"]

    # All five structural research-gap lists are now closed across 21 tasks and 8 theories.
    assert audit["gaps"]["unisolated_capabilities"] == []
    assert audit["gaps"]["unexercised_capabilities"] == []
    assert audit["gaps"]["unexplained_capabilities"] == []
    assert audit["gaps"]["untested_theories"] == []
    assert audit["gaps"]["contested_theories"] == []

    # Every capability passes mechanism bleed guard and docs/theory.md is pure
    for cap in caps["capabilities"]:
        assert check_mechanism_bleed(cap) == []
    assert check_theory_doc_bleed((REPO_ROOT / "docs/theory.md").read_text(encoding="utf-8")) == []


def test_real_repo_tasks_load_through_taskspec_without_fingerprint_drift():
    for path in sorted((REPO_ROOT / "configs/forge/tasks").glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert "capabilities" in raw
        assert "isolation_metrics" in raw
        for forbidden in ("theory", "theories", "law", "laws"):
            assert forbidden not in raw

        spec_with_caps = TaskSpec.from_dict(raw)
        stripped = {k: v for k, v in raw.items() if k not in {"capabilities", "isolation_metrics"}}
        spec_without_caps = TaskSpec.from_dict(stripped)
        assert stable_hash(spec_with_caps.to_dict()) == stable_hash(spec_without_caps.to_dict())


def test_real_repo_capability_matrix_and_renderers():
    audit = audit_theory_graph(REPO_ROOT)
    matrix = build_capability_matrix(REPO_ROOT)

    assert matrix["summary"]["capabilities"] == 19
    assert matrix["summary"]["isolated_capabilities"] == 19
    assert matrix["summary"]["unisolated_capabilities"] == 0
    assert len(matrix["families"]) >= 1
    assert matrix["families"][0] == "GAIL-BCAP"
    if "SubspacePrior-BCAP" in matrix["families"] and "ResidualPrior-BCAP" in matrix["families"]:
        assert matrix["families"].index("SubspacePrior-BCAP") < matrix["families"].index("ResidualPrior-BCAP")

    # Newly isolated closed-loop rollout probe starts unmeasured (not_run) rather than no_probe.
    for fam in matrix["families"]:
        assert matrix["cells"]["sustain_multi_step_closed_loop_physical_rollout"][fam]["status"] in {
            "not_run", "pass", "fail", "partial",
        }

    matrix_md = render_capability_matrix_markdown(matrix)
    assert "## Capability Matrix" in matrix_md
    assert "sustain_multi_step_closed_loop_physical_rollout" in matrix_md
    assert "GAIL-BCAP" in matrix_md

    hub_md = render_theory_hub_markdown(REPO_ROOT, audit=audit, matrix=matrix)
    assert "# ParticleStream Theory, Capability & Experiment Hub" in hub_md
    assert "## Cross-Cutting Principles" in hub_md
    assert "## Modular Theories" in hub_md
    assert "## Problem-Side Capabilities & Gate Witnesses" in hub_md
    assert "## Open Research & Discovery Gaps" in hub_md
    assert "## Capability Matrix" in hub_md


def test_bootstrap_workspace_preserves_inline_task_capabilities(tmp_path: Path):
    from particlestream.suite import bootstrap_workspace

    ws = bootstrap_workspace(tmp_path)
    tasks_dir = ws.tasks_dir
    assert len(list(tasks_dir.glob("*.json"))) == 21
    for path in sorted(tasks_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw["capabilities"] == TASK_CAPABILITIES[path.stem]["capabilities"]
        assert raw["isolation_metrics"] == TASK_CAPABILITIES[path.stem]["isolation_metrics"]


def test_mechanism_bleed_guard_rejects_all_solution_terms():
    for term in (
        "bcap",
        "gail",
        "transport",
        "subspace",
        "residual",
        "ema",
        "adam",
        "dualnorm",
        "unified",
        "bispf",
        "ka2",
        "replay",
        "sherman_morrison",
        "schedule_free",
        "matern",
        "sobolev",
    ):
        hits = check_mechanism_bleed({
            "id": f"probe_{term}_check",
            "title": "Clean title",
            "description": "Clean description.",
        })
        assert term in hits, f"Expected bleed guard to reject {term!r}"

    # Also catches bleed in title and description, not just id
    assert "gail" in check_mechanism_bleed({
        "id": "clean_capability",
        "title": "Use GAIL Imitation",
        "description": "Clean description.",
    })
    assert "replay" in check_mechanism_bleed({
        "id": "clean_capability",
        "title": "Clean Title",
        "description": "Retain modes without replay buffers.",
    })
    assert check_mechanism_bleed({
        "id": "retain_modes_across_dwells",
        "title": "Mode Retention Across Correlated Dwells",
        "description": "Preserve all target modes across sequential single-arrival blocks.",
    }) == []


def test_theory_doc_bleed_guard_and_heading_slugs():
    assert check_theory_doc_bleed(
        "# Theory\n\nUse online-gail-bcap-snr with DualNorm and Sherman-Morrison updates."
    ) == ["bcap", "dualnorm", "gail", "online-gail-bcap-snr", "sherman_morrison"]

    # Fenced code blocks are stripped for heading extraction
    slugs = markdown_heading_slugs(
        "# Title\n```md\n## Ignored Heading\n```\n### 1. First Law\n### 1. First Law\n"
    )
    assert "title" in slugs
    assert "ignored-heading" not in slugs
    assert "1-first-law" in slugs
    assert "1-first-law-1" in slugs


def test_audit_detects_all_structural_violations(tmp_path: Path):
    root = _make_clean_fixture(tmp_path)
    clean = audit_theory_graph(root)
    assert clean["ok"] is True
    assert clean["gaps"] == {
        "unisolated_capabilities": ["unisolated_demand"],
        "unexercised_capabilities": ["unisolated_demand"],
        "unexplained_capabilities": ["unexplained_demand"],
        "untested_theories": ["horizon-rollout-stability"],
        "contested_theories": [],
    }
    assert clean["deduced_task_theories"]["task_modes"] == ["measure-retention"]
    assert clean["deduced_task_theories"]["task_velocity"] == ["measure-retention"]
    assert clean["deduced_task_theories"]["task_articulated"] == ["measure-retention"]
    assert clean["deduced_theory_tasks"]["measure-retention"] == [
        "task_articulated",
        "task_modes",
        "task_velocity",
    ]

    # Dynamic receipt-driven contested theory detection
    contested_audit = audit_theory_graph(
        root,
        receipts=[
            {"candidate_id": "cand-a", "task_id": "task_modes", "verdict": "PASS"},
            {"candidate_id": "cand-a", "task_id": "task_velocity", "verdict": "FAIL"},
        ],
    )
    assert contested_audit["gaps"]["contested_theories"] == ["measure-retention"]

    # 1. Mechanism bleed on capability
    cap_path = root / "configs/forge/capabilities.json"
    caps = json.loads(cap_path.read_text(encoding="utf-8"))
    caps["capabilities"][0]["description"] = "Solve using BCAP and replay."
    caps["capabilities"][0]["theory_anchors"] = ["docs/theory.md#1-measure-retention"]
    _write_json(cap_path, caps)
    res = audit_theory_graph(root)
    codes = {e["code"] for e in res["errors"]}
    assert not res["ok"]
    assert "mechanism_bleed" in codes
    assert "bidirectional_backref_forbidden" in codes


def test_audit_rejects_bad_anchors_doc_bleed_legacy_sidecars_and_direct_task_tags(tmp_path: Path):
    root = _make_clean_fixture(tmp_path)

    # Inject pure-theory bleed into docs/theory.md and break an anchor
    (root / "docs/theory.md").write_text(
        "# Pure Theory\n\n### Principle A: Single Arrival Causality\n\n"
        "Tested with online-gail-bcap-snr and Adam.\n",
        encoding="utf-8",
    )

    # Inject legacy taxonomy key into theory.json
    th_path = root / "configs/forge/theory.json"
    th = json.loads(th_path.read_text(encoding="utf-8"))
    th["laws"] = []
    _write_json(th_path, th)

    # Inject direct theory tag + overlapping capability + bad isolation_metric on a task
    task_path = root / "configs/forge/tasks/task_modes.json"
    task = json.loads(task_path.read_text(encoding="utf-8"))
    task["laws"] = ["law1"]
    task["capabilities"]["exercises"] = ["retain_cyclic_modes"]
    task["isolation_metrics"]["retain_cyclic_modes"] = ["renamed_nonexistent_metric"]
    task["isolation_metrics"]["track_latent_velocity"] = ["hq"]
    _write_json(task_path, task)

    # Inject legacy task-documentation sidecar
    _write_json(root / "configs/forge/task-documentation/task_modes.json", {"task_id": "task_modes"})

    res = audit_theory_graph(root)
    codes = {e["code"] for e in res["errors"]}
    assert not res["ok"]
    assert "theory_doc_mechanism_bleed" in codes
    assert "missing_doc_anchor" in codes
    assert "legacy_theory_taxonomy_forbidden" in codes
    assert "direct_task_theory_forbidden" in codes
    assert "capability_role_overlap" in codes
    assert "unknown_isolation_metric" in codes
    assert "orphan_isolation_metric" in codes
    assert "legacy_sidecars_forbidden" in codes


def test_capability_matrix_statuses_and_single_global_representative(tmp_path: Path):
    root = _make_clean_fixture(tmp_path)
    # Add a second task isolating retain_cyclic_modes so we can verify PARTIAL
    _write_json(
        root / "configs/forge/tasks/task_modes_dwell.json",
        {
            "id": "task_modes_dwell",
            "evaluation": {"thresholds": [["modes", "==", 4.0]]},
            "capabilities": {"isolates": ["retain_cyclic_modes"], "exercises": []},
            "isolation_metrics": {"retain_cyclic_modes": ["modes"]},
        },
    )
    # Declare two candidates in the same family; each passes a different task (must NOT mix winners!)
    _write_json(
        root / "configs/forge/ideas/online-fam-a-v1.json",
        {"id": "online-fam-a-v1", "technique": "FamA", "options": {"memory_policy": {"replay_policy": "none"}}},
    )
    _write_json(
        root / "configs/forge/ideas/online-fam-a-v2.json",
        {"id": "online-fam-a-v2", "technique": "FamA", "options": {"memory_policy": {"replay_policy": "none"}}},
    )
    _write_json(
        root / "configs/forge/ideas/online-fam-b.json",
        {"id": "online-fam-b", "technique": "FamB", "options": {"memory_policy": {"replay_policy": "none"}}},
    )

    receipts = [
        # FamA v1: passes task_modes + task_velocity (2 passes), fails task_modes_dwell
        {"candidate_id": "online-fam-a-v1", "task_id": "task_modes", "verdict": "PASS"},
        {"candidate_id": "online-fam-a-v1", "task_id": "task_modes_dwell", "verdict": "FAIL"},
        {"candidate_id": "online-fam-a-v1", "task_id": "task_velocity", "verdict": "PASS"},
        {"candidate_id": "online-fam-a-v1", "task_id": "task_articulated", "verdict": "BLOCKED"},
        # FamA v2: passes task_modes_dwell only (1 pass) — must NOT combine with v1!
        {"candidate_id": "online-fam-a-v2", "task_id": "task_modes", "verdict": "FAIL"},
        {"candidate_id": "online-fam-a-v2", "task_id": "task_modes_dwell", "verdict": "PASS"},
        # FamB: fails task_modes & task_modes_dwell, leaves task_velocity unrun
        {"candidate_id": "online-fam-b", "task_id": "task_modes", "verdict": "FAIL"},
        {"candidate_id": "online-fam-b", "task_id": "task_modes_dwell", "verdict": "FAIL"},
    ]

    matrix = build_capability_matrix(root, receipts=receipts)
    assert matrix["representatives"]["FamA"] == "online-fam-a-v1"
    assert matrix["cells"]["retain_cyclic_modes"]["FamA"]["status"] == "partial"
    assert matrix["cells"]["retain_cyclic_modes"]["FamA"]["passing_tasks"] == ["task_modes"]
    assert matrix["cells"]["retain_cyclic_modes"]["FamA"]["failing_tasks"] == ["task_modes_dwell"]
    assert matrix["cells"]["track_latent_velocity"]["FamA"]["status"] == "pass"
    assert matrix["cells"]["unexplained_demand"]["FamA"]["status"] == "blocked"
    assert matrix["cells"]["unisolated_demand"]["FamA"]["status"] == "no_probe"

    assert matrix["cells"]["retain_cyclic_modes"]["FamB"]["status"] == "fail"
    assert matrix["cells"]["track_latent_velocity"]["FamB"]["status"] == "not_run"

    # Leaderboard injection path also works cleanly
    lb_matrix = build_capability_matrix(
        root,
        leaderboard={
            "families": {
                "SynthFam": {
                    "candidate_id": "online-synth",
                    "tasks": {
                        "task_modes": "PASS",
                        "task_modes_dwell": "PASS",
                        "task_velocity": "FAIL",
                    },
                }
            }
        },
    )
    assert lb_matrix["cells"]["retain_cyclic_modes"]["SynthFam"]["status"] == "pass"
    assert lb_matrix["cells"]["track_latent_velocity"]["SynthFam"]["status"] == "fail"
    assert lb_matrix["cells"]["unexplained_demand"]["SynthFam"]["status"] == "not_run"


def test_theory_graph_module_is_torch_free():
    """theory_graph, studies, and task_capabilities must have zero torch/ML imports."""
    import ast

    for rel in (
        "particlestream/theory_graph.py",
        "particlestream/studies.py",
        "particlestream/task_capabilities.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & {"torch", "numpy", "particlegan", "particlegan_forge"}), (
            f"{rel} must remain pure stdlib, found {sorted(imported)}"
        )
