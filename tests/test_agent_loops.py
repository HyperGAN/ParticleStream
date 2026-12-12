"""Unit tests for ParticleStream executable agent discovery loops."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest

from particlestream.agent_loops import (
    BACKLOG_SCHEMA,
    EVENT_STATUSES,
    LOOP_EVENT_SCHEMA,
    LOOP_TYPES,
    PLAYBOOK_PATHS,
    PROMPT_PACKET_SCHEMA,
    build_discovery_backlog,
    build_loop_prompt,
    main,
    record_loop_event,
    render_backlog_markdown,
    render_history_markdown,
    summarize_loop_history,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _rich_audit() -> dict:
    return {
        "ok": True,
        "errors": [],
        "gaps": {
            "unisolated_capabilities": ["cap_exercised_only", "cap_completely_untested"],
            "unexercised_capabilities": ["cap_completely_untested"],
            "unexplained_capabilities": ["cap_empirical_only"],
            "untested_theories": ["theory_untested"],
            "contested_theories": ["theory_contested"],
        },
        "deduced_task_theories": {
            "seq_img_round_robin_bars4": ["theory_online_retention"],
            "seq_robotics_fetch_push": ["theory_contact_impulse"],
            "seq_robotics_hand_reach": ["theory_articulated_reach"],
        },
        "deduced_theory_tasks": {
            "theory_online_retention": ["seq_img_round_robin_bars4"],
            "theory_contact_impulse": ["seq_robotics_fetch_push"],
            "theory_articulated_reach": ["seq_robotics_hand_reach"],
            "theory_untested": [],
        },
        "summary": {
            "capabilities": 9,
            "theories": 4,
            "tasks": 3,
        },
    }


def _rich_matrix() -> dict:
    return {
        "capabilities": [
            "cap_retention",
            "cap_contact_push",
            "cap_hand_reach",
            "cap_partial_split",
            "cap_blocked_host",
            "cap_stubborn_fail",
            "cap_unmeasured_frontier",
            "cap_matrix_no_probe",
        ],
        "families": ["Baseline-BCAP", "GAIL-BCAP", "FeaturePrior-BCAP"],
        "cells": {
            "cap_retention": {
                "Baseline-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["seq_img_dwell_bars4"],
                    "isolated_tasks": ["seq_img_dwell_bars4"],
                },
                "FeaturePrior-BCAP": {
                    "status": "pass",
                    "passing_tasks": ["seq_img_dwell_bars4"],
                    "failing_tasks": [],
                    "isolated_tasks": ["seq_img_dwell_bars4"],
                },
                "GAIL-BCAP": {
                    "status": "pass",
                    "passing_tasks": ["seq_img_dwell_bars4"],
                    "failing_tasks": [],
                    "isolated_tasks": ["seq_img_dwell_bars4"],
                },
            },
            "cap_contact_push": {
                "Baseline-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["seq_robotics_fetch_push"],
                    "isolated_tasks": ["seq_robotics_fetch_push"],
                },
                "FeaturePrior-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["seq_robotics_fetch_push"],
                    "isolated_tasks": ["seq_robotics_fetch_push"],
                },
                "GAIL-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["seq_robotics_fetch_push"],
                    "isolated_tasks": ["seq_robotics_fetch_push"],
                },
            },
            "cap_hand_reach": {
                "Baseline-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["seq_robotics_hand_reach"],
                    "isolated_tasks": ["seq_robotics_hand_reach"],
                },
                "FeaturePrior-BCAP": {
                    "status": "pass",
                    "passing_tasks": ["seq_robotics_hand_reach"],
                    "failing_tasks": [],
                    "isolated_tasks": ["seq_robotics_hand_reach"],
                },
                "GAIL-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["seq_robotics_hand_reach"],
                    "isolated_tasks": ["seq_robotics_hand_reach"],
                },
            },
            "cap_partial_split": {
                "Baseline-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["task_a", "task_b"],
                    "isolated_tasks": ["task_a", "task_b"],
                },
                "FeaturePrior-BCAP": {
                    "status": "pass",
                    "passing_tasks": ["task_a", "task_b"],
                    "failing_tasks": [],
                    "isolated_tasks": ["task_a", "task_b"],
                },
                "GAIL-BCAP": {
                    "status": "partial",
                    "passing_tasks": ["task_a"],
                    "failing_tasks": ["task_b"],
                    "isolated_tasks": ["task_a", "task_b"],
                },
            },
            "cap_blocked_host": {
                "Baseline-BCAP": {
                    "status": "blocked",
                    "passing_tasks": [],
                    "failing_tasks": [],
                    "isolated_tasks": ["task_blocked"],
                },
                "FeaturePrior-BCAP": {
                    "status": "blocked",
                    "passing_tasks": [],
                    "failing_tasks": [],
                    "isolated_tasks": ["task_blocked"],
                },
                "GAIL-BCAP": {
                    "status": "blocked",
                    "passing_tasks": [],
                    "failing_tasks": [],
                    "isolated_tasks": ["task_blocked"],
                },
            },
            "cap_stubborn_fail": {
                "Baseline-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["task_stubborn"],
                    "isolated_tasks": ["task_stubborn"],
                },
                "FeaturePrior-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["task_stubborn"],
                    "isolated_tasks": ["task_stubborn"],
                },
                "GAIL-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["task_stubborn"],
                    "isolated_tasks": ["task_stubborn"],
                },
            },
            "cap_unmeasured_frontier": {
                "Baseline-BCAP": {
                    "status": "fail",
                    "passing_tasks": [],
                    "failing_tasks": ["task_unmeasured"],
                    "isolated_tasks": ["task_unmeasured"],
                },
                "FeaturePrior-BCAP": {
                    "status": "not_run",
                    "passing_tasks": [],
                    "failing_tasks": [],
                    "isolated_tasks": ["task_unmeasured"],
                },
                "GAIL-BCAP": {
                    "status": "not_run",
                    "passing_tasks": [],
                    "failing_tasks": [],
                    "isolated_tasks": ["task_unmeasured"],
                },
            },
            "cap_matrix_no_probe": {
                "Baseline-BCAP": {
                    "status": "no_probe",
                    "passing_tasks": [],
                    "failing_tasks": [],
                    "isolated_tasks": [],
                },
                "FeaturePrior-BCAP": {
                    "status": "no_probe",
                    "passing_tasks": [],
                    "failing_tasks": [],
                    "isolated_tasks": [],
                },
                "GAIL-BCAP": {
                    "status": "no_probe",
                    "passing_tasks": [],
                    "failing_tasks": [],
                    "isolated_tasks": [],
                },
            },
            # Extra pass cells so GAIL-BCAP is unambiguously the frontier family
            "cap_extra_1": {
                "Baseline-BCAP": {"status": "fail", "passing_tasks": [], "failing_tasks": ["t1"], "isolated_tasks": ["t1"]},
                "FeaturePrior-BCAP": {"status": "fail", "passing_tasks": [], "failing_tasks": ["t1"], "isolated_tasks": ["t1"]},
                "GAIL-BCAP": {"status": "pass", "passing_tasks": ["t1"], "failing_tasks": [], "isolated_tasks": ["t1"]},
            },
            "cap_extra_2": {
                "Baseline-BCAP": {"status": "fail", "passing_tasks": [], "failing_tasks": ["t2"], "isolated_tasks": ["t2"]},
                "FeaturePrior-BCAP": {"status": "fail", "passing_tasks": [], "failing_tasks": ["t2"], "isolated_tasks": ["t2"]},
                "GAIL-BCAP": {"status": "pass", "passing_tasks": ["t2"], "failing_tasks": [], "isolated_tasks": ["t2"]},
            },
            "cap_extra_3": {
                "Baseline-BCAP": {"status": "fail", "passing_tasks": [], "failing_tasks": ["t3"], "isolated_tasks": ["t3"]},
                "FeaturePrior-BCAP": {"status": "fail", "passing_tasks": [], "failing_tasks": ["t3"], "isolated_tasks": ["t3"]},
                "GAIL-BCAP": {"status": "pass", "passing_tasks": ["t3"], "failing_tasks": [], "isolated_tasks": ["t3"]},
            },
        },
        "summary": {"families": 3, "capabilities": 11},
    }


def _rich_studies() -> list[dict]:
    return [
        {
            "id": "study-fetch-push-contact-b",
            "title": "Second competing hill-climb study on FetchPush contact impulse",
            "loop_type": "hill_climb",
            "status": "ready",
            "candidate": "online-gail-bcap-contact-v2",
            "control": "online-gail-bcap-kinematic-equivariant",
            "target_capabilities": ["cap_contact_push"],
            "target_theories": ["theory_contact_impulse"],
            "target_tasks": ["seq_robotics_fetch_push"],
            "hypothesis": "Alternate piecewise-linear contact prior reduces FetchPush error.",
            "prediction": "position_delta_rmse_m <= 0.005 on 5/5 terminal checks",
            "falsifier": "position_delta_rmse_m > 0.005 or regression on any required Tier 1 task",
        },
        {
            "id": "study-fetch-push-contact-a",
            "title": "Close FetchPush non-prehensile contact impulse gap",
            "loop_type": "hill_climb",
            "status": "planned",
            "candidate": "online-gail-bcap-contact-v1",
            "control": "online-gail-bcap-kinematic-equivariant",
            "target_capabilities": ["cap_contact_push"],
            "target_theories": ["theory_contact_impulse"],
            "target_tasks": ["seq_robotics_fetch_push"],
            "hypothesis": "Discontinuity-aware local contact modeling lowers FetchPush delta RMSE below 5 mm.",
            "prediction": "position_delta_rmse_m <= 0.005 on 5/5 terminal checks",
            "falsifier": "position_delta_rmse_m > 0.005 or regression on any required Tier 1 task",
        },
        {
            "id": "study-stubborn-falsified",
            "title": "Failed global tweak on stubborn capability",
            "loop_type": "hill_climb",
            "status": "falsified",
            "candidate": "online-gail-bcap-stubborn-try1",
            "control": "online-gail-bcap-kinematic-equivariant",
            "target_capabilities": ["cap_stubborn_fail"],
            "target_theories": ["theory_falsified_via_study"],
            "target_tasks": ["task_stubborn"],
            "hypothesis": "Higher prior capacity alone resolves stubborn failure.",
            "falsifier": "task_stubborn remains FAIL at terminal checks",
            "readout": {"status": "falsified", "conclusion": "No gain; hidden obstruction likely."},
        },
        {
            "id": "study-open-exp-contrast",
            "title": "Design novel contrast probe",
            "loop_type": "experiment",
            "status": "planned",
            "candidate": "online-gail-bcap-kinematic-equivariant",
            "control": "online-feature-prior-bce",
            "target_capabilities": ["cap_novel_exp"],
            "target_theories": [],
            "target_tasks": [],
            "hypothesis": "Isolate contrast behavior cleanly.",
        },
        {
            "id": "study-open-cap-diagnosis",
            "title": "Diagnose novel capability demand",
            "loop_type": "capability",
            "status": "draft",
            "target_capabilities": ["cap_brand_new_diag"],
            "target_tasks": ["seq_robotics_fetch_push"],
            "hypothesis": "Separate contact onset from steady sliding.",
        },
        {
            "id": "study-open-theory-derivation",
            "title": "Derive formal bound for sequential dwell",
            "loop_type": "theory",
            "status": "planned",
            "target_capabilities": ["cap_retention"],
            "target_theories": ["theory_dwell_bound"],
            "hypothesis": "Dwell forgetting scales with correlation length.",
        },
        {
            "id": "study-open-standalone-hc",
            "title": "Standalone planned hill climb",
            "loop_type": "hill_climb",
            "status": "ready",
            "candidate": "online-gail-bcap-next",
            "control": "online-gail-bcap-kinematic-equivariant",
            "target_capabilities": ["cap_not_in_matrix"],
            "target_tasks": ["seq_robotics_hand_reach"],
            "hypothesis": "Joint-angle symmetry improves HandReach.",
        },
    ]


def test_playbooks_exist_and_are_concise():
    readme = REPO_ROOT / "docs/agent-loops/README.md"
    assert readme.is_file()
    readme_text = readme.read_text(encoding="utf-8")
    for cmd in (
        "particlestream discover backlog",
        "particlestream loop prompt",
        "particlestream loop log",
    ):
        assert cmd in readme_text

    for loop_type, rel_path in PLAYBOOK_PATHS.items():
        path = REPO_ROOT / rel_path
        assert path.is_file(), f"missing playbook for {loop_type}: {rel_path}"
        lines = path.read_text(encoding="utf-8").splitlines()
        assert 30 <= len(lines) <= 150, f"playbook {rel_path} should be concise ({len(lines)} lines)"


def test_build_discovery_backlog_all_four_loops_and_ranking(tmp_path):
    audit = _rich_audit()
    matrix = _rich_matrix()
    studies = _rich_studies()

    backlog = build_discovery_backlog(tmp_path, audit=audit, matrix=matrix, studies=studies)

    assert backlog["schema"] == BACKLOG_SCHEMA
    assert backlog["schema_version"] == 1
    assert backlog["loop_filter"] == "all"
    assert backlog["frontier_family"] == "GAIL-BCAP"
    assert backlog["audit_ok"] is True
    assert backlog["audit_error_count"] == 0
    assert backlog["total_items"] == backlog["returned_items"] == len(backlog["items"])

    # Every one of the 4 loop types must be represented
    for lt in LOOP_TYPES:
        assert backlog["counts_by_loop"][lt] >= 1

    required_keys = {
        "id",
        "priority",
        "loop_type",
        "target_id",
        "target_kind",
        "title",
        "reason",
        "evidence",
        "playbook",
        "suggested_commands",
        "acceptance_gates",
    }
    for item in backlog["items"]:
        assert set(item.keys()) == required_keys
        assert item["loop_type"] in LOOP_TYPES
        assert 0 <= item["priority"] <= 100
        assert item["playbook"] == PLAYBOOK_PATHS[item["loop_type"]]
        assert item["suggested_commands"]
        assert item["acceptance_gates"]

    # Priorities must be non-increasing
    priorities = [item["priority"] for item in backlog["items"]]
    assert priorities == sorted(priorities, reverse=True)

    # Specific priority ordering invariants:
    by_id = {item["id"]: item for item in backlog["items"]}
    # Unexercised capability > exercised-only unisolated capability
    assert (
        by_id["experiment:capability:cap_completely_untested"]["priority"]
        > by_id["experiment:capability:cap_exercised_only"]["priority"]
    )
    # Contested theory > unexplained capability > falsified-study theory
    assert (
        by_id["theory:theory:theory_contested"]["priority"]
        > by_id["theory:capability:cap_empirical_only"]["priority"]
        > by_id["theory:theory:theory_falsified_via_study"]["priority"]
    )
    # Universal frontier failure with open study > non-universal frontier failure > not_run
    assert (
        by_id["hill_climb:capability:cap_contact_push"]["priority"]
        > by_id["hill_climb:capability:cap_hand_reach"]["priority"]
        > by_id["hill_climb:capability:cap_unmeasured_frontier"]["priority"]
    )
    # Capability loop picks up partial split, stubborn universal failure after falsified study, and blocked
    assert "capability:capability:cap_partial_split" in by_id
    assert "capability:capability:cap_stubborn_fail" in by_id
    assert "capability:capability:cap_blocked_host" in by_id
    assert "experiment:capability:cap_matrix_no_probe" in by_id
    assert "experiment:theory:theory_untested" in by_id


def test_build_discovery_backlog_deterministic_across_input_order(tmp_path):
    audit1 = _rich_audit()
    audit2 = {
        **audit1,
        "gaps": {k: list(reversed(v)) for k, v in audit1["gaps"].items()},
    }
    matrix1 = _rich_matrix()
    matrix2 = {
        **matrix1,
        "families": list(reversed(matrix1["families"])),
        "cells": dict(reversed(list(matrix1["cells"].items()))),
    }
    studies1 = _rich_studies()
    studies2 = list(reversed(studies1))

    b1 = build_discovery_backlog(tmp_path, audit=audit1, matrix=matrix1, studies=studies1)
    b2 = build_discovery_backlog(tmp_path, audit=audit2, matrix=matrix2, studies=studies2)
    assert b1 == b2

    # Explicitly confirm >1 open hill_climb studies on cap_contact_push deterministically
    # select the lexicographically first study ID ("study-fetch-push-contact-a") regardless of input order.
    hc1 = next(i for i in b1["items"] if i["id"] == "hill_climb:capability:cap_contact_push")
    hc2 = next(i for i in b2["items"] if i["id"] == "hill_climb:capability:cap_contact_push")
    assert hc1["evidence"]["open_studies"] == ["study-fetch-push-contact-a", "study-fetch-push-contact-b"]
    assert hc1["evidence"]["study_candidate"] == "online-gail-bcap-contact-v1"
    assert hc2["evidence"]["study_candidate"] == "online-gail-bcap-contact-v1"
    assert hc1["suggested_commands"] == hc2["suggested_commands"]


def test_build_discovery_backlog_filtering_limit_and_validation(tmp_path):
    audit, matrix, studies = _rich_audit(), _rich_matrix(), _rich_studies()

    for lt in LOOP_TYPES:
        filtered = build_discovery_backlog(
            tmp_path, audit=audit, matrix=matrix, studies=studies, loop_filter=lt
        )
        assert filtered["loop_filter"] == lt
        assert filtered["items"]
        assert all(item["loop_type"] == lt for item in filtered["items"])
        assert filtered["total_items"] == filtered["counts_by_loop"][lt]

    limited = build_discovery_backlog(
        tmp_path, audit=audit, matrix=matrix, studies=studies, limit=3
    )
    assert limited["returned_items"] == 3
    assert len(limited["items"]) == 3
    assert limited["total_items"] > 3

    zero_limited = build_discovery_backlog(
        tmp_path, audit=audit, matrix=matrix, studies=studies, limit=0
    )
    assert zero_limited["returned_items"] == 0
    assert zero_limited["items"] == []
    assert zero_limited["total_items"] > 0

    with pytest.raises(ValueError, match="unsupported loop_filter"):
        build_discovery_backlog(tmp_path, audit=audit, matrix=matrix, studies=studies, loop_filter="bogus")
    with pytest.raises(ValueError, match="limit"):
        build_discovery_backlog(tmp_path, audit=audit, matrix=matrix, studies=studies, limit=-1)


def test_build_discovery_backlog_empty_clean_graph(tmp_path):
    backlog = build_discovery_backlog(tmp_path)
    assert backlog["total_items"] == 0
    assert backlog["returned_items"] == 0
    assert backlog["items"] == []
    assert backlog["counts_by_loop"] == {lt: 0 for lt in LOOP_TYPES}
    assert backlog["frontier_family"] is None
    assert backlog["audit_ok"] is True

    md = render_backlog_markdown(backlog)
    assert "No open discovery items" in md


def test_lazy_integration_with_theory_graph_and_studies_modules(tmp_path, monkeypatch):
    """Verify agent_loops calls particlestream.theory_graph & studies seamlessly when present."""
    fake_tg = types.ModuleType("particlestream.theory_graph")
    fake_tg.audit_theory_graph = lambda root: _rich_audit()
    fake_tg.build_capability_matrix = lambda root: _rich_matrix()
    fake_tg.load_capabilities = lambda root: {
        "capabilities": [{"id": "cap_completely_untested", "title": "Untested Demand", "primary_observables": ["obs_a"], "bypass_risks": ["shortcut_a"]}]
    }
    fake_tg.load_theory = lambda root: {
        "theories": [{"id": "theory_contested", "title": "Contested Law", "doc_anchor": "contested-law", "falsifier": "err > 0.1", "capabilities": ["cap_retention"]}]
    }

    fake_studies = types.ModuleType("particlestream.studies")
    fake_studies.list_studies = lambda root: _rich_studies()

    monkeypatch.setitem(sys.modules, "particlestream.theory_graph", fake_tg)
    monkeypatch.setitem(sys.modules, "particlestream.studies", fake_studies)

    backlog = build_discovery_backlog(tmp_path)
    by_id = {item["id"]: item for item in backlog["items"]}
    assert by_id["experiment:capability:cap_completely_untested"]["evidence"]["capability_title"] == "Untested Demand"
    assert by_id["theory:theory:theory_contested"]["evidence"]["doc_anchor"] == "contested-law"
    assert backlog["frontier_family"] == "GAIL-BCAP"


@pytest.mark.parametrize("loop_type", LOOP_TYPES)
def test_build_loop_prompt_all_loops_embed_agents_invariants(tmp_path, loop_type):
    packet = build_loop_prompt(
        tmp_path,
        loop_type=loop_type,
        audit=_rich_audit(),
        matrix=_rich_matrix(),
        studies=_rich_studies(),
    )

    assert packet["schema"] == PROMPT_PACKET_SCHEMA
    assert packet["loop_type"] == loop_type
    for key in (
        "loop_type",
        "item",
        "protocol_invariants",
        "context_files",
        "verification_commands",
        "deliverable_schema",
        "prompt_markdown",
    ):
        assert key in packet

    assert packet["item"]["loop_type"] == loop_type
    assert packet["item"]["priority"] > 0
    assert PLAYBOOK_PATHS[loop_type] in packet["context_files"]
    assert "AGENTS.md" in packet["context_files"]
    assert packet["verification_commands"]

    md = packet["prompt_markdown"]
    inv_text = "\n".join(packet["protocol_invariants"])
    for needle in (
        "batch_size=1",
        "seed is 0",
        "one global recipe",
        "particlegan",
        "particlegan_forge",
        "numerical pass/fail gates",
        "oracle PASS",
        "destructive FAIL",
        "goal.gif",
        "reports/forge/technique-inventory.md",
        "runs/forge/events.jsonl",
        "runs/forge/loop-events.jsonl",
    ):
        assert needle in inv_text, f"missing invariant {needle!r} in protocol_invariants"
        assert needle in md, f"missing invariant {needle!r} in prompt_markdown"


def test_build_loop_prompt_explicit_target_and_empty_graph(tmp_path):
    audit, matrix, studies = _rich_audit(), _rich_matrix(), _rich_studies()

    # Exact backlog target match
    matched = build_loop_prompt(
        tmp_path,
        loop_type="hill_climb",
        target_id="cap_hand_reach",
        audit=audit,
        matrix=matrix,
        studies=studies,
    )
    assert matched["item"]["target_id"] == "cap_hand_reach"
    assert matched["item"]["evidence"]["gap_kind"] == "frontier_failing_capability"
    assert "configs/forge/tasks/seq_robotics_hand_reach.json" in matched["context_files"]

    # Explicit custom target not in backlog
    custom = build_loop_prompt(
        tmp_path,
        loop_type="capability",
        target_id="custom_unmodeled_failure",
        audit=audit,
        matrix=matrix,
        studies=studies,
    )
    assert custom["item"]["target_id"] == "custom_unmodeled_failure"
    assert custom["item"]["evidence"]["gap_kind"] == "explicit_request"

    # Empty graph graceful prompt
    empty_pkt = build_loop_prompt(tmp_path, loop_type="theory")
    assert empty_pkt["item"]["target_id"] == "none"
    assert empty_pkt["item"]["priority"] == 0
    assert "batch_size=1" in empty_pkt["prompt_markdown"]

    with pytest.raises(ValueError, match="unsupported loop_type"):
        build_loop_prompt(tmp_path, loop_type="unknown")


def test_record_loop_event_and_summarize_history(tmp_path):
    # Missing file handled gracefully
    empty_summary = summarize_loop_history(tmp_path)
    assert empty_summary["total_events"] == 0
    assert empty_summary["unique_targets"] == 0
    assert empty_summary["funnel"]["discovered_to_audited"] is None
    assert empty_summary["active_loops"] == []
    assert empty_summary["dead_ends"] == []

    # Trajectory 1: full conversion discovered -> audited -> verified
    e1 = record_loop_event(
        tmp_path,
        loop_type="experiment",
        action="draft_probe",
        target_id="cap_contact_push",
        status="discovered",
        summary="Drafted 3-curve contact probe",
    )
    assert e1["schema"] == LOOP_EVENT_SCHEMA
    record_loop_event(
        tmp_path,
        loop_type="experiment",
        action="audit_controls",
        target_id="cap_contact_push",
        status="audited",
        artifacts=["configs/forge/tasks/seq_contact_contrast.json"],
        summary="Oracle PASS and 4 destructive FAIL controls verified",
    )
    record_loop_event(
        tmp_path,
        loop_type="experiment",
        action="freeze_baseline",
        target_id="cap_contact_push",
        status="verified",
        artifacts=["runs/forge/gifs/seq_contact_contrast.gif"],
        summary="Baseline receipt and goal.gif verified",
    )

    # Trajectory 2: discovered -> audited (still active)
    record_loop_event(
        tmp_path,
        loop_type="capability",
        action="diagnose_split",
        target_id="cap_partial_split",
        status="discovered",
        summary="Identified conflated contact vs sliding demand",
    )
    record_loop_event(
        tmp_path,
        loop_type="capability",
        action="register_cap",
        target_id="cap_partial_split",
        status="audited",
        summary="Passed mechanism-bleed guard",
    )

    # Trajectory 3: hill_climb discovered -> falsified (dead end, terminal)
    record_loop_event(
        tmp_path,
        loop_type="hill_climb",
        action="start_study",
        target_id="cap_hand_reach",
        status="discovered",
        study_id="study-hand-reach-v1",
        summary="Testing increased subspace rank",
    )
    record_loop_event(
        tmp_path,
        loop_type="hill_climb",
        action="freeze_readout",
        target_id="cap_hand_reach",
        status="falsified",
        study_id="study-hand-reach-v1",
        summary="RMSE stayed at 0.0081m (> 0.005m gate)",
    )

    # Trajectory 4: theory started -> blocked (active AND dead end)
    record_loop_event(
        tmp_path,
        loop_type="theory",
        action="check_anchor",
        target_id="theory_contested",
        status="blocked",
        summary="Missing clean diagnostic sweep",
    )

    # Check tail-friendly compact JSONL on disk
    events_file = tmp_path / "runs/forge/loop-events.jsonl"
    assert events_file.is_file()
    raw_lines = events_file.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 8
    for line in raw_lines:
        parsed = json.loads(line)
        assert parsed["schema"] == LOOP_EVENT_SCHEMA
        assert parsed["status"] in EVENT_STATUSES

    summary = summarize_loop_history(tmp_path, limit=3)
    assert summary["total_events"] == 8
    assert summary["unique_targets"] == 4
    assert len(summary["recent_events"]) == 3
    assert summary["counts_by_loop"] == {
        "experiment": 3,
        "capability": 2,
        "theory": 1,
        "hill_climb": 2,
    }

    # Funnel: 3 targets reached discovered (exp, cap, hc); 2 reached audited (exp, cap); 1 reached verified (exp)
    funnel = summary["funnel"]
    assert funnel["discovered"] == 3
    assert funnel["audited"] == 2
    assert funnel["verified"] == 1
    assert funnel["discovered_to_audited"] == round(2 / 3, 4)
    assert funnel["audited_to_verified"] == 0.5
    assert funnel["discovered_to_verified"] == round(1 / 3, 4)

    active_targets = {(r["loop_type"], r["target_id"]) for r in summary["active_loops"]}
    assert active_targets == {
        ("capability", "cap_partial_split"),
        ("theory", "theory_contested"),
    }
    dead_targets = {(r["loop_type"], r["target_id"]) for r in summary["dead_ends"]}
    assert dead_targets == {
        ("hill_climb", "cap_hand_reach"),
        ("theory", "theory_contested"),
    }

    hist_md = render_history_markdown(summary)
    assert "cap_partial_split" in hist_md
    assert "cap_hand_reach" in hist_md
    assert "3 -> 2 -> 1" in hist_md


def test_record_loop_event_and_history_validation(tmp_path):
    with pytest.raises(ValueError, match="unsupported loop_type"):
        record_loop_event(tmp_path, loop_type="bad", action="x", target_id="t", status="started")
    with pytest.raises(ValueError, match="unsupported status"):
        record_loop_event(tmp_path, loop_type="theory", action="x", target_id="t", status="unknown")
    with pytest.raises(ValueError, match="action"):
        record_loop_event(tmp_path, loop_type="theory", action="  ", target_id="t", status="started")
    with pytest.raises(ValueError, match="target_id"):
        record_loop_event(tmp_path, loop_type="theory", action="x", target_id="", status="started")

    bad_file = tmp_path / "runs/forge/loop-events.jsonl"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSONL"):
        summarize_loop_history(tmp_path)


def test_render_backlog_markdown_and_cli_smoke(tmp_path, capsys):
    md = render_backlog_markdown(
        build_discovery_backlog(
            tmp_path,
            audit=_rich_audit(),
            matrix=_rich_matrix(),
            studies=_rich_studies(),
        )
    )
    assert "# ParticleStream Discovery Backlog" in md
    assert "GAIL-BCAP" in md
    assert "Top Next Action" in md
    assert "docs/agent-loops/" in md

    assert main(["--root", str(tmp_path), "backlog", "--json"]) == 0
    out_bl = json.loads(capsys.readouterr().out)
    assert out_bl["schema"] == BACKLOG_SCHEMA

    assert main(["--root", str(tmp_path), "prompt", "--loop", "experiment", "--target", "cap_demo", "--json"]) == 0
    out_pr = json.loads(capsys.readouterr().out)
    assert out_pr["schema"] == PROMPT_PACKET_SCHEMA
    assert out_pr["item"]["target_id"] == "cap_demo"

    assert (
        main(
            [
                "--root",
                str(tmp_path),
                "log",
                "--loop",
                "experiment",
                "--action",
                "smoke_test",
                "--target",
                "cap_demo",
                "--status",
                "verified",
                "--summary",
                "CLI smoke verified",
            ]
        )
        == 0
    )
    out_lg = json.loads(capsys.readouterr().out)
    assert out_lg["status"] == "verified"

    assert main(["--root", str(tmp_path), "history", "--json"]) == 0
    out_hs = json.loads(capsys.readouterr().out)
    assert out_hs["total_events"] == 1
    assert out_hs["funnel"]["verified"] == 1


def test_disk_fallback_loads_studies_without_studies_module(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "particlestream.studies", None)
    studies_dir = tmp_path / "configs/forge/studies"
    studies_dir.mkdir(parents=True)
    (studies_dir / "study-disk-hc.json").write_text(
        json.dumps(
            {
                "id": "study-disk-hc",
                "title": "Disk fallback hill-climb study",
                "loop_type": "hill_climb",
                "status": "planned",
                "candidate": "online-gail-bcap-disk-v1",
                "control": "online-gail-bcap-kinematic-equivariant",
                "target_capabilities": ["cap_disk_only"],
                "target_tasks": ["seq_robotics_fetch_push"],
                "hypothesis": "Verify disk-backed study discovery.",
            }
        ),
        encoding="utf-8",
    )
    backlog = build_discovery_backlog(tmp_path)
    assert backlog["total_items"] == 1
    assert backlog["items"][0]["id"] == "hill_climb:study:study-disk-hc"
    assert backlog["items"][0]["evidence"]["study_candidate"] == "online-gail-bcap-disk-v1"

