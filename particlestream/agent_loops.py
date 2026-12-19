"""Executable agent discovery loops for ParticleStream's Theory <-> Capability <-> Experiment graph.

Provides deterministic backlog prioritization, token-efficient self-contained prompt
packets, easy-to-tail JSONL event logging (``runs/forge/loop-events.jsonl``), and
history/conversion-rate summarization across four closed discovery loops:

- ``experiment``: close unisolated capabilities, untested theories, or bypassable tasks
- ``capability``: diagnose unexplained frontier failures or shortcut passes into new
  strictly problem-side capabilities
- ``theory``: explain empirical capabilities unbound in ``configs/forge/theory.json`` or revise
  contested theories with concrete falsifiers and preregistered predictions
- ``hill_climb``: close highest-leverage failing isolated capabilities on the frontier
  candidate using one global recipe and a frozen study card

Uses stdlib only at import time and lazily integrates with ``particlestream.theory_graph``
and ``particlestream.studies`` (or accepts injected audit/matrix/studies fixtures).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys
from typing import Any

BACKLOG_SCHEMA = "particlestream_discovery_backlog_v1"
PROMPT_PACKET_SCHEMA = "particlestream_loop_prompt_v1"
LOOP_EVENT_SCHEMA = "particlestream_loop_event_v1"

LOOP_TYPES: tuple[str, ...] = ("experiment", "capability", "theory", "hill_climb")
VALID_LOOP_FILTERS: tuple[str, ...] = ("all", *LOOP_TYPES)
EVENT_STATUSES: tuple[str, ...] = (
    "started",
    "discovered",
    "audited",
    "verified",
    "completed",
    "blocked",
    "falsified",
    "abandoned",
)
_ACTIVE_EVENT_STATUSES = frozenset({"started", "discovered", "audited", "blocked"})
_DEAD_END_STATUSES = frozenset({"falsified", "abandoned", "blocked"})
_OPEN_STUDY_STATUSES = frozenset({"planned", "draft", "active", "in_progress", "ready"})
_FALSIFIED_STUDY_STATUSES = frozenset({"falsified", "contested"})
_LOOP_SORT_ORDER = {loop_type: idx for idx, loop_type in enumerate(LOOP_TYPES)}

DEFAULT_EVENTS_RELPATH = Path("runs/forge/loop-events.jsonl")
DEFAULT_VIEW_ID = "single_stream_stability"

PLAYBOOK_PATHS: dict[str, str] = {
    "experiment": "docs/agent-loops/experiment-discovery.md",
    "capability": "docs/agent-loops/capability-discovery.md",
    "theory": "docs/agent-loops/theory-discovery.md",
    "hill_climb": "docs/agent-loops/recipe-hill-climb.md",
}

PROTOCOL_INVARIANTS: tuple[str, ...] = (
    "Every experiment must execute sequentially with batch_size=1 (replay_policy='none', rehearsal_batch=0).",
    "Protocol seed is 0 only (particlegan.init.deterministic_orthogonal_ and isolated particlegan_forge.NamedStreams); never run seed-only experiments.",
    "Use one global recipe across all tasks and declare recipe deltas explicitly; never tune per-task hyperparameters or add host-owned training repairs.",
    "Every task must execute through particlegan and particlegan_forge, declare numerical pass/fail gates (24 checks, last 5 terminal checks passing), validate with oracle PASS and destructive FAIL controls, and produce an actual-training goal.gif.",
    "Maintain only one generated leaderboard per goal (reports/forge/technique-inventory.md); keep numerical FAIL distinct from BLOCKED, INVALID, INCOMPLETE, and unmeasured outcomes.",
    "Keep logs compact and easy to tail (runs/forge/events.jsonl and runs/forge/loop-events.jsonl); keep bulk GIFs, traces, and checkpoints out of Git (scripts/check_repo_bloat.py).",
    "Stack experiments on busy local GPUs without waiting for free GPUs, or dispatch across 2 Colab workers via ops/colab_forge.py.",
    "Commit and push cleanly as you go, and keep the standing develop -> master PR linked to develop/reports/forge/technique-inventory.md.",
)

LOOP_DEFINITIONS: dict[str, dict[str, Any]] = {
    "experiment": {
        "title": "Experiment Discovery Loop",
        "playbook": PLAYBOOK_PATHS["experiment"],
        "objective": (
            "Close unisolated capabilities, untested theories, or bypassable tasks by designing a "
            "fast batch_size=1 causal-contrast task with oracle PASS + destructive FAIL controls, "
            "an actual-training goal.gif, and live isolation_metrics gate witnesses."
        ),
        "deliverables": [
            "Fast batch_size=1 task spec with declared numerical pass/fail gates",
            "Oracle PASS and destructive FAIL controls proving the scorer rejects shortcuts",
            "Inline capabilities {isolates, exercises} and isolation_metrics gate witnesses",
            "Actual-training goal.gif and source-bound baseline receipt (seed=0)",
        ],
    },
    "capability": {
        "title": "Capability Discovery Loop",
        "playbook": PLAYBOOK_PATHS["capability"],
        "objective": (
            "Diagnose unexplained frontier failures, conflicting partial capability cells, or "
            "shortcut passes into a new strictly problem-side capability (passing the mechanism-bleed "
            "guard) and bind it to tasks via disjoint isolates/exercises and isolation_metrics."
        ),
        "deliverables": [
            "Mechanistic diagnosis distinguishing rival explanations using saved observables",
            "New or refined problem-side capability in configs/forge/capabilities.json (zero mechanism bleed)",
            "Updated inline task bindings (isolates/exercises + isolation_metrics) with clean graph audit",
        ],
    },
    "theory": {
        "title": "Theory Discovery & Revision Loop",
        "playbook": PLAYBOOK_PATHS["theory"],
        "objective": (
            "Formulate falsifiable, implementation-independent explanations for unexplained empirical "
            "capabilities or revise contested/falsified theories across pure docs/theory.md, "
            "configs/forge/theory.json, and empirical docs/theory-learnings.md."
        ),
        "deliverables": [
            "Pure implementation-independent theory update in docs/theory.md (zero recipe/candidate names)",
            "Updated configs/forge/theory.json entry with matching doc_anchor, concrete falsifier, and preregistered predictions",
            "Empirical evidence and postmortem recorded separately in docs/theory-learnings.md",
        ],
    },
    "hill_climb": {
        "title": "Recipe Hill-Climb Loop",
        "playbook": PLAYBOOK_PATHS["hill_climb"],
        "objective": (
            "Close the highest-leverage failing isolated capability on the frontier candidate using "
            "one global recipe, a frozen study card, matched batch_size=1 seed=0 execution (local GPU "
            "or 2 Colab workers), a frozen readout, and refreshed leaderboard/HF surfaces."
        ),
        "deliverables": [
            "Frozen study card under configs/forge/studies/<study_id>.json with hypothesis, prediction, falsifier, and control",
            "Explicit global-recipe delta executed at batch_size=1, seed=0 without regressing required tasks",
            "Frozen study readout plus refreshed reports/forge/technique-inventory.md and HF publication dry-run/sync",
        ],
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_loop_type(loop_type: str) -> str:
    if not isinstance(loop_type, str) or loop_type not in LOOP_TYPES:
        raise ValueError(f"unsupported loop_type {loop_type!r}; expected one of {LOOP_TYPES}")
    return loop_type


def _validate_loop_filter(loop_filter: str) -> str:
    if not isinstance(loop_filter, str) or loop_filter not in VALID_LOOP_FILTERS:
        raise ValueError(f"unsupported loop_filter {loop_filter!r}; expected one of {VALID_LOOP_FILTERS}")
    return loop_filter


def _validate_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _empty_audit() -> dict[str, Any]:
    return {
        "ok": True,
        "errors": [],
        "gaps": {
            "unisolated_capabilities": [],
            "unexercised_capabilities": [],
            "unexplained_capabilities": [],
            "untested_theories": [],
            "contested_theories": [],
        },
        "deduced_task_theories": {},
        "deduced_theory_tasks": {},
        "summary": {},
    }


def _empty_matrix() -> dict[str, Any]:
    return {"capabilities": [], "families": [], "cells": {}, "summary": {}}


def _read_json_if_exists(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _normalize_str_list(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple, set)):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip() and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _extract_matrix_ids(entries: Any) -> list[str]:
    if not isinstance(entries, (list, tuple)):
        return []
    out: list[str] = []
    for entry in entries:
        if isinstance(entry, str) and entry.strip():
            out.append(entry.strip())
        elif isinstance(entry, dict):
            key = entry.get("id") or entry.get("name")
            if isinstance(key, str) and key.strip():
                out.append(key.strip())
    return out


def _import_optional_submodule(fullname: str) -> Any:
    if fullname in sys.modules:
        return sys.modules[fullname]
    try:
        return importlib.import_module(fullname)
    except ImportError:
        return None


def _load_optional_graph_state(
    root: Path,
    *,
    audit: dict[str, Any] | None = None,
    matrix: dict[str, Any] | None = None,
    studies: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Resolve audit, capability matrix, studies, and registries with lazy imports."""
    tg_mod = _import_optional_submodule("particlestream.theory_graph")
    studies_mod = _import_optional_submodule("particlestream.studies")
    has_theory_files = any(
        (root / rel).is_file()
        for rel in ("configs/forge/capabilities.json", "configs/forge/theory.json", "docs/theory.md")
    )

    resolved_audit = audit
    if resolved_audit is None:
        if tg_mod is not None and hasattr(tg_mod, "audit_theory_graph"):
            try:
                resolved_audit = tg_mod.audit_theory_graph(root)
            except FileNotFoundError:
                resolved_audit = _empty_audit()
            else:
                summary = resolved_audit.get("summary") if isinstance(resolved_audit, dict) else {}
                if (
                    not has_theory_files
                    and not resolved_audit.get("ok")
                    and not (summary or {}).get("capabilities")
                    and not (summary or {}).get("theories")
                    and not (summary or {}).get("tasks")
                ):
                    resolved_audit = _empty_audit()
        else:
            resolved_audit = _empty_audit()

    resolved_matrix = matrix
    if resolved_matrix is None:
        if tg_mod is not None and hasattr(tg_mod, "build_capability_matrix"):
            try:
                resolved_matrix = tg_mod.build_capability_matrix(root)
            except FileNotFoundError:
                resolved_matrix = _empty_matrix()
        else:
            resolved_matrix = _empty_matrix()

    if studies is not None:
        resolved_studies = list(studies)
    elif studies_mod is not None and hasattr(studies_mod, "list_studies"):
        try:
            resolved_studies = list(studies_mod.list_studies(root))
        except FileNotFoundError:
            resolved_studies = []
    else:
        studies_dir = root / "configs/forge/studies"
        resolved_studies = [
            raw for p in sorted(studies_dir.glob("*.json"))
            if isinstance((raw := _read_json_if_exists(p)), dict)
        ] if studies_dir.is_dir() else []

    def _load_registry(fn_name: str, rel_path: str, list_key: str) -> dict[str, dict[str, Any]]:
        doc = None
        if tg_mod is not None and hasattr(tg_mod, fn_name):
            try:
                doc = getattr(tg_mod, fn_name)(root)
            except (FileNotFoundError, ValueError):
                doc = None
        if doc is None:
            doc = _read_json_if_exists(root / rel_path)
        if not isinstance(doc, dict):
            return {}
        return {
            entry["id"]: entry
            for entry in (doc.get(list_key) or ())
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        }

    caps_by_id = _load_registry("load_capabilities", "configs/forge/capabilities.json", "capabilities")
    theories_by_id = _load_registry("load_theory", "configs/forge/theory.json", "theories")
    return resolved_audit, resolved_matrix, resolved_studies, caps_by_id, theories_by_id


def _select_frontier_family(matrix: dict[str, Any]) -> str | None:
    """Deterministically pick the strongest family in the capability matrix."""
    cells = matrix.get("cells") or {}
    families = _extract_matrix_ids(matrix.get("families"))
    if not families and isinstance(cells, dict):
        families = sorted({k for fmap in cells.values() if isinstance(fmap, dict) for k in fmap if isinstance(k, str)})
    if not families:
        return None
    scores: list[tuple[int, int, int, str]] = []
    for fam in families:
        passes = partials = fails = 0
        for fam_map in cells.values():
            cell = fam_map.get(fam) if isinstance(fam_map, dict) else None
            st = str(cell.get("status") or "").lower() if isinstance(cell, dict) else ""
            passes += int(st == "pass")
            partials += int(st == "partial")
            fails += int(st == "fail")
        scores.append((-passes, -partials, fails, fam))
    scores.sort()
    return scores[0][3]


def _study_status(study: dict[str, Any]) -> str:
    readout = study.get("readout")
    if isinstance(readout, dict) and isinstance(readout.get("status"), str) and readout["status"].strip():
        return readout["status"].strip().lower()
    raw = study.get("status")
    return raw.strip().lower() if isinstance(raw, str) and raw.strip() else "planned"


def _studies_matching(
    studies: list[dict[str, Any]],
    *,
    loop_type: str | None = None,
    capability_id: str | None = None,
    theory_id: str | None = None,
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    for study in studies:
        if not isinstance(study, dict):
            continue
        if loop_type is not None and study.get("loop_type") != loop_type:
            continue
        if capability_id is not None and capability_id not in _normalize_str_list(study.get("target_capabilities")):
            continue
        if theory_id is not None and theory_id not in _normalize_str_list(study.get("target_theories")):
            continue
        matched.append(study)
    return matched


def _item_commands(loop_type: str, target_id: str, *, evidence: dict[str, Any]) -> list[str]:
    if loop_type == "experiment":
        return [
            f"python -m particlestream.agent_loops prompt --loop experiment --target {target_id}",
            "particlestream bootstrap",
            "particlestream validate",
            "particlestream theory audit",
            "particlestream controls",
            "particlestream robotics --controls-only",
            "pytest -q tests/",
            f"python -m particlestream.agent_loops log --loop experiment --action register_probe --target {target_id} --status verified --summary 'Added causal-contrast probe with controls and goal.gif'",
        ]
    if loop_type == "capability":
        return [
            f"python -m particlestream.agent_loops prompt --loop capability --target {target_id}",
            "particlestream validate",
            "particlestream theory audit",
            "pytest -q tests/test_theory_graph.py tests/test_agent_loops.py",
            f"python -m particlestream.agent_loops log --loop capability --action refine_capability --target {target_id} --status audited --summary 'Defined problem-side capability and bound task gates'",
        ]
    if loop_type == "theory":
        return [
            f"python -m particlestream.agent_loops prompt --loop theory --target {target_id}",
            "particlestream theory audit",
            "pytest -q tests/test_theory_graph.py tests/test_studies.py",
            "python scripts/check_repo_bloat.py",
            f"python -m particlestream.agent_loops log --loop theory --action update_theory --target {target_id} --status audited --summary 'Updated docs/theory.md, theory.json falsifier, and theory-learnings.md'",
        ]
    cand = evidence.get("study_candidate") or "<candidate_id>"
    failing_tasks = _normalize_str_list(evidence.get("failing_tasks"))
    task_hint = ",".join(failing_tasks[:3]) if failing_tasks else "<task_ids>"
    return [
        f"python -m particlestream.agent_loops prompt --loop hill_climb --target {target_id}",
        f"python ops/colab_forge.py plan --mode candidates --candidates {cand} --workers 2",
        f"particlestream compare --candidate {cand} --all-tasks --device cuda",
        f"python ops/colab_forge.py plan --mode tasks --tasks {task_hint} --workers 2",
        "particlestream compile --device cuda",
        "python -m particlestream.hf_publish publish --dry-run",
        "python scripts/check_repo_bloat.py",
        f"python -m particlestream.agent_loops log --loop hill_climb --action freeze_readout --target {target_id} --status verified --summary 'Completed global-recipe study and refreshed leaderboard'",
    ]


def _item_acceptance_gates(loop_type: str, target_kind: str, target_id: str) -> list[str]:
    if loop_type == "experiment":
        return [
            "Task runs strictly sequentially at batch_size=1, protocol seed=0, through particlegan and particlegan_forge.",
            "Declares numerical pass/fail thresholds (24 checks, last 5 terminal checks passing) and produces an actual-training goal.gif.",
            "Oracle PASS and destructive FAIL controls verify the scorer cannot be bypassed by shortcuts.",
            f"Task binds {target_id!r} ({target_kind}) with live isolation_metrics matching declared task bounds; theory graph audit passes cleanly.",
        ]
    if loop_type == "capability":
        return [
            "Capability ID, title, and description pass the solution-mechanism bleed guard (strictly problem-side).",
            "Records concrete primary_observables and bypass_risks grounded in saved receipts/metrics.",
            "Task bindings maintain disjoint isolates/exercises lists and valid isolation_metrics gate witnesses.",
            "Theory graph audit reports ok=true with zero schema/anchor/bleed errors.",
        ]
    if loop_type == "theory":
        return [
            "docs/theory.md stays 100% implementation-independent (zero recipe/candidate/optimizer names).",
            "configs/forge/theory.json entry links valid doc_anchor, concrete falsifier, preregistered predictions, and problem-side capabilities.",
            "Empirical receipts, postmortems, and margins live separately in docs/theory-learnings.md.",
            "Theory graph audit clears the targeted unexplained/contested gap cleanly.",
        ]
    return [
        "Frozen study card exists under configs/forge/studies/ with candidate, control, hypothesis, prediction, falsifier, batch_size=1, seed=0.",
        "One unchanged global recipe executes across all required and stretch tasks without regressing required Tier 1 passes.",
        "Study readout records conclusion, comparison, next_action, and source-bound receipt references.",
        "Single leaderboard reports/forge/technique-inventory.md is regenerated and scripts/check_repo_bloat.py passes.",
    ]


def _make_backlog_item(
    *,
    loop_type: str,
    target_kind: str,
    target_id: str,
    priority: int,
    title: str,
    reason: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": f"{loop_type}:{target_kind}:{target_id}",
        "priority": max(0, min(100, int(priority))),
        "loop_type": loop_type,
        "target_id": target_id,
        "target_kind": target_kind,
        "title": title,
        "reason": reason,
        "evidence": evidence,
        "playbook": PLAYBOOK_PATHS[loop_type],
        "suggested_commands": _item_commands(loop_type, target_id, evidence=evidence),
        "acceptance_gates": _item_acceptance_gates(loop_type, target_kind, target_id),
    }


def _collect_experiment_items(
    gaps: dict[str, Any],
    cells: dict[str, Any],
    studies: list[dict[str, Any]],
    caps_by_id: dict[str, dict[str, Any]],
    theories_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    unisolated = _normalize_str_list(gaps.get("unisolated_capabilities"))
    unexercised_set = set(_normalize_str_list(gaps.get("unexercised_capabilities")))
    untested_theories = _normalize_str_list(gaps.get("untested_theories"))
    seen_caps: set[str] = set()

    for cap_id in sorted(set(unisolated) | unexercised_set):
        seen_caps.add(cap_id)
        is_unex = cap_id in unexercised_set
        open_studies = sorted(
            s["id"] for s in _studies_matching(studies, loop_type="experiment", capability_id=cap_id)
            if _study_status(s) in _OPEN_STUDY_STATUSES and "id" in s
        )
        cap_meta = caps_by_id.get(cap_id, {})
        priority = min(98, (95 if is_unex else 92) + (2 if open_studies else 0))
        gap_label = "unexercised and unisolated" if is_unex else "unisolated (exercised only)"
        items.append(_make_backlog_item(
            loop_type="experiment", target_kind="capability", target_id=cap_id, priority=priority,
            title=f"Design isolating batch_size=1 probe for capability '{cap_id}'",
            reason=f"Capability '{cap_id}' is {gap_label}: no task directly isolates it with verified gate witnesses and destructive shortcut controls.",
            evidence={
                "gap_kind": "unexercised_capabilities" if is_unex else "unisolated_capabilities",
                "capability_title": cap_meta.get("title"),
                "primary_observables": cap_meta.get("primary_observables", []),
                "bypass_risks": cap_meta.get("bypass_risks", []),
                "open_studies": open_studies,
            },
        ))

    for cap_id in sorted(cells):
        if cap_id in seen_caps or not isinstance(cells.get(cap_id), dict) or not cells[cap_id]:
            continue
        statuses = {str(c.get("status") or "").lower() for c in cells[cap_id].values() if isinstance(c, dict)}
        if statuses == {"no_probe"}:
            seen_caps.add(cap_id)
            items.append(_make_backlog_item(
                loop_type="experiment", target_kind="capability", target_id=cap_id, priority=86,
                title=f"Add isolating probe for matrix no_probe capability '{cap_id}'",
                reason=f"Capability '{cap_id}' reports status='no_probe' across all families in the capability matrix; add a causal-contrast isolating task.",
                evidence={"gap_kind": "matrix_no_probe", "families": sorted(cells[cap_id])},
            ))

    for theory_id in sorted(untested_theories):
        t_meta = theories_by_id.get(theory_id, {})
        open_studies = sorted(
            s["id"] for s in _studies_matching(studies, loop_type="experiment", theory_id=theory_id)
            if _study_status(s) in _OPEN_STUDY_STATUSES and "id" in s
        )
        items.append(_make_backlog_item(
            loop_type="experiment", target_kind="theory", target_id=theory_id,
            priority=88 + (2 if open_studies else 0),
            title=f"Create discriminating probe for untested theory '{theory_id}'",
            reason=f"Theory '{theory_id}' has zero deduced tasks testing its bound capabilities; design a fast falsifying experiment matching its declared falsifier.",
            evidence={
                "gap_kind": "untested_theories",
                "theory_title": t_meta.get("title"),
                "falsifier": t_meta.get("falsifier"),
                "bound_capabilities": t_meta.get("capabilities", []),
                "open_studies": open_studies,
            },
        ))

    for study in sorted(studies, key=lambda s: str(s.get("id") or "")):
        if study.get("loop_type") != "experiment" or _study_status(study) not in _OPEN_STUDY_STATUSES:
            continue
        study_id = str(study.get("id") or "").strip()
        if not study_id:
            continue
        t_caps = _normalize_str_list(study.get("target_capabilities"))
        t_theories = _normalize_str_list(study.get("target_theories"))
        if any(c in seen_caps for c in t_caps) or any(t in untested_theories for t in t_theories):
            continue
        items.append(_make_backlog_item(
            loop_type="experiment", target_kind="study", target_id=study_id, priority=84,
            title=f"Execute planned experiment-discovery study '{study_id}'",
            reason=f"Open experiment study '{study_id}' ({study.get('title', study_id)}) is ready for probe implementation and controls.",
            evidence={
                "gap_kind": "open_experiment_study", "study_id": study_id,
                "study_status": _study_status(study), "target_capabilities": t_caps,
                "target_theories": t_theories, "target_tasks": _normalize_str_list(study.get("target_tasks")),
                "hypothesis": study.get("hypothesis"),
            },
        ))
    return items


def _collect_capability_items(
    gaps: dict[str, Any],
    cells: dict[str, Any],
    studies: list[dict[str, Any]],
    frontier_family: str | None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_caps: set[str] = set()

    for cap_id in sorted(cells):
        fam_map = cells.get(cap_id)
        if not isinstance(fam_map, dict) or not fam_map:
            continue
        partial_fams, blocked_fams, passing_fams, failing_fams = [], [], [], []
        failing_tasks: set[str] = set()
        passing_tasks: set[str] = set()
        isolated_tasks: set[str] = set()
        for fam, cell in sorted(fam_map.items()):
            if not isinstance(cell, dict):
                continue
            st = str(cell.get("status") or "").lower()
            passing_tasks.update(_normalize_str_list(cell.get("passing_tasks")))
            failing_tasks.update(_normalize_str_list(cell.get("failing_tasks")))
            isolated_tasks.update(_normalize_str_list(cell.get("isolated_tasks")))
            if st == "partial":
                partial_fams.append(fam)
            elif st == "blocked":
                blocked_fams.append(fam)
            elif st == "pass":
                passing_fams.append(fam)
            elif st == "fail":
                failing_fams.append(fam)

        if partial_fams:
            seen_caps.add(cap_id)
            items.append(_make_backlog_item(
                loop_type="capability", target_kind="capability", target_id=cap_id,
                priority=85 if frontier_family in partial_fams else 80,
                title=f"Audit split pass/fail evidence for capability '{cap_id}'",
                reason=(
                    f"Capability '{cap_id}' is 'partial' on {partial_fams}: some isolated tasks pass "
                    f"while others fail, indicating a conflated multi-demand capability or a shortcut bypass."
                ),
                evidence={
                    "gap_kind": "partial_capability_split", "frontier_family": frontier_family,
                    "partial_families": partial_fams, "passing_tasks": sorted(passing_tasks),
                    "failing_tasks": sorted(failing_tasks), "isolated_tasks": sorted(isolated_tasks),
                },
            ))
        elif blocked_fams and not passing_fams:
            seen_caps.add(cap_id)
            items.append(_make_backlog_item(
                loop_type="capability", target_kind="capability", target_id=cap_id, priority=76,
                title=f"Diagnose blocked capability contract for '{cap_id}'",
                reason=f"Capability '{cap_id}' is blocked across {blocked_fams} with zero passing families; check host prerequisites vs problem-side demands.",
                evidence={"gap_kind": "blocked_capability", "blocked_families": blocked_fams, "isolated_tasks": sorted(isolated_tasks)},
            ))
        elif failing_fams and not passing_fams:
            falsified_hc = sorted(
                s["id"] for s in _studies_matching(studies, loop_type="hill_climb", capability_id=cap_id)
                if _study_status(s) in _FALSIFIED_STUDY_STATUSES and "id" in s
            )
            if falsified_hc:
                seen_caps.add(cap_id)
                items.append(_make_backlog_item(
                    loop_type="capability", target_kind="capability", target_id=cap_id, priority=83,
                    title=f"Decompose stubborn failing capability '{cap_id}' after falsified hill-climb",
                    reason=(
                        f"All measured families fail '{cap_id}' and hill-climb study(ies) {falsified_hc} "
                        f"were falsified; diagnose observables for an unmodeled problem-side capability."
                    ),
                    evidence={
                        "gap_kind": "universal_fail_after_falsified_study",
                        "failing_families": failing_fams, "failing_tasks": sorted(failing_tasks),
                        "falsified_studies": falsified_hc,
                    },
                ))

    for task_id in sorted(_normalize_str_list(gaps.get("unannotated_tasks") or gaps.get("unmapped_tasks"))):
        items.append(_make_backlog_item(
            loop_type="capability", target_kind="task", target_id=task_id, priority=87,
            title=f"Map problem-side capabilities for unannotated task '{task_id}'",
            reason=f"Task '{task_id}' lacks inline capability bindings (isolates/exercises + isolation_metrics).",
            evidence={"gap_kind": "unannotated_task", "task_id": task_id},
        ))

    for study in sorted(studies, key=lambda s: str(s.get("id") or "")):
        if study.get("loop_type") != "capability" or _study_status(study) not in _OPEN_STUDY_STATUSES:
            continue
        study_id = str(study.get("id") or "").strip()
        t_caps = _normalize_str_list(study.get("target_capabilities"))
        if not study_id or any(c in seen_caps for c in t_caps):
            continue
        items.append(_make_backlog_item(
            loop_type="capability", target_kind="study", target_id=study_id, priority=84,
            title=f"Run capability-discovery diagnosis for study '{study_id}'",
            reason=f"Open capability study '{study_id}' ({study.get('title', study_id)}) awaits mechanistic diagnosis and capability catalog update.",
            evidence={
                "gap_kind": "open_capability_study", "study_id": study_id,
                "study_status": _study_status(study), "target_capabilities": t_caps,
                "target_tasks": _normalize_str_list(study.get("target_tasks")),
                "hypothesis": study.get("hypothesis"),
            },
        ))
    return items


def _collect_theory_items(
    gaps: dict[str, Any],
    studies: list[dict[str, Any]],
    caps_by_id: dict[str, dict[str, Any]],
    theories_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_theories: set[str] = set()

    for theory_id in sorted(_normalize_str_list(gaps.get("contested_theories"))):
        seen_theories.add(theory_id)
        t_meta = theories_by_id.get(theory_id, {})
        related = sorted(str(s["id"]) for s in _studies_matching(studies, theory_id=theory_id) if "id" in s)
        items.append(_make_backlog_item(
            loop_type="theory", target_kind="theory", target_id=theory_id, priority=94,
            title=f"Revise contested theory '{theory_id}' with refined falsifier",
            reason=f"Theory '{theory_id}' is marked contested/falsified in the theory graph; reconcile docs/theory.md, configs/forge/theory.json, and docs/theory-learnings.md.",
            evidence={
                "gap_kind": "contested_theories", "theory_title": t_meta.get("title"),
                "doc_anchor": t_meta.get("doc_anchor"), "falsifier": t_meta.get("falsifier"),
                "bound_capabilities": t_meta.get("capabilities", []), "related_studies": related,
            },
        ))

    for cap_id in sorted(_normalize_str_list(gaps.get("unexplained_capabilities"))):
        cap_meta = caps_by_id.get(cap_id, {})
        open_studies = sorted(
            s["id"] for s in _studies_matching(studies, loop_type="theory", capability_id=cap_id)
            if _study_status(s) in _OPEN_STUDY_STATUSES and "id" in s
        )
        items.append(_make_backlog_item(
            loop_type="theory", target_kind="capability", target_id=cap_id,
            priority=89 + (2 if open_studies else 0),
            title=f"Formulate falsifiable theory for unexplained capability '{cap_id}'",
            reason=f"Empirical capability '{cap_id}' has no bound theory in configs/forge/theory.json; derive an implementation-independent explanation with a concrete falsifier.",
            evidence={
                "gap_kind": "unexplained_capabilities", "capability_title": cap_meta.get("title"),
                "primary_observables": cap_meta.get("primary_observables", []), "open_studies": open_studies,
            },
        ))

    for study in sorted(studies, key=lambda s: str(s.get("id") or "")):
        st = _study_status(study)
        study_id = str(study.get("id") or "").strip()
        if not study_id:
            continue
        t_theories = _normalize_str_list(study.get("target_theories"))
        if st in _FALSIFIED_STUDY_STATUSES:
            for tid in t_theories:
                if tid in seen_theories:
                    continue
                seen_theories.add(tid)
                items.append(_make_backlog_item(
                    loop_type="theory", target_kind="theory", target_id=tid, priority=87,
                    title=f"Re-examine theory '{tid}' after falsified study '{study_id}'",
                    reason=f"Study '{study_id}' ended with status='{st}' while targeting theory '{tid}'; update theory scope, competing explanations, and falsifier.",
                    evidence={
                        "gap_kind": "falsified_study_theory_review", "study_id": study_id,
                        "study_status": st, "target_theories": t_theories, "falsifier": study.get("falsifier"),
                    },
                ))
        elif study.get("loop_type") == "theory" and st in _OPEN_STUDY_STATUSES:
            if any(t in seen_theories for t in t_theories):
                continue
            items.append(_make_backlog_item(
                loop_type="theory", target_kind="study", target_id=study_id, priority=80,
                title=f"Complete open theory study '{study_id}'",
                reason=f"Open theory study '{study_id}' ({study.get('title', study_id)}) is queued for derivation and falsifier preregistration.",
                evidence={
                    "gap_kind": "open_theory_study", "study_id": study_id, "study_status": st,
                    "target_capabilities": _normalize_str_list(study.get("target_capabilities")),
                    "target_theories": t_theories, "hypothesis": study.get("hypothesis"),
                },
            ))
    return items


def _collect_hill_climb_items(
    cells: dict[str, Any],
    studies: list[dict[str, Any]],
    frontier_family: str | None,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen_caps: set[str] = set()

    if frontier_family is not None:
        for cap_id in sorted(cells):
            fam_map = cells.get(cap_id)
            frontier_cell = fam_map.get(frontier_family) if isinstance(fam_map, dict) else None
            if not isinstance(frontier_cell, dict):
                continue
            f_status = str(frontier_cell.get("status") or "").lower()
            isolated_tasks = _normalize_str_list(frontier_cell.get("isolated_tasks"))
            failing_tasks = _normalize_str_list(frontier_cell.get("failing_tasks"))
            passing_tasks = _normalize_str_list(frontier_cell.get("passing_tasks"))
            effective_isolated = isolated_tasks or sorted(set(failing_tasks) | set(passing_tasks))
            if not effective_isolated:
                continue

            passing_fams = sorted(
                fam for fam, c in fam_map.items()
                if isinstance(c, dict) and str(c.get("status") or "").lower() == "pass"
            )
            failing_fams = sorted(
                fam for fam, c in fam_map.items()
                if isinstance(c, dict) and str(c.get("status") or "").lower() in {"fail", "partial"}
            )
            open_hc = sorted(
                (
                    s for s in _studies_matching(studies, loop_type="hill_climb", capability_id=cap_id)
                    if _study_status(s) in _OPEN_STUDY_STATUSES
                ),
                key=lambda s: str(s.get("id") or ""),
            )

            if f_status in {"fail", "partial"}:
                seen_caps.add(cap_id)
                priority = (
                    (80 if f_status == "fail" else 74)
                    + (6 if not passing_fams else 0)
                    + (4 if open_hc else 0)
                    + min(4, len(failing_tasks))
                )
                items.append(_make_backlog_item(
                    loop_type="hill_climb", target_kind="capability", target_id=cap_id, priority=priority,
                    title=f"Hill-climb frontier '{frontier_family}' on failing capability '{cap_id}'",
                    reason=(
                        f"Frontier family '{frontier_family}' has status='{f_status}' on isolated capability "
                        f"'{cap_id}' (failing tasks: {failing_tasks or effective_isolated}; passing families: {passing_fams or 'none'})."
                    ),
                    evidence={
                        "gap_kind": "frontier_failing_capability", "frontier_family": frontier_family,
                        "cell_status": f_status, "failing_tasks": failing_tasks, "passing_tasks": passing_tasks,
                        "isolated_tasks": effective_isolated, "passing_families": passing_fams,
                        "failing_families": failing_fams,
                        "open_studies": sorted(str(s["id"]) for s in open_hc if "id" in s),
                        "study_candidate": open_hc[0].get("candidate") if open_hc else None,
                    },
                ))
            elif f_status == "not_run":
                seen_caps.add(cap_id)
                items.append(_make_backlog_item(
                    loop_type="hill_climb", target_kind="capability", target_id=cap_id, priority=72,
                    title=f"Measure frontier '{frontier_family}' on unmeasured capability '{cap_id}'",
                    reason=f"Frontier family '{frontier_family}' has not run isolated tasks {effective_isolated} for capability '{cap_id}'; measure baseline before editing recipes.",
                    evidence={
                        "gap_kind": "frontier_unmeasured_capability", "frontier_family": frontier_family,
                        "cell_status": f_status, "isolated_tasks": effective_isolated, "passing_families": passing_fams,
                    },
                ))

    for study in sorted(studies, key=lambda s: str(s.get("id") or "")):
        if study.get("loop_type") != "hill_climb" or _study_status(study) not in _OPEN_STUDY_STATUSES:
            continue
        study_id = str(study.get("id") or "").strip()
        t_caps = _normalize_str_list(study.get("target_capabilities"))
        if not study_id or any(c in seen_caps for c in t_caps):
            continue
        items.append(_make_backlog_item(
            loop_type="hill_climb", target_kind="study", target_id=study_id, priority=78,
            title=f"Run planned hill-climb study '{study_id}'",
            reason=f"Frozen hill-climb study '{study_id}' ({study.get('title', study_id)}) is queued for global-recipe evaluation.",
            evidence={
                "gap_kind": "open_hill_climb_study", "study_id": study_id,
                "study_status": _study_status(study), "study_candidate": study.get("candidate"),
                "control": study.get("control"), "target_capabilities": t_caps,
                "failing_tasks": _normalize_str_list(study.get("target_tasks")),
                "hypothesis": study.get("hypothesis"),
            },
        ))
    return items


def build_discovery_backlog(
    root: Path | str,
    *,
    audit: dict[str, Any] | None = None,
    matrix: dict[str, Any] | None = None,
    studies: list[dict[str, Any]] | None = None,
    loop_filter: str = "all",
    limit: int | None = None,
) -> dict[str, Any]:
    """Deterministically rank prioritized discovery items across all 4 closed loops."""
    _validate_loop_filter(loop_filter)
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError(f"limit must be a non-negative integer or None, got {limit!r}")

    root_path = Path(root)
    resolved_audit, resolved_matrix, resolved_studies, caps_by_id, theories_by_id = (
        _load_optional_graph_state(root_path, audit=audit, matrix=matrix, studies=studies)
    )
    gaps = resolved_audit.get("gaps") or {}
    cells = resolved_matrix.get("cells") or {}
    frontier_family = _select_frontier_family(resolved_matrix)

    raw_items = [
        *_collect_experiment_items(gaps, cells, resolved_studies, caps_by_id, theories_by_id),
        *_collect_capability_items(gaps, cells, resolved_studies, frontier_family),
        *_collect_theory_items(gaps, resolved_studies, caps_by_id, theories_by_id),
        *_collect_hill_climb_items(cells, resolved_studies, frontier_family),
    ]
    items_by_id: dict[str, dict[str, Any]] = {}
    for item in raw_items:
        prev = items_by_id.get(item["id"])
        if prev is None or item["priority"] > prev["priority"]:
            items_by_id[item["id"]] = item

    all_items = sorted(
        items_by_id.values(),
        key=lambda item: (-item["priority"], _LOOP_SORT_ORDER[item["loop_type"]], item["target_id"], item["id"]),
    )
    counts_by_loop = {lt: 0 for lt in LOOP_TYPES}
    for item in all_items:
        counts_by_loop[item["loop_type"]] += 1

    filtered = all_items if loop_filter == "all" else [i for i in all_items if i["loop_type"] == loop_filter]
    returned = filtered[:limit] if limit is not None else filtered
    return {
        "schema": BACKLOG_SCHEMA,
        "schema_version": 1,
        "root": str(root_path.resolve()),
        "loop_filter": loop_filter,
        "total_items": len(filtered),
        "returned_items": len(returned),
        "counts_by_loop": counts_by_loop,
        "frontier_family": frontier_family,
        "audit_ok": bool(resolved_audit.get("ok", True)),
        "audit_error_count": len(resolved_audit.get("errors") or ()),
        "items": returned,
    }


def _loop_context_files(loop_type: str, item: dict[str, Any]) -> list[str]:
    files = [
        "AGENTS.md",
        "EXPERIMENTATION.md",
        "RESEARCH_GLOSSARY.md",
        "docs/agent-loops/README.md",
        PLAYBOOK_PATHS[loop_type],
        "configs/forge/capabilities.json",
        "configs/forge/theory.json",
        "reports/forge/technique-inventory.md",
        "reports/forge/EXPERIMENT_MEMORY.md",
    ]
    extra = {
        "experiment": ["particlestream/suite.py", "particlestream/task_capabilities.py"],
        "capability": ["docs/theory-learnings.md", "particlestream/task_capabilities.py"],
        "theory": ["docs/theory.md", "docs/theory-learnings.md"],
        "hill_climb": ["docs/theory.md", "docs/theory-learnings.md", "docs/forge-colab.md"],
    }
    files.extend(extra[loop_type])

    evidence = item.get("evidence") or {}
    for task_key in ("failing_tasks", "isolated_tasks", "target_tasks"):
        for tid in _normalize_str_list(evidence.get(task_key))[:4]:
            files.append(f"configs/forge/tasks/{tid}.json")
    for sid in _normalize_str_list(evidence.get("open_studies"))[:2]:
        files.append(f"configs/forge/studies/{sid}.json")
    if isinstance(evidence.get("study_id"), str) and evidence["study_id"].strip():
        files.append(f"configs/forge/studies/{evidence['study_id'].strip()}.json")
    return _normalize_str_list(files)


def _loop_verification_commands(loop_type: str, target_id: str, item: dict[str, Any]) -> list[str]:
    if loop_type == "experiment":
        return [
            "particlestream bootstrap",
            "particlestream validate",
            "particlestream theory audit",
            "particlestream controls",
            "particlestream robotics --controls-only",
            "pytest -q tests/",
            "python scripts/check_repo_bloat.py",
            f"python -m particlestream.agent_loops log --loop experiment --action verify_probe --target {target_id} --status verified --summary '<concise outcome>'",
        ]
    if loop_type == "capability":
        return [
            "particlestream validate",
            "particlestream theory audit",
            "pytest -q tests/test_theory_graph.py tests/test_agent_loops.py",
            "python scripts/check_repo_bloat.py",
            f"python -m particlestream.agent_loops log --loop capability --action audit_capability --target {target_id} --status audited --summary '<concise outcome>'",
        ]
    if loop_type == "theory":
        return [
            "particlestream theory audit",
            "pytest -q tests/test_theory_graph.py tests/test_studies.py",
            "python scripts/check_repo_bloat.py",
            f"python -m particlestream.agent_loops log --loop theory --action audit_theory --target {target_id} --status audited --summary '<concise outcome>'",
        ]
    cand = (item.get("evidence") or {}).get("study_candidate") or "<candidate_id>"
    return [
        "particlestream validate",
        "particlestream theory audit",
        f"particlestream compare --candidate {cand} --all-tasks --device cuda",
        "particlestream compile --device cuda",
        "python -m particlestream.hf_publish publish --dry-run",
        "python ops/hf_space/deploy.py --dry-run",
        "python scripts/check_repo_bloat.py",
        "pytest -q tests/",
        f"python -m particlestream.agent_loops log --loop hill_climb --action freeze_readout --target {target_id} --status verified --study <study_id> --summary '<concise outcome>'",
    ]


def _loop_procedure_steps(loop_type: str) -> list[str]:
    steps = {
        "experiment": [
            "Inspect the target capability/theory gap and existing tasks to confirm no current probe isolates it.",
            "Design a fast batch_size=1, seed=0 causal-contrast stream with numerical pass/fail gates (24 checks, last 5 passing).",
            "Implement oracle PASS and destructive FAIL controls proving shortcut outputs cannot pass.",
            "Register inline capabilities ({isolates, exercises}) and isolation_metrics gate witnesses on the task spec (no sidecars, no direct task->theory tags).",
            "Run baseline measurement to produce source-bound receipts and actual-training goal.gif, verify with tests + audit, and log the loop event.",
        ],
        "capability": [
            "Inspect failing receipts, trajectories, and margins on the target tasks to isolate the concrete failure mechanism.",
            "Formulate a strictly problem-side capability (what the learner must do, never how) passing the mechanism-bleed guard.",
            "Document primary_observables and bypass_risks in configs/forge/capabilities.json (do not duplicate theory links here; leaving it unbound in configs/forge/theory.json surfaces it under unexplained_capabilities).",
            "Update task isolates/exercises and isolation_metrics bindings, verify graph audit passes, and log the loop event.",
        ],
        "theory": [
            "Review saved empirical receipts and competing explanations for the target capability or contested theory.",
            "Write pure, implementation-independent mathematical theory in docs/theory.md (zero recipe, candidate, or optimizer names).",
            "Update configs/forge/theory.json with matching doc_anchor, concrete falsifier, preregistered predictions, and capability bindings.",
            "Record empirical evidence, failure postmortems, and scope limits separately in docs/theory-learnings.md; run audit tests and log the loop event.",
        ],
        "hill_climb": [
            "Review the failing isolated capability, task gates, and dead ends in reports/forge/EXPERIMENT_MEMORY.md and docs/theory-learnings.md.",
            "Create a frozen study card in configs/forge/studies/<study_id>.json specifying candidate, control, hypothesis, prediction, falsifier, and competing explanation.",
            "Declare one global recipe delta (never per-task tuning) and execute at batch_size=1, seed=0 on local busy GPUs or 2 Colab workers via ops/colab_forge.py.",
            "Verify all 10 required Tier 1 tasks stay PASS alongside stretch outcomes; record the frozen study readout (even on honest FAIL).",
            "Regenerate reports/forge/technique-inventory.md, validate HF publish dry-run and repo bloat checks, commit/push, and log the loop event.",
        ],
    }
    return steps[loop_type]


def _render_prompt_markdown(packet: dict[str, Any]) -> str:
    loop_type = packet["loop_type"]
    item = packet["item"]
    lines = [
        f"# ParticleStream Agent Loop Packet — {LOOP_DEFINITIONS[loop_type]['title']}",
        "",
        f"- **Loop type:** `{loop_type}`",
        f"- **Target:** `{item['target_id']}` (`{item['target_kind']}`)",
        f"- **Priority:** `{item['priority']}/100` (`{item['id']}`)",
        f"- **Playbook:** `{item['playbook']}`",
        "",
        "## Objective & Evidence",
        "",
        f"**Task:** {item['title']}",
        "",
        f"**Why now:** {item['reason']}",
        "",
        "```json",
        json.dumps(item["evidence"], indent=2, sort_keys=True),
        "```",
        "",
        "## Non-Negotiable Protocol Invariants (`AGENTS.md`)",
        "",
        *[f"- {inv}" for inv in packet["protocol_invariants"]],
        "",
        "## Context Files (Read First)",
        "",
        *[f"- `{rel}`" for rel in packet["context_files"]],
        "",
        "## Procedure",
        "",
        *[f"{idx}. {step}" for idx, step in enumerate(_loop_procedure_steps(loop_type), start=1)],
        "",
        "## Acceptance Gates",
        "",
        *[f"- {gate}" for gate in item["acceptance_gates"]],
        "",
        "## Verification Commands",
        "",
        "```bash",
        *packet["verification_commands"],
        "```",
        "",
        "## Stop Conditions & Reporting",
        "",
        "- Stop immediately and log `status='blocked'` if prerequisites fail or a control is INVALID/INCOMPLETE.",
        "- Stop and log `status='falsified'` if the preregistered falsifier triggers; never tune thresholds or sweep seeds to force PASS.",
        "- On completion, append one compact JSONL event to `runs/forge/loop-events.jsonl` via `record_loop_event` / `agent_loops log`.",
        "",
    ]
    return "\n".join(lines)


def build_loop_prompt(
    root: Path | str,
    *,
    loop_type: str,
    target_id: str | None = None,
    audit: dict[str, Any] | None = None,
    matrix: dict[str, Any] | None = None,
    studies: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a crisp, token-efficient, self-contained agent prompt packet for one loop."""
    _validate_loop_type(loop_type)
    backlog = build_discovery_backlog(root, audit=audit, matrix=matrix, studies=studies, loop_filter=loop_type)

    selected: dict[str, Any] | None = None
    if target_id is not None:
        cleaned = _validate_nonempty_str(target_id, "target_id")
        selected = next((i for i in backlog["items"] if i["target_id"] == cleaned or i["id"] == cleaned), None)
        if selected is None:
            t_kind = {"experiment": "capability", "capability": "capability", "theory": "theory", "hill_climb": "capability"}[loop_type]
            selected = _make_backlog_item(
                loop_type=loop_type, target_kind=t_kind, target_id=cleaned, priority=50,
                title=f"Run explicit {loop_type} loop on '{cleaned}'",
                reason=f"Explicitly requested {loop_type} loop for target '{cleaned}' (not currently listed in automated backlog gaps).",
                evidence={"gap_kind": "explicit_request", "frontier_family": backlog["frontier_family"]},
            )
    elif backlog["items"]:
        selected = backlog["items"][0]
    else:
        selected = _make_backlog_item(
            loop_type=loop_type, target_kind="none", target_id="none", priority=0,
            title=f"No open {loop_type} discovery items",
            reason=f"The current Theory <-> Capability <-> Experiment graph reports zero open {loop_type} gaps. Verify the graph or inspect another loop before stopping.",
            evidence={"gap_kind": "clean_graph", "counts_by_loop": backlog["counts_by_loop"], "frontier_family": backlog["frontier_family"]},
        )

    packet: dict[str, Any] = {
        "schema": PROMPT_PACKET_SCHEMA,
        "schema_version": 1,
        "loop_type": loop_type,
        "item": selected,
        "protocol_invariants": list(PROTOCOL_INVARIANTS),
        "context_files": _loop_context_files(loop_type, selected),
        "verification_commands": _loop_verification_commands(loop_type, selected["target_id"], selected),
        "deliverable_schema": {
            "schema": LOOP_EVENT_SCHEMA,
            "required_fields": ["loop_type", "action", "target_id", "status", "summary", "artifacts"],
            "optional_fields": ["study_id", "next_loop_recommendation", "gates_verified"],
            "loop_type": loop_type,
            "allowed_statuses": list(EVENT_STATUSES),
            "expected_deliverables": list(LOOP_DEFINITIONS[loop_type]["deliverables"]),
        },
    }
    packet["prompt_markdown"] = _render_prompt_markdown(packet)
    return packet


def _resolve_events_path(root: Path | str, events_path: Path | str | None) -> Path:
    if events_path is None:
        return Path(root) / DEFAULT_EVENTS_RELPATH
    path = Path(events_path)
    return path if path.is_absolute() else (Path(root) / path)


def record_loop_event(
    root: Path | str,
    *,
    loop_type: str,
    action: str,
    target_id: str,
    status: str,
    study_id: str | None = None,
    summary: str = "",
    artifacts: list[str] | None = None,
    events_path: Path | str | None = None,
) -> dict[str, Any]:
    """Append one compact, tail-friendly JSONL line to ``runs/forge/loop-events.jsonl``."""
    _validate_loop_type(loop_type)
    clean_action = _validate_nonempty_str(action, "action")
    clean_target = _validate_nonempty_str(target_id, "target_id")
    if not isinstance(status, str) or status not in EVENT_STATUSES:
        raise ValueError(f"unsupported status {status!r}; expected one of {EVENT_STATUSES}")
    if study_id is not None and (not isinstance(study_id, str) or not study_id.strip()):
        raise ValueError("study_id must be None or a non-empty string")
    if not isinstance(summary, str):
        raise ValueError("summary must be a string")

    event: dict[str, Any] = {
        "schema": LOOP_EVENT_SCHEMA,
        "schema_version": 1,
        "timestamp": _utc_now(),
        "loop_type": loop_type,
        "action": clean_action,
        "target_id": clean_target,
        "status": status,
        "study_id": study_id.strip() if study_id is not None else None,
        "summary": " ".join(summary.split()),
        "artifacts": _normalize_str_list(artifacts or []),
    }
    dest = _resolve_events_path(root, events_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    return event


def _safe_ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def _compute_funnel(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    discovered = sum(1 for t in trajectories if set(t["seen_statuses"]) & {"discovered", "audited", "verified", "completed"})
    audited = sum(1 for t in trajectories if set(t["seen_statuses"]) & {"audited", "verified", "completed"})
    verified = sum(1 for t in trajectories if set(t["seen_statuses"]) & {"verified", "completed"})
    return {
        "discovered": discovered,
        "audited": audited,
        "verified": verified,
        "discovered_to_audited": _safe_ratio(audited, discovered),
        "audited_to_verified": _safe_ratio(verified, audited),
        "discovered_to_verified": _safe_ratio(verified, discovered),
    }


def summarize_loop_history(
    root: Path | str,
    *,
    events_path: Path | str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Summarize recent loop runs, conversion rates, active loops, and dead ends."""
    if type(limit) is not int or limit < 0:
        raise ValueError(f"limit must be a non-negative integer, got {limit!r}")

    path = _resolve_events_path(root, events_path)
    events: list[dict[str, Any]] = []
    if path.is_file():
        for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"malformed JSONL in {path} at line {lineno}: {exc}") from exc
            if isinstance(parsed, dict):
                events.append(parsed)

    counts_by_loop = {lt: 0 for lt in LOOP_TYPES}
    counts_by_status = {st: 0 for st in EVENT_STATUSES}
    trajectories: dict[tuple[str, str], dict[str, Any]] = {}

    for ev in events:
        lt = str(ev.get("loop_type") or "")
        st = str(ev.get("status") or "")
        tid = str(ev.get("target_id") or "")
        if lt in counts_by_loop:
            counts_by_loop[lt] += 1
        if st in counts_by_status:
            counts_by_status[st] += 1
        if not lt or not tid:
            continue
        traj = trajectories.setdefault(
            (lt, tid),
            {
                "loop_type": lt, "target_id": tid,
                "first_timestamp": ev.get("timestamp"), "latest_timestamp": ev.get("timestamp"),
                "latest_status": st, "latest_action": ev.get("action"),
                "latest_study_id": ev.get("study_id"), "latest_summary": ev.get("summary", ""),
                "attempts": 0, "seen_statuses": [], "artifacts": [],
            },
        )
        traj["attempts"] += 1
        traj["latest_timestamp"] = ev.get("timestamp")
        traj["latest_status"] = st
        traj["latest_action"] = ev.get("action")
        if ev.get("study_id"):
            traj["latest_study_id"] = ev.get("study_id")
        if ev.get("summary"):
            traj["latest_summary"] = ev.get("summary")
        if st and st not in traj["seen_statuses"]:
            traj["seen_statuses"].append(st)
        for art in _normalize_str_list(ev.get("artifacts")):
            if art not in traj["artifacts"]:
                traj["artifacts"].append(art)

    all_trajs = sorted(trajectories.values(), key=lambda t: (t["loop_type"], t["target_id"]))
    return {
        "events_path": str(path),
        "total_events": len(events),
        "unique_targets": len(all_trajs),
        "counts_by_loop": counts_by_loop,
        "counts_by_status": counts_by_status,
        "funnel": _compute_funnel(all_trajs),
        "conversion_by_loop": {lt: _compute_funnel([t for t in all_trajs if t["loop_type"] == lt]) for lt in LOOP_TYPES},
        "active_loops": [t for t in all_trajs if t["latest_status"] in _ACTIVE_EVENT_STATUSES],
        "dead_ends": [t for t in all_trajs if t["latest_status"] in _DEAD_END_STATUSES],
        "recent_events": events[-limit:] if limit > 0 else [],
    }


def _md_escape(text: Any) -> str:
    return str(text if text is not None else "—").replace("|", "\\|").replace("\n", " ")


def render_backlog_markdown(backlog: dict[str, Any]) -> str:
    """Render a crisp Markdown backlog view for CLI and report output."""
    counts = backlog.get("counts_by_loop") or {}
    frontier = backlog.get("frontier_family") or "none"
    audit_state = "ok" if backlog.get("audit_ok", True) else f"{backlog.get('audit_error_count', 0)} error(s)"
    lines = [
        "# ParticleStream Discovery Backlog",
        "",
        (
            f"- **Filter:** `{backlog.get('loop_filter', 'all')}` · "
            f"**Items:** `{backlog.get('returned_items', 0)}/{backlog.get('total_items', 0)}` · "
            f"**Frontier:** `{frontier}` · **Graph audit:** `{audit_state}`"
        ),
        "- **By loop:** " + " · ".join(f"`{lt}`: {counts.get(lt, 0)}" for lt in LOOP_TYPES),
        "",
    ]
    items = backlog.get("items") or []
    if not items:
        lines += [
            "No open discovery items match this filter.",
            "",
            "Suggested next checks:",
            "- `particlestream validate`",
            "- `pytest -q tests/test_theory_graph.py tests/test_agent_loops.py`",
            "",
        ]
        return "\n".join(lines)

    lines += [
        "| Priority | Loop | Target | Title | Reason | Playbook |",
        "| ---: | :---: | --- | --- | --- | --- |",
        *[
            f"| {item['priority']} | `{_md_escape(item['loop_type'])}` | "
            f"`{_md_escape(item['target_id'])}` ({_md_escape(item['target_kind'])}) | "
            f"{_md_escape(item['title'])} | {_md_escape(item['reason'])} | `{_md_escape(item['playbook'])}` |"
            for item in items
        ],
        "",
        "## Top Next Action",
        "",
        f"**{items[0]['title']}** (`{items[0]['id']}`, priority `{items[0]['priority']}`)",
        "",
        "```bash",
        *items[0]["suggested_commands"][:4],
        "```",
        "",
    ]
    return "\n".join(lines)


def render_history_markdown(summary: dict[str, Any]) -> str:
    """Render a concise Markdown summary of logged agent discovery loop history."""
    funnel = summary.get("funnel") or {}
    fmt = lambda r: "—" if r is None else f"{r * 100:.1f}%"
    lines = [
        "# ParticleStream Agent Loop History",
        "",
        (
            f"- **Events:** `{summary.get('total_events', 0)}` · "
            f"**Unique targets:** `{summary.get('unique_targets', 0)}` · "
            f"**Active:** `{len(summary.get('active_loops', []))}` · "
            f"**Dead ends:** `{len(summary.get('dead_ends', []))}`"
        ),
        (
            f"- **Funnel (`discovered -> audited -> verified`):** "
            f"{funnel.get('discovered', 0)} -> {funnel.get('audited', 0)} -> {funnel.get('verified', 0)} "
            f"(d->a: {fmt(funnel.get('discovered_to_audited'))}, "
            f"a->v: {fmt(funnel.get('audited_to_verified'))}, "
            f"d->v: {fmt(funnel.get('discovered_to_verified'))})"
        ),
        "",
    ]
    for title, key in (("Active Loops", "active_loops"), ("Dead Ends / Blocked Targets (Do Not Repeat Blindly)", "dead_ends")):
        rows = summary.get(key) or []
        if not rows:
            continue
        lines += [
            f"## {title}",
            "",
            "| Loop | Target | Status | Attempts | Latest Summary |",
            "| :---: | --- | :---: | ---: | --- |",
            *[
                f"| `{_md_escape(r['loop_type'])}` | `{_md_escape(r['target_id'])}` | "
                f"`{_md_escape(r['latest_status'])}` | {r['attempts']} | {_md_escape(r.get('latest_summary'))} |"
                for r in rows
            ],
            "",
        ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ParticleStream executable agent discovery loops CLI")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root directory")
    sub = parser.add_subparsers(dest="command", required=True)

    bl = sub.add_parser("backlog", help="Show prioritized discovery backlog across all 4 loops")
    bl.add_argument("--loop", default="all", choices=VALID_LOOP_FILTERS)
    bl.add_argument("--limit", type=int, default=None)
    bl.add_argument("--json", action="store_true", dest="as_json")

    pr = sub.add_parser("prompt", help="Emit a self-contained agent prompt packet for one loop")
    pr.add_argument("--loop", required=True, choices=LOOP_TYPES)
    pr.add_argument("--target", default=None)
    pr.add_argument("--json", action="store_true", dest="as_json")

    lg = sub.add_parser("log", help="Append one compact JSONL event to runs/forge/loop-events.jsonl")
    lg.add_argument("--loop", required=True, choices=LOOP_TYPES)
    lg.add_argument("--action", required=True)
    lg.add_argument("--target", required=True)
    lg.add_argument("--status", required=True, choices=EVENT_STATUSES)
    lg.add_argument("--study", default=None)
    lg.add_argument("--summary", default="")
    lg.add_argument("--artifact", action="append", default=[])
    lg.add_argument("--events-path", type=Path, default=None)

    hs = sub.add_parser("history", help="Summarize loop event history, funnel rates, and dead ends")
    hs.add_argument("--events-path", type=Path, default=None)
    hs.add_argument("--limit", type=int, default=20)
    hs.add_argument("--json", action="store_true", dest="as_json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "backlog":
        backlog = build_discovery_backlog(args.root, loop_filter=args.loop, limit=args.limit)
        print(json.dumps(backlog, indent=2, sort_keys=True) if args.as_json else render_backlog_markdown(backlog))
        return 0
    if args.command == "prompt":
        packet = build_loop_prompt(args.root, loop_type=args.loop, target_id=args.target)
        print(json.dumps(packet, indent=2, sort_keys=True) if args.as_json else packet["prompt_markdown"])
        return 0
    if args.command == "log":
        event = record_loop_event(
            args.root, loop_type=args.loop, action=args.action, target_id=args.target,
            status=args.status, study_id=args.study, summary=args.summary,
            artifacts=args.artifact, events_path=args.events_path,
        )
        print(json.dumps(event, indent=2, sort_keys=True))
        return 0
    if args.command == "history":
        summary = summarize_loop_history(args.root, events_path=args.events_path, limit=args.limit)
        print(json.dumps(summary, indent=2, sort_keys=True) if args.as_json else render_history_markdown(summary))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
