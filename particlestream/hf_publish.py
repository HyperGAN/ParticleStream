"""Lean Hugging Face Dataset publishing, media indexing, and archive hydration for ParticleStream.

Publishes ParticleStream's Forge leaderboard, receipts, studies, theory/capability
graph, and actual-training GIFs to ``HyperGAN/particlestream-forge-evidence``
(backed by ``HyperGAN/particlestream-leaderboard``), keeping Git limited to compact
JSON provenance manifests.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from particlegan_forge import json_safe, stable_hash

from .forge import StreamWorkspace
from .online import validate_execution_policy
from .reporting import METHODS, _counts, _outcomes, _rank, slug

DEFAULT_DATASET_REPO = "HyperGAN/particlestream-forge-evidence"
DEFAULT_SPACE_REPO = "HyperGAN/particlestream-leaderboard"
DEFAULT_MEDIA_PREFIX = "media/forge/"
LEADERBOARD_MEDIA_SUBDIR = "media/forge/leaderboard"
DEFAULT_MEDIA_INDEX_RELPATH = Path("reports/forge/leaderboard-media-index.json")
DEFAULT_PUBLICATION_RECEIPT_RELPATH = Path("reports/forge/publications/inventory-latest.json")
DEFAULT_ARCHIVE_INDEX_RELPATH = Path("reports/forge/publications/archive-index.json")

LEADERBOARD_PAYLOAD_SCHEMA = "particlestream_forge_leaderboard_v1"
MEDIA_INDEX_SCHEMA = "forge_leaderboard_media_index_v1"
PUBLICATION_RECEIPT_SCHEMA = "forge_hf_publication_receipt_v1"
ARCHIVE_INDEX_SCHEMA = "forge_hf_archive_index_v1"

HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
HF_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

SCIENTIFIC_CAVEATS = [
    "Every experiment executes strictly sequentially at batch_size=1, seed=0, replay_policy='none', rehearsal_batch=0.",
    "One global recipe supplies every score in a row; per-task recipe selection or tuning is forbidden.",
    "Stretch task results retain their declared gates and budgets but do not grant qualification past unmet required tasks.",
    "NOT_RUN, BLOCKED, ERROR, INVALID, and INCOMPLETE outcomes stay distinct from numerical FAIL and earn no pass credit.",
    "Derived Parquet/JSON tables summarize committed receipts and never replace source-bound Forge receipts.",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> tuple[str, int]:
    digest, total = hashlib.sha256(), 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _validate_repo_id(repo_id: str) -> str:
    if not isinstance(repo_id, str) or ".." in repo_id or not HF_REPO_RE.fullmatch(repo_id):
        raise ValueError(f"invalid Hugging Face repo id: {repo_id!r}")
    return repo_id


def _git_head_commit(root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out if HF_SHA_RE.fullmatch(out) else None
    except (OSError, subprocess.CalledProcessError):
        return None


def _installed_engine_version() -> str:
    try:
        return importlib.metadata.version("particlegan")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _detect_device(root: Path, requested: str | None) -> str:
    if requested and requested != "auto":
        return requested
    base = root / "reports/forge/receipts"
    return "cuda" if (base / "cuda").is_dir() else ("cpu" if (base / "cpu").is_dir() else "cuda")


def _read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_existing_media_index(root: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    doc = _read_json_safe(root / DEFAULT_MEDIA_INDEX_RELPATH)
    if not isinstance(doc, dict) or not isinstance(doc.get("items"), list):
        return {}
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in doc["items"]:
        if not isinstance(item, dict) or not item.get("gif_relpath"):
            continue
        key = (str(item.get("family_id") or ""), str(item.get("candidate_id") or ""), str(item.get("task_id") or ""))
        if all(key):
            out[key] = dict(item)
    return out


def _resolve_local_gif(root: Path, candidate_id: str, task_id: str, hint: str | None) -> Path | None:
    candidates: list[Path] = []
    if hint:
        rel = Path(str(hint).replace("\\", "/").lstrip("./"))
        if not rel.is_absolute() and ".." not in rel.parts:
            candidates.extend([root / "reports/forge" / rel, root / "runs/forge" / rel, root / rel])
    default_name = f"{candidate_id}_{task_id}.gif"
    candidates.extend([root / "reports/forge/gifs" / default_name, root / "runs/forge/gifs" / default_name])
    return next((p for p in candidates if p.is_file()), None)


def _call_optional(fn, root: Path, **candidates: Any) -> Any:
    params = inspect.signature(fn).parameters
    var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return fn(root, **{k: v for k, v in candidates.items() if var_kw or k in params})


def _classify_cell(outcomes: dict[str, dict[str, Any]], iso_tasks: list[str]) -> dict[str, Any]:
    passing, failing, blocked = [], [], []
    for tid in iso_tasks:
        st = str((outcomes.get(tid) or {}).get("status") or "NOT_RUN").upper()
        if st == "PASS":
            passing.append(tid)
        elif st == "FAIL":
            failing.append(tid)
        elif st not in {"NOT_RUN", "UNKNOWN"}:
            blocked.append(tid)
    if not iso_tasks:
        status = "no_probe"
    elif len(passing) == len(iso_tasks):
        status = "pass"
    elif passing:
        status = "partial"
    elif failing:
        status = "fail"
    elif blocked:
        status = "blocked"
    else:
        status = "not_run"
    return {"status": status, "passing_tasks": passing, "failing_tasks": failing, "isolated_tasks": iso_tasks}


def _fallback_theory_state(
    root: Path,
    tasks_raw: dict[str, dict[str, Any]],
    families_summary: list[dict[str, Any]],
    candidates_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cap_doc = _read_json_safe(root / "configs/forge/capabilities.json") or {}
    th_doc = _read_json_safe(root / "configs/forge/theory.json") or {}
    capabilities = list(cap_doc.get("capabilities") or [])
    principles = list(th_doc.get("principles") or [])
    theories = list(th_doc.get("theories") or [])

    cap_to_theories: dict[str, list[str]] = defaultdict(list)
    for th in theories:
        for cid in th.get("capabilities") or ():
            if th.get("id") and th["id"] not in cap_to_theories[cid]:
                cap_to_theories[cid].append(th["id"])

    deduced_task_theories: dict[str, list[str]] = {}
    deduced_theory_tasks: dict[str, list[str]] = {t["id"]: [] for t in theories if t.get("id")}
    iso_by_cap: dict[str, list[str]] = defaultdict(list)
    exe_by_cap: dict[str, list[str]] = defaultdict(list)
    for tid, tdoc in sorted(tasks_raw.items()):
        cblock = tdoc.get("capabilities") if isinstance(tdoc.get("capabilities"), dict) else {}
        iso, exe = list(cblock.get("isolates") or ()), list(cblock.get("exercises") or ())
        for cid in iso:
            iso_by_cap[cid].append(tid)
        for cid in exe:
            exe_by_cap[cid].append(tid)
        linked = list(dict.fromkeys(th_id for cid in (*iso, *exe) for th_id in cap_to_theories.get(cid, ())))
        deduced_task_theories[tid] = linked
        for th_id in linked:
            deduced_theory_tasks.setdefault(th_id, []).append(tid)

    cap_ids = [c["id"] for c in capabilities if c.get("id")]
    fam_names = [f["technique"] for f in families_summary]
    cells = {
        cid: {
            fam["technique"]: _classify_cell(
                (candidates_by_id.get(fam["representative_id"]) or {}).get("task_outcomes", {})
                if fam.get("representative_id") else {},
                sorted(set(iso_by_cap.get(cid, ()))),
            )
            for fam in families_summary
        }
        for cid in cap_ids
    }
    gaps = {
        "unisolated_capabilities": [cid for cid in cap_ids if not iso_by_cap.get(cid)],
        "unexercised_capabilities": [cid for cid in cap_ids if not iso_by_cap.get(cid) and not exe_by_cap.get(cid)],
        "unexplained_capabilities": [cid for cid in cap_ids if not cap_to_theories.get(cid)],
        "untested_theories": [t["id"] for t in theories if t.get("id") and not deduced_theory_tasks.get(t["id"])],
        "contested_theories": [t["id"] for t in theories if t.get("id") and t.get("status") == "contested"],
    }
    return {
        "capabilities": capabilities,
        "principles": principles,
        "theories": theories,
        "theory_audit": {
            "ok": True, "available": bool(capabilities or theories), "errors": [], "gaps": gaps,
            "deduced_task_theories": deduced_task_theories, "deduced_theory_tasks": deduced_theory_tasks,
            "summary": {"capabilities": len(capabilities), "theories": len(theories), "principles": len(principles), "tasks": len(tasks_raw)},
        },
        "capability_matrix": {
            "capabilities": cap_ids, "families": fam_names, "cells": cells,
            "summary": {"capabilities": len(cap_ids), "families": len(fam_names)},
        },
    }


def _load_theory_and_studies(
    root: Path,
    tasks_raw: dict[str, dict[str, Any]],
    receipt_docs: list[dict[str, Any]],
    families_summary: list[dict[str, Any]],
    candidates_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    state = _fallback_theory_state(root, tasks_raw, families_summary, candidates_by_id)
    try:
        tg = importlib.import_module("particlestream.theory_graph")
        if (root / "configs/forge/capabilities.json").is_file() and (root / "configs/forge/theory.json").is_file():
            caps_doc, theory_doc = tg.load_capabilities(root), tg.load_theory(root)
            audit = _call_optional(tg.audit_theory_graph, root, tasks=tasks_raw, receipts=receipt_docs)
            lb_hint = {
                "families": {
                    fam["technique"]: {
                        "candidate_id": fam["representative_id"],
                        "tasks": {
                            tid: outcome["status"]
                            for tid, outcome in (
                                (candidates_by_id.get(fam["representative_id"]) or {}).get("task_outcomes", {})
                            ).items()
                        },
                    }
                    for fam in families_summary
                    if fam.get("representative_id")
                }
            }
            matrix = _call_optional(tg.build_capability_matrix, root, leaderboard=lb_hint, receipts=receipt_docs)
            state = {
                "capabilities": list(caps_doc.get("capabilities") or []),
                "principles": list(theory_doc.get("principles") or []),
                "theories": list(theory_doc.get("theories") or []),
                "theory_audit": {**audit, "available": True},
                "capability_matrix": matrix,
            }
    except (ImportError, FileNotFoundError, ValueError, KeyError):
        pass

    studies: list[dict[str, Any]] = []
    try:
        studies = list(importlib.import_module("particlestream.studies").list_studies(root))
    except (ImportError, FileNotFoundError, ValueError):
        studies_dir = root / "configs/forge/studies"
        if studies_dir.is_dir():
            studies = [d for p in sorted(studies_dir.glob("*.json")) if isinstance(d := _read_json_safe(p), dict)]
    state["studies"] = studies
    return state


def _load_receipts(root: Path, device: str) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    receipts_dir = root / "reports/forge/receipts" / device
    docs, by_key = [], {}
    if not receipts_dir.is_dir():
        return docs, by_key
    for path in sorted(receipts_dir.glob("*/*.json")):
        doc = _read_json_safe(path)
        if not isinstance(doc, dict):
            continue
        doc["_receipt_relpath"] = path.relative_to(root).as_posix()
        docs.append(doc)
        by_key[(str(doc.get("candidate_id") or path.parent.name), str(doc.get("task_id") or path.stem))] = doc
    return docs, by_key


def _try_registry():
    try:
        return importlib.import_module("particlestream.suite").REGISTRY
    except Exception:
        return None


def _candidate_base(cand: Any, *, executable: bool, view: Any) -> dict[str, Any]:
    return {
        "id": cand.id, "technique": cand.technique, "family_id": slug(cand.technique),
        "executable": executable, "parent": cand.parent, "recipe_preset": cand.recipe_preset,
        "recipe_overrides": json_safe(cand.recipe_overrides), "memory_policy": json_safe(cand.memory_policy),
        "changed_factors": list(cand.changed_factors), "status": "READ_ONLY", "eligible": False,
        "qualified_tier": 0, "required_pass": 0,
        "required_total": sum(a.importance == "required" for a in view.assignments),
        "required_measured": 0, "stretch_pass": 0,
        "stretch_total": sum(a.importance == "stretch" for a in view.assignments),
        "stretch_measured": 0, "total_pass": 0, "total_tasks": len(view.assignments),
        "total_measured": 0, "tier_breakdown": {}, "candidate_fingerprint": stable_hash(cand.to_dict()),
        "engine_source_sha256": None, "task_outcomes": {},
    }


def collect_leaderboard_payload(
    root: Path | str,
    *,
    repo_id: str = DEFAULT_DATASET_REPO,
    device: str | None = None,
    view_id: str | None = None,
    seed: int = 0,
    generated_at: str | None = None,
    collect_media: bool = True,
) -> dict[str, Any]:
    """Build the clean, JSON-safe ``data/leaderboard.json`` payload from a ParticleStream workspace."""
    root = Path(root).resolve()
    _validate_repo_id(repo_id)
    resolved_device = _detect_device(root, device)
    timestamp = generated_at or _utc_now()

    ws = StreamWorkspace(root, registry=_try_registry())
    views = ws.load_views()
    if not views:
        raise FileNotFoundError(f"no Forge views found under {ws.views_dir}")
    view = views[view_id] if view_id else views.get("single_stream_stability") or next(iter(views.values()))
    declarations, tasks_obj = ws.load_candidates(), ws.load_tasks()
    tasks_raw = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((ws.configs_dir / "tasks").glob("*.json"))}
    receipt_docs, receipt_by_key = _load_receipts(root, resolved_device)
    existing_media = _load_existing_media_index(root)

    online, historical = [], []
    for cand in declarations.values():
        try:
            validate_execution_policy(cand)
            online.append(cand)
        except ValueError:
            historical.append(cand)

    qualifications = {c.id: ws.qualify(c.id, view.id, device=resolved_device, seed=seed) for c in online}
    online.sort(key=lambda c: _rank(c.id, qualifications[c.id]))
    tiers = sorted({a.qualification_tier for a in view.assignments})
    assignment_by_task = {a.task: a for a in view.assignments}

    media_entries: dict[tuple[str, str, str], dict[str, Any]] = {}
    local_gif_sources: dict[str, Path] = {}

    def _register_media(fam_id: str, cid: str, tid: str, hint: str | None, verdict: str | None) -> str | None:
        if not collect_media:
            return None
        key = (fam_id, cid, tid)
        gif_rel = f"{LEADERBOARD_MEDIA_SUBDIR}/{fam_id}/{cid}/{tid}.gif"
        local = _resolve_local_gif(root, cid, tid, hint)
        if local is not None:
            sha, size = _sha256_file(local)
            src_rel = local.relative_to(root).as_posix() if local.is_relative_to(root) else str(local)
            media_entries[key] = {
                "family_id": fam_id, "candidate_id": cid, "task_id": tid, "gif_relpath": gif_rel,
                "sha256": sha, "bytes": size, "verdict": verdict, "device": resolved_device, "source_relpath": src_rel,
            }
            local_gif_sources[gif_rel] = local
            return gif_rel
        prev = existing_media.get(key)
        if prev is not None:
            media_entries[key] = {
                "family_id": fam_id, "candidate_id": cid, "task_id": tid, "gif_relpath": str(prev["gif_relpath"]),
                "sha256": str(prev.get("sha256") or prev.get("gif_sha256") or ""), "bytes": int(prev.get("bytes") or 0),
                "verdict": verdict or prev.get("verdict"), "device": resolved_device, "source_relpath": None,
            }
            return str(prev["gif_relpath"])
        return None

    candidates_payload: list[dict[str, Any]] = []
    candidates_by_id: dict[str, dict[str, Any]] = {}
    family_members: dict[str, list[Any]] = defaultdict(list)

    for cand in online:
        fam_id = slug(cand.technique)
        family_members[cand.technique].append(cand)
        q = qualifications[cand.id]
        req_p, req_t, req_m = _counts(_outcomes(q, role="required"))
        str_p, str_t, str_m = _counts(_outcomes(q, role="stretch"))
        all_outcomes = _outcomes(q)
        all_p, all_t, all_m = _counts(all_outcomes)
        tier_breakdown = {
            str(t): dict(zip(
                ("required_pass", "required_total", "required_measured", "stretch_pass", "stretch_total", "stretch_measured"),
                (*_counts(_outcomes(q, role="required", tier=t)), *_counts(_outcomes(q, role="stretch", tier=t))),
            ))
            for t in tiers
        }
        task_outcomes, binding_sample = {}, {}
        for tid, outcome in all_outcomes:
            rec = receipt_by_key.get((cand.id, tid))
            if rec and not binding_sample:
                binding_sample = rec.get("binding") or {}
            hint = outcome.get("goal_gif") or ((rec.get("artifacts") or {}).get("goal_gif") if rec else None)
            gif_rel = _register_media(fam_id, cand.id, tid, hint, outcome["status"])
            task_outcomes[tid] = {
                "status": outcome["status"], "importance": outcome["importance"],
                "tier": assignment_by_task[tid].qualification_tier if tid in assignment_by_task else 0,
                "terminal_passing": int(outcome.get("terminal_passing") or 0),
                "required_terminal_checks": int(outcome.get("required_terminal_checks") or 0),
                "wall_seconds": outcome.get("wall_seconds"), "failed_bounds": list(outcome.get("failed_bounds") or ()),
                "live": json_safe(outcome.get("live") or {}), "reason": outcome.get("reason"), "gif_relpath": gif_rel,
            }
        entry = {
            **_candidate_base(cand, executable=True, view=view),
            "status": q["status"], "eligible": bool(q["eligible"]), "qualified_tier": int(q["qualified_tier"]),
            "required_pass": req_p, "required_total": req_t, "required_measured": req_m,
            "stretch_pass": str_p, "stretch_total": str_t, "stretch_measured": str_m,
            "total_pass": all_p, "total_tasks": all_t, "total_measured": all_m,
            "tier_breakdown": tier_breakdown,
            "candidate_fingerprint": binding_sample.get("candidate_fingerprint") or stable_hash(cand.to_dict()),
            "engine_source_sha256": binding_sample.get("engine_source_sha256"),
            "task_outcomes": task_outcomes,
        }
        candidates_payload.append(entry)
        candidates_by_id[cand.id] = entry

    hist_by_tech: dict[str, list[Any]] = defaultdict(list)
    for cand in sorted(historical, key=lambda c: (c.technique, c.id)):
        fam_id = slug(cand.technique)
        hist_by_tech[cand.technique].append(cand)
        for tid in sorted(tasks_obj):
            rec = receipt_by_key.get((cand.id, tid))
            hint = (rec.get("artifacts") or {}).get("goal_gif") if rec else None
            _register_media(fam_id, cand.id, tid, hint, rec.get("verdict") if rec else "READ_ONLY")
        entry = _candidate_base(cand, executable=False, view=view)
        candidates_payload.append(entry)
        candidates_by_id[cand.id] = entry

    if collect_media:
        for key, prev in sorted(existing_media.items()):
            if key not in media_entries:
                media_entries[key] = {
                    "family_id": str(prev.get("family_id") or key[0]),
                    "candidate_id": str(prev.get("candidate_id") or key[1]),
                    "task_id": str(prev.get("task_id") or key[2]),
                    "gif_relpath": str(prev["gif_relpath"]),
                    "sha256": str(prev.get("sha256") or prev.get("gif_sha256") or ""),
                    "bytes": int(prev.get("bytes") or 0),
                    "verdict": prev.get("verdict"),
                    "device": str(prev.get("device") or resolved_device),
                    "source_relpath": None,
                }

    all_techniques = list(family_members.keys()) + [t for t in sorted(hist_by_tech) if t not in family_members]
    families_payload = []
    for technique in all_techniques:
        members = family_members.get(technique, [])
        rep = candidates_by_id[members[0].id] if members else None
        explanation, source = METHODS.get(technique, (f"Declared {technique} training family.", "tier1.py"))
        families_payload.append({
            "family_id": slug(technique), "technique": technique,
            "representative_id": rep["id"] if rep else None,
            "executable_count": len(members), "historical_count": len(hist_by_tech.get(technique, [])),
            "member_count": len(members) + len(hist_by_tech.get(technique, [])),
            "status": rep["status"] if rep else "READ_ONLY",
            "qualified_tier": rep["qualified_tier"] if rep else 0,
            "required_pass": rep["required_pass"] if rep else 0, "required_total": rep["required_total"] if rep else 0,
            "required_measured": rep["required_measured"] if rep else 0,
            "stretch_pass": rep["stretch_pass"] if rep else 0, "stretch_total": rep["stretch_total"] if rep else 0,
            "stretch_measured": rep["stretch_measured"] if rep else 0,
            "total_pass": rep["total_pass"] if rep else 0, "total_tasks": rep["total_tasks"] if rep else len(view.assignments),
            "tier_breakdown": rep["tier_breakdown"] if rep else {},
            "overview": explanation, "source": f"particlestream/{source}",
        })

    theory_state = _load_theory_and_studies(root, tasks_raw, receipt_docs, families_payload, candidates_by_id)
    deduced_map = (theory_state.get("theory_audit") or {}).get("deduced_task_theories") or {}

    tasks_payload = []
    for a in sorted(view.assignments, key=lambda x: (x.qualification_tier, x.order)):
        task, raw = tasks_obj[a.task], tasks_raw.get(a.task, {})
        tasks_payload.append({
            "id": a.task, "adapter": task.adapter, "tier": a.qualification_tier, "importance": a.importance,
            "order": a.order, "description": task.description, "batch_size": task.batch_size, "steps": task.steps,
            "observations": len(task.observation_steps()), "minimum_stable_checks": task.minimum_stable_checks,
            "thresholds": [[b.metric, b.op, b.bound] for b in task.thresholds],
            "capabilities": raw.get("capabilities") or {"isolates": [], "exercises": []},
            "isolation_metrics": raw.get("isolation_metrics") or {},
            "deduced_theories": list(deduced_map.get(a.task) or ()),
        })

    verdict_counts: dict[str, int] = defaultdict(int)
    latest_completed, engine_from_receipts = None, None
    for rec in receipt_docs:
        verdict_counts[str(rec.get("verdict") or "UNKNOWN")] += 1
        ts = rec.get("completed_at") or rec.get("timestamp")
        if isinstance(ts, str) and (latest_completed is None or ts > latest_completed):
            latest_completed = ts
        engine_from_receipts = engine_from_receipts or (rec.get("artifacts") or {}).get("particlegan_version")

    audit_doc = _read_json_safe(root / "reports/forge/refresh-audit.json")
    refresh_summary = (
        {
            "device": audit_doc.get("device"), "planned_runs": audit_doc.get("planned_runs"),
            "recorded_runs": len(audit_doc.get("runs") or {}),
            "started_at": audit_doc.get("started_at"), "completed_at": audit_doc.get("completed_at"),
        }
        if isinstance(audit_doc, dict) else None
    )
    installed_ver = _installed_engine_version()
    return {
        "schema": LEADERBOARD_PAYLOAD_SCHEMA,
        "schema_version": 1,
        "metadata": {
            "project": "ParticleStream", "engine": "particlegan",
            "engine_version": installed_ver if installed_ver != "unknown" else (engine_from_receipts or "unknown"),
            "receipt_engine_version": engine_from_receipts, "git_commit": _git_head_commit(root),
            "generated_at": timestamp, "dataset_repo": repo_id, "media_prefix": DEFAULT_MEDIA_PREFIX,
            "device": resolved_device, "view_id": view.id, "view_revision": int(view.revision), "goal": view.goal,
            "protocol": {"batch_size": 1, "seed": seed, "replay_policy": "none", "rehearsal_batch": 0},
        },
        "caveats": list(SCIENTIFIC_CAVEATS),
        "families": families_payload,
        "candidates": candidates_payload,
        "tasks": tasks_payload,
        "receipts_summary": {
            "total_receipts": len(receipt_docs), "by_status": dict(sorted(verdict_counts.items())),
            "device": resolved_device, "latest_completed_at": latest_completed, "refresh_audit": refresh_summary,
        },
        "capabilities": theory_state["capabilities"],
        "principles": theory_state["principles"],
        "theories": theory_state["theories"],
        "capability_matrix": theory_state["capability_matrix"],
        "theory_audit": theory_state["theory_audit"],
        "studies": theory_state["studies"],
        "media": sorted(media_entries.values(), key=lambda m: (m["family_id"], m["candidate_id"], m["task_id"])),
        "_internal": {"local_gif_sources": {k: str(v) for k, v in sorted(local_gif_sources.items())}, "receipt_docs": receipt_docs},
    }


def _build_parquet_rows(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rep_ids = {f["representative_id"] for f in payload["families"] if f.get("representative_id")}
    task_meta = {t["id"]: t for t in payload["tasks"]}
    cand_meta = {c["id"]: c for c in payload["candidates"]}
    media_map = {(m["candidate_id"], m["task_id"]): m for m in payload["media"]}

    lb_rows = [
        {
            "candidate_id": c["id"], "family_id": c["family_id"], "technique": c["technique"],
            "is_representative": c["id"] in rep_ids, "executable": bool(c["executable"]), "status": c["status"],
            "qualified_tier": int(c["qualified_tier"]),
            "required_pass": int(c["required_pass"]), "required_total": int(c["required_total"]),
            "required_measured": int(c["required_measured"]),
            "stretch_pass": int(c["stretch_pass"]), "stretch_total": int(c["stretch_total"]),
            "stretch_measured": int(c["stretch_measured"]),
            "total_pass": int(c["total_pass"]), "total_tasks": int(c["total_tasks"]), "total_measured": int(c["total_measured"]),
            "tier1_required_pass": int(((c.get("tier_breakdown") or {}).get("1") or {}).get("required_pass", 0)),
            "tier1_stretch_pass": int(((c.get("tier_breakdown") or {}).get("1") or {}).get("stretch_pass", 0)),
            "tier2_stretch_pass": int(((c.get("tier_breakdown") or {}).get("2") or {}).get("stretch_pass", 0)),
            "tier3_stretch_pass": int(((c.get("tier_breakdown") or {}).get("3") or {}).get("stretch_pass", 0)),
            "recipe_preset": str(c.get("recipe_preset") or ""), "parent": str(c.get("parent") or ""),
            "candidate_fingerprint": str(c.get("candidate_fingerprint") or ""),
            "engine_source_sha256": str(c.get("engine_source_sha256") or ""),
        }
        for c in payload["candidates"]
    ]

    receipt_rows = []
    for rec in (payload.get("_internal") or {}).get("receipt_docs") or ():
        cid, tid = str(rec.get("candidate_id") or ""), str(rec.get("task_id") or "")
        cinfo, tinfo, minfo = cand_meta.get(cid, {}), task_meta.get(tid, {}), media_map.get((cid, tid), {})
        binding, cost, grade = rec.get("binding") or {}, rec.get("cost") or {}, rec.get("grade") or {}
        wall = cost.get("wall_seconds")
        receipt_rows.append({
            "candidate_id": cid, "family_id": str(cinfo.get("family_id") or slug(str(rec.get("technique") or "unknown"))),
            "technique": str(rec.get("technique") or cinfo.get("technique") or ""), "task_id": tid,
            "adapter": str(tinfo.get("adapter") or ""), "tier": int(tinfo.get("tier") or 0),
            "importance": str(tinfo.get("importance") or ""), "device": str(rec.get("device") or payload["metadata"]["device"]),
            "seed": int(rec.get("seed") if rec.get("seed") is not None else 0), "verdict": str(rec.get("verdict") or "UNKNOWN"),
            "all_finite": bool(rec.get("all_finite", True)), "completed_steps": int(rec.get("completed_steps") or 0),
            "terminal_passing": int(rec.get("terminal_passing") or 0),
            "wall_seconds": float(wall) if isinstance(wall, (int, float)) else None,
            "completed_at": str(rec.get("completed_at") or rec.get("timestamp") or ""),
            "particlegan_version": str((rec.get("artifacts") or {}).get("particlegan_version") or ""),
            "candidate_fingerprint": str(rec.get("candidate_fingerprint") or binding.get("candidate_fingerprint") or ""),
            "task_fingerprint": str(rec.get("task_fingerprint") or binding.get("task_fingerprint") or ""),
            "engine_source_sha256": str(binding.get("engine_source_sha256") or ""),
            "adapter_source_sha256": str(binding.get("adapter_source_sha256") or ""),
            "gif_relpath": str(minfo.get("gif_relpath") or ""),
            "gif_sha256": str(minfo.get("sha256") or (rec.get("artifacts") or {}).get("gif_sha256") or ""),
            "live_json": json.dumps(json_safe(rec.get("live") or {}), sort_keys=True, allow_nan=False),
            "failed_bounds_json": json.dumps(list(grade.get("failed_bounds") or ()), allow_nan=False),
            "receipt_relpath": str(rec.get("_receipt_relpath") or ""),
        })

    study_rows = []
    for st in payload.get("studies") or ():
        ro = st.get("readout") if isinstance(st.get("readout"), dict) else {}
        study_rows.append({
            "id": str(st.get("id") or ""), "title": str(st.get("title") or ""),
            "loop_type": str(st.get("loop_type") or ""), "status": str(st.get("status") or ""),
            "candidate": str(st.get("candidate") or ""), "control": str(st.get("control") or ""),
            "hypothesis": str(st.get("hypothesis") or ""), "prediction": str(st.get("prediction") or ""),
            "falsifier": str(st.get("falsifier") or ""), "competing_explanation": str(st.get("competing_explanation") or ""),
            "target_capabilities_json": json.dumps(list(st.get("target_capabilities") or ()), allow_nan=False),
            "target_theories_json": json.dumps(list(st.get("target_theories") or ()), allow_nan=False),
            "target_tasks_json": json.dumps(list(st.get("target_tasks") or ()), allow_nan=False),
            "conclusion": str(ro.get("conclusion") or st.get("conclusion") or ""),
            "comparison": str(ro.get("comparison") or st.get("comparison") or ""),
            "next_action": str(ro.get("next_action") or st.get("next_action") or ""),
            "created_at": str(st.get("created_at") or ""), "updated_at": str(st.get("updated_at") or ""),
        })
    return lb_rows, receipt_rows, study_rows


def _write_parquet_tables(staging_dir: Path, payload: dict[str, Any]) -> dict[str, tuple[Path, int]]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to export Parquet tables; install with `pip install 'particlestream[hf]'`"
        ) from exc

    lb_rows, receipt_rows, study_rows = _build_parquet_rows(payload)
    specs = [
        ("data/leaderboard.parquet", lb_rows, [
            ("candidate_id", pa.string()), ("family_id", pa.string()), ("technique", pa.string()),
            ("is_representative", pa.bool_()), ("executable", pa.bool_()), ("status", pa.string()),
            ("qualified_tier", pa.int64()), ("required_pass", pa.int64()), ("required_total", pa.int64()),
            ("required_measured", pa.int64()), ("stretch_pass", pa.int64()), ("stretch_total", pa.int64()),
            ("stretch_measured", pa.int64()), ("total_pass", pa.int64()), ("total_tasks", pa.int64()),
            ("total_measured", pa.int64()), ("tier1_required_pass", pa.int64()), ("tier1_stretch_pass", pa.int64()),
            ("tier2_stretch_pass", pa.int64()), ("tier3_stretch_pass", pa.int64()),
            ("recipe_preset", pa.string()), ("parent", pa.string()),
            ("candidate_fingerprint", pa.string()), ("engine_source_sha256", pa.string()),
        ]),
        ("data/receipts.parquet", receipt_rows, [
            ("candidate_id", pa.string()), ("family_id", pa.string()), ("technique", pa.string()),
            ("task_id", pa.string()), ("adapter", pa.string()), ("tier", pa.int64()),
            ("importance", pa.string()), ("device", pa.string()), ("seed", pa.int64()),
            ("verdict", pa.string()), ("all_finite", pa.bool_()), ("completed_steps", pa.int64()),
            ("terminal_passing", pa.int64()), ("wall_seconds", pa.float64()), ("completed_at", pa.string()),
            ("particlegan_version", pa.string()), ("candidate_fingerprint", pa.string()),
            ("task_fingerprint", pa.string()), ("engine_source_sha256", pa.string()),
            ("adapter_source_sha256", pa.string()), ("gif_relpath", pa.string()), ("gif_sha256", pa.string()),
            ("live_json", pa.string()), ("failed_bounds_json", pa.string()), ("receipt_relpath", pa.string()),
        ]),
        ("data/studies.parquet", study_rows, [
            ("id", pa.string()), ("title", pa.string()), ("loop_type", pa.string()), ("status", pa.string()),
            ("candidate", pa.string()), ("control", pa.string()), ("hypothesis", pa.string()),
            ("prediction", pa.string()), ("falsifier", pa.string()), ("competing_explanation", pa.string()),
            ("target_capabilities_json", pa.string()), ("target_theories_json", pa.string()),
            ("target_tasks_json", pa.string()), ("conclusion", pa.string()), ("comparison", pa.string()),
            ("next_action", pa.string()), ("created_at", pa.string()), ("updated_at", pa.string()),
        ]),
    ]
    (staging_dir / "data").mkdir(parents=True, exist_ok=True)
    written: dict[str, tuple[Path, int]] = {}
    for relpath, rows, fields in specs:
        schema = pa.schema(fields)
        table = pa.Table.from_pydict({f.name: [r.get(f.name) for r in rows] for f in schema}, schema=schema)
        out = staging_dir / relpath
        pq.write_table(table, out, compression="zstd")
        written[relpath] = (out, len(rows))
    return written


def _create_traces_archive(root: Path, staging_dir: Path) -> dict[str, Any] | None:
    sources: list[Path] = []
    if (traces_dir := root / "reports/forge/traces").is_dir():
        sources.extend(sorted(p for p in traces_dir.rglob("*") if p.is_file()))
    if (cohorts_dir := root / "reports/forge/cohorts").is_dir():
        sources.extend(sorted(p for p in cohorts_dir.rglob("*.gif") if p.is_file()))
    if not sources:
        return None
    members: dict[str, dict[str, Any]] = {}
    tmp_tar = staging_dir / "_tmp_traces.tar.gz"
    # Keep the outer gzip header as reproducible as the tar members.
    with (
        tmp_tar.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed,
        tarfile.open(mode="w", fileobj=compressed) as tf,
    ):
        for path in sources:
            rel = path.relative_to(root).as_posix()
            m_sha, m_size = _sha256_file(path)
            members[rel] = {"sha256": m_sha, "bytes": m_size}
            info = tf.gettarinfo(str(path), arcname=rel)
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            with path.open("rb") as fh:
                tf.addfile(info, fh)
    sha, size = _sha256_file(tmp_tar)
    relpath = f"archives/sha256/{sha}.tar.gz"
    final_path = staging_dir / relpath
    final_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp_tar), str(final_path))
    return {
        "hf_path": relpath, "sha256": sha, "bytes": size,
        "member_count": len(sources), "members": members,
    }


def render_dataset_card(
    payload: dict[str, Any], *, repo_id: str = DEFAULT_DATASET_REPO, parquet_counts: dict[str, int] | None = None
) -> str:
    meta, counts = payload["metadata"], parquet_counts or {}
    git_commit, proto = meta.get("git_commit") or "unknown", meta["protocol"]
    lines = [
        "---",
        "license: mit",
        "pretty_name: ParticleStream Forge Evidence & Benchmarks",
        "tags:",
        "  - particlestream",
        "  - particlegan",
        "  - online-learning",
        "  - sequential-gan",
        "  - benchmarks",
        "  - forge",
        "  - pytorch",
        "configs:",
        "  - config_name: leaderboard",
        "    default: true",
        "    data_files:",
        "      - split: train",
        "        path: data/leaderboard.parquet",
        "  - config_name: receipts",
        "    data_files:",
        "      - split: train",
        "        path: data/receipts.parquet",
        "  - config_name: studies",
        "    data_files:",
        "      - split: train",
        "        path: data/studies.parquet",
        "---",
        "",
        "# ParticleStream Forge Evidence & Benchmarks",
        "",
        "Public sequential (`batch_size=1`) benchmark tables, Forge qualification receipts, problem-side "
        "capability/theory graph exports, study cards, actual-training `goal.gif` media, and optional "
        "content-addressed trace archives for [HyperGAN/ParticleStream](https://github.com/HyperGAN/ParticleStream).",
        "",
        f"- **Interactive Space:** [{DEFAULT_SPACE_REPO}](https://huggingface.co/spaces/{DEFAULT_SPACE_REPO})",
        f"- **Source Git commit:** `{git_commit[:12]}` (`{git_commit}`)",
        f"- **Generated (UTC):** `{meta['generated_at']}`",
        f"- **Engine:** `{meta['engine']}=={meta['engine_version']}` (`device={meta['device']}`)",
        f"- **View:** `{meta['view_id']}` (revision `{meta['view_revision']}`)",
        f"- **Protocol:** `batch_size={proto['batch_size']}`, `seed={proto['seed']}`, `replay_policy={proto['replay_policy']}`, `rehearsal_batch={proto['rehearsal_batch']}`",
        f"- **Coverage:** {len(payload['families'])} families · {len(payload['candidates'])} candidates · {len(payload['tasks'])} tasks · {len(payload['capabilities'])} capabilities · {len(payload['theories'])} theories · {len(payload['studies'])} studies · {len(payload['media'])} GIFs",
        "",
        "## Dataset Tables",
        "",
        "| Config | File | Rows | Description |",
        "| --- | --- | ---: | --- |",
        f"| `leaderboard` | `data/leaderboard.parquet` | {counts.get('data/leaderboard.parquet', len(payload['candidates']))} | Ranked candidates & family representatives with required/stretch tier counts and provenance digests. |",
        f"| `receipts` | `data/receipts.parquet` | {counts.get('data/receipts.parquet', payload['receipts_summary']['total_receipts'])} | Per-(candidate, task) Forge receipts with verdict, terminal checks, wall time, live metrics JSON, and GIF links. |",
        f"| `studies` | `data/studies.parquet` | {counts.get('data/studies.parquet', len(payload['studies']))} | Frozen research study cards with hypotheses, predictions, falsifiers, and readouts. |",
        "| *(Space payload)* | `data/leaderboard.json` | 1 | Combined JSON powering the Static Space (leaderboard, capability matrix, theory graph, studies, media). |",
        "",
        "## Scientific Caveats",
        "",
        *[f"- {c}" for c in payload["caveats"]],
        "",
        "## SHA-256 Verified Archive Hydration",
        "",
        "```bash",
        "python -m particlestream.hf_publish hydrate \\",
        f"  --repo {repo_id} --rev <40-char-hf-revision> \\",
        "  --relpath archives/sha256/<sha256>.tar.gz --sha256 <sha256> \\",
        "  --dest runs/forge/hydrated/<target>",
        "```",
        "",
    ]
    return "\n".join(lines)


def stage_hf_dataset_bundle(
    root: Path | str,
    output_dir: Path | str,
    *,
    repo_id: str = DEFAULT_DATASET_REPO,
    device: str | None = None,
    view_id: str | None = None,
    collect_media: bool = True,
    archive_traces: bool = False,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Stage README, Parquet tables, leaderboard.json, GIFs, and optional trace archives locally."""
    root, staging_dir = Path(root).resolve(), Path(output_dir).resolve()
    staging_dir.mkdir(parents=True, exist_ok=True)

    payload = collect_leaderboard_payload(
        root, repo_id=repo_id, device=device, view_id=view_id, generated_at=generated_at, collect_media=collect_media
    )
    public = {k: v for k, v in payload.items() if k != "_internal"}
    internal = payload.get("_internal") or {}

    staged_files: dict[str, dict[str, Any]] = {}
    parquet_counts: dict[str, int] = {}
    for relpath, (local_path, rows) in _write_parquet_tables(staging_dir, payload).items():
        sha, size = _sha256_file(local_path)
        staged_files[relpath] = {"path": relpath, "sha256": sha, "bytes": size, "rows": rows}
        parquet_counts[relpath] = rows

    json_path = staging_dir / "data/leaderboard.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(json_safe(public), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    j_sha, j_size = _sha256_file(json_path)
    staged_files["data/leaderboard.json"] = {
        "path": "data/leaderboard.json", "sha256": j_sha, "bytes": j_size,
        "families": len(public["families"]), "candidates": len(public["candidates"]), "tasks": len(public["tasks"]),
    }

    if collect_media:
        for gif_relpath, src_str in sorted((internal.get("local_gif_sources") or {}).items()):
            dst = staging_dir / gif_relpath
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(src_str), dst)
            sha, size = _sha256_file(dst)
            staged_files[gif_relpath] = {"path": gif_relpath, "sha256": sha, "bytes": size}

    archives: list[dict[str, Any]] = []
    if archive_traces and (arch := _create_traces_archive(root, staging_dir)) is not None:
        staged_files[arch["hf_path"]] = {"path": arch["hf_path"], "sha256": arch["sha256"], "bytes": arch["bytes"]}
        archives.append(arch)

    readme_path = staging_dir / "README.md"
    readme_path.write_text(render_dataset_card(public, repo_id=repo_id, parquet_counts=parquet_counts), encoding="utf-8")
    r_sha, r_size = _sha256_file(readme_path)
    staged_files["README.md"] = {"path": "README.md", "sha256": r_sha, "bytes": r_size}

    media_index = {
        "schema_version": 1, "schema": MEDIA_INDEX_SCHEMA, "qualification_input": False,
        "hf_repo": repo_id, "media_prefix": DEFAULT_MEDIA_PREFIX, "generated_at": public["metadata"]["generated_at"],
        "items": [
            {
                "family_id": m["family_id"], "candidate_id": m["candidate_id"], "task_id": m["task_id"],
                "gif_relpath": m["gif_relpath"], "gif_sha256": m["sha256"], "bytes": m["bytes"],
                "verdict": m["verdict"], "device": m["device"], "qualification_input": False,
            }
            for m in public["media"]
        ],
    }
    archive_index = {
        "schema_version": 1, "schema": ARCHIVE_INDEX_SCHEMA, "qualification_input": False,
        "hf_repo": repo_id, "generated_at": public["metadata"]["generated_at"],
        "archives": archives,
    }
    return {
        "schema_version": 1, "repo_id": repo_id, "staging_dir": str(staging_dir),
        "git_commit": public["metadata"]["git_commit"], "generated_at": public["metadata"]["generated_at"],
        "files": dict(sorted(staged_files.items())),
        "archives": [{k: v for k, v in a.items() if k != "members"} for a in archives],
        "archive_index": archive_index, "media_index": media_index,
        "summary": {
            "file_count": len(staged_files), "total_bytes": sum(f["bytes"] for f in staged_files.values()),
            "families": len(public["families"]), "candidates": len(public["candidates"]),
            "tasks": len(public["tasks"]), "media_count": len(public["media"]), "archive_count": len(archives),
        },
        "payload": public,
    }


def _write_compact_manifest(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write compact canonical JSON so git manifests stay well below the 500 KiB bloat cap."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(json_safe(payload), separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        tmp.write_text(raw, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _extract_commit_sha(commit_info: Any, api: Any, repo_id: str) -> str:
    oid = getattr(commit_info, "oid", None)
    if isinstance(oid, str) and HF_SHA_RE.fullmatch(oid):
        return oid
    url = getattr(commit_info, "commit_url", None)
    if isinstance(url, str) and HF_SHA_RE.fullmatch(tail := url.rstrip("/").rsplit("/", 1)[-1]):
        return tail
    sha = getattr(api.repo_info(repo_id, repo_type="dataset"), "sha", None)
    if isinstance(sha, str) and HF_SHA_RE.fullmatch(sha):
        return sha
    raise RuntimeError(f"unable to determine 40-char HF revision SHA for {repo_id}")


def publish_hf_dataset(
    root: Path | str,
    *,
    repo_id: str = DEFAULT_DATASET_REPO,
    dry_run: bool = False,
    staging_dir: Path | str | None = None,
    device: str | None = None,
    view_id: str | None = None,
    collect_media: bool = True,
    archive_traces: bool = False,
    commit_message: str | None = None,
    write_manifests: bool = True,
    generated_at: str | None = None,
    api: Any = None,
) -> dict[str, Any]:
    """Stage and atomically publish ParticleStream Forge evidence to a Hugging Face Dataset."""
    root = Path(root).resolve()
    _validate_repo_id(repo_id)
    temp_holder = None if staging_dir is not None else tempfile.TemporaryDirectory(prefix="particlestream-hf-stage-")
    stage_path = Path(staging_dir).resolve() if staging_dir is not None else Path(temp_holder.name)

    try:
        bundle = stage_hf_dataset_bundle(
            root, stage_path, repo_id=repo_id, device=device, view_id=view_id,
            collect_media=collect_media, archive_traces=archive_traces, generated_at=generated_at,
        )
        hf_revision = None
        if not dry_run:
            if api is None:
                try:
                    from huggingface_hub import CommitOperationAdd, HfApi
                except ImportError as exc:
                    raise RuntimeError(
                        "huggingface_hub is required to publish; install with `pip install 'particlestream[hf]'`"
                    ) from exc
                api, op_factory = HfApi(), CommitOperationAdd
            else:
                try:
                    from huggingface_hub import CommitOperationAdd as op_factory
                except ImportError:
                    op_factory = lambda path_in_repo, path_or_fileobj: {
                        "path_in_repo": path_in_repo, "path_or_fileobj": path_or_fileobj,
                    }
            api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
            operations = [
                op_factory(path_in_repo=relpath, path_or_fileobj=str(stage_path / relpath))
                for relpath in sorted(bundle["files"])
            ]
            short_sha = (bundle["git_commit"] or "working-tree")[:10]
            msg = commit_message or f"Publish ParticleStream Forge evidence ({short_sha})"
            commit_info = api.create_commit(repo_id=repo_id, repo_type="dataset", operations=operations, commit_message=msg)
            hf_revision = _extract_commit_sha(commit_info, api, repo_id)

        existing_arch = _read_json_safe(root / DEFAULT_ARCHIVE_INDEX_RELPATH) or {}
        new_archive_paths = {x["hf_path"] for x in bundle["archives"]}
        prior_archives = [
            a for a in (existing_arch.get("archives") or ())
            if isinstance(a, dict) and a.get("hf_path") not in new_archive_paths
        ]
        all_archive_summaries = [
            {k: v for k, v in a.items() if k != "members"}
            for a in prior_archives
        ] + list(bundle["archives"])

        receipt = {
            "schema_version": 1, "schema": PUBLICATION_RECEIPT_SCHEMA,
            "published_at": bundle["generated_at"], "git_source_commit": bundle["git_commit"],
            "repo": repo_id, "repo_type": "dataset", "hf_revision": hf_revision, "dry_run": bool(dry_run),
            "files": {rp: {k: v for k, v in m.items() if k != "path"} for rp, m in sorted(bundle["files"].items())},
            "archives": all_archive_summaries, "summary": bundle["summary"],
            "qualification_input": False, "qualification_reuse": False, "training_launched": False,
        }
        if not dry_run and write_manifests:
            media_index_path = root / DEFAULT_MEDIA_INDEX_RELPATH
            if collect_media or not media_index_path.is_file():
                _write_compact_manifest(
                    media_index_path,
                    {**bundle["media_index"], "hf_revision": hf_revision},
                )
            if bundle["archives"]:
                new_list = [{**a, "hf_revision": hf_revision} for a in bundle["archive_index"]["archives"]]
                merged_arch = {
                    **bundle["archive_index"],
                    "hf_revision": hf_revision,
                    "archives": prior_archives + new_list,
                }
                _write_compact_manifest(root / DEFAULT_ARCHIVE_INDEX_RELPATH, merged_arch)
                receipt["archive_index_path"] = DEFAULT_ARCHIVE_INDEX_RELPATH.as_posix()
            elif prior_archives and (root / DEFAULT_ARCHIVE_INDEX_RELPATH).is_file():
                receipt["archive_index_path"] = DEFAULT_ARCHIVE_INDEX_RELPATH.as_posix()
            _write_compact_manifest(root / DEFAULT_PUBLICATION_RECEIPT_RELPATH, receipt)
            receipt["media_index_path"] = DEFAULT_MEDIA_INDEX_RELPATH.as_posix()
            receipt["receipt_path"] = DEFAULT_PUBLICATION_RECEIPT_RELPATH.as_posix()
        if staging_dir is not None:
            receipt["staging_dir"] = str(stage_path)
        return receipt
    finally:
        if temp_holder is not None:
            temp_holder.cleanup()


def _safe_extract_tar(archive_path: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            mpath = Path(member.name)
            if mpath.is_absolute() or ".." in mpath.parts:
                raise ValueError(f"unsafe archive member path: {member.name!r}")
            if member.issym() or member.islnk():
                raise ValueError(f"refusing archive link member: {member.name!r}")
            if not (dest_resolved / mpath).resolve().is_relative_to(dest_resolved):
                raise ValueError(f"archive member escapes destination: {member.name!r}")
        dest_resolved.mkdir(parents=True, exist_ok=True)
        for member in members:
            tf.extract(member, path=dest_resolved, set_attrs=False, filter="data")


def hydrate_archive(
    repo_id: str, revision: str, relpath: str, expected_sha256: str, dest: Path | str, *, hf_download=None
) -> Path:
    """Opt-in SHA-256 verified hydration of an archive or media file from the HF Dataset."""
    _validate_repo_id(repo_id)
    if not isinstance(revision, str) or not HF_SHA_RE.fullmatch(revision):
        raise ValueError(f"revision must be a pinned 40-char hex SHA, got {revision!r}")
    if not isinstance(expected_sha256, str) or not SHA256_RE.fullmatch(expected_sha256.lower()):
        raise ValueError(f"expected_sha256 must be 64-char hex, got {expected_sha256!r}")
    norm_rel = str(relpath).replace("\\", "/").lstrip("./")
    if not norm_rel or norm_rel.startswith("/") or ".." in Path(norm_rel).parts:
        raise ValueError(f"invalid relative path in HF dataset: {relpath!r}")
    dest_path = Path(dest).resolve()
    if dest_path.exists():
        raise FileExistsError(f"hydration destination already exists: {dest_path}")

    if hf_download is None:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError("huggingface_hub is required to hydrate; install with `pip install 'particlestream[hf]'`") from exc
        downloaded = Path(hf_hub_download(repo_id=repo_id, filename=norm_rel, revision=revision, repo_type="dataset"))
    else:
        downloaded = Path(hf_download(repo_id=repo_id, filename=norm_rel, revision=revision, repo_type="dataset"))

    actual_sha, _ = _sha256_file(downloaded)
    if actual_sha.lower() != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {repo_id}@{revision}:{norm_rel}: expected {expected_sha256.lower()}, got {actual_sha.lower()}")

    if norm_rel.endswith((".tar.gz", ".tgz")):
        _safe_extract_tar(downloaded, dest_path)
    else:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, dest_path)
    return dest_path


def verify_hf_surfaces(
    dataset_repo: str = DEFAULT_DATASET_REPO,
    space_repo: str = DEFAULT_SPACE_REPO,
    revision: str | None = None,
    *,
    timeout: float = 15.0,
    opener=None,
) -> dict[str, Any]:
    """Verify live HTTP reachability and schema validity of the HF Dataset and Static Space."""
    _validate_repo_id(dataset_repo)
    _validate_repo_id(space_repo)
    rev = revision or "main"
    fetch = opener or (lambda req, timeout: urlopen(req, timeout=timeout))

    def _get(url: str) -> tuple[int, bytes]:
        with fetch(Request(url, headers={"User-Agent": "ParticleStream-HF-Verify/1.0"}), timeout=timeout) as resp:
            return int(getattr(resp, "status", 200)), resp.read()

    checks: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    sample_gif_rel = None

    for name, url, validator in [
        ("dataset_card", f"https://huggingface.co/datasets/{dataset_repo}/raw/{rev}/README.md",
         lambda st, b: st == 200 and b.decode("utf-8", "replace").lstrip().startswith("---") and "configs:" in b.decode("utf-8", "replace")),
        ("leaderboard_json", f"https://huggingface.co/datasets/{dataset_repo}/resolve/{rev}/data/leaderboard.json", None),
        ("space_html", f"https://huggingface.co/spaces/{space_repo}/raw/main/index.html",
         lambda st, b: st == 200 and "<html" in b.decode("utf-8", "replace").lower() and "app.js" in b.decode("utf-8", "replace")),
    ]:
        try:
            st, body = _get(url)
            if name == "leaderboard_json":
                doc = json.loads(body.decode("utf-8"))
                ok = st == 200 and doc.get("schema") == LEADERBOARD_PAYLOAD_SCHEMA and isinstance(doc.get("families"), list)
                checks[name] = {"ok": ok, "status": st, "url": url, "bytes": len(body),
                                "families": len(doc.get("families") or ()), "tasks": len(doc.get("tasks") or ())}
                media = doc.get("media") or []
                if media and isinstance(media[0], dict):
                    sample_gif_rel = media[0].get("gif_relpath")
            else:
                ok = bool(validator(st, body))
                checks[name] = {"ok": ok, "status": st, "url": url, "bytes": len(body)}
            if not ok:
                errors.append(f"{name} invalid at {url} (status={st})")
        except (HTTPError, URLError, OSError, json.JSONDecodeError) as err:
            checks[name] = {"ok": False, "url": url, "error": str(err)}
            errors.append(f"{name} failed: {err}")

    if sample_gif_rel:
        gif_url = f"https://huggingface.co/datasets/{dataset_repo}/resolve/{rev}/{sample_gif_rel.lstrip('/')}"
        try:
            st, body = _get(gif_url)
            ok = st == 200 and body[:4] == b"GIF8"
            checks["sample_gif"] = {"ok": ok, "status": st, "url": gif_url, "bytes": len(body)}
            if not ok:
                errors.append(f"sample_gif invalid at {gif_url}")
        except (HTTPError, URLError, OSError) as err:
            checks["sample_gif"] = {"ok": False, "url": gif_url, "error": str(err)}
            errors.append(f"sample_gif failed: {err}")
    else:
        checks["sample_gif"] = {"ok": True, "skipped": True, "reason": "no media indexed"}

    return {"ok": not errors, "dataset_repo": dataset_repo, "space_repo": space_repo, "revision": rev, "checks": checks, "errors": errors}


def evict_local_bloat(root: Path | str, *, apply: bool = False, receipt_path: Path | None = None) -> dict[str, Any]:
    """Plan or apply safe eviction of verified HF-published GIFs and archived traces under reports/forge/.

    Evicts only binary GIFs (``reports/forge/gifs/*.gif`` and ``reports/forge/cohorts/**/*.gif``)
    and bulk traces (``reports/forge/traces/**``) whose exact SHA-256 is verified in the live
    HF publication manifests, while preserving compact receipts and historical cohort JSONs
    (``cohorts/*/{tasks.json,manifest.json,receipts/}``).
    """
    root = Path(root).resolve()
    rec_file = receipt_path if receipt_path is not None else (root / DEFAULT_PUBLICATION_RECEIPT_RELPATH)
    rec = _read_json_safe(rec_file)
    verified_rev = None
    has_archive = False
    published_files: dict[str, Any] = {}
    if isinstance(rec, dict) and not rec.get("dry_run") and isinstance(rec.get("hf_revision"), str) and HF_SHA_RE.fullmatch(rec["hf_revision"]):
        verified_rev = rec["hf_revision"]
        has_archive = bool(rec.get("archives"))
        published_files = rec.get("files") if isinstance(rec.get("files"), dict) else {}
    if apply and not verified_rev:
        raise RuntimeError(f"Refusing --apply: no verified live HF publication receipt with 40-char hf_revision at {rec_file}.")

    mdoc = _read_json_safe(root / DEFAULT_MEDIA_INDEX_RELPATH) or {}
    indexed_shas = {
        sha for item in (mdoc.get("items") or ())
        if isinstance(sha := (item.get("gif_sha256") or item.get("sha256")), str) and SHA256_RE.fullmatch(sha)
    }

    adoc = _read_json_safe(root / DEFAULT_ARCHIVE_INDEX_RELPATH) or {}
    archived_members: dict[str, str] = {}
    for arch in adoc.get("archives") or ():
        if not isinstance(arch, dict):
            continue
        arch_rev = arch.get("hf_revision") or adoc.get("hf_revision")
        arch_path, arch_sha = arch.get("hf_path"), arch.get("sha256")
        in_receipt = isinstance(published_files.get(arch_path), dict) and published_files[arch_path].get("sha256") == arch_sha
        if in_receipt or (isinstance(arch_rev, str) and HF_SHA_RE.fullmatch(arch_rev)):
            for rel, meta in (arch.get("members") or {}).items():
                if isinstance(meta, dict) and isinstance(meta.get("sha256"), str):
                    archived_members[rel] = meta["sha256"]
            has_archive = True

    evict_gifs, unverified_gifs = [], []
    if (gifs_dir := root / "reports/forge/gifs").is_dir():
        for path in sorted(gifs_dir.rglob("*.gif")):
            sha, size = _sha256_file(path)
            rel = path.relative_to(root).as_posix()
            (evict_gifs.append({"path": rel, "sha256": sha, "bytes": size}) if sha in indexed_shas else unverified_gifs.append(rel))

    def _is_archived(rel: str, sha: str) -> bool:
        if archived_members:
            return archived_members.get(rel) == sha
        return has_archive

    evict_cohort_gifs, unverified_cohort_gifs = [], []
    if (cohorts_dir := root / "reports/forge/cohorts").is_dir():
        for path in sorted(cohorts_dir.rglob("*.gif")):
            sha, size = _sha256_file(path)
            rel = path.relative_to(root).as_posix()
            if _is_archived(rel, sha):
                evict_cohort_gifs.append({"path": rel, "sha256": sha, "bytes": size})
            else:
                unverified_cohort_gifs.append(rel)

    evict_traces, unverified_traces = [], []
    if (traces_dir := root / "reports/forge/traces").is_dir():
        for path in sorted(p for p in traces_dir.rglob("*") if p.is_file()):
            sha, size = _sha256_file(path)
            rel = path.relative_to(root).as_posix()
            if _is_archived(rel, sha):
                evict_traces.append({"path": rel, "sha256": sha, "bytes": size})
            else:
                unverified_traces.append(rel)

    deleted = []
    if apply:
        for item in evict_gifs + evict_cohort_gifs + evict_traces:
            (root / item["path"]).unlink(missing_ok=True)
            deleted.append(item["path"])
    return {
        "apply": bool(apply), "verified_hf_revision": verified_rev, "has_trace_archive": has_archive,
        "evictable_gifs": len(evict_gifs), "evictable_gif_bytes": sum(i["bytes"] for i in evict_gifs),
        "unverified_gifs": len(unverified_gifs),
        "evictable_cohort_gifs": len(evict_cohort_gifs),
        "evictable_cohort_gif_bytes": sum(i["bytes"] for i in evict_cohort_gifs),
        "unverified_cohort_gifs": len(unverified_cohort_gifs),
        "evictable_trace_files": len(evict_traces),
        "evictable_trace_bytes": sum(i["bytes"] for i in evict_traces),
        "skipped_traces_without_archive": len(unverified_traces) + (0 if has_archive else len(unverified_cohort_gifs)),
        "deleted_count": len(deleted),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ParticleStream Hugging Face Dataset publishing CLI")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    sub = p.add_subparsers(dest="command", required=True)

    for name, help_text in [("stage", "Stage HF Dataset bundle locally"), ("publish", "Stage and publish to HF Dataset")]:
        c = sub.add_parser(name, help=help_text)
        c.add_argument("--repo", default=DEFAULT_DATASET_REPO)
        c.add_argument("--device", default=None)
        c.add_argument("--view", default=None)
        c.add_argument("--no-media", action="store_true")
        c.add_argument("--archive-traces", action="store_true")
        if name == "stage":
            c.add_argument("--output-dir", type=Path, required=True)
        else:
            c.add_argument("--dry-run", action="store_true")
            c.add_argument("--staging-dir", type=Path, default=None)
            c.add_argument("--commit-message", default=None)
            c.add_argument("--no-manifests", action="store_true")

    ver = sub.add_parser("verify", help="Verify live HF Dataset and Static Space surfaces")
    ver.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    ver.add_argument("--space-repo", default=DEFAULT_SPACE_REPO)
    ver.add_argument("--rev", default=None)

    hyd = sub.add_parser("hydrate", help="SHA-256 verified hydration from HF Dataset")
    hyd.add_argument("--repo", default=DEFAULT_DATASET_REPO)
    hyd.add_argument("--rev", required=True)
    hyd.add_argument("--relpath", required=True)
    hyd.add_argument("--sha256", required=True)
    hyd.add_argument("--dest", type=Path, required=True)

    ev = sub.add_parser("evict-local-bloat", help="Plan or apply safe eviction of published local bloat")
    mode = ev.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True)
    mode.add_argument("--apply", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "stage":
            res = stage_hf_dataset_bundle(
                args.root, args.output_dir, repo_id=args.repo, device=args.device, view_id=args.view,
                collect_media=not args.no_media, archive_traces=args.archive_traces,
            )
            out = {k: v for k, v in res.items() if k not in {"payload", "media_index", "archive_index"}}
        elif args.command == "publish":
            out = publish_hf_dataset(
                args.root, repo_id=args.repo, dry_run=args.dry_run, staging_dir=args.staging_dir,
                device=args.device, view_id=args.view, collect_media=not args.no_media,
                archive_traces=args.archive_traces, commit_message=args.commit_message,
                write_manifests=not args.no_manifests,
            )
        elif args.command == "verify":
            out = verify_hf_surfaces(dataset_repo=args.dataset_repo, space_repo=args.space_repo, revision=args.rev)
            print(json.dumps(json_safe(out), indent=2, sort_keys=True, allow_nan=False))
            return 0 if out["ok"] else 1
        elif args.command == "hydrate":
            dest = hydrate_archive(args.repo, args.rev, args.relpath, args.sha256, args.dest)
            out = {"hydrated": str(dest), "repo": args.repo, "revision": args.rev, "relpath": args.relpath}
        else:
            out = evict_local_bloat(args.root, apply=bool(args.apply))
        print(json.dumps(json_safe(out), indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
