#!/usr/bin/env python3
"""Lean 2-worker Google Colab Forge runner for ParticleStream.

Dispatches strict batch_size=1, seed=0 forge refreshes, control checks,
candidate sweeps, and task-discovery runs across up to two concurrent Colab GPU
instances with isolated per-worker configs, VM watchdog teardown, tail-friendly
JSONL events, zero secret leakage, and SHA-verified local merges.
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import textwrap
import threading
import time
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_REPO_URL = "https://github.com/HyperGAN/ParticleStream.git"
DEFAULT_VIEW = "single_stream_stability"
DEFAULT_PARTICLEGAN_VERSION = "0.20.0"
DEFAULT_WORKERS = 2
DEFAULT_GPU = "L4"
PROTOCOL_SEED = 0
PROTOCOL_BATCH_SIZE = 1
TRANSIENT_RETRY_RCS = frozenset({124})
CANONICAL_ONLINE_PARENTS = ("online-bcap-adam", "online-bispf-early", "online-ka2-ready")
OVERLAY_ALLOWED_PREFIXES = ("particlestream/", "configs/forge/", "ops/", "pyproject.toml")

COLAB_GPU_SPECS: dict[str, dict[str, Any]] = {
    "cpu": {"cuda_model": None, "vram_gb": 0.0, "cu_per_hr": 0.07, "colab_flag": None, "device": "cpu"},
    "T4": {"cuda_model": "Tesla T4", "vram_gb": 15.6, "cu_per_hr": 1.15, "colab_flag": "T4", "device": "cuda"},
    "L4": {"cuda_model": "NVIDIA L4", "vram_gb": 23.7, "cu_per_hr": 1.94, "colab_flag": "L4", "device": "cuda"},
    "G4": {"cuda_model": "NVIDIA G4", "vram_gb": 24.0, "cu_per_hr": 3.00, "colab_flag": "G4", "device": "cuda"},
    "A100": {"cuda_model": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0, "cu_per_hr": 6.80, "colab_flag": "A100", "device": "cuda"},
    "H100": {"cuda_model": "NVIDIA H100 80GB HBM3", "vram_gb": 80.0, "cu_per_hr": 12.00, "colab_flag": "H100", "device": "cuda"},
}

SECRET_ENV_PATTERNS = (
    "TOKEN", "SECRET", "PASSWORD", "PASSWD", "API_KEY", "PRIVATE_KEY",
    "CREDENTIAL", "HF_", "HUGGING_FACE", "HUGGINGFACE", "GH_", "GITHUB_",
    "OPENAI_", "ANTHROPIC_", "AWS_", "GCP_", "GOOGLE_APPLICATION_CREDENTIALS",
)
SECRET_TEXT_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_TOKEN|GH_TOKEN|GITHUB_TOKEN)\s*="),
)
FORBIDDEN_OVERLAY_NAMES = (".env", "id_rsa", "id_ed25519", "token", "stored_tokens", "credentials.json")


def utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")


def normalize_gpu(gpu: str) -> str:
    raw = gpu.strip()
    if raw.lower() == "cpu":
        return "cpu"
    upper = raw.upper()
    if upper not in COLAB_GPU_SPECS:
        raise ValueError(f"Unsupported --gpu {gpu!r}; choose from {', '.join(COLAB_GPU_SPECS)}")
    return upper


def gpu_device_cohort(gpu: str) -> str:
    return str(COLAB_GPU_SPECS[normalize_gpu(gpu)]["device"])


def sanitize_remote_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Strip token/credential env vars before invoking any Colab CLI command."""
    src = os.environ if env is None else env
    return {k: v for k, v in src.items() if not any(p in k.upper() for p in SECRET_ENV_PATTERNS)}


def assert_no_secrets(text: str, *, context: str = "remote payload") -> None:
    """Fail closed if any token, secret assignment, or private key appears in text."""
    for pat in SECRET_TEXT_PATTERNS:
        if pat.search(text):
            raise ValueError(f"Refusing to emit {context}: detected forbidden secret/credential pattern")


def append_event(events_path: Path, event: str, **fields: Any) -> dict[str, Any]:
    record = {"ts": utc_stamp(), "event": event, **fields}
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
        fh.flush()
    return record


def atomic_write_bytes(dest: Path, payload: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def run_with_hard_timeout(
    cmd: list[str], *, timeout_seconds: float, kill_grace: float = 10.0, stdin_text: str | None = None,
    cwd: Path | None = None, env: dict[str, str] | None = None, log_file: Path | None = None,
    on_line: Any = None, capture: bool = False,
) -> tuple[int, str]:
    """Run cmd in its own process group with guaranteed SIGTERM -> SIGKILL timeout."""
    proc = subprocess.Popen(
        cmd, cwd=str(cwd) if cwd else None, env=env,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )
    chunks: list[str] = []
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_file.open("a", encoding="utf-8") if log_file else None
    lock = threading.Lock()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            if capture:
                chunks.append(line)
            if log_fh is not None:
                with lock:
                    log_fh.write(line)
                    log_fh.flush()
            if on_line is not None:
                on_line(line)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    try:
        if stdin_text is not None and proc.stdin is not None:
            try:
                proc.stdin.write(stdin_text)
                proc.stdin.close()
            except BrokenPipeError:
                pass
        try:
            rc = proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            for sig, wait_s in ((signal.SIGTERM, kill_grace), (signal.SIGKILL, 5.0)):
                try:
                    os.killpg(proc.pid, sig)
                except OSError:
                    proc.kill()
                try:
                    proc.wait(timeout=wait_s)
                    break
                except subprocess.TimeoutExpired:
                    continue
            rc = 124
    finally:
        reader.join(timeout=2.0)
        if log_fh is not None:
            log_fh.close()
    return rc, "".join(chunks)


def _run_colab_retry(
    cmd: list[str], *, timeout_seconds: float, retries: int = 1, backoff_seconds: float = 3.0,
    stdin_text: str | None = None, log_file: Path | None = None, capture: bool = True,
) -> tuple[int, str]:
    rc, out, safe_env = 0, "", sanitize_remote_env()
    for attempt in range(max(0, int(retries)) + 1):
        rc, out = run_with_hard_timeout(
            cmd, timeout_seconds=timeout_seconds, stdin_text=stdin_text, env=safe_env, log_file=log_file, capture=capture
        )
        if rc == 0 or rc not in TRANSIENT_RETRY_RCS or attempt >= retries:
            return rc, out
        if backoff_seconds > 0:
            time.sleep(backoff_seconds)
    return rc, out


# ---------------------------------------------------------------------------
# Workspace coverage, candidate selection, and 2-worker sharding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkItem:
    candidate_id: str
    task_id: str
    adapter: str
    tier: int
    importance: str
    steps: int
    batch_size: int
    estimated_seconds: float
    reason: str


@dataclass(frozen=True)
class WorkerShard:
    worker_index: int
    worker_name: str
    gpu: str
    config_dir: str
    items: list[WorkItem]
    estimated_seconds: float


def _load_workspace(root: Path):
    from particlestream.forge import StreamWorkspace
    from particlestream.suite import REGISTRY
    return StreamWorkspace(root, registry=REGISTRY)


def is_strict_online_candidate(candidate: Any) -> bool:
    pol = candidate.memory_policy if hasattr(candidate, "memory_policy") else candidate.get("memory_policy", {})
    return pol.get("replay_policy") == "none" and int(pol.get("rehearsal_batch", 0)) == 0


def estimate_task_seconds(task: Any) -> float:
    adapter = getattr(task, "adapter", None) or (task.get("adapter") if isinstance(task, dict) else "seq_image")
    steps = int(getattr(task, "steps", None) or (task.get("steps") if isinstance(task, dict) else 480))
    return round(max(2.0, steps * {"gym_robotics": 0.055, "minimal_probe": 0.032, "seq_image": 0.025}.get(str(adapter), 0.03)), 2)


def select_candidates(
    declarations: dict[str, Any], *, scope: str = "all", explicit: list[str] | None = None,
    qualifications: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    """Deterministically select strict-online candidates for refresh or targeted runs."""
    if explicit:
        out, seen = [], set()
        for raw in explicit:
            cid = raw.strip()
            if not cid or cid in seen:
                continue
            if cid not in declarations:
                raise KeyError(f"Unknown candidate {cid!r}")
            if not is_strict_online_candidate(declarations[cid]):
                raise ValueError(f"Candidate {cid!r} violates replay_policy='none' / rehearsal_batch=0")
            seen.add(cid)
            out.append(cid)
        return out

    executable = {cid: c for cid, c in declarations.items() if is_strict_online_candidate(c)}
    if scope == "all":
        return sorted(executable)

    children: dict[str, set[str]] = {cid: set() for cid in executable}
    by_family: dict[str, list[str]] = {}
    for cid, cand in executable.items():
        if getattr(cand, "parent", None) in children:
            children[cand.parent].add(cid)
        by_family.setdefault(str(getattr(cand, "technique", "unknown")), []).append(cid)

    def _rank(cid: str) -> tuple[int, int, int, str]:
        passed = sum(
            o.get("status") == "PASS"
            for t in (qualifications or {}).get(cid, {}).get("tiers", {}).values()
            for o in t.get("tasks", {}).values()
        )
        return (passed, int(not children[cid]), len(getattr(executable[cid], "changed_factors", []) or []), cid)

    frontier = {max(members, key=_rank) for members in by_family.values()}
    if scope == "frontier":
        return sorted(frontier)
    if scope == "core":
        return sorted(frontier | {cid for cid in CANONICAL_ONLINE_PARENTS if cid in executable})
    raise ValueError(f"Unsupported scope {scope!r}; choose from all, frontier, core")


def _resolve_reports_artifact(reports_root: Path, rel: Any, *, label: str) -> Path:
    """Validate that an artifact relative path stays strictly inside reports/forge."""
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError(f"Invalid {label} artifact path: {rel!r}")
    rel_path = Path(rel)
    if rel.startswith("/") or rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"Unsafe {label} artifact path: {rel!r}")
    base = reports_root.resolve()
    resolved = (base / rel_path).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"{label} artifact path escapes reports/forge: {rel!r}")
    return resolved


def _receipt_gif_valid(reports_dir: Path, receipt_path: Path) -> bool:
    if not receipt_path.is_file():
        return False
    try:
        arts = json.loads(receipt_path.read_text(encoding="utf-8")).get("artifacts") or {}
    except (OSError, json.JSONDecodeError):
        return False
    gif_rel, gif_sha = arts.get("goal_gif"), arts.get("gif_sha256")
    if not gif_rel or not gif_sha:
        return False
    try:
        gif_path = _resolve_reports_artifact(reports_dir, gif_rel, label="GIF")
    except ValueError:
        return False
    return gif_path.is_file() and hashlib.sha256(gif_path.read_bytes()).hexdigest() == str(gif_sha)


def inspect_receipt_coverage(
    root: Path, *, view_id: str = DEFAULT_VIEW, device: str = "cuda", seed: int = PROTOCOL_SEED,
    scope: str = "all", candidates: list[str] | None = None, tasks: list[str] | None = None,
    through_tier: int | None = None, force: bool = False, require_gif: bool = True, workspace: Any = None,
) -> dict[str, Any]:
    """Inspect receipt freshness for the selected cohort and build pending work items."""
    if seed != PROTOCOL_SEED:
        raise ValueError(f"Protocol requires seed={PROTOCOL_SEED}, got {seed}")
    ws = _load_workspace(Path(root).resolve()) if workspace is None else workspace
    views = ws.load_views()
    if view_id not in views:
        raise KeyError(f"View {view_id!r} not found")
    all_tasks, declarations = ws.load_tasks(), ws.load_candidates()

    assignments = sorted(views[view_id].assignments, key=lambda a: (a.qualification_tier, a.order))
    if through_tier is not None:
        assignments = [a for a in assignments if int(a.qualification_tier) <= int(through_tier)]
    if tasks:
        task_set = set(tasks)
        if unknown := sorted(task_set - set(all_tasks)):
            raise KeyError(f"Unknown task(s): {', '.join(unknown)}")
        assignments = [a for a in assignments if a.task in task_set]
        in_view = {a.task for a in assignments}
        for tid in sorted(task_set - in_view):
            t = all_tasks[tid]
            assignments.append(argparse.Namespace(task=tid, qualification_tier=int(t.host_definition.get("qualification_tier", 1)), importance="stretch"))
    if not assignments:
        raise ValueError("No tasks selected for coverage inspection")
    for a in assignments:
        if int(all_tasks[a.task].batch_size) != PROTOCOL_BATCH_SIZE:
            raise ValueError(f"Task {a.task!r} violates protocol batch_size=1")

    if candidates:
        selected_cids = select_candidates(declarations, scope=scope, explicit=candidates)
        quals = {cid: ws.qualify(cid, view_id, device=device, seed=seed) for cid in selected_cids}
    else:
        executable_ids = sorted(cid for cid, c in declarations.items() if is_strict_online_candidate(c))
        quals = {cid: ws.qualify(cid, view_id, device=device, seed=seed) for cid in executable_ids}
        selected_cids = select_candidates(declarations, scope=scope, qualifications=quals)

    counts = {"fresh": 0, "missing": 0, "stale": 0, "invalid": 0}
    pending: list[WorkItem] = []
    per_candidate: dict[str, dict[str, int]] = {}
    for cid in selected_cids:
        outcomes = {tid: o for t in quals[cid].get("tiers", {}).values() for tid, o in t.get("tasks", {}).items()}
        c_stats = {"fresh": 0, "missing": 0, "stale": 0, "invalid": 0}
        for a in assignments:
            tid, task = a.task, all_tasks[a.task]
            outcome = outcomes.get(tid, {"status": "NOT_RUN", "reason": "no receipt"})
            status, reason = str(outcome.get("status", "NOT_RUN")), str(outcome.get("reason") or "")
            rpath = Path(outcome["receipt"]) if outcome.get("receipt") else (ws.reports_dir / "receipts" / device / cid / f"{tid}.json")
            is_fresh = status in {"PASS", "FAIL"} and (not require_gif or _receipt_gif_valid(ws.reports_dir, rpath))
            if status in {"PASS", "FAIL"} and not is_fresh:
                reason = "missing_or_corrupt_gif"

            if is_fresh and not force:
                counts["fresh"] += 1
                c_stats["fresh"] += 1
                continue
            if force and is_fresh:
                bucket, item_reason = "fresh", "forced"
            elif status in {"INVALID", "INCOMPLETE"}:
                bucket, item_reason = "invalid", f"status:{status.lower()}"
            elif reason == "no receipt" or not rpath.is_file():
                bucket, item_reason = "missing", "missing_receipt"
            else:
                bucket, item_reason = "stale", reason or "stale_receipt"
            counts[bucket] += 1
            c_stats[bucket] += 1
            pending.append(WorkItem(cid, tid, str(task.adapter), int(a.qualification_tier), str(a.importance),
                                    int(task.steps), int(task.batch_size), estimate_task_seconds(task), item_reason))
        per_candidate[cid] = c_stats

    return {
        "view_id": view_id, "device": device, "seed": seed, "batch_size": PROTOCOL_BATCH_SIZE,
        "candidate_count": len(selected_cids), "task_count": len(assignments),
        "total_cells": len(selected_cids) * len(assignments),
        "fresh_count": counts["fresh"], "missing_count": counts["missing"],
        "stale_count": counts["stale"], "invalid_count": counts["invalid"],
        "pending_count": len(pending), "candidates": selected_cids, "tasks": [a.task for a in assignments],
        "per_candidate": per_candidate, "pending_items": pending,
    }


def shard_work_items(items: list[WorkItem], *, workers: int = DEFAULT_WORKERS, gpu: str = DEFAULT_GPU, run_id: str = "plan") -> list[WorkerShard]:
    """Deterministically balance work items across up to `workers` Colab instances (LPT)."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    gpu = normalize_gpu(gpu)
    if not items:
        return []
    n = min(int(workers), len(items))
    buckets: list[list[WorkItem]] = [[] for _ in range(n)]
    loads = [0.0] * n
    for item in sorted(items, key=lambda x: (-x.estimated_seconds, x.candidate_id, x.task_id)):
        slot = min(range(n), key=lambda i: (loads[i], len(buckets[i]), i))
        buckets[slot].append(item)
        loads[slot] += item.estimated_seconds
    suffix = re.sub(r"[^a-zA-Z0-9]+", "", run_id)[-6:] or "plan"
    return [
        WorkerShard(i, f"ps-{gpu.lower()}-w{i}-{suffix}", gpu, f"runs/forge/colab/worker-{i}",
                    (b := sorted(bucket, key=lambda x: (x.candidate_id, x.task_id))),
                    round(sum(x.estimated_seconds for x in b), 2))
        for i, bucket in enumerate(buckets, start=1)
    ]


def _parse_csv_list(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    out: list[str] = []
    for raw in values:
        for item in raw.split(","):
            if (item := item.strip()) and item not in out:
                out.append(item)
    return out or None


def build_plan(
    root: Path, *, mode: str = "refresh", scope: str = "all", candidates: list[str] | None = None,
    tasks: list[str] | None = None, view_id: str = DEFAULT_VIEW, through_tier: int | None = None,
    workers: int = DEFAULT_WORKERS, gpu: str = DEFAULT_GPU, device: str | None = None,
    force: bool = False, run_id: str | None = None, workspace: Any = None,
) -> dict[str, Any]:
    """Build a deterministic sharded plan for refresh, controls, candidates, or tasks."""
    if mode not in {"refresh", "controls", "candidates", "tasks"}:
        raise ValueError(f"Unsupported mode {mode!r}")
    gpu = normalize_gpu(gpu)
    cohort = device or gpu_device_cohort(gpu)
    rid = run_id or f"{mode}-{run_id_stamp()}"
    cand_list, task_list = _parse_csv_list(candidates), _parse_csv_list(tasks)
    if mode == "candidates" and not cand_list:
        raise ValueError("--mode candidates requires --candidates c1,c2,...")
    if mode == "tasks" and not task_list:
        raise ValueError("--mode tasks requires --tasks t1,t2,...")

    root = Path(root).resolve()
    base = {
        "schema_version": 1, "run_id": rid, "mode": mode, "generated_at": utc_stamp(),
        "git_head": _git_head_safe(root), "view_id": view_id, "gpu": gpu, "device": cohort,
        "seed": PROTOCOL_SEED, "batch_size": PROTOCOL_BATCH_SIZE, "workers_requested": workers,
    }
    if mode == "controls":
        ws = _load_workspace(root) if workspace is None else workspace
        all_tasks = ws.load_tasks()
        selected = task_list or sorted(all_tasks)
        if unknown := sorted(set(selected) - set(all_tasks)):
            raise KeyError(f"Unknown task(s): {', '.join(unknown)}")
        for tid in selected:
            if int(all_tasks[tid].batch_size) != PROTOCOL_BATCH_SIZE:
                raise ValueError(f"Task {tid!r} violates batch_size=1")
        suffix = re.sub(r"[^a-zA-Z0-9]+", "", rid)[-6:] or "ctrl"
        items = [WorkItem("__controls__", tid, str(all_tasks[tid].adapter), int(all_tasks[tid].host_definition.get("qualification_tier", 1)),
                          "control", int(all_tasks[tid].steps), PROTOCOL_BATCH_SIZE, 1.5, "controls_validation") for tid in selected]
        shard = WorkerShard(1, f"ps-{gpu.lower()}-w1-{suffix}", gpu, "runs/forge/colab/worker-1", items, round(1.5 * len(items), 2))
        return {**base, "workers_planned": 1, "controls_only": True, "coverage": {"task_count": len(items), "pending_count": len(items)}, "shards": [asdict(shard)]}

    cov = inspect_receipt_coverage(
        root, view_id=view_id, device=cohort, seed=PROTOCOL_SEED, scope=scope,
        candidates=cand_list, tasks=task_list, through_tier=through_tier, force=force, workspace=workspace,
    )
    shards = shard_work_items(cov.pop("pending_items"), workers=workers, gpu=gpu, run_id=rid)
    return {**base, "workers_planned": len(shards), "controls_only": False, "coverage": cov, "shards": [asdict(s) for s in shards]}


def format_plan_table(plan: dict[str, Any]) -> str:
    cov = plan.get("coverage") or {}
    lines = [
        f"Plan {plan['run_id']} | mode={plan['mode']} | gpu={plan['gpu']} ({plan['device']}) "
        f"| seed={plan['seed']} | batch_size={plan['batch_size']} | workers={plan['workers_planned']}/{plan['workers_requested']}"
    ]
    if "total_cells" in cov:
        lines.append(f"Coverage: total={cov['total_cells']} fresh={cov['fresh_count']} missing={cov['missing_count']} stale={cov['stale_count']} invalid={cov['invalid_count']} pending={cov['pending_count']}")
    if not plan["shards"]:
        return "\n".join([*lines, "Nothing to run — all selected receipts & GIFs are fresh."])
    lines += ["", "| Worker | Session | Config Dir | Items | Est (s) | Sample |", "| --- | --- | --- | ---: | ---: | --- |"]
    for s in plan["shards"]:
        sample = ", ".join(f"{it['candidate_id']}:{it['task_id']}" for it in s["items"][:2])
        if len(s["items"]) > 2:
            sample += f" (+{len(s['items']) - 2} more)"
        lines.append(f"| worker-{s['worker_index']} | `{s['worker_name']}` | `{s['config_dir']}` | {len(s['items'])} | {s['estimated_seconds']:.1f} | {sample} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Git branch sync & secret-free remote script builders
# ---------------------------------------------------------------------------


def _git_head_safe(root: Path) -> str:
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=False, capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else "unknown"


def _git_is_pushed(root: Path, sha: str) -> bool:
    p = subprocess.run(["git", "branch", "-r", "--contains", sha], cwd=root, check=False, capture_output=True, text=True)
    return p.returncode == 0 and bool(p.stdout.strip())


def resolve_particlegan_spec(root: Path, explicit_version: str | None = None) -> str:
    """Pin workers to the tested lower bound, allowing explicit historical runs."""
    if explicit_version:
        return f"particlegan=={explicit_version.strip()}"
    pyproject = Path(root) / "pyproject.toml"
    if pyproject.is_file():
        project = tomllib.loads(pyproject.read_text(encoding="utf-8")).get("project", {})
        minimum = tuple(map(int, DEFAULT_PARTICLEGAN_VERSION.split(".")))
        for dep in project.get("dependencies", []):
            match = re.match(r"particlegan\s*(?:==|>=)\s*(\d+\.\d+\.\d+)\s*(?:,|$)", dep, re.I)
            if match and tuple(map(int, match[1].split("."))) >= minimum:
                return f"particlegan=={match[1]}"
    return f"particlegan=={DEFAULT_PARTICLEGAN_VERSION}"


def _is_safe_overlay_path(rel: str) -> bool:
    norm = rel.strip().lstrip("./")
    if not norm or ".." in Path(norm).parts:
        return False
    low = norm.lower()
    if any(bad in Path(low).parts or low.endswith(bad) for bad in FORBIDDEN_OVERLAY_NAMES):
        return False
    return any(norm == p or norm.startswith(p) for p in OVERLAY_ALLOWED_PREFIXES)


def prepare_branch_sync(root: Path, run_dir: Path) -> dict[str, Any]:
    """Prepare minimal git bundle + safe code overlay (strictly excluding secrets)."""
    root = Path(root).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    sha = _git_head_safe(root)
    bundle_path = overlay_path = None
    pushed = sha != "unknown" and _git_is_pushed(root, sha)

    if sha != "unknown" and not pushed:
        base = subprocess.run(["git", "merge-base", "origin/develop", "HEAD"], cwd=root, check=False, capture_output=True, text=True)
        rev = f"{base.stdout.strip()}..HEAD" if base.returncode == 0 and base.stdout.strip() else "HEAD"
        bundle_path = run_dir / "branch.bundle"
        subprocess.run(["git", "bundle", "create", str(bundle_path), rev, "HEAD"], cwd=root, check=True, capture_output=True)

    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, check=False, capture_output=True, text=True)
    dirty = [
        rel for line in (status.stdout.splitlines() if status.returncode == 0 else [])
        if len(line) >= 4 and _is_safe_overlay_path(rel := line[3:].strip().split(" -> ", 1)[-1]) and (root / rel).is_file()
    ]
    if dirty:
        overlay_path = run_dir / "worktree-overlay.tar.gz"
        with tarfile.open(overlay_path, "w:gz") as tf:
            for rel in sorted(set(dirty)):
                tf.add(root / rel, arcname=rel)
    return {"sha": sha, "pushed": pushed, "bundle_path": str(bundle_path) if bundle_path else None,
            "overlay_path": str(overlay_path) if overlay_path else None, "dirty_file_count": len(dirty)}


def build_bootstrap_script(
    *, repo_url: str, git_sha: str, particlegan_spec: str, install_robotics: bool = True,
    has_bundle: bool = False, has_overlay: bool = False,
) -> str:
    """Build deterministic, secret-free Colab VM bootstrap shell script."""
    repo_q, sha_q, pg_q = shlex.quote(repo_url), shlex.quote(git_sha), shlex.quote(particlegan_spec)
    fetch = (
        f"  if [ -f /content/branch.bundle ]; then\n"
        f"    git fetch /content/branch.bundle HEAD:refs/heads/colab-branch || (git fetch --unshallow origin develop && git fetch /content/branch.bundle HEAD:refs/heads/colab-branch)\n"
        f"    git checkout {sha_q}\n  else\n    git fetch --depth 1 origin {sha_q}\n    git checkout {sha_q}\n  fi"
        if has_bundle else f"  git fetch --depth 1 origin {sha_q}\n  git checkout {sha_q}"
    )
    overlay = "\nif [ -f /content/worktree-overlay.tar.gz ]; then tar -xzf /content/worktree-overlay.tar.gz -C /content/ParticleStream; fi" if has_overlay else ""
    rob = '\n$PIP_CMD "gymnasium==1.4.0" "gymnasium-robotics==1.4.2" "mujoco==3.3.7"' if install_robotics else ""
    script = textwrap.dedent(f"""\
        set -euo pipefail
        exec > >(tee -a /content/forge_job.log) 2>&1
        unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_TOKEN GH_TOKEN GITHUB_TOKEN || true
        command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
        rm -rf /content/ParticleStream
        git clone --depth 1 --branch develop {repo_q} /content/ParticleStream
        cd /content/ParticleStream
        if [ "$(git rev-parse HEAD)" != {sha_q} ]; then
        {fetch}
        fi{overlay}
        PIP_CMD=$(command -v uv >/dev/null 2>&1 && echo "uv pip install --system" || echo "python3 -m pip install -q")
        $PIP_CMD {pg_q} "matplotlib>=3.8,<4" "Pillow>=13.0.0,<14"{rob}
        $PIP_CMD --no-build-isolation --no-deps -e /content/ParticleStream
        python3 -c "from importlib.metadata import version; import particlegan, particlegan_forge, particlestream; print('[vm] particlegan=' + version('particlegan'))"
        touch /content/forge_heartbeat
        echo "[vm] Bootstrap complete at $(git rev-parse --short HEAD)"
    """).strip()
    assert_no_secrets(script, context="bootstrap script")
    return script


def build_remote_driver_script(
    *, mode: str, shard_items: list[dict[str, Any]], device: str, view_id: str,
    worker_name: str, tar_remote: str, seed: int = PROTOCOL_SEED, stop_on_invalid: bool = True,
) -> str:
    """Build secret-free Python shard driver enforcing batch_size=1 and seed=0."""
    if seed != PROTOCOL_SEED:
        raise ValueError(f"Protocol requires seed={PROTOCOL_SEED}, got {seed}")
    for item in shard_items:
        if int(item.get("batch_size", PROTOCOL_BATCH_SIZE)) != PROTOCOL_BATCH_SIZE:
            raise ValueError(f"Refusing non-sequential item {item!r}: batch_size must be 1")
    cfg_json = json.dumps({
        "mode": mode, "device": device, "view_id": view_id, "seed": PROTOCOL_SEED, "batch_size": PROTOCOL_BATCH_SIZE,
        "worker_name": worker_name, "tar_remote": tar_remote, "stop_on_invalid": bool(stop_on_invalid),
        "items": [{"candidate_id": it["candidate_id"], "task_id": it["task_id"]} for it in shard_items],
    }, sort_keys=True)
    script = textwrap.dedent(f"""\
        #!/usr/bin/env python3
        import json, sys, tarfile, time
        from pathlib import Path
        ROOT = Path("/content/ParticleStream").resolve()
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from particlegan_forge.tiers import resolve_device
        from particlestream.forge import StreamWorkspace
        from particlestream.refresh import validate_controls
        from particlestream.suite import REGISTRY

        CFG = json.loads({cfg_json!r})
        HB, DONE = Path("/content/forge_heartbeat"), Path("/content/forge_job.done")

        def emit(event, **fields):
            rec = {{"event": event, "worker": CFG["worker_name"], "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}}
            print("COLAB_EVENT " + json.dumps(rec, sort_keys=True), flush=True)
            HB.write_text(str(time.time()), encoding="utf-8")

        def main():
            assert CFG["seed"] == 0 and CFG["batch_size"] == 1
            ws = StreamWorkspace(ROOT, registry=REGISTRY)
            ws.validate()
            tasks, cohort = ws.load_tasks(), resolve_device(CFG["device"])
            files, results, rc = [], [], 0
            if CFG["mode"] == "controls":
                selected = [tasks[it["task_id"]] for it in CFG["items"]]
                assert all(t.batch_size == 1 for t in selected)
                emit("controls_started", task_count=len(selected))
                controls = validate_controls(selected)
                out_p = ROOT / "runs/forge/colab-controls-result.json"
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(controls, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
                files.append(("colab-controls-result.json", out_p))
                emit("controls_completed", task_count=len(controls))
            else:
                for idx, it in enumerate(CFG["items"], start=1):
                    cid, tid = it["candidate_id"], it["task_id"]
                    assert tasks[tid].batch_size == 1
                    emit("task_started", index=idx, total=len(CFG["items"]), candidate_id=cid, task_id=tid)
                    rec = ws.run_task(cid, tid, device=CFG["device"], seed=0)
                    verdict, arts = rec.get("verdict"), (rec.get("artifacts") or {{}})
                    results.append({{"candidate_id": cid, "task_id": tid, "verdict": verdict, "wall_seconds": (rec.get("cost") or {{}}).get("wall_seconds")}})
                    emit("task_completed", index=idx, total=len(CFG["items"]), candidate_id=cid, task_id=tid, verdict=verdict)
                    if verdict in {{"INVALID", "INCOMPLETE"}} and CFG["stop_on_invalid"]:
                        rc = 2
                        break
                    rels = [f"reports/forge/receipts/{{cohort}}/{{cid}}/{{tid}}.json"]
                    if arts.get("goal_gif"): rels.append(f"reports/forge/{{arts['goal_gif']}}")
                    if arts.get("simulator_trace"): rels.append(f"reports/forge/{{arts['simulator_trace']}}")
                    files.extend((rel, ROOT / rel) for rel in rels if (ROOT / rel).is_file())
            mpath = Path("/content/shard_manifest.json")
            mpath.write_text(json.dumps({{"worker": CFG["worker_name"], "mode": CFG["mode"], "device": cohort, "seed": 0, "batch_size": 1, "results": results}}, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
            files.append(("shard_manifest.json", mpath))
            for name, path in (("runs/forge/events.jsonl", ROOT / "runs/forge/events.jsonl"), ("watchdog.log", Path("/content/watchdog.log"))):
                if path.is_file():
                    files.append((name, path))
            with tarfile.open(CFG["tar_remote"], "w:gz") as tf:
                seen = set()
                for arc, src in files:
                    if arc not in seen and src.is_file():
                        tf.add(src, arcname=arc)
                        seen.add(arc)
            DONE.write_text(str(time.time()), encoding="utf-8")
            HB.write_text(str(time.time()), encoding="utf-8")
            emit("shard_packed", files=len(seen), exit_code=rc)
            return rc

        if __name__ == "__main__":
            raise SystemExit(main())
    """).strip()
    assert_no_secrets(script, context="remote driver script")
    return script


# ---------------------------------------------------------------------------
# Fail-closed local receipt, trace & GIF merge
# ---------------------------------------------------------------------------


def _verify_controls_payload(controls: dict[str, Any]) -> None:
    if not isinstance(controls, dict) or not controls:
        raise ValueError("Controls payload must be a non-empty JSON object")
    for tid, outcomes in controls.items():
        if not isinstance(outcomes, dict) or "oracle" not in outcomes or len(outcomes) < 2:
            raise ValueError(f"Controls for {tid!r} missing oracle/destructive outcomes")
        for name, entry in outcomes.items():
            verdict = entry.get("verdict") if isinstance(entry, dict) else None
            expected = "PASS" if name == "oracle" else "FAIL"
            if verdict != expected:
                raise ValueError(f"Controls for {tid!r}:{name} expected {expected}, got {verdict!r}")


def merge_worker_tarball(root: Path, tar_path: Path, *, allow_invalid: bool = False) -> dict[str, Any]:
    """Validate archive path safety + SHA integrity and atomically merge into reports/forge/."""
    root, reports_root = Path(root).resolve(), (Path(root).resolve() / "reports/forge").resolve()
    allowed_prefixes = ("reports/forge/receipts/", "reports/forge/gifs/", "reports/forge/traces/")
    staged: dict[str, bytes] = {}
    controls_result = shard_manifest = None
    events_lines = 0

    with tarfile.open(tar_path) as tf:
        for m in tf.getmembers():
            if m.issym() or m.islnk():
                raise ValueError(f"Unsafe link member in archive: {m.name}")
            if not m.isfile():
                continue
            name = m.name.lstrip("./")
            if name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"Unsafe path in archive: {m.name}")
            fh = tf.extractfile(m)
            if fh is None:
                continue
            payload = fh.read()
            if name == "colab-controls-result.json":
                controls_result = json.loads(payload.decode("utf-8"))
                _verify_controls_payload(controls_result)
            elif name == "shard_manifest.json":
                shard_manifest = json.loads(payload.decode("utf-8"))
            elif name == "runs/forge/events.jsonl":
                events_lines = len(payload.decode("utf-8", errors="replace").splitlines())
            elif name == "watchdog.log":
                continue
            elif any(name.startswith(p) for p in allowed_prefixes):
                if not (root / name).resolve().is_relative_to(reports_root):
                    raise ValueError(f"Archive path escapes reports/forge: {m.name}")
                staged[name] = payload
            else:
                raise ValueError(f"Unexpected archive member: {m.name}")

    receipt_keys = sorted(k for k in staged if k.startswith("reports/forge/receipts/") and k.endswith(".json"))
    for rkey in receipt_keys:
        try:
            rec = json.loads(staged[rkey].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid receipt JSON {rkey}: {exc}") from exc
        if not isinstance(rec, dict) or not all(k in rec for k in ("candidate_id", "task_id", "verdict", "seed", "artifacts", "binding")):
            raise ValueError(f"Receipt {rkey} missing required schema fields")
        parts = Path(rkey).parts
        if len(parts) != 6 or parts[4] != str(rec["candidate_id"]) or Path(parts[5]).stem != str(rec["task_id"]):
            raise ValueError(f"Receipt path {rkey} does not match candidate_id/task_id")
        if int(rec["seed"]) != PROTOCOL_SEED:
            raise ValueError(f"Receipt {rkey} violates protocol seed=0 (got {rec['seed']!r})")
        verdict = str(rec["verdict"])
        if verdict in {"INVALID", "INCOMPLETE"} and not allow_invalid:
            raise ValueError(f"Refusing to merge {verdict} receipt {rkey}")
        arts = rec["artifacts"]
        if not isinstance(arts, dict):
            raise ValueError(f"Receipt {rkey} artifacts must be an object")
        resolved = arts.get("resolved_recipe")
        if isinstance(resolved, dict) and "batch_size" in resolved and int(resolved["batch_size"]) != PROTOCOL_BATCH_SIZE:
            raise ValueError(f"Receipt {rkey} violates batch_size=1")
        online = arts.get("online_execution")
        if isinstance(online, dict) and any(int(online.get(k, 1)) > PROTOCOL_BATCH_SIZE for k in ("max_real_batch", "max_fake_batch")):
            raise ValueError(f"Receipt {rkey} violates sequential batch_size=1")
        if verdict in {"PASS", "FAIL"} and (not arts.get("goal_gif") or not arts.get("gif_sha256")):
            raise ValueError(f"Receipt {rkey} ({verdict}) missing required goal_gif and gif_sha256")
        for rel_k, sha_k, label in (("goal_gif", "gif_sha256", "GIF"), ("simulator_trace", "simulator_trace_sha256", "Trace")):
            rel_val, sha_val = arts.get(rel_k), arts.get(sha_k)
            if bool(rel_val) != bool(sha_val):
                raise ValueError(f"Receipt {rkey} has half-specified {label} artifact ({rel_k}/{sha_k})")
            if rel_val:
                resolved_art = _resolve_reports_artifact(reports_root, rel_val, label=label)
                akey = str(resolved_art.relative_to(root))
                abytes = staged[akey] if akey in staged else (resolved_art.read_bytes() if resolved_art.is_file() else None)
                if abytes is None:
                    raise ValueError(f"Receipt {rkey} missing expected {label} {akey}")
                if hashlib.sha256(abytes).hexdigest() != str(sha_val):
                    raise ValueError(f"{label} SHA-256 mismatch for {akey}")

    gifs, traces, receipts = [], [], []
    for rel in sorted(k for k in staged if k not in receipt_keys):
        atomic_write_bytes(root / rel, staged[rel])
        (gifs if rel.startswith("reports/forge/gifs/") else traces).append(rel)
    for rel in receipt_keys:
        atomic_write_bytes(root / rel, staged[rel])
        receipts.append(rel)
    return {"tarball": str(tar_path), "receipts_imported": receipts, "gifs_imported": gifs, "traces_imported": traces,
            "controls_result": controls_result, "shard_manifest": shard_manifest, "events_lines": events_lines}


# ---------------------------------------------------------------------------
# VM watchdog, isolated worker lifecycle, parallel executor, and reap
# ---------------------------------------------------------------------------

WATCHDOG_ARM_PY = textwrap.dedent("""\
    import os, subprocess, sys, textwrap
    addr = os.environ.get("TBE_RUNTIME_ADDR")
    if not addr: raise RuntimeError("TBE_RUNTIME_ADDR missing in Colab kernel environment")
    max_s, grace_s, stall_s = int(os.environ.get("CF_MAX_SECONDS", "7200")), int(os.environ.get("CF_IDLE_GRACE_SECONDS", "600")), int(os.environ.get("CF_STALL_SECONDS", "1500"))
    code = textwrap.dedent('''
        import os, sys, time, urllib.request
        addr, max_s, grace_s, stall_s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        t0, logf, hb, done, job_log = time.monotonic(), "/content/watchdog.log", "/content/forge_heartbeat", "/content/forge_job.done", "/content/forge_job.log"
        def log(m):
            with open(logf, "a", encoding="utf-8") as fh:
                fh.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {m}\\n")
        def unassign(r):
            log(f"UNASSIGN: {r}")
            try:
                urllib.request.urlopen(urllib.request.Request(f"http://{addr}/unassign", method="POST"), timeout=15).close()
            except Exception as e:
                log(f"unassign error: {e!r}")
            sys.exit(0)
        with open(hb, "w", encoding="utf-8") as fh:
            fh.write(str(time.time()))
        while True:
            time.sleep(15)
            now = time.time()
            if time.monotonic() - t0 > max_s: unassign(f"max wall-clock {max_s}s exceeded")
            if os.path.exists(done) and now - os.path.getmtime(done) > grace_s and (now - os.path.getmtime(hb) if os.path.exists(hb) else grace_s + 1) > grace_s: unassign("idle grace exceeded")
            if os.path.exists(job_log) and now - os.path.getmtime(job_log) > stall_s and (now - os.path.getmtime(hb) if os.path.exists(hb) else stall_s + 1) > stall_s: unassign("log stall exceeded")
    ''').strip()
    with open("/content/watchdog.py", "w", encoding="utf-8") as fh:
        fh.write(code + "\\n")
    subprocess.Popen([sys.executable, "/content/watchdog.py", addr, str(max_s), str(grace_s), str(stall_s)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    print(f"WATCHDOG_OK max={max_s}s grace={grace_s}s stall={stall_s}s")
""").strip()


@dataclass
class ActiveSessionRegistry:
    lock: threading.Lock = field(default_factory=threading.Lock)
    sessions: dict[str, Path] = field(default_factory=dict)

    def register(self, session: str, cfg: Path) -> None:
        with self.lock:
            self.sessions[session] = cfg

    def unregister(self, session: str) -> None:
        with self.lock:
            self.sessions.pop(session, None)

    def stop_all(self) -> None:
        with self.lock:
            items = list(self.sessions.items())
            self.sessions.clear()
        safe_env = sanitize_remote_env()
        for session, cfg in items:
            try:
                run_with_hard_timeout(["colab", "--config", str(cfg), "stop", "-s", session], timeout_seconds=30, env=safe_env)
            except OSError as err:
                print(f"[colab_forge] stop_all failed for {session}: {err}", file=sys.stderr)


_GLOBAL_REGISTRY = ActiveSessionRegistry()
atexit.register(_GLOBAL_REGISTRY.stop_all)


class ColabWorker:
    """One isolated Colab VM worker with per-worker config dir, watchdog, and guaranteed teardown."""

    def __init__(self, *, shard: dict[str, Any], root: Path, run_dir: Path, events_path: Path, repo_url: str,
                 branch_sync: dict[str, Any], particlegan_spec: str, install_robotics: bool = True,
                 boot_timeout: int = 150, max_minutes: int = 120, idle_grace_minutes: int = 10, stall_minutes: int = 25) -> None:
        self.shard = shard
        self.worker_name = str(shard["worker_name"])
        self.gpu = normalize_gpu(str(shard["gpu"]))
        self.root = root
        self.run_dir = run_dir
        self.events_path = events_path
        self.repo_url = repo_url
        self.branch_sync = branch_sync
        self.particlegan_spec = particlegan_spec
        self.install_robotics = install_robotics
        self.boot_timeout = boot_timeout
        self.max_seconds = max_minutes * 60
        self.idle_grace_seconds = idle_grace_minutes * 60
        self.stall_seconds = stall_minutes * 60
        self.config_dir = root / shard["config_dir"]
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = self.config_dir / "sessions.json"
        self.log = run_dir / f"{self.worker_name}.log"
        self.alive = False

    def _colab(self, args: list[str], *, timeout: float, stdin_text: str | None = None, on_line: Any = None, capture: bool = False) -> tuple[int, str]:
        return run_with_hard_timeout(["colab", "--config", str(self.cfg), *args], timeout_seconds=timeout, stdin_text=stdin_text,
                                     env=sanitize_remote_env(), log_file=self.log, on_line=on_line, capture=capture)

    def _wait_ssh_ready(self, attempts: int = 4) -> None:
        for idx in range(1, attempts + 1):
            rc, out = self._colab(["ssh", "-s", self.worker_name, "--", "echo", "COLAB_SSH_READY"], timeout=45, capture=True)
            if rc == 0 and "COLAB_SSH_READY" in out:
                return
            time.sleep(min(10, 3 * idx))
        raise RuntimeError(f"SSH did not become ready on {self.worker_name}")

    def start(self) -> None:
        spec = COLAB_GPU_SPECS[self.gpu]
        cmd = ["new", "-s", self.worker_name] + (["--gpu", spec["colab_flag"]] if spec["colab_flag"] else [])
        append_event(self.events_path, "worker_booting", worker=self.worker_name, gpu=self.gpu, config=str(self.cfg))
        if self._colab(cmd, timeout=self.boot_timeout)[0] != 0:
            raise RuntimeError(f"colab new failed for {self.worker_name} (gpu={self.gpu})")
        self.alive = True
        _GLOBAL_REGISTRY.register(self.worker_name, self.cfg)
        time.sleep(5)
        for _ in range(3):
            if self._colab(["exec", "-s", self.worker_name, "--timeout", "30",
                            "--env", f"CF_MAX_SECONDS={self.max_seconds}",
                            "--env", f"CF_IDLE_GRACE_SECONDS={self.idle_grace_seconds}",
                            "--env", f"CF_STALL_SECONDS={self.stall_seconds}"], timeout=45, stdin_text=WATCHDOG_ARM_PY)[0] == 0:
                break
            time.sleep(5)
        else:
            self.stop()
            raise RuntimeError(f"Failed to arm VM watchdog on {self.worker_name}; terminated for safety")
        self._wait_ssh_ready()
        for key, remote in (("bundle_path", "/content/branch.bundle"), ("overlay_path", "/content/worktree-overlay.tar.gz")):
            if self.branch_sync.get(key) and _run_colab_retry(["colab", "--config", str(self.cfg), "upload", "-s", self.worker_name, self.branch_sync[key], remote],
                                                              timeout_seconds=120, log_file=self.log, capture=False)[0] != 0:
                raise RuntimeError(f"Failed to upload {key} to {self.worker_name}")
        boot = build_bootstrap_script(repo_url=self.repo_url, git_sha=self.branch_sync["sha"], particlegan_spec=self.particlegan_spec,
                                      install_robotics=self.install_robotics, has_bundle=bool(self.branch_sync.get("bundle_path")),
                                      has_overlay=bool(self.branch_sync.get("overlay_path")))
        if self._colab(["ssh", "-s", self.worker_name, "--", "bash", "-lc", boot], timeout=360)[0] != 0:
            raise RuntimeError(f"Bootstrap failed on {self.worker_name}")
        append_event(self.events_path, "worker_ready", worker=self.worker_name, gpu=self.gpu, sha=self.branch_sync["sha"][:12])

    def run_shard(self, *, mode: str, view_id: str, device: str, stop_on_invalid: bool = True) -> dict[str, Any]:
        tar_remote, tar_local = f"/content/out-{self.worker_name}.tar.gz", self.run_dir / f"{self.worker_name}-out.tar.gz"
        driver_local = self.run_dir / f"{self.worker_name}-driver.py"
        driver_local.write_text(build_remote_driver_script(
            mode=mode, shard_items=self.shard["items"], device=device, view_id=view_id,
            worker_name=self.worker_name, tar_remote=tar_remote, seed=PROTOCOL_SEED, stop_on_invalid=stop_on_invalid,
        ) + "\n", encoding="utf-8")
        if _run_colab_retry(["colab", "--config", str(self.cfg), "upload", "-s", self.worker_name, str(driver_local), "/content/run_shard.py"],
                            timeout_seconds=60, log_file=self.log, capture=False)[0] != 0:
            raise RuntimeError(f"Failed to upload driver to {self.worker_name}")

        def _forward(line: str) -> None:
            if line.startswith("COLAB_EVENT "):
                try:
                    ev = json.loads(line[len("COLAB_EVENT "):])
                    append_event(self.events_path, str(ev.pop("event", "remote")), **ev)
                except json.JSONDecodeError:
                    pass

        t0 = time.monotonic()
        timeout = max(600.0, min(float(self.max_seconds), float(self.shard.get("estimated_seconds") or 600.0) * 3.0 + 600.0))
        run_rc, _ = self._colab(["ssh", "-s", self.worker_name, "--", "python3", "/content/run_shard.py"], timeout=timeout, on_line=_forward)
        dl_rc, _ = _run_colab_retry(["colab", "--config", str(self.cfg), "download", "-s", self.worker_name, tar_remote, str(tar_local)],
                                    timeout_seconds=240, log_file=self.log, capture=False)
        return {"worker_name": self.worker_name, "gpu": self.gpu, "item_count": len(self.shard["items"]), "run_rc": run_rc,
                "download_rc": dl_rc, "tarball": str(tar_local) if tar_local.is_file() else None, "elapsed_seconds": round(time.monotonic() - t0, 2)}

    def stop(self) -> None:
        if not self.alive:
            return
        self.alive = False
        _GLOBAL_REGISTRY.unregister(self.worker_name)
        _run_colab_retry(["colab", "--config", str(self.cfg), "stop", "-s", self.worker_name], timeout_seconds=30, log_file=self.log, capture=False)
        append_event(self.events_path, "worker_stopped", worker=self.worker_name)


def execute_plan(
    root: Path, plan: dict[str, Any], *, repo_url: str = DEFAULT_REPO_URL, particlegan_version: str | None = None,
    install_robotics: bool = True, stagger_seconds: float = 10.0, boot_timeout: int = 150, max_minutes: int = 120,
    idle_grace_minutes: int = 10, stall_minutes: int = 25, stop_on_invalid: bool = True, compile_reports: bool = False,
) -> dict[str, Any]:
    """Execute a sharded plan across parallel Colab workers and merge outputs locally."""
    root = Path(root).resolve()
    shards, events_path = plan.get("shards") or [], root / "runs/forge/colab/events.jsonl"
    if not shards:
        return {"status": "already_fresh", "run_id": plan["run_id"], "workers_executed": 0, "results": [], "merged": []}
    run_dir = root / "runs/forge/colab" / plan["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    branch_sync, pg_spec = prepare_branch_sync(root, run_dir), resolve_particlegan_spec(root, explicit_version=particlegan_version)
    append_event(events_path, "plan_started", run_id=plan["run_id"], mode=plan["mode"], workers=len(shards), gpu=plan["gpu"])
    lock, results, merged, errors = threading.Lock(), [], [], []

    def _run_one(slot: int, shard: dict[str, Any]) -> None:
        if slot > 0 and stagger_seconds > 0:
            time.sleep(slot * stagger_seconds)
        worker = ColabWorker(
            shard=shard, root=root, run_dir=run_dir, events_path=events_path, repo_url=repo_url, branch_sync=branch_sync,
            particlegan_spec=pg_spec, install_robotics=install_robotics, boot_timeout=boot_timeout,
            max_minutes=max_minutes, idle_grace_minutes=idle_grace_minutes, stall_minutes=stall_minutes,
        )
        try:
            worker.start()
            res = worker.run_shard(mode=plan["mode"], view_id=plan["view_id"], device=plan["device"], stop_on_invalid=stop_on_invalid)
            with lock:
                results.append(res)
                if res.get("tarball"):
                    ing = merge_worker_tarball(root, Path(res["tarball"]), allow_invalid=not stop_on_invalid)
                    merged.append(ing)
                    append_event(events_path, "worker_ingested", worker=worker.worker_name,
                                 receipts=len(ing["receipts_imported"]), gifs=len(ing["gifs_imported"]), traces=len(ing["traces_imported"]))
        except Exception as err:
            with lock:
                errors.append({"worker": worker.worker_name, "error": str(err)})
            append_event(events_path, "worker_error", worker=worker.worker_name, error=str(err))
        finally:
            worker.stop()

    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        for fut in as_completed([pool.submit(_run_one, idx, s) for idx, s in enumerate(shards)]):
            fut.result()
    if compile_reports and not plan.get("controls_only") and any(m.get("receipts_imported") for m in merged):
        _load_workspace(root).compile_reports(view_id=plan["view_id"], device=plan["device"])
    summary = {
        "schema_version": 1, "run_id": plan["run_id"], "completed_at": utc_stamp(), "mode": plan["mode"], "gpu": plan["gpu"],
        "device": plan["device"], "particlegan_spec": pg_spec, "branch_sync": branch_sync, "results": results, "merged": merged, "errors": errors,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    append_event(events_path, "plan_completed", run_id=plan["run_id"], workers=len(results), errors=len(errors))
    return summary


def parse_colab_sessions_output(output: str) -> list[dict[str, str | None]]:
    rows: list[dict[str, str | None]] = []
    for raw in output.splitlines():
        tok = raw.strip()
        if not tok or tok.startswith("[colab]") or "|" not in tok:
            continue
        head = tok.split("|", 1)[0].strip()
        if head.startswith("[") and "]" in head:
            close = head.index("]")
            raw_name, rest = head[1:close].strip(), head[close + 1 :].strip().split()
            name, ep = (None if not raw_name or raw_name == "?" else raw_name), (rest[0] if rest else None)
            if name or ep:
                rows.append({"name": name, "endpoint": ep})
        elif head:
            rows.append({"name": head.split()[-1], "endpoint": None})
    return rows


def discover_isolated_configs(root: Path, *, max_runs: int = 50) -> tuple[list[dict[str, Any]], int]:
    colab_dir = Path(root).resolve() / "runs/forge/colab"
    if not colab_dir.is_dir():
        return [], 0
    cfgs = sorted(colab_dir.glob("worker-*/sessions.json"))
    def _mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    run_dirs = sorted((d for d in colab_dir.iterdir() if d.is_dir() and not d.name.startswith("worker-")),
                      key=_mtime, reverse=True)[:max(0, max_runs)]
    for run_dir in run_dirs:
        cfgs.extend(sorted(run_dir.glob("*.colab.json")))
    discovered: list[dict[str, Any]] = []
    for cfg in cfgs:
        try:
            doc = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        entries = doc["sessions"] if isinstance(doc.get("sessions"), dict) else doc
        for key, val in entries.items():
            if isinstance(val, dict):
                name = str(val.get("name") or key).strip()
                ep = str(val["endpoint"]).strip() if isinstance(val.get("endpoint"), str) and val["endpoint"].strip() else None
            else:
                name, ep = str(key).strip(), None
            if name:
                discovered.append({"config": cfg, "name": name, "endpoint": ep})
    return discovered, len(cfgs)


def reap_sessions(root: Path, *, dry_run: bool = False, max_runs: int = 50, stop_timeout: float = 30.0) -> dict[str, Any]:
    """List or terminate stray Colab sessions across default and isolated worker configs."""
    sessions_rc, sessions_out = _run_colab_retry(["colab", "sessions"], timeout_seconds=30.0)
    rows = parse_colab_sessions_output(sessions_out) if sessions_rc == 0 else []
    active_eps = {r["endpoint"] for r in rows if r["endpoint"]}
    unknown_eps = {r["endpoint"] for r in rows if r["name"] is None and r["endpoint"]}
    isolated, configs_scanned = discover_isolated_configs(root, max_runs=max_runs)

    targets, seen_default, handled_eps, seen_iso = [], set(), set(), set()
    for row in rows:
        if row["name"] and row["name"] not in seen_default:
            seen_default.add(row["name"])
            targets.append({"session": row["name"], "endpoint": row["endpoint"], "config": None})
            if row["endpoint"]:
                handled_eps.add(row["endpoint"])
    for entry in isolated:
        key = (entry["config"].resolve(), entry["name"])
        if key in seen_iso or (entry["endpoint"] and entry["endpoint"] in handled_eps):
            continue
        if sessions_rc == 0 and (not rows or (active_eps and entry["endpoint"] and entry["endpoint"] not in active_eps)
                                 or (active_eps and entry["endpoint"] is None and not unknown_eps)):
            continue
        seen_iso.add(key)
        targets.append({"session": entry["name"], "endpoint": entry["endpoint"], "config": str(entry["config"])})
        if entry["endpoint"]:
            handled_eps.add(entry["endpoint"])

    stopped, failed = [], []
    if not dry_run:
        for t in targets:
            cmd = ["colab", "stop", "-s", t["session"]] if t["config"] is None else ["colab", "--config", t["config"], "stop", "-s", t["session"]]
            rc, _ = _run_colab_retry(cmd, timeout_seconds=stop_timeout)
            (stopped if rc == 0 else failed).append({**t, "rc": rc})
    return {"sessions_rc": sessions_rc, "dry_run": dry_run, "configs_scanned": configs_scanned, "targets": targets,
            "stopped": stopped, "failed": failed, "unmatched_orphans": sorted(ep for ep in unknown_eps if ep not in handled_eps)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> int:
    colab_info: dict[str, Any] = {}
    if not args.no_colab:
        safe_env = sanitize_remote_env()
        for label, cmd in (("sessions", ["colab", "sessions"]), ("usage", ["colab", "usage"])):
            try:
                rc, out = run_with_hard_timeout(cmd, timeout_seconds=30.0, env=safe_env, capture=True)
                colab_info[label] = {"rc": rc, "output": out.strip()}
            except FileNotFoundError:
                colab_info[label] = {"rc": 127, "output": "colab CLI not installed"}
    cov = inspect_receipt_coverage(args.root, view_id=args.view, device=args.device, seed=PROTOCOL_SEED, scope=args.scope, through_tier=args.through_tier)
    cov.pop("pending_items", None)
    if args.format == "json":
        print(json.dumps({"colab": colab_info, "coverage": cov}, indent=2, sort_keys=True))
    else:
        for label, entry in colab_info.items():
            print(f"=== colab {label} (rc={entry['rc']}) ===\n{entry['output']}\n")
        print(f"=== forge coverage ({cov['view_id']} / {cov['device']} / scope={args.scope}) ===\n"
              f"candidates={cov['candidate_count']} tasks={cov['task_count']} total={cov['total_cells']} "
              f"fresh={cov['fresh_count']} missing={cov['missing_count']} stale={cov['stale_count']} "
              f"invalid={cov['invalid_count']} pending={cov['pending_count']}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    plan = build_plan(args.root, mode=args.mode, scope=args.scope, candidates=args.candidates, tasks=args.tasks,
                      view_id=args.view, through_tier=args.through_tier, workers=args.workers, gpu=args.gpu, device=args.device, force=args.force)
    print(format_plan_table(plan) if args.format == "table" else json.dumps(plan, indent=2, sort_keys=True))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    plan = build_plan(args.root, mode=args.mode, scope=args.scope, candidates=args.candidates, tasks=args.tasks,
                      view_id=args.view, through_tier=args.through_tier, workers=args.workers, gpu=args.gpu, device=args.device, force=args.force)
    if args.dry_run:
        print(format_plan_table(plan) if args.format == "table" else json.dumps(plan, indent=2, sort_keys=True))
        return 0
    summary = execute_plan(
        args.root, plan, repo_url=args.repo_url, particlegan_version=args.particlegan_version, install_robotics=not args.no_robotics,
        stagger_seconds=args.stagger_seconds, boot_timeout=args.boot_timeout, max_minutes=args.max_minutes,
        idle_grace_minutes=args.idle_grace_minutes, stall_minutes=args.stall_minutes,
        stop_on_invalid=not args.continue_on_invalid, compile_reports=args.compile,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not summary.get("errors") and all(r.get("run_rc") == 0 for r in summary.get("results", [])) else 1


def cmd_reap(args: argparse.Namespace) -> int:
    summary = reap_sessions(args.root, dry_run=args.dry_run, max_runs=args.max_runs, stop_timeout=args.stop_timeout)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["sessions_rc"] == 0 and not summary["failed"] else 1


def _add_plan_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--mode", choices=("refresh", "controls", "candidates", "tasks"), default="refresh")
    sp.add_argument("--scope", choices=("all", "frontier", "core"), default="all")
    sp.add_argument("--candidates", action="append", default=None)
    sp.add_argument("--tasks", action="append", default=None)
    sp.add_argument("--view", default=DEFAULT_VIEW)
    sp.add_argument("--through-tier", type=int, default=None)
    sp.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    sp.add_argument("--gpu", default=DEFAULT_GPU)
    sp.add_argument("--device", choices=("cuda", "cpu"), default=None)
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--format", choices=("json", "table"), default="json")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=REPO_ROOT)
    sub = p.add_subparsers(dest="command", required=True)
    st = sub.add_parser("status", help="Inspect Colab balance, active sessions, and forge receipt coverage")
    st.add_argument("--view", default=DEFAULT_VIEW)
    st.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    st.add_argument("--scope", choices=("all", "frontier", "core"), default="all")
    st.add_argument("--through-tier", type=int, default=None)
    st.add_argument("--no-colab", action="store_true")
    st.add_argument("--format", choices=("table", "json"), default="table")
    _add_plan_args(sub.add_parser("plan", help="Compute deterministic sharded work plan across Colab workers"))
    rn = sub.add_parser("run", help="Execute sharded work plan across up to 2 Colab GPU workers")
    _add_plan_args(rn)
    rn.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    rn.add_argument("--particlegan-version", default=None)
    rn.add_argument("--no-robotics", action="store_true")
    rn.add_argument("--stagger-seconds", type=float, default=10.0)
    rn.add_argument("--boot-timeout", type=int, default=150)
    rn.add_argument("--max-minutes", type=int, default=120)
    rn.add_argument("--idle-grace-minutes", type=int, default=10)
    rn.add_argument("--stall-minutes", type=int, default=25)
    rn.add_argument("--continue-on-invalid", action="store_true")
    rn.add_argument("--compile", action="store_true")
    rp = sub.add_parser("reap", help="List or terminate stray Colab sessions")
    rp.add_argument("--dry-run", action="store_true")
    rp.add_argument("--max-runs", type=int, default=50)
    rp.add_argument("--stop-timeout", type=float, default=30.0)
    return p


def main(argv: list[str] | None = None) -> int:
    def _on_signal(signum: int, _frame: Any) -> None:
        print(f"\n[colab_forge] Signal {signum}; releasing active Colab VMs...", file=sys.stderr, flush=True)
        _GLOBAL_REGISTRY.stop_all()
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    args = build_parser().parse_args(argv)
    return {"status": cmd_status, "plan": cmd_plan, "run": cmd_run, "reap": cmd_reap}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
