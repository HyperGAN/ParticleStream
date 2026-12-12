"""Frozen study cards and readouts for ParticleStream discovery loops.

Every study declares one bounded scientific question under ParticleStream's
non-negotiable protocol invariants (``batch_size=1``, ``seed=0``,
``replay_policy="none"``) before execution, and freezes its readout without
overwriting the original hypothesis, prediction, falsifier, or competing
explanation.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

STUDY_SCHEMA = "particlestream_study_v1"
STUDIES_RELDIR = Path("configs/forge/studies")

VALID_LOOP_TYPES = frozenset({"experiment", "capability", "theory", "hill_climb"})
VALID_STUDY_STATUSES = frozenset({
    "planned",
    "running",
    "supported",
    "falsified",
    "inconclusive",
    "abandoned",
})
TERMINAL_READOUT_STATUSES = frozenset({"supported", "falsified", "inconclusive", "abandoned"})

REQUIRED_STUDY_FIELDS = (
    "id",
    "title",
    "loop_type",
    "candidate",
    "control",
    "target_capabilities",
    "target_theories",
    "target_tasks",
    "hypothesis",
    "prediction",
    "falsifier",
    "competing_explanation",
)

_STUDY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _validate_study_id(study_id: Any) -> str:
    if not isinstance(study_id, str) or not _STUDY_ID_RE.fullmatch(study_id):
        raise ValueError(
            f"invalid study id {study_id!r}: must match ^[a-z0-9][a-z0-9_-]*$ (no path separators)"
        )
    return study_id


def _validate_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"study field {label!r} must be a non-empty string")
    return value.strip()


def _validate_str_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"study field {label!r} must be a list of strings")
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"study field {label!r} entries must be non-empty strings")
        clean = item.strip()
        if clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _validate_protocol(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("study protocol must be an object")
    batch_size = raw.get("batch_size", 1)
    seed = raw.get("seed", 0)
    replay_policy = raw.get("replay_policy", "none")
    if type(batch_size) is not int or batch_size != 1:
        raise ValueError(f"ParticleStream protocol invariant violated: batch_size must be 1 (got {batch_size!r})")
    if type(seed) is not int or seed != 0:
        raise ValueError(f"ParticleStream protocol invariant violated: seed must be 0 (got {seed!r})")
    if replay_policy != "none":
        raise ValueError(
            f"ParticleStream protocol invariant violated: replay_policy must be 'none' (got {replay_policy!r})"
        )
    return {"batch_size": 1, "seed": 0, "replay_policy": "none"}


def validate_study_dict(doc: dict[str, Any]) -> dict[str, Any]:
    """Validate a study card dictionary against ``STUDY_SCHEMA`` and protocol invariants."""
    if not isinstance(doc, dict):
        raise ValueError("study card must be a JSON object")
    if doc.get("schema") != STUDY_SCHEMA:
        raise ValueError(f"expected study schema {STUDY_SCHEMA!r}, got {doc.get('schema')!r}")
    _validate_study_id(doc.get("id"))
    for text_field in (
        "title",
        "candidate",
        "control",
        "hypothesis",
        "prediction",
        "falsifier",
        "competing_explanation",
    ):
        _validate_nonempty_str(doc.get(text_field), text_field)

    loop_type = doc.get("loop_type")
    if loop_type not in VALID_LOOP_TYPES:
        raise ValueError(f"invalid loop_type {loop_type!r}: must be one of {sorted(VALID_LOOP_TYPES)}")

    status = doc.get("status")
    if status not in VALID_STUDY_STATUSES:
        raise ValueError(f"invalid status {status!r}: must be one of {sorted(VALID_STUDY_STATUSES)}")

    t_caps = _validate_str_list(doc.get("target_capabilities"), "target_capabilities")
    t_theories = _validate_str_list(doc.get("target_theories"), "target_theories")
    t_tasks = _validate_str_list(doc.get("target_tasks"), "target_tasks")
    if not (t_caps or t_theories or t_tasks):
        raise ValueError("study must target at least one capability, theory, or task")

    _validate_protocol(doc.get("protocol"))

    readout = doc.get("readout")
    if readout is not None:
        if not isinstance(readout, dict):
            raise ValueError("study readout must be null or an object")
        for rfield in ("conclusion", "comparison", "next_action"):
            _validate_nonempty_str(readout.get(rfield), f"readout.{rfield}")
        if "receipt_refs" in readout:
            _validate_str_list(readout["receipt_refs"], "readout.receipt_refs")
    return doc


def list_studies(root: Path | str) -> list[dict[str, Any]]:
    """Return all validated study cards under ``configs/forge/studies/`` sorted by id."""
    root = Path(root).resolve()
    studies_dir = root / STUDIES_RELDIR
    if not studies_dir.is_dir():
        return []
    studies: list[dict[str, Any]] = []
    for path in sorted(studies_dir.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        validate_study_dict(doc)
        if doc["id"] != path.stem:
            raise ValueError(f"{path}: study id {doc['id']!r} must match filename {path.stem!r}")
        studies.append(doc)
    return studies


def load_study(root: Path | str, study_id: str) -> dict[str, Any]:
    """Load and validate a single study card by ``study_id``."""
    clean_id = _validate_study_id(study_id)
    path = Path(root).resolve() / STUDIES_RELDIR / f"{clean_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"study not found: {clean_id!r} ({path})")
    doc = json.loads(path.read_text(encoding="utf-8"))
    validate_study_dict(doc)
    if doc["id"] != clean_id:
        raise ValueError(f"{path}: study id {doc['id']!r} does not match {clean_id!r}")
    return doc


def create_study(root: Path | str, **fields: Any) -> Path:
    """Create and persist a validated study card under ``configs/forge/studies/<id>.json``.

    Required fields: ``id``, ``title``, ``loop_type``, ``candidate``, ``control``,
    ``target_capabilities``, ``target_theories``, ``target_tasks``, ``hypothesis``,
    ``prediction``, ``falsifier``, ``competing_explanation``.

    Enforces protocol invariants ``batch_size=1``, ``seed=0``, ``replay_policy="none"``.
    """
    root = Path(root).resolve()
    overwrite = bool(fields.pop("overwrite", False))

    missing = [name for name in REQUIRED_STUDY_FIELDS if name not in fields]
    if missing:
        raise ValueError(f"missing required study field(s): {missing}")

    # Allow protocol overrides to be explicitly checked & rejected if non-compliant
    proto_raw: dict[str, Any] = dict(fields.pop("protocol", None) or {})
    if "batch_size" in fields:
        proto_raw["batch_size"] = fields.pop("batch_size")
    if "seed" in fields:
        proto_raw["seed"] = fields.pop("seed")
    if "replay_policy" in fields:
        proto_raw["replay_policy"] = fields.pop("replay_policy")
    protocol = _validate_protocol(proto_raw)

    study_id = _validate_study_id(fields["id"])
    status = fields.get("status", "planned")
    if status not in VALID_STUDY_STATUSES:
        raise ValueError(f"invalid status {status!r}: must be one of {sorted(VALID_STUDY_STATUSES)}")

    doc: dict[str, Any] = {
        "schema": STUDY_SCHEMA,
        "schema_version": 1,
        "id": study_id,
        "title": _validate_nonempty_str(fields["title"], "title"),
        "loop_type": fields["loop_type"],
        "status": status,
        "created_at": str(fields.get("created_at") or _utc_now()),
        "protocol": protocol,
        "candidate": _validate_nonempty_str(fields["candidate"], "candidate"),
        "control": _validate_nonempty_str(fields["control"], "control"),
        "target_capabilities": _validate_str_list(fields["target_capabilities"], "target_capabilities"),
        "target_theories": _validate_str_list(fields["target_theories"], "target_theories"),
        "target_tasks": _validate_str_list(fields["target_tasks"], "target_tasks"),
        "hypothesis": _validate_nonempty_str(fields["hypothesis"], "hypothesis"),
        "prediction": _validate_nonempty_str(fields["prediction"], "prediction"),
        "falsifier": _validate_nonempty_str(fields["falsifier"], "falsifier"),
        "competing_explanation": _validate_nonempty_str(
            fields["competing_explanation"], "competing_explanation"
        ),
        "receipt_refs": _validate_str_list(fields.get("receipt_refs", []), "receipt_refs"),
        "readout": fields.get("readout", None),
    }

    if "notes" in fields and fields["notes"] is not None:
        doc["notes"] = _validate_nonempty_str(fields["notes"], "notes")

    validate_study_dict(doc)

    path = root / STUDIES_RELDIR / f"{study_id}.json"
    if path.exists() and not overwrite:
        raise FileExistsError(f"study {study_id!r} already exists at {path}; pass overwrite=True to replace")
    _atomic_json(path, doc)
    return path


def record_readout(
    root: Path | str,
    study_id: str,
    *,
    conclusion: str,
    comparison: str,
    next_action: str,
    status: str,
    receipt_refs: list[str] | None = None,
) -> dict[str, Any]:
    """Attach a frozen conclusion/comparison/next_action readout to an existing study."""
    if status not in TERMINAL_READOUT_STATUSES:
        raise ValueError(
            f"readout status {status!r} must be one of {sorted(TERMINAL_READOUT_STATUSES)}"
        )
    doc = load_study(root, study_id)
    refs = _validate_str_list(list(receipt_refs or []), "receipt_refs")
    merged_refs = list(doc.get("receipt_refs") or [])
    for ref in refs:
        if ref not in merged_refs:
            merged_refs.append(ref)

    doc["status"] = status
    doc["receipt_refs"] = merged_refs
    doc["readout"] = {
        "recorded_at": _utc_now(),
        "conclusion": _validate_nonempty_str(conclusion, "conclusion"),
        "comparison": _validate_nonempty_str(comparison, "comparison"),
        "next_action": _validate_nonempty_str(next_action, "next_action"),
        "receipt_refs": refs,
    }
    validate_study_dict(doc)
    path = Path(root).resolve() / STUDIES_RELDIR / f"{doc['id']}.json"
    _atomic_json(path, doc)
    return doc
