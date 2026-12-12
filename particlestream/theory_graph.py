"""Clean unidirectional Theory <-> Capability <-> Experiment graph for ParticleStream.

Architecture (strict RBAC-style disintermediation, zero sidecars, zero legacy aliases):

    Principles / Theories (configs/forge/theory.json -> docs/theory.md)
            │
            ▼   (unidirectional forward refs only)
    Problem-Side Capabilities (configs/forge/capabilities.json)
            ▲
            │   (inline capabilities + isolation_metrics on configs/forge/tasks/*.json)
    Experiments / Tasks (configs/forge/tasks/*.json)

Design invariants:
- Pure Python stdlib (zero torch / ML imports) so auditing, reporting, and HF
  publishing stay fast and decoupled from scientific execution digests.
- Capabilities describe strictly problem-side observable demands (what a learner
  must do), never concrete recipes, optimizers, priors, losses, or replay hacks.
- ``docs/theory.md`` is pure implementation-independent theory (zero candidate,
  recipe, or algorithm-family bleed); empirical results live separately in
  ``docs/theory-learnings.md``.
- Tasks bind ONLY to capabilities (``isolates`` vs ``exercises``, disjoint) plus
  gate witnesses (``isolation_metrics`` verified against declared task bounds).
  Tasks NEVER carry direct ``theory`` or ``laws`` tags, and there are NO separate
  ``task-documentation`` sidecars.
- ``Task <-> Theory`` edges and all five research-gap lists are deduced
  automatically from shared capabilities.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

CAPABILITIES_SCHEMA = "particlestream_capabilities_v1"
THEORY_SCHEMA = "particlestream_theory_v1"

CAPABILITIES_RELPATH = Path("configs/forge/capabilities.json")
THEORY_RELPATH = Path("configs/forge/theory.json")
TASKS_RELDIR = Path("configs/forge/tasks")
IDEAS_RELDIR = Path("configs/forge/ideas")
LEGACY_SIDECAR_RELDIR = Path("configs/forge/task-documentation")
THEORY_DOC_RELPATH = Path("docs/theory.md")
LEARNINGS_DOC_RELPATH = Path("docs/theory-learnings.md")

VALID_DOMAIN_SCOPES = frozenset({
    "online_distribution",
    "causal_memory",
    "stochastic_rollout",
    "compositional_generalization",
    "physical_dynamics",
})

VALID_THEORY_STATUSES = frozenset({
    "proposed",
    "provisional",
    "active",
    "contested",
    "falsified",
    "superseded",
})

_SNAKE_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_SLUG_ID_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_ANCHOR_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

# Concrete algorithm, optimizer, recipe, loss, and prior-mechanism terms that
# must NEVER appear in problem-side capability IDs, titles, or descriptions.
FORBIDDEN_MECHANISM_TOKENS = frozenset({
    "adam",
    "adamw",
    "axiom",
    "bcap",
    "bce",
    "bispf",
    "coulomb",
    "cyclegan",
    "ddgan",
    "dirichlet",
    "dualnorm",
    "dv12",
    "e22",
    "ema",
    "empf",
    "extragradient",
    "fwad",
    "gail",
    "hinge",
    "k3p",
    "ka2",
    "krr",
    "laguerre",
    "matern",
    "mgda",
    "muon",
    "ogda",
    "pcgrad",
    "r1r2",
    "rehearsal",
    "replay",
    "residual",
    "rhbi",
    "rls",
    "rmsprop",
    "sbnp",
    "shampoo",
    "sigreg",
    "sinkhorn",
    "sobolev",
    "subspace",
    "transport",
    "ucd",
    "unified",
    "vicreg",
})

FORBIDDEN_MECHANISM_PHRASES = (
    "autograd_grad",
    "born_infeld",
    "burg_log_det",
    "fast_weight",
    "feature_prior",
    "gram_schmidt",
    "me_adam",
    "newton_schulz",
    "polar_express",
    "prototype_atlas",
    "r1_penalty",
    "r2_penalty",
    "residual_prior",
    "schedule_free",
    "sherman_morrison",
    "spike_slab",
    "subspace_prior",
    "wavepacket",
    "wfr_core",
)

# Concrete candidate/recipe/algorithm identifiers forbidden inside pure
# implementation-independent docs/theory.md.
THEORY_DOC_FORBIDDEN_TOKENS = frozenset({
    "adam",
    "adamw",
    "axiom",
    "bcap",
    "bispf",
    "dualnorm",
    "empf",
    "fastweight",
    "featureprior",
    "gail",
    "k3p",
    "ka2",
    "krr",
    "laguerre",
    "matern",
    "muon",
    "residualprior",
    "rhbi",
    "rls",
    "rmsprop",
    "sbnp",
    "shampoo",
    "sinkhorn",
    "sobolev",
    "subspaceprior",
    "unified",
    "wfr_core",
})

THEORY_DOC_FORBIDDEN_PHRASES = (
    "fast_weight",
    "feature_prior",
    "gram_schmidt",
    "newton_schulz",
    "polar_express",
    "residual_prior",
    "schedule_free",
    "sherman_morrison",
    "spike_slab",
    "subspace_prior",
)

_CANDIDATE_ID_RE = re.compile(r"\b(?:online|stream)-[a-z0-9]+(?:-[a-z0-9]+)+\b")
_FORBIDDEN_TASK_DIRECT_FIELDS = frozenset({"theory", "theories", "law", "laws", "sub_laws"})
_FORBIDDEN_CAPABILITY_BACKREFS = frozenset({"theory", "theories", "theory_anchors", "laws", "sub_laws"})
_FORBIDDEN_THEORY_LEGACY_KEYS = frozenset({"laws", "sub_laws", "legacy_aliases", "theory_domains"})

_UNMEASURED_STATUSES = frozenset({"NOT_RUN", "UNKNOWN", ""})
_BLOCKED_STATUSES = frozenset({"BLOCKED", "INVALID", "INCOMPLETE", "ERROR", "TIMEOUT", "READ_ONLY"})


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize_tokens(text: str) -> tuple[str, set[str]]:
    normalized = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    tokens = {tok for tok in normalized.split("_") if tok}
    return normalized, tokens


def check_mechanism_bleed(capability: dict[str, Any] | str) -> list[str]:
    """Return sorted forbidden solution-mechanism terms found in a capability.

    Checks ``id``, ``title``, and ``description`` when passed a capability dict,
    or checks raw text directly when passed a string. Empty list means clean.
    """
    if isinstance(capability, str):
        texts = [capability]
    elif isinstance(capability, dict):
        texts = [
            str(capability.get(field) or "")
            for field in ("id", "title", "description")
        ]
    else:
        raise TypeError("capability must be a dict or str")

    hits: set[str] = set()
    for text in texts:
        if not text:
            continue
        normalized, tokens = _normalize_tokens(text)
        hits.update(tokens & FORBIDDEN_MECHANISM_TOKENS)
        padded = f"_{normalized}_"
        for phrase in FORBIDDEN_MECHANISM_PHRASES:
            if f"_{phrase}_" in padded:
                hits.add(phrase)
    return sorted(hits)


def check_theory_doc_bleed(markdown_text: str) -> list[str]:
    """Check pure ``docs/theory.md`` for recipe, candidate, or algorithm bleed."""
    stripped = re.sub(r"```.*?```", "", markdown_text, flags=re.S)
    hits: set[str] = set()
    for match in _CANDIDATE_ID_RE.findall(stripped.lower()):
        hits.add(match)
    normalized, tokens = _normalize_tokens(stripped)
    hits.update(tokens & THEORY_DOC_FORBIDDEN_TOKENS)
    padded = f"_{normalized}_"
    for phrase in THEORY_DOC_FORBIDDEN_PHRASES:
        if f"_{phrase}_" in padded:
            hits.add(phrase)
    return sorted(hits)


def markdown_heading_slugs(markdown_text: str) -> set[str]:
    """Extract GitHub-style Markdown heading slugs (stripping fenced code blocks)."""
    stripped = re.sub(r"```.*?```", "", markdown_text, flags=re.S)
    seen: dict[str, int] = {}
    slugs: set[str] = set()
    for heading in re.findall(r"^#{1,6}\s+(.*)$", stripped, flags=re.M):
        clean = heading.strip()
        # Strip inline markdown links [label](url) -> label and backticks.
        clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
        clean = clean.replace("`", "")
        slug = re.sub(r"[^\w\s-]", "", clean.lower()).strip()
        slug = re.sub(r"\s+", "-", slug)
        if not slug:
            continue
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        slugs.add(f"{slug}-{count}" if count else slug)
    return slugs


def load_capabilities(root: Path | str) -> dict[str, Any]:
    """Load ``configs/forge/capabilities.json`` and verify its top-level schema."""
    root = Path(root).resolve()
    path = root / CAPABILITIES_RELPATH
    if not path.is_file():
        raise FileNotFoundError(f"missing capabilities registry: {path}")
    doc = _read_json(path)
    if not isinstance(doc, dict):
        raise ValueError(f"{CAPABILITIES_RELPATH}: root must be a JSON object")
    if doc.get("schema") != CAPABILITIES_SCHEMA:
        raise ValueError(
            f"{CAPABILITIES_RELPATH}: expected schema {CAPABILITIES_SCHEMA!r}, "
            f"got {doc.get('schema')!r}"
        )
    if not isinstance(doc.get("capabilities"), list):
        raise ValueError(f"{CAPABILITIES_RELPATH}: 'capabilities' must be a list")
    return doc


def load_theory(root: Path | str) -> dict[str, Any]:
    """Load ``configs/forge/theory.json`` and verify its flat schema."""
    root = Path(root).resolve()
    path = root / THEORY_RELPATH
    if not path.is_file():
        raise FileNotFoundError(f"missing theory registry: {path}")
    doc = _read_json(path)
    if not isinstance(doc, dict):
        raise ValueError(f"{THEORY_RELPATH}: root must be a JSON object")
    if doc.get("schema") != THEORY_SCHEMA:
        raise ValueError(
            f"{THEORY_RELPATH}: expected schema {THEORY_SCHEMA!r}, "
            f"got {doc.get('schema')!r}"
        )
    if not isinstance(doc.get("principles"), list):
        raise ValueError(f"{THEORY_RELPATH}: 'principles' must be a list")
    if not isinstance(doc.get("theories"), list):
        raise ValueError(f"{THEORY_RELPATH}: 'theories' must be a list")
    return doc


def _extract_task_bounds(task_obj: Any) -> list[str]:
    """Extract declared gate metric names from a raw task JSON dict or TaskSpec."""
    if isinstance(task_obj, dict):
        eval_block = task_obj.get("evaluation") or {}
        if isinstance(eval_block, dict):
            thresholds = eval_block.get("thresholds") or []
            metrics: list[str] = []
            for entry in thresholds:
                if isinstance(entry, (list, tuple)) and entry:
                    metrics.append(str(entry[0]))
                elif isinstance(entry, dict) and entry.get("metric"):
                    metrics.append(str(entry["metric"]))
            if metrics:
                return metrics
        raw_bounds = task_obj.get("bounds") or task_obj.get("thresholds") or []
        out: list[str] = []
        for entry in raw_bounds:
            if isinstance(entry, str):
                out.append(entry)
            elif isinstance(entry, (list, tuple)) and entry:
                out.append(str(entry[0]))
            elif hasattr(entry, "metric"):
                out.append(str(entry.metric))
        return out
    if hasattr(task_obj, "thresholds"):
        return [str(b.metric) for b in getattr(task_obj, "thresholds") or ()]
    return []


def load_task_capability_bindings(
    root: Path | str,
    *,
    tasks: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read inline capability bindings & gate witnesses from task declarations.

    Reads ``configs/forge/tasks/*.json`` when ``tasks`` is ``None``, or inspects
    the provided ``tasks`` mapping (falling back to disk JSON for inline
    metadata if ``TaskSpec`` instances are passed). Never reads separate
    task-documentation sidecars.
    """
    root = Path(root).resolve()
    tasks_dir = root / TASKS_RELDIR
    raw_by_id: dict[str, dict[str, Any]] = {}

    if tasks is None:
        if tasks_dir.is_dir():
            for path in sorted(tasks_dir.glob("*.json")):
                raw = _read_json(path)
                if isinstance(raw, dict):
                    tid = str(raw.get("id") or path.stem)
                    raw_by_id[tid] = raw
    else:
        for tid, obj in sorted(tasks.items()):
            if isinstance(obj, dict):
                raw_by_id[tid] = obj
            else:
                disk_path = tasks_dir / f"{tid}.json"
                merged: dict[str, Any] = _read_json(disk_path) if disk_path.is_file() else {}
                if not merged.get("evaluation") and hasattr(obj, "thresholds"):
                    merged = {
                        **merged,
                        "id": getattr(obj, "id", tid),
                        "thresholds": list(getattr(obj, "thresholds", ())),
                    }
                raw_by_id[tid] = merged

    bindings: dict[str, dict[str, Any]] = {}
    for tid, raw in sorted(raw_by_id.items()):
        cap_block = raw.get("capabilities")
        isolates: list[str] = []
        exercises: list[str] = []
        has_capabilities = isinstance(cap_block, dict)
        if has_capabilities:
            raw_iso = cap_block.get("isolates", [])
            raw_exe = cap_block.get("exercises", [])
            isolates = list(raw_iso) if isinstance(raw_iso, list) else []
            exercises = list(raw_exe) if isinstance(raw_exe, list) else []

        raw_metrics = raw.get("isolation_metrics")
        isolation_metrics: dict[str, list[str]] = {}
        if isinstance(raw_metrics, dict):
            for cid, metric_names in raw_metrics.items():
                isolation_metrics[str(cid)] = (
                    list(metric_names) if isinstance(metric_names, list) else []
                )

        forbidden_direct = sorted(set(raw.keys()) & _FORBIDDEN_TASK_DIRECT_FIELDS)
        exec_block = raw.get("execution") if isinstance(raw.get("execution"), dict) else {}
        host_def = exec_block.get("host_definition") if isinstance(exec_block.get("host_definition"), dict) else {}
        forbidden_direct = sorted(set(forbidden_direct) | (set(host_def.keys()) & _FORBIDDEN_TASK_DIRECT_FIELDS))

        bindings[tid] = {
            "task_id": tid,
            "has_capabilities": has_capabilities,
            "raw_capabilities": cap_block,
            "isolates": isolates,
            "exercises": exercises,
            "isolation_metrics": isolation_metrics,
            "raw_isolation_metrics": raw_metrics,
            "declared_bounds": _extract_task_bounds(raw),
            "forbidden_direct_fields": forbidden_direct,
        }
    return bindings


def _add_error(errors: list[dict[str, str]], code: str, target: str, message: str) -> None:
    errors.append({"code": code, "target": target, "message": message})


def _load_receipt_verdicts_by_task(receipts: list[dict[str, Any]] | None) -> dict[str, list[str]]:
    by_task: dict[str, list[str]] = defaultdict(list)
    if not receipts:
        return by_task
    for rec in receipts:
        if not isinstance(rec, dict):
            continue
        tid = rec.get("task_id") or rec.get("task")
        verdict = rec.get("verdict") or rec.get("status")
        if isinstance(tid, str) and tid and isinstance(verdict, str) and verdict:
            by_task[tid].append(verdict.strip().upper())
    return by_task


def audit_theory_graph(
    root: Path | str,
    *,
    tasks: dict[str, Any] | None = None,
    receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate and deduce the entire Theory <-> Capability <-> Experiment graph.

    Returns a JSON-safe audit dict containing structural ``errors``, deduced
    ``Task <-> Theory`` mappings, and all five research-gap lists.
    """
    root = Path(root).resolve()
    errors: list[dict[str, str]] = []

    # Reject legacy task-documentation sidecar directory if present.
    sidecar_dir = root / LEGACY_SIDECAR_RELDIR
    if sidecar_dir.is_dir() and any(sidecar_dir.glob("*.json")):
        _add_error(
            errors,
            "legacy_sidecars_forbidden",
            str(LEGACY_SIDECAR_RELDIR),
            "Task capability bindings must live inline on configs/forge/tasks/*.json, "
            "not in separate task-documentation sidecars.",
        )

    # 1. Load & validate capabilities.json
    cap_entries: list[dict[str, Any]] = []
    cap_ids: list[str] = []
    cap_id_set: set[str] = set()
    try:
        cap_doc = load_capabilities(root)
        cap_entries = list(cap_doc.get("capabilities") or ())
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        _add_error(errors, "capabilities_load_error", str(CAPABILITIES_RELPATH), str(exc))

    required_cap_fields = {
        "id",
        "title",
        "description",
        "domain_scope",
        "primary_observables",
        "bypass_risks",
    }
    for idx, entry in enumerate(cap_entries):
        if not isinstance(entry, dict):
            _add_error(errors, "invalid_capability_entry", f"capabilities[{idx}]", "Capability entry must be an object.")
            continue
        cid = str(entry.get("id") or f"capabilities[{idx}]")
        backrefs = sorted(set(entry.keys()) & _FORBIDDEN_CAPABILITY_BACKREFS)
        if backrefs:
            _add_error(
                errors,
                "bidirectional_backref_forbidden",
                cid,
                f"Capability must not store reverse theory/law links ({backrefs}); theory.json owns Theory -> Capability edges.",
            )
        missing = sorted(required_cap_fields - set(entry.keys()))
        if missing:
            _add_error(errors, "missing_capability_fields", cid, f"Missing required capability fields: {missing}")
        if not isinstance(entry.get("id"), str) or not _SNAKE_ID_RE.fullmatch(entry["id"]):
            _add_error(errors, "invalid_capability_id", cid, "Capability id must be non-empty snake_case.")
        elif entry["id"] in cap_id_set:
            _add_error(errors, "duplicate_capability_id", cid, f"Duplicate capability id: {cid!r}")
        else:
            cap_id_set.add(entry["id"])
            cap_ids.append(entry["id"])

        for text_field in ("title", "description"):
            val = entry.get(text_field)
            if not isinstance(val, str) or not val.strip():
                _add_error(errors, "empty_capability_text", cid, f"Capability {text_field!r} must be non-empty text.")

        scope = entry.get("domain_scope")
        if scope not in VALID_DOMAIN_SCOPES:
            _add_error(
                errors,
                "invalid_domain_scope",
                cid,
                f"Capability domain_scope {scope!r} must be one of {sorted(VALID_DOMAIN_SCOPES)}.",
            )

        obs = entry.get("primary_observables")
        if not isinstance(obs, list) or not obs or not all(isinstance(x, str) and x.strip() for x in obs):
            _add_error(errors, "invalid_primary_observables", cid, "primary_observables must be a non-empty list of strings.")

        risks = entry.get("bypass_risks")
        if not isinstance(risks, list) or not all(isinstance(x, str) and x.strip() for x in risks):
            _add_error(errors, "invalid_bypass_risks", cid, "bypass_risks must be a list of non-empty strings.")

        bleed = check_mechanism_bleed(entry)
        if bleed:
            _add_error(
                errors,
                "mechanism_bleed",
                cid,
                f"Capability leaks solution-side mechanism term(s): {bleed}",
            )

    # 2. Load & validate docs/theory.md (headings + pure-theory bleed check)
    theory_doc_path = root / THEORY_DOC_RELPATH
    heading_slugs: set[str] = set()
    if not theory_doc_path.is_file():
        _add_error(errors, "missing_theory_doc", str(THEORY_DOC_RELPATH), f"Missing pure theory document: {THEORY_DOC_RELPATH}")
    else:
        theory_md = theory_doc_path.read_text(encoding="utf-8")
        heading_slugs = markdown_heading_slugs(theory_md)
        doc_bleed = check_theory_doc_bleed(theory_md)
        if doc_bleed:
            _add_error(
                errors,
                "theory_doc_mechanism_bleed",
                str(THEORY_DOC_RELPATH),
                f"Pure docs/theory.md contains recipe/candidate/algorithm terms: {doc_bleed}",
            )

    # 3. Load & validate theory.json (flat principles + theories, no legacy laws/sub_laws)
    principles: list[dict[str, Any]] = []
    theories: list[dict[str, Any]] = []
    try:
        theory_doc = load_theory(root)
        legacy_keys = sorted(set(theory_doc.keys()) & _FORBIDDEN_THEORY_LEGACY_KEYS)
        if legacy_keys:
            _add_error(
                errors,
                "legacy_theory_taxonomy_forbidden",
                str(THEORY_RELPATH),
                f"Flat theory schema forbids legacy duplicate taxonomy keys: {legacy_keys}",
            )
        principles = list(theory_doc.get("principles") or ())
        theories = list(theory_doc.get("theories") or ())
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        _add_error(errors, "theory_load_error", str(THEORY_RELPATH), str(exc))

    seen_principle_ids: set[str] = set()
    principle_caps: dict[str, list[str]] = {}
    required_principle_fields = {"id", "title", "doc_anchor", "statement", "capabilities"}
    for idx, entry in enumerate(principles):
        if not isinstance(entry, dict):
            _add_error(errors, "invalid_principle_entry", f"principles[{idx}]", "Principle entry must be an object.")
            continue
        pid = str(entry.get("id") or f"principles[{idx}]")
        missing = sorted(required_principle_fields - set(entry.keys()))
        if missing:
            _add_error(errors, "missing_principle_fields", pid, f"Missing principle fields: {missing}")
        if not isinstance(entry.get("id"), str) or not _SLUG_ID_RE.fullmatch(entry["id"]):
            _add_error(errors, "invalid_principle_id", pid, "Principle id must be lowercase slug.")
        elif entry["id"] in seen_principle_ids:
            _add_error(errors, "duplicate_principle_id", pid, f"Duplicate principle id: {pid!r}")
        else:
            seen_principle_ids.add(entry["id"])

        anchor = entry.get("doc_anchor")
        if not isinstance(anchor, str) or not _ANCHOR_RE.fullmatch(anchor):
            _add_error(errors, "invalid_doc_anchor", pid, f"Invalid doc_anchor: {anchor!r}")
        elif heading_slugs and anchor not in heading_slugs:
            _add_error(errors, "missing_doc_anchor", pid, f"doc_anchor #{anchor} not found in {THEORY_DOC_RELPATH}")

        caps = entry.get("capabilities")
        if not isinstance(caps, list) or not caps:
            _add_error(errors, "invalid_principle_capabilities", pid, "Principle must bind at least one capability.")
            caps = []
        clean_caps: list[str] = []
        seen_c: set[str] = set()
        for cid in caps:
            if not isinstance(cid, str) or cid not in cap_id_set:
                _add_error(errors, "unknown_capability_ref", pid, f"Principle references unknown capability {cid!r}")
            elif cid in seen_c:
                _add_error(errors, "duplicate_capability_ref", pid, f"Duplicate capability ref {cid!r} in principle {pid!r}")
            else:
                seen_c.add(cid)
                clean_caps.append(cid)
        principle_caps[pid] = clean_caps

    seen_theory_ids: set[str] = set()
    theory_caps: dict[str, list[str]] = {}
    theory_status: dict[str, str] = {}
    required_theory_fields = {
        "id",
        "title",
        "status",
        "doc_anchor",
        "statement",
        "falsifier",
        "predictions",
        "capabilities",
    }
    for idx, entry in enumerate(theories):
        if not isinstance(entry, dict):
            _add_error(errors, "invalid_theory_entry", f"theories[{idx}]", "Theory entry must be an object.")
            continue
        tid = str(entry.get("id") or f"theories[{idx}]")
        missing = sorted(required_theory_fields - set(entry.keys()))
        if missing:
            _add_error(errors, "missing_theory_fields", tid, f"Missing theory fields: {missing}")
        if not isinstance(entry.get("id"), str) or not _SLUG_ID_RE.fullmatch(entry["id"]):
            _add_error(errors, "invalid_theory_id", tid, "Theory id must be lowercase slug.")
        elif entry["id"] in seen_theory_ids or entry["id"] in seen_principle_ids:
            _add_error(errors, "duplicate_theory_id", tid, f"Duplicate or colliding theory id: {tid!r}")
        else:
            seen_theory_ids.add(entry["id"])

        status = entry.get("status")
        if status not in VALID_THEORY_STATUSES:
            _add_error(
                errors,
                "invalid_theory_status",
                tid,
                f"Theory status {status!r} must be one of {sorted(VALID_THEORY_STATUSES)}.",
            )
        else:
            theory_status[tid] = status

        for text_field in ("title", "statement", "falsifier"):
            val = entry.get(text_field)
            if not isinstance(val, str) or not val.strip():
                _add_error(errors, "empty_theory_text", tid, f"Theory {text_field!r} must be non-empty text.")

        preds = entry.get("predictions")
        if not isinstance(preds, list) or not preds or not all(isinstance(p, str) and p.strip() for p in preds):
            _add_error(errors, "invalid_theory_predictions", tid, "Theory predictions must be a non-empty list of strings.")

        anchor = entry.get("doc_anchor")
        if not isinstance(anchor, str) or not _ANCHOR_RE.fullmatch(anchor):
            _add_error(errors, "invalid_doc_anchor", tid, f"Invalid doc_anchor: {anchor!r}")
        elif heading_slugs and anchor not in heading_slugs:
            _add_error(errors, "missing_doc_anchor", tid, f"doc_anchor #{anchor} not found in {THEORY_DOC_RELPATH}")

        caps = entry.get("capabilities")
        if not isinstance(caps, list) or not caps:
            _add_error(errors, "invalid_theory_capabilities", tid, "Theory must bind at least one capability.")
            caps = []
        clean_caps = []
        seen_c = set()
        for cid in caps:
            if not isinstance(cid, str) or cid not in cap_id_set:
                _add_error(errors, "unknown_capability_ref", tid, f"Theory references unknown capability {cid!r}")
            elif cid in seen_c:
                _add_error(errors, "duplicate_capability_ref", tid, f"Duplicate capability ref {cid!r} in theory {tid!r}")
            else:
                seen_c.add(cid)
                clean_caps.append(cid)
        theory_caps[tid] = clean_caps

    # 4. Load & validate inline task capability bindings
    task_bindings = load_task_capability_bindings(root, tasks=tasks)
    if not task_bindings:
        _add_error(errors, "no_tasks_found", str(TASKS_RELDIR), "No tasks found to audit.")

    cap_tasks: dict[str, dict[str, list[str]]] = {
        cid: {"isolates": [], "exercises": []} for cid in cap_ids
    }
    isolated_edges = 0
    exercised_edges = 0

    for task_id, binding in sorted(task_bindings.items()):
        if binding["forbidden_direct_fields"]:
            _add_error(
                errors,
                "direct_task_theory_forbidden",
                task_id,
                f"Task must not carry direct theory/law fields ({binding['forbidden_direct_fields']}); "
                "bind through capabilities only.",
            )

        raw_caps = binding["raw_capabilities"]
        if not binding["has_capabilities"] or not isinstance(raw_caps, dict):
            _add_error(
                errors,
                "missing_task_capabilities",
                task_id,
                "Task is missing inline 'capabilities': {'isolates': [...], 'exercises': [...]}.",
            )
            continue

        if set(raw_caps.keys()) != {"isolates", "exercises"}:
            _add_error(
                errors,
                "invalid_task_capabilities_keys",
                task_id,
                f"Task capabilities must have exact keys ['exercises', 'isolates'], got {sorted(raw_caps.keys())}.",
            )

        iso_list: list[str] = []
        exe_list: list[str] = []
        for role, target_list in (("isolates", iso_list), ("exercises", exe_list)):
            raw_list = raw_caps.get(role)
            if not isinstance(raw_list, list):
                _add_error(errors, "invalid_task_capability_list", task_id, f"capabilities.{role} must be a list.")
                continue
            seen_role: set[str] = set()
            for cid in raw_list:
                if not isinstance(cid, str) or not cid.strip():
                    _add_error(errors, "invalid_capability_ref", task_id, f"capabilities.{role} entries must be non-empty strings.")
                elif cid not in cap_id_set:
                    _add_error(errors, "unknown_capability_ref", task_id, f"Task references unknown capability {cid!r} in capabilities.{role}.")
                elif cid in seen_role:
                    _add_error(errors, "duplicate_capability_ref", task_id, f"Duplicate capability {cid!r} in capabilities.{role}.")
                else:
                    seen_role.add(cid)
                    target_list.append(cid)

        overlap = sorted(set(iso_list) & set(exe_list))
        if overlap:
            _add_error(
                errors,
                "capability_role_overlap",
                task_id,
                f"capabilities.isolates and capabilities.exercises must be disjoint; overlap={overlap}.",
            )
        if not iso_list and not exe_list:
            _add_error(
                errors,
                "empty_task_capabilities",
                task_id,
                "Task must declare at least one capability in isolates or exercises.",
            )

        # Gate witness validation: every isolated capability must name >= 1 declared task bound
        declared_bounds = set(binding["declared_bounds"])
        raw_iso_metrics = binding["raw_isolation_metrics"]
        if iso_list and not isinstance(raw_iso_metrics, dict):
            _add_error(
                errors,
                "missing_isolation_metrics",
                task_id,
                "Task with isolated capabilities must declare 'isolation_metrics' mapping each isolated capability to declared gate metric names.",
            )
            iso_metrics: dict[str, list[str]] = {}
        else:
            iso_metrics = binding["isolation_metrics"]

        for cid in iso_list:
            metrics = iso_metrics.get(cid)
            if not isinstance(metrics, list) or not metrics:
                _add_error(
                    errors,
                    "missing_isolation_witness",
                    f"{task_id}:{cid}",
                    f"Isolated capability {cid!r} on task {task_id!r} requires at least one declared metric in isolation_metrics.",
                )
            else:
                unknown_metrics = sorted(set(metrics) - declared_bounds)
                if unknown_metrics:
                    _add_error(
                        errors,
                        "unknown_isolation_metric",
                        f"{task_id}:{cid}",
                        f"isolation_metrics for {cid!r} references undeclared bound(s) {unknown_metrics}; declared={sorted(declared_bounds)}.",
                    )

        for cid in sorted(iso_metrics.keys()):
            if cid not in set(iso_list):
                _add_error(
                    errors,
                    "orphan_isolation_metric",
                    f"{task_id}:{cid}",
                    f"isolation_metrics declares witness for {cid!r}, which is not in capabilities.isolates.",
                )

        for cid in iso_list:
            if cid in cap_tasks and task_id not in cap_tasks[cid]["isolates"]:
                cap_tasks[cid]["isolates"].append(task_id)
                isolated_edges += 1
        for cid in exe_list:
            if cid in cap_tasks and task_id not in cap_tasks[cid]["exercises"] and task_id not in cap_tasks[cid]["isolates"]:
                cap_tasks[cid]["exercises"].append(task_id)
                exercised_edges += 1

    # 5. Deduce Capability -> Theory, Task -> Theory, Theory -> Task, Task -> Principle
    cap_to_theories: dict[str, list[str]] = {cid: [] for cid in cap_ids}
    cap_to_principles: dict[str, list[str]] = {cid: [] for cid in cap_ids}
    for tid in [t["id"] for t in theories if isinstance(t, dict) and t.get("id") in seen_theory_ids]:
        for cid in theory_caps.get(tid, ()):
            if cid in cap_to_theories and tid not in cap_to_theories[cid]:
                cap_to_theories[cid].append(tid)
    for pid in [p["id"] for p in principles if isinstance(p, dict) and p.get("id") in seen_principle_ids]:
        for cid in principle_caps.get(pid, ()):
            if cid in cap_to_principles and pid not in cap_to_principles[cid]:
                cap_to_principles[cid].append(pid)

    ordered_theory_ids = [t["id"] for t in theories if isinstance(t, dict) and t.get("id") in seen_theory_ids]
    ordered_principle_ids = [p["id"] for p in principles if isinstance(p, dict) and p.get("id") in seen_principle_ids]

    deduced_task_theories: dict[str, list[str]] = {}
    deduced_task_principles: dict[str, list[str]] = {}
    deduced_theory_tasks: dict[str, list[str]] = {tid: [] for tid in ordered_theory_ids}
    deduced_theory_isolated_tasks: dict[str, list[str]] = {tid: [] for tid in ordered_theory_ids}

    for task_id in sorted(task_bindings):
        binding = task_bindings[task_id]
        iso_set = set(binding["isolates"])
        all_task_caps = set(binding["isolates"]) | set(binding["exercises"])

        t_ids = [tid for tid in ordered_theory_ids if set(theory_caps.get(tid, ())) & all_task_caps]
        p_ids = [pid for pid in ordered_principle_ids if set(principle_caps.get(pid, ())) & all_task_caps]
        deduced_task_theories[task_id] = t_ids
        deduced_task_principles[task_id] = p_ids

        for tid in t_ids:
            if task_id not in deduced_theory_tasks[tid]:
                deduced_theory_tasks[tid].append(task_id)
        for tid in ordered_theory_ids:
            if set(theory_caps.get(tid, ())) & iso_set:
                if task_id not in deduced_theory_isolated_tasks[tid]:
                    deduced_theory_isolated_tasks[tid].append(task_id)

    # 6. Compute the 5 research gap lists
    unisolated_capabilities = [cid for cid in cap_ids if not cap_tasks[cid]["isolates"]]
    unexercised_capabilities = [
        cid for cid in cap_ids if not cap_tasks[cid]["isolates"] and not cap_tasks[cid]["exercises"]
    ]
    unexplained_capabilities = [cid for cid in cap_ids if not cap_to_theories[cid]]
    untested_theories = [tid for tid in ordered_theory_ids if not deduced_theory_isolated_tasks[tid]]

    contested_set = {tid for tid in ordered_theory_ids if theory_status.get(tid) == "contested"}
    receipt_verdicts = _load_receipt_verdicts_by_task(receipts)
    if receipt_verdicts:
        for tid in ordered_theory_ids:
            if theory_status.get(tid) in {"falsified", "superseded"}:
                continue
            iso_tasks = deduced_theory_isolated_tasks.get(tid, [])
            for task_id in iso_tasks:
                verdicts = receipt_verdicts.get(task_id, [])
                if verdicts and "PASS" not in verdicts and "FAIL" in verdicts:
                    contested_set.add(tid)
                    break
    contested_theories = [tid for tid in ordered_theory_ids if tid in contested_set]

    gaps = {
        "unisolated_capabilities": unisolated_capabilities,
        "unexercised_capabilities": unexercised_capabilities,
        "unexplained_capabilities": unexplained_capabilities,
        "untested_theories": untested_theories,
        "contested_theories": contested_theories,
    }

    summary = {
        "capabilities": len(cap_ids),
        "principles": len(ordered_principle_ids),
        "theories": len(ordered_theory_ids),
        "tasks": len(task_bindings),
        "isolated_edges": isolated_edges,
        "exercised_edges": exercised_edges,
        "error_count": len(errors),
        "unisolated_count": len(unisolated_capabilities),
        "unexercised_count": len(unexercised_capabilities),
        "unexplained_count": len(unexplained_capabilities),
        "untested_theories_count": len(untested_theories),
        "contested_theories_count": len(contested_theories),
    }

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "gaps": gaps,
        "deduced_task_theories": deduced_task_theories,
        "deduced_theory_tasks": deduced_theory_tasks,
        "deduced_theory_isolated_tasks": deduced_theory_isolated_tasks,
        "deduced_task_principles": deduced_task_principles,
        "deduced_capability_theories": cap_to_theories,
        "deduced_capability_principles": cap_to_principles,
        "deduced_capability_tasks": cap_tasks,
        "summary": summary,
    }


def _candidate_family_map(root: Path) -> tuple[dict[str, str], set[str]]:
    """Map candidate_id -> technique/family name and return executable online candidate IDs."""
    ideas_dir = root / IDEAS_RELDIR
    fam_map: dict[str, str] = {}
    executable: set[str] = set()
    if not ideas_dir.is_dir():
        return fam_map, executable
    for path in sorted(ideas_dir.glob("*.json")):
        try:
            doc = _read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict):
            continue
        cid = str(doc.get("id") or path.stem)
        fam = str(doc.get("technique") or doc.get("family") or cid)
        fam_map[cid] = fam
        # Historical read-only declarations lack replay_policy == "none"
        opts = doc.get("options") if isinstance(doc.get("options"), dict) else {}
        mem = opts.get("memory_policy") if isinstance(opts.get("memory_policy"), dict) else {}
        if mem.get("replay_policy") == "none" or cid.startswith("online-"):
            executable.add(cid)
    return fam_map, executable


def _load_disk_receipts(root: Path) -> list[dict[str, Any]]:
    receipts_root = root / "reports/forge/receipts"
    for device_dir in (receipts_root / "cuda", receipts_root / "cpu"):
        if not device_dir.is_dir():
            continue
        records: list[dict[str, Any]] = []
        for path in sorted(device_dir.glob("*/*.json")):
            try:
                doc = _read_json(path)
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(doc, dict):
                continue
            records.append({
                "candidate_id": str(doc.get("candidate_id") or path.parent.name),
                "task_id": str(doc.get("task_id") or path.stem),
                "verdict": str(doc.get("verdict") or doc.get("status") or "UNKNOWN").upper(),
            })
        if records:
            return records
    return []


def _extract_family_verdicts_from_leaderboard(
    leaderboard: dict[str, Any],
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Normalize supported leaderboard dict layouts to {family: {task_id: status}}."""
    verdicts: dict[str, dict[str, str]] = {}
    representatives: dict[str, str] = {}
    raw_fams = leaderboard.get("families")

    if isinstance(raw_fams, dict):
        for fam, payload in raw_fams.items():
            if isinstance(payload, dict) and isinstance(payload.get("tasks"), dict):
                verdicts[str(fam)] = {str(k): str(v).upper() for k, v in payload["tasks"].items()}
                if payload.get("candidate_id"):
                    representatives[str(fam)] = str(payload["candidate_id"])
            elif isinstance(payload, dict):
                verdicts[str(fam)] = {str(k): str(v).upper() for k, v in payload.items()}
    elif isinstance(raw_fams, list):
        for entry in raw_fams:
            if not isinstance(entry, dict):
                continue
            fam = str(entry.get("family") or entry.get("label") or entry.get("id") or "")
            if not fam:
                continue
            if entry.get("candidate_id"):
                representatives[fam] = str(entry["candidate_id"])
            tasks_map = entry.get("tasks")
            if isinstance(tasks_map, dict):
                verdicts[fam] = {str(k): str(v).upper() for k, v in tasks_map.items()}

    # Also support flat list of per-(family, task) records under leaderboard["tasks"]
    if not verdicts and isinstance(leaderboard.get("tasks"), list):
        for row in leaderboard["tasks"]:
            if not isinstance(row, dict):
                continue
            fam = str(row.get("family") or row.get("family_label") or row.get("family_id") or "")
            tid = str(row.get("task_id") or row.get("task") or "")
            st = str(row.get("verdict") or row.get("status") or "UNKNOWN").upper()
            if fam and tid:
                verdicts.setdefault(fam, {})[tid] = st
                if row.get("candidate_id") and fam not in representatives:
                    representatives[fam] = str(row["candidate_id"])

    return verdicts, representatives


def _extract_family_verdicts_from_receipts(
    root: Path,
    receipts: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Select one complete global representative recipe per family (never mix winners)."""
    fam_map, executable_ids = _candidate_family_map(root)
    by_candidate: dict[str, dict[str, str]] = defaultdict(dict)
    explicit_family: dict[str, str] = {}

    for rec in receipts:
        if not isinstance(rec, dict):
            continue
        cid = str(rec.get("candidate_id") or rec.get("candidate") or "")
        tid = str(rec.get("task_id") or rec.get("task") or "")
        verdict = str(rec.get("verdict") or rec.get("status") or "UNKNOWN").upper()
        if not cid or not tid:
            continue
        if executable_ids and cid in fam_map and cid not in executable_ids:
            # Skip historical read-only replay recipes when current online recipes exist.
            continue
        by_candidate[cid][tid] = verdict
        if rec.get("family") or rec.get("technique"):
            explicit_family[cid] = str(rec.get("family") or rec.get("technique"))

    by_family_candidates: dict[str, list[str]] = defaultdict(list)
    for cid in sorted(by_candidate):
        fam = explicit_family.get(cid) or fam_map.get(cid) or cid
        by_family_candidates[fam].append(cid)

    verdicts: dict[str, dict[str, str]] = {}
    representatives: dict[str, str] = {}
    for fam, cids in sorted(by_family_candidates.items()):
        # Deterministic single-recipe selection: highest PASS count, then measured count, then id
        def _cand_rank(cid: str) -> tuple[int, int, str]:
            tmap = by_candidate[cid]
            passes = sum(1 for v in tmap.values() if v == "PASS")
            measured = sum(1 for v in tmap.values() if v in {"PASS", "FAIL"})
            return (-passes, -measured, cid)

        best_cid = min(cids, key=_cand_rank)
        representatives[fam] = best_cid
        verdicts[fam] = dict(by_candidate[best_cid])

    return verdicts, representatives


def _classify_cell(isolated_tasks: list[str], task_verdicts: dict[str, str]) -> dict[str, Any]:
    if not isolated_tasks:
        return {
            "status": "no_probe",
            "passing_tasks": [],
            "failing_tasks": [],
            "blocked_tasks": [],
            "not_run_tasks": [],
            "isolated_tasks": [],
        }

    passing: list[str] = []
    failing: list[str] = []
    blocked: list[str] = []
    not_run: list[str] = []

    for tid in isolated_tasks:
        raw = str(task_verdicts.get(tid, "NOT_RUN")).strip().upper()
        if raw == "PASS":
            passing.append(tid)
        elif raw == "FAIL":
            failing.append(tid)
        elif raw in _UNMEASURED_STATUSES:
            not_run.append(tid)
        elif raw in _BLOCKED_STATUSES:
            blocked.append(tid)
        else:
            blocked.append(tid)

    total = len(isolated_tasks)
    if len(passing) == total:
        status = "pass"
    elif passing:
        status = "partial"
    elif failing:
        status = "fail"
    elif blocked:
        status = "blocked"
    else:
        status = "not_run"

    return {
        "status": status,
        "passing_tasks": passing,
        "failing_tasks": failing,
        "blocked_tasks": blocked,
        "not_run_tasks": not_run,
        "isolated_tasks": list(isolated_tasks),
    }


def build_capability_matrix(
    root: Path | str,
    *,
    leaderboard: dict[str, Any] | None = None,
    receipts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the Capability x Family verdict matrix strictly from ``isolates`` tasks.

    Returns ``{capabilities, families, representatives, cells, summary}`` where
    each cell ``cells[cap_id][family]`` has ``status`` in
    ``pass|partial|fail|blocked|not_run|no_probe`` alongside task lists.
    """
    root = Path(root).resolve()
    cap_doc = load_capabilities(root)
    cap_ids = [entry["id"] for entry in cap_doc.get("capabilities", []) if isinstance(entry, dict) and entry.get("id")]
    bindings = load_task_capability_bindings(root)

    isolated_by_cap: dict[str, list[str]] = {cid: [] for cid in cap_ids}
    for task_id, binding in sorted(bindings.items()):
        for cid in binding["isolates"]:
            if cid in isolated_by_cap and task_id not in isolated_by_cap[cid]:
                isolated_by_cap[cid].append(task_id)

    if leaderboard is not None:
        family_verdicts, representatives = _extract_family_verdicts_from_leaderboard(leaderboard)
    else:
        source_receipts = receipts if receipts is not None else _load_disk_receipts(root)
        family_verdicts, representatives = _extract_family_verdicts_from_receipts(root, source_receipts)

    # Order families deterministically by passing capability count desc, then partial count,
    # total passing isolated tasks, and name asc.
    raw_cells: dict[str, dict[str, dict[str, Any]]] = {}
    fam_pass_counts: dict[str, int] = {fam: 0 for fam in family_verdicts}
    fam_partial_counts: dict[str, int] = {fam: 0 for fam in family_verdicts}
    fam_task_passes: dict[str, int] = {fam: 0 for fam in family_verdicts}
    for cid in cap_ids:
        iso_tasks = isolated_by_cap[cid]
        raw_cells[cid] = {}
        for fam, tmap in family_verdicts.items():
            cell = _classify_cell(iso_tasks, tmap)
            raw_cells[cid][fam] = cell
            if cell["status"] == "pass":
                fam_pass_counts[fam] += 1
            elif cell["status"] == "partial":
                fam_partial_counts[fam] += 1
            fam_task_passes[fam] += len(cell["passing_tasks"])

    ordered_families = sorted(
        family_verdicts.keys(),
        key=lambda f: (-fam_pass_counts[f], -fam_partial_counts[f], -fam_task_passes[f], f),
    )
    cells: dict[str, dict[str, dict[str, Any]]] = {
        cid: {fam: raw_cells[cid][fam] for fam in ordered_families}
        for cid in cap_ids
    }

    isolated_caps = sum(1 for cid in cap_ids if isolated_by_cap[cid])
    return {
        "capabilities": cap_ids,
        "families": ordered_families,
        "representatives": {fam: representatives[fam] for fam in ordered_families if fam in representatives},
        "cells": cells,
        "summary": {
            "capabilities": len(cap_ids),
            "isolated_capabilities": isolated_caps,
            "unisolated_capabilities": len(cap_ids) - isolated_caps,
            "families": len(ordered_families),
            "family_pass_counts": {fam: fam_pass_counts[fam] for fam in ordered_families},
        },
    }


def _format_cell_badge(cell: dict[str, Any]) -> str:
    status = cell["status"]
    if status == "pass":
        return "PASS"
    if status == "partial":
        return f"PARTIAL ({len(cell['passing_tasks'])}/{len(cell['isolated_tasks'])})"
    if status == "fail":
        return "FAIL"
    if status == "blocked":
        return "BLOCKED"
    if status == "no_probe":
        return "NO_PROBE"
    return "NOT_RUN"


def render_capability_matrix_markdown(matrix: dict[str, Any]) -> str:
    """Render a clean Markdown Capability x Family section for technique-inventory.md."""
    capabilities = matrix.get("capabilities", [])
    families = matrix.get("families", [])
    cells = matrix.get("cells", {})
    representatives = matrix.get("representatives", {})
    summary = matrix.get("summary", {})

    lines = [
        "## Capability Matrix",
        "",
        "Each cell grades one representative global recipe per technique family strictly on "
        "tasks that **isolate** that problem-side capability (bypassable `exercises` tasks are "
        "excluded; `FAIL` stays distinct from `BLOCKED`, `NOT_RUN`, and `NO_PROBE`).",
        "",
    ]

    if not capabilities:
        lines.append("_No capabilities registered._")
        return "\n".join(lines) + "\n"

    if not families:
        lines.append("_No family verdicts recorded yet._")
        return "\n".join(lines) + "\n"

    header = ["Capability", "Isolating tasks", *families]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join("---" for _ in header) + " |")

    for cid in capabilities:
        fam_cells = cells.get(cid, {})
        sample_cell = next(iter(fam_cells.values()), {})
        iso_tasks = sample_cell.get("isolated_tasks", [])
        iso_text = ", ".join(f"`{t}`" for t in iso_tasks) if iso_tasks else "_none_"
        row = [f"`{cid}`", iso_text]
        for fam in families:
            row.append(_format_cell_badge(fam_cells.get(fam, {"status": "not_run", "passing_tasks": [], "isolated_tasks": iso_tasks})))
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    if representatives:
        rep_str = ", ".join(f"{fam}=`{representatives[fam]}`" for fam in families if fam in representatives)
        lines.append(f"**Representative recipes:** {rep_str}")
        lines.append("")
    lines.append(
        f"**Coverage:** {summary.get('isolated_capabilities', 0)}/{summary.get('capabilities', len(capabilities))} "
        f"capabilities isolated ({summary.get('unisolated_capabilities', 0)} unisolated)."
    )
    return "\n".join(lines) + "\n"


def render_theory_hub_markdown(
    root: Path | str,
    *,
    audit: dict[str, Any],
    matrix: dict[str, Any],
) -> str:
    """Render ``reports/forge/THEORY_HUB.md`` from verified registry & matrix state."""
    root = Path(root).resolve()
    cap_doc = load_capabilities(root)
    theory_doc = load_theory(root)
    bindings = load_task_capability_bindings(root)

    caps_by_id = {c["id"]: c for c in cap_doc.get("capabilities", [])}
    deduced_cap_tasks = audit.get("deduced_capability_tasks", {})
    deduced_cap_theories = audit.get("deduced_capability_theories", {})
    deduced_theory_tasks = audit.get("deduced_theory_tasks", {})
    deduced_theory_iso = audit.get("deduced_theory_isolated_tasks", {})
    gaps = audit.get("gaps", {})
    summary = audit.get("summary", {})

    lines = [
        "<!-- Generated by particlestream.theory_graph.render_theory_hub_markdown -->",
        "# ParticleStream Theory, Capability & Experiment Hub",
        "",
        "[Pure Theory](../../docs/theory.md) · "
        "[Empirical Learnings](../../docs/theory-learnings.md) · "
        "[Technique Leaderboard](technique-inventory.md)",
        "",
        "ParticleStream decouples evolving theory from fixed `batch_size=1` benchmarks "
        "through strictly problem-side **capabilities** (`Theory -> Capability <- Task`). "
        "Task-to-theory alignment and open research gaps below are deduced automatically.",
        "",
        f"- **Audit status:** `{'OK' if audit.get('ok') else 'ERRORS'}` ({summary.get('error_count', 0)} errors)",
        f"- **Graph size:** {summary.get('principles', 0)} principles · "
        f"{summary.get('theories', 0)} theories · "
        f"{summary.get('capabilities', 0)} capabilities · "
        f"{summary.get('tasks', 0)} tasks "
        f"({summary.get('isolated_edges', 0)} isolating edges, {summary.get('exercised_edges', 0)} exercising edges)",
        "",
        "## Cross-Cutting Principles",
        "",
        "| Principle | Bound capabilities | Pure theory |",
        "| --- | --- | --- |",
    ]
    for p in theory_doc.get("principles", []):
        cap_list = ", ".join(f"`{c}`" for c in p.get("capabilities", []))
        anchor = p.get("doc_anchor", "")
        lines.append(
            f"| **{p['title']}** (`{p['id']}`) | {cap_list} | [§](../../docs/theory.md#{anchor}) |"
        )

    lines += [
        "",
        "## Modular Theories",
        "",
        "| Theory | Status | Bound capabilities | Isolating tasks | Exercising/Total tasks | Pure theory |",
        "| --- | :---: | --- | ---: | ---: | --- |",
    ]
    for t in theory_doc.get("theories", []):
        tid = t["id"]
        cap_list = ", ".join(f"`{c}`" for c in t.get("capabilities", []))
        iso_count = len(deduced_theory_iso.get(tid, []))
        tot_count = len(deduced_theory_tasks.get(tid, []))
        anchor = t.get("doc_anchor", "")
        lines.append(
            f"| **{t['title']}** (`{tid}`) | `{t['status']}` | {cap_list} | {iso_count} | {tot_count} | "
            f"[§](../../docs/theory.md#{anchor}) |"
        )

    lines += [
        "",
        "## Problem-Side Capabilities & Gate Witnesses",
        "",
        "| Capability | Scope | Deduced theories | Isolating tasks (gate witnesses) | Exercising tasks |",
        "| --- | :---: | --- | --- | --- |",
    ]
    for cid in matrix.get("capabilities", []):
        cap = caps_by_id.get(cid, {})
        th_list = deduced_cap_theories.get(cid, [])
        th_text = ", ".join(f"`{t}`" for t in th_list) if th_list else "_unexplained_"
        iso_tasks = deduced_cap_tasks.get(cid, {}).get("isolates", [])
        exe_tasks = deduced_cap_tasks.get(cid, {}).get("exercises", [])
        iso_parts = []
        for task_id in iso_tasks:
            metrics = bindings.get(task_id, {}).get("isolation_metrics", {}).get(cid, [])
            m_str = ", ".join(metrics)
            iso_parts.append(f"`{task_id}` ({m_str})" if m_str else f"`{task_id}`")
        iso_text = "; ".join(iso_parts) if iso_parts else "_unisolated_"
        exe_text = ", ".join(f"`{t}`" for t in exe_tasks) if exe_tasks else "—"
        lines.append(
            f"| `{cid}` | `{cap.get('domain_scope', '')}` | {th_text} | {iso_text} | {exe_text} |"
        )

    lines += [
        "",
        "## Open Research & Discovery Gaps",
        "",
        f"- **Unisolated capabilities ({len(gaps.get('unisolated_capabilities', []))}):** "
        + (", ".join(f"`{c}`" for c in gaps.get("unisolated_capabilities", [])) or "_none_"),
        f"- **Unexercised capabilities ({len(gaps.get('unexercised_capabilities', []))}):** "
        + (", ".join(f"`{c}`" for c in gaps.get("unexercised_capabilities", [])) or "_none_"),
        f"- **Unexplained capabilities ({len(gaps.get('unexplained_capabilities', []))}):** "
        + (", ".join(f"`{c}`" for c in gaps.get("unexplained_capabilities", [])) or "_none_"),
        f"- **Untested theories ({len(gaps.get('untested_theories', []))}):** "
        + (", ".join(f"`{t}`" for t in gaps.get("untested_theories", [])) or "_none_"),
        f"- **Contested theories ({len(gaps.get('contested_theories', []))}):** "
        + (", ".join(f"`{t}`" for t in gaps.get("contested_theories", [])) or "_none_"),
        "",
        render_capability_matrix_markdown(matrix).rstrip(),
        "",
    ]
    return "\n".join(lines)
