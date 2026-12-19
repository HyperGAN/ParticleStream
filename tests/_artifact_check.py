"""Shared fail-closed verification for local or HF-evicted Forge binary/trace artifacts.

When an artifact is present on disk (pre-eviction or after hydration), it is verified
directly byte-for-byte (SHA-256 plus optional PIL GIF frame/size/buffer checks).

When a GIF or bulk simulator trace has been evicted from ``reports/forge/`` after
publication to Hugging Face, verification NEVER skips: it requires a live (non-dry-run)
HF publication receipt with a pinned 40-char ``hf_revision`` and verifies the exact
SHA-256 and positive byte length against the committed HF provenance manifests:
  - ``reports/forge/publications/inventory-latest.json``
  - ``reports/forge/leaderboard-media-index.json`` (for ``reports/forge/gifs/*.gif``)
  - ``reports/forge/publications/archive-index.json`` (for ``reports/forge/traces/**``
    and ``reports/forge/cohorts/**/*.gif``)

Compact JSON receipts and cohort metadata (``receipts/``, ``tasks.json``, ``manifest.json``)
are NEVER allowed to be evicted and must always exist on disk and match SHA-256 directly.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

from PIL import Image, ImageSequence

HF_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

PUBLICATION_RECEIPT_RELPATH = "reports/forge/publications/inventory-latest.json"
MEDIA_INDEX_RELPATH = "reports/forge/leaderboard-media-index.json"
ARCHIVE_INDEX_RELPATH = "reports/forge/publications/archive-index.json"

_MANIFEST_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_MEDIA_LOOKUP_CACHE: dict[tuple[str, int, int], tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]] = {}
_ARCHIVE_LOOKUP_CACHE: dict[tuple[str, int, int], dict[str, tuple[dict[str, Any], dict[str, Any]]]] = {}


def _norm_rel(rel_path: str | Path) -> str:
    return str(rel_path).replace("\\", "/").lstrip("./")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json_cached(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    cached = _MANIFEST_CACHE.get(key)
    if cached is not None:
        return cached
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        return None
    _MANIFEST_CACHE[key] = doc
    return doc


def _require_live_hf_receipt(root: Path, rel_path: str) -> dict[str, Any]:
    receipt_path = root / PUBLICATION_RECEIPT_RELPATH
    rec = _load_json_cached(receipt_path)
    if rec is None:
        raise AssertionError(
            f"Missing local artifact {rel_path!r} and no HF publication receipt at {receipt_path}"
        )
    if rec.get("dry_run") is not False:
        raise AssertionError(
            f"Missing local artifact {rel_path!r}; HF receipt at {receipt_path} is not a live publish (dry_run={rec.get('dry_run')!r})"
        )
    rev = rec.get("hf_revision")
    if not isinstance(rev, str) or not HF_SHA_RE.fullmatch(rev):
        raise AssertionError(
            f"Missing local artifact {rel_path!r}; HF receipt at {receipt_path} lacks a valid 40-char hf_revision (got {rev!r})"
        )
    return rec


def _verify_in_archive_index(root: Path, rec: dict[str, Any], norm_rel: str, expected_sha256: str) -> None:
    arch_path = root / ARCHIVE_INDEX_RELPATH
    adoc = _load_json_cached(arch_path)
    if adoc is None:
        raise AssertionError(
            f"Missing local artifact {norm_rel!r} and no HF archive index at {arch_path}"
        )
    st = arch_path.stat()
    cache_key = (str(arch_path.resolve()), st.st_mtime_ns, st.st_size)
    lookup = _ARCHIVE_LOOKUP_CACHE.get(cache_key)
    if lookup is None:
        lookup = {}
        for arch in adoc.get("archives") or ():
            if not isinstance(arch, dict):
                continue
            members = arch.get("members")
            if not isinstance(members, dict):
                continue
            for rel, meta in members.items():
                if isinstance(meta, dict):
                    lookup[rel] = (arch, meta)
        _ARCHIVE_LOOKUP_CACHE[cache_key] = lookup
    hit = lookup.get(norm_rel)
    if hit is None:
        raise AssertionError(
            f"Missing local artifact {norm_rel!r} and not found in HF archive index {arch_path}"
        )
    arch, meta = hit
    published_files = rec.get("files") if isinstance(rec.get("files"), dict) else {}
    arch_rev = arch.get("hf_revision") or adoc.get("hf_revision")
    hf_path = arch.get("hf_path")
    arch_sha = arch.get("sha256")
    in_receipt = (
        isinstance(hf_path, str)
        and isinstance(published_files.get(hf_path), dict)
        and published_files[hf_path].get("sha256") == arch_sha
    )
    has_rev = isinstance(arch_rev, str) and bool(HF_SHA_RE.fullmatch(arch_rev))
    if not (in_receipt or has_rev):
        raise AssertionError(
            f"Archive entry for {norm_rel!r} in {arch_path} lacks a verified HF revision or matching receipt archive"
        )
    actual_sha = meta.get("sha256")
    size = meta.get("bytes")
    assert actual_sha == expected_sha256, (
        f"Archived SHA-256 mismatch for {norm_rel!r}: expected {expected_sha256}, archive index has {actual_sha}"
    )
    assert isinstance(size, int) and size > 0, (
        f"Archived byte size invalid for {norm_rel!r}: {size!r}"
    )


def _verify_in_media_index(
    root: Path,
    rec: dict[str, Any],
    norm_rel: str,
    expected_sha256: str,
    *,
    candidate_id: str | None = None,
    task_id: str | None = None,
) -> None:
    media_path = root / MEDIA_INDEX_RELPATH
    mdoc = _load_json_cached(media_path)
    if mdoc is None:
        raise AssertionError(
            f"Missing local GIF {norm_rel!r} and no HF media index at {media_path}"
        )
    st = media_path.stat()
    cache_key = (str(media_path.resolve()), st.st_mtime_ns, st.st_size)
    indexed = _MEDIA_LOOKUP_CACHE.get(cache_key)
    if indexed is None:
        by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        by_basename: dict[str, dict[str, Any]] = {}
        for item in mdoc.get("items") or ():
            if not isinstance(item, dict):
                continue
            cid, tid = item.get("candidate_id"), item.get("task_id")
            if isinstance(cid, str) and isinstance(tid, str):
                by_pair[(cid, tid)] = item
                by_basename[f"{cid}_{tid}.gif"] = item
        indexed = (by_pair, by_basename)
        _MEDIA_LOOKUP_CACHE[cache_key] = indexed
    by_pair, by_basename = indexed
    match = (
        by_pair.get((candidate_id, task_id))
        if (candidate_id is not None and task_id is not None)
        else by_basename.get(Path(norm_rel).name)
    )
    if match is None:
        raise AssertionError(
            f"Missing local GIF {norm_rel!r} (candidate={candidate_id!r}, task={task_id!r}) "
            f"and no matching entry in {media_path}"
        )
    recorded_sha = match.get("gif_sha256") or match.get("sha256")
    recorded_bytes = match.get("bytes")
    gif_relpath = match.get("gif_relpath")
    assert isinstance(gif_relpath, str) and gif_relpath.strip(), (
        f"Media index entry for {norm_rel!r} lacks gif_relpath"
    )
    assert recorded_sha == expected_sha256, (
        f"HF media index SHA-256 mismatch for {norm_rel!r}: expected {expected_sha256}, index has {recorded_sha}"
    )
    assert isinstance(recorded_bytes, int) and recorded_bytes > 0, (
        f"HF media index byte size invalid for {norm_rel!r}: {recorded_bytes!r}"
    )
    published_files = rec.get("files") if isinstance(rec.get("files"), dict) else {}
    if gif_relpath in published_files:
        pub_meta = published_files[gif_relpath]
        assert isinstance(pub_meta, dict) and pub_meta.get("sha256") == expected_sha256, (
            f"HF publication receipt SHA-256 mismatch for {gif_relpath!r}: "
            f"expected {expected_sha256}, receipt has {pub_meta!r}"
        )
        assert isinstance(pub_meta.get("bytes"), int) and pub_meta["bytes"] > 0, (
            f"HF publication receipt byte size invalid for {gif_relpath!r}: {pub_meta!r}"
        )
    else:
        media_rev = mdoc.get("hf_revision")
        if not isinstance(media_rev, str) or not HF_SHA_RE.fullmatch(media_rev):
            raise AssertionError(
                f"GIF {gif_relpath!r} not in latest HF receipt files and {media_path} lacks a valid 40-char hf_revision"
            )


def assert_gif_verified(
    root: Path,
    rel_path: str | Path,
    expected_sha256: str,
    *,
    candidate_id: str | None = None,
    task_id: str | None = None,
    expected_frames: int | None = None,
    expected_size: tuple[int, int] | None = None,
    check_buffers: bool = False,
) -> str:
    """Verify a Forge GIF directly on disk, or cryptographically via live HF manifests when evicted.

    Returns ``"local"`` if verified on disk or ``"hf_manifest"`` if verified via HF manifests.
    """
    assert isinstance(expected_sha256, str) and SHA256_RE.fullmatch(expected_sha256.lower()), (
        f"Invalid expected SHA-256 for {rel_path!r}: {expected_sha256!r}"
    )
    expected = expected_sha256.lower()
    norm_rel = _norm_rel(rel_path)
    full = Path(root) / norm_rel

    if full.is_file():
        size = full.stat().st_size
        assert size > 0, f"Empty GIF file: {full}"
        actual = _sha256_file(full)
        assert actual == expected, (
            f"Bit-for-bit SHA-256 mismatch for {norm_rel}: computed={actual} != expected={expected}"
        )
        if expected_frames is not None or expected_size is not None or check_buffers:
            with Image.open(full) as im:
                assert im.format == "GIF", f"Expected GIF format for {full}, got {im.format!r}"
                if check_buffers:
                    frame_count = 0
                    dimensions = set()
                    for frame in ImageSequence.Iterator(im):
                        frame_count += 1
                        dimensions.add(frame.size)
                        raw = frame.tobytes()
                        assert len(raw) > 0, f"Corrupt empty frame buffer in {full}"
                    if expected_frames is not None:
                        assert frame_count == expected_frames, (
                            f"Expected {expected_frames} frames in {full}, got {frame_count}"
                        )
                    if expected_size is not None:
                        assert dimensions == {expected_size}, (
                            f"Expected {expected_size} dimensions in {full}, got {dimensions}"
                        )
                else:
                    if expected_frames is not None:
                        assert im.n_frames == expected_frames, (
                            f"Expected {expected_frames} frames in {full}, got {im.n_frames}"
                        )
                    if expected_size is not None:
                        assert im.size == expected_size, (
                            f"Expected {expected_size} size in {full}, got {im.size}"
                        )
        return "local"

    rec = _require_live_hf_receipt(Path(root), norm_rel)
    if norm_rel.startswith("reports/forge/cohorts/"):
        _verify_in_archive_index(Path(root), rec, norm_rel, expected)
    elif norm_rel.startswith("reports/forge/gifs/"):
        _verify_in_media_index(
            Path(root), rec, norm_rel, expected, candidate_id=candidate_id, task_id=task_id
        )
    else:
        raise AssertionError(
            f"Missing GIF {norm_rel!r} is outside evictable reports/forge/{{gifs,cohorts}} paths"
        )
    return "hf_manifest"


def assert_trace_verified(root: Path, rel_path: str | Path, expected_sha256: str) -> str:
    """Verify a Forge trace directly on disk, or via live HF archive index when evicted.

    Returns ``"local"`` or ``"hf_manifest"``.
    """
    assert isinstance(expected_sha256, str) and SHA256_RE.fullmatch(expected_sha256.lower()), (
        f"Invalid expected SHA-256 for {rel_path!r}: {expected_sha256!r}"
    )
    expected = expected_sha256.lower()
    norm_rel = _norm_rel(rel_path)
    full = Path(root) / norm_rel

    if full.is_file():
        actual = _sha256_file(full)
        assert actual == expected, (
            f"Trace SHA-256 mismatch for {norm_rel}: computed={actual} != expected={expected}"
        )
        return "local"

    if not norm_rel.startswith("reports/forge/traces/"):
        raise AssertionError(
            f"Missing trace {norm_rel!r} is outside evictable reports/forge/traces/ path"
        )
    rec = _require_live_hf_receipt(Path(root), norm_rel)
    _verify_in_archive_index(Path(root), rec, norm_rel, expected)
    return "hf_manifest"


def assert_manifest_entry_verified(root: Path, rel_path: str | Path, expected_sha256: str) -> str:
    """Verify an entry from a cohort or historical artifact manifest.

    - Evictable GIFs under ``reports/forge/{gifs,cohorts}/`` -> ``assert_gif_verified``
    - Evictable traces under ``reports/forge/traces/`` -> ``assert_trace_verified``
    - All other files (receipts, ``tasks.json``, ``manifest.json``, etc.) -> MUST exist on disk
      and match ``expected_sha256`` directly.
    """
    norm_rel = _norm_rel(rel_path)
    if norm_rel.endswith(".gif") and (
        norm_rel.startswith("reports/forge/gifs/") or norm_rel.startswith("reports/forge/cohorts/")
    ):
        return assert_gif_verified(root, norm_rel, expected_sha256)
    if norm_rel.startswith("reports/forge/traces/"):
        return assert_trace_verified(root, norm_rel, expected_sha256)

    full = Path(root) / norm_rel
    assert full.is_file(), f"Required non-evictable artifact missing on disk: {norm_rel}"
    actual = _sha256_file(full)
    assert actual == expected_sha256.lower(), (
        f"Artifact SHA-256 mismatch for {norm_rel}: computed={actual} != expected={expected_sha256.lower()}"
    )
    return "local"
