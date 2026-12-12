"""Reject newly tracked binary/bulk bloat under reports/ while supporting allowlists and summaries.

Reads tracked paths via ``git ls-files`` (or an explicit path list in tests) and
checks everything under ``reports/`` against banned binary/archive extensions and
the 500 KiB JSON ceiling so bulk GIFs, traces, and checkpoints stay in Hugging Face
rather than Git.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ALLOWLIST = Path("configs/repo_bloat_allowlist.json")
SCOPE_PREFIX = "reports/"
BANNED_EXTENSIONS = frozenset({
    ".ckpt",
    ".gif",
    ".gz",
    ".html",
    ".mp4",
    ".npz",
    ".pt",
    ".pth",
    ".zip",
})
MAX_JSON_BYTES = 500 * 1024


def tracked_files(root: Path) -> list[str]:
    done = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=str(root),
        capture_output=True,
        check=True,
    )
    return [name for name in done.stdout.decode("utf-8").split("\0") if name]


def scan_bloat(root: Path | str, tracked: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Return mapping of violating tracked paths under reports/ to ``{reason, category, bytes}``."""
    root = Path(root).resolve()
    paths = tracked_files(root) if tracked is None else list(tracked)
    violations: dict[str, dict[str, Any]] = {}
    for rel in sorted(paths):
        norm = rel.replace("\\", "/")
        if not norm.startswith(SCOPE_PREFIX):
            continue
        full = root / norm
        ext = full.suffix.lower()
        size = full.stat().st_size if full.is_file() else 0
        if ext in BANNED_EXTENSIONS:
            violations[norm] = {
                "reason": f"banned extension {ext}",
                "category": f"ext:{ext}",
                "bytes": size,
            }
        elif ext == ".json" and full.is_file() and size > MAX_JSON_BYTES:
            violations[norm] = {
                "reason": f"oversized JSON ({size:,} bytes > {MAX_JSON_BYTES:,} bytes)",
                "category": "oversized_json",
                "bytes": size,
            }
    return violations


def load_allowlist(path: Path) -> set[str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != 1 or not isinstance(doc.get("allowed_paths"), list):
        raise ValueError(f"unsupported bloat allowlist schema in {path}")
    allowed = doc["allowed_paths"]
    if any(not isinstance(item, str) or not item.startswith(SCOPE_PREFIX) for item in allowed):
        raise ValueError("allowlist entries must be paths under reports/")
    return set(allowed)


def write_allowlist(path: Path, allowed_paths: set[str] | list[str]) -> None:
    payload = {
        "schema_version": 1,
        "policy": {
            "scope_prefix": SCOPE_PREFIX,
            "banned_extensions": sorted(BANNED_EXTENSIONS),
            "max_json_bytes": MAX_JSON_BYTES,
        },
        "allowed_paths": sorted(set(allowed_paths)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def summarize_violations(violations: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "bytes": 0})
    total_bytes = 0
    for info in violations.values():
        cat = info["category"]
        by_category[cat]["count"] += 1
        by_category[cat]["bytes"] += int(info["bytes"])
        total_bytes += int(info["bytes"])
    return {
        "total_files": len(violations),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "by_category": {
            cat: {**vals, "mb": round(vals["bytes"] / (1024 * 1024), 2)}
            for cat, vals in sorted(by_category.items())
        },
    }


def check_repo_bloat(
    root: Path | str,
    *,
    allowlist_path: Path = DEFAULT_ALLOWLIST,
    tracked: list[str] | None = None,
    strict_allowlist: bool = False,
) -> dict[str, Any]:
    root = Path(root).resolve()
    resolved_allowlist = allowlist_path if allowlist_path.is_absolute() else (root / allowlist_path)
    violations = scan_bloat(root, tracked=tracked)
    allowed = load_allowlist(resolved_allowlist) if resolved_allowlist.is_file() else set()
    new_violations = {p: info["reason"] for p, info in sorted(violations.items()) if p not in allowed}
    stale_allowed = sorted(allowed - set(violations))
    passed = not new_violations and (not strict_allowlist or not stale_allowed)
    return {
        "passed": passed,
        "total_flagged": len(violations),
        "allowlisted": len(violations) - len(new_violations),
        "new_violations": new_violations,
        "stale_allowed_count": len(stale_allowed),
        "stale_allowed": stale_allowed,
        "summary": summarize_violations(violations),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    parser.add_argument("--update-allowlist", action="store_true", help="regenerate allowlist from currently tracked bloat")
    parser.add_argument("--prune-allowlist", action="store_true", help="remove evicted paths from allowlist without adding new ones")
    parser.add_argument("--strict-allowlist", action="store_true", help="fail if allowlist contains already-evicted paths")
    parser.add_argument("--summary", action="store_true", help="print compact category summary instead of listing every file")
    parser.add_argument("--json", action="store_true", dest="as_json", help="emit structured JSON output")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    allowlist = args.allowlist if args.allowlist.is_absolute() else (root / args.allowlist)

    if args.update_allowlist:
        violations = scan_bloat(root)
        write_allowlist(allowlist, set(violations))
        print(f"Updated {allowlist} with {len(violations)} allowlisted path(s).")
        return 0

    if args.prune_allowlist:
        violations = scan_bloat(root)
        existing = load_allowlist(allowlist) if allowlist.is_file() else set()
        pruned = existing & set(violations)
        write_allowlist(allowlist, pruned)
        print(f"Pruned {allowlist}: {len(existing) - len(pruned)} removed, {len(pruned)} remaining.")
        return 0

    report = check_repo_bloat(root, allowlist_path=allowlist, strict_allowlist=args.strict_allowlist)
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["passed"] else 1

    s = report["summary"]
    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"[{status}] reports/ bloat check: {report['total_flagged']} flagged "
        f"({s['total_mb']:.2f} MB), {report['allowlisted']} allowlisted, "
        f"{len(report['new_violations'])} new violation(s), {report['stale_allowed_count']} stale allowlist entry(s)."
    )
    if args.summary or s["by_category"]:
        for cat, info in s["by_category"].items():
            print(f"  - {cat}: {info['count']} file(s), {info['mb']:.2f} MB")
    if not args.summary and report["new_violations"]:
        shown = list(report["new_violations"].items())[:25]
        for rel, reason in shown:
            print(f"  ! {rel}: {reason}")
        if len(report["new_violations"]) > len(shown):
            print(f"  ... (+{len(report['new_violations']) - len(shown)} more)")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
