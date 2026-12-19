"""Offline unit tests for ParticleStream Hugging Face publishing, Static Space, and repo bloat checks."""
from __future__ import annotations

import builtins
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
from particlegan_forge import CandidateSpec, MetricBound, TaskSpec, TierSpec, TierView, stable_hash
from particlegan_forge.tiers import adapter_source_digest, engine_source_digest

from particlestream import hf_publish
from particlestream.suite import REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[1]
MINIMAL_GIF = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_workspace(
    tmp_path: Path, *, with_theory: bool = True, with_traces: bool = True
) -> Path:
    root = tmp_path / "ws"
    (root / "configs/forge/tasks").mkdir(parents=True)
    (root / "configs/forge/views").mkdir(parents=True)
    (root / "configs/forge/ideas").mkdir(parents=True)
    (root / "reports/forge/gifs").mkdir(parents=True)

    task_req = TaskSpec(
        id="seq_img_toy_req",
        adapter="seq_image",
        description="Synthetic required sequential task.",
        steps=48,
        observations=24,
        minimum_stable_checks=5,
        batch_size=1,
        thresholds=(MetricBound("hq", ">=", 0.9),),
        host_definition={"mode": "toy_req", "qualification_tier": 1},
    )
    task_str = TaskSpec(
        id="seq_minimal_toy_stretch",
        adapter="minimal_probe",
        description="Synthetic stretch sequential probe.",
        steps=48,
        observations=24,
        minimum_stable_checks=5,
        batch_size=1,
        thresholds=(MetricBound("mse", "<=", 0.05),),
        host_definition={"mode": "toy_stretch", "qualification_tier": 2},
    )
    for task, caps, metrics in [
        (task_req, {"isolates": ["maintain_stream_fidelity"], "exercises": []}, {"maintain_stream_fidelity": ["hq"]}),
        (task_str, {"isolates": ["extrapolate_unseen_state"], "exercises": ["maintain_stream_fidelity"]}, {"extrapolate_unseen_state": ["mse"]}),
    ]:
        doc = task.to_dict()
        if with_theory:
            doc["capabilities"] = caps
            doc["isolation_metrics"] = metrics
        (root / "configs/forge/tasks" / f"{task.id}.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")

    view = TierView.from_tiers(
        id="single_stream_stability",
        goal="single_stream_stability",
        revision=1,
        policy_change_reason="synthetic test view",
        tiers=[
            TierSpec(tier=1, required=[task_req.id], stretch=[]),
            TierSpec(tier=2, required=[], stretch=[task_str.id]),
        ],
    )
    (root / "configs/forge/views/single_stream_stability.json").write_text(
        json.dumps(view.to_dict(), indent=2), encoding="utf-8"
    )

    cand_online = CandidateSpec(
        id="online-bcap-test",
        technique="BCAP",
        recipe_preset="bcap",
        memory_policy={"kind": "fast_weight", "replay_policy": "none", "rehearsal_batch": 0},
        changed_factors=("Strict online BCAP test candidate",),
    )
    cand_hist = CandidateSpec(
        id="legacy-bcap-replay",
        technique="BCAP",
        recipe_preset="bcap",
        memory_policy={"kind": "fast_weight", "replay_policy": "uniform", "rehearsal_batch": 4},
        changed_factors=("Historical replay candidate",),
    )
    for c in (cand_online, cand_hist):
        (root / "configs/forge/ideas" / f"{c.id}.json").write_text(
            json.dumps(c.to_dict(), indent=2), encoding="utf-8"
        )

    eng_sha = engine_source_digest()
    for cand, task, verdict, term, live, failed in [
        (cand_online, task_req, "PASS", 5, {"hq": 0.96}, []),
        (cand_online, task_str, "FAIL", 1, {"mse": 0.14}, ["mse <= 0.05"]),
        (cand_hist, task_req, "PASS", 5, {"hq": 0.92}, []),
    ]:
        gif_name = f"{cand.id}_{task.id}.gif"
        gif_path = root / "reports/forge/gifs" / gif_name
        gif_path.write_bytes(MINIMAL_GIF)
        gif_sha = hashlib.sha256(MINIMAL_GIF).hexdigest()
        cand_fp = stable_hash(cand.to_dict())
        task_fp = stable_hash(task.to_dict())
        adapter_sha = adapter_source_digest(REGISTRY.get_adapter(task.adapter))
        binding = {
            "adapter_source_sha256": adapter_sha,
            "candidate_fingerprint": cand_fp,
            "device": "cuda",
            "engine_source_sha256": eng_sha,
            "namespace": "particlegan_forge",
            "rng_version": "forge-rng-v1",
            "seed": 0,
            "task_fingerprint": task_fp,
        }
        rec_dir = root / "reports/forge/receipts/cuda" / cand.id
        rec_dir.mkdir(parents=True, exist_ok=True)
        receipt = {
            "schema_version": 2,
            "candidate_id": cand.id,
            "technique": cand.technique,
            "task_id": task.id,
            "device": "cuda",
            "execution_device": "cuda",
            "seed": 0,
            "verdict": verdict,
            "all_finite": True,
            "completed_steps": task.steps,
            "terminal_passing": term,
            "completed_at": "2026-12-12T10:00:00Z",
            "candidate_fingerprint": cand_fp,
            "task_fingerprint": task_fp,
            "cohort_key": stable_hash(binding),
            "cost": {"wall_seconds": 3.5, "completed_steps": task.steps},
            "live": live,
            "grade": {"failed_bounds": failed, "live": live},
            "binding": binding,
            "artifacts": {
                "goal_gif": f"gifs/{gif_name}",
                "gif_sha256": gif_sha,
                "particlegan_version": "0.18.0",
            },
        }
        (rec_dir / f"{task.id}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    if with_theory:
        (root / "configs/forge/capabilities.json").write_text(json.dumps({
            "schema_version": 1,
            "schema": "particlestream_capabilities_v1",
            "capabilities": [
                {
                    "id": "maintain_stream_fidelity",
                    "title": "Maintain Stream Fidelity",
                    "description": "Preserve visual fidelity under strict sequential arrivals.",
                    "domain_scope": "streaming",
                    "primary_observables": ["hq"],
                    "bypass_risks": ["Mode collapse to single frequent frame"],
                },
                {
                    "id": "extrapolate_unseen_state",
                    "title": "Extrapolate Unseen State",
                    "description": "Predict held-out physical states without frame replay.",
                    "domain_scope": "control",
                    "primary_observables": ["mse"],
                    "bypass_risks": ["Nearest-neighbor memorization"],
                },
            ],
        }, indent=2), encoding="utf-8")
        (root / "configs/forge/theory.json").write_text(json.dumps({
            "schema_version": 1,
            "schema": "particlestream_theory_v1",
            "principles": [
                {
                    "id": "causal-no-replay",
                    "title": "Strict Causal Online Learning",
                    "statement": "Updates consume each arrival once with zero replay.",
                    "capabilities": ["maintain_stream_fidelity", "extrapolate_unseen_state"],
                }
            ],
            "theories": [
                {
                    "id": "streaming-state-identifiability",
                    "title": "Streaming State Identifiability",
                    "status": "active",
                    "doc_anchor": "streaming-state-identifiability",
                    "statement": "Unseen state extrapolation requires low-distortion causal state compression.",
                    "falsifier": "An unconditioned memoryless learner passes held-out extrapolation.",
                    "predictions": ["Memoryless baselines fail extrapolate_unseen_state."],
                    "capabilities": ["maintain_stream_fidelity", "extrapolate_unseen_state"],
                }
            ],
        }, indent=2), encoding="utf-8")
        (root / "configs/forge/studies").mkdir(parents=True)
        (root / "configs/forge/studies/study-001.json").write_text(json.dumps({
            "schema": "particlestream_study_v1",
            "id": "study-001",
            "title": "Test Extrapolation Frontier",
            "loop_type": "hill_climb",
            "status": "concluded",
            "candidate": "online-bcap-test",
            "control": "online-bcap-test",
            "target_capabilities": ["extrapolate_unseen_state"],
            "target_theories": ["streaming-state-identifiability"],
            "target_tasks": ["seq_minimal_toy_stretch"],
            "hypothesis": "State-conditioned priors improve held-out MSE.",
            "prediction": "mse <= 0.05 across terminal checks.",
            "falsifier": "mse > 0.05.",
            "competing_explanation": "Capacity bottleneck in generator.",
            "readout": {
                "conclusion": "Falsified on baseline BCAP (mse=0.14).",
                "comparison": "Passes required seq_img_toy_req.",
                "next_action": "Test subspace state conditioning.",
            },
        }, indent=2), encoding="utf-8")

    if with_traces:
        (root / "reports/forge/traces").mkdir(parents=True)
        (root / "reports/forge/traces/online-bcap-test_seq_img_toy_req.json").write_text(
            json.dumps({"steps": [1, 2, 3]}), encoding="utf-8"
        )
    return root


def test_collect_leaderboard_payload_with_and_without_theory(tmp_path):
    ws_full = _make_synthetic_workspace(tmp_path / "full", with_theory=True)
    payload = hf_publish.collect_leaderboard_payload(ws_full, device="cuda")
    assert payload["schema"] == hf_publish.LEADERBOARD_PAYLOAD_SCHEMA
    assert payload["metadata"]["protocol"] == {
        "batch_size": 1, "seed": 0, "replay_policy": "none", "rehearsal_batch": 0
    }
    assert len(payload["families"]) == 1
    assert payload["families"][0]["required_pass"] == 1
    assert payload["families"][0]["stretch_pass"] == 0
    assert len(payload["candidates"]) == 2
    assert len(payload["capabilities"]) == 2
    assert len(payload["theories"]) == 1
    assert len(payload["studies"]) == 1
    assert payload["capability_matrix"]["cells"]["maintain_stream_fidelity"]["BCAP"]["status"] == "pass"
    assert payload["capability_matrix"]["cells"]["extrapolate_unseen_state"]["BCAP"]["status"] == "fail"
    assert len(payload["media"]) == 3
    assert payload["media"][0]["gif_relpath"].startswith("media/forge/leaderboard/bcap/")

    ws_bare = _make_synthetic_workspace(tmp_path / "bare", with_theory=False)
    bare = hf_publish.collect_leaderboard_payload(ws_bare, device="cuda")
    assert bare["capabilities"] == []
    assert bare["theories"] == []
    assert bare["studies"] == []
    assert bare["theory_audit"]["available"] is False


def test_stage_hf_dataset_bundle_parquet_json_card_media_archive(tmp_path):
    pa_pq = pytest.importorskip("pyarrow.parquet")
    ws = _make_synthetic_workspace(tmp_path, with_theory=True, with_traces=True)
    out_dir = tmp_path / "staged"

    bundle = hf_publish.stage_hf_dataset_bundle(
        ws, out_dir, collect_media=True, archive_traces=True, generated_at="2026-12-12T12:00:00Z"
    )
    assert "README.md" in bundle["files"]
    assert "data/leaderboard.json" in bundle["files"]
    assert "data/leaderboard.parquet" in bundle["files"]
    assert "data/receipts.parquet" in bundle["files"]
    assert "data/studies.parquet" in bundle["files"]
    assert len(bundle["archives"]) == 1
    arch_rel = bundle["archives"][0]["hf_path"]
    assert arch_rel.startswith("archives/sha256/") and arch_rel.endswith(".tar.gz")
    assert (out_dir / arch_rel).is_file()

    # A later run must produce the same hash even when the gzip clock ticks.
    out_dir_2 = tmp_path / "staged2"
    with mock.patch("time.time", return_value=1_700_000_000):
        bundle2 = hf_publish.stage_hf_dataset_bundle(
            ws, out_dir_2, collect_media=True, archive_traces=True, generated_at="2026-12-12T12:00:00Z"
        )
    assert bundle2["archives"][0]["sha256"] == bundle["archives"][0]["sha256"]

    # Validate Dataset Card YAML frontmatter and split declarations.
    card = (out_dir / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: mit\n")
    for cfg in ("config_name: leaderboard", "config_name: receipts", "config_name: studies"):
        assert cfg in card

    # Validate Parquet tables readable & exact row counts.
    assert pa_pq.read_table(out_dir / "data/leaderboard.parquet").num_rows == 2
    assert pa_pq.read_table(out_dir / "data/receipts.parquet").num_rows == 3
    assert pa_pq.read_table(out_dir / "data/studies.parquet").num_rows == 1

    # Validate media staged and media_index schema.
    assert bundle["media_index"]["schema"] == hf_publish.MEDIA_INDEX_SCHEMA
    assert len(bundle["media_index"]["items"]) == 3
    for item in bundle["media_index"]["items"]:
        staged_gif = out_dir / item["gif_relpath"]
        assert staged_gif.is_file()
        assert hashlib.sha256(staged_gif.read_bytes()).hexdigest() == item["gif_sha256"]


def test_stage_missing_pyarrow_clean_error(tmp_path, monkeypatch):
    ws = _make_synthetic_workspace(tmp_path)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("no pyarrow")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="particlestream\\[hf\\]"):
        hf_publish.stage_hf_dataset_bundle(ws, tmp_path / "out")


def test_publish_dry_run_and_mocked_live_and_eviction(tmp_path):
    pytest.importorskip("pyarrow")
    ws = _make_synthetic_workspace(tmp_path, with_theory=True, with_traces=True)

    # Dry run: zero network calls, zero manifest writes in repo.
    dry = hf_publish.publish_hf_dataset(ws, dry_run=True, archive_traces=True)
    assert dry["dry_run"] is True
    assert dry["hf_revision"] is None
    assert not (ws / hf_publish.DEFAULT_PUBLICATION_RECEIPT_RELPATH).exists()
    assert not (ws / hf_publish.DEFAULT_MEDIA_INDEX_RELPATH).exists()

    # Eviction refuses --apply before verified live publish.
    with pytest.raises(RuntimeError, match="Refusing --apply"):
        hf_publish.evict_local_bloat(ws, apply=True)

    # Mocked live publish writes manifests atomically and captures 40-char rev.
    fake_rev = "b" * 40
    calls = {"create_repo": [], "create_commit": []}

    class FakeHfApi:
        def create_repo(self, **kwargs):
            calls["create_repo"].append(kwargs)

        def create_commit(self, **kwargs):
            calls["create_commit"].append(kwargs)
            return SimpleNamespace(oid=fake_rev, commit_url=f"https://huggingface.co/datasets/x/commit/{fake_rev}")

    live = hf_publish.publish_hf_dataset(
        ws, dry_run=False, archive_traces=True, api=FakeHfApi()
    )
    assert live["dry_run"] is False
    assert live["hf_revision"] == fake_rev
    assert live["schema"] == hf_publish.PUBLICATION_RECEIPT_SCHEMA
    assert len(calls["create_repo"]) == 1
    assert calls["create_repo"][0]["repo_type"] == "dataset"
    assert calls["create_repo"][0]["exist_ok"] is True
    assert len(calls["create_commit"]) == 1
    assert len(calls["create_commit"][0]["operations"]) == len(live["files"])

    assert (ws / hf_publish.DEFAULT_PUBLICATION_RECEIPT_RELPATH).is_file()
    assert (ws / hf_publish.DEFAULT_MEDIA_INDEX_RELPATH).is_file()

    # Eviction dry-run reports exact evictable GIFs & traces without deleting.
    ev_dry = hf_publish.evict_local_bloat(ws, apply=False)
    assert ev_dry["evictable_gifs"] == 3
    assert ev_dry["evictable_trace_files"] == 1
    assert ev_dry["deleted_count"] == 0

    # Eviction --apply deletes verified GIFs & archived traces while preserving manifests & receipts.
    ev_apply = hf_publish.evict_local_bloat(ws, apply=True)
    assert ev_apply["deleted_count"] == 4
    assert list((ws / "reports/forge/gifs").glob("*.gif")) == []
    assert (ws / hf_publish.DEFAULT_MEDIA_INDEX_RELPATH).is_file()
    assert (ws / hf_publish.DEFAULT_PUBLICATION_RECEIPT_RELPATH).is_file()

    # Payload collection after eviction still preserves indexed HF media paths.
    post_payload = hf_publish.collect_leaderboard_payload(ws, device="cuda")
    assert len(post_payload["media"]) == 3


def test_hydrate_archive_verified_and_security_guards(tmp_path):
    rev = "c" * 40
    # Build a valid tar.gz archive.
    good_tar = tmp_path / "good.tar.gz"
    src_file = tmp_path / "hello.txt"
    src_file.write_text("verified-content", encoding="utf-8")
    with tarfile.open(good_tar, "w:gz") as tf:
        tf.add(src_file, arcname="reports/forge/traces/hello.txt")
    good_sha = hashlib.sha256(good_tar.read_bytes()).hexdigest()

    dest = tmp_path / "hydrated"
    out = hf_publish.hydrate_archive(
        hf_publish.DEFAULT_DATASET_REPO, rev, f"archives/sha256/{good_sha}.tar.gz", good_sha, dest,
        hf_download=lambda **_: str(good_tar),
    )
    assert (out / "reports/forge/traces/hello.txt").read_text(encoding="utf-8") == "verified-content"

    # Reject existing destination.
    with pytest.raises(FileExistsError):
        hf_publish.hydrate_archive(
            hf_publish.DEFAULT_DATASET_REPO, rev, f"archives/sha256/{good_sha}.tar.gz", good_sha, dest,
            hf_download=lambda **_: str(good_tar),
        )

    # Reject SHA-256 mismatch.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        hf_publish.hydrate_archive(
            hf_publish.DEFAULT_DATASET_REPO, rev, "archives/sha256/bad.tar.gz", "0" * 64, tmp_path / "bad_sha",
            hf_download=lambda **_: str(good_tar),
        )

    # Reject tar-slip member.
    slip_tar = tmp_path / "slip.tar.gz"
    with tarfile.open(slip_tar, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt")
        data = b"oops"
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    slip_sha = hashlib.sha256(slip_tar.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="unsafe archive member"):
        hf_publish.hydrate_archive(
            hf_publish.DEFAULT_DATASET_REPO, rev, "archives/sha256/slip.tar.gz", slip_sha, tmp_path / "slip_out",
            hf_download=lambda **_: str(slip_tar),
        )

    # Reject symlink member.
    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        info = tarfile.TarInfo("link.txt")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    sym_sha = hashlib.sha256(sym_tar.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="refusing archive link"):
        hf_publish.hydrate_archive(
            hf_publish.DEFAULT_DATASET_REPO, rev, "archives/sha256/sym.tar.gz", sym_sha, tmp_path / "sym_out",
            hf_download=lambda **_: str(sym_tar),
        )


def test_verify_hf_surfaces_mocked_http():
    lb_bytes = json.dumps({
        "schema": hf_publish.LEADERBOARD_PAYLOAD_SCHEMA,
        "families": [{"family_id": "bcap"}],
        "tasks": [{"id": "t1"}],
        "media": [{"gif_relpath": "media/forge/leaderboard/bcap/c1/t1.gif"}],
    }).encode("utf-8")
    responses = {
        "README.md": (200, b"---\nlicense: mit\nconfigs:\n  - config_name: leaderboard\n---\n# Card\n"),
        "data/leaderboard.json": (200, lb_bytes),
        "t1.gif": (200, MINIMAL_GIF),
        "index.html": (200, b"<!doctype html><html><script src='app.js'></script></html>"),
    }

    class FakeResp:
        def __init__(self, status: int, data: bytes):
            self.status = status
            self._data = data
        def read(self):
            return self._data
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def ok_opener(req, timeout):
        url = req.full_url
        for key, (st, data) in responses.items():
            if url.endswith(key):
                return FakeResp(st, data)
        return FakeResp(404, b"not found")

    res = hf_publish.verify_hf_surfaces(opener=ok_opener)
    assert res["ok"] is True
    assert all(c["ok"] for c in res["checks"].values())

    bad_res = hf_publish.verify_hf_surfaces(opener=lambda req, timeout: FakeResp(404, b"nope"))
    assert bad_res["ok"] is False
    assert len(bad_res["errors"]) >= 3


def test_hf_publish_cli_smoke(tmp_path, capsys):
    pytest.importorskip("pyarrow")
    ws = _make_synthetic_workspace(tmp_path)
    rc = hf_publish.main(["--root", str(ws), "publish", "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["summary"]["candidates"] == 2

    rc2 = hf_publish.main(["--root", str(ws), "evict-local-bloat", "--dry-run"])
    assert rc2 == 0
    ev = json.loads(capsys.readouterr().out)
    assert ev["apply"] is False


def test_real_hf_space_dir_and_deploy_validator(tmp_path):
    deploy = _load_module("hf_space_deploy", REPO_ROOT / "ops/hf_space/deploy.py")
    space_dir = REPO_ROOT / "ops/hf_space"

    fm = deploy.validate_space_dir(space_dir)
    assert fm["sdk"] == "static"
    assert fm["title"] == "ParticleStream Leaderboard"
    assert len(fm["short_description"]) <= deploy.MAX_SHORT_DESCRIPTION_LEN

    dry = deploy.deploy_space(space_dir, dry_run=True)
    assert dry["dry_run"] is True
    paths = [f["path"] for f in dry["files"]]
    assert set(paths) == {"README.md", "index.html", "app.js", "styles.css"}
    assert "deploy.py" not in paths

    # Check HTML/JS wire all 4 views & HF dataset default.
    html = (space_dir / "index.html").read_text(encoding="utf-8")
    js = (space_dir / "app.js").read_text(encoding="utf-8")
    assert hf_publish.DEFAULT_DATASET_REPO in js
    for tab in ("leaderboard", "capabilities", "theory", "studies"):
        assert f'data-tab="{tab}"' in html

    # Mock live Space deploy.
    recorded = {}

    class FakeSpaceApi:
        def create_repo(self, **kwargs):
            recorded["create_repo"] = kwargs

        def upload_folder(self, **kwargs):
            recorded["upload_folder"] = kwargs
            return SimpleNamespace(oid="d" * 40, commit_url="https://huggingface.co/spaces/x/commit/" + "d" * 40)

    live = deploy.deploy_space(space_dir, dry_run=False, api=FakeSpaceApi())
    assert live["commit_oid"] == "d" * 40
    assert recorded["create_repo"]["space_sdk"] == "static"
    assert recorded["upload_folder"]["repo_type"] == "space"

    # Frontmatter error cases.
    bad = tmp_path / "bad_space"
    bad.mkdir()
    for name in ("index.html", "app.js", "styles.css"):
        (bad / name).write_text("ok", encoding="utf-8")
    (bad / "README.md").write_text(
        "---\ntitle: X\nemoji: 🌊\nsdk: gradio\npinned: false\nlicense: mit\nshort_description: ok\n---\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="sdk='static'"):
        deploy.validate_space_dir(bad)

    (bad / "README.md").write_text(
        "---\ntitle: X\nemoji: 🌊\nsdk: static\npinned: false\nlicense: mit\nshort_description: " + ("x" * 65) + "\n---\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exceeds 60"):
        deploy.validate_space_dir(bad)


def test_check_repo_bloat_guard(tmp_path):
    bloat = _load_module("check_repo_bloat", REPO_ROOT / "scripts/check_repo_bloat.py")
    (tmp_path / "reports/forge/gifs").mkdir(parents=True)
    (tmp_path / "reports/forge/publications").mkdir(parents=True)
    (tmp_path / "docs").mkdir(parents=True)

    (tmp_path / "reports/forge/gifs/a.gif").write_bytes(MINIMAL_GIF)
    (tmp_path / "reports/forge/big.json").write_text("[" + ("0," * 300_000) + "0]", encoding="utf-8")
    (tmp_path / "reports/forge/publications/inventory-latest.json").write_text('{"ok": true}\n', encoding="utf-8")
    (tmp_path / "docs/ok.gif").write_bytes(MINIMAL_GIF)

    tracked = [
        "reports/forge/gifs/a.gif",
        "reports/forge/big.json",
        "reports/forge/publications/inventory-latest.json",
        "docs/ok.gif",
    ]
    res = bloat.check_repo_bloat(tmp_path, tracked=tracked)
    assert res["passed"] is False
    assert set(res["new_violations"]) == {"reports/forge/gifs/a.gif", "reports/forge/big.json"}
    assert res["summary"]["total_files"] == 2
    assert "ext:.gif" in res["summary"]["by_category"]
    assert "oversized_json" in res["summary"]["by_category"]

    # Allowlist passes cleanly, and strict-allowlist catches stale entries.
    allow_path = tmp_path / "configs/repo_bloat_allowlist.json"
    bloat.write_allowlist(allow_path, ["reports/forge/gifs/a.gif", "reports/forge/big.json", "reports/forge/gone.gif"])
    res_allow = bloat.check_repo_bloat(tmp_path, allowlist_path=allow_path, tracked=tracked, strict_allowlist=False)
    assert res_allow["passed"] is True
    assert res_allow["stale_allowed"] == ["reports/forge/gone.gif"]

    res_strict = bloat.check_repo_bloat(tmp_path, allowlist_path=allow_path, tracked=tracked, strict_allowlist=True)
    assert res_strict["passed"] is False


def test_collect_leaderboard_payload_delegates_to_theory_and_studies_modules(tmp_path, monkeypatch):
    ws = _make_synthetic_workspace(tmp_path, with_theory=True)
    called = []

    fake_tg = ModuleType("particlestream.theory_graph")
    fake_tg.load_capabilities = lambda root: (called.append("load_capabilities") or {"capabilities": [{"id": "c_mod", "title": "From Module"}]})
    fake_tg.load_theory = lambda root: (called.append("load_theory") or {"principles": [{"id": "p_mod"}], "theories": [{"id": "t_mod", "capabilities": ["c_mod"]}]})
    fake_tg.audit_theory_graph = lambda root, tasks=None, receipts=None: (
        called.append("audit_theory_graph")
        or {"ok": True, "errors": [], "gaps": {"unisolated_capabilities": []}, "deduced_task_theories": {"seq_img_toy_req": ["t_mod"]}, "deduced_theory_tasks": {"t_mod": ["seq_img_toy_req"]}, "summary": {}}
    )
    captured_lb = {}

    def _fake_matrix(root, leaderboard=None, receipts=None):
        called.append("build_capability_matrix")
        captured_lb.clear()
        if isinstance(leaderboard, dict):
            captured_lb.update(leaderboard)
        return {
            "capabilities": ["c_mod"],
            "families": ["BCAP"],
            "cells": {
                "c_mod": {
                    "BCAP": {
                        "status": "pass",
                        "passing_tasks": ["seq_img_toy_req"],
                        "failing_tasks": [],
                        "isolated_tasks": ["seq_img_toy_req"],
                    }
                }
            },
            "summary": {},
        }

    fake_tg.build_capability_matrix = _fake_matrix

    fake_st = ModuleType("particlestream.studies")
    fake_st.list_studies = lambda root: (called.append("list_studies") or [{"id": "st_mod", "title": "Study From Module"}])

    monkeypatch.setitem(sys.modules, "particlestream.theory_graph", fake_tg)
    monkeypatch.setitem(sys.modules, "particlestream.studies", fake_st)

    payload = hf_publish.collect_leaderboard_payload(ws, device="cuda")
    assert called == ["load_capabilities", "load_theory", "audit_theory_graph", "build_capability_matrix", "list_studies"]
    assert captured_lb["families"]["BCAP"] == {
        "candidate_id": "online-bcap-test",
        "tasks": {"seq_img_toy_req": "PASS", "seq_minimal_toy_stretch": "FAIL"},
    }
    assert payload["capabilities"][0]["id"] == "c_mod"
    assert payload["theories"][0]["id"] == "t_mod"
    assert payload["studies"][0]["id"] == "st_mod"
    req_task = next(t for t in payload["tasks"] if t["id"] == "seq_img_toy_req")
    assert req_task["deduced_theories"] == ["t_mod"]


def test_evict_preserves_unverified_gifs(tmp_path):
    pytest.importorskip("pyarrow")
    ws = _make_synthetic_workspace(tmp_path, with_theory=False, with_traces=False)
    fake_rev = "e" * 40

    class FakeHfApi:
        def create_repo(self, **kwargs):
            pass

        def create_commit(self, **kwargs):
            return SimpleNamespace(oid=fake_rev)

    hf_publish.publish_hf_dataset(ws, dry_run=False, api=FakeHfApi())

    # Drop an extra local GIF whose hash is NOT in the published media index.
    stray = ws / "reports/forge/gifs/unpublished_extra.gif"
    stray.write_bytes(MINIMAL_GIF + b"extra-unindexed-bytes")

    ev = hf_publish.evict_local_bloat(ws, apply=True)
    assert ev["evictable_gifs"] == 3
    assert ev["unverified_gifs"] == 1
    assert ev["deleted_count"] == 3
    assert stray.is_file()


def test_archive_traces_indexes_cohort_gifs_and_eviction_preserves_cohort_jsons(tmp_path):
    pytest.importorskip("pyarrow")
    ws = _make_synthetic_workspace(tmp_path, with_theory=True, with_traces=True)

    # Populate a historical cohort directory with GIFs + compact JSONs that must survive eviction.
    cohort = ws / "reports/forge/cohorts/pre-recovery"
    (cohort / "gifs").mkdir(parents=True)
    (cohort / "receipts/cuda/online-bcap-test").mkdir(parents=True)
    cohort_gif = cohort / "gifs/online-bcap-test_seq_img_toy_req.gif"
    cohort_gif_bytes = MINIMAL_GIF + b"cohort-gif-bytes"
    cohort_gif.write_bytes(cohort_gif_bytes)
    cohort_gif_sha = hashlib.sha256(cohort_gif_bytes).hexdigest()
    cohort_tasks = cohort / "tasks.json"
    cohort_tasks.write_text('{"seq_img_toy_req": {}}\n', encoding="utf-8")
    cohort_receipt = cohort / "receipts/cuda/online-bcap-test/seq_img_toy_req.json"
    cohort_receipt.write_text('{"verdict": "PASS"}\n', encoding="utf-8")
    cohort_manifest = cohort / "manifest.json"
    cohort_manifest.write_text(
        json.dumps({
            "reports/forge/cohorts/pre-recovery/gifs/online-bcap-test_seq_img_toy_req.gif": cohort_gif_sha,
            "reports/forge/cohorts/pre-recovery/tasks.json": hashlib.sha256(cohort_tasks.read_bytes()).hexdigest(),
            "reports/forge/cohorts/pre-recovery/receipts/cuda/online-bcap-test/seq_img_toy_req.json": hashlib.sha256(
                cohort_receipt.read_bytes()
            ).hexdigest(),
        })
        + "\n",
        encoding="utf-8",
    )

    fake_rev = "f" * 40

    class FakeHfApi:
        def create_repo(self, **kwargs):
            pass

        def create_commit(self, **kwargs):
            return SimpleNamespace(oid=fake_rev)

    live = hf_publish.publish_hf_dataset(ws, dry_run=False, archive_traces=True, api=FakeHfApi())
    assert live["hf_revision"] == fake_rev
    assert live["archive_index_path"] == hf_publish.DEFAULT_ARCHIVE_INDEX_RELPATH.as_posix()
    # Compact publication receipt omits verbose per-member archive map.
    assert "members" not in live["archives"][0]

    arch_index = json.loads((ws / hf_publish.DEFAULT_ARCHIVE_INDEX_RELPATH).read_text(encoding="utf-8"))
    assert arch_index["schema"] == hf_publish.ARCHIVE_INDEX_SCHEMA
    assert arch_index["hf_revision"] == fake_rev
    members = arch_index["archives"][0]["members"]
    assert "reports/forge/traces/online-bcap-test_seq_img_toy_req.json" in members
    assert "reports/forge/cohorts/pre-recovery/gifs/online-bcap-test_seq_img_toy_req.gif" in members
    assert members["reports/forge/cohorts/pre-recovery/gifs/online-bcap-test_seq_img_toy_req.gif"]["sha256"] == cohort_gif_sha
    # Compact cohort JSONs are NOT archived or evicted.
    assert "reports/forge/cohorts/pre-recovery/tasks.json" not in members
    assert "reports/forge/cohorts/pre-recovery/manifest.json" not in members

    # Add an unarchived cohort GIF after publish; eviction must skip it.
    unverified_cohort_gif = cohort / "gifs/unverified_extra.gif"
    unverified_cohort_gif.write_bytes(MINIMAL_GIF + b"not-archived")

    ev_dry = hf_publish.evict_local_bloat(ws, apply=False)
    assert ev_dry["evictable_gifs"] == 3
    assert ev_dry["evictable_cohort_gifs"] == 1
    assert ev_dry["unverified_cohort_gifs"] == 1
    assert ev_dry["evictable_trace_files"] == 1

    ev_apply = hf_publish.evict_local_bloat(ws, apply=True)
    assert ev_apply["deleted_count"] == 5
    assert not cohort_gif.exists()
    assert not (ws / "reports/forge/traces/online-bcap-test_seq_img_toy_req.json").exists()
    assert unverified_cohort_gif.is_file()
    # Cohort JSONs remain intact on disk.
    assert cohort_tasks.is_file()
    assert cohort_receipt.is_file()
    assert cohort_manifest.is_file()


def test_reporting_uses_local_gifs_when_present_and_hf_urls_when_evicted(tmp_path):
    pytest.importorskip("pyarrow")
    from particlestream.forge import StreamWorkspace
    from particlestream.reporting import compile_linked_reports
    from particlestream.suite import REGISTRY

    ws = _make_synthetic_workspace(tmp_path, with_theory=False, with_traces=False)
    workspace = StreamWorkspace(ws, registry=REGISTRY)
    fake_rev = "1" * 40

    class FakeHfApi:
        def create_repo(self, **kwargs):
            pass

        def create_commit(self, **kwargs):
            return SimpleNamespace(oid=fake_rev)

    # Publish live manifests while local GIFs are still on disk.
    hf_publish.publish_hf_dataset(ws, dry_run=False, api=FakeHfApi())

    # While local GIFs exist, reporting keeps local relative paths.
    compile_linked_reports(workspace, view_id="single_stream_stability", device="cuda")
    inv_local = (ws / "reports/forge/technique-inventory.md").read_text(encoding="utf-8")
    fam_local = (ws / "reports/forge/families/bcap.md").read_text(encoding="utf-8")
    assert "[goal.gif](gifs/online-bcap-test_seq_img_toy_req.gif)" in inv_local
    assert "[goal.gif](../gifs/online-bcap-test_seq_img_toy_req.gif)" in fam_local
    assert "huggingface.co/datasets/" not in inv_local

    # Evict local GIFs -> reporting seamlessly resolves links to pinned HF Dataset URLs.
    hf_publish.evict_local_bloat(ws, apply=True)
    compile_linked_reports(workspace, view_id="single_stream_stability", device="cuda")
    inv_hf = (ws / "reports/forge/technique-inventory.md").read_text(encoding="utf-8")
    fam_hf = (ws / "reports/forge/families/bcap.md").read_text(encoding="utf-8")
    expected_url = (
        f"https://huggingface.co/datasets/{hf_publish.DEFAULT_DATASET_REPO}/resolve/"
        f"{fake_rev}/media/forge/leaderboard/bcap/online-bcap-test/seq_img_toy_req.gif"
    )
    assert f"[goal.gif]({expected_url})" in inv_hf
    assert f"[goal.gif]({expected_url})" in fam_hf

    # Dry-run receipt must NOT produce HF URLs (falls back cleanly to relative path).
    rec_path = ws / hf_publish.DEFAULT_PUBLICATION_RECEIPT_RELPATH
    rec_doc = json.loads(rec_path.read_text(encoding="utf-8"))
    rec_doc["dry_run"] = True
    rec_path.write_text(json.dumps(rec_doc), encoding="utf-8")
    compile_linked_reports(workspace, view_id="single_stream_stability", device="cuda")
    inv_dry = (ws / "reports/forge/technique-inventory.md").read_text(encoding="utf-8")
    assert "huggingface.co/datasets/" not in inv_dry


def test_artifact_check_local_evicted_and_fail_closed(tmp_path):
    pytest.importorskip("pyarrow")
    from tests._artifact_check import (
        assert_gif_verified,
        assert_manifest_entry_verified,
        assert_trace_verified,
    )

    ws = _make_synthetic_workspace(tmp_path, with_theory=False, with_traces=True)
    cohort_gif_rel = "reports/forge/cohorts/pre-recovery/gifs/online-bcap-test_seq_img_toy_req.gif"
    (ws / cohort_gif_rel).parent.mkdir(parents=True, exist_ok=True)
    (ws / cohort_gif_rel).write_bytes(MINIMAL_GIF + b"cohort-v1")

    gif_rel = "reports/forge/gifs/online-bcap-test_seq_img_toy_req.gif"
    trace_rel = "reports/forge/traces/online-bcap-test_seq_img_toy_req.json"
    receipt_rel = "reports/forge/receipts/cuda/online-bcap-test/seq_img_toy_req.json"

    gif_sha = hashlib.sha256((ws / gif_rel).read_bytes()).hexdigest()
    cohort_gif_sha = hashlib.sha256((ws / cohort_gif_rel).read_bytes()).hexdigest()
    trace_sha = hashlib.sha256((ws / trace_rel).read_bytes()).hexdigest()
    receipt_sha = hashlib.sha256((ws / receipt_rel).read_bytes()).hexdigest()

    # Pre-eviction: all verified locally on disk.
    assert assert_gif_verified(ws, gif_rel, gif_sha, candidate_id="online-bcap-test", task_id="seq_img_toy_req", expected_frames=1, expected_size=(1, 1), check_buffers=True) == "local"
    assert assert_manifest_entry_verified(ws, cohort_gif_rel, cohort_gif_sha) == "local"
    assert assert_trace_verified(ws, trace_rel, trace_sha) == "local"
    assert assert_manifest_entry_verified(ws, receipt_rel, receipt_sha) == "local"

    # Publish & evict -> GIFs, cohort GIFs, and traces verify via live HF manifests.
    fake_rev = "2" * 40

    class FakeHfApi:
        def create_repo(self, **kwargs):
            pass

        def create_commit(self, **kwargs):
            return SimpleNamespace(oid=fake_rev)

    hf_publish.publish_hf_dataset(ws, dry_run=False, archive_traces=True, api=FakeHfApi())
    hf_publish.evict_local_bloat(ws, apply=True)

    assert assert_gif_verified(ws, gif_rel, gif_sha, candidate_id="online-bcap-test", task_id="seq_img_toy_req", expected_frames=24, expected_size=(900, 300), check_buffers=True) == "hf_manifest"
    # Also works without explicit candidate_id/task_id (manifest-entry path).
    assert assert_manifest_entry_verified(ws, gif_rel, gif_sha) == "hf_manifest"
    assert assert_manifest_entry_verified(ws, cohort_gif_rel, cohort_gif_sha) == "hf_manifest"
    assert assert_trace_verified(ws, trace_rel, trace_sha) == "hf_manifest"
    assert assert_manifest_entry_verified(ws, receipt_rel, receipt_sha) == "local"

    # Fail closed on SHA-256 mismatch.
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        assert_gif_verified(ws, gif_rel, "0" * 64, candidate_id="online-bcap-test", task_id="seq_img_toy_req")
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        assert_trace_verified(ws, trace_rel, "0" * 64)

    # Fail closed when non-evictable receipt JSON is deleted.
    (ws / receipt_rel).unlink()
    with pytest.raises(AssertionError, match="Required non-evictable artifact missing"):
        assert_manifest_entry_verified(ws, receipt_rel, receipt_sha)

    # Fail closed when HF receipt is dry_run=True or missing.
    rec_path = ws / hf_publish.DEFAULT_PUBLICATION_RECEIPT_RELPATH
    rec_doc = json.loads(rec_path.read_text(encoding="utf-8"))
    rec_doc["dry_run"] = True
    rec_path.write_text(json.dumps(rec_doc), encoding="utf-8")
    with pytest.raises(AssertionError, match="not a live publish"):
        assert_gif_verified(ws, gif_rel, gif_sha, candidate_id="online-bcap-test", task_id="seq_img_toy_req")

    rec_path.unlink()
    with pytest.raises(AssertionError, match="no HF publication receipt"):
        assert_trace_verified(ws, trace_rel, trace_sha)


def test_incremental_publish_preserves_evicted_media_and_archives_and_evicts_new(tmp_path):
    pytest.importorskip("pyarrow")
    from tests._artifact_check import assert_gif_verified, assert_trace_verified

    ws = _make_synthetic_workspace(tmp_path, with_theory=True, with_traces=True)
    rev1, rev2, rev3 = "1" * 40, "2" * 40, "3" * 40
    commits = []

    class FakeHfApi:
        def __init__(self, rev: str):
            self.rev = rev

        def create_repo(self, **kwargs):
            pass

        def create_commit(self, **kwargs):
            commits.append({"rev": self.rev, "paths": [op.path_in_repo if hasattr(op, "path_in_repo") else op["path_in_repo"] for op in kwargs["operations"]]})
            return SimpleNamespace(oid=self.rev)

    # 1. Initial publish & full eviction of v1 GIFs and trace.
    orig_gif_rel = "reports/forge/gifs/online-bcap-test_seq_img_toy_req.gif"
    orig_trace_rel = "reports/forge/traces/online-bcap-test_seq_img_toy_req.json"
    orig_gif_sha = hashlib.sha256((ws / orig_gif_rel).read_bytes()).hexdigest()
    orig_trace_sha = hashlib.sha256((ws / orig_trace_rel).read_bytes()).hexdigest()

    live1 = hf_publish.publish_hf_dataset(ws, dry_run=False, archive_traces=True, api=FakeHfApi(rev1))
    assert live1["hf_revision"] == rev1
    ev1 = hf_publish.evict_local_bloat(ws, apply=True)
    assert ev1["deleted_count"] == 4
    assert list((ws / "reports/forge/gifs").glob("*.gif")) == []
    assert list((ws / "reports/forge/traces").glob("*")) == []

    # Inject an extra retired historical GIF entry into leaderboard-media-index.json
    # to confirm incremental publish NEVER drops unvisited historical entries.
    media_idx_path = ws / hf_publish.DEFAULT_MEDIA_INDEX_RELPATH
    media_doc = json.loads(media_idx_path.read_text(encoding="utf-8"))
    retired_sha = "a" * 64
    media_doc["items"].append({
        "family_id": "bcap",
        "candidate_id": "retired-pre-online",
        "task_id": "seq_img_toy_req",
        "gif_relpath": "media/forge/leaderboard/bcap/retired-pre-online/seq_img_toy_req.gif",
        "gif_sha256": retired_sha,
        "bytes": 1234,
        "verdict": "FAIL",
        "device": "cuda",
        "qualification_input": False,
    })
    media_idx_path.write_text(json.dumps(media_doc), encoding="utf-8")

    # 2. Add a brand-new candidate + receipt + local GIF + local trace on the already-evicted repo.
    cand_new = CandidateSpec(
        id="online-bcap-challenger",
        technique="BCAP",
        recipe_preset="bcap",
        memory_policy={"kind": "fast_weight", "replay_policy": "none", "rehearsal_batch": 0},
        changed_factors=("Incremental challenger",),
    )
    (ws / "configs/forge/ideas" / f"{cand_new.id}.json").write_text(
        json.dumps(cand_new.to_dict(), indent=2), encoding="utf-8"
    )
    new_gif_bytes = MINIMAL_GIF + b"challenger-new-gif"
    new_gif_rel = f"reports/forge/gifs/{cand_new.id}_seq_img_toy_req.gif"
    (ws / new_gif_rel).write_bytes(new_gif_bytes)
    new_gif_sha = hashlib.sha256(new_gif_bytes).hexdigest()

    new_trace_rel = f"reports/forge/traces/{cand_new.id}_seq_img_toy_req.json"
    (ws / new_trace_rel).write_text(json.dumps({"steps": [10, 20, 30]}), encoding="utf-8")
    new_trace_sha = hashlib.sha256((ws / new_trace_rel).read_bytes()).hexdigest()

    task_doc = json.loads((ws / "configs/forge/tasks/seq_img_toy_req.json").read_text(encoding="utf-8"))
    rec_orig = json.loads((ws / "reports/forge/receipts/cuda/online-bcap-test/seq_img_toy_req.json").read_text(encoding="utf-8"))
    rec_new = dict(rec_orig)
    rec_new["candidate_id"] = cand_new.id
    rec_new["candidate_fingerprint"] = stable_hash(cand_new.to_dict())
    rec_new["binding"] = {**rec_orig["binding"], "candidate_fingerprint": rec_new["candidate_fingerprint"]}
    rec_new["artifacts"] = {
        **rec_orig["artifacts"],
        "goal_gif": f"gifs/{cand_new.id}_seq_img_toy_req.gif",
        "gif_sha256": new_gif_sha,
    }
    rec_new_dir = ws / "reports/forge/receipts/cuda" / cand_new.id
    rec_new_dir.mkdir(parents=True, exist_ok=True)
    (rec_new_dir / f"{task_doc['id']}.json").write_text(json.dumps(rec_new, indent=2), encoding="utf-8")

    # 3. Incremental live publish: uploads ONLY the new GIF + new trace archive + tables,
    # while preserving ALL 3 prior evicted GIFs + 1 retired GIF + prior trace archive.
    live2 = hf_publish.publish_hf_dataset(ws, dry_run=False, archive_traces=True, api=FakeHfApi(rev2))
    assert live2["hf_revision"] == rev2
    uploaded_gifs_2 = [p for p in commits[-1]["paths"] if p.endswith(".gif")]
    assert uploaded_gifs_2 == ["media/forge/leaderboard/bcap/online-bcap-challenger/seq_img_toy_req.gif"]

    merged_media = json.loads(media_idx_path.read_text(encoding="utf-8"))
    assert merged_media["hf_revision"] == rev2
    assert len(merged_media["items"]) == 5  # 3 prior + 1 retired + 1 new
    media_keys = {(i["candidate_id"], i["task_id"]) for i in merged_media["items"]}
    assert ("online-bcap-test", "seq_img_toy_req") in media_keys
    assert ("retired-pre-online", "seq_img_toy_req") in media_keys
    assert ("online-bcap-challenger", "seq_img_toy_req") in media_keys

    arch_idx = json.loads((ws / hf_publish.DEFAULT_ARCHIVE_INDEX_RELPATH).read_text(encoding="utf-8"))
    assert arch_idx["hf_revision"] == rev2
    assert len(arch_idx["archives"]) == 2
    all_members = {k: v for a in arch_idx["archives"] for k, v in a["members"].items()}
    assert orig_trace_rel in all_members and all_members[orig_trace_rel]["sha256"] == orig_trace_sha
    assert new_trace_rel in all_members and all_members[new_trace_rel]["sha256"] == new_trace_sha
    assert len(live2["archives"]) == 2

    # 4. Evict newly published local GIF + trace cleanly -> 0 unverified, all artifacts verify via HF manifests.
    ev2 = hf_publish.evict_local_bloat(ws, apply=True)
    assert ev2["evictable_gifs"] == 1
    assert ev2["unverified_gifs"] == 0
    assert ev2["evictable_trace_files"] == 1
    assert ev2["deleted_count"] == 2
    assert list((ws / "reports/forge/gifs").glob("*.gif")) == []
    assert list((ws / "reports/forge/traces").glob("*")) == []

    assert assert_gif_verified(ws, orig_gif_rel, orig_gif_sha, candidate_id="online-bcap-test", task_id="seq_img_toy_req") == "hf_manifest"
    assert assert_gif_verified(ws, new_gif_rel, new_gif_sha, candidate_id=cand_new.id, task_id="seq_img_toy_req") == "hf_manifest"
    assert assert_trace_verified(ws, orig_trace_rel, orig_trace_sha) == "hf_manifest"
    assert assert_trace_verified(ws, new_trace_rel, new_trace_sha) == "hf_manifest"

    # 5. A subsequent metadata-only publish (--no-media, no new traces) preserves both manifests intact.
    live3 = hf_publish.publish_hf_dataset(ws, dry_run=False, collect_media=False, archive_traces=False, api=FakeHfApi(rev3))
    assert live3["hf_revision"] == rev3
    assert len(json.loads(media_idx_path.read_text(encoding="utf-8"))["items"]) == 5
    assert len(json.loads((ws / hf_publish.DEFAULT_ARCHIVE_INDEX_RELPATH).read_text(encoding="utf-8"))["archives"]) == 2
    assert live3["archive_index_path"] == hf_publish.DEFAULT_ARCHIVE_INDEX_RELPATH.as_posix()



