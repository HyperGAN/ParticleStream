"""Offline unit tests for the 2-worker ParticleStream Colab Forge runner."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
from typing import Any

import pytest

from ops import colab_forge as cf


# ---------------------------------------------------------------------------
# Minimal synthetic workspace fixtures (zero live Colab or GPU calls)
# ---------------------------------------------------------------------------


@dataclass
class FakeAssignment:
    task: str
    qualification_tier: int
    order: int
    importance: str = "required"


@dataclass
class FakeView:
    id: str
    assignments: list[FakeAssignment]


@dataclass
class FakeTask:
    id: str
    adapter: str = "seq_image"
    steps: int = 480
    batch_size: int = 1
    host_definition: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeCandidate:
    id: str
    technique: str
    memory_policy: dict[str, Any]
    parent: str | None = None
    changed_factors: list[str] = field(default_factory=list)


class FakeWorkspace:
    def __init__(
        self,
        root: Path,
        *,
        tasks: dict[str, FakeTask],
        candidates: dict[str, FakeCandidate],
        views: dict[str, FakeView],
        outcomes: dict[tuple[str, str], dict[str, Any]],
    ) -> None:
        self.root = root
        self.reports_dir = root / "reports/forge"
        self._tasks = tasks
        self._candidates = candidates
        self._views = views
        self._outcomes = outcomes
        self.qualify_calls: list[str] = []
        self.compile_calls: list[tuple[str, str]] = []

    def load_tasks(self) -> dict[str, FakeTask]:
        return dict(self._tasks)

    def load_candidates(self) -> dict[str, FakeCandidate]:
        return dict(self._candidates)

    def load_views(self) -> dict[str, FakeView]:
        return dict(self._views)

    def qualify(self, candidate_id: str, view_id: str, *, device: str = "cuda", seed: int = 0) -> dict[str, Any]:
        self.qualify_calls.append(candidate_id)
        tiers: dict[int, dict[str, Any]] = {}
        for a in self._views[view_id].assignments:
            t = tiers.setdefault(a.qualification_tier, {"tasks": {}})
            default = {"status": "NOT_RUN", "reason": "no receipt", "importance": a.importance}
            t["tasks"][a.task] = {**default, **self._outcomes.get((candidate_id, a.task), {})}
        return {"candidate_id": candidate_id, "view_id": view_id, "device": device, "seed": seed, "tiers": tiers}

    def compile_reports(self, *, view_id: str, device: str = "cuda") -> dict[str, str]:
        self.compile_calls.append((view_id, device))
        return {"leaderboard": str(self.reports_dir / "technique-inventory.md")}


def _write_receipt_and_gif(
    reports_dir: Path,
    cid: str,
    tid: str,
    *,
    device: str = "cuda",
    verdict: str = "PASS",
    gif_bytes: bytes = b"GIF89a-valid",
    corrupt_gif_sha: bool = False,
) -> Path:
    gif_rel = f"gifs/{cid}_{tid}.gif"
    gif_path = reports_dir / gif_rel
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    gif_path.write_bytes(gif_bytes)
    gif_sha = "0" * 64 if corrupt_gif_sha else hashlib.sha256(gif_bytes).hexdigest()
    rpath = reports_dir / "receipts" / device / cid / f"{tid}.json"
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(
        json.dumps(
            {
                "candidate_id": cid,
                "task_id": tid,
                "verdict": verdict,
                "seed": 0,
                "binding": {"engine_source_sha256": "abc"},
                "artifacts": {
                    "goal_gif": gif_rel,
                    "gif_sha256": gif_sha,
                    "resolved_recipe": {"batch_size": 1},
                    "online_execution": {"max_real_batch": 1, "max_fake_batch": 1},
                },
            }
        ),
        encoding="utf-8",
    )
    return rpath


def _sample_workspace(tmp_path: Path) -> FakeWorkspace:
    tasks = {
        "seq_img_bars": FakeTask("seq_img_bars", adapter="seq_image", steps=480, batch_size=1),
        "seq_min_tok": FakeTask("seq_min_tok", adapter="minimal_probe", steps=96, batch_size=1, host_definition={"qualification_tier": 1}),
        "seq_rob_push": FakeTask("seq_rob_push", adapter="gym_robotics", steps=480, batch_size=1, host_definition={"qualification_tier": 2}),
        "seq_unassigned_probe": FakeTask("seq_unassigned_probe", adapter="minimal_probe", steps=192, batch_size=1, host_definition={"qualification_tier": 2}),
    }
    online_pol = {"kind": "fast_weight", "replay_policy": "none", "rehearsal_batch": 0}
    replay_pol = {"kind": "fast_weight", "rehearsal_batch": 7}
    candidates = {
        "bcap-replay": FakeCandidate("bcap-replay", "BCAP", replay_pol),
        "online-bcap-adam": FakeCandidate("online-bcap-adam", "BCAP", online_pol, changed_factors=["a"]),
        "online-gail-base": FakeCandidate("online-gail-base", "GAIL-BCAP", online_pol, parent="online-bcap-adam", changed_factors=["a", "b"]),
        "online-gail-frontier": FakeCandidate("online-gail-frontier", "GAIL-BCAP", online_pol, parent="online-gail-base", changed_factors=["a", "b", "c"]),
    }
    views = {
        cf.DEFAULT_VIEW: FakeView(
            id=cf.DEFAULT_VIEW,
            assignments=[
                FakeAssignment("seq_img_bars", 1, 0, "required"),
                FakeAssignment("seq_min_tok", 1, 1, "stretch"),
                FakeAssignment("seq_rob_push", 2, 2, "stretch"),
            ],
        )
    }
    reports_dir = tmp_path / "reports/forge"
    r_fresh = _write_receipt_and_gif(reports_dir, "online-gail-frontier", "seq_img_bars", verdict="PASS")
    r_bad_gif = _write_receipt_and_gif(reports_dir, "online-gail-frontier", "seq_min_tok", verdict="PASS", corrupt_gif_sha=True)
    r_stale = _write_receipt_and_gif(reports_dir, "online-bcap-adam", "seq_img_bars", verdict="FAIL")
    outcomes = {
        ("online-gail-frontier", "seq_img_bars"): {"status": "PASS", "receipt": str(r_fresh)},
        ("online-gail-frontier", "seq_min_tok"): {"status": "PASS", "receipt": str(r_bad_gif)},
        ("online-gail-frontier", "seq_rob_push"): {"status": "NOT_RUN", "reason": "no receipt"},
        ("online-bcap-adam", "seq_img_bars"): {"status": "NOT_RUN", "reason": "stale receipt: engine_source_sha256 mismatch", "receipt": str(r_stale)},
        ("online-gail-base", "seq_rob_push"): {"status": "INVALID", "reason": "rng deviation"},
    }
    return FakeWorkspace(tmp_path, tasks=tasks, candidates=candidates, views=views, outcomes=outcomes)


def _make_tarball(dest: Path, entries: dict[str, bytes], *, symlink: tuple[str, str] | None = None) -> Path:
    with tarfile.open(dest, "w:gz") as tf:
        for arcname, payload in entries.items():
            info = tarfile.TarInfo(name=arcname)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
        if symlink is not None:
            sinfo = tarfile.TarInfo(name=symlink[0])
            sinfo.type = tarfile.SYMTYPE
            sinfo.linkname = symlink[1]
            tf.addfile(sinfo)
    return dest


# ---------------------------------------------------------------------------
# 1. Sharding tests
# ---------------------------------------------------------------------------


def test_shard_work_items_balances_across_two_workers_deterministically():
    items = [
        cf.WorkItem("c1", "t_heavy_1", "gym_robotics", 2, "stretch", 480, 1, 26.4, "missing_receipt"),
        cf.WorkItem("c2", "t_heavy_2", "gym_robotics", 2, "stretch", 480, 1, 26.4, "missing_receipt"),
        cf.WorkItem("c1", "t_med", "seq_image", 1, "required", 480, 1, 12.0, "missing_receipt"),
        cf.WorkItem("c2", "t_med", "seq_image", 1, "required", 480, 1, 12.0, "missing_receipt"),
        cf.WorkItem("c1", "t_small", "minimal_probe", 1, "stretch", 96, 1, 3.1, "missing_receipt"),
    ]
    shards_a = cf.shard_work_items(items, workers=2, gpu="L4", run_id="refresh-20261212")
    shards_b = cf.shard_work_items(list(reversed(items)), workers=2, gpu="l4", run_id="refresh-20261212")
    assert shards_a == shards_b
    assert len(shards_a) == 2
    assert [s.config_dir for s in shards_a] == ["runs/forge/colab/worker-1", "runs/forge/colab/worker-2"]
    assert shards_a[0].worker_name != shards_a[1].worker_name
    assert abs(shards_a[0].estimated_seconds - shards_a[1].estimated_seconds) <= 4.0
    assigned = [(it.candidate_id, it.task_id) for s in shards_a for it in s.items]
    assert sorted(assigned) == sorted((it.candidate_id, it.task_id) for it in items)


def test_shard_work_items_caps_workers_and_handles_empty():
    assert cf.shard_work_items([], workers=2, gpu="L4") == []
    single = [cf.WorkItem("c1", "t1", "seq_image", 1, "required", 480, 1, 12.0, "missing_receipt")]
    shards = cf.shard_work_items(single, workers=2, gpu="T4", run_id="single")
    assert len(shards) == 1
    assert shards[0].config_dir == "runs/forge/colab/worker-1"
    with pytest.raises(ValueError, match="workers must be >= 1"):
        cf.shard_work_items(single, workers=0)
    with pytest.raises(ValueError, match="Unsupported --gpu"):
        cf.shard_work_items(single, workers=2, gpu="RTX9090")


# ---------------------------------------------------------------------------
# 2. Missing/stale receipt discovery & protocol enforcement
# ---------------------------------------------------------------------------


def test_inspect_receipt_coverage_classifies_fresh_missing_stale_invalid_and_corrupt_gif(tmp_path: Path):
    ws = _sample_workspace(tmp_path)
    cov = cf.inspect_receipt_coverage(tmp_path, device="cuda", scope="all", workspace=ws)
    assert cov["candidate_count"] == 3  # excludes historical bcap-replay
    assert "bcap-replay" not in cov["candidates"]
    assert cov["total_cells"] == 9
    assert cov["fresh_count"] == 1  # online-gail-frontier x seq_img_bars
    assert cov["invalid_count"] == 1  # online-gail-base x seq_rob_push
    assert cov["stale_count"] == 2  # engine mismatch + corrupt GIF SHA
    assert cov["missing_count"] == 5
    assert cov["pending_count"] == 8
    reasons = {(it.candidate_id, it.task_id): it.reason for it in cov["pending_items"]}
    assert ("online-gail-frontier", "seq_img_bars") not in reasons
    assert reasons[("online-gail-frontier", "seq_min_tok")] == "missing_or_corrupt_gif"
    assert "engine_source_sha256" in reasons[("online-bcap-adam", "seq_img_bars")]
    assert reasons[("online-gail-base", "seq_rob_push")] == "status:invalid"


def test_inspect_receipt_coverage_scopes_force_and_protocol_guards(tmp_path: Path):
    ws = _sample_workspace(tmp_path)
    frontier = cf.inspect_receipt_coverage(tmp_path, scope="frontier", workspace=ws)
    assert frontier["candidates"] == ["online-bcap-adam", "online-gail-frontier"]

    forced = cf.inspect_receipt_coverage(
        tmp_path, candidates=["online-gail-frontier"], tasks=["seq_img_bars"], force=True, workspace=ws
    )
    assert ws.qualify_calls[-1] == "online-gail-frontier"
    assert forced["pending_count"] == 1
    assert forced["pending_items"][0].reason == "forced"

    # Supports newly authored task not yet assigned to the active view
    new_task_cov = cf.inspect_receipt_coverage(
        tmp_path, scope="frontier", tasks=["seq_unassigned_probe"], workspace=ws
    )
    assert new_task_cov["tasks"] == ["seq_unassigned_probe"]
    assert new_task_cov["pending_count"] == 2

    with pytest.raises(ValueError, match="replay_policy"):
        cf.inspect_receipt_coverage(tmp_path, candidates=["bcap-replay"], workspace=ws)
    with pytest.raises(ValueError, match="seed=0"):
        cf.inspect_receipt_coverage(tmp_path, seed=1, workspace=ws)

    ws._tasks["seq_img_bars"].batch_size = 4
    with pytest.raises(ValueError, match="batch_size=1"):
        cf.inspect_receipt_coverage(tmp_path, workspace=ws)


# ---------------------------------------------------------------------------
# 3. Planning modes & CLI --dry-run
# ---------------------------------------------------------------------------


def test_build_plan_all_four_modes_and_table_formatting(tmp_path: Path):
    ws = _sample_workspace(tmp_path)

    p_refresh = cf.build_plan(tmp_path, mode="refresh", scope="all", workers=2, gpu="L4", run_id="ref-1", workspace=ws)
    assert p_refresh["seed"] == 0 and p_refresh["batch_size"] == 1
    assert p_refresh["workers_planned"] == 2
    assert p_refresh["device"] == "cuda"
    table = cf.format_plan_table(p_refresh)
    assert "worker-1" in table and "worker-2" in table and "seed=0" in table and "batch_size=1" in table

    p_ctrl = cf.build_plan(tmp_path, mode="controls", gpu="cpu", run_id="ctrl-1", workspace=ws)
    assert p_ctrl["controls_only"] is True and p_ctrl["device"] == "cpu" and p_ctrl["workers_planned"] == 1
    assert len(p_ctrl["shards"][0]["items"]) == 4

    p_cand = cf.build_plan(tmp_path, mode="candidates", candidates=["online-gail-frontier,online-bcap-adam"], workers=2, workspace=ws)
    assert set(p_cand["coverage"]["candidates"]) == {"online-gail-frontier", "online-bcap-adam"}

    p_tasks = cf.build_plan(tmp_path, mode="tasks", tasks=["seq_rob_push"], scope="frontier", workers=2, workspace=ws)
    assert p_tasks["coverage"]["tasks"] == ["seq_rob_push"]
    assert p_tasks["workers_planned"] == 2

    with pytest.raises(ValueError, match="--candidates"):
        cf.build_plan(tmp_path, mode="candidates", workspace=ws)
    with pytest.raises(ValueError, match="--tasks"):
        cf.build_plan(tmp_path, mode="tasks", workspace=ws)


def test_cli_plan_and_run_dry_run_never_invoke_colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    ws = _sample_workspace(tmp_path)
    monkeypatch.setattr(cf, "_load_workspace", lambda _root: ws)

    def _forbid_colab(*_args, **_kwargs):
        raise AssertionError("colab CLI must never run during plan or --dry-run")

    monkeypatch.setattr(cf, "run_with_hard_timeout", _forbid_colab)

    rc = cf.main(["--root", str(tmp_path), "plan", "--mode", "refresh", "--workers", "2", "--gpu", "L4", "--dry-run", "--format", "json"])
    assert rc == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["workers_planned"] == 2 and plan_out["seed"] == 0 and plan_out["batch_size"] == 1

    rc2 = cf.main(["--root", str(tmp_path), "run", "--mode", "controls", "--gpu", "cpu", "--dry-run", "--format", "table"])
    assert rc2 == 0
    assert "mode=controls" in capsys.readouterr().out

    rc3 = cf.main(["--root", str(tmp_path), "status", "--no-colab", "--format", "json"])
    assert rc3 == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["colab"] == {} and status_out["coverage"]["total_cells"] == 9


# ---------------------------------------------------------------------------
# 4. Command / script generation & zero secret leakage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("spec", "pin"), [
    ("==0.19.0", "0.20.1"),
    ("==0.20.0", "0.20.1"),
    ("==0.20.2", "0.20.2"),
    (">=0.20.3,<0.21", "0.20.3"),
])
def test_workers_pin_the_project_lower_bound(tmp_path: Path, spec: str, pin: str):
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\ndependencies = ["particlegan{spec}"]\n', encoding="utf-8"
    )
    assert cf.resolve_particlegan_spec(tmp_path) == f"particlegan=={pin}"
    assert cf.resolve_particlegan_spec(tmp_path, explicit_version="0.18.0") == "particlegan==0.18.0"


def test_remote_scripts_enforce_protocol_and_zero_secret_leakage(tmp_path: Path):
    spec = cf.resolve_particlegan_spec(cf.REPO_ROOT)
    assert spec == cf.resolve_particlegan_spec(tmp_path) == "particlegan==0.20.1"
    boot = cf.build_bootstrap_script(
        repo_url=cf.DEFAULT_REPO_URL,
        git_sha="a" * 40,
        particlegan_spec=spec,
        install_robotics=True,
        has_bundle=True,
        has_overlay=True,
    )
    assert spec in boot
    assert "version('particlegan')" in boot and "particlegan.__version__" not in boot
    assert "gymnasium-robotics==1.4.2" in boot and "mujoco==3.3.7" in boot
    assert "unset HF_TOKEN" in boot
    assert "branch.bundle" in boot and "worktree-overlay.tar.gz" in boot
    subprocess.run(["bash", "-n"], input=boot, text=True, check=True)

    boot_no_rob = cf.build_bootstrap_script(
        repo_url=cf.DEFAULT_REPO_URL, git_sha="b" * 40, particlegan_spec=spec, install_robotics=False
    )
    assert "gymnasium-robotics" not in boot_no_rob

    driver = cf.build_remote_driver_script(
        mode="candidates",
        shard_items=[{"candidate_id": "online-gail-frontier", "task_id": "seq_img_bars", "batch_size": 1}],
        device="cuda",
        view_id=cf.DEFAULT_VIEW,
        worker_name="ps-l4-w1-test",
        tar_remote="/content/out.tar.gz",
        seed=0,
    )
    ast.parse(driver)  # Must be syntactically valid Python
    assert "seed=0" in driver
    assert '"batch_size": 1' in driver and '"seed": 0' in driver

    with pytest.raises(ValueError, match="seed=0"):
        cf.build_remote_driver_script(
            mode="refresh", shard_items=[], device="cuda", view_id=cf.DEFAULT_VIEW, worker_name="w1", tar_remote="/tmp/x.tgz", seed=7
        )
    with pytest.raises(ValueError, match="batch_size must be 1"):
        cf.build_remote_driver_script(
            mode="refresh",
            shard_items=[{"candidate_id": "c1", "task_id": "t1", "batch_size": 8}],
            device="cuda",
            view_id=cf.DEFAULT_VIEW,
            worker_name="w1",
            tar_remote="/tmp/x.tgz",
        )


def test_secret_sanitization_and_overlay_path_guards():
    cleaned = cf.sanitize_remote_env(
        {
            "PATH": "/usr/bin",
            "HOME": "/home/martyn",
            "HF_TOKEN": "hf_secretvalue12345",
            "HUGGING_FACE_HUB_TOKEN": "hf_anothersecret",
            "GH_TOKEN": "ghp_123456789012345678901234567890",
            "OPENAI_API_KEY": "sk-test",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
        }
    )
    assert cleaned == {"PATH": "/usr/bin", "HOME": "/home/martyn"}

    for bad in (
        "export HF_TOKEN=abc",
        "token hf_AbCdEfGhIjKlMnOp",
        "ghp_abcdefghijklmnopqrstuvwxyz1234",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
    ):
        with pytest.raises(ValueError, match="forbidden secret"):
            cf.assert_no_secrets(bad)

    assert cf._is_safe_overlay_path("particlestream/forge.py") is True
    assert cf._is_safe_overlay_path("configs/forge/ideas/x.json") is True
    assert cf._is_safe_overlay_path("ops/colab_forge.py") is True
    assert cf._is_safe_overlay_path("pyproject.toml") is True
    for unsafe in (".env", "configs/forge/.env", "../.ssh/id_ed25519", "particlestream/token", "reports/forge/gifs/a.gif"):
        assert cf._is_safe_overlay_path(unsafe) is False


# ---------------------------------------------------------------------------
# 5. Atomic receipt/GIF/trace merge & fail-closed validation
# ---------------------------------------------------------------------------


def test_merge_worker_tarball_imports_valid_receipt_gif_trace_and_controls(tmp_path: Path):
    gif_bytes = b"GIF89a-actual-training"
    trace_bytes = b'{"training_trace": [1, 2]}\n'
    receipt = {
        "candidate_id": "online-gail-frontier",
        "task_id": "seq_rob_push",
        "verdict": "PASS",
        "seed": 0,
        "binding": {"engine_source_sha256": "deadbeef"},
        "artifacts": {
            "goal_gif": "gifs/online-gail-frontier_seq_rob_push.gif",
            "gif_sha256": hashlib.sha256(gif_bytes).hexdigest(),
            "simulator_trace": "traces/online-gail-frontier_seq_rob_push.json",
            "simulator_trace_sha256": hashlib.sha256(trace_bytes).hexdigest(),
            "resolved_recipe": {"batch_size": 1},
            "online_execution": {"max_real_batch": 1, "max_fake_batch": 1},
        },
    }
    controls = {"seq_rob_push": {"oracle": {"verdict": "PASS"}, "zero_delta": {"verdict": "FAIL"}}}
    tar_path = _make_tarball(
        tmp_path / "out.tar.gz",
        {
            "reports/forge/receipts/cuda/online-gail-frontier/seq_rob_push.json": json.dumps(receipt).encode(),
            "reports/forge/gifs/online-gail-frontier_seq_rob_push.gif": gif_bytes,
            "reports/forge/traces/online-gail-frontier_seq_rob_push.json": trace_bytes,
            "colab-controls-result.json": json.dumps(controls).encode(),
            "runs/forge/events.jsonl": b'{"event":"obs"}\n{"event":"done"}\n',
            "shard_manifest.json": b'{"worker":"w1","seed":0,"batch_size":1,"results":[]}\n',
        },
    )
    res = cf.merge_worker_tarball(tmp_path, tar_path)
    assert res["receipts_imported"] == ["reports/forge/receipts/cuda/online-gail-frontier/seq_rob_push.json"]
    assert res["gifs_imported"] == ["reports/forge/gifs/online-gail-frontier_seq_rob_push.gif"]
    assert res["traces_imported"] == ["reports/forge/traces/online-gail-frontier_seq_rob_push.json"]
    assert res["events_lines"] == 2
    assert res["controls_result"] == controls
    assert (tmp_path / "reports/forge/gifs/online-gail-frontier_seq_rob_push.gif").read_bytes() == gif_bytes


@pytest.mark.parametrize(
    ("case_name", "modifier", "err_match"),
    [
        ("bad_gif_sha", lambda r, g: (r, b"corrupted"), "GIF SHA-256 mismatch"),
        ("nonzero_seed", lambda r, g: ({**r, "seed": 42}, g), "seed=0"),
        ("batch_gt_1", lambda r, g: ({**r, "artifacts": {**r["artifacts"], "resolved_recipe": {"batch_size": 8}}}, g), "batch_size=1"),
        ("invalid_verdict", lambda r, g: ({**r, "verdict": "INVALID"}, g), "Refusing to merge INVALID"),
        ("id_path_mismatch", lambda r, g: ({**r, "task_id": "other_task"}, g), "does not match"),
        ("missing_goal_gif_on_pass", lambda r, g: ({**r, "artifacts": {k: v for k, v in r["artifacts"].items() if k not in {"goal_gif", "gif_sha256"}}}, g), "missing required goal_gif and gif_sha256"),
        ("half_specified_gif", lambda r, g: ({**r, "artifacts": {k: v for k, v in r["artifacts"].items() if k != "gif_sha256"}}, g), "missing required goal_gif and gif_sha256"),
        ("half_specified_trace", lambda r, g: ({**r, "artifacts": {**r["artifacts"], "simulator_trace": "traces/only_path.json"}}, g), "half-specified Trace"),
        ("gif_path_traversal", lambda r, g: ({**r, "artifacts": {**r["artifacts"], "goal_gif": "../../secret.txt"}}, g), "Unsafe GIF artifact path"),
        ("gif_abs_path", lambda r, g: ({**r, "artifacts": {**r["artifacts"], "goal_gif": "/etc/passwd"}}, g), "Unsafe GIF artifact path"),
        ("trace_path_traversal", lambda r, g: ({**r, "artifacts": {**r["artifacts"], "simulator_trace": "../../secret.txt", "simulator_trace_sha256": hashlib.sha256(b"x").hexdigest()}}, g), "Unsafe Trace artifact path"),
    ],
)
def test_merge_worker_tarball_fails_closed_without_writing_files(tmp_path: Path, case_name: str, modifier: Any, err_match: str):
    (tmp_path / "secret.txt").write_bytes(b"x")
    gif_bytes = b"GIF89a-good"
    base_receipt = {
        "candidate_id": "online-gail-frontier",
        "task_id": "seq_img_bars",
        "verdict": "PASS",
        "seed": 0,
        "binding": {"engine_source_sha256": "abc"},
        "artifacts": {
            "goal_gif": "gifs/online-gail-frontier_seq_img_bars.gif",
            "gif_sha256": hashlib.sha256(gif_bytes).hexdigest(),
            "resolved_recipe": {"batch_size": 1},
            "online_execution": {"max_real_batch": 1, "max_fake_batch": 1},
        },
    }
    rec, gbytes = modifier(base_receipt, gif_bytes)
    tar_path = _make_tarball(
        tmp_path / f"{case_name}.tar.gz",
        {
            "reports/forge/receipts/cuda/online-gail-frontier/seq_img_bars.json": json.dumps(rec).encode(),
            "reports/forge/gifs/online-gail-frontier_seq_img_bars.gif": gbytes,
        },
    )
    with pytest.raises(ValueError, match=err_match):
        cf.merge_worker_tarball(tmp_path, tar_path)
    assert not (tmp_path / "reports/forge/receipts/cuda/online-gail-frontier/seq_img_bars.json").exists()
    assert not (tmp_path / "reports/forge/gifs/online-gail-frontier_seq_img_bars.gif").exists()


def test_merge_worker_tarball_rejects_symlinks_traversal_and_bad_controls(tmp_path: Path):
    sym_tar = _make_tarball(tmp_path / "sym.tar.gz", {}, symlink=("reports/forge/gifs/evil.gif", "/etc/passwd"))
    with pytest.raises(ValueError, match="Unsafe link"):
        cf.merge_worker_tarball(tmp_path, sym_tar)

    trav_tar = _make_tarball(tmp_path / "trav.tar.gz", {"reports/forge/../../escape.txt": b"x"})
    with pytest.raises(ValueError, match="Unsafe path"):
        cf.merge_worker_tarball(tmp_path, trav_tar)

    bad_ctrl_tar = _make_tarball(
        tmp_path / "bad_ctrl.tar.gz",
        {"colab-controls-result.json": json.dumps({"t1": {"oracle": {"verdict": "FAIL"}, "bad": {"verdict": "FAIL"}}}).encode()},
    )
    with pytest.raises(ValueError, match="expected PASS"):
        cf.merge_worker_tarball(tmp_path, bad_ctrl_tar)


def test_remote_driver_stop_on_invalid_preserves_prior_valid_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """When stop_on_invalid=True hits INVALID on item 2, item 1's valid receipt is packed and merges cleanly."""
    import types

    remote_root = tmp_path / "remote_repo"
    (remote_root / "reports/forge").mkdir(parents=True)
    tar_out = tmp_path / "shard-out.tar.gz"
    manifest_out = tmp_path / "shard_manifest.json"
    hb_out = tmp_path / "hb"
    done_out = tmp_path / "done"

    driver_src = cf.build_remote_driver_script(
        mode="candidates",
        shard_items=[
            {"candidate_id": "online-gail-frontier", "task_id": "seq_img_bars", "batch_size": 1},
            {"candidate_id": "online-gail-frontier", "task_id": "seq_rob_push", "batch_size": 1},
            {"candidate_id": "online-gail-frontier", "task_id": "seq_min_tok", "batch_size": 1},
        ],
        device="cuda",
        view_id=cf.DEFAULT_VIEW,
        worker_name="ps-l4-w1-stoptest",
        tar_remote=str(tar_out),
        seed=0,
        stop_on_invalid=True,
    )
    # Rewrite hardcoded /content paths to tmp_path so we execute the exact generated driver offline.
    patched_src = (
        driver_src
        .replace('Path("/content/ParticleStream")', f"Path({str(remote_root)!r})")
        .replace('Path("/content/forge_heartbeat")', f"Path({str(hb_out)!r})")
        .replace('Path("/content/forge_job.done")', f"Path({str(done_out)!r})")
        .replace('Path("/content/shard_manifest.json")', f"Path({str(manifest_out)!r})")
        .replace('Path("/content/watchdog.log")', f"Path({str(tmp_path / 'watchdog.log')!r})")
    )

    class DriverWorkspace:
        def __init__(self, root: Path, *, registry: Any = None) -> None:
            self.root = root
            self.reports_dir = root / "reports/forge"

        def validate(self) -> dict[str, Any]:
            return {"status": "valid"}

        def load_tasks(self) -> dict[str, FakeTask]:
            return {
                "seq_img_bars": FakeTask("seq_img_bars", batch_size=1),
                "seq_rob_push": FakeTask("seq_rob_push", batch_size=1),
                "seq_min_tok": FakeTask("seq_min_tok", batch_size=1),
            }

        def run_task(self, cid: str, tid: str, *, device: str = "cuda", seed: int = 0) -> dict[str, Any]:
            assert seed == 0
            if tid == "seq_img_bars":
                rpath = _write_receipt_and_gif(self.reports_dir, cid, tid, device=device, verdict="PASS")
                return json.loads(rpath.read_text(encoding="utf-8"))
            if tid == "seq_rob_push":
                rpath = _write_receipt_and_gif(self.reports_dir, cid, tid, device=device, verdict="INVALID")
                return json.loads(rpath.read_text(encoding="utf-8"))
            raise AssertionError("driver must stop after INVALID before item 3")

    fake_tiers = types.ModuleType("particlegan_forge.tiers")
    fake_tiers.resolve_device = lambda d: "cuda" if d != "cpu" else "cpu"
    fake_forge = types.ModuleType("particlestream.forge")
    fake_forge.StreamWorkspace = DriverWorkspace
    fake_refresh = types.ModuleType("particlestream.refresh")
    fake_refresh.validate_controls = lambda _t: {}
    fake_suite = types.ModuleType("particlestream.suite")
    fake_suite.REGISTRY = object()

    monkeypatch.setitem(__import__("sys").modules, "particlegan_forge.tiers", fake_tiers)
    monkeypatch.setitem(__import__("sys").modules, "particlestream.forge", fake_forge)
    monkeypatch.setitem(__import__("sys").modules, "particlestream.refresh", fake_refresh)
    monkeypatch.setitem(__import__("sys").modules, "particlestream.suite", fake_suite)

    ns: dict[str, Any] = {"__name__": "test_driver"}
    exec(compile(patched_src, "<driver>", "exec"), ns)
    rc = ns["main"]()
    assert rc == 2

    local_root = tmp_path / "local_repo"
    merged = cf.merge_worker_tarball(local_root, tar_out, allow_invalid=False)
    assert merged["receipts_imported"] == ["reports/forge/receipts/cuda/online-gail-frontier/seq_img_bars.json"]
    assert merged["gifs_imported"] == ["reports/forge/gifs/online-gail-frontier_seq_img_bars.gif"]
    assert not (local_root / "reports/forge/receipts/cuda/online-gail-frontier/seq_rob_push.json").exists()
    assert [r["verdict"] for r in merged["shard_manifest"]["results"]] == ["PASS", "INVALID"]


# ---------------------------------------------------------------------------
# 6. Reap, JSONL events, and mocked 2-worker execution
# ---------------------------------------------------------------------------


def test_reap_sessions_parses_default_isolated_and_orphans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    w1_cfg = tmp_path / "runs/forge/colab/worker-1/sessions.json"
    w1_cfg.parent.mkdir(parents=True)
    w1_cfg.write_text(json.dumps({"ps-l4-w1-abc": {"name": "ps-l4-w1-abc", "endpoint": "m-s-iso1"}}), encoding="utf-8")
    w2_cfg = tmp_path / "runs/forge/colab/worker-2/sessions.json"
    w2_cfg.parent.mkdir(parents=True)
    w2_cfg.write_text(json.dumps({"sessions": {"ps-l4-w2-stale": {"endpoint": "m-s-stale"}}}), encoding="utf-8")

    sessions_stdout = "\n".join(
        [
            "[colab] Active sessions:",
            "[default-sess] m-s-def1 | Hardware: L4",
            "[?] m-s-iso1 | Hardware: L4",
            "[?] m-s-orphan99 | Hardware: T4",
        ]
    )
    stopped_cmds: list[list[str]] = []

    def _fake_retry(cmd: list[str], **_kwargs: Any) -> tuple[int, str]:
        if cmd[:2] == ["colab", "sessions"]:
            return 0, sessions_stdout
        stopped_cmds.append(cmd)
        return 0, "stopped"

    monkeypatch.setattr(cf, "_run_colab_retry", _fake_retry)

    dry = cf.reap_sessions(tmp_path, dry_run=True)
    assert len(dry["targets"]) == 2
    assert dry["stopped"] == []
    assert dry["unmatched_orphans"] == ["m-s-orphan99"]
    assert stopped_cmds == []

    live = cf.reap_sessions(tmp_path, dry_run=False)
    assert len(live["stopped"]) == 2
    assert live["failed"] == []
    assert any("--config" in cmd and "ps-l4-w1-abc" in cmd for cmd in stopped_cmds)
    assert ["colab", "stop", "-s", "default-sess"] in stopped_cmds


def test_execute_plan_mocked_two_workers_merges_and_tears_down(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _sample_workspace(tmp_path)
    plan = cf.build_plan(
        tmp_path,
        mode="tasks",
        tasks=["seq_rob_push"],
        scope="frontier",
        workers=2,
        gpu="L4",
        run_id="mock-run-01",
        workspace=ws,
    )
    assert plan["workers_planned"] == 2
    stopped_workers: list[str] = []

    class MockWorker:
        def __init__(self, *, shard: dict[str, Any], run_dir: Path, **_kwargs: Any) -> None:
            self.shard = shard
            self.worker_name = shard["worker_name"]
            self.run_dir = run_dir

        def start(self) -> None:
            pass

        def run_shard(self, **_kwargs: Any) -> dict[str, Any]:
            item = self.shard["items"][0]
            cid, tid = item["candidate_id"], item["task_id"]
            gif_bytes = f"GIF89a-{cid}".encode()
            rec = {
                "candidate_id": cid,
                "task_id": tid,
                "verdict": "PASS",
                "seed": 0,
                "binding": {"engine_source_sha256": "abc"},
                "artifacts": {
                    "goal_gif": f"gifs/{cid}_{tid}.gif",
                    "gif_sha256": hashlib.sha256(gif_bytes).hexdigest(),
                    "resolved_recipe": {"batch_size": 1},
                    "online_execution": {"max_real_batch": 1, "max_fake_batch": 1},
                },
            }
            tar_path = _make_tarball(
                self.run_dir / f"{self.worker_name}-out.tar.gz",
                {
                    f"reports/forge/receipts/cuda/{cid}/{tid}.json": json.dumps(rec).encode(),
                    f"reports/forge/gifs/{cid}_{tid}.gif": gif_bytes,
                },
            )
            return {"worker_name": self.worker_name, "gpu": "L4", "item_count": 1, "run_rc": 0, "download_rc": 0, "tarball": str(tar_path), "elapsed_seconds": 1.2}

        def stop(self) -> None:
            stopped_workers.append(self.worker_name)

    monkeypatch.setattr(cf, "ColabWorker", MockWorker)
    monkeypatch.setattr(cf, "prepare_branch_sync", lambda _r, _d: {"sha": "c" * 40, "pushed": True, "bundle_path": None, "overlay_path": None, "dirty_file_count": 0})
    monkeypatch.setattr(cf, "_load_workspace", lambda _r: ws)

    summary = cf.execute_plan(tmp_path, plan, stagger_seconds=0.0, compile_reports=True)
    assert summary["errors"] == []
    assert len(summary["results"]) == 2
    assert len(summary["merged"]) == 2
    assert len(stopped_workers) == 2
    assert ws.compile_calls == [(cf.DEFAULT_VIEW, "cuda")]
    events = [json.loads(line) for line in (tmp_path / "runs/forge/colab/events.jsonl").read_text(encoding="utf-8").splitlines()]
    event_names = [e["event"] for e in events]
    assert "plan_started" in event_names and "plan_completed" in event_names
    assert event_names.count("worker_ingested") == 2
    assert (tmp_path / "reports/forge/receipts/cuda/online-gail-frontier/seq_rob_push.json").is_file()
    assert (tmp_path / "reports/forge/receipts/cuda/online-bcap-adam/seq_rob_push.json").is_file()


def test_execute_plan_tears_down_worker_even_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _sample_workspace(tmp_path)
    plan = cf.build_plan(
        tmp_path,
        mode="tasks",
        tasks=["seq_rob_push"],
        scope="frontier",
        workers=2,
        gpu="L4",
        run_id="mock-err-01",
        workspace=ws,
    )
    stopped: list[str] = []

    class FailingWorker:
        def __init__(self, *, shard: dict[str, Any], **_kwargs: Any) -> None:
            self.worker_name = shard["worker_name"]

        def start(self) -> None:
            raise RuntimeError("simulated colab boot failure")

        def stop(self) -> None:
            stopped.append(self.worker_name)

    monkeypatch.setattr(cf, "ColabWorker", FailingWorker)
    monkeypatch.setattr(cf, "prepare_branch_sync", lambda _r, _d: {"sha": "d" * 40, "pushed": True, "bundle_path": None, "overlay_path": None, "dirty_file_count": 0})
    summary = cf.execute_plan(tmp_path, plan, stagger_seconds=0.0)
    assert len(summary["errors"]) == 2
    assert len(stopped) == 2
    events = [json.loads(line) for line in (tmp_path / "runs/forge/colab/events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(1 for e in events if e["event"] == "worker_error") == 2
