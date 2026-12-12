"""End-to-end tests for Forge v2 unified CLI, validation, and integrated reporting."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from particlestream.forge import StreamWorkspace, main
from particlestream.suite import REGISTRY


ROOT = Path(__file__).resolve().parents[1]


def _copy_full_workspace(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "configs/forge", tmp_path / "configs/forge")
    (tmp_path / "docs").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "docs/theory.md", tmp_path / "docs/theory.md")
    if (ROOT / "docs/theory-learnings.md").is_file():
        shutil.copyfile(ROOT / "docs/theory-learnings.md", tmp_path / "docs/theory-learnings.md")
    shutil.copytree(ROOT / "ops/hf_space", tmp_path / "ops/hf_space")
    return tmp_path


def test_validate_runs_theory_audit_and_rejects_broken_graph(tmp_path: Path, capsys):
    ws_root = _copy_full_workspace(tmp_path)

    # Clean workspace passes validate and surfaces theory_audit summary counts.
    assert main(["--root", str(ws_root), "validate"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "valid"
    assert payload["theory_audit"]["ok"] is True
    assert payload["theory_audit"]["capabilities"] == 19
    assert payload["theory_audit"]["theories"] == 8
    assert payload["theory_audit"]["error_count"] == 0

    # Injecting mechanism bleed into capabilities.json must fail StreamWorkspace.validate().
    caps_path = ws_root / "configs/forge/capabilities.json"
    caps_doc = json.loads(caps_path.read_text(encoding="utf-8"))
    caps_doc["capabilities"][0]["description"] += " using bcap and gail optimizer"
    caps_path.write_text(json.dumps(caps_doc, indent=2) + "\n", encoding="utf-8")

    assert main(["--root", str(ws_root), "validate"]) == 2
    err = capsys.readouterr().err
    assert "theory graph audit failed" in err
    assert "mechanism_bleed" in err


def test_theory_audit_and_matrix_cli(tmp_path: Path, capsys):
    assert main(["--root", str(ROOT), "theory", "audit", "--json"]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["ok"] is True
    assert audit["summary"]["error_count"] == 0
    assert audit["summary"]["capabilities"] == 19

    # Human-readable audit succeeds when ok=True.
    assert main(["--root", str(ROOT), "theory", "audit"]) == 0
    text = capsys.readouterr().out
    assert "Theory audit: OK" in text

    # --strict succeeds when all five gap lists are closed on ROOT.
    assert main(["--root", str(ROOT), "theory", "audit", "--strict"]) == 0
    assert "Theory audit: OK" in capsys.readouterr().out

    # --strict fails with exit code 2 when an open research gap exists.
    ws_root = _copy_full_workspace(tmp_path)
    theory_path = ws_root / "configs/forge/theory.json"
    theory_doc = json.loads(theory_path.read_text(encoding="utf-8"))
    theory_doc["theories"][0]["status"] = "contested"
    theory_path.write_text(json.dumps(theory_doc, indent=2) + "\n", encoding="utf-8")
    assert main(["--root", str(ws_root), "theory", "audit", "--strict"]) == 2
    assert "Theory audit: OK" in capsys.readouterr().out

    # Matrix in both JSON and Markdown forms.
    assert main(["--root", str(ROOT), "theory", "matrix", "--json"]) == 0
    matrix = json.loads(capsys.readouterr().out)
    assert len(matrix["capabilities"]) == 19
    assert "GAIL-BCAP" in matrix["families"]

    assert main(["--root", str(ROOT), "theory", "matrix"]) == 0
    md = capsys.readouterr().out
    assert "## Capability Matrix" in md
    assert "| Capability | Isolating tasks |" in md


def test_discover_backlog_and_loop_cli(tmp_path: Path, capsys):
    ws_root = _copy_full_workspace(tmp_path)

    # Backlog JSON + filtering + Markdown.
    assert main(["--root", str(ws_root), "discover", "backlog", "--loop", "all", "--limit", "5", "--json"]) == 0
    backlog = json.loads(capsys.readouterr().out)
    assert backlog["total_items"] >= 1
    assert len(backlog["items"]) <= 5

    assert main(["--root", str(ws_root), "discover", "backlog", "--loop", "experiment"]) == 0
    assert "Discovery Backlog" in capsys.readouterr().out

    # Prompt accepts both positional loop_type and --loop flag.
    assert main(["--root", str(ws_root), "loop", "prompt", "experiment", "--json"]) == 0
    packet_pos = json.loads(capsys.readouterr().out)
    assert packet_pos["loop_type"] == "experiment"
    assert "batch_size=1" in packet_pos["prompt_markdown"]

    assert main(["--root", str(ws_root), "loop", "prompt", "--loop", "theory"]) == 0
    prompt_md = capsys.readouterr().out
    assert "Protocol seed is 0" in prompt_md
    assert "docs/theory.md" in prompt_md

    # Conflicting positional vs --loop fails cleanly with exit code 2.
    assert main(["--root", str(ws_root), "loop", "prompt", "experiment", "--loop", "theory"]) == 2
    assert "conflicting loop types" in capsys.readouterr().err

    # Log event + summarize history.
    assert main([
        "--root", str(ws_root), "loop", "log",
        "--loop-type", "hill_climb",
        "--action", "plan_study",
        "--target", "predict_nonprehensile_intermittent_contact_pushing",
        "--status", "discovered",
        "--study-id", "frontier-contact-push-regime",
        "--summary", "Opened contact push hill-climb study",
        "--artifacts", "configs/forge/studies/frontier-contact-push-regime.json,reports/forge/THEORY_HUB.md",
    ]) == 0
    event = json.loads(capsys.readouterr().out)
    assert event["loop_type"] == "hill_climb"
    assert event["study_id"] == "frontier-contact-push-regime"
    assert len(event["artifacts"]) == 2
    assert (ws_root / "runs/forge/loop-events.jsonl").is_file()

    assert main([
        "--root", str(ws_root), "loop", "log",
        "--loop", "hill_climb",
        "--action", "verify_control",
        "--target", "predict_nonprehensile_intermittent_contact_pushing",
        "--status", "audited",
        "--study", "frontier-contact-push-regime",
        "--summary", "Verified singular --artifact playbook syntax",
        "--artifact", "reports/forge/THEORY_HUB.md",
    ]) == 0
    event2 = json.loads(capsys.readouterr().out)
    assert event2["artifacts"] == ["reports/forge/THEORY_HUB.md"]

    assert main(["--root", str(ws_root), "loop", "history", "--limit", "5", "--json"]) == 0
    hist = json.loads(capsys.readouterr().out)
    assert hist["total_events"] == 2
    assert hist["funnel"]["discovered"] == 1
    assert hist["funnel"]["audited"] == 1

    assert main(["--root", str(ws_root), "loop", "history"]) == 0
    assert "Loop History" in capsys.readouterr().out


def test_study_cli_lifecycle(tmp_path: Path, capsys):
    ws_root = _copy_full_workspace(tmp_path)

    # List seeded studies.
    assert main(["--root", str(ws_root), "study", "list", "--json"]) == 0
    studies = json.loads(capsys.readouterr().out)
    assert len(studies) >= 2

    assert main(["--root", str(ws_root), "study", "list"]) == 0
    assert "frontier-contact-push-regime" in capsys.readouterr().out

    # Show existing study.
    assert main(["--root", str(ws_root), "study", "show", "frontier-contact-push-regime", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["id"] == "frontier-contact-push-regime"

    # Create a new preregistered study card.
    assert main([
        "--root", str(ws_root), "study", "new",
        "--id", "cli-smoke-study",
        "--title", "CLI Smoke Study",
        "--loop-type", "hill_climb",
        "--candidate", "online-gail-bcap-kinematic-equivariant",
        "--control", "online-gail-bcap-dirichlet-sobolev",
        "--target-capabilities", "predict_high_dof_articulated_kinematics",
        "--target-tasks", "seq_robotics_hand_reach",
        "--hypothesis", "Higher latent precision improves articulated fingertip motion tracking.",
        "--prediction", "HandReach delta RMSE drops below 5 mm under batch_size=1.",
        "--falsifier", "HandReach RMSE remains above 5 mm or any Tier 1 task regresses.",
        "--competing-explanation", "Action encoding noise dominates regardless of prior precision.",
    ]) == 0
    created = json.loads(capsys.readouterr().out)
    assert created["study"]["id"] == "cli-smoke-study"
    assert created["study"]["protocol"] == {"batch_size": 1, "seed": 0, "replay_policy": "none"}

    # Freeze readout on the newly created study.
    assert main([
        "--root", str(ws_root), "study", "readout", "cli-smoke-study",
        "--status", "inconclusive",
        "--conclusion", "Smoke readout recorded cleanly without altering hypothesis.",
        "--comparison", "Delta RMSE unchanged on synthetic smoke check.",
        "--next-action", "Run 2-worker Colab sweep on particlegan 0.18.0.",
        "--receipt-refs", "reports/forge/receipts/cuda/online-gail-bcap-kinematic-equivariant/seq_robotics_hand_reach.json",
        "--json",
    ]) == 0
    updated = json.loads(capsys.readouterr().out)
    assert updated["status"] == "inconclusive"
    assert updated["readout"]["conclusion"].startswith("Smoke readout")
    assert updated["hypothesis"] == "Higher latent precision improves articulated fingertip motion tracking."


def test_publish_cli_dry_run_with_deploy_space_and_mocked_verify(tmp_path: Path, capsys, monkeypatch):
    ws_root = _copy_full_workspace(tmp_path)

    # Offline dry-run + Static Space validation (zero network calls).
    assert main([
        "--root", str(ws_root), "publish",
        "--dry-run", "--no-media", "--deploy-space", "--verify",
        "--repo", "HyperGAN/particlestream-forge-evidence",
        "--space-repo", "HyperGAN/particlestream-leaderboard",
    ]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dataset"]["dry_run"] is True
    assert out["dataset"]["repo"] == "HyperGAN/particlestream-forge-evidence"
    assert out["space"]["dry_run"] is True
    assert out["space"]["space_id"] == "HyperGAN/particlestream-leaderboard"
    assert out["space"]["file_count"] == 4
    assert out["verification"] == {"skipped": True, "reason": "dry_run"}

    # Mocked non-dry-run path exercises verify_hf_surfaces wiring cleanly without network.
    import particlestream.hf_publish as hf_publish

    monkeypatch.setattr(
        hf_publish,
        "publish_hf_dataset",
        lambda root, **kwargs: {
            "repo": kwargs["repo_id"],
            "dry_run": False,
            "hf_revision": "a" * 40,
        },
    )
    monkeypatch.setattr(
        hf_publish,
        "verify_hf_surfaces",
        lambda **kwargs: {"ok": True, "dataset_repo": kwargs["dataset_repo"], "space_repo": kwargs["space_repo"], "revision": kwargs["revision"]},
    )
    assert main([
        "--root", str(ws_root), "publish", "--no-media", "--verify",
        "--repo", "HyperGAN/particlestream-forge-evidence",
        "--space-repo", "HyperGAN/particlestream-leaderboard",
    ]) == 0
    live_out = json.loads(capsys.readouterr().out)
    assert live_out["verification"]["ok"] is True
    assert live_out["verification"]["revision"] == "a" * 40

    # Non-dry-run publish --verify must exit non-zero when verification fails.
    monkeypatch.setattr(
        hf_publish,
        "verify_hf_surfaces",
        lambda **kwargs: {"ok": False, "errors": ["space 404"]},
    )
    assert main([
        "--root", str(ws_root), "publish", "--no-media", "--verify",
        "--repo", "HyperGAN/particlestream-forge-evidence",
        "--space-repo", "HyperGAN/particlestream-leaderboard",
    ]) == 2
    failed_out = json.loads(capsys.readouterr().out)
    assert failed_out["verification"]["ok"] is False


def test_compile_reports_embeds_capability_matrix_and_writes_theory_hub(tmp_path: Path):
    ws_root = _copy_full_workspace(tmp_path)
    workspace = StreamWorkspace(ws_root, registry=REGISTRY)
    paths = workspace.compile_reports(view_id="single_stream_stability", device="cpu")

    inventory_path = Path(paths["leaderboard"])
    assert inventory_path.name == "technique-inventory.md"
    assert not (workspace.reports_dir / "leaderboard.md").exists()

    theory_hub_path = Path(paths["theory_hub"])
    assert theory_hub_path == workspace.reports_dir / "THEORY_HUB.md"
    assert theory_hub_path.is_file()

    inventory_text = inventory_path.read_text(encoding="utf-8")
    assert "## Capability Matrix" in inventory_text
    assert "## Theory Alignment & Open Discovery Gaps" in inventory_text
    assert "[Theory Hub](THEORY_HUB.md)" in inventory_text
    assert "sustain_multi_step_closed_loop_physical_rollout" in inventory_text

    hub_text = theory_hub_path.read_text(encoding="utf-8")
    assert "# ParticleStream Theory, Capability & Experiment Hub" in hub_text
    assert "## Cross-Cutting Principles" in hub_text
    assert "## Modular Theories" in hub_text
    assert "## Problem-Side Capabilities & Gate Witnesses" in hub_text
    assert "## Open Research & Discovery Gaps" in hub_text
    assert "## Capability Matrix" in hub_text
