"""Installed-wheel compatibility and preservation across ParticleGAN upgrades."""
from importlib.metadata import distribution
import json
from pathlib import Path
import shutil
import tomllib

import particlegan
import particlegan_forge
from particlegan_forge import CandidateSpec, TierSpec, TierView
from particlegan_forge.tiers import engine_source_digest
import pytest

import particlestream
from particlestream import DEFAULT_FORGE_CANDIDATE, PURE_ADVERSARIAL_FORGE_CANDIDATE
from particlestream.forge import _build_parser, main
from particlestream.tier1 import PRIMARY_VIEW, TIER1_TASKS, bootstrap_workspace
from tests._artifact_check import assert_manifest_entry_verified


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/forge/cohorts/particlegan-0.9.6-view5"


def test_cli_reports_installed_package_and_engine_versions(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == (
        f"ParticleStream {particlestream.__version__} (ParticleGAN {distribution('particlegan').version})"
    )


def test_both_public_namespaces_come_from_the_pinned_wheel():
    wheel = distribution("particlegan")
    parts = tuple(int(p) for p in wheel.version.split(".")[:3])
    assert (0, 20, 0) <= parts < (0, 21, 0), wheel.version
    direct_url = wheel.read_text("direct_url.json")
    editable_root = None
    if direct_url:
        info = json.loads(direct_url)
        if info.get("dir_info", {}).get("editable") and info.get("url", "").startswith("file://"):
            editable_root = Path(info["url"].removeprefix("file://")).resolve()
    for module in (particlegan, particlegan_forge):
        actual = Path(module.__file__).resolve()
        if editable_root is not None:
            assert actual == (editable_root / module.__name__ / "__init__.py").resolve()
        else:
            expected = wheel.locate_file(f"{module.__name__}/__init__.py").resolve()
            assert actual == expected


def test_pyproject_and_hf_optional_dependencies():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    deps = pyproject["project"]["dependencies"]
    assert "particlegan>=0.20.0,<0.21" in deps
    assert "torch>=2.13,<3" in deps
    hf_deps = pyproject["project"]["optional-dependencies"]["hf"]
    assert any(d.startswith("huggingface_hub") for d in hf_deps)
    assert any(d.startswith("pyarrow") for d in hf_deps)
    import huggingface_hub
    import pyarrow
    assert huggingface_hub.__version__
    assert pyarrow.__version__


def test_pre_upgrade_qualification_evidence_is_preserved():
    manifest = json.loads((ARCHIVE / "manifest.json").read_text())
    assert len(manifest) == 17
    for relative, digest in manifest.items():
        assert_manifest_entry_verified(ROOT, relative, digest)


def test_unchanged_recipe_requires_fresh_engine_bound_receipts(tmp_path):
    workspace = bootstrap_workspace(tmp_path)
    candidate = "online-feature-prior-bce"
    workspace.register_candidate(CandidateSpec.from_dict(json.loads(
        (ROOT / f"configs/forge/ideas/{candidate}.json").read_text())))
    source = ARCHIVE / "receipts/cuda" / candidate
    target = workspace.reports_dir / "receipts/cuda" / candidate
    shutil.copytree(source, target)
    result = workspace.qualify(candidate, PRIMARY_VIEW.id, device="cuda")
    assert result["eligible"] is False
    archived_tasks = {p.stem for p in source.glob("*.json")}
    for tier in result["tiers"].values():
        for task_id, outcome in tier["tasks"].items():
            assert outcome["status"] == "NOT_RUN"
            if task_id in archived_tasks:
                assert "engine_source_sha256" in outcome["reason"]
            else:
                assert outcome["reason"] == "no receipt"
    for receipt in source.glob("*.json"):
        binding = json.loads(receipt.read_text())["binding"]
        assert binding["engine_source_sha256"] != engine_source_digest()


def test_archived_097_receipts_cannot_qualify_against_the_current_engine(tmp_path):
    from particlestream import suite

    workspace = suite.bootstrap_workspace(tmp_path)
    candidate = "online-feature-prior-bce"
    source = ROOT / "reports/forge/cohorts/robotics-affine-v1/reports/forge/receipts/cuda" / candidate
    target = workspace.reports_dir / "receipts/cuda" / candidate
    shutil.copytree(source, target)
    result = workspace.qualify(candidate, suite.PRIMARY_VIEW.id, device="cuda")
    for task_id in ("seq_robotics_fetch_reach", "seq_robotics_fetch_push"):
        receipt = json.loads((target / f"{task_id}.json").read_text())
        assert receipt["artifacts"]["particlegan_version"] == "0.9.7"
        assert receipt["binding"]["engine_source_sha256"] != engine_source_digest()
        outcome = result["tiers"][2]["tasks"][task_id]
        assert outcome["status"] == "NOT_RUN"
        assert "engine_source_sha256" in outcome["reason"]


def test_stretch_reporting_preserves_the_project_workspace_contract(tmp_path):
    workspace = bootstrap_workspace(tmp_path)
    view = TierView.from_tiers(
        id="upgrade_stretch", goal="upgrade_stretch",
        tiers=[TierSpec(tier=1, required=[TIER1_TASKS[0].id],
                        stretch=[TIER1_TASKS[1].id])],
    )
    workspace.register_view(view)
    result = workspace.qualify("online-bcap-adam", view.id)
    assert result["eligible"] is False
    tier = result["tiers"][1]
    assert tier["required_total"] == tier["stretch_total"] == 1
    paths = workspace.compile_reports(view_id=view.id)
    leaderboard = Path(paths["leaderboard"])
    assert leaderboard.name == "technique-inventory.md"
    assert not (workspace.reports_dir / "leaderboard.md").exists()
    content = leaderboard.read_text()
    assert "## Stretch experiments" in content
    assert "Tier 1 stretch" in content and "Total stretch" in content
    assert all(a.importance == "required" for a in workspace.load_views()[PRIMARY_VIEW.id].assignments)


def test_forge_cli_defaults_to_v4_hybrid_winner():
    parser = _build_parser()
    assert DEFAULT_FORGE_CANDIDATE == "online-causal-contraction-v4-hybrid"
    assert PURE_ADVERSARIAL_FORGE_CANDIDATE == "online-causal-contraction-v22-rls-v5-pure"

    for cmd in ("core", "robotics", "rollout", "run"):
        parsed = parser.parse_args([cmd])
        assert parsed.candidate == DEFAULT_FORGE_CANDIDATE, f"{cmd} defaulted to {parsed.candidate!r}"

    # Explicit overrides remain supported on every subcommand.
    assert parser.parse_args(["run", PURE_ADVERSARIAL_FORGE_CANDIDATE]).candidate == PURE_ADVERSARIAL_FORGE_CANDIDATE
    assert parser.parse_args(["core", "--candidate", "online-feature-prior-bce"]).candidate == "online-feature-prior-bce"
    assert parser.parse_args(["robotics", "--candidate", PURE_ADVERSARIAL_FORGE_CANDIDATE]).candidate == PURE_ADVERSARIAL_FORGE_CANDIDATE
    assert parser.parse_args(["rollout", "--candidate", PURE_ADVERSARIAL_FORGE_CANDIDATE]).candidate == PURE_ADVERSARIAL_FORGE_CANDIDATE
