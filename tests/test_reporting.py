"""Generated links preserve exact recipes, current evidence and historical scope."""
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil

import pytest

from particlestream.family_documentation import validate_family_documentation
from particlestream.forge import StreamWorkspace
from particlestream.online import validate_execution_policy
from particlestream.reporting import METHODS, compile_linked_reports
from particlestream.suite import ALL_TASKS, REGISTRY


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workspace(tmp_path):
    shutil.copytree(ROOT / "configs/forge", tmp_path / "configs/forge")
    return StreamWorkspace(tmp_path, registry=REGISTRY)


def test_every_technique_recipe_and_count_link_reaches_its_generated_section(workspace):
    declarations = workspace.load_candidates()
    expected_families = len({c.technique for c in declarations.values()})
    expected_online = 0
    expected_historical = 0
    for candidate in declarations.values():
        try:
            validate_execution_policy(candidate)
        except ValueError:
            expected_historical += 1
        else:
            expected_online += 1
    assert expected_families in (9, 10)
    assert expected_online in (50, 53, 55, 56, 58, 59)
    assert expected_historical == 14

    families = compile_linked_reports(workspace, view_id="single_stream_stability", device="cpu")
    assert len(families) == expected_families
    inventory = workspace.reports_dir / "technique-inventory.md"
    text = inventory.read_text()
    active = text.split("## All executable recipes\n", 1)[1].split("## Stretch experiments", 1)[0]
    historical = text.split("## Historical declarations\n", 1)[1].split("## Per-Task Breakdown", 1)[0]
    assert active.count("| `INCOMPLETE` |") == expected_online
    assert historical.count("| READ_ONLY |") == expected_historical
    assert "`stream-bcap-adam`" not in active
    assert "[0/10*]" in active and f"0/{len(ALL_TASKS)}" in active
    assert not (workspace.reports_dir / "leaderboard.md").exists()
    validated_docs = validate_family_documentation(ROOT)
    assert len(validated_docs) == 10
    assert len(METHODS) == 10
    assert "CausalContraction-GAN" in validated_docs
    assert "CausalContraction-GAN" in METHODS
    assert set(validated_docs) == set(METHODS)
    for family_path in map(Path, families):
        family_text = family_path.read_text()
        assert family_text.startswith("<!-- Generated Forge family report -->\n"), family_path
        assert f"ParticleGAN/Forge {version('particlegan')} generated this report." in family_text
        assert (
            family_text.index("## Technique overview")
            < family_text.index("## Mathematical formulation")
            < family_text.index("$$")
            < family_text.index("## Simplified pseudocode")
            < family_text.index("## Training details")
            < family_text.index("## Configuration differences")
            < family_text.index("## Refresh")
            < family_text.index("## References")
        ), family_path
        assert "## Simplified pseudocode\n\n```text\n" in family_text, family_path
        assert "| Parameter-gradient clipping |" in family_text, family_path
        assert "<summary>Implementation and recipe sources</summary>" in family_text, family_path
        fence_lines = [line for line in family_text.splitlines() if line == "$$"]
        assert len(fence_lines) >= 4 and len(fence_lines) % 2 == 0, family_path
    documents = [inventory, *map(Path, families)]
    checked = 0
    for document in documents:
        for target in re.findall(r"\]\(([^)]+)\)", document.read_text()):
            path, _, fragment = target.partition("#")
            if path.endswith(".md") and fragment:
                destination = (document.parent / path).resolve()
                assert destination.is_file(), (document, target)
                assert f'<a id="{fragment}"></a>' in destination.read_text(), (document, target)
                checked += 1
    assert checked > 1000


def test_representative_is_one_complete_recipe_and_stretch_passes_do_not_qualify(workspace, monkeypatch):
    original = workspace.qualify
    partial = "online-bcap-adam"
    complete = "online-bcap-balanced"

    def qualify(candidate_id, *args, **kwargs):
        result = deepcopy(original(candidate_id, *args, **kwargs))
        if candidate_id not in {partial, complete}:
            return result
        required_index = 0
        for tier in result["tiers"].values():
            for outcome in tier["tasks"].values():
                if outcome["importance"] == "required":
                    required_index += 1
                    if candidate_id == complete:
                        outcome["status"] = "PASS" if required_index == 1 else "FAIL"
                    elif required_index < 10:
                        outcome["status"] = "PASS"
                else:
                    outcome["status"] = "PASS"
        result["status"] = "FAIL"
        return result

    monkeypatch.setattr(workspace, "qualify", qualify)
    compile_linked_reports(workspace, view_id="single_stream_stability", device="cpu")
    text = (workspace.reports_dir / "technique-inventory.md").read_text()
    representatives = text.split("## Representative recipes\n", 1)[1].split("## All executable recipes", 1)[0]
    assert f"`{complete}`" in representatives
    assert f"`{partial}`" not in representatives
    assert "No measured recipe currently qualifies" in text
    details = (workspace.reports_dir / "families/bcap.md").read_text()
    assert "### Configuration delta from parent" in details
    assert "`memory_policy.replay_policy`" in details
    assert "every one of the last five checks must pass" in details
    assert "Historical, read-only" in details


def test_refresh_progress_is_dated_and_does_not_hide_missing_source_bound_results(workspace):
    audit = {"device": "cpu", "started_at": "2026-11-07T10:00:00+00:00", "completed_at": None,
             "planned_runs": 600, "runs": {"one": {}},
             "controls": {"task": {"oracle": {"verdict": "PASS"}, "broken": {"verdict": "FAIL"}}}}
    workspace.reports_dir.mkdir(parents=True, exist_ok=True)
    (workspace.reports_dir / "refresh-audit.json").write_text(json.dumps(audit))
    compile_linked_reports(workspace, view_id="single_stream_stability", device="cpu")
    text = (workspace.reports_dir / "technique-inventory.md").read_text()
    assert "in progress, 1/600 runs recorded" in text
    assert audit["started_at"] in text
    assert "1 oracle PASS, 1 destructive FAIL" in text
    assert "`INCOMPLETE`" in text and f"0/{len(ALL_TASKS)}" in text
