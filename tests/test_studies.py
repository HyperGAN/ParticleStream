"""Tests for particlestream.studies frozen study cards and readouts."""
from __future__ import annotations

from pathlib import Path

import pytest

from particlestream.studies import (
    STUDY_SCHEMA,
    create_study,
    list_studies,
    load_study,
    record_readout,
)
from particlestream.theory_graph import (
    load_capabilities,
    load_task_capability_bindings,
    load_theory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_fields(**overrides) -> dict:
    base = {
        "id": "contact-push-boundary-v1",
        "title": "Test Contact Boundary Partitioning on FetchPush",
        "loop_type": "hill_climb",
        "candidate": "online-contact-partition-v1",
        "control": "online-gail-bcap-kinematic-equivariant",
        "target_capabilities": ["predict_nonprehensile_intermittent_contact_pushing"],
        "target_theories": ["hybrid-contact-regime-switching"],
        "target_tasks": ["seq_robotics_fetch_push"],
        "hypothesis": "Separating free-space and contact-active local regimes reduces object RMSE.",
        "prediction": "seq_robotics_fetch_push reaches <= 5 mm RMSE with 5/5 terminal passes.",
        "falsifier": "Object RMSE stays > 5 mm or any of the 18 passing tasks regresses.",
        "competing_explanation": "Failure is caused by 480-step sample starvation rather than regime smoothness.",
    }
    base.update(overrides)
    return base


def test_real_repo_seeded_studies_are_valid_and_graph_aligned():
    studies = list_studies(REPO_ROOT)
    assert len(studies) >= 2
    ids = {s["id"] for s in studies}
    assert "frontier-contact-push-regime" in ids
    assert "frontier-high-dof-hand-reach-diagnosis" in ids

    cap_ids = {c["id"] for c in load_capabilities(REPO_ROOT)["capabilities"]}
    theory_ids = {t["id"] for t in load_theory(REPO_ROOT)["theories"]}
    task_ids = set(load_task_capability_bindings(REPO_ROOT))

    for study in studies:
        assert study["schema"] == STUDY_SCHEMA
        assert study["protocol"] == {"batch_size": 1, "seed": 0, "replay_policy": "none"}
        assert set(study["target_capabilities"]).issubset(cap_ids)
        assert set(study["target_theories"]).issubset(theory_ids)
        assert set(study["target_tasks"]).issubset(task_ids)


def test_create_load_list_and_readout_round_trip(tmp_path: Path):
    path = create_study(tmp_path, **_sample_fields())
    assert path == (tmp_path / "configs/forge/studies/contact-push-boundary-v1.json").resolve()

    loaded = load_study(tmp_path, "contact-push-boundary-v1")
    assert loaded["schema"] == STUDY_SCHEMA
    assert loaded["status"] == "planned"
    assert loaded["protocol"] == {"batch_size": 1, "seed": 0, "replay_policy": "none"}
    assert loaded["readout"] is None

    listed = list_studies(tmp_path)
    assert [s["id"] for s in listed] == ["contact-push-boundary-v1"]

    # Duplicate create fails unless overwrite=True
    with pytest.raises(FileExistsError):
        create_study(tmp_path, **_sample_fields())

    updated = record_readout(
        tmp_path,
        "contact-push-boundary-v1",
        conclusion="Object RMSE dropped from 14.2 mm to 3.8 mm (5/5 terminal PASS).",
        comparison="Control remained at 14.2 mm (0/5); all 18 previously passing tasks held.",
        next_action="Promote to frontier reference and target HandReach next.",
        status="supported",
        receipt_refs=[
            "reports/forge/receipts/cuda/online-contact-partition-v1/seq_robotics_fetch_push.json"
        ],
    )
    assert updated["status"] == "supported"
    assert updated["readout"]["conclusion"].startswith("Object RMSE dropped")
    assert updated["receipt_refs"] == [
        "reports/forge/receipts/cuda/online-contact-partition-v1/seq_robotics_fetch_push.json"
    ]
    # Original preregistered fields stay intact
    assert updated["hypothesis"] == loaded["hypothesis"]
    assert updated["prediction"] == loaded["prediction"]
    assert updated["falsifier"] == loaded["falsifier"]
    assert updated["competing_explanation"] == loaded["competing_explanation"]
    assert updated["protocol"] == {"batch_size": 1, "seed": 0, "replay_policy": "none"}

    reloaded = load_study(tmp_path, "contact-push-boundary-v1")
    assert reloaded == updated


def test_protocol_invariants_and_field_validation(tmp_path: Path):
    # Protocol invariant rejections: batch_size != 1, seed != 0, replay_policy != "none"
    with pytest.raises(ValueError, match="batch_size"):
        create_study(tmp_path, **_sample_fields(batch_size=4))
    with pytest.raises(ValueError, match="seed"):
        create_study(tmp_path, **_sample_fields(seed=42))
    with pytest.raises(ValueError, match="replay_policy"):
        create_study(tmp_path, **_sample_fields(replay_policy="reservoir"))
    with pytest.raises(ValueError, match="batch_size"):
        create_study(tmp_path, **_sample_fields(protocol={"batch_size": 2, "seed": 0, "replay_policy": "none"}))

    # Missing required field
    bad = _sample_fields()
    del bad["falsifier"]
    with pytest.raises(ValueError, match="missing required"):
        create_study(tmp_path, **bad)

    # Invalid loop_type
    with pytest.raises(ValueError, match="loop_type"):
        create_study(tmp_path, **_sample_fields(loop_type="random_search"))

    # Path traversal in study_id
    with pytest.raises(ValueError, match="invalid study id"):
        create_study(tmp_path, **_sample_fields(id="../escape"))
    with pytest.raises(ValueError, match="invalid study id"):
        load_study(tmp_path, "../escape")

    # Empty targets rejected
    with pytest.raises(ValueError, match="target at least one"):
        create_study(
            tmp_path,
            **_sample_fields(target_capabilities=[], target_theories=[], target_tasks=[]),
        )

    # Non-terminal readout status rejected
    create_study(tmp_path, **_sample_fields())
    with pytest.raises(ValueError, match="readout status"):
        record_readout(
            tmp_path,
            "contact-push-boundary-v1",
            conclusion="Still running.",
            comparison="N/A",
            next_action="Wait.",
            status="running",
        )
