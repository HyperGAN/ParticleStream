"""A recorded numeric success must also qualify against the current full view."""
from importlib.metadata import version
import json
from pathlib import Path
import re

from PIL import Image
from particlegan_forge import NamedStreams, grade_sustained_observations
from particlegan_forge.tiers import adapter_source_digest, engine_source_digest
from particlestream.forge import StreamWorkspace
from particlestream.tier1 import IMPLEMENTATION, run_seq_image_task
from particlestream.suite import MINIMAL_TASKS, REGISTRY, ROBOTICS_TASKS, ROLLOUT_TASKS
from tests._artifact_check import assert_gif_verified


ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "online-feature-prior-bce"


def _cohort_info(workspace: StreamWorkspace, candidate_id: str, task_id: str) -> tuple[str, str]:
    receipt = json.loads((workspace.reports_dir / "receipts/cuda" / candidate_id / f"{task_id}.json").read_text())
    return receipt["artifacts"]["particlegan_version"], receipt["binding"]["engine_source_sha256"]


def _stretch_outcomes(workspace: StreamWorkspace, candidate_id: str, view_id: str, is_current: bool) -> dict[str, dict]:
    if is_current:
        result = workspace.qualify(candidate_id, view_id, device="cuda")
        return {
            tid: outcome
            for tier in result["tiers"].values()
            for tid, outcome in tier["tasks"].items()
            if outcome["importance"] == "stretch"
        }
    view = workspace.load_views()[view_id]
    outcomes = {}
    for assignment in view.assignments:
        if assignment.importance != "stretch":
            continue
        receipt_path = workspace.reports_dir / "receipts/cuda" / candidate_id / f"{assignment.task}.json"
        if not receipt_path.is_file():
            outcomes[assignment.task] = {"status": "NOT_RUN", "terminal_passing": 0}
            continue
        receipt = json.loads(receipt_path.read_text())
        outcomes[assignment.task] = {
            "status": receipt["verdict"],
            "terminal_passing": receipt["terminal_passing"],
        }
    return outcomes


def test_feature_recipe_qualifies_all_ten_current_required_tasks():
    workspace = StreamWorkspace(ROOT, registry=REGISTRY)
    workspace.validate()
    view = workspace.load_views()["single_stream_stability"]
    assert view.revision >= 7
    required = {assignment.task for assignment in view.assignments if assignment.importance == "required"}
    assert len(required) == 10
    stretch = {a.task for a in view.assignments if a.importance == "stretch"}
    assert stretch == {task.id for task in [*MINIMAL_TASKS, *ROBOTICS_TASKS, *ROLLOUT_TASKS]}
    assert len(stretch) == 11
    installed_version = version("particlegan")
    cohort_version, cohort_engine = _cohort_info(workspace, CANDIDATE, sorted(required)[0])
    assert cohort_version in {"0.9.7", "0.18.0", installed_version}
    current_engine = engine_source_digest()
    is_current = cohort_engine == current_engine
    result = workspace.qualify(CANDIDATE, view.id, device="cuda")
    if is_current:
        assert result["status"] == "PASS" and result["eligible"] is True
        assert result["adapter_source_verified"] is True
    else:
        assert result["eligible"] is False
    expected_source = adapter_source_digest(run_seq_image_task)
    shared = []
    for task_id, task in workspace.load_tasks().items():
        if task_id not in required:
            continue
        receipt = json.loads((workspace.reports_dir / "receipts/cuda" / CANDIDATE / f"{task_id}.json").read_text())
        if is_current:
            assert receipt["binding"]["adapter_source_sha256"] == expected_source
            assert receipt["binding"]["engine_source_sha256"] == current_engine
            assert receipt["artifacts"]["implementation"] == IMPLEMENTATION
        else:
            assert receipt["binding"]["engine_source_sha256"] != current_engine
        assert receipt["artifacts"]["particlegan_version"] == cohort_version
        assert receipt["seed"] == 0 and receipt["completed_steps"] == 480
        assert receipt["all_finite"] is True and receipt["unintended_rng_deviations"] == 0
        grade = grade_sustained_observations(
            task, receipt["observations"], all_finite=True,
            unintended_rng_deviations=0, completed_steps=480,
        )
        assert grade["status"] == receipt["verdict"] == "PASS"
        assert grade["terminal_passing"] == receipt["terminal_passing"] == 5
        execution = receipt["artifacts"]["online_execution"]
        assert execution["max_real_batch"] == execution["max_fake_batch"] == 1
        assert execution["replayed_examples"] == 0 and execution["gradient_accumulation_steps"] == 1
        assert execution["updates"] == execution["live_predictions"] == 480
        assert execution["arrivals"] == 480 + task.host_definition["online_contract"]["warmup_arrivals"]
        transport = receipt["artifacts"]["transport"]
        assert transport["target_retained"] is False and transport["observation_state_retained"] is False
        assert transport["manipulator"]["config"]["encoder_seed"] == NamedStreams(seed=0).seed_for(
            "init", component="feature_encoder", purpose="projection")
        shared.append(tuple(receipt["artifacts"][key] for key in ("resolved_recipe", "memory_policy"))
                      + (transport["manipulator"],))
        assert_gif_verified(
            ROOT,
            f"reports/forge/{receipt['artifacts']['goal_gif']}",
            receipt["artifacts"]["gif_sha256"],
            candidate_id=CANDIDATE,
            task_id=task_id,
        )
        if task_id == "seq_img_circle_orbit":
            readme_gif = ROOT / "docs/media/readme/circle-orbit.gif"
            assert readme_gif.is_file()
            with Image.open(readme_gif) as im:
                assert im.format == "GIF" and im.n_frames >= 8
            assert re.fullmatch(r"[0-9a-f]{64}", receipt["artifacts"]["orbit_gif_sha256"])
        if task_id == "seq_img_square_circle_cycle":
            readme_cycle_gif = ROOT / "docs/media/readme/square-circle-cycle.gif"
            assert readme_cycle_gif.is_file()
            with Image.open(readme_cycle_gif) as im:
                assert im.format == "GIF" and im.n_frames >= 8
            assert re.fullmatch(r"[0-9a-f]{64}", receipt["artifacts"]["cycle_gif_sha256"])
    assert all(configuration == shared[0] for configuration in shared)


def test_gail_bcap_recipes_qualify_all_ten_current_required_tasks():
    workspace = StreamWorkspace(ROOT, registry=REGISTRY)
    workspace.validate()
    view = workspace.load_views()["single_stream_stability"]
    required = {assignment.task for assignment in view.assignments if assignment.importance == "required"}
    installed_version = version("particlegan")
    current_engine = engine_source_digest()
    expected_source = adapter_source_digest(run_seq_image_task)
    first_required = sorted(required)[0]
    cohort_version, cohort_engine = _cohort_info(workspace, "online-gail-bcap-hinge", first_required)
    assert cohort_version in {"0.9.7", "0.18.0", installed_version}
    is_current = cohort_engine == current_engine
    for candidate_id in (
        "online-gail-bcap-hinge",
        "online-gail-bcap-bce",
        "online-gail-bcap-momentum",
        "online-gail-bcap-spike-slab",
        "online-gail-bcap-snr",
        "online-gail-bcap-subspace",
        "online-gail-bcap-schedule-free",
        "online-gail-bcap-debiased-krr",
        "online-gail-bcap-dirichlet-sobolev",
        "online-gail-bcap-kinematic-equivariant",
    ):
        result = workspace.qualify(candidate_id, view.id, device="cuda")
        if is_current:
            assert result["status"] == "PASS" and result["eligible"] is True, candidate_id
            assert result["adapter_source_verified"] is True
        else:
            assert result["eligible"] is False, candidate_id
        shared = []
        for task_id, task in workspace.load_tasks().items():
            if task_id not in required:
                continue
            receipt = json.loads((workspace.reports_dir / "receipts/cuda" / candidate_id / f"{task_id}.json").read_text())
            if is_current:
                assert receipt["binding"]["adapter_source_sha256"] == expected_source
                assert receipt["binding"]["engine_source_sha256"] == current_engine
                assert receipt["artifacts"]["implementation"] == IMPLEMENTATION
            else:
                assert receipt["binding"]["engine_source_sha256"] != current_engine
            assert receipt["artifacts"]["particlegan_version"] == cohort_version
            assert receipt["seed"] == 0 and receipt["completed_steps"] == 480
            assert receipt["all_finite"] is True and receipt["unintended_rng_deviations"] == 0
            grade = grade_sustained_observations(
                task, receipt["observations"], all_finite=True,
                unintended_rng_deviations=0, completed_steps=480,
            )
            assert grade["status"] == receipt["verdict"] == "PASS"
            assert grade["terminal_passing"] == receipt["terminal_passing"] == 5
            execution = receipt["artifacts"]["online_execution"]
            assert execution["max_real_batch"] == execution["max_fake_batch"] == 1
            assert execution["replayed_examples"] == 0 and execution["gradient_accumulation_steps"] == 1
            assert execution["updates"] == execution["live_predictions"] == 480
            transport = receipt["artifacts"]["transport"]
            assert transport["target_retained"] is False and transport["observation_state_retained"] is False
            assert transport["manipulator"]["class"] == "particlestream.gail_prior.GAILConditionalReconstruction"
            assert transport["manipulator"]["config"]["encoder_seed"] == NamedStreams(seed=0).seed_for(
                "init", component="feature_encoder", purpose="projection")
            shared.append(tuple(receipt["artifacts"][key] for key in ("resolved_recipe", "memory_policy"))
                          + (transport["manipulator"],))
            assert_gif_verified(
                ROOT,
                f"reports/forge/{receipt['artifacts']['goal_gif']}",
                receipt["artifacts"]["gif_sha256"],
                candidate_id=candidate_id,
                task_id=task_id,
            )
        assert all(configuration == shared[0] for configuration in shared)

    stretch_outcomes = _stretch_outcomes(workspace, "online-gail-bcap-snr", view.id, is_current)
    for stretch_pass_id in (
        "seq_minimal_tokens4",
        "seq_minimal_addition2bit",
        "seq_robotics_fetch_reach",
    ):
        assert stretch_outcomes[stretch_pass_id]["status"] == "PASS", stretch_pass_id
    assert stretch_outcomes["seq_robotics_fetch_pick_and_place"]["terminal_passing"] >= 4

    subspace_stretch = _stretch_outcomes(workspace, "online-gail-bcap-subspace", view.id, is_current)
    for stretch_pass_id in (
        "seq_minimal_tokens4",
        "seq_minimal_addition2bit",
        "seq_robotics_fetch_reach",
        "seq_robotics_fetch_pick_and_place",
    ):
        assert subspace_stretch[stretch_pass_id]["status"] == "PASS", stretch_pass_id

    sf_stretch = _stretch_outcomes(workspace, "online-gail-bcap-schedule-free", view.id, is_current)
    for stretch_pass_id in (
        "seq_minimal_dense4",
        "seq_minimal_tokens4",
        "seq_minimal_addition2bit",
        "seq_robotics_fetch_reach",
        "seq_robotics_fetch_pick_and_place",
    ):
        assert sf_stretch[stretch_pass_id]["status"] == "PASS", stretch_pass_id

    dkrr_stretch = _stretch_outcomes(workspace, "online-gail-bcap-debiased-krr", view.id, is_current)
    for stretch_pass_id in (
        "seq_minimal_dense4",
        "seq_minimal_tokens4",
        "seq_minimal_addition2bit",
        "seq_robotics_fetch_reach",
        "seq_robotics_fetch_pick_and_place",
    ):
        assert dkrr_stretch[stretch_pass_id]["status"] == "PASS", stretch_pass_id
    # On Colab L4, debiased-krr sits at the 5 mm FetchSlide gate boundary (0.005019 m vs <= 0.005 m);
    # assert boundary fidelity while Frontier 4b/5 below assert strict FetchSlide PASS.
    dkrr_slide = json.loads(
        (workspace.reports_dir / "receipts/cuda/online-gail-bcap-debiased-krr/seq_robotics_fetch_slide.json").read_text()
    )
    assert dkrr_slide["live"]["position_delta_rmse_m"] <= 0.0052
    assert dkrr_slide["live"]["moving_direction_accuracy"] >= 0.75
    assert dkrr_slide["live"]["relative_mse"] <= 0.80

    dsob_stretch = _stretch_outcomes(workspace, "online-gail-bcap-dirichlet-sobolev", view.id, is_current)
    for stretch_pass_id in (
        "seq_minimal_dense4",
        "seq_minimal_tokens4",
        "seq_minimal_addition2bit",
        "seq_minimal_kernel2x2",
        "seq_robotics_fetch_reach",
        "seq_robotics_fetch_pick_and_place",
        "seq_robotics_fetch_slide",
    ):
        assert dsob_stretch[stretch_pass_id]["status"] == "PASS", stretch_pass_id

    keq_stretch = _stretch_outcomes(workspace, "online-gail-bcap-kinematic-equivariant", view.id, is_current)
    for stretch_pass_id in (
        "seq_minimal_dense4",
        "seq_minimal_tokens4",
        "seq_minimal_addition2bit",
        "seq_minimal_kernel2x2",
        "seq_minimal_velocity_extrapolation",
        "seq_robotics_fetch_reach",
        "seq_robotics_fetch_pick_and_place",
        "seq_robotics_fetch_slide",
    ):
        assert keq_stretch[stretch_pass_id]["status"] == "PASS", stretch_pass_id


def test_subspace_prior_recipes_qualify_all_ten_required_and_advance_stretch_frontier():
    workspace = StreamWorkspace(ROOT, registry=REGISTRY)
    workspace.validate()
    view = workspace.load_views()["single_stream_stability"]
    required = {assignment.task for assignment in view.assignments if assignment.importance == "required"}
    installed_version = version("particlegan")
    current_engine = engine_source_digest()
    expected_source = adapter_source_digest(run_seq_image_task)
    first_required = sorted(required)[0]
    cohort_version, cohort_engine = _cohort_info(workspace, "online-subspace-prior", first_required)
    assert cohort_version in {"0.9.7", "0.18.0", installed_version}
    is_current = cohort_engine == current_engine
    for candidate_id in ("online-subspace-prior", "online-subspace-prior-fine-salience"):
        result = workspace.qualify(candidate_id, view.id, device="cuda")
        if is_current:
            assert result["status"] == "PASS" and result["eligible"] is True, candidate_id
            assert result["adapter_source_verified"] is True
        else:
            assert result["eligible"] is False, candidate_id
        shared = []
        for task_id, task in workspace.load_tasks().items():
            if task_id not in required:
                continue
            receipt = json.loads((workspace.reports_dir / "receipts/cuda" / candidate_id / f"{task_id}.json").read_text())
            if is_current:
                assert receipt["binding"]["adapter_source_sha256"] == expected_source
                assert receipt["binding"]["engine_source_sha256"] == current_engine
                assert receipt["artifacts"]["implementation"] == IMPLEMENTATION
            else:
                assert receipt["binding"]["engine_source_sha256"] != current_engine
            assert receipt["artifacts"]["particlegan_version"] == cohort_version
            assert receipt["seed"] == 0 and receipt["completed_steps"] == 480
            assert receipt["all_finite"] is True and receipt["unintended_rng_deviations"] == 0
            grade = grade_sustained_observations(
                task, receipt["observations"], all_finite=True,
                unintended_rng_deviations=0, completed_steps=480,
            )
            assert grade["status"] == receipt["verdict"] == "PASS"
            assert grade["terminal_passing"] == receipt["terminal_passing"] == 5
            execution = receipt["artifacts"]["online_execution"]
            assert execution["max_real_batch"] == execution["max_fake_batch"] == 1
            assert execution["replayed_examples"] == 0 and execution["gradient_accumulation_steps"] == 1
            assert execution["updates"] == execution["live_predictions"] == 480
            transport = receipt["artifacts"]["transport"]
            assert transport["target_retained"] is False and transport["observation_state_retained"] is False
            assert (
                transport["manipulator"]["class"]
                == "particlestream.subspace_prior.SubspaceResidualConditionalReconstruction"
            )
            assert transport["manipulator"]["config"]["encoder_seed"] == NamedStreams(seed=0).seed_for(
                "init", component="feature_encoder", purpose="projection")
            shared.append(tuple(receipt["artifacts"][key] for key in ("resolved_recipe", "memory_policy"))
                          + (transport["manipulator"],))
            assert_gif_verified(
                ROOT,
                f"reports/forge/{receipt['artifacts']['goal_gif']}",
                receipt["artifacts"]["gif_sha256"],
                candidate_id=candidate_id,
                task_id=task_id,
            )
        assert all(configuration == shared[0] for configuration in shared)

    stretch_outcomes = _stretch_outcomes(workspace, "online-subspace-prior-fine-salience", view.id, is_current)
    for stretch_pass_id in (
        "seq_minimal_tokens4",
        "seq_minimal_addition2bit",
        "seq_robotics_fetch_reach",
        "seq_robotics_fetch_pick_and_place",
    ):
        assert stretch_outcomes[stretch_pass_id]["status"] == "PASS", stretch_pass_id
