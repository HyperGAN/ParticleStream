"""Verify task implementation hashes are decoupled from candidate priors and tooling."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest
from particlegan_forge import CandidateSpec, stable_hash

from particlestream.forge import StreamWorkspace
from particlestream.minimal_adapter import implementation as minimal_implementation
from particlestream.robotics_adapter import implementation as robotics_implementation
from particlestream.rollout_adapter import implementation as rollout_implementation
from particlestream.suite import ALL_TASKS, REGISTRY
from particlestream.tier1 import (
    IMPLEMENTATION,
    ROUTER_IMPLEMENTATION_FILES,
    SHARED_HARNESS_FILES,
    candidate_implementation,
    compute_shared_implementation,
)


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = ROOT / "particlestream"

CANDIDATE_PRIOR_MODULES = (
    "balanced_transport.py",
    "feature_prior.py",
    "residual_prior.py",
    "gail_prior.py",
    "subspace_prior.py",
)

NON_SCIENTIFIC_MODULES = (
    "reporting.py",
    "family_documentation.py",
    "forge.py",
    "refresh.py",
    "suite.py",
    "theory_graph.py",
    "studies.py",
    "agent_loops.py",
    "hf_publish.py",
    "colab_forge.py",
)


def test_task_implementation_includes_shared_harness_and_excludes_candidate_priors():
    assert set(SHARED_HARNESS_FILES) <= set(IMPLEMENTATION)
    assert {"_build_recipe", "_init_module"} <= set(IMPLEMENTATION)
    for forbidden in (*CANDIDATE_PRIOR_MODULES, *NON_SCIENTIFIC_MODULES):
        assert forbidden not in IMPLEMENTATION

    workspace = StreamWorkspace(ROOT, registry=REGISTRY)
    disk_tasks = workspace.load_tasks()
    assert len(disk_tasks) == len(ALL_TASKS) == 21
    for task in ALL_TASKS:
        impl = task.host_definition["implementation"]
        assert disk_tasks[task.id].host_definition["implementation"] == impl
        for forbidden in (*CANDIDATE_PRIOR_MODULES, *NON_SCIENTIFIC_MODULES):
            assert forbidden not in impl, (task.id, forbidden)


def test_editing_candidate_priors_or_non_scientific_modules_preserves_task_digests(tmp_path):
    pkg = tmp_path / "particlestream"
    shutil.copytree(PACKAGE_DIR, pkg, ignore=shutil.ignore_patterns("__pycache__"))

    def all_adapter_digests(package_dir: Path) -> dict[str, str]:
        base = compute_shared_implementation(package_dir)
        minimal = minimal_implementation(base, package_dir=package_dir)
        robotics = robotics_implementation(base, package_dir=package_dir)
        rollout = rollout_implementation(base, package_dir=package_dir)
        return {
            "seq_image": stable_hash(base),
            "minimal_probe": stable_hash(minimal),
            "gym_robotics": stable_hash(robotics),
            "physical_rollout": stable_hash(rollout),
        }

    baseline = all_adapter_digests(pkg)

    # Mutate every candidate-specific prior module.
    for filename in CANDIDATE_PRIOR_MODULES:
        target = pkg / filename
        target.write_text(target.read_text() + "\n# candidate prior edit\n")
    assert all_adapter_digests(pkg) == baseline

    # Mutate existing and new non-scientific tooling modules.
    for filename in NON_SCIENTIFIC_MODULES:
        target = pkg / filename
        previous = target.read_text() if target.is_file() else ""
        target.write_text(previous + "\n# non-scientific tooling edit\n")
    assert all_adapter_digests(pkg) == baseline


@pytest.mark.parametrize("shared_file", SHARED_HARNESS_FILES)
def test_editing_shared_harness_file_changes_all_adapter_digests(tmp_path, shared_file):
    pkg = tmp_path / "particlestream"
    shutil.copytree(PACKAGE_DIR, pkg, ignore=shutil.ignore_patterns("__pycache__"))

    before_base = compute_shared_implementation(pkg)
    before_minimal = minimal_implementation(before_base, package_dir=pkg)
    before_robotics = robotics_implementation(before_base, package_dir=pkg)
    before_rollout = rollout_implementation(before_base, package_dir=pkg)

    target = pkg / shared_file
    target.write_text(target.read_text() + "\n# shared harness edit\n")

    after_base = compute_shared_implementation(pkg)
    after_minimal = minimal_implementation(after_base, package_dir=pkg)
    after_robotics = robotics_implementation(after_base, package_dir=pkg)
    after_rollout = rollout_implementation(after_base, package_dir=pkg)

    assert stable_hash(after_base) != stable_hash(before_base)
    assert stable_hash(after_minimal) != stable_hash(before_minimal)
    assert stable_hash(after_robotics) != stable_hash(before_robotics)
    assert stable_hash(after_rollout) != stable_hash(before_rollout)


def test_candidate_implementation_tracks_only_own_prior_module(tmp_path):
    pkg = tmp_path / "particlestream"
    shutil.copytree(PACKAGE_DIR, pkg, ignore=shutil.ignore_patterns("__pycache__"))

    gail = CandidateSpec.from_dict(json.loads(
        (ROOT / "configs/forge/ideas/online-gail-bcap-kinematic-equivariant.json").read_text()))
    feature = CandidateSpec.from_dict(json.loads(
        (ROOT / "configs/forge/ideas/online-feature-prior-bce.json").read_text()))
    subspace = CandidateSpec.from_dict(json.loads(
        (ROOT / "configs/forge/ideas/online-subspace-prior.json").read_text()))
    bcap = CandidateSpec.from_dict(json.loads(
        (ROOT / "configs/forge/ideas/online-bcap-adam.json").read_text()))

    assert set(candidate_implementation(gail, pkg)) == {"gail_prior.py"}
    assert set(candidate_implementation(feature, pkg)) == {"feature_prior.py"}
    assert set(candidate_implementation(subspace, pkg)) == {"subspace_prior.py"}
    assert candidate_implementation(bcap, pkg) == {}
    assert set(ROUTER_IMPLEMENTATION_FILES.values()) == set(CANDIDATE_PRIOR_MODULES)

    gail_before = candidate_implementation(gail, pkg)
    feature_before = candidate_implementation(feature, pkg)
    subspace_before = candidate_implementation(subspace, pkg)

    (pkg / "gail_prior.py").write_text((pkg / "gail_prior.py").read_text() + "\n# gail tweak\n")

    assert candidate_implementation(gail, pkg) != gail_before
    assert candidate_implementation(feature, pkg) == feature_before
    assert candidate_implementation(subspace, pkg) == subspace_before
