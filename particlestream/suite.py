"""Current suite policy, keeping the original adapter source bytes intact."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from particlegan_forge import TierSpec, TierView, atomic_text

from .forge import StreamWorkspace
from .tier1 import CANDIDATES, IMPLEMENTATION, REGISTRY, TIER1_TASKS
from .minimal_adapter import make_tasks, run_minimal_task
from .robotics_adapter import make_tasks as make_robotics_tasks, run_robotics_task
from .rollout_adapter import make_tasks as make_rollout_tasks, run_rollout_task

MINIMAL_TASKS = make_tasks(IMPLEMENTATION)
ROBOTICS_TASKS = make_robotics_tasks(IMPLEMENTATION)
ROLLOUT_TASKS = make_rollout_tasks(IMPLEMENTATION)
ALL_TASKS = [*TIER1_TASKS, *MINIMAL_TASKS, *ROBOTICS_TASKS, *ROLLOUT_TASKS]
REGISTRY.adapter("minimal_probe")(run_minimal_task)
REGISTRY.adapter("gym_robotics")(run_robotics_task)
REGISTRY.adapter("physical_rollout")(run_rollout_task)
PRIMARY_VIEW = TierView.from_tiers(
    id="single_stream_stability", goal="single_stream_stability", revision=11,
    policy_change_reason="Add Tier 3 stretch task seq_rollout_planar_body_closed_loop to isolate multi-step closed-loop physical rollout stability across contact transitions; preserve all 20 existing tasks, recipes, physical gates, budgets, and receipts unchanged.",
    tiers=[TierSpec(tier=tier,
                    required=[task.id for task in TIER1_TASKS] if tier == 1 else [],
                    stretch=[task.id for task in [*MINIMAL_TASKS, *ROBOTICS_TASKS, *ROLLOUT_TASKS]
                             if task.host_definition["qualification_tier"] == tier])
           for tier in (1, 2, 3)],
)


def _seed_workspace(root: Path) -> None:
    """Give new workspaces the same candidate and theory declarations as the checkout."""
    bundled = Path(__file__).resolve().parent / "_workspace"
    source = bundled if bundled.is_dir() else Path(__file__).resolve().parents[1]
    if source == root:
        return
    for path in (
        *sorted(source.glob("configs/forge/ideas/*.json")),
        source / "configs/forge/capabilities.json",
        source / "configs/forge/theory.json",
        source / "docs/theory.md",
    ):
        destination = root / path.relative_to(source)
        if not destination.exists():
            atomic_text(destination, path.read_text(encoding="utf-8"))


def bootstrap_workspace(root: Path | str) -> StreamWorkspace:
    workspace = StreamWorkspace(root, registry=REGISTRY)
    view_path = workspace.views_dir / f"{PRIMARY_VIEW.id}.json"
    if view_path.is_file():
        previous = view_path.read_text()
        revision = json.loads(previous)["revision"]
        if revision > PRIMARY_VIEW.revision:
            raise ValueError("bootstrap would replace a newer view; reconcile its policy first")
        if revision < PRIMARY_VIEW.revision:
            archive = workspace.view_history_dir / f"{PRIMARY_VIEW.id}-v{revision}.json"
            if archive.exists() and archive.read_text() != previous:
                raise ValueError("archived view revision differs; refusing to overwrite history")
            atomic_text(archive, previous)
    _seed_workspace(workspace.root)
    for task in ALL_TASKS:
        workspace.register_task(task)
    from .task_capabilities import apply_task_capability_bindings
    apply_task_capability_bindings(workspace.tasks_dir)
    workspace.register_view(PRIMARY_VIEW)
    for candidate in CANDIDATES:
        workspace.register_candidate(candidate)
    workspace.compile_reports(view_id=PRIMARY_VIEW.id, device="cuda" if torch.cuda.is_available() else "cpu")
    return workspace
