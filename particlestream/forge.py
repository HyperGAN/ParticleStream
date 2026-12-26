"""ParticleStream's paths and CLI on the public particlegan_forge Tier API.

The upstream workspace defaults to its own namespaced directories. This project
retains its established configs/forge, reports/forge and runs/forge contracts.
Training, grading, RNG auditing and receipt binding remain upstream-owned.
"""
from __future__ import annotations

import argparse
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path

from particlegan_forge import ForgeWorkspace, atomic_text, json_safe

from .recipes import DEFAULT_FORGE_CANDIDATE


def _split_csv_args(values: list[str] | None) -> list[str]:
    out: list[str] = []
    for item in values or ():
        for part in str(item).split(","):
            clean = part.strip()
            if clean:
                out.append(clean)
    return out


def _load_space_deployer(root: Path):
    for candidate_path in (
        root / "ops/hf_space/deploy.py",
        Path(__file__).resolve().parents[1] / "ops/hf_space/deploy.py",
    ):
        if candidate_path.is_file():
            spec = importlib.util.spec_from_file_location("particlestream_hf_space_deploy", candidate_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"unable to load space deployer from {candidate_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module, candidate_path.parent
    raise FileNotFoundError("ops/hf_space/deploy.py not found")


def _format_theory_audit(audit: dict) -> str:
    summary = audit.get("summary", {})
    gaps = audit.get("gaps", {})
    lines = [
        f"Theory audit: {'OK' if audit.get('ok') else 'ERRORS'} "
        f"({summary.get('error_count', 0)} error(s))",
        f"Graph: {summary.get('principles', 0)} principles, {summary.get('theories', 0)} theories, "
        f"{summary.get('capabilities', 0)} capabilities, {summary.get('tasks', 0)} tasks "
        f"({summary.get('isolated_edges', 0)} isolating, {summary.get('exercised_edges', 0)} exercising)",
    ]
    for err in audit.get("errors", []):
        lines.append(f"  ERROR [{err['code']}] {err['target']}: {err['message']}")
    for key, label in (
        ("unisolated_capabilities", "Unisolated capabilities"),
        ("unexercised_capabilities", "Unexercised capabilities"),
        ("unexplained_capabilities", "Unexplained capabilities"),
        ("untested_theories", "Untested theories"),
        ("contested_theories", "Contested theories"),
    ):
        items = gaps.get(key, [])
        joined = ", ".join(items) if items else "none"
        lines.append(f"  {label} ({len(items)}): {joined}")
    return "\n".join(lines)


def _format_study_list(studies: list[dict]) -> str:
    if not studies:
        return "No studies registered."
    lines = ["| ID | Status | Loop | Candidate | Title |", "| --- | --- | --- | --- | --- |"]
    for study in studies:
        lines.append(
            f"| `{study['id']}` | `{study['status']}` | `{study['loop_type']}` | "
            f"`{study['candidate']}` | {study['title']} |"
        )
    return "\n".join(lines)


def _format_study_detail(study: dict) -> str:
    lines = [
        f"# Study: {study['id']} ({study['status']})",
        f"Title: {study['title']}",
        f"Loop: {study['loop_type']}",
        f"Candidate: {study['candidate']} (control: {study['control']})",
        f"Protocol: batch_size={study['protocol']['batch_size']}, seed={study['protocol']['seed']}, "
        f"replay_policy={study['protocol']['replay_policy']}",
        f"Capabilities: {', '.join(study.get('target_capabilities', [])) or 'none'}",
        f"Theories: {', '.join(study.get('target_theories', [])) or 'none'}",
        f"Tasks: {', '.join(study.get('target_tasks', [])) or 'none'}",
        f"Hypothesis: {study['hypothesis']}",
        f"Prediction: {study['prediction']}",
        f"Falsifier: {study['falsifier']}",
        f"Competing explanation: {study['competing_explanation']}",
    ]
    readout = study.get("readout")
    if isinstance(readout, dict):
        lines.extend([
            f"Readout ({readout.get('recorded_at', '')}):",
            f"  Conclusion: {readout['conclusion']}",
            f"  Comparison: {readout['comparison']}",
            f"  Next action: {readout['next_action']}",
        ])
    return "\n".join(lines)


class StreamWorkspace(ForgeWorkspace):
    def __init__(self, root, *, registry=None, queue_root=None):
        root = Path(root).resolve()
        super().__init__(root, registry=registry, queue_root=queue_root or root / "runs/forge")

    @property
    def configs_dir(self):
        return self.root / "configs/forge"

    @property
    def reports_dir(self):
        return self.root / "reports/forge"

    def validate(self):
        result = super().validate()
        if not result["tasks"] or not result["views"] or not result["candidates"]:
            raise ValueError("empty gauntlet; run particlestream bootstrap first")
        from .tier1 import IMPLEMENTATION, _build_recipe
        from .minimal_adapter import implementation
        from .robotics_adapter import implementation as robotics_implementation
        from .rollout_adapter import implementation as rollout_implementation
        for task in self.load_tasks().values():
            if task.batch_size != 1:
                raise ValueError("every experiment requires sequential batch_size=1")
            self.registry.get_adapter(task.adapter)
            expected = (robotics_implementation(IMPLEMENTATION) if task.adapter == "gym_robotics" else
                        rollout_implementation(IMPLEMENTATION) if task.adapter == "physical_rollout" else
                        implementation(IMPLEMENTATION) if task.adapter == "minimal_probe" else IMPLEMENTATION)
            if task.host_definition.get("implementation") != expected:
                raise ValueError("stale task implementation; run particlestream bootstrap")
            for candidate in self.load_candidates().values():
                _build_recipe(task, candidate, task.steps)
        has_theory_files = any(
            path.is_file()
            for path in (
                self.configs_dir / "capabilities.json",
                self.configs_dir / "theory.json",
                self.root / "docs/theory.md",
            )
        )
        if has_theory_files:
            from .theory_graph import audit_theory_graph

            audit = audit_theory_graph(self.root)
            result["theory_audit"] = {"ok": audit["ok"], **audit["summary"]}
            if not audit["ok"]:
                preview = "; ".join(
                    f"{err['code']}({err['target']}): {err['message']}"
                    for err in audit["errors"][:5]
                )
                raise ValueError(f"theory graph audit failed ({len(audit['errors'])} error(s)): {preview}")
        return result

    def run_task(self, candidate_id, task_id, *, device="cpu", seed=0, steps_override=None):
        # Reject historical replay declarations before the upstream executor can
        # replace their preserved receipts with an INVALID execution attempt.
        from .online import validate_execution_policy
        validate_execution_policy(self.load_candidates()[candidate_id])
        if self.load_tasks()[task_id].batch_size != 1:
            raise ValueError("every experiment requires sequential batch_size=1")
        if seed != 0:
            raise ValueError("the experiment protocol requires seed 0")
        return super().run_task(candidate_id, task_id, device=device, seed=seed,
                                steps_override=steps_override)

    def compile_reports(self, **kwargs):
        paths = super().compile_reports(**kwargs)
        generated = Path(paths["leaderboard"])
        canonical = self.reports_dir / "technique-inventory.md"
        content = generated.read_text().replace(
            "reports/particlegan_forge/receipts/", "reports/forge/receipts/"
        )
        atomic_text(canonical, content.rstrip() + "\n")
        generated.unlink()
        paths["leaderboard"] = str(canonical)
        memory = Path(paths["experiment_memory"])
        content = memory.read_text().replace(
            "](leaderboard.md)", "](technique-inventory.md)"
        )
        if (self.reports_dir / "research-notes.md").is_file():
            content += "\nInterpretation and historical evidence: [research notes](research-notes.md).\n"
        atomic_text(memory, content)
        tier_guide = self.reports_dir / "EXPERIMENTS_BY_TIER.md"
        probe_tasks = [
            task for task in self.load_tasks().values()
            if task.adapter in {"minimal_probe", "gym_robotics", "physical_rollout"}
        ]
        if probe_tasks and tier_guide.is_file():
            note = (
                "\n## Minimal and robotics probe sampling\n\n"
                f"ParticleGAN/Forge {version('particlegan')} writes the generic `enumerated_prior_clean` label "
                "in its evaluation schema. For these probes, `host_definition.sampling` "
                "and the matching receipt artifact specify the actual latent law. "
                "All generated outputs omit additional output noise.\n\n"
                "| Task | Latent law | Rows per case |\n| --- | --- | --- |\n"
            )
            for task in probe_tasks:
                sampling = task.host_definition["sampling"]
                note += f"| `{task.id}` | `{sampling['law']}` | {len(sampling['rows'])} |\n"
            atomic_text(tier_guide, tier_guide.read_text().rstrip() + "\n" + note)
        from .reporting import compile_linked_reports
        compile_linked_reports(self, **kwargs)
        theory_hub = self.reports_dir / "THEORY_HUB.md"
        if theory_hub.is_file():
            paths["theory_hub"] = str(theory_hub)
        return paths


def _build_parser():
    from . import __version__
    from .hf_publish import DEFAULT_DATASET_REPO, DEFAULT_SPACE_REPO
    from .suite import PRIMARY_VIEW

    parser = argparse.ArgumentParser(description="ParticleStream gauntlet (particlegan_forge)")
    checkout = Path(__file__).resolve().parents[1]
    default_root = checkout if (checkout / "pyproject.toml").is_file() else Path.cwd()
    parser.add_argument("--root", type=Path, default=default_root,
                        help="Forge workspace (defaults to the checkout or current directory)")
    parser.add_argument("--version", action="version",
                        version=f"ParticleStream {__version__} (ParticleGAN {version('particlegan')})")
    parser.add_argument("--provider", choices=("particlestream.tier1",),
                        help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bootstrap")
    commands.add_parser("validate")
    commands.add_parser("controls")
    core = commands.add_parser("core")
    core.add_argument("--candidate", default=DEFAULT_FORGE_CANDIDATE)
    core.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    robotics = commands.add_parser("robotics")
    robotics.add_argument("--candidate", default=DEFAULT_FORGE_CANDIDATE)
    robotics.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    robotics.add_argument("--controls-only", action="store_true")
    rollout = commands.add_parser("rollout")
    rollout.add_argument("--candidate", default=DEFAULT_FORGE_CANDIDATE)
    rollout.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    rollout.add_argument("--controls-only", action="store_true")
    retier = commands.add_parser("retier")
    retier.add_argument("view")
    retier.add_argument("--task", required=True)
    retier.add_argument("--tier", required=True, type=int)
    retier.add_argument("--reason", required=True)

    # Theory <-> Capability <-> Experiment graph commands
    theory_parser = commands.add_parser("theory", help="Audit and inspect the Theory <-> Capability <-> Experiment graph")
    theory_sub = theory_parser.add_subparsers(dest="theory_command", required=True)
    theory_audit = theory_sub.add_parser("audit", help="Audit capabilities, theories, pure theory doc, and task bindings")
    theory_audit.add_argument("--json", action="store_true", dest="as_json")
    theory_audit.add_argument("--strict", action="store_true", help="Fail if any open research gaps remain")
    theory_matrix = theory_sub.add_parser("matrix", help="Render the Capability x Family matrix")
    theory_matrix.add_argument("--json", action="store_true", dest="as_json")

    # Agent discovery backlog
    discover_parser = commands.add_parser("discover", help="Inspect prioritized research discovery backlog")
    discover_sub = discover_parser.add_subparsers(dest="discover_command", required=True)
    discover_backlog = discover_sub.add_parser("backlog", help="Rank open items across all 4 discovery loops")
    discover_backlog.add_argument(
        "--loop",
        choices=("all", "experiment", "capability", "theory", "hill_climb"),
        default="all",
    )
    discover_backlog.add_argument("--limit", type=int, default=None)
    discover_backlog.add_argument("--json", action="store_true", dest="as_json")

    # Agent loop prompt / event logging / history
    loop_parser = commands.add_parser("loop", help="Generate agent loop prompt packets and track loop events")
    loop_sub = loop_parser.add_subparsers(dest="loop_command", required=True)
    loop_prompt = loop_sub.add_parser("prompt", help="Build a self-contained prompt packet for a discovery loop")
    loop_prompt.add_argument(
        "loop_type_pos",
        nargs="?",
        choices=("experiment", "capability", "theory", "hill_climb"),
        help="Loop type (positional alternative to --loop)",
    )
    loop_prompt.add_argument(
        "--loop",
        "--loop-type",
        dest="loop_type_flag",
        choices=("experiment", "capability", "theory", "hill_climb"),
        default=None,
    )
    loop_prompt.add_argument("--target", default=None)
    loop_prompt.add_argument("--json", action="store_true", dest="as_json")

    loop_log = loop_sub.add_parser("log", help="Append one compact JSONL event to runs/forge/loop-events.jsonl")
    loop_log.add_argument(
        "--loop-type",
        "--loop",
        dest="loop_type",
        required=True,
        choices=("experiment", "capability", "theory", "hill_climb"),
    )
    loop_log.add_argument("--action", required=True)
    loop_log.add_argument("--target", required=True)
    loop_log.add_argument("--status", required=True)
    loop_log.add_argument("--study-id", "--study", dest="study_id", default=None)
    loop_log.add_argument("--summary", default="")
    loop_log.add_argument("--artifacts", "--artifact", dest="artifacts", action="append", default=None)

    loop_history = loop_sub.add_parser("history", help="Summarize recent loop runs, conversion funnel, and dead ends")
    loop_history.add_argument("--limit", type=int, default=20)
    loop_history.add_argument("--json", action="store_true", dest="as_json")

    # Study cards
    study_parser = commands.add_parser("study", help="Manage preregistered study cards and frozen readouts")
    study_sub = study_parser.add_subparsers(dest="study_command", required=True)
    study_list = study_sub.add_parser("list", help="List all study cards")
    study_list.add_argument("--json", action="store_true", dest="as_json")
    study_show = study_sub.add_parser("show", help="Show a single study card")
    study_show.add_argument("study_id")
    study_show.add_argument("--json", action="store_true", dest="as_json")
    study_new = study_sub.add_parser("new", help="Create a preregistered study card (enforces batch_size=1, seed=0)")
    study_new.add_argument("--id", required=True)
    study_new.add_argument("--title", required=True)
    study_new.add_argument(
        "--loop-type",
        "--loop",
        dest="loop_type",
        required=True,
        choices=("experiment", "capability", "theory", "hill_climb"),
    )
    study_new.add_argument("--candidate", required=True)
    study_new.add_argument("--control", required=True)
    study_new.add_argument("--target-capabilities", action="append", default=None)
    study_new.add_argument("--target-theories", action="append", default=None)
    study_new.add_argument("--target-tasks", action="append", default=None)
    study_new.add_argument("--hypothesis", required=True)
    study_new.add_argument("--prediction", required=True)
    study_new.add_argument("--falsifier", required=True)
    study_new.add_argument("--competing-explanation", required=True)
    study_new.add_argument("--status", default="planned")
    study_new.add_argument("--notes", default=None)
    study_new.add_argument("--overwrite", action="store_true")
    study_new.add_argument("--json", action="store_true", dest="as_json")
    study_readout = study_sub.add_parser("readout", help="Attach a frozen readout to an existing study card")
    study_readout.add_argument("study_id")
    study_readout.add_argument(
        "--status",
        required=True,
        choices=("supported", "falsified", "inconclusive", "abandoned"),
    )
    study_readout.add_argument("--conclusion", required=True)
    study_readout.add_argument("--comparison", required=True)
    study_readout.add_argument("--next-action", required=True)
    study_readout.add_argument("--receipt-refs", action="append", default=None)
    study_readout.add_argument("--json", action="store_true", dest="as_json")

    # Hugging Face publishing & Static Space deployment
    publish_parser = commands.add_parser("publish", help="Publish Forge evidence dataset and Static Leaderboard Space to Hugging Face")
    publish_parser.add_argument("--dry-run", action="store_true", help="Stage and validate locally with zero network calls")
    publish_parser.add_argument("--repo", default=DEFAULT_DATASET_REPO, help="Target HF Dataset repo ID")
    publish_parser.add_argument("--space-repo", default=DEFAULT_SPACE_REPO, help="Target HF Static Space repo ID")
    publish_parser.add_argument("--no-media", action="store_true", help="Skip collecting actual-training GIFs")
    publish_parser.add_argument("--archive-traces", action="store_true", help="Bundle bulk traces/cohorts into a content-addressed archive")
    publish_parser.add_argument("--deploy-space", action="store_true", help="Also validate/deploy ops/hf_space/ Static Space")
    publish_parser.add_argument("--verify", action="store_true", help="Verify live Hugging Face Dataset and Space HTTP surfaces")
    publish_parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default=None)
    publish_parser.add_argument("--view", default=None)
    publish_parser.add_argument("--commit-message", default=None)
    publish_parser.add_argument("--json", action="store_true", dest="as_json")
    for name in ("run", "compare", "board", "compile"):
        command = commands.add_parser(name)
        command.add_argument("--view", default=PRIMARY_VIEW.id)
        command.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
        if name == "run":
            command.add_argument("candidate", nargs="?", default=DEFAULT_FORGE_CANDIDATE)
            command.add_argument("--through-tier", type=int, default=1)
        elif name == "compare":
            command.add_argument("--candidate", action="append",
                                 help="Repeat to select candidates; default runs all declared online recipes")
            command.add_argument("--all-tasks", action="store_true",
                                 help="Measure every task, including stretch, even after numerical FAIL")
            command.add_argument("--resume", action="store_true",
                                 help="Resume unchanged completed runs from --all-tasks refresh audit")
    return parser


def main(argv=None):
    from .suite import PRIMARY_VIEW, REGISTRY, bootstrap_workspace

    parser = _build_parser()
    args = parser.parse_args(argv)
    workspace = StreamWorkspace(args.root, registry=REGISTRY)
    try:
        if args.command == "bootstrap":
            workspace = bootstrap_workspace(args.root)
            result = workspace.validate()
        elif args.command == "validate":
            result = workspace.validate()
        elif args.command == "robotics":
            from .suite import ROBOTICS_TASKS
            from .robotics_adapter import validate_controls
            workspace.validate()
            if args.controls_only:
                result = validate_controls(ROBOTICS_TASKS)
            else:
                result = {}
                for task in ROBOTICS_TASKS:
                    receipt = workspace.run_task(args.candidate, task.id, device=args.device)
                    result[task.id] = {name: receipt[name] for name in ("verdict", "terminal_passing", "cost", "live", "error")}
                    workspace.compile_reports(view_id=PRIMARY_VIEW.id, device=args.device)
                    if receipt["verdict"] in {"INVALID", "INCOMPLETE"}:
                        raise RuntimeError(f"{task.id}: {receipt['verdict']}: {receipt['error']}; fix execution before continuing")
        elif args.command == "rollout":
            from .suite import ROLLOUT_TASKS
            from .rollout_adapter import validate_controls
            workspace.validate()
            if args.controls_only:
                result = validate_controls(ROLLOUT_TASKS)
            else:
                result = {}
                for task in ROLLOUT_TASKS:
                    receipt = workspace.run_task(args.candidate, task.id, device=args.device)
                    result[task.id] = {name: receipt[name] for name in ("verdict", "terminal_passing", "cost", "live", "error")}
                    workspace.compile_reports(view_id=PRIMARY_VIEW.id, device=args.device)
                    if receipt["verdict"] in {"INVALID", "INCOMPLETE"}:
                        raise RuntimeError(f"{task.id}: {receipt['verdict']}: {receipt['error']}; fix execution before continuing")
        elif args.command in {"controls", "core"}:
            from .suite import MINIMAL_TASKS
            from .minimal_adapter import validate_controls
            workspace.validate()
            controls = validate_controls(MINIMAL_TASKS)
            result = {task_id: {name: value["verdict"] for name, value in outcomes.items()}
                      for task_id, outcomes in controls.items()}
            if args.command == "core":
                result = {}
                for task in MINIMAL_TASKS:
                    receipt = workspace.run_task(args.candidate, task.id, device=args.device)
                    result[task.id] = {"verdict": receipt["verdict"],
                        "terminal_passing": receipt["terminal_passing"], "cost": receipt["cost"],
                        "live": receipt["live"], "error": receipt["error"]}
                    workspace.compile_reports(view_id=PRIMARY_VIEW.id, device=args.device)
                    if receipt["verdict"] in {"INVALID", "INCOMPLETE"}:
                        raise RuntimeError(f"{task.id}: {receipt['verdict']}: {receipt['error']}; fix execution before continuing")
        elif args.command == "board":
            result = {cid: workspace.qualify(cid, args.view, device=args.device)
                      for cid in sorted(workspace.load_candidates())}
        elif args.command == "compile":
            result = workspace.compile_reports(view_id=args.view, device=args.device)
        elif args.command == "retier":
            result = workspace.retier(args.view, task_id=args.task, new_tier=args.tier,
                                       reason=args.reason).to_dict()
        elif args.command == "theory":
            from .theory_graph import (
                audit_theory_graph,
                build_capability_matrix,
                render_capability_matrix_markdown,
            )

            if args.theory_command == "audit":
                audit = audit_theory_graph(workspace.root)
                if args.as_json:
                    print(json.dumps(json_safe(audit), indent=2, sort_keys=True, allow_nan=False))
                else:
                    print(_format_theory_audit(audit))
                has_gaps = any(audit.get("gaps", {}).values())
                if not audit["ok"] or (args.strict and has_gaps):
                    return 2
                return 0
            matrix = build_capability_matrix(workspace.root)
            if args.as_json:
                print(json.dumps(json_safe(matrix), indent=2, sort_keys=True, allow_nan=False))
            else:
                print(render_capability_matrix_markdown(matrix), end="")
            return 0
        elif args.command == "discover":
            from .agent_loops import build_discovery_backlog, render_backlog_markdown

            backlog = build_discovery_backlog(workspace.root, loop_filter=args.loop, limit=args.limit)
            if args.as_json:
                print(json.dumps(json_safe(backlog), indent=2, sort_keys=True, allow_nan=False))
            else:
                print(render_backlog_markdown(backlog), end="")
            return 0
        elif args.command == "loop":
            from .agent_loops import (
                build_loop_prompt,
                record_loop_event,
                render_history_markdown,
                summarize_loop_history,
            )

            if args.loop_command == "prompt":
                if args.loop_type_pos and args.loop_type_flag and args.loop_type_pos != args.loop_type_flag:
                    raise ValueError(
                        f"conflicting loop types: positional {args.loop_type_pos!r} vs --loop {args.loop_type_flag!r}"
                    )
                loop_type = args.loop_type_flag or args.loop_type_pos
                if not loop_type:
                    raise ValueError("loop prompt requires a loop type (experiment, capability, theory, or hill_climb)")
                packet = build_loop_prompt(workspace.root, loop_type=loop_type, target_id=args.target)
                if args.as_json:
                    print(json.dumps(json_safe(packet), indent=2, sort_keys=True, allow_nan=False))
                else:
                    print(packet["prompt_markdown"], end="")
                return 0
            if args.loop_command == "log":
                event = record_loop_event(
                    workspace.root,
                    loop_type=args.loop_type,
                    action=args.action,
                    target_id=args.target,
                    status=args.status,
                    study_id=args.study_id,
                    summary=args.summary,
                    artifacts=_split_csv_args(args.artifacts) or None,
                )
                print(json.dumps(json_safe(event), indent=2, sort_keys=True, allow_nan=False))
                return 0
            history = summarize_loop_history(workspace.root, limit=args.limit)
            if args.as_json:
                print(json.dumps(json_safe(history), indent=2, sort_keys=True, allow_nan=False))
            else:
                print(render_history_markdown(history), end="")
            return 0
        elif args.command == "study":
            from .studies import create_study, list_studies, load_study, record_readout

            if args.study_command == "list":
                studies = list_studies(workspace.root)
                if args.as_json:
                    print(json.dumps(json_safe(studies), indent=2, sort_keys=True, allow_nan=False))
                else:
                    print(_format_study_list(studies))
                return 0
            if args.study_command == "show":
                study = load_study(workspace.root, args.study_id)
                if args.as_json:
                    print(json.dumps(json_safe(study), indent=2, sort_keys=True, allow_nan=False))
                else:
                    print(_format_study_detail(study))
                return 0
            if args.study_command == "new":
                path = create_study(
                    workspace.root,
                    id=args.id,
                    title=args.title,
                    loop_type=args.loop_type,
                    candidate=args.candidate,
                    control=args.control,
                    target_capabilities=_split_csv_args(args.target_capabilities),
                    target_theories=_split_csv_args(args.target_theories),
                    target_tasks=_split_csv_args(args.target_tasks),
                    hypothesis=args.hypothesis,
                    prediction=args.prediction,
                    falsifier=args.falsifier,
                    competing_explanation=args.competing_explanation,
                    status=args.status,
                    notes=args.notes,
                    overwrite=args.overwrite,
                )
                study = load_study(workspace.root, args.id)
                payload = {"path": str(path), "study": study}
                print(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False))
                return 0
            updated = record_readout(
                workspace.root,
                args.study_id,
                conclusion=args.conclusion,
                comparison=args.comparison,
                next_action=args.next_action,
                status=args.status,
                receipt_refs=_split_csv_args(args.receipt_refs) or None,
            )
            if args.as_json:
                print(json.dumps(json_safe(updated), indent=2, sort_keys=True, allow_nan=False))
            else:
                print(_format_study_detail(updated))
            return 0
        elif args.command == "publish":
            from .hf_publish import publish_hf_dataset, verify_hf_surfaces

            dataset_result = publish_hf_dataset(
                workspace.root,
                repo_id=args.repo,
                dry_run=args.dry_run,
                device=args.device,
                view_id=args.view,
                collect_media=not args.no_media,
                archive_traces=args.archive_traces,
                commit_message=args.commit_message,
            )
            output: dict = {"dataset": dataset_result}
            if args.deploy_space:
                deployer, space_dir = _load_space_deployer(workspace.root)
                output["space"] = deployer.deploy_space(
                    source_dir=space_dir,
                    space_id=args.space_repo,
                    dry_run=args.dry_run,
                )
            if args.verify:
                if args.dry_run:
                    output["verification"] = {"skipped": True, "reason": "dry_run"}
                else:
                    output["verification"] = verify_hf_surfaces(
                        dataset_repo=args.repo,
                        space_repo=args.space_repo,
                        revision=dataset_result.get("hf_revision"),
                    )
            print(json.dumps(json_safe(output), indent=2, sort_keys=True, allow_nan=False))
            if args.verify and not args.dry_run and not output["verification"].get("ok"):
                return 2
            return 0
        elif args.command == "compare":
            workspace.validate()
            if args.resume and not args.all_tasks:
                raise ValueError("--resume requires --all-tasks")
            if args.all_tasks:
                from .refresh import refresh_all
                result = refresh_all(workspace, args.view, device=args.device,
                                     candidates=args.candidate, resume=args.resume)
                print(json.dumps(json_safe(result), indent=2, sort_keys=True, allow_nan=False))
                return 0
            selected = args.candidate or sorted(
                (cid for cid in workspace.load_candidates() if cid.startswith("online-")),
                key=lambda cid: ("bispf" not in cid, cid),
            )
            result = {}
            for candidate in selected:
                result[candidate] = workspace.run_tier(candidate, args.view, device=args.device)
                workspace.compile_reports(view_id=args.view, device=args.device)
        else:
            workspace.validate()
            result = workspace.run_tier(args.candidate, args.view,
                                        through_tier=args.through_tier, device=args.device)
            workspace.compile_reports(view_id=args.view, device=args.device)
        print(json.dumps(json_safe(result), indent=2, sort_keys=True, allow_nan=False))
        return 0
    except (KeyError, ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        import sys
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
