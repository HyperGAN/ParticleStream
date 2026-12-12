"""Closed-loop multi-step physical rollout task adapter for ParticleStream Forge.

Lives in its own dedicated module pair (``rollout_adapter.py`` + ``rollout_tasks.py``)
so existing ``seq_image``, ``minimal_probe``, and ``gym_robotics`` implementation
digests and committed receipts remain 100% unchanged and valid.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import torch
from particlegan_forge import MetricBound, NamedStreams, TaskSpec, file_hash, has_nonfinite, render_training_gif

from . import rollout_tasks as data
from .minimal_adapter import _build, _probe
from .minimal_online import PairedOnlineSession, isolated_session, prepare_prefix
from .online import validate_execution_policy

PROBE_ROWS = (0, 8, 16, 24)


def implementation(base, package_dir=None):
    from .minimal_adapter import implementation as minimal_implementation

    root = Path(__file__).resolve().parent if package_dir is None else Path(package_dir)
    return {
        **minimal_implementation(base, package_dir=root),
        **{name: file_hash(root / name) for name in ("rollout_adapter.py", "rollout_tasks.py")},
    }


def make_tasks(base) -> list[TaskSpec]:
    return [
        TaskSpec(
            id=data.TASK_ID,
            description=(
                "Sustain 12-step autoregressive closed-loop physical rollout of a 2D planar "
                "actuator-puck contact system by feeding predicted states back alongside future actions."
            ),
            adapter="physical_rollout",
            steps=data.STEPS,
            batch_size=1,
            num_particles=32,
            z_dim=8,
            prior_kind="mog",
            prior_sigma=0.025,
            thresholds=[MetricBound(*bound) for bound in data.BOUNDS],
            host_definition={
                "mode": data.MODE,
                "width": 16,
                "context_dim": 16,
                "qualification_tier": 3,
                "implementation": implementation(base),
                "protocol": "physical_closed_loop_rollout_v1",
                "data_manifest": data.rollout_manifest(),
                "episode_length": data.EPISODE_LENGTH,
                "training_episodes": data.TRAINING_EPISODES,
                "target": "planar_actuator_and_puck_position_and_step_velocity_8d",
                "encoding": {
                    "source": "tanh_physical_state_16x4_then_push_pull_action_4x16_two_frames",
                    "target": "repeated_8d_state_delta_invertible_atan_no_clipping",
                    "delta_scale_metres": data.DELTA_SCALE_METRES,
                },
                "policy": "fixed_task_excitation_v1; no reward or success feedback",
                "evaluation": {
                    "episodes": data.EVAL_EPISODES,
                    "horizon": data.HORIZON,
                    "closed_loop": True,
                    "teacher_forcing_during_rollout": False,
                    "split": "separate_named_eval_stream; never trained",
                    "metric_units": "metres; all particles scored",
                    "frozen_episodes": True,
                },
                "sampling": {
                    "law": "four_clean_centers_v1",
                    "rows": list(PROBE_ROWS),
                    "eval_output_noise": "none",
                    "weights": "live",
                    "best_of_n": False,
                },
                "online_contract": {
                    "optimizer_batch": 1,
                    "arrival_batch": 1,
                    "replay": "none",
                    "gradient_accumulation_steps": 1,
                    "source_only_arrivals": 2 * data.STEPS,
                    "target_timing": "predict_before_physics_step",
                    "target_memory_writes": 0,
                },
            },
        )
    ]


class RolloutSession(PairedOnlineSession):
    """Causal two-frame ``(state, action) -> predict() -> observe_target(delta)`` session."""

    def source_pair(self, state_frame: torch.Tensor, action_frame: torch.Tensor):
        super().source(state_frame)
        prepare_prefix(self, [action_frame], reset=False)
        self.source_only_arrivals += 1


def validate_controls(tasks) -> dict[str, dict]:
    """Validate oracle PASS and destructive closed-loop FAIL controls on CPU under seed 0."""
    results = {}
    for task in tasks:
        streams = NamedStreams(seed=0)
        rng = streams.generator("eval", component="rollout", purpose="heldout_episodes", device="cpu")
        with streams.isolated_evaluation():
            cases = data.heldout_episodes(rng)
            results[task.id] = data.validate_controls(task, cases)
    return results


@torch.no_grad()
def _evaluate(session, cases, eval_rng, device):
    """Run autoregressive closed-loop H-step rollouts + 1-step teacher-forced diagnostic.

    Caller must wrap this call inside ``streams.isolated_evaluation()`` and
    ``isolated_session(session)``.
    """
    simulated = deepcopy(session.memory) if session.memory is not None else None
    zero = torch.zeros(1, session.trainer.prior.z_dim, device=device)

    n_cases = len(cases)
    n_rows = len(PROBE_ROWS)
    trajs = np.zeros((n_cases, n_rows, data.HORIZON, data.STATE_DIM), dtype=np.float64)
    valid = np.ones((n_cases, n_rows, data.HORIZON), dtype=bool)
    sample_frames: list[torch.Tensor] = []

    for ci, case in enumerate(cases):
        for ri, row in enumerate(PROBE_ROWS):
            hat_s = case.initial_state.copy()
            alive = True
            last_frame = torch.full((1, 1, 8, 8), 0.5, device=device)
            for h in range(data.HORIZON):
                if not alive:
                    valid[ci, ri, h] = False
                    trajs[ci, ri, h] = np.nan
                    continue
                state_f, action_f = data.encode_source(hat_s, case.actions[h], device=device)
                prepare_prefix(session, [state_f, action_f], reset=True, memory=simulated)
                frame = _probe(session, row, zero, eval_rng)
                last_frame = frame
                ok = bool(torch.isfinite(frame).all()) and bool(((frame > 0.0) & (frame < 1.0)).all())
                if not ok:
                    alive = False
                    valid[ci, ri, h] = False
                    trajs[ci, ri, h] = np.nan
                    continue
                delta = data.decode_delta(frame)[0].detach().cpu().numpy()
                next_s = hat_s + delta
                if not np.isfinite(next_s).all():
                    alive = False
                    valid[ci, ri, h] = False
                    trajs[ci, ri, h] = np.nan
                    continue
                hat_s = next_s
                trajs[ci, ri, h] = hat_s
            if ri == 0:
                sample_frames.append(last_frame.detach().cpu())

    # Lightweight 1-step teacher-forced diagnostic on the exact same held-out episodes
    # (1 free-space step + 1 active-contact step per case) for Theory 7 amplification tracking.
    one_step_sq_errors: list[float] = []
    for case in cases:
        for h in data.ONE_STEP_DIAGNOSTIC_STEPS:
            state_f, action_f = data.encode_source(case.states[h], case.actions[h], device=device)
            true_delta_pos = case.deltas[h, :4]
            for row in PROBE_ROWS:
                prepare_prefix(session, [state_f, action_f], reset=True, memory=simulated)
                frame = _probe(session, row, zero, eval_rng)
                ok = bool(torch.isfinite(frame).all()) and bool(((frame > 0.0) & (frame < 1.0)).all())
                if ok:
                    pred_pos = data.decode_delta(frame)[0, :4].detach().cpu().numpy()
                    err = float(np.mean((pred_pos - true_delta_pos) ** 2))
                    one_step_sq_errors.append(err if np.isfinite(err) else 1e6)
                else:
                    one_step_sq_errors.append(1e6)
    one_step_rmse = float(np.sqrt(np.mean(one_step_sq_errors))) if one_step_sq_errors else 0.0

    metrics = data.score_rollouts(trajs, valid, cases, one_step_rmse_m=one_step_rmse)
    return metrics, torch.cat(sample_frames, dim=0)


def run_rollout_task(
    *,
    task,
    candidate,
    streams,
    attempt_dir,
    workspace_root=None,
    device="cpu",
    steps_override=None,
    log_event=None,
):
    validate_execution_policy(candidate)
    if task.batch_size != 1:
        raise ValueError("physical rollout requires sequential batch_size=1")
    steps = task.steps if steps_override is None else int(steps_override)
    started = time.perf_counter()

    eval_rng = streams.generator("eval", component="rollout", purpose="heldout_episodes", device="cpu")
    with streams.isolated_evaluation():
        cases = data.heldout_episodes(eval_rng)
        controls = data.validate_controls(task, cases)
    deviations = streams.last_eval_audit["unintended_rng_deviations"]

    trainer, g, d, memory, recipe = _build(task, candidate, streams, steps, device)
    session = RolloutSession(
        trainer,
        g,
        d,
        memory,
        serving_generator=streams.generator("eval", component="serving", purpose="prediction", device=device),
    )
    probe_rng = streams.generator("eval", component="rollout", purpose="probes", device=device)
    data_rng = streams.generator("data", component="rollout", purpose="training_episodes", device="cpu")

    phase = ["training"]
    counters = {
        f"{p}_{m}_forwards": 0
        for p in ("training", "serving", "evaluation")
        for m in ("g", "d")
    }
    hooks = []
    for model, name in ((g, "g"), (d, "d")):
        def count(module, args, name=name):
            if len(args[0]) != 1:
                raise ValueError("physical rollout model forwards require batch_size=1")
            counters[f"{phase[0]}_{name}_forwards"] += 1

        hooks.append(model.register_forward_pre_hook(count))

    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    checkpoints = (
        set(task.observation_steps())
        if steps_override is None
        else {
            max(1, round(i * steps / min(steps, task.observations)))
            for i in range(1, min(steps, task.observations) + 1)
        }
    )

    target_bank_np = torch.cat([data.encode_delta(case.deltas[-1]) for case in cases], dim=0).numpy()
    observations, gif_frames, prequential_errors = [], [], []
    all_finite = True
    evaluation_seconds = 0.0
    episode_resets = 0
    current_state = None
    episode_actions = None

    try:
        for step in range(1, steps + 1):
            ep_step = (step - 1) % data.EPISODE_LENGTH
            if ep_step == 0:
                current_state, episode_actions = data.sample_episode_plan(data_rng, data.EPISODE_LENGTH)
                episode_resets += 1
            action = episode_actions[ep_step]
            state_frame, action_frame = data.encode_source(current_state, action, device=device)
            session.source_pair(state_frame, action_frame)

            phase[0] = "serving"
            # Predict strictly before advancing the physical simulator.
            with streams.isolated_evaluation():
                prediction = session.predict()
            deviations += streams.last_eval_audit["unintended_rng_deviations"]

            next_state = data.physics_step(current_state, action)
            delta = next_state - current_state
            target = data.encode_delta(delta, device=device)

            pred_ok = bool(torch.isfinite(prediction).all()) and bool(((prediction > 0.0) & (prediction < 1.0)).all())
            if pred_ok:
                pred_pos_delta = data.decode_delta(prediction)[0, :4].detach().cpu().numpy()
                prequential_errors.append(float(np.sqrt(np.mean((pred_pos_delta - delta[:4]) ** 2))))
            else:
                prequential_errors.append(1e3)

            phase[0] = "training"
            stats = session.observe_target(target)
            all_finite &= not has_nonfinite(stats)
            all_finite &= all(
                bool(torch.isfinite(p).all()) and (p.grad is None or bool(torch.isfinite(p.grad).all()))
                for model in (g, d, trainer.prior)
                for p in model.parameters()
            )
            current_state = next_state

            if step not in checkpoints:
                continue

            phase[0] = "evaluation"
            t0 = time.perf_counter()
            with streams.isolated_evaluation(), isolated_session(session):
                metrics, sample_images = _evaluate(session, cases, probe_rng, device)
            evaluation_seconds += time.perf_counter() - t0
            deviations += streams.last_eval_audit["unintended_rng_deviations"]

            metrics["live_prequential_rmse_m"] = sum(prequential_errors) / len(prequential_errors)
            prequential_errors.clear()
            passed = all(bound.check(metrics.get(bound.metric, float("nan"))) for bound in task.thresholds)
            observations.append({"step": step, "metrics": metrics})
            gif_frames.append(
                {
                    "step": step,
                    "passed": passed,
                    "metrics": metrics,
                    "current_stream_image": target.detach().cpu().numpy(),
                    "target_images": target_bank_np,
                    "sample_images": sample_images.numpy(),
                }
            )
            if log_event is not None:
                log_event("observation", step=step, passed=passed, metrics=metrics)
    finally:
        for hook in hooks:
            hook.remove()

    elapsed = time.perf_counter() - started
    stable = len(gif_frames) >= task.minimum_stable_checks and all(
        frame["passed"] for frame in gif_frames[-task.minimum_stable_checks :]
    )
    verdict = (
        "INVALID"
        if deviations
        else "INCOMPLETE"
        if steps != task.steps
        else "PASS"
        if stable and all_finite
        else "FAIL"
    )
    gif = render_training_gif(
        gif_frames,
        attempt_dir / "goal.gif",
        task_id=task.id,
        candidate_id=candidate.id,
        verdict=verdict,
        primary_metric="rollout_position_rmse_m",
    )
    relative = f"gifs/{candidate.id}_{task.id}.gif"
    if workspace_root is not None and steps == task.steps:
        destination = Path(workspace_root) / "reports/forge" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(attempt_dir / "goal.gif", destination)

    from .tier1 import candidate_implementation

    return {
        "observations": observations,
        "completed_steps": steps,
        "all_finite": all_finite,
        "unintended_rng_deviations": deviations,
        "artifacts": {
            "goal_gif": relative,
            "gif_sha256": gif["sha256"],
            "implementation": task.host_definition["implementation"],
            "candidate_implementation": candidate_implementation(candidate),
            "particlegan_version": version("particlegan"),
            "torch_version": torch.__version__,
            "resolved_recipe": asdict(recipe),
            "recipe_delta": {},
            "memory_policy": candidate.memory_policy,
            "online_execution": {
                **session.diagnostics(),
                "episode_resets": episode_resets,
                "observation_contract": "state_then_action_then_predict_then_physics_step_then_target_v1",
            },
            "sampling": task.host_definition["sampling"],
            "controls": controls,
            "evaluation_cases": len(cases),
            "rollout_horizon": data.HORIZON,
            "compute": {
                **counters,
                "optimizer_updates": session.updates,
                "training_and_evaluation_seconds": elapsed,
                "evaluation_seconds": evaluation_seconds,
                "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "cuda_peak_allocated_bytes": (
                    torch.cuda.max_memory_allocated(device) if str(device).startswith("cuda") else 0
                ),
                "generator_parameters": sum(p.numel() for p in g.parameters()),
                "critic_parameters": sum(p.numel() for p in d.parameters()),
            },
            **({"transport": trainer.transport_diagnostics()} if hasattr(trainer, "transport_diagnostics") else {}),
        },
    }
