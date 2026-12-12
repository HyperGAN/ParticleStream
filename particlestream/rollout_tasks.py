"""Deterministic 2D planar actuator-puck contact dynamics and closed-loop rollout scorers.

Task-owned physical laws, encodings, held-out rollout episodes, and analytic controls.
No trainer, optimizer, learned parameters, or recipe selection live here.

State vector ``s_t`` has 8 physical coordinates in metres:
    ``[x_a, y_a, x_o, y_o, w_ax, w_ay, w_ox, w_oy]``
where ``(x_a, y_a)`` is the planar actuator position (m), ``(x_o, y_o)`` is the free
puck position (m), and ``w = v * DT`` is per-step displacement velocity (m/step) so
all 8 coordinates share physical metre units on comparable scales.

At evaluation time, a candidate receives ONLY the initial state ``s_0`` and the
future action sequence ``(a_0, ..., a_{H-1})``. Its own decoded displacement
prediction ``hat_delta_h`` updates ``hat_s_{h+1} = hat_s_h + hat_delta_h``, which is
fed back autoregressively over ``H = 12`` steps without consulting the simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

TASK_ID = "seq_rollout_planar_body_closed_loop"
MODE = "planar_body_closed_loop"

DT = 0.05  # 20 Hz control step (seconds)
SUBSTEPS = 8
SUB_DT = DT / SUBSTEPS

ACTUATOR_MASS = 1.0  # kg
OBJECT_MASS = 0.5  # kg
ACTUATOR_RADIUS = 0.03  # m
OBJECT_RADIUS = 0.04  # m
CONTACT_RADIUS = ACTUATOR_RADIUS + OBJECT_RADIUS  # 0.07 m
CONTACT_GAP_TOL = 0.004  # 4 mm grazing tolerance for surface contact
CONTACT_PEN_TOL = 0.012  # 12 mm max physical elastic compression before deep interpenetration

MAX_FORCE = 4.0  # N
ACTUATOR_DAMPING = 5.5  # N*s/m
OBJECT_DAMPING = 1.2  # N*s/m
TABLE_MU = 0.16
GRAVITY = 9.81  # m/s^2
CONTACT_K = 650.0  # N/m unilateral Kelvin-Voigt stiffness
CONTACT_D = 20.0  # N*s/m contact normal damping
CONTACT_MU = 0.25  # stick-slip contact friction coefficient
VEL_EPS = 0.015  # m/s smooth Coulomb regularization

STATE_DIM = 8
ACTION_DIM = 2
STEPS = 480
EPISODE_LENGTH = 16
TRAINING_EPISODES = STEPS // EPISODE_LENGTH  # 30 episodes
EVAL_EPISODES = 8
HORIZON = 12
DELTA_SCALE_METRES = 0.05

POS_NORM = 0.25
VEL_NORM = 0.50
REL_POS_NORM = 0.10
GAP_NORM = 0.05

BOUNDS = (
    ("rollout_position_rmse_m", "<=", 0.015),
    ("horizon_relative_mse", "<=", 0.15),
    ("contact_consistency", ">=", 0.85),
    ("finite_fraction", "==", 1.0),
)

ONE_STEP_DIAGNOSTIC_STEPS = (0, 5)


@dataclass(frozen=True)
class RolloutEpisode:
    """One deterministic held-out closed-loop rollout trajectory."""

    episode: int
    initial_state: np.ndarray  # shape (8,)
    states: np.ndarray  # shape (HORIZON + 1, 8)
    actions: np.ndarray  # shape (HORIZON, 2)

    @property
    def target_states(self) -> np.ndarray:
        return self.states[1:]

    @property
    def deltas(self) -> np.ndarray:
        return self.states[1:] - self.states[:-1]


def physics_step(
    state: np.ndarray,
    action: np.ndarray,
    *,
    contact_enabled: bool = True,
) -> np.ndarray:
    """Advance the 8D physical state by one ``DT = 0.05 s`` step via symplectic Euler substeps."""
    s = np.asarray(state, dtype=np.float64)
    if s.shape != (STATE_DIM,) or not np.isfinite(s).all():
        raise ValueError("physical state must be a finite 8-element vector")
    u = np.asarray(action, dtype=np.float64)
    if u.shape != (ACTION_DIM,) or not np.isfinite(u).all():
        raise ValueError("control action must be a finite 2-element vector")
    u = np.clip(u, -1.0, 1.0)

    pa = s[0:2].copy()
    po = s[2:4].copy()
    va = s[4:6].copy() / DT
    vo = s[6:8].copy() / DT

    for _ in range(SUBSTEPS):
        f_contact = np.zeros(2, dtype=np.float64)
        if contact_enabled:
            diff = po - pa
            dist = float(np.linalg.norm(diff))
            pen = CONTACT_RADIUS - dist
            if pen > 0.0:
                normal = diff / max(dist, 1e-6)
                rel_v = va - vo
                vn = float(np.dot(rel_v, normal))
                fn = max(0.0, CONTACT_K * pen + CONTACT_D * vn)
                vt = rel_v - vn * normal
                vt_norm = float(np.linalg.norm(vt))
                ft = (CONTACT_MU * fn / math.sqrt(vt_norm * vt_norm + VEL_EPS * VEL_EPS)) * vt
                f_contact = fn * normal + ft

        vo_norm = float(np.linalg.norm(vo))
        f_table = (
            -(TABLE_MU * OBJECT_MASS * GRAVITY / math.sqrt(vo_norm * vo_norm + VEL_EPS * VEL_EPS)) * vo
            - OBJECT_DAMPING * vo
        )
        f_act = MAX_FORCE * u - ACTUATOR_DAMPING * va - f_contact

        va = va + SUB_DT * (f_act / ACTUATOR_MASS)
        vo = vo + SUB_DT * ((f_contact + f_table) / OBJECT_MASS)
        pa = pa + SUB_DT * va
        po = po + SUB_DT * vo

    return np.concatenate([pa, po, va * DT, vo * DT])


def contact_regime(positions_4d: np.ndarray) -> np.ndarray:
    """Classify actuator-puck separation into physical contact regimes.

    Returns:
      - ``0``: free space (``dist > CONTACT_RADIUS + CONTACT_GAP_TOL``)
      - ``1``: valid surface contact (``CONTACT_RADIUS - CONTACT_PEN_TOL <= dist <= CONTACT_RADIUS + CONTACT_GAP_TOL``)
      - ``-1``: unphysical deep interpenetration (``dist < CONTACT_RADIUS - CONTACT_PEN_TOL``)
    """
    pos = np.asarray(positions_4d, dtype=np.float64)
    pa = pos[..., 0:2]
    po = pos[..., 2:4]
    dist = np.linalg.norm(po - pa, axis=-1)
    regime = np.zeros(dist.shape, dtype=np.int64)
    in_band = (dist >= (CONTACT_RADIUS - CONTACT_PEN_TOL)) & (dist <= (CONTACT_RADIUS + CONTACT_GAP_TOL))
    penetrating = dist < (CONTACT_RADIUS - CONTACT_PEN_TOL)
    regime[in_band] = 1
    regime[penetrating] = -1
    return regime


def _frame(values: np.ndarray, *, device="cpu") -> torch.Tensor:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    if len(arr) not in {4, 8, 16, 32, 64} or not np.isfinite(arr).all():
        raise ValueError("rollout frame encoding requires 4/8/16/32/64 finite coordinates")
    flat = np.resize(arr, 64)
    return torch.tensor(flat.copy(), device=device).reshape(1, 1, 8, 8).detach()


def encode_state(state: np.ndarray, device="cpu") -> torch.Tensor:
    """Encode the 8D physical state strictly from ``state`` alone (zero simulator leakage)."""
    s = np.asarray(state, dtype=np.float64)
    if s.shape != (STATE_DIM,) or not np.isfinite(s).all():
        raise ValueError("rollout state encoding requires 8 finite coordinates")
    pa = s[0:2]
    po = s[2:4]
    va = s[4:6] / DT
    vo = s[6:8] / DT
    rel_p = po - pa
    rel_v = vo - va
    dist = float(np.linalg.norm(rel_p))
    normal = rel_p / max(dist, 1e-6)
    gap = dist - CONTACT_RADIUS
    rel_speed = float(np.linalg.norm(rel_v))
    features = np.array(
        [
            pa[0] / POS_NORM,
            pa[1] / POS_NORM,
            po[0] / POS_NORM,
            po[1] / POS_NORM,
            va[0] / VEL_NORM,
            va[1] / VEL_NORM,
            vo[0] / VEL_NORM,
            vo[1] / VEL_NORM,
            rel_p[0] / REL_POS_NORM,
            rel_p[1] / REL_POS_NORM,
            rel_v[0] / VEL_NORM,
            rel_v[1] / VEL_NORM,
            gap / GAP_NORM,
            normal[0],
            normal[1],
            rel_speed / VEL_NORM,
        ],
        dtype=np.float64,
    )
    return _frame(0.5 + 0.5 * np.tanh(features), device=device)


def encode_action(action: np.ndarray, device="cpu") -> torch.Tensor:
    """Encode 2D control action with zero-mean push-pull symmetry around 0.5."""
    u = np.asarray(action, dtype=np.float64)
    if u.shape != (ACTION_DIM,) or not np.isfinite(u).all():
        raise ValueError("rollout action encoding requires 2 finite coordinates")
    u = np.clip(u, -1.0, 1.0)
    code = np.array(
        [0.5 + 0.5 * u[0], 0.5 + 0.5 * u[1], 0.5 - 0.5 * u[0], 0.5 - 0.5 * u[1]],
        dtype=np.float64,
    )
    return _frame(code, device=device)


def encode_source(state: np.ndarray, action: np.ndarray, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return the two causal source frames ``(state_frame, action_frame)``."""
    return (encode_state(state, device=device), encode_action(action, device=device))


def encode_delta(delta: np.ndarray, device="cpu") -> torch.Tensor:
    """Invertible unbounded arctangent map over all 8 state-delta coordinates (8x exact tiling)."""
    d = np.asarray(delta, dtype=np.float64)
    if d.shape != (STATE_DIM,) or not np.isfinite(d).all():
        raise ValueError("physical state displacement must be a finite 8-element vector")
    return _frame(0.5 + np.arctan(d / DELTA_SCALE_METRES) / np.pi, device=device)


def decode_delta(frames: torch.Tensor) -> torch.Tensor:
    """Invert ``encode_delta`` from ``(N, 1, 8, 8)`` frames into ``(N, 8)`` double displacements."""
    if frames.ndim != 4 or tuple(frames.shape[1:]) != (1, 8, 8):
        raise ValueError("expected (N,1,8,8) rollout predictions")
    flat = frames.detach().flatten(1).double()
    code = torch.stack([flat[:, idx::STATE_DIM].mean(1) for idx in range(STATE_DIM)], dim=1)
    return torch.tan((code - 0.5) * torch.pi) * DELTA_SCALE_METRES


def sample_episode_plan(rng: torch.Generator, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample one initial state and deterministic excitation action sequence of length ``length``.

    Excitation is strictly task-owned and uses zero reward, success flag, or future lookahead.
    """
    if length < 1:
        raise ValueError("episode length must be positive")

    def u_rand(low: float, high: float) -> float:
        return float(low + (high - low) * torch.rand((), generator=rng).item())

    theta = u_rand(-math.pi, math.pi)
    d_hat = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    t_hat = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)

    po0 = np.array([u_rand(-0.08, 0.08), u_rand(-0.08, 0.08)], dtype=np.float64)
    standoff = u_rand(0.040, 0.075)
    lateral = u_rand(-0.025, 0.025)
    pa0 = po0 - (CONTACT_RADIUS + standoff) * d_hat + lateral * t_hat
    va0 = u_rand(0.04, 0.14) * d_hat + u_rand(-0.03, 0.03) * t_hat
    vo0 = np.zeros(2, dtype=np.float64)
    initial_state = np.concatenate([pa0, po0, va0 * DT, vo0 * DT])

    push_mag = u_rand(0.70, 1.0)
    steer = u_rand(-0.30, 0.30)
    release_step = int(torch.randint(8, 14, (), generator=rng).item())

    actions = []
    for step in range(length):
        noise = (torch.rand(ACTION_DIM, generator=rng).numpy() * 2.0 - 1.0) * 0.08
        if step < release_step:
            u = push_mag * d_hat + steer * math.sin(0.35 * step) * t_hat + noise
        else:
            u = -0.65 * d_hat + (0.55 if steer >= 0.0 else -0.55) * t_hat + noise
        actions.append(np.clip(u, -1.0, 1.0))
    return initial_state, np.stack(actions, axis=0)


def simulate_episode(initial_state: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Roll the true physics forward from ``initial_state`` under ``actions``."""
    s = np.asarray(initial_state, dtype=np.float64).copy()
    states = [s.copy()]
    for action in actions:
        s = physics_step(s, action)
        states.append(s.copy())
    return np.stack(states, axis=0)


def heldout_episodes(rng: torch.Generator, count: int = EVAL_EPISODES) -> tuple[RolloutEpisode, ...]:
    """Generate frozen held-out rollout episodes from the isolated named ``eval`` stream."""
    episodes = []
    for index in range(count):
        init_state, actions = sample_episode_plan(rng, HORIZON)
        states = simulate_episode(init_state, actions)
        # Sanity-check every ground-truth delta is finite and physically valid.
        for delta in states[1:] - states[:-1]:
            encode_delta(delta)
        episodes.append(RolloutEpisode(episode=index, initial_state=init_state, states=states, actions=actions))
    return tuple(episodes)


def score_rollouts(
    trajectories: np.ndarray | torch.Tensor,
    valid_steps: np.ndarray | torch.Tensor,
    cases: tuple[RolloutEpisode, ...] | list[RolloutEpisode],
    *,
    one_step_rmse_m: float | None = None,
) -> dict[str, float]:
    """Score closed-loop multi-step physical rollouts across all cases, particles, and horizon steps.

    Shapes:
      - ``trajectories``: ``(cases, particles, HORIZON, 8)`` or ``(cases, HORIZON, 8)``
      - ``valid_steps``: ``(cases, particles, HORIZON)`` or ``(cases, HORIZON)`` boolean mask
        (True iff every predicted frame up to and including step ``h`` is finite and in ``(0, 1)``)

    Every particle is scored; no best-of-N selection, no target snapping, and no masking away
    invalid or nonfinite trajectories.
    """
    trajs = trajectories.detach().cpu().numpy() if isinstance(trajectories, torch.Tensor) else np.asarray(trajectories)
    valid = valid_steps.detach().cpu().numpy() if isinstance(valid_steps, torch.Tensor) else np.asarray(valid_steps)
    trajs = np.asarray(trajs, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)

    if trajs.ndim == 3:
        trajs = trajs[:, None, :, :]
    if valid.ndim == 2:
        valid = valid[:, None, :]
    if (
        trajs.ndim != 4
        or trajs.shape[0] != len(cases)
        or trajs.shape[2:] != (HORIZON, STATE_DIM)
        or valid.shape != trajs.shape[:3]
        or trajs.shape[1] < 1
    ):
        raise ValueError("expected trajectories shaped (cases,particles,HORIZON,8) with matching valid_steps mask")

    step_finite = valid & np.isfinite(trajs).all(axis=-1)
    safe_trajs = np.where(step_finite[..., None], np.nan_to_num(trajs, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    true_trajs = np.stack([case.target_states for case in cases], axis=0)[:, None, :, :]  # (N, 1, H, 8)
    init_states = np.stack([case.initial_state for case in cases], axis=0)[:, None, None, :]  # (N, 1, 1, 8)

    pred_pos = safe_trajs[..., 0:4]
    true_pos = np.broadcast_to(true_trajs[..., 0:4], pred_pos.shape)
    persist_pos = np.broadcast_to(init_states[..., 0:4], pred_pos.shape)

    pos_err_sq = (pred_pos - true_pos) ** 2
    pos_err_sq = np.where(step_finite[..., None], pos_err_sq, 1e6)
    persist_err_sq = (persist_pos - true_pos) ** 2

    mse = float(pos_err_sq.mean())
    persist_mse = float(persist_err_sq.mean())
    rollout_pos_rmse = float(math.sqrt(mse))
    horizon_rel_mse = float(mse / max(persist_mse, 1e-16))
    step1_rmse = float(math.sqrt(float(pos_err_sq[:, :, 0, :].mean())))
    final_rmse = float(math.sqrt(float(pos_err_sq[:, :, -1, :].mean())))
    actuator_rmse = float(math.sqrt(float(pos_err_sq[..., 0:2].mean())))
    object_rmse = float(math.sqrt(float(pos_err_sq[..., 2:4].mean())))

    pred_vel = safe_trajs[..., 4:8] / DT
    true_vel = np.broadcast_to(true_trajs[..., 4:8] / DT, pred_vel.shape)
    vel_err_sq = np.where(step_finite[..., None], (pred_vel - true_vel) ** 2, 1e6)
    velocity_rmse = float(math.sqrt(float(vel_err_sq.mean())))

    true_regime = contact_regime(true_pos)
    pred_regime = np.where(step_finite, contact_regime(pred_pos), -1)

    true_contact = true_regime == 1
    true_free = true_regime == 0
    contact_hits = (pred_regime == 1) & true_contact
    free_hits = (pred_regime == 0) & true_free
    tpr = float(contact_hits.sum()) / max(float(true_contact.sum()), 1.0)
    tnr = float(free_hits.sum()) / max(float(true_free.sum()), 1.0)
    contact_consistency = 0.5 * (tpr + tnr)
    contact_match_rate = float((pred_regime == true_regime).mean())
    penetration_rate = float((pred_regime == -1).mean())

    metrics = {
        "rollout_position_rmse_m": rollout_pos_rmse,
        "horizon_relative_mse": horizon_rel_mse,
        "persistence_rmse_m": float(math.sqrt(persist_mse)),
        "contact_consistency": contact_consistency,
        "contact_match_rate": contact_match_rate,
        "penetration_rate": penetration_rate,
        "contact_fraction": float(true_contact.mean()),
        "step1_position_rmse_m": step1_rmse,
        "final_step_position_rmse_m": final_rmse,
        "actuator_rollout_rmse_m": actuator_rmse,
        "object_rollout_rmse_m": object_rmse,
        "velocity_rollout_rmse_mps": velocity_rmse,
        "finite_fraction": float(step_finite.mean()),
    }
    if one_step_rmse_m is not None:
        metrics["one_step_position_rmse_m"] = float(one_step_rmse_m)
        metrics["rollout_amplification_ratio"] = float(rollout_pos_rmse / max(float(one_step_rmse_m), 1e-6))
    return metrics


def _rollout_control(cases: tuple[RolloutEpisode, ...], step_fn) -> tuple[np.ndarray, np.ndarray]:
    """Run an analytic predictor through the exact closed-loop encode/decode rollout loop."""
    trajs = np.zeros((len(cases), 1, HORIZON, STATE_DIM), dtype=np.float64)
    valid = np.ones((len(cases), 1, HORIZON), dtype=bool)
    for ci, case in enumerate(cases):
        hat_s = case.initial_state.copy()
        history = [hat_s.copy()]
        alive = True
        for h in range(HORIZON):
            if not alive:
                valid[ci, 0, h] = False
                trajs[ci, 0, h] = np.nan
                continue
            delta = step_fn(hat_s, case.actions[h], ci, h, history)
            if delta is None or not np.isfinite(delta).all():
                alive = False
                valid[ci, 0, h] = False
                trajs[ci, 0, h] = np.nan
                continue
            frame = encode_delta(delta)
            ok = bool(torch.isfinite(frame).all()) and bool(((frame > 0.0) & (frame < 1.0)).all())
            if not ok:
                alive = False
                valid[ci, 0, h] = False
                trajs[ci, 0, h] = np.nan
                continue
            decoded = decode_delta(frame)[0].numpy()
            hat_s = hat_s + decoded
            history.append(hat_s.copy())
            trajs[ci, 0, h] = hat_s
    return trajs, valid


def control_scores(cases: tuple[RolloutEpisode, ...]) -> dict[str, dict[str, float]]:
    """Score oracle and destructive closed-loop shortcut controls through ``score_rollouts``."""
    noise_rng = np.random.default_rng(12345)
    random_deltas = noise_rng.normal(0.0, 0.015, size=(len(cases), HORIZON, STATE_DIM))
    small_bias = np.array([0.0028, -0.0028, 0.0, 0.0, 0.0012, -0.0012, 0.0, 0.0], dtype=np.float64)

    predictors = {
        "oracle": lambda s, u, ci, h, hist: physics_step(s, u) - s,
        "static_persistence": lambda s, u, ci, h, hist: np.zeros(STATE_DIM, dtype=np.float64),
        "open_loop_frozen_state": lambda s, u, ci, h, hist: physics_step(cases[ci].initial_state, u) - cases[ci].initial_state,
        "lagged_state_rollout": lambda s, u, ci, h, hist: (
            physics_step(hist[max(0, len(hist) - 3)], u) - hist[max(0, len(hist) - 3)]
        ),
        "one_step_biased_drift": lambda s, u, ci, h, hist: (physics_step(s, u) - s) + small_bias,
        "free_space_only": lambda s, u, ci, h, hist: physics_step(s, u, contact_enabled=False) - s,
        "opposite_action": lambda s, u, ci, h, hist: physics_step(s, -u) - s,
        "wrong_dynamics_random": lambda s, u, ci, h, hist: random_deltas[ci, h],
        "shuffled_episodes": lambda s, u, ci, h, hist: cases[(ci + 1) % len(cases)].deltas[h],
        "nonfinite_output": lambda s, u, ci, h, hist: (
            np.full(STATE_DIM, np.nan, dtype=np.float64) if (ci == 0 and h == 0) else (physics_step(s, u) - s)
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for name, fn in predictors.items():
        trajs, valid = _rollout_control(cases, fn)
        results[name] = score_rollouts(trajs, valid, cases)
    return results


def validate_controls(task, cases: tuple[RolloutEpisode, ...]) -> dict[str, dict]:
    """Verify oracle PASS and every destructive closed-loop control FAIL against ``task.thresholds``."""
    results = {}
    for name, metrics in control_scores(cases).items():
        passed = all(bound.check(metrics.get(bound.metric, float("nan"))) for bound in task.thresholds)
        if passed != (name == "oracle"):
            raise ValueError(f"{task.id}: {name} control unexpectedly {'passed' if passed else 'failed'}")
        results[name] = {"verdict": "PASS" if passed else "FAIL", "metrics": metrics}
    return results


def rollout_manifest() -> dict:
    """JSON-safe immutable physics law and evaluation protocol manifest."""
    return {
        "schema_version": 1,
        "law": "planar_2body_kelvin_voigt_coulomb_contact_v1",
        "dt_seconds": DT,
        "substeps": SUBSTEPS,
        "actuator_mass_kg": ACTUATOR_MASS,
        "object_mass_kg": OBJECT_MASS,
        "actuator_radius_m": ACTUATOR_RADIUS,
        "object_radius_m": OBJECT_RADIUS,
        "contact_radius_m": CONTACT_RADIUS,
        "contact_gap_tol_m": CONTACT_GAP_TOL,
        "contact_pen_tol_m": CONTACT_PEN_TOL,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "episode_length": EPISODE_LENGTH,
        "training_episodes": TRAINING_EPISODES,
        "eval_episodes": EVAL_EPISODES,
        "rollout_horizon": HORIZON,
        "delta_scale_metres": DELTA_SCALE_METRES,
        "bounds": [list(bound) for bound in BOUNDS],
    }
