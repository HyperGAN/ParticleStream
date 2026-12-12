# Loop 2: Capability Discovery Playbook

**Goal:** Turn an unexplained frontier failure, split `partial` capability cell, blocked contract, or shortcut pass into a crisp, strictly **problem-side** capability in `configs/forge/capabilities.json` bound cleanly to tasks.

## Entry Triggers

- A capability cell is `partial` (some isolated tasks pass while others fail under the same global recipe), suggesting either two conflated demands or a shortcut bypass.
- All measured families fail a task/capability and prior hill-climb studies were falsified.
- A task is unannotated or exhibits a surprise pass/failure not captured by existing capabilities.

Pull the prompt packet first:

```bash
particlestream loop prompt --loop capability [--target <capability_or_task_id>]
```

## Procedure

1. **Diagnose mechanistically from saved observables.**
   - Inspect receipts, per-check trajectories, failed bounds, and destructive control margins in `reports/forge/EXPERIMENT_MEMORY.md` and `docs/theory-learnings.md`.
   - Never guess from scalar loss curves or single GIF frames. Identify *what observable demand* separates passing tasks from failing tasks.
2. **Enforce the strict problem-side boundary.**
   - A capability describes **what the learner must be able to do**, never **how** a recipe solves it.
   - Forbidden terms (enforced by `check_mechanism_bleed` in `particlestream/theory_graph.py`): algorithm, optimizer, prior, and recipe names (`bcap`, `gail`, `transport`, `subspace`, `residual`, `ema`, `adam`, `dualnorm`, `unified`, `bispf`, `ka2`, `replay`, `krr`, `rls`, etc.).
   - Valid examples: `predict_discontinuous_contact_impulse`, `retain_nonuniform_mode_mass_under_dwell`, `disambiguate_velocity_from_single_frame_history`.
3. **Register or split the capability in `configs/forge/capabilities.json`.**
   - Specify `id` (snake_case), `title`, `description`, `domain_scope`, `primary_observables` (non-empty), and `bypass_risks` (concrete shortcuts that could fake a pass).
   - Keep theory links strictly unidirectional in `configs/forge/theory.json` (`theory -> capabilities`) rather than duplicating links on capabilities; leaving a new capability unbound in `configs/forge/theory.json` automatically surfaces it under `unexplained_capabilities` and queues a follow-up `theory` discovery loop instead of inventing premature math.
4. **Update inline task bindings.**
   - Update `particlestream/task_capabilities.py` and task JSONs under `configs/forge/tasks/` so:
     - Tasks with direct discriminating gates and controls list the capability in `capabilities.isolates` AND map it in `isolation_metrics` to declared task threshold names.
     - Compound or bypassable tasks move the capability to `capabilities.exercises` (never `isolates`).
   - If the new capability has no isolating task yet, leave it unisolated — that cleanly queues an `experiment` discovery loop.

## Verification Gates

```bash
particlestream bootstrap
particlestream validate
particlestream theory audit
pytest -q tests/test_theory_graph.py tests/test_agent_loops.py
python scripts/check_repo_bloat.py
particlestream loop log \
  --loop capability --action audit_capability --target <capability_id> \
  --status audited --artifact configs/forge/capabilities.json \
  --summary "Defined problem-side capability <capability_id>; queued follow-up experiment/theory gaps"
```

## Stop Conditions

- Mechanism-bleed guard flags any term in `id`, `title`, or `description` -> rewrite purely in terms of observable learner behavior.
- Observed difference is caused by a software bug or `INVALID`/`INCOMPLETE` execution rather than a learning demand -> fix the execution bug first and log `status="blocked"`.
