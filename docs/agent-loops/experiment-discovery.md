# Loop 1: Experiment Discovery Playbook

**Goal:** Close an unisolated capability, untested theory, `no_probe` matrix cell, or bypassable task by adding a fast, discriminating `batch_size=1` task with verified controls and gate witnesses.

## Entry Triggers

- `audit.gaps.unisolated_capabilities` or `audit.gaps.unexercised_capabilities`
- `audit.gaps.untested_theories` (a theory has zero deduced tasks)
- Matrix cells showing `no_probe`, or a known shortcut bypass in an existing task

Pull the prompt packet first:

```bash
particlestream loop prompt --loop experiment [--target <capability_or_theory_id>]
```

## Procedure

1. **Confirm the gap is real.** Check `configs/forge/capabilities.json`, `configs/forge/theory.json`, and existing tasks under `configs/forge/tasks/` so you do not duplicate an existing probe.
2. **Design a minimal causal contrast (`batch_size=1`).**
   - Pick the smallest sequential stream (typically `96`–`480` updates, `24` checks, last `5` consecutive terminal checks passing) where rival explanations predict different numerical outcomes.
   - Use a 2-arm or 3-arm causal contrast when needed (e.g., streaming vs. correlated dwell, or matched geometry with vs. without contact discontinuities) while keeping architecture, stream law, initial prior capacity, and evaluation cadence task-owned.
   - Reuse an existing adapter (`seq_image`, `minimal_probe`, `gym_robotics`) whenever possible; avoid creating one-off single-task adapter modules.
3. **Establish the scorer and controls before training.**
   - Declare explicit numerical `bounds` (`MetricBound`) with finite-output enforcement.
   - Implement at least one **oracle PASS** control and concrete **destructive FAIL** controls tailored to the capability's `bypass_risks` (e.g., persistence/no-motion, latest-mode-only, cue erasure, shuffled pairs, collapsed variance, nonfinite outputs).
   - Ensure the run renders an actual-training `goal.gif` from real saved observations (`optimizer_updates_added = 0`).
4. **Bind capabilities inline on the task.**
   - Update `particlestream/task_capabilities.py` (and `particlestream bootstrap`) so `configs/forge/tasks/<task_id>.json` carries inline:
     - `capabilities: {"isolates": [...], "exercises": [...]}` (strictly disjoint)
     - `isolation_metrics: {<cap_id>: [<declared_bound_metric_names>]}` (every isolated capability must point to >=1 real threshold in `evaluation.thresholds` / `bounds`)
   - Never add a sidecar documentation file and never tag theories directly on the task.
5. **Run baseline measurement & verify.**
   - Run controls first, then evaluate the frontier baseline recipe at `batch_size=1`, `seed=0` (local GPU or `python ops/colab_forge.py run --mode tasks --tasks <task_id> --workers 2`).
   - Record an honest baseline `FAIL` if the frontier fails — a faithful failure proves the probe has discriminative power.

## Verification Gates

```bash
particlestream bootstrap
particlestream validate
particlestream theory audit
particlestream controls
particlestream robotics --controls-only
pytest -q tests/
python scripts/check_repo_bloat.py
particlestream loop log \
  --loop experiment --action verify_probe --target <target_id> \
  --status verified --artifact configs/forge/tasks/<task_id>.json \
  --summary "Added isolating batch_size=1 probe <task_id> with oracle PASS and destructive FAIL controls"
```

## Stop Conditions

- Any destructive control passes -> tighten the scorer before running training.
- Task requires `batch_size > 1`, seed tuning, or host-owned training repairs -> reject the design and log `status="blocked"`.
- Keep raw traces and GIFs out of Git; publish actual-training GIFs to Hugging Face (`python -m particlestream.hf_publish publish`).
