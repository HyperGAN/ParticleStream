# Loop 4: Recipe Hill-Climb Playbook

**Goal:** Close the highest-leverage failing isolated capability on the frontier family using **one global recipe** at `batch_size=1`, `seed=0`, bounded by a frozen study card, without regressing required tasks.

## Entry Triggers

- Frontier family has `status="fail"` or `"partial"` on an isolated capability in the Capability × Family matrix (especially universal gaps with 0 passing families).
- Frontier family has `status="not_run"` on an isolated capability (measure baseline first before editing any recipe).
- An open `planned` / `ready` `hill_climb` study card exists under `configs/forge/studies/`.

Pull the prompt packet first:

```bash
particlestream loop prompt --loop hill_climb [--target <capability_id>]
```

## Procedure

1. **Recall prior evidence before touching code.**
   - Read `reports/forge/EXPERIMENT_MEMORY.md`, `reports/forge/technique-inventory.md`, `docs/theory-learnings.md`, and `particlestream loop history` (check `dead_ends` so you do not repeat falsified ideas).
2. **Create and freeze a study card (`configs/forge/studies/<study_id>.json`).**
   - Declare `id`, `title`, `loop_type="hill_climb"`, `candidate`, `control` (current frontier), `target_capabilities`, `target_theories`, `target_tasks`, `hypothesis`, `prediction`, `falsifier`, `competing_explanation`, and protocol (`batch_size=1`, `seed=0`).
   - Declare an explicit, minimal **global recipe delta** on the candidate — never per-task overrides, never host-owned training repairs, never seed-only changes.
3. **Execute at `batch_size=1`, `seed=0` (local GPU or 2 Colab workers).**
   - Local GPUs: stack on busy GPUs (do not wait for GPUs to be free):
     ```bash
     particlestream compare --candidate <candidate_id> --all-tasks --device cuda
     tail -F runs/forge/events.jsonl
     ```
   - Or dispatch across both Colab GPU instances (zero secrets on Colab VMs):
     ```bash
     python ops/colab_forge.py status
     python ops/colab_forge.py plan --mode candidates --candidates <candidate_id> --workers 2
     python ops/colab_forge.py run  --mode candidates --candidates <candidate_id> --workers 2
     ```
4. **Apply strict multi-gate acceptance.**
   - All 10 required Tier 1 tasks must remain `PASS` (last 5/5 terminal checks), plus verify no regression on previously passing stretch tasks.
   - Keep `FAIL` distinct from `INVALID`/`INCOMPLETE`/`BLOCKED`. If `INVALID` or `INCOMPLETE`, stop and repair execution.
5. **Freeze readout & refresh single leaderboard + Hugging Face.**
   - Record the readout (`conclusion`, `comparison`, `next_action`, `status`, `receipt_refs`) on the study card — including honest failures.
   - Regenerate `reports/forge/technique-inventory.md` (`particlestream compile --device cuda`), update `docs/theory-learnings.md` if findings shift understanding, verify HF publish + Space dry-run, and check repo bloat.
   - Commit and push; verify the standing `develop -> master` PR links to `develop/reports/forge/technique-inventory.md`.

## Verification Gates

```bash
particlestream validate
particlestream theory audit
particlestream compile --device cuda
python -m particlestream.hf_publish publish --dry-run
python ops/hf_space/deploy.py --dry-run
python scripts/check_repo_bloat.py
pytest -q tests/
particlestream loop log \
  --loop hill_climb --action freeze_readout --target <capability_id> \
  --status verified --study <study_id> \
  --artifact configs/forge/studies/<study_id>.json \
  --artifact reports/forge/technique-inventory.md \
  --summary "<measured pass/fail count, key metric deltas, and recommendation>"
```

## Stop Conditions

- Preregistered falsifier triggers or required Tier 1 regresses -> record `status="falsified"`, keep the honest failure visible, and route back to `capability` or `theory` discovery rather than tuning hyperparameters blindly.
- Never commit bulk GIFs/traces under `reports/forge/`; upload actual-training GIFs to `HyperGAN/particlestream-forge-evidence` instead.
