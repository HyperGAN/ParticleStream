# 2-Worker Google Colab Forge Runbook (`ops/colab_forge.py`)

`ops/colab_forge.py` dispatches ParticleStream Forge refreshes, control checks, targeted candidate sweeps, and new-task validations across up to **two concurrent Google Colab GPU instances**, enforcing ParticleStream's strict protocol invariants (`batch_size=1` sequential, `seed=0`, `replay_policy="none"`, `rehearsal_batch=0`, actual-training `goal.gif`, and zero secret leakage).

---

## 1. Prerequisites

1. **Google Colab CLI (`google-colab-cli >= 0.8.1`)** installed and authenticated locally:
   ```sh
   uv tool install google-colab-cli
   colab version
   colab sessions   # confirms OAuth session
   colab usage      # shows compute-unit balance & active burn rate
   ```
2. **SSH public key** at `~/.ssh/id_ed25519.pub` (used by `colab ssh`; private keys are never uploaded).
3. **Zero remote credentials:** `ops/colab_forge.py` strips token/credential env vars (`HF_TOKEN`, `GH_TOKEN`, etc.) before every `colab` CLI call and validates all generated bootstrap/driver payloads against secret patterns. Always run Hugging Face publishing locally after receipts and GIFs merge back.

### Recommended Colab GPU targets

| `--gpu` | VRAM | Approx. Rate | Typical ParticleStream use |
| --- | ---: | ---: | --- |
| `L4` *(default)* | 23.7 GB | ~1.94 CU/hr | Default for 2-worker refreshes, robotics tasks, and hill-climb sweeps |
| `T4` | 15.6 GB | ~1.15 CU/hr | Budget smoke sweeps or Tier-1 image tasks |
| `A100` | 40.0 GB | ~6.80 CU/hr | Large sweeps or heavy new tasks |
| `cpu` | — | ~0.07 CU/hr | CPU cohort checks or `--mode controls` |

---

## 2. Common 2-Worker Workflows

### Check Colab balance, active sessions, and local receipt coverage

```sh
python ops/colab_forge.py status --scope frontier --device cuda
python ops/colab_forge.py status --no-colab --format json   # offline coverage only
```

### Preview a sharded plan without booting any VM (`--dry-run`)

```sh
# 1. Frontier refresh (representative per family across all 21 tasks)
python ops/colab_forge.py plan --mode refresh --scope frontier --workers 2 --gpu L4 --format table

# 2. Full strict-online refresh (all missing/stale executable candidates x tasks)
python ops/colab_forge.py plan --mode refresh --scope all --workers 2 --gpu L4 --dry-run

# 3. Oracle PASS / destructive FAIL controls across all tasks
python ops/colab_forge.py plan --mode controls --gpu cpu --format table

# 4. Hill-climb loop: sweep specific candidates across 2 workers (e.g. 19/21 default hybrid + 16/21 pure-adversarial)
python ops/colab_forge.py plan --mode candidates \
  --candidates online-causal-contraction-v4-hybrid,online-causal-contraction-v22-rls-v5-pure \
  --workers 2 --gpu L4 --format table

# 5. Experiment-discovery loop: validate new task(s) across frontier families
python ops/colab_forge.py plan --mode tasks \
  --tasks seq_robotics_fetch_push,seq_robotics_hand_reach \
  --scope frontier --workers 2 --gpu L4 --format table
```

### Execute on 2 concurrent Colab GPU instances

```sh
# Frontier 2-worker refresh + local report compilation
python ops/colab_forge.py run --mode refresh --scope frontier --workers 2 --gpu L4 --compile

# Targeted candidate sweep (e.g., reproducing the 19/21 default winner)
python ops/colab_forge.py run --mode candidates \
  --candidates online-causal-contraction-v4-hybrid \
  --workers 2 --gpu L4 --compile

# Targeted task validation (e.g., after authoring a new capability probe)
python ops/colab_forge.py run --mode tasks \
  --tasks my_new_probe --scope frontier --workers 2 --gpu L4

# Controls validation on Colab
python ops/colab_forge.py run --mode controls --gpu cpu
```

Pass `--dry-run` to `run` at any time to inspect the exact sharded plan without provisioning VMs.

### Tail live progress

All runner and remote task progress events append as compact single-line JSONL:

```sh
tail -F runs/forge/colab/events.jsonl
tail -F runs/forge/colab/<run-id>/ps-l4-w*.log
```

---

## 3. Isolation, Sync, and Receipt Merge Guarantees

- **Per-worker config isolation:** Worker `k` writes its Colab session state exclusively to `runs/forge/colab/worker-<k>/sessions.json`, eliminating `sessions.json.lock` contention between concurrent workers.
- **Staggered boot & SSH readiness:** Workers stagger VM provisioning (`--stagger-seconds 10`) and verify SSH connectivity (`COLAB_SSH_READY`) before bootstrapping.
- **Exact branch sync:** If `HEAD` is pushed to `origin`, workers clone and check out the exact SHA. For unpushed local commits, `ops/colab_forge.py` uploads a compact `branch.bundle`. Any uncommitted edits under `particlestream/`, `configs/forge/`, `ops/`, or `pyproject.toml` are packed into `worktree-overlay.tar.gz` (explicitly excluding `.env`, keys, and token files).
- **Pinned dependencies.** Workers install `particlegan==0.20.0` (the lower bound from `pyproject.toml`), `particlestream` in editable mode, and `gymnasium==1.4.0`, `gymnasium-robotics==1.4.2`, `mujoco==3.3.7` (skip robotics installs with `--no-robotics`).
- **Fail-closed local merge:** Downloaded tarballs are verified **before** writing to `reports/forge/`:
  - Rejects symlinks, hardlinks, `..` traversal, and unexpected paths.
  - Verifies valid receipt JSON, path/ID match, `seed == 0`, `batch_size == 1`, and rejects `INVALID`/`INCOMPLETE` receipts by default.
  - Verifies `gif_sha256` against actual GIF bytes and `simulator_trace_sha256` against trace bytes.
  - Writes artifacts first and receipts second using atomic temp-file + `os.replace`.
- **Local-only compilation & HF publishing:** Pass `--compile` to rebuild `reports/forge/technique-inventory.md` locally after merge, then run local Hugging Face publishing separately (`python -m particlestream.hf_publish publish ...`).

---

## 4. Safety Teardown, Troubleshooting & `reap`

Two independent layers prevent idle Colab GPUs from leaking compute units:

1. **Local teardown:** Every `ColabWorker` stops its session in a `finally` block, registered in an `atexit` + `SIGINT`/`SIGTERM` session registry, with process-group `SIGTERM -> SIGKILL` timeouts guarding against `google-colab-cli` websocket hangs.
2. **VM-side watchdog:** Immediately after boot, each VM starts a detached `/content/watchdog.py` that posts `http://${TBE_RUNTIME_ADDR}/unassign` if total uptime exceeds `--max-minutes` (default `120`), post-job idle exceeds `--idle-grace-minutes` (default `10`), or logs/heartbeats stall past `--stall-minutes` (default `25`).

### Inspecting or terminating stray sessions

```sh
# Dry-run: list any active sessions in default + isolated worker configs
python ops/colab_forge.py reap --dry-run

# Terminate all active sessions cleanly
python ops/colab_forge.py reap
```

### Troubleshooting

- **Colab 503 / concurrent allocation limit:** Colab typically caps concurrent GPU VMs at 2. Keep `--workers 2` and increase `--stagger-seconds 15` if provisioning bursts hit 503 errors.
- **SSH readiness failure:** Verify `~/.ssh/id_ed25519.pub` exists and run `python ops/colab_forge.py reap` before retrying.
- **Receipt rejected during merge (`GIF SHA-256 mismatch` or `INVALID`):** Inspect `runs/forge/colab/<run-id>/ps-*.log` and the downloaded tarball under `runs/forge/colab/<run-id>/`; partial files are never written into `reports/forge/`.
- **Orphaned server endpoint reported by `reap`:** If `colab sessions` reports an `[?] <endpoint>` not found in local worker configs, terminate it manually with `colab stop -s <endpoint>`.
