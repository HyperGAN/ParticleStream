# ParticleStream Agent Discovery Loops

ParticleStream connects working mathematical theory, problem-side learning capabilities, and strict `batch_size=1` sequential experiments through a single disintermediated graph:

```mermaid
flowchart LR
    T["Theory (docs/theory.md + configs/forge/theory.json)"] -->|"explains / predicts"| C["Problem-Side Capabilities (configs/forge/capabilities.json)"]
    E["Tasks (configs/forge/tasks/*.json)"] -->|"isolates / exercises + isolation_metrics"| C
    E -->|"receipts, controls & goal.gif"| H["4 Closed Agent Loops (particlestream/agent_loops.py)"]
    H -->|"1. experiment"| E
    H -->|"2. capability"| C
    H -->|"3. theory"| T
    H -->|"4. hill_climb"| R["Global Recipes & Studies (configs/forge/studies/)"]
    R -->|"batch_size=1, seed=0 runs"| E
```

Tasks never tag theories directly, and capabilities never name algorithms or optimizers. Every loop closes a concrete gap surfaced by `particlestream theory audit` and the Capability × Family matrix.

## The 4 Closed Loops

| Loop | Playbook | Trigger Signal | Primary Artifact |
| :--- | :--- | :--- | :--- |
| **`experiment`** | [`experiment-discovery.md`](experiment-discovery.md) | `unisolated_capabilities`, `untested_theories`, `no_probe` matrix cells, or bypassable tasks | New `batch_size=1` causal-contrast task + oracle PASS / destructive FAIL controls + `goal.gif` + `isolation_metrics` |
| **`capability`** | [`capability-discovery.md`](capability-discovery.md) | Split `partial` capability cells, unexplained frontier failures, blocked contracts, or shortcut passes | New/refined strictly problem-side capability in `configs/forge/capabilities.json` + task bindings |
| **`theory`** | [`theory-discovery.md`](theory-discovery.md) | `contested_theories`, `unexplained_capabilities`, or falsified study readouts | Pure math update in `docs/theory.md` + `configs/forge/theory.json` falsifier + empirical record in `docs/theory-learnings.md` |
| **`hill_climb`** | [`recipe-hill-climb.md`](recipe-hill-climb.md) | Highest-leverage failing isolated capability on the frontier family | Frozen study card + global-recipe run (local GPU / 2 Colab workers) + readout + leaderboard/HF refresh |

## Standard CLI Workflow

```bash
# 1. Inspect prioritized discovery backlog across all 4 loops
particlestream discover backlog
particlestream discover backlog --loop hill_climb --limit 5 --json

# 2. Generate a token-efficient, self-contained prompt packet for the top item (or named target)
particlestream loop prompt --loop experiment
particlestream loop prompt --loop hill_climb --target <capability_id> --json

# 3. Execute the loop playbook, verify gates, and append one compact JSONL event
particlestream loop log \
  --loop hill_climb --action freeze_readout --target <capability_id> \
  --status verified --study <study_id> \
  --summary "Closed gap on seq_robotics_fetch_push; 19/20 pass"

# 4. Inspect loop history, conversion funnel (discovered -> audited -> verified), and dead ends
particlestream loop history
tail -F runs/forge/loop-events.jsonl
```

*(Direct module invocation works identically: `python -m particlestream.agent_loops {backlog,prompt,log,history} ...`.)*

## Non-Negotiable Protocol & Anti-Shortcut Rules (`AGENTS.md`)

1. **Sequential `batch_size=1` only:** `replay_policy="none"`, `rehearsal_batch=0`, no replay buffers, no gradient accumulation over stored frames.
2. **Protocol `seed=0` only:** use `particlegan.init.deterministic_orthogonal_` and isolated `particlegan_forge.NamedStreams`. Never run seed-only sweeps.
3. **One global recipe:** declare recipe deltas explicitly against a parent; never add per-task hyperparameters or host-owned training repairs.
4. **Real gates, controls, and media:** every task executes through `particlegan` and `particlegan_forge`, declares numerical pass/fail gates (24 checks, last 5 terminal checks passing), passes oracle PASS + destructive FAIL controls, and produces an actual-training `goal.gif`.
5. **Single leaderboard & clean statuses:** maintain only `reports/forge/technique-inventory.md`; keep numerical `FAIL` distinct from `BLOCKED`, `INVALID`, `INCOMPLETE`, and unmeasured results.
6. **Strict purity boundaries:** zero algorithm/optimizer names in `configs/forge/capabilities.json` (mechanism-bleed guard) or `docs/theory.md` (pure theory); zero direct `theory`/`laws` tags on tasks; zero separate task-documentation sidecars.
7. **Repo hygiene & GPU stacking:** keep bulk GIFs/traces out of Git (`python scripts/check_repo_bloat.py`, publish media to Hugging Face); stack experiments on busy local GPUs or dispatch to 2 Colab workers via `ops/colab_forge.py`.

## Stop Conditions

Stop a loop immediately and log its outcome (`blocked`, `falsified`, or `abandoned`) when:
- Any oracle or destructive control fails, or execution returns `INVALID` / `INCOMPLETE`.
- A preregistered falsifier triggers — record the honest failure and route to `capability` or `theory` discovery rather than tuning thresholds or retrying seeds.
- `particlestream discover backlog` reports zero open items and `particlestream theory audit` is clean.
- Loop history (`dead_ends`) shows the exact `(loop_type, target_id)` was already falsified without a materially new hypothesis.
