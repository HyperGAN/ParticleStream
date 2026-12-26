# Experimentation with ParticleStream (`particlegan_forge`)

Read this before proposing or running an experiment. ParticleStream uses [`particlegan`](https://pypi.org/project/particlegan/) and the namespaced [`particlegan_forge`](https://github.com/HyperGAN/ParticleGAN/tree/v0.20.1/particlegan_forge) Tier API to evaluate single-stream (`batch_size=1`) sequential learning and world-model memory under repeatable tiered gates.

Start with:
- [Research glossary](RESEARCH_GLOSSARY.md)
- [Current technique leaderboard](reports/forge/technique-inventory.md)
- [Theory, capability & experiment hub](reports/forge/THEORY_HUB.md) · [Pure theory](docs/theory.md) · [Empirical learnings](docs/theory-learnings.md)
- [Agent discovery loops](docs/agent-loops/README.md) · [2-worker Colab runbook](docs/forge-colab.md)
- [Experiments by tier](reports/forge/EXPERIMENTS_BY_TIER.md)
- [Compiled experiment memory](reports/forge/EXPERIMENT_MEMORY.md)
- [Proposed minimal Tier 1 to Tier 3 targets](reports/forge/minimal-tier-expansion-plan.md)

## Forge v2 (`particlegan==0.20.1`), Theory Graph, Discovery Loops, Colab & Hugging Face

ParticleStream runs on `particlegan==0.20.1` (with `torch>=2.13,<3` and optional `.[hf]` extras) and organizes research through a disintermediated `Theory -> Capability <- Task` graph:
- **Pure theory & empirical record**: [`docs/theory.md`](docs/theory.md) and [`configs/forge/theory.json`](configs/forge/theory.json) stay implementation-independent (zero recipe/optimizer bleed); empirical history lives in [`docs/theory-learnings.md`](docs/theory-learnings.md).
- **Problem-side capabilities & inline task witnesses**: [`configs/forge/capabilities.json`](configs/forge/capabilities.json) is mechanism-bleed guarded; every task declares inline `capabilities: {isolates, exercises}` and live `isolation_metrics` gate witnesses in `configs/forge/tasks/*.json` (never direct task->theory tags or sidecars).
- **Decoupled source hashing**: Task `implementation` digests bind only shared harness files so editing one candidate prior module or tooling module does not invalidate all 21 tasks; per-run candidate prior hashes live in `receipt["artifacts"]["candidate_implementation"]`.
- **Unified CLI (`particlestream` / `python -m particlestream.forge`)**:
  ```sh
  particlestream validate                                   # tasks, views, candidates + theory graph audit
  particlestream theory audit [--json] [--strict]           # verify schemas, bleed guards, anchors, witnesses & gaps
  particlestream theory matrix [--json]                     # Capability x Family matrix
  particlestream discover backlog [--loop all|experiment|capability|theory|hill_climb] [--limit 10]
  particlestream loop prompt <experiment|capability|theory|hill_climb> [--target ID] [--json]
  particlestream loop log --loop-type hill_climb --action freeze_readout --target <id> --status verified --summary "..."
  particlestream loop history [--limit 20] [--json]
  particlestream study list|show|new|readout ...            # frozen preregistered study cards (batch_size=1, seed=0)
  particlestream publish --dry-run [--deploy-space]         # stage HF Dataset + validate Static Space locally
  ```
- **2-worker Colab execution**: Dispatch refreshes, controls, or targeted candidate/task sweeps across two Colab GPUs via `python ops/colab_forge.py {status,plan,run,reap}` (isolated per-worker configs, VM watchdog, zero HF tokens sent to Colab). See [`docs/forge-colab.md`](docs/forge-colab.md).
- **Hugging Face publishing & repo hygiene**: Publish Parquet tables, `data/leaderboard.json`, Dataset Card, and actual-training GIFs atomically to `HyperGAN/particlestream-forge-evidence` and deploy the Static Space (`ops/hf_space/`) to `HyperGAN/particlestream-leaderboard` via `particlestream publish --deploy-space --verify`. Keep bulk binary media out of Git with `python scripts/check_repo_bloat.py`.

## Gymnasium-Robotics expansion

View 10 adds five real simulator tasks as Tier 2 stretch: FetchReach, FetchPush,
FetchSlide, FetchPickAndPlace and HandReach. They measure action-conditioned
one-step physical motion on held-out episodes: 480 updates each, sequential
batches of one, 24 checks and five terminal passes required. Gates require <=5 mm
RMS error, at least 20% MSE improvement over no motion, >=75% moving-coordinate
direction accuracy and finite outputs. Oracle and four destructive controls
validate each scorer. These tests do not measure learned robot-control success.

Install `.[robotics]`, then run `particlestream bootstrap`,
`particlestream robotics --controls-only`, and `particlestream robotics --device cuda`
(which defaults to the `19/21 PASS` winner `online-causal-contraction-v4-hybrid`;
pass `--candidate online-causal-contraction-v22-rls-v5-pure` for the `16/21 PASS`
pure-adversarial option or `--candidate online-feature-prior-bce` to reproduce the
initial view-10 baseline readout).
The [robotics protocol and readout](reports/forge/robotics-readout.md) explains
state/action encoding, excitation, held-out splits, evidence and interpretation.
The ten required tasks retain their evidence and qualification contracts.

## Minimal capability proofs

View 8 added five `stretch` tasks, retained in view 10/11: arbitrary dense images and integer
tokens (Tier 1), held-out local kernel responses and addition pairs (Tier 2),
and unseen-speed rollout (Tier 3). Their fixed training caps are 96, 96, 192,
192 and 384 updates: 960 total for one unchanged global recipe (originally baselined
with `online-feature-prior-bce`; `particlestream core` now defaults to the `19/21 PASS`
winner `online-causal-contraction-v4-hybrid`, which passes all `5/5` minimal probes).
The other twelve proposed tests remain a backlog.

The [first measured readout](reports/forge/minimal-core-readout.md) records the initial
`online-feature-prior-bce` baseline (one new pass on tokens, four numerical failures,
51.35 seconds of complete run time, and an unchanged 10/10 required qualification).

```sh
particlestream bootstrap
particlestream controls                 # oracle PASS / destructive FAIL; no training
particlestream core --device cuda       # five bounded runs (defaults to online-causal-contraction-v4-hybrid)
particlestream rollout --device cuda    # closed-loop physical rollout (defaults to online-causal-contraction-v4-hybrid)
```

`core` continues after numerical FAIL so every independent proof is measured;
it stops on INVALID or INCOMPLETE execution. It performs no parameter search,
budget extension or seed variation. Each task records 24 observations, requires
all last five checks to pass, and produces an actual-training `goal.gif`.
Events remain at `runs/forge/events.jsonl` and results use the existing leaderboard.

Independent kernel/addition pairs have one source-only arrival before serving,
then one target arrival and optimizer update. Source memory resets between pairs;
targets never become conditioning. Velocity has 128 six-frame episodes, each
with three source-only prefix frames and three target updates: 384 warm-up
arrivals plus 384 trained arrivals. These source-only prefixes are explicit task
contracts and are counted separately from optimization.

Token serving uses an integer decoder that rejects ambiguous raw images. The
32 distribution probes preserve one frozen MoG perturbation per prior row;
deterministic conditional tests use four declared clean centers. These sampling
contracts and finite held-out splits are stored in each task's host definition.
Learned parameters, feature/prior statistics, memory, modes and training RNGs
remain unchanged during evaluation. Compute receipts distinguish optimizer
updates, evaluation/serving forwards, elapsed time and peak memory.

View 8 archives view 7 exactly and retains its ten required tasks. The original
adapter source stays unchanged so their existing source-bound receipts remain
compatible. New policy and execution live in `particlestream.suite` and the
`minimal_*` modules. Stretch failures do not qualify Tier 2 or Tier 3 and do not
erase the established Tier 1 result.

## Protocol and Ownership

1. **Protocol Seed `0` & Named RNG Streams**:
   - All runs use protocol seed `0`, `particlegan.init.deterministic_orthogonal_`, and `particlegan_forge.NamedStreams` (`init`, `data`, `prior`, `noise`, `eval`).
   - Evaluation callbacks execute inside `streams.isolated_evaluation()`; any mutation of non-`eval` streams sets `unintended_rng_deviations > 0` and grades the run `INVALID`.
2. **Task vs. Recipe Ownership**:
   - **Task owns**: Stream law (`requires_grad=False`), `batch_size=1`, network architectures, initial prior distribution (`MoGParticlePrior` / `ParticlePrior`) and capacity (`num_particles`, `z_dim`), rollout horizon, and numerical gates (`24` observations, last `5` terminal checks passing).
   - **Recipe owns**: Losses, critic penalty, optimizer, prior update/regularization policy, and memory update/decay policy.
3. **One Global Recipe**:
   - Use one global recipe per candidate across all Tier 1 tasks. Compare distinct trainer families without per-task selection. Do not run seed-only experiments or select per-task hyperparameters.

## Tier 1 Tasks (`single_stream_stability`)

| Task | Stream (`batch_size=1`) | What It Tests | Numerical Gates |
| --- | --- | --- | --- |
| `seq_img_round_robin_bars4` | Ordered cycle `0, 1, 2, 3, ...` over 4 `8x8` bar templates (`dwell=1`) | Acquisition and stability at `batch_size=1` without random minibatch shuffling | `hq >= 0.90`, `modes == 4`, `finite_template_tv <= 0.15` |
| `seq_img_dwell_bars4` | Correlated blocks of `dwell=16` identical frames per bar before switching | Retention across correlated blocks (anti-chasing / catastrophic forgetting) | `hq >= 0.85`, `modes == 4`, `finite_template_tv <= 0.20` |
| `seq_img_translating_bar_next` | Bouncing vertical bar (four positions, `0,1,2,3,2,1`) one frame per step | 1-step velocity disambiguation via memory $M_t$ from ambiguous interior frames | `next_frame_rmse <= 0.12`, `direction_acc >= 0.90` |
| `seq_img_fork_rollout` | Top-to-center bar that splits Left or Right | Within-state multimodal particle branching (`MoGParticlePrior`) from identical memory state | `hq >= 0.85`, `within_state_modes == 2`, `branch_tv <= 0.20` |

## Commands

```sh
# With the project virtual environment active, sync current declarations into configs/forge/
python -m particlestream.forge bootstrap

# Validate tasks, views, and candidates (launches no training)
python -m particlestream.forge --root . validate

# Run the default 19/21 winner (online-causal-contraction-v4-hybrid) across Tier 1 and update the leaderboard + goal.gif artifacts
python -m particlestream.forge --root . run --view single_stream_stability --through-tier 1 --device cpu

# Or specify an explicit candidate (e.g., 16/21 pure-adversarial winner or legacy baseline)
python -m particlestream.forge --root . run online-causal-contraction-v22-rls-v5-pure --view single_stream_stability --through-tier 1 --device cpu

# Tail live execution events
tail -F runs/forge/events.jsonl
tail -F runs/forge/<candidate>/<task>/run.log
```

## Strict online execution

The package accepts `particlegan>=0.20.1,<0.21`. For reproducible Forge runs,
install `particlegan==0.20.1`, which also supplies `particlegan_forge`. The
published CUDA cohort used **0.18.0**. Its receipts retain that version and
their original hashes. Tests import the installed wheel. `StreamWorkspace` extends the public
`particlegan_forge.ForgeWorkspace`; use the project CLI so validation checks the
actual `configs/forge` workspace.

Every new run uses chronological, single-frame arrivals and **real and fake
training batches of one**. The online executor has no replay concatenation,
stored-frame substitution, extra replay updates, or gradient accumulation.
Replay is an explicit recipe policy: executable candidates declare
`replay_policy=none` and `rehearsal_batch=0`. Historical replay recipes remain
visible but execution rejects them before touching their saved receipts.

`OnlineSession` supports serving and training throughout the same session.
`predict()` serves from current learned weights and detached context; `observe()`
accepts the next observation and trains. Calls are serialized so inference and
training can share state safely. Serving uses a dedicated evaluation RNG and
must not alter future training, model modes, memory, or training RNG streams.
This permits interleaved inference and learning; it does not promise parallel
GPU kernels or a throughput target.

With an initialized public ParticleGAN trainer, networks and named RNG streams,
the same API used by the experiment adapter is available to an application:

```python
from particlestream import OnlineSession

session = OnlineSession(trainer, generator, critic, memory,
                        predictive=True, serving_generator=serving_rng)
first_frame, _ = stream.next_frame(data_rng)
session.observe(first_frame)  # declared warm-up, no optimizer update
prediction = session.predict()  # serve before fetching the target
next_frame, _ = stream.next_frame(data_rng)
stats = session.observe(next_frame)  # learn using the preceding context
```

For prediction tasks, the first frame is a declared warm-up. A prediction is
made before the next frame is fetched, then that newly arrived frame trains
against the context saved from the preceding arrival. Memory is updated only
after that training update. Thus 480 predictive updates consume 481 arrivals;
unconditional image tasks consume 480 arrivals for 480 updates. Receipts record
arrivals, updates, warm-up, serving calls, batch sizes and prequential errors.

The three new global recipes inherit their parents' optimizer, loss, prior,
annealing and context policies unchanged; their declared delta disables replay:

| New recipe | Historical parent | Trainer preset |
| --- | --- | --- |
| `online-bcap-adam` | `stream-bcap-adam` | `bcap_adam` |
| `online-bispf-early` | `stream-bispf-early` | `bispf` |
| `online-ka2-ready` | `stream-ka2-ready` | `ka2` |

The 32 prior particles remain task-owned capacity and evaluation samples.
They are not a training minibatch. Architectures remain task-owned: all
candidates use the same network for a given task, and stateless recipes use
zero context. Do not tune a separate recipe for each task.

## Additional Tier 1 challenges

All challenges retain 8×8 images, 32 particles, 480 updates, 24 observations and
five required terminal checks. The original four numerical gates stay unchanged.

| Task | Stream | Numerical gates |
| --- | --- | --- |
| `seq_img_variable_dwell_bars4` | Balanced rotating dwell lengths 4, 8, 16 and 32 | `hq>=0.85`, `modes==4`, `finite_template_tv<=0.20` |
| `seq_img_rare_mode_bars4` | Four templates in exact 5:5:5:1 proportions | `hq>=0.85`, distribution TV `<=0.15`, `support_modes==4`, `1/32<=rare_mass<=3/32` |
| `seq_img_delayed_cue` | Cue, four identical distractors, cue-dependent outcome | `outcome_accuracy>=0.90`, `prediction_rmse<=0.12` |
| `seq_img_persistent_fork` | Stem and a three-frame left/right future | At every depth: `hq>=0.85`, `within_state_modes==2`, `branch_tv<=0.20`; `trajectory_consistency>=0.95` |
| `seq_img_circle_orbit` | Clockwise 8-waypoint circular orbit (`N, NE, E, SE, S, SW, W, NW`), one point frame per step | Closed-loop 8-step rollout without teacher forcing: `orbit_rmse<=0.12`, `xy_rmse<=0.15`, `step_accuracy>=0.90`, `orbit_completion>=0.90`, `waypoint_modes==8` |
| `seq_img_square_circle_cycle` | Clockwise 8-waypoint Square perimeter $\leftrightarrow$ Circle orbit (`N, NE, E, SE, S, SW, W, NW`), bidirectional CycleGAN $(G_{S\to C}, D_C) + (G_{C\to S}, D_S)$ | Cross-fed closed-loop 8-step rollout without teacher forcing: `cycle_rmse<=0.12`, `s2c_rmse<=0.12`, `c2s_rmse<=0.12`, `xy_rmse<=0.15`, `step_accuracy>=0.90`, `cycle_completion>=0.90`, `waypoint_modes==8` |

Rare-mode TV uses the declared nonuniform target and includes invalid mass.
Support means at least one valid particle per mode, not the uniform task's
minimum-frequency rule. Delayed-cue evaluation balances both cue histories;
cue labels, stream indices and future frames are never model inputs. Persistent
fork evaluation keeps each particle's latent identity and Gaussian perturbation,
then feeds its generated frames through a cloned memory state. It receives no
real future frames. Both fork streams draw independent fair branches when the
branch arrives; evaluation checks both attainable previous-branch-to-stem
histories separately and requires the worst state to meet every gate.

The four challenges started **held** in view 4. View 5 restores all four as
**required** after one global recipe passes every task with all five terminal
checks. The exact previous view is archived. No numerical gate, architecture,
stream law or training budget changes during this promotion.

Every task has oracle PASS and destructive FAIL controls. New controls include
latest-mode-only output, rare-mode removal, cue erasure and branch switching
with otherwise perfect per-frame marginals. The historical fast-weight context
only uses the last frame difference; delayed recall is an experiment, not an
assumed capability. The accumulated fast-weight matrix is not currently read.

## Evidence and reproduction

Run the complete new comparison with:

```sh
particlestream bootstrap
particlestream validate
particlestream compare --device cuda
```

For a full current inventory, measure every declared strict online recipe on
every task, including Tier 2 and Tier 3 stretch probes:

```sh
particlestream compare --all-tasks --device cuda
# If interrupted, reuse only unchanged source-bound receipts from this refresh:
particlestream compare --all-tasks --resume --device cuda
# Regenerate the inventory and linked technique explanations without training:
particlestream compile --device cuda
```

The full refresh validates oracle and destructive controls for every task,
then executes one recipe/task at a time with batch size 1 and protocol seed 0.
It continues after numerical FAIL to measure independent stretch capabilities;
INVALID or INCOMPLETE execution stops the refresh for repair. This measurement
policy leaves required-tier qualification gates unchanged. A refresh audit
records progress, receipt hashes and training-GIF hashes. Resume checks the
declarations, current source bindings and artifact hashes before reusing a run.
Historical replay declarations retain their artifacts and link to their strict
online successors; they receive no score under the current execution contract.

The single generated inventory links to six technique explanations, every exact
recipe's parent delta and configuration, and task evidence with gates, terminal
checks, receipts, completion times and actual-training GIFs. Representative rows
select one complete global recipe per technique, never a mixture of task winners.

Select an individual global recipe with (omitting the candidate runs the
default `19/21 PASS` winner `online-causal-contraction-v4-hybrid`):

```sh
particlestream run --device cuda
particlestream run online-causal-contraction-v22-rls-v5-pure --device cuda
```

The default comparison selects all declared `online-*` recipes. Historical
`stream-*` receipts and GIFs are preserved and cannot qualify against the
revised execution contract. Changing the adapter or dependent source requires
fresh source-bound receipts. Short software checks never qualify a candidate.

Results, including failures, are generated into the single
[leaderboard](reports/forge/technique-inventory.md). See
[research notes](reports/forge/research-notes.md) for historical interpretation
and current measurements. `goal.gif` frames come from actual training snapshots.

## Strict online recovery recipes

The recovery comparison first gives each previously unrun historical recipe a
new explicit no-replay identity. Four separate BISPF ablations then test a frozen
prior, prior-rate multiplier 0.25, critic betas (0.95,0.999), and critic-rate
multiplier 0.25. Each candidate runs all eight tasks with one complete recipe.

The opt-in `reader=causal_state` policy preserves the same 16-dimensional context
and projection parameter shapes. Its detached, bounded state carries current
appearance, last-step change, retained contrast-bearing content, repetition age,
and an associative-matrix query. It uses arriving pixels only. Cue labels,
templates, stream metadata and future frames are unavailable to the reader.

The opt-in `memory_policy.transport` configuration uses the public ParticleGAN
prior-manipulator interface. The critic still samples the uniform mixture. The
generator routes the current observation to one particle using image MSE plus a
declared usage penalty, and adds reconstruction on that one generated image.
Thirty-two clean particle-center probes execute sequentially without gradients
per update; this is additional inference compute, not additional optimization.
The target clears after the update, including on exceptions. Serving retains
the original prior law and receives no target. Numerical gates, architectures,
480-update budgets and the sustained five-check rule remain unchanged.

The initial transport policy uses reconstruction weight 10, temperature 0,
usage penalty 0.01 and no usage decay. Combined fitting candidates declare every
additional optimizer or memory change in their JSON. These are distinct
experiments; a combination does not isolate the contribution of each change.

Archived task declarations and unchanged receipt/GIF copies are stored under
`reports/forge/cohorts/pre-recovery/`. The manifest also protects the original
historical artifacts. Receipts from earlier implementations cannot qualify
against new source fingerprints; the archive retains their measured outcomes.

The qualified `online-feature-prior-bce` recipe uses a different declared prior
mechanism. A fixed 8×64 orthogonal projection encodes each arriving image; its
initialization comes from the named protocol `init` stream. Up to 32 feature
means and 64 context/outcome summaries learn from successful arrivals. Critic
and serving draws use empirical quantiles at the nearest observed context;
every row preserves its original MoG perturbation. The generator's training
posterior uses only the current arrived frame and BCE weight 10. Statistics
commit after the update succeeds, and serving receives no target or stored
image. The storage prior is frozen while this bounded conditional transform
learns. It uses zero center probes and the same task-owned G/D networks.

Reproduce the qualified recipe with `particlestream run online-feature-prior-bce
--device cuda`. All ten original tests remain required in view 8; views 5, 6 and 7
are archived in `configs/forge/view-history/`. Earlier promotions changed the
full adapter-module digest, so the first passing view-4 cohort is archived
in `reports/forge/cohorts/feature-prior-view4/`, the view-5 cohort is archived
in `reports/forge/cohorts/particlegan-0.9.6-view5/`, and fresh runs bind qualification
to the view-7 implementation. View 8 keeps that adapter source unchanged and
adds the minimal probes through a separate suite module. Receipts are never
manually rebound.
