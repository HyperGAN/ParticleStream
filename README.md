# ParticleStream

![ParticleStream Hero Banner](docs/media/readme/particlestream-hero.png)

[![ParticleGAN](https://img.shields.io/badge/particlegan-0.20.1-blue.svg)](pyproject.toml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13%2B-ee4c2c.svg)](pyproject.toml)
[![Tier 1 Qualification](https://img.shields.io/badge/Tier%201%20single__stream__stability-10%2F10%20PASS-2ea043.svg)](reports/forge/technique-inventory.md)

**ParticleStream** is a strict online (`batch_size=1`, zero replay) sequential generative modeling and short-horizon world-model memory benchmark built on [`particlegan`](https://pypi.org/project/particlegan/) and `particlegan_forge`.

Instead of training on shuffled i.i.d. minibatches or replay buffers, a ParticleStream learner observes a chronological stream **one frame at a time** (`batch_size=1` for both real and fake optimizer batches), serves a live prediction *before* the next observation arrives, and updates once from that single arrival using detached recurrent state.

The benchmark scores and training GIFs below come from the ParticleGAN 0.18.0
CUDA runs. Their [receipts](reports/forge/receipts/cuda) record the training
version. Upgrading the library leaves those measurements unchanged.

- **Single generated leaderboard**: [`reports/forge/technique-inventory.md`](reports/forge/technique-inventory.md) (with embedded Capability Matrix & open discovery gaps)
- **Theory, Capability & Experiment Hub**: [`reports/forge/THEORY_HUB.md`](reports/forge/THEORY_HUB.md) · [`docs/theory.md`](docs/theory.md) · [`docs/theory-learnings.md`](docs/theory-learnings.md)
- **Agent discovery loops & 2-worker Colab**: [`docs/agent-loops/README.md`](docs/agent-loops/README.md) · [`docs/forge-colab.md`](docs/forge-colab.md)
- **Declared task contracts & receipt digest**: [`reports/forge/EXPERIMENTS_BY_TIER.md`](reports/forge/EXPERIMENTS_BY_TIER.md) · [`reports/forge/EXPERIMENT_MEMORY.md`](reports/forge/EXPERIMENT_MEMORY.md)
- **Detailed analysis & protocol**: [`reports/forge/research-notes.md`](reports/forge/research-notes.md) · [`EXPERIMENTATION.md`](EXPERIMENTATION.md) · [`RESEARCH_GLOSSARY.md`](RESEARCH_GLOSSARY.md)
- **Hugging Face surfaces**: [`HyperGAN/particlestream-forge-evidence`](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence) (Dataset) · [`HyperGAN/particlestream-leaderboard`](https://huggingface.co/spaces/HyperGAN/particlestream-leaderboard) (Static Space)

---

## Real-Time Circular Orbit Learning (`seq_img_circle_orbit`)

To see what ParticleStream does at a glance, consider a point particle learning to draw a circle in real time (`seq_img_circle_orbit`):

1. **Stream (`batch_size=1`)**: At each chronological step $t$, the environment emits a single $8\times 8$ frame containing the next point $(x_t, y_t)$ along an 8-waypoint clockwise circular orbit ($\text{N} \to \text{NE} \to \text{E} \to \text{SE} \to \text{S} \to \text{SW} \to \text{W} \to \text{NW}$).
2. **Predict Before Arrival**: Before frame $x_t$ is revealed, `OnlineSession.predict()` draws a next-point prediction from the generator conditioned on the detached causal memory state $c_{t-1}$.
3. **Single-Arrival Update**: Once $x_t$ arrives, `OnlineSession.observe(x_t)` performs exactly one critic/generator update (`real_batch=1`, `fake_batch=1`, `replayed_examples=0`) and advances the causal memory state to $c_t$.
4. **Closed-Loop 8-Step Rollout Gate**: At each of the 24 evaluation checkpoints (`steps 20, 40, ..., 480`), all 32 particles are warm-started with two preceding waypoints and rolled out for **8 consecutive steps in closed loop without teacher forcing** (feeding each particle's own generated frame back into a cloned memory state).

![Real-Time Circular Orbit Training](docs/media/readme/circle-orbit.gif)

| Metric | Gate | `online-feature-prior-bce` (Terminal Window `400..480`) | What It Verifies |
| --- | --- | --- | --- |
| `orbit_completion` | `>= 0.90` | **`1.0000`** (`100%` of particles) | Complete 8-step closed-loop revolution without teacher forcing |
| `step_accuracy` | `>= 0.90` | **`1.0000`** (`100%` of steps) | Per-step nearest-waypoint classification + quality (`RMSE <= 0.12`) |
| `waypoint_modes` | `== 8.0` | **`8.0`** (`8/8` waypoints) | Full coverage of all 8 orbital phases (`N, NE, E, SE, S, SW, W, NW`) |
| `xy_rmse` | `<= 0.15` | **`0.0036 .. 0.0044`** | 2D coordinate error in normalized $(x, y) \in [-1, 1]^2$ orbit space |
| `orbit_rmse` | `<= 0.12` | **`0.0126 .. 0.0134`** | Pixel-space $8\times 8$ rollout RMSE across all 8 steps |

Standard Forge 24-checkpoint evaluation strip for `seq_img_circle_orbit`:

![Forge Goal GIF — seq_img_circle_orbit](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_circle_orbit.gif)

---

## Bidirectional Square $\leftrightarrow$ Circle CycleGAN (`seq_img_square_circle_cycle`)

Extending circular orbit learning to bidirectional domain translation, `seq_img_square_circle_cycle` couples two `ParticleGAN` trainers—forward $(G_{S\to C}, D_C, M_S)$ and backward $(G_{C\to S}, D_S, M_C)$—to translate online (`batch_size=1`, zero replay) between an 8-waypoint unit $L_\infty$ **Square Perimeter** ($\max(|x|, |y|) = 1$) and an 8-waypoint unit $L_2$ **Circular Orbit** ($\sqrt{x^2 + y^2} \approx 1$):

1. **Geometric Domain Translation**: At the 4 diagonal phases ($\text{NE}, \text{SE}, \text{SW}, \text{NW}$), $G_{S\to C}$ maps the sharp square corners $(\pm 1, \pm 1)$ radially inward onto the circular arc $(\pm \tfrac{2}{3}, \pm \tfrac{2}{3})$, while $G_{C\to S}$ inflates the circular diagonals back out to the sharp square corners.
2. **Cross-Fed Closed-Loop Cycle Rollout ($S \leftrightarrow C$)**: At each evaluation checkpoint, both translators are rolled out for 8 steps **without teacher forcing** by cross-feeding each generator's translated frame into the opposite domain's cloned causal memory ($s_{t-1} \xrightarrow{M_S} G_{S\to C} \to \hat{c}_t \xrightarrow{M_C} G_{C\to S} \to \hat{s}_{t+1}$ and $c_{t-1} \xrightarrow{M_C} G_{C\to S} \to \hat{s}_t \xrightarrow{M_S} G_{S\to C} \to \hat{c}_{t+1}$).

![Square <-> Circle CycleGAN Training](docs/media/readme/square-circle-cycle.gif)

| Metric | Gate | `online-feature-prior-bce` (Terminal Window `400..480`) | What It Verifies |
| --- | --- | --- | --- |
| `cycle_completion` | `>= 0.90` | **`1.0000`** (`100%` of particles) | Complete 8-step cross-fed bidirectional $S \leftrightarrow C$ cycle without teacher forcing |
| `step_accuracy` | `>= 0.90` | **`1.0000`** (`100%` of steps) | Joint per-step validity + source-vs-target corner discrimination in both directions |
| `waypoint_modes` | `== 8.0` | **`8.0`** (`8/8` waypoints) | Full coverage of all 8 clockwise phases in both Square and Circle domains |
| `xy_rmse` | `<= 0.15` | **`0.0038 .. 0.0044`** | Mean 2D coordinate error across $S \to C$ and $C \to S$ rollouts |
| `cycle_rmse` | `<= 0.12` | **`0.0127 .. 0.0134`** | Mean $8\times 8$ pixel RMSE across $S \to C$ (`0.0117`) and $C \to S$ (`0.0136`) |

Standard Forge 24-checkpoint evaluation strip for `seq_img_square_circle_cycle`:

![Forge Goal GIF — seq_img_square_circle_cycle](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_square_circle_cycle.gif)

---

## Standalone MuJoCo Robotics Visual Demo (`FetchPickAndPlace-v4`)

Beyond the Forge benchmark suite, [`demos/mujoco_pick_and_place_demo.py`](demos/mujoco_pick_and_place_demo.py) runs a purely visual, zero-replay (`batch_size=1`) showcase on real 3D `FetchPickAndPlace-v4` contact and manipulation transitions:

- **3D Holographic Ghost Rollouts (`RoboticsSession` + `GAIL-BCAP`)**: All 32 particles predict next-step 3D gripper and block displacements *before* each physics step, while 4 mixture modes roll out **6 steps ahead in closed loop without teacher forcing**, projected directly into the MuJoCo camera view.
- **Live RGB Pixel Dreamer (`48×64` Visual World Model)**: Simultaneously dreams upcoming `48×64` RGB camera frames online from scratch—crystallizing from random static at Step 1 into the moving robot arm, cyan gripper jaws, and `+58 cm` lifted block within 480 single-frame arrivals.

![MuJoCo Pick-and-Place Holographic World Model](docs/media/demos/mujoco-pick-and-place.gif)

See [`demos/README.md`](demos/README.md) to render custom GIF/MP4 runs or compare stateless vs. causal-memory recipes.

---

## Install & Quickstart

Install the [ParticleStream 0.5.0 release](https://github.com/HyperGAN/ParticleStream/releases/tag/v0.5.0)
on Python 3.11 or later. To install the exact wheel from GitHub, run

```sh
python -m pip install https://github.com/HyperGAN/ParticleStream/releases/download/v0.5.0/particlestream-0.5.0-py3-none-any.whl
particlestream --version
```

For installation from PyPI, see the [package quickstart](docs/pypi.md).
ParticleStream 0.5 uses ParticleGAN 0.20.x. The default stream recipe is
`hybrid_causal_contraction` (`VectorHybridCausalContractionPrior`, matching the
`19/21 PASS` Forge default winner `online-causal-contraction-v4-hybrid` with
`reconstruction_loss="mse"` for arbitrary vector tensors). For a strictly
pure-adversarial `unified_v22` recipe (`0` norms, `0` softmax, `0` auxiliary
losses), select `causal_contraction_v5_pure` (matching the `16/21 PASS` Forge
winner `online-causal-contraction-v22-rls-v5-pure`, with `causal_contraction_v4_pure`
preserved). All legacy presets
(`stateful_unified_v22/v21/v20`, `fast_weight_unified_*`, `feature_prior`,
`gail_core`, `gail_hinge`, `causal_contraction`) remain preserved.

For development, run the following command from this checkout to install all
test dependencies and match the Colab engine version.

```sh
python -m pip install -e '.[dev,robotics,hf]' 'particlegan==0.20.1'
```

### Validate, Run, and Reproduce Qualification

```bash
# Initialize a new workspace or sync the declarations in this checkout
particlestream bootstrap

# Validate 21 tasks, 73 candidates, the current view and the theory graph
particlestream validate
particlestream theory audit
particlestream theory matrix

# Inspect the 4-loop discovery backlog & generate a self-contained agent loop prompt
particlestream discover backlog
particlestream loop prompt hill_climb

# Dispatch refreshes across 2 Colab GPU workers & publish to Hugging Face (dry-run first)
python ops/colab_forge.py plan --mode refresh --scope frontier --workers 2 --dry-run
particlestream publish --dry-run --deploy-space
python scripts/check_repo_bloat.py --summary

# Run the default 19/21 Forge winner (online-causal-contraction-v4-hybrid) across Tier 1
particlestream run --device cuda

# Or run the 16/21 pure-adversarial winner explicitly
particlestream run online-causal-contraction-v22-rls-v5-pure --device cuda

# Run stretch cohorts (core, robotics, rollout all default to online-causal-contraction-v4-hybrid)
particlestream core --device cuda
particlestream robotics --device cuda
particlestream rollout --device cuda

# Run the full test suite (oracle/destructive controls, RNG isolation, receipt & theory audits)
pytest -q
```

### Five Gymnasium-Robotics experiments

Install `pip install -e '.[robotics]'`, then run
`particlestream robotics --device cuda` for FetchReach, FetchPush, FetchSlide,
FetchPickAndPlace and HandReach. Each uses real MuJoCo transitions, 480 updates,
sequential batches of one, and defaults to the global `online-causal-contraction-v4-hybrid`
recipe (which passes `FetchReach`, `FetchSlide`, and `FetchPickAndPlace`; pass
`--candidate online-causal-contraction-v22-rls-v5-pure` for the `16/21 PASS` pure-adversarial
option or `--candidate online-feature-prior-bce` for the historical baseline).
They predict physical motion from state and action on held-out episodes;
robot-control success is not the measured outcome. All five are Tier 2 stretch
tests, with oracle/destructive controls and actual-training GIFs. See the
[protocol and measured readout](reports/forge/robotics-readout.md).

### Minimal Python Example: Predicting Subsequent Points on a Circle Online

```python
import torch
from particlegan import GANTrainer, get_recipe, init
from particlegan_forge import NamedStreams
from particlestream import (
    CircleOrbitStream,
    OnlineSession,
    StreamImageCritic,
    StreamImageGenerator,
    extract_circle_coords,
    make_stream_memory,
)

# 1. Named RNG streams rooted at protocol seed 0
streams = NamedStreams(seed=0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Task-owned conditional generator, critic, and causal state memory
G = StreamImageGenerator(z_dim=8, width=16, context_dim=16).to(device)
D = StreamImageCritic(width=16, context_dim=16).to(device)
memory = make_stream_memory(
    {"kind": "fast_weight", "reader": "causal_state", "dim": 16, "decay": 0.90, "write_lr": 0.35}
).to(device)

recipe = get_recipe("bcap_adam", batch_size=1, num_particles=32, z_dim=8, prior_kind="mog", loss="non_saturating")
prior = recipe.make_prior(
    device=device, sigma=0.025, generator=streams.generator("init", component="prior", purpose="locations", device=device)
)
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0, max_steps=480)

# 3. Interleaved live serving and single-arrival online learning
stream = CircleOrbitStream(device=device)
data_rng = streams.generator("data", component="stream", purpose="training", device=device)
serving_rng = streams.generator("eval", component="serving", purpose="prediction", device=device)

session = OnlineSession(trainer, G, D, memory, predictive=True, serving_generator=serving_rng)

# Declared warm-up arrival initializes the causal context (no optimizer step)
first_frame, _ = stream.next_frame(data_rng)
session.observe(first_frame)

for step in range(1, 9):
    # Predict the next (x, y) point frame BEFORE the stream reveals it
    predicted_frame = session.predict()
    pred_xy = extract_circle_coords(predicted_frame)[0].tolist()

    # Reveal the true next point on the circle and train once (batch_size=1, no replay)
    next_frame, meta = stream.next_frame(data_rng)
    stats = session.observe(next_frame)
    print(f"step={step} target=({meta['x']:+.2f}, {meta['y']:+.2f}) pred=({pred_xy[0]:+.2f}, {pred_xy[1]:+.2f})")
```

---

## Tier 1 Gauntlet (`single_stream_stability` v11)

Every candidate is evaluated with **one global recipe across all 10 required tasks** (`steps=480`, `batch_size=1`, `num_particles=32`, `z_dim=8`, `MoGParticlePrior` with $\sigma=0.025$, protocol seed `0`). A task passes only if **all 5 terminal checkpoints (`steps 400, 420, 440, 460, 480`)** pass every numerical gate simultaneously, training remains finite, and evaluation causes zero unintended RNG deviations.

| Task ID | Stream & Challenge (`batch_size=1`, no replay) | Numerical Gates | `online-feature-prior-bce` Status | Actual-Training GIF |
| --- | --- | --- | --- | --- |
| `seq_img_round_robin_bars4` | Deterministic 4-bar round-robin cycle (`dwell=1`) | `hq >= 0.90`, `modes == 4`, `finite_template_tv <= 0.15` | **PASS** (`5/5`, `hq=1.0`, `tv=0.0`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_round_robin_bars4.gif) |
| `seq_img_dwell_bars4` | Correlated blocks of `dwell=16` identical frames per mode | `hq >= 0.85`, `modes == 4`, `finite_template_tv <= 0.20` | **PASS** (`5/5`, `hq=1.0`, `tv=0.0312`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_dwell_bars4.gif) |
| `seq_img_translating_bar_next` | Bouncing bar (`0,1,2,3,2,1`); disambiguate direction from interior frames | `next_frame_rmse <= 0.12`, `direction_acc >= 0.90` | **PASS** (`5/5`, `acc=1.0`, `rmse=0.0085`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_translating_bar_next.gif) |
| `seq_img_fork_rollout` | Shared stem splitting fairly into Left or Right future | `hq >= 0.85`, `within_state_modes == 2`, `branch_tv <= 0.20` | **PASS** (`5/5`, `hq=1.0`, `tv=0.0`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_fork_rollout.gif) |
| `seq_img_variable_dwell_bars4` | Balanced rotating dwell blocks of `4, 8, 16, 32` frames (`240`-step cycle) | `hq >= 0.85`, `modes == 4`, `finite_template_tv <= 0.20` | **PASS** (`5/5`, `hq=1.0`, `tv=0.0`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_variable_dwell_bars4.gif) |
| `seq_img_rare_mode_bars4` | Nonuniform `5:5:5:1` stream frequencies with a rare 4th mode (`1/16`) | `hq >= 0.85`, `finite_template_tv <= 0.15`, `support_modes == 4`, `1/32 <= rare_mass <= 3/32` | **PASS** (`5/5`, `hq=1.0`, `rare_mass=0.0625`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_rare_mode_bars4.gif) |
| `seq_img_delayed_cue` | Left/Right cue followed by 4 pixel-identical distractors before outcome | `outcome_accuracy >= 0.90`, `prediction_rmse <= 0.12` | **PASS** (`5/5`, `acc=1.0`, `rmse=0.0242`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_delayed_cue.gif) |
| `seq_img_persistent_fork` | 3-step closed-loop rollout on Left/Right fork without teacher forcing | `hq >= 0.85`, `within_state_modes == 2`, `branch_tv <= 0.20`, `trajectory_consistency >= 0.95` | **PASS** (`5/5`, `consistency=1.0`, `tv=0.0312`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_persistent_fork.gif) |
| `seq_img_circle_orbit` | 8-waypoint clockwise circular orbit; 8-step closed-loop rollout without teacher forcing | `orbit_rmse <= 0.12`, `xy_rmse <= 0.15`, `step_accuracy >= 0.90`, `orbit_completion >= 0.90`, `waypoint_modes == 8` | **PASS** (`5/5`, `completion=1.0`, `xy_rmse=0.0036`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_circle_orbit.gif) · [circle-orbit.gif](docs/media/readme/circle-orbit.gif) |
| `seq_img_square_circle_cycle` | Bidirectional 8-waypoint Square $\leftrightarrow$ Circle CycleGAN; 8-step cross-fed closed-loop rollout | `cycle_rmse <= 0.12`, `s2c_rmse <= 0.12`, `c2s_rmse <= 0.12`, `xy_rmse <= 0.15`, `step_accuracy >= 0.90`, `cycle_completion >= 0.90`, `waypoint_modes == 8` | **PASS** (`5/5`, `completion=1.0`, `xy_rmse=0.0038`) | [goal.gif](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence/resolve/ebe7e7758a5094061d7fc565e3bc5cbd2a93bb10/media/forge/leaderboard/featureprior-bcap/online-feature-prior-bce/seq_img_square_circle_cycle.gif) · [square-circle-cycle.gif](docs/media/readme/square-circle-cycle.gif) |

---

## Trainer Families & Key Findings

ParticleStream evaluates recipes across 10 trainer families built on the public `ParticleGAN` formulations (`GAIL-BCAP`, `CausalContraction-GAN`, `SubspacePrior-BCAP`, `ResidualPrior-BCAP`, `FeaturePrior-BCAP`, `BCAP`, `BISPF`, `FastWeight-BCAP`, `Global-Stream-BCAP`, and `KA2`) under strict single-arrival execution (`replay_policy="none"`, `rehearsal_batch=0`):

1. **`GAIL-BCAP` (`online-causal-contraction-v4-hybrid`, default) — `19/21 PASS` (`10/10` Tier 1 required + `9/11` stretch)**:
   - The default Forge CLI candidate (`DEFAULT_FORGE_CANDIDATE`) and generalized Python recipe (`DEFAULT_STREAM_RECIPE = "hybrid_causal_contraction"`, `VectorHybridCausalContractionPrior`).
   - Composes Frontier `GAILConditionalReconstruction` as the un-starved base `p_head` provider with paired unit-energy ORF Sherman-Morrison RLS (`rff_omegas=(3.5, 4.0)`, `rff_d_k=1536`, `rff_gamma=0.998`, `rls_reg=0.01`), quadratic residual-variance gating (`rls_var_tau=0.007`, `rls_var_power=2`), `StickBreakingCopyGate` (`gate_init_bias=(1.5, 3.5)` supervised against causal D-phase `p_head_d`), and calibrated `clean_d_self_g` rollout contraction (`warmup=20`, `period=3`, `phases=(1, 2)`, `drift_scale=3.5`).
   - Clears all `10/10` Tier 1 required tasks, `2/2` Tier 1 stretch (`dense4`, `tokens`), `5/7` Tier 2 stretch (`kernel2x2`, `add`, `FetchReach`, `FetchSlide`, `FetchPickAndPlace`), and `2/2` Tier 3 stretch (`velocity_extrapolation` + `5/5` closed-loop physical rollout `seq_rollout_planar_body_closed_loop`).
2. **`CausalContraction-GAN` (`online-causal-contraction-v22-rls-v5-pure`, pure-adversarial) — `16/21 PASS` (`10/10` Tier 1 required + `6/11` stretch)**:
   - Exported as `PURE_ADVERSARIAL_FORGE_CANDIDATE` and generalized via `get_stream_recipe("causal_contraction_v5_pure")` (`VectorCausalContractionPrior(rff_update_mode="rls")`; `causal_contraction_v4_pure` also preserved).
   - Strictly pure-adversarial on `particlegan==0.20.0` `unified_v22` (`penalty_weight=0.0`, `0` norms, `0` softmax, `0` auxiliary CE/KL/MSE/L1/BCE losses, `_fwad_path_is_attn_free=True`), passing all `10/10` Tier 1 required tasks plus `6/11` stretch (`dense4`, `tokens`, `FetchReach`, `FetchPickAndPlace`, `FetchSlide` `5/5`, and `5/5` closed-loop physical rollout `seq_rollout_planar_body_closed_loop` at `12.79 mm`, `con=0.908`, `pen=0.000`).
3. **`FeaturePrior-BCAP` (`online-feature-prior-bce`, historical Tier 1 baseline) — `11/21 PASS` (`10/10` Tier 1 required + `1/11` stretch)**:
   - Combines `bcap_adam` with the causal state reader (`reader="causal_state"`) and `FeatureConditionalReconstruction` (`router="feature_conditional"`, `reconstruction_loss="binary_cross_entropy"`, weight `10.0`).
   - Encodes each arriving frame via a fixed $8\times 64$ orthogonal projection initialized from the protocol `init` RNG stream, maintains bounded empirical feature/context transition counts (`32` features, `64` contexts), uses zero generator probe forwards, and passes all 10 Tier 1 tasks (`100%` circular orbit and Square $\leftrightarrow$ Circle CycleGAN completion).
4. **Unrouted Strict Online Baselines (`online-bcap-adam`, `online-bispf-early`, `online-ka2-ready`) — `0/10 FAIL`**:
   - Without feature-conditional or causal-contraction routing, single-arrival `batch_size=1` updates without replay chase the currently arriving mode during long dwell blocks (`dwell=16..32`), lose rare modes, and drift during multi-step closed-loop rollouts (`seq_img_persistent_fork`, `seq_img_circle_orbit`, and `seq_img_square_circle_cycle`).
5. **Competitive & Context-Balanced Transport (`online-bcap-transport-causal`, `online-bcap-balanced`)**:
   - Context-balanced transport recovers `seq_img_round_robin_bars4` and `seq_img_rare_mode_bars4` (`2/8` on the 8-task cohort) by maintaining per-context transport duals, but requires 32 inference probes per update and does not solve variable dwell or closed-loop trajectory rollouts.

See [`reports/forge/technique-inventory.md`](reports/forge/technique-inventory.md) for the complete generated leaderboard and [`reports/forge/research-notes.md`](reports/forge/research-notes.md) for full experimental analysis.

---

## Repository Structure

- [`particlestream/recipes.py`](particlestream/recipes.py) & [`particlestream/vector_priors.py`](particlestream/vector_priors.py) — Strictly Torch-free `StreamRecipe` API (`hybrid_causal_contraction` default, `causal_contraction_v5_pure` / `v4_pure`, and legacy presets) plus domain-agnostic batched `[B, *target_shape]` priors (`VectorHybridCausalContractionPrior`, `VectorCausalContractionPrior`, `VectorGAILConditionalPrior`, `VectorFeatureConditionalPrior`).
- [`particlestream/forge.py`](particlestream/forge.py) — Unified `particlestream` CLI (`validate`, `run`, `core`, `robotics`, `rollout`, `compare`, `compile`, `theory`, `discover`, `loop`, `study`, `publish`) defaulting to `online-causal-contraction-v4-hybrid`, and `StreamWorkspace`.
- [`particlestream/hybrid_contraction_prior.py`](particlestream/hybrid_contraction_prior.py) & [`particlestream/contraction_prior.py`](particlestream/contraction_prior.py) — Forge `batch_size=1` Unified Frontier (`v4-hybrid`, `19/21`) and pure-adversarial (`v5-pure`, `16/21`) contraction priors over `causal_scan.py`, `rff_memory.py`, `copy_gate.py`, and `rollout_contraction.py`.
- [`particlestream/theory_graph.py`](particlestream/theory_graph.py) & [`particlestream/studies.py`](particlestream/studies.py) — Disintermediated `Theory -> Capability <- Task` graph, mechanism-bleed guards, Capability × Family matrix, and frozen study cards.
- [`particlestream/agent_loops.py`](particlestream/agent_loops.py) & [`docs/agent-loops/README.md`](docs/agent-loops/README.md) — Executable 4-loop discovery engine (`experiment`, `capability`, `theory`, `hill_climb`) and playbooks.
- [`particlestream/hf_publish.py`](particlestream/hf_publish.py), [`ops/hf_space/`](ops/hf_space/), & [`scripts/check_repo_bloat.py`](scripts/check_repo_bloat.py) — Hugging Face Dataset + Static Space publisher and Git bloat guard.
- [`ops/colab_forge.py`](ops/colab_forge.py) & [`docs/forge-colab.md`](docs/forge-colab.md) — 2-worker Google Colab GPU orchestrator for Forge refreshes and targeted sweeps.
- [`particlestream/tier1.py`](particlestream/tier1.py) — Tier 1 task declarations (`TIER1_TASKS`), candidate specifications (`CANDIDATES`), decoupled shared-harness hashing, and the `seq_image` adapter.
- [`particlestream/challenges.py`](particlestream/challenges.py) — Sequential challenge streams (`VariableDwellBarsStream`, `RareModeBarsStream`, `DelayedCueStream`, `PersistentForkStream`, `CircleOrbitStream`), numerical scorers, and `render_circle_orbit_gif`.
- [`particlestream/challenge_adapter.py`](particlestream/challenge_adapter.py) — Isolated evaluation and closed-loop rollout harnesses for Tier 1 challenges.
- [`particlestream/online.py`](particlestream/online.py) — `OnlineSession` serving-before-arrival loop and strict batch-size-one / no-replay execution guards.
- [`particlestream/memory.py`](particlestream/memory.py) — `CausalStateMemory` reader and bounded fast-weight context state.
- [`particlestream/feature_prior.py`](particlestream/feature_prior.py) — `FeatureConditionalReconstruction` prior manipulator (`online-feature-prior-bce`).
- [`EXPERIMENTATION.md`](EXPERIMENTATION.md) — Protocol rules, task/recipe ownership, and CLI usage.
- [`RESEARCH_GLOSSARY.md`](RESEARCH_GLOSSARY.md) — Definitions of trainer formulations (`BCAP`, `BISPF`, `KA2`), priors, and metrics.
- [`DEAD_ENDS.md`](DEAD_ENDS.md) — Documented negative results and dead-end hypotheses.

---

## License

MIT — see [LICENSE](LICENSE).
