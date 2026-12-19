---
title: ParticleStream Leaderboard
emoji: 🌊
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: Sequential batch-size=1 Forge leaderboard & capability map
---

# ParticleStream Forge Leaderboard

Interactive zero-backend leaderboard, problem-side capability matrix, theory graph, study cards, and actual-training `goal.gif` gallery for [HyperGAN/ParticleStream](https://github.com/HyperGAN/ParticleStream), backed directly by the [HyperGAN/particlestream-forge-evidence](https://huggingface.co/datasets/HyperGAN/particlestream-forge-evidence) Hugging Face Dataset.

## Views

- **Leaderboard:** Ranked global recipes across required and stretch sequential (`batch_size=1`, `seed=0`, `replay_policy="none"`) tasks, with tier/adapter filtering and clickable task inspection + `goal.gif` playback.
- **Capability Matrix:** Problem-side Capability × Family verdict grid graded strictly from isolating tasks with declared `isolation_metrics` gate witnesses.
- **Theory Graph:** Principles and modular theories linked strictly through capabilities to tasks, showing falsifiers and open discovery gaps.
- **Studies & Media:** Frozen research study cards and a filterable gallery of actual-training `goal.gif` animations streamed directly from `HyperGAN/particlestream-forge-evidence`.

## Deploying

```bash
python ops/hf_space/deploy.py --dry-run
python ops/hf_space/deploy.py
```
