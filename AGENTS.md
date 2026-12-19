**Experiment work: read [EXPERIMENTATION.md](EXPERIMENTATION.md), [RESEARCH_GLOSSARY.md](RESEARCH_GLOSSARY.md), [docs/theory.md](docs/theory.md), and [docs/agent-loops/README.md](docs/agent-loops/README.md) first.**
Read [reports/forge/EXPERIMENT_MEMORY.md](reports/forge/EXPERIMENT_MEMORY.md), [reports/forge/technique-inventory.md](reports/forge/technique-inventory.md), and [docs/theory-learnings.md](docs/theory-learnings.md) before proposing another idea.

- Do not run seed-only experiments (protocol seed is `0`).
- Be token efficient and keep logs easy to tail (`runs/forge/events.jsonl`, `runs/forge/loop-events.jsonl`).
- Use one global recipe across tasks; declare recipe deltas explicitly.
- Every task must execute through `particlegan==0.19.0` and `particlegan_forge`, declare numerical pass/fail gates, validate with oracle and destructive controls, and produce an actual-training `goal.gif`.
- Keep the `Theory -> Capability <- Task` graph clean (`particlestream validate`, `particlestream theory audit`): zero mechanism bleed in `configs/forge/capabilities.json` or pure `docs/theory.md`, zero direct task->theory tags, and inline `capabilities` + `isolation_metrics` on tasks.
- Use the 4 closed agent discovery loops (`particlestream discover backlog`, `particlestream loop prompt|log|history`, `particlestream study ...`) to discover experiments, capabilities, theory revisions, and recipe hill-climbs.
- Only keep one generated leaderboard per goal (`reports/forge/technique-inventory.md`, with embedded Capability Matrix and companion `reports/forge/THEORY_HUB.md`).
- Summarize and give explanations, leaderboard, and recommendations after running experiments.
- commit and push as you go
- develop->master PR should always exist and have a link to the up to date develop/reports/forge/technique-inventory.md
- every experiment should be batch size 1 sequential in this repo
- Stack experiments on busy GPUs, don't wait for GPUs to be free. Other experiments may be running and we don't want to worry about coordination
- For multi-task / cohort refreshes, dispatch across 2 Colab GPU workers via `ops/colab_forge.py` (never send HF tokens to Colab) and publish evidence/media to Hugging Face via `particlestream publish` (`HyperGAN/particlestream-forge-evidence` + `HyperGAN/particlestream-leaderboard`), enforcing `python scripts/check_repo_bloat.py`.
