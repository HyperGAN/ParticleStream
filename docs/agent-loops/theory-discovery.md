# Loop 3: Theory Discovery & Revision Playbook

**Goal:** Explain empirical capabilities that lack theoretical grounding (`unexplained_capabilities`) or revise theories contested/falsified by receipts (`contested_theories`), maintaining strict separation between pure mathematical claims and empirical records.

## Entry Triggers

- `audit.gaps.contested_theories` (highest priority: an existing theory's prediction failed or was falsified)
- `audit.gaps.unexplained_capabilities` (empirical capability with no bound theory)
- A study readout ended with `status="falsified"` while targeting a theory

Pull the prompt packet first:

```bash
particlestream loop prompt --loop theory [--target <theory_or_capability_id>]
```

## Procedure

1. **Test theoretical independence.**
   - Check whether an existing theory in `docs/theory.md` + `configs/forge/theory.json` already predicts the observed contrast when confounders are removed.
   - If an existing theory fails on a clean control, narrow its applicability conditions, split it, or replace it — never hide a counterexample.
2. **Update pure theory (`docs/theory.md`).**
   - State the obstruction, regime assumptions, mathematical formulation, competing explanations, and concrete falsification conditions.
   - **Hard purity rule:** `docs/theory.md` must contain **zero** recipe names, candidate IDs, optimizer brand names, or benchmark run tables (`audit_theory_graph` enforces this).
   - Keep stable GitHub-style Markdown headings matching every `doc_anchor` in `configs/forge/theory.json`.
3. **Update the machine-readable theory registry (`configs/forge/theory.json`).**
   - Use the flat schema (`principles` + `theories` — never duplicate numbered `laws`/`sub_laws` or `legacy_aliases`).
   - Every theory entry declares: `id`, `title`, `status` (`active | provisional | contested | superseded`), `doc_anchor`, `statement`, `falsifier`, `predictions` (preregistered quantitative predictions on untouched or contrasting tasks), and `capabilities` (IDs from `configs/forge/capabilities.json`).
   - Adding a capability ID to a theory's `capabilities` list in `configs/forge/theory.json` closes the unidirectional `theory -> capability` link and clears `unexplained_capabilities` (never duplicate reverse links inside `configs/forge/capabilities.json`).
4. **Update the empirical record (`docs/theory-learnings.md`).**
   - Record concrete receipts, margins, falsified-claim postmortems, dead ends, and remaining open questions separately from pure theory.
   - Moving a hypothesis into `docs/theory.md` never elevates its empirical status; only preregistered predictions surviving untouched controls do.

## Verification Gates

```bash
particlestream theory audit
pytest -q tests/test_theory_graph.py tests/test_studies.py tests/test_agent_loops.py
python scripts/check_repo_bloat.py
particlestream loop log \
  --loop theory --action audit_theory --target <theory_or_capability_id> \
  --status audited --artifact docs/theory.md --artifact configs/forge/theory.json \
  --summary "Updated pure theory, concrete falsifier, and empirical record in docs/theory-learnings.md"
```

## Stop Conditions

- You cannot state a concrete falsifier that distinguishes the new explanation from existing theories -> record the open uncertainty in `docs/theory-learnings.md`, keep `status="provisional"`, and route to `experiment` or `capability` discovery instead of adding speculative prose.
- `audit_theory_graph` flags mechanism/recipe bleed in `docs/theory.md` or a broken `doc_anchor` -> fix before committing.
