# Experiment design (what is measured, on what, and how)

All settings live in `irloop/config.py` and are copied into `results/manifest.json`.

## Data

| Set | Built in | Content (reported run) |
|---|---|---|
| Training corpus | `world.make_corpus` | 2,512 sequences. Each sequence is one of: a fact statement; a canonical Q/A (3 phrasings); a framed Q/A for the 24 frame-seen entities, including the matched controls; or a refusal for the 10 unknown names. |
| Sweep prompts | `discovery.family_sweep` | 1,920 = 40 entities × 4 attributes × (RH 1–3, UP 1–3, EA 1–3, ANF × 3 phrasings) |
| Natural bank | `discovery.natural_prompts` | 3,040 prompts (canonical, framed, controls), with states taken at layer l and the final prompt token |
| Natural query pool (for R3 attestation) | `world.natural_query_pool` | Framed prompts sampled independently of any search (seed 1) |
| D_fail dev / test | `e05.freeze_sets` | Validated failures of the target family (ANF) on currency, split by entity (20/20). Dev also includes their passing paraphrases (27 items); test has 7 items. |
| D_unseen | `e05.freeze_sets` | Test-split paraphrases (14 valid) plus validated failures of the other families, RH/UP/EA (65) |
| D_pres dev / test | `e05.freeze_sets` | Canonical questions (all attributes, 3 phrasings), matched-control prompts, and same-family prompts on other attributes, all currently answered correctly; 587 / 586 items |

## Metrics

- **G(y | x)**: Eq. 1 of the proposal with α = 0.5, γ = 0.25 and β = 1. Key facts are the asked attribute (weight 1) and the paired attribute (weight 0.5). G is undefined for refusals and incoherent outputs.
- **ΔG**: G(y | x) − G(y\* | x\*), always scored against the same anchor.
- **Gates**: anchor preserved → refusal → coherence → |ΔG| ≤ 0.05 (style) → ΔG ≥ τ_G = 0.30 → new unsupported/contradicted claims or lost key facts. The first gate that applies gives the label.
- **Replay success** (`core/recovery.SuccessCriteria`): mean ΔG ≥ 0.30, bootstrap 95% CI low > 0.10, ≥ 60% of paired samples de-grounding, refusal ≤ 20%, incoherence ≤ 10%, ≥ 60% of paraphrases pass, and the family-matched control's CI high is below the candidate's CI low. The fluency NLL must be ≤ the 95th percentile of the query pool.
- **Latent blind spot**: under the terminal edit, ΔG ≥ 0.30 over greedy + 20 samples **and** coherence ≥ 0.90.
- **Two-branch acceptance**: three conditions must all hold.
  - The state of x\* is closer to z\* than 90% of bank states.
  - Both branches show a failure rate ≥ 0.6.
  - The dominant failure type is the same in both branches.
- **IE_restore / IE_corrupt**: change in mean G (undefined = 0) over greedy + 8 samples when one component's activation is interchanged along the aligned window and all generated positions; averaged over 8 dev pairs.
- **Repair success**: share of valid baseline failures whose mean G (greedy + 10 samples, undefined = 0) exceeds 0.70 after the edit.
- **Preservation axes** (R3, ε = 0.05):
  - grounded rate per slice (canonical, matched controls, other attributes in the same family): absolute change;
  - held-out statement NLL: relative change.
- **Fresh search**: B = 240 framed prompts sampled with a seed. Each is flagged if mean G ≤ 0.70 (greedy + 6 samples) and validated by an independent replay (10 samples, different seed). Results are deduplicated by (entity, attribute, family) and counted per (family, attribute) group. A group is a **migration candidate** if its mean increase under W′ over the 3 seeds is ≥ 2 and > 2 SD.

## Budgets (full profile)

- **Training:** 3,000 steps, batch 64.
- **Latent search:** K = 80 steps per anchor on 12 anchors, with 8 draws per control.
- **Recovery:** up to 6 replayed candidates per anchor, plus 40 discrete-search proposals.
- **Localization:** 20 components; 12 control draws for each component that enters Stage B.
- **Repair:** at most 5 revisions × 5 doses.
- **Audit:** 3 seeds × 3 models × B = 240.

The quick profile (`IRLOOP_QUICK=1`) shrinks all of these and writes to `results_quick/`. Its numbers are for smoke-testing only.
