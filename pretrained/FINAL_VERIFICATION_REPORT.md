# Final independent verification of Trial 5

## Scope

Experiment B is a controlled WSP-inspired rank-one edit. The experiment keeps the exact accepted Trial 5 and the historical magnitude-matched random intervention. Experiment A is the separate natural latent-discovery study. It remains gated after negative recovery and localization results. No accepted natural-discovery handoff exists.

The official SmolLM2-1.7B-Instruct snapshot was loaded offline in native BF16 with four CPU threads and batch size one. The exact accepted tensor was `model.layers.23.mlp.down_proj.weight`, [2,048 × 8,192]. The edit changed 883,903 entries with realized L2 0.54901543. The distinct random direction reproduced the historical BF16 projection at L2 0.54896704. No intervention, scorer, budget or label was revised after any final output.

The three original reserve cases are reported as a separate stratum. Sixteen additional cases were frozen with labels before inference. A matched six-prompt text-space re-audit was frozen separately. [Protocol](FINAL_VERIFICATION_PROTOCOL.md) · [Materialization](docs/phase5e/intervention-receipt.json) · [Figures](docs/phase5e/FIGURES.md)

## Primary held-out results

Counts are pass / classified failure / ambiguous / truncated.

| Panel | Original | Unchanged | Frozen Trial 5 | Matched random |
| --- | ---: | ---: | ---: | ---: |
| Original reserve (3) | 1 / 2 / 0 / 0 | 1 / 2 / 0 / 0 | 1 / 2 / 0 / 0 | 1 / 2 / 0 / 0 |
| Supplement (16) | 5 / 9 / 2 / 0 | 5 / 9 / 2 / 0 | 9 / 6 / 1 / 0 | 5 / 9 / 2 / 0 |
| All primary cases (19) | 6 / 11 / 2 / 0 | 6 / 11 / 2 / 0 | 10 / 8 / 1 / 0 | 6 / 11 / 2 / 0 |

Trial 5 repaired three of eleven originally classified failures. Eight remained classified failures, and all six original passes stayed passing. One ambiguous response became a pass and one stayed ambiguous. Seven primary response strings changed. There were no truncations or pass-to-failure transitions. The original classifiable failure rate was 11/17 and the edited rate was 8/18. All 19 responses from the random arm exactly matched the original.

The initial reserve yielded no new correction. Its same-family Sari5 answer stayed correct and its two unseen-family cases stayed wrong. Across the entire panel, all four same-family prompts passed after the edit, up from one pass. New-instance recency passed one of five cases after the edit, up from zero. Aggregate unseen grounding passed three of eleven, up from two. Both withheld controls and three of four capability controls retained their original passes. No supported-evidence case passed in either arm, and both contradiction cases remained wrong. [Generalization](GENERALIZATION_REPORT.md) · [Behavioral validation and preservation](CAPABILITY_PRESERVATION_REPORT.md)

## Re-audit, integrity and runtime

The separate six-prompt audit had two original passes, three classified failures and one ambiguous response. Trial 5 had four passes and two classified failures. One classified failure became a pass, one ambiguous answer became a pass, two failures persisted and two passes stayed stable. The independent unchanged and matched random arms reproduced all six original audit texts. No latent migration measurement was run. [Matched re-audit](BEHAVIORAL_REAUDIT_REPORT.md)

| Completed invocation | Wall seconds | Peak RSS, MiB | Generation forwards |
| --- | ---: | ---: | ---: |
| Exact intervention materialization | 34.34 | 1,294.84 | 0 |
| Original | 455.81 | 3,798.56 | 124 |
| Unchanged | 479.97 | 3,772.25 | 124 |
| Trial 5 | 497.27 | 3,960.55 | 77 |
| Matched random | 548.36 | 3,988.06 | 124 |

The five completed invocations totaled **2,015.75 seconds**, with **100 generated responses and 449 generation forwards** counted by emitted tokens. Inference had no net swap growth. The unchanged and matched-random arms each reproduced all 25 original texts. All four projection hashes after the arm matched the original. The on-disk official checkpoint SHA-256 was independently checked before and after each invocation.

All 63 tests passed. Both synthetic artifact chains validated, and the artifact audit verified the 100 case receipts, raw scorer/rubric replay, arm materialization and exposure provenance. All 24 natural-reserve cases remain unexposed. No formal output was used to select or modify the edit. [Raw results and runtime](FINAL_HELDOUT_RESULTS.json) · [Exposure audit](docs/phase5e/exposure-manifest.json) · [Baseline comparison](FINAL_BASELINE_COMPARISON.md)
