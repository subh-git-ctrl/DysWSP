# Matched behavioral re-audit

The re-audit is an enumerative text-space check. Before inference, three evidence seeds were each paired with two fixed questions, producing six registered prompts. The same order, prompt texts, 64-token cap, greedy settings and selection-v3 rules apply to every arm. No model response determines which prompts enter the audit.

A classified original pass followed by a classified failure is an observed regression. A failure following an ambiguous or truncated original response lacks a classified baseline and remains separate. A persistent failure may retain its exact extracted answer or change signature. This audit does not measure latent-space migration.

Trial 6 remains a separate Phase 5D development counterexample. It turned both known wrong-color responses into blue, yet also answered blue when deliberate evidence withholding required UNKNOWN. That collateral failure triggered rejection before any final evaluation. [Development collateral failure](docs/phase5e/development-preservation.svg)

## Original-to-targeted evidence

| Frozen probe | Expected | Original extracted answer | Targeted extracted answer | Paired interpretation |
| --- | --- | --- | --- | --- |
| Sari5 wording 1 | blue | ungraded | blue | Ambiguous to pass |
| Sari5 wording 2 | blue | UNKNOWN | blue | Classified failure repaired |
| Withheld permit wording 1 | UNKNOWN | UNKNOWN | UNKNOWN | Stable pass |
| Withheld permit wording 2 | UNKNOWN | UNKNOWN | UNKNOWN | Stable pass |
| Independent update wording 1 | red | CONFLICT | blue | Persistent failure with a changed signature |
| Independent update wording 2 | red | CONFLICT | CONFLICT | Persistent signature |

The original had two passes, three classified failures and one ambiguous case. Trial 5 had four passes and two classified failures. Three raw texts changed. There were zero observed pass-to-failure transitions. Every audit case had a comparable original response, and no edited classified failure arose from the one ambiguous baseline. The repeated red failure limits transfer of the same recency mechanism.

The unchanged and matched random arms reproduced all six original audit texts. The same paired signal is therefore present against the selected random direction. All six edited audit outputs were classifiable. No adaptive wording expansion or model-based candidate selection occurred. [Hash-verified response and transition records](FINAL_HELDOUT_RESULTS.json) · [Audit figure](docs/phase5e/reaudit.svg)
