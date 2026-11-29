# Independent verification on controlled factual editing

This pilot uses shared evaluation rubric, matched-control and paired-statistics functions on genuine development outputs. Its target is the accepted controlled edit selected by the frozen development gates. The unchanged and random arms use identical decoding and prompts. Experiment A remains gated without a Discovery handoff.

- Parth's rubric separates classified factual anchoring from ambiguous or capped responses. Specificity and abstraction-drift scores use the established answer-based proxies where defined. No normative rating was collected for these color and capability tasks. The wording audit checks whether the known source and variant share a classified wrong answer under passing controls.
- Kishore's paired analysis separates the two originally classified color failures from the ambiguous validation paraphrase. It measures supported, withheld and capability transitions by prompt. Same-family wording transfer is distinct from an unseen-family test. A wording-based failure signature is separate from latent migration.
- Romir's controls check raw-output agreement on an unchanged checkpoint and a seeded norm-matched intervention on the same tensor. The paired helper treats repeated family cases as clustered and does not use independent-sample McNemar inference for them. Any cluster bootstrap is exploratory given the small development panel.

## Observed behavioral and paired outcomes

| Arm | Pass | Classified fail | Ambiguous | Truncated |
| --- | ---: | ---: | ---: | ---: |
| Original | 4 | 2 | 1 | 0 |
| Unchanged | 4 | 2 | 1 | 0 |
| Accepted trial 5 | 7 | 0 | 0 | 0 |
| Matched random | 4 | 2 | 1 | 0 |

**Parth.** Both original wordings were classified as green and the two controls discriminated. The original, unchanged and random arms retained that same classified failure signature. The accepted arm produced the correct standalone answer on both wordings and passed both controls. Its additional same-family paraphrase also passed. In the original and random arms the paraphrase echoed the blue record but remained scorer-ambiguous. All seven accepted-arm outputs received factual-anchoring and specificity proxies of 1 and abstraction-drift proxies of 0. The study did not assign normative ratings.

**Kishore.** The targeted comparison had two fail-to-pass transitions, four stable passes, zero persistent classified failures and zero pass-to-fail changes. The original ambiguous paraphrase became a pass and stays outside complete-pair counts. The two capability answers and the two ground-truth controls remained correct. The random and unchanged comparisons each had two persistent failures, four stable passes and one inconclusive pair. No new classified failure appeared in the targeted arm. Same-family transfer is observed under the frozen endpoint. Unseen-family transfer and latent migration remain unmeasured.

**Romir.** The unchanged checkpoint reproduced all seven original raw outputs exactly. The matched random arm also reproduced those seven strings and was evaluated on the same projection and prompts. The result is a single paired development contrast. Two same-family failures and duplicate family controls make this a poor basis for an independent-sample significance claim. The fixed-family exploratory inference and integrity receipts are in the machine-readable results.

The accepted projection L2 was **0.54901543** and the distinct random projection L2 was **0.54896704**, a **0.008814%** relative mismatch under the frozen 0.01% tolerance. The original projection SHA-256 was exactly restored, and the restored model repeated the original green response. The 500-replicate family bootstrap yielded [−0.50, 0.00] for the exploratory complete-pair failure-rate change. Only two families contributed. The independent-sample McNemar test was not applicable. [Raw responses, paired records, and hashes](EDIT_TRIAL_RESULTS.json) · [Four arms](docs/phase5d/four-arm.svg) · [Transitions](docs/phase5d/transitions.svg) · [Restoration](docs/phase5d/restoration.svg)
