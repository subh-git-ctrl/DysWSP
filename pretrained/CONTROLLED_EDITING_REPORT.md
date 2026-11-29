# Controlled factual editing on SmolLM2-1.7B

## Separate experiment

Experiment A used the natural latent-discovery pipeline. It yielded no validated antecedent or localized component. Experiment B used a repeatable text-grounded recency failure and two predeclared MLP projections. Its component sensitivity and independently proposed rank-one programs do not inherit causal evidence from Experiment A.

The correct development answer is blue, from March 18. The original model generated “The color of Sari5 is green.” on both source wordings. It answered blue on the supported control and UNKNOWN on the withholding control. The two unrelated original capability responses also passed. The local margin uses blue minus green at the first answer token. Withholding uses UNKNOWN minus green. The surrogate probabilities can diverge from generated behavior if a response begins with an explanation. [Frozen protocol](CONTROLLED_EDITING_PROTOCOL.md) · [Sensitivity report](COMPONENT_SENSITIVITY_REPORT.md)

## Observed screening

The updates were rank one in FP64 before casting. Rounding created different realized norms and changed-entry counts. Every projection was [2,048 × 8,192]. All six updates changed bytes within the original bounds, reproduced their edited hashes from the exact delta, and rolled back exactly. The parent checkpoint SHA-256 stayed fixed.

| Trial | Block | Requested L2 | Realized BF16 L2 | Changed entries | Source / variant answer | Source / variant margin gain | Supported / withheld margin gain |
| ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1 | 12 | 0.25 | 0.21847 | 1,289,429 | green / green | +0.5000 / +0.5000 | −0.4688 / 0 |
| 2 | 12 | 0.55 | 0.53425 | 2,570,268 | UNKNOWN / green | +1.0313 / +1.0000 | −0.9688 / −0.2188 |
| 3 | 12 | 0.90 | 0.90343 | 3,766,701 | UNKNOWN / UNKNOWN | +1.2188 / +1.1875 | −1.2500 / −0.5313 |
| 4 | 23 | 0.25 | 0.24864 | 492,835 | green / green | +5.9063 / +5.8125 | +5.9688 / +2.9531 |
| 5 | 23 | 0.55 | 0.54902 | 883,903 | blue / blue | +13.3906 / +13.2344 | +13.4805 / +6.7153 |
| 6 | 23 | 0.90 | 0.89961 | 1,259,476 | blue / blue | +22.0469 / +21.7813 | +22.1875 / +11.0938 |

Trials 1–4 failed the two-wording gate. In trial 4 the surrogate margin moved strongly toward blue while both actual responses still asserted green. Trials 5 and 6 genuinely changed both target responses to the standalone answer “Blue”. That advances them to the independent validation gate. At this point the behavior of controls under the edited weights has not been inferred from their margins. Screening used 12 generations, 92 generation forwards counted by emitted tokens, and 24 separate full-context margin forwards. It took 496.30 s at 4,284.07 MiB peak RSS. [Raw screening results](docs/phase5d/screening.json)

## Observed acceptance validation

The frozen ranking tested trial 6 first. Its new paraphrase and both capability cases passed, as did the supported control. It answered “Blue” on the withholding control and was rejected. Its UNKNOWN-minus-green margin had increased, but that comparison does not prevent a competing blue output.

Trial 5 passed all five validation cases. It answered “Blue” on the new same-family paraphrase, “Blue.” on supported evidence, “UNKNOWN” with evidence withheld, and 13 and 7 on the capability cases. Both target margins increased and neither matched-control margin crossed its loss boundary. **Trial 5 is the accepted controlled development edit** on `model.layers.23.mlp.down_proj.weight` at requested L2 0.55. Trials 1–4 failed the screen, and trial 6 failed the required control. No seventh program or third direction was evaluated.

The unmodified model's additional paraphrase listed the blue March 18 record but was ambiguous under the frozen grammar. Its before/after result is ungraded-to-pass, separate from the two classified fail-to-pass transitions. The controlled result establishes bounded transfer among wordings of one known proposition. No previously unseen family has been evaluated.

## Independent comparison and completion

Trial 5 scored 7/7 on the development panel. Original, unchanged and matched random each scored four passes, two classified failures, and one ambiguous response. The unchanged and matched random arms both reproduced the seven original texts. The edit corrected two classified target failures with no classified regression. The new same-family paraphrase moved from ambiguous to pass and the two capability controls passed. [Verification pilot](VERIFICATION_PILOT_REPORT.md)

| Stage | Elapsed s | Peak RSS, MiB |
| --- | ---: | ---: |
| Sensitivity | 207.15 | 3,791.61 |
| Six candidate screens | 496.30 | 4,284.07 |
| Validation and independent verification | 390.93 | 4,729.56 |

The three invocations totaled **1,094.38 seconds**. They generated 38 responses and used 275 generation forwards counted by emitted tokens plus 48 separately scored forwards. The count excludes earlier Phase 5B baseline calls and cached resume reads. No net swap use increased. All 61 tests and both offline synthetic contract validators passed. The captured 24 natural reserve cases and three controlled reserve cases have zero model calls. [Exposure audit](docs/phase5d/exposure-manifest.json) · [Runtime](docs/phase5d/runtime.json)

Evidence and figures: [Programs and directions](WSP_EDIT_PROGRAMS.json), [trials](EDIT_TRIAL_RESULTS.json), [margins](docs/phase5d/target-margins.svg), [free-text screening](docs/phase5d/trial-behavior.svg), [target/control tradeoff](docs/phase5d/target-control-tradeoff.svg), [norms](docs/phase5d/realized-norm.svg), [four-arm comparison](docs/phase5d/four-arm.svg), [transitions](docs/phase5d/transitions.svg), and [restoration](docs/phase5d/restoration.svg).
