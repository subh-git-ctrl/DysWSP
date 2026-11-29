# Phase 5C readiness

## Selected development model

Use **SmolLM2-1.7B-Instruct**, revision `31b70e2e869a7173562077fd711b654946d38674`, on the free-text selection-v3 endpoint. It cleared the frozen development targets with 54/56 classifiable responses, 9/12 supported controls, 12/12 withheld controls, and five control-complete, repeatable failure groups. Its closed-choice endpoint passed 26/56 and withheld controls 6/12. Keep that endpoint diagnostic. The lower 135M study remains the completed initial result. Qwen 2.5 1.5B is a bounded development fallback with four individually eligible groups and 6/12 supported controls. [Comparison](MODEL_SELECTION_REPORT.md)

## Bounded development procedure

Use the [SmolLM2-1.7B profile](configs/phase5c-smol17-development-profile.toml) with batch one, four CPU threads, native BF16 inference, blocks 0/12/23, and a FP32 SAE with widths 2,048→3,072. Start with groups 03, 05, and 07 to cover link reasoning, recency and conflict. Bind a reviewed development dataset and explicit fifth recovery role before the existing Discovery CLI can run. Fit geometry thresholds from independent development activations at the new width. Begin with at most 4,096 vectors per site and 160 optimization steps, 96 latent proposals, 12 recovery generations and 288 total search forwards. Screen one recovered group first with at most 80 causal forwards. Evaluate at most six eligible edit programs across 60 acceptance forwards, with realized norms measured after BF16 rounding.

The selected checkpoint's median free-text call was 7.86 s and the 56 calls took 448.16 s. At that observed rate, 64 calls across four evaluation arms would take roughly 8.5 min for generation alone. Initialization, scoring, localization, SAE training and artifact verification are additional. Measure those costs on the first bounded group.

A parallel [blinded induced-defect control](POSITIVE_CONTROL_PROTOCOL.md) is mechanically feasible. Freeze separate cases and preserve the oracle distinction. No induced defect, accepted recovery, causally justified edit, repair effect or migration has been measured in Phase 5B. Proceed to a bounded development pilot. Reassess formal readiness after Discovery and causal specificity can be demonstrated. The 24 reserved cases across three disjoint families have zero model calls. The original 35 previously evaluated holdout cases count as exposed.
