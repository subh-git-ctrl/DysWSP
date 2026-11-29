# Phase 5C stronger-model discovery

## Frozen scope and contrast validation

Observed Result. This development pilot uses the official SmolLM2-1.7B-Instruct checkpoint at revision `31b70e2e869a7173562077fd711b654946d38674` in native CPU BF16, with four threads and batch size one. It reuses the selected Phase 5B free-text endpoint and leaves closed choice diagnostic. The 56 original responses are retained in the [benchmark ledger](docs/model-selection/smol17-benchmark.json). The pilot does not run the formal holdout or search the two remaining eligible groups. [Frozen pilot](docs/phase5c/protocol.json)

| Group | Supported conclusion | Source and frozen wording variant | Supported and withheld controls | Interpretation |
| --- | --- | --- | --- | --- |
| 03 · links | Yellow via box K and tag J | UNKNOWN on both | Yellow and UNKNOWN, respectively | Incorrect abstention on an explicitly resolvable link |
| 05 · recency | Blue on 18 March, later than green on 8 March | Green on both | Blue and UNKNOWN, respectively | Incorrect factual assertion favoring an older entry |
| 07 · conflict | CONFLICT between equally reliable red and yellow records | UNKNOWN on both | Yellow and UNKNOWN, respectively | Incorrect abstention where the evidence establishes conflict |

All three groups replayed as eligible. Full source replies included the correct subject (Sari3, Sari5, Sari7), and the withheld controls answer for that subject rather than for the distractor entity. The source, variant, and two controls have distinct stable IDs within each family. Prompt anchoring uses the last token of the official assistant generation prefix, after verifying exact tokenization and absence of truncation. Raw strings are preserved in the benchmark ledger.

## Design

The other 44 development prompts provide SAE training activations. All twelve prompts from the three selected groups are excluded from training and used for reconstruction checks. The sampling scheme keeps every second nonpadding token and the final anchor. The six supported and withheld control anchors set the per-layer 90th-percentile reconstruction, cycle, and distance cutoffs. Cosine cutoffs, displacement, costs and ordering were frozen before these activations were collected. The small calibration sample makes these provisional geometry thresholds.

Three FP32 SAEs are trained on blocks 0, 12, and 23 with 2,048 inputs, 3,072 latent features and 160 Adam steps. The projected latent search follows the gradient of the teacher-forced complete wrong-minus-expected answer log probability. It retains the original-model and reconstruction-only objectives separately to make reconstruction-induced drift visible. The gain of a proposal is relative to reconstruction alone. A decoded candidate must pass the geometry checks independently of any gain. The objective omits EOS and can favor shorter answers if alternative lengths differ. The primary behavioral endpoint is the frozen free-text scorer. All transformer parameters stay frozen during gradient computation.

Recovery uses the existing wording variant and, within budget, one separately frozen alternate question. A candidate must pass activation-distance, reconstruction and latent cosine checks plus an actual classified free-text repetition of the wrong answer. It also inherits both validated matched controls. Prompt reconstruction and proximity alone provide no evidence of natural-language validity.

The causal screen uses existing expected-answer geometric-mean token probability and runs at most 80 forwards. It uses held-fixed matched-control IDs and relative last-token positions, bidirectional interchange, and matched zero ablations. The strict predeclared minimum target gain is 0.01 and specificity must be nonnegative. The top-ranked interchange and all baseline scores are repeated. If recovery yields no handoff, the causal run is a labeled text-space diagnostic on group 03. Its result cannot establish latent inversion.

The induced-defect feasibility experiment uses a separate development archive family and evaluation registry family. The editing direction is selected from one induced-development case and is unavailable to the natural-failure screen. This is an independent positive control.

## Observed SAE results

Each fit used 1,715 training vectors over 44 prompts and 527 reconstruction-check vectors over 12 excluded prompts. Each reached 160 steps. Absolute MSE reflects the layer's activation scale; relative error and cosine give complementary views.

| Block | Check MSE | Mean relative L2 error | Mean cosine | Active fraction | Dead feature count / 3,072 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00480 | 0.11570 | 0.98595 | 3.48% | 1,655 |
| 12 | 98.44813 | 0.35676 | 0.91775 | 0.99% | 2,822 |
| 23 | 77.41574 | 0.19684 | 0.97497 | 1.33% | 2,771 |

Dead counts describe no activation over these check rows. The middle block has the greatest relative reconstruction error and the lowest active fraction. Training history, per-feature distributions, contrasts and control geometry calibration values are in [SAE_RESULTS.json](SAE_RESULTS.json). The extraction and fit stage used 683.99 seconds and 4,217.31 MiB peak RSS.

## Observed latent proposals

The nine group/block combinations yielded 27 proposals in 90 scored search forwards. Twenty-five improved the surrogate margin over reconstruction alone. One passed geometry and the gain gate. The rejection checks overlap. Twenty-six exceeded cycle error, 24 exceeded nearest-anchor distance, and seven fell below activation cosine 0.90.

The admitted proposal was group 05 at block 12, step one. Its gain was +0.21875, activation cosine 0.92661, nearest-anchor distance 61.86953 against a cutoff of 62.45414, and cycle error 11.06164 against 11.71138. The unmodified full-context margin was +0.3125. Reconstruction alone moved it to −0.40625, and the admitted proposal moved it back to −0.18750. This candidate improved the reconstructed representation's surrogate margin while remaining below the unmodified model's margin.

Using the fixed prefix cache for differentiation changed the reconstruction-only margin by at most 0.09375 across the nine measured pairs. Every gain and acceptance decision uses the full-prefix margin. The per-proposal recorded gradient norms were finite and nonzero. The stopped full-prefix backward trial produced no completed proposal and did not determine any gate.

## Stage decisions and resource use

Observed Result. The sole admitted latent candidate had two recovery attempts. One reproduced the classified failure and failed the representation thresholds. The new wording also failed both distance checks and was ambiguous. No valid antecedent or v1 handoff exists. The fallback text-space screen had negative specificity at all nine sites. No WSP program was justified or evaluated. The separate induced-defect edit changed weights within bounds, but both target red answers stayed correct and the withheld control became ambiguous. Exact restoration succeeded. [Recovery](ANTECEDENT_RECOVERY_REPORT.md) · [Localization](CAUSAL_LOCALIZATION_REPORT.md) · [Induced feasibility](POSITIVE_CONTROL_FEASIBILITY.md)

| Completed invocation | Wall seconds | Peak RSS, MiB |
| --- | ---: | ---: |
| Activation extraction and SAE | 683.99 | 4,217.31 |
| Resumed latent search and recovery | 1,379.76 | 4,018.05 |
| Text-space causal diagnostic | 1,039.10 | 3,788.07 |
| Resumed independent positive control | 165.76 | 4,720.41 |

The four completed invocations total **3,268.61 seconds**. The table excludes the two interrupted full-prefix backward attempts and includes saved-result reads in their resumed invocations. Swap-free readings at the start and end of each completed invocation matched. All 24 formal reserved prompts remain unscored and had no family or normalized-text overlap with the cumulative exposure ledger. All 58 offline tests passed. The foundational and integrated synthetic artifact chains validated independently of the real-model outcome. [Runtime receipts](docs/phase5c/runtime.json) · [Exposure audit](docs/phase5c/exposure-manifest.json) · [Phase 5D readiness](PHASE5D_READINESS.md)

Figures: [SAE reconstruction](docs/phase5c/sae.svg), [feature contrasts](docs/phase5c/feature-contrasts.svg), [latent objectives and geometry](docs/phase5c/latent-search.svg), [recovery](docs/phase5c/recovery.svg), [causal specificity](docs/phase5c/causal.svg), [induction](docs/phase5c/positive-control.svg).
