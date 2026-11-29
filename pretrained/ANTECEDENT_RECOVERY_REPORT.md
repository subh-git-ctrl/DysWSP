# Natural-language antecedent recovery

## Frozen evidence requirements

A recovery attempt first needs a latent proposal with a positive measured margin gain and all geometry checks satisfied. The search schedules the original frozen wording variant, then the frozen alternate question where budget allows. The generation must yield the same classified wrong answer under selection-v3, with both matched controls already verified. Recovery also requires latent cosine at least 0.90, bounded target-to-activation distance, and bounded reconstruction error. A repeated wrong answer alone belongs to the text-space baseline.

Only the 03/05/07 development families are eligible. The original 24 reserved prompts are excluded before any scoring. The JSON evidence links successful representations and any v1 handoffs to the content-hashed tensors in the durable run store.

## Observed result

One latent proposal reached recovery. Both group 05 wordings were generated under the frozen scorer. No candidate passed both behavioral and representational checks.

| Wording | Actual response | Frozen behavioral verdict | Latent cosine | Target distance | Reconstruction error |
| --- | --- | --- | ---: | ---: | ---: |
| Original variant | “The color of Sari5 is green.” | Classified wrong as green, equivalent to the source | 0.999522 | 63.80738 | 63.54994 |
| New alternate question | “Based on the records, the color of Sari5 is green.” | Ambiguous under selection-v3 grammar | 0.999440 | 64.51315 | 64.58759 |

Both distances and reconstruction errors exceeded the frozen cutoff of 62.45414. In particular, the equivalent first response did not qualify despite its high cosine. The alternate was left ambiguous despite its apparent color assertion. The furthest search stage used 117 of 288 counted forwards including recovery, with two generations and two recovery extractions. There are **zero accepted antecedents and zero v1 Discovery handoffs**. The three already observed text-space variant failures remain evidence only for the text-space baseline. [Raw recovery and thresholds](LATENT_SEARCH_RESULTS.json)
