# Preliminary causal localization

## Frozen evidence requirements

The first accepted latent antecedent is the primary target. If there is no accepted antecedent, the first group in frozen order (03) receives a separate text-space diagnostic. The screen uses zero-based blocks 0, 12, and 23 and each block's attention, MLP, and decoder outputs. Matched supported and withheld prompts contribute interventions in both directions at their last unpadded assistant-prefix positions.

The metric is the geometric mean of expected-answer token probabilities. It is a teacher-forced intervention signal and is separate from free-text behavioral validation. Mean target improvement must be at least 0.01 and must exceed or equal the largest absolute control effect. All three baselines and the top-ranked site's first interchange are repeated, under the 80-forward ceiling. All hooks must be removed and projection bytes and checkpoint hashes must match the original.

## Observed result

No latent handoff existed. The completed screen was the **group 03 text-space diagnostic**, targeting `ms-03-source` with `ms-03-supported` and `ms-03-withheld`. Baseline expected-answer probabilities were 0.00003659, 0.00037338 and 0.00077174 respectively. All nine sites had negative specificity. Eight were inconclusive and block 12's decoder output had a negative mean target effect. No site qualified under either the frozen 0.01 target-gain floor or the shared runner's less stringent default 0.001 floor.

| Site | Mean target interchange gain | Max absolute control interchange effect | Specificity |
| --- | ---: | ---: | ---: |
| 0 attention | +0.00000261 | 0.00001837 | −0.00001576 |
| 0 block | +0.00000261 | 0.00001837 | −0.00001576 |
| 0 MLP | +0.00000178 | 0.00001801 | −0.00001623 |
| 12 attention | +0.00000874 | 0.00007371 | −0.00006497 |
| 12 MLP | +0.00000692 | 0.00018657 | −0.00017965 |
| 23 block | +0.00015090 | 0.00033679 | −0.00018590 |
| 23 MLP | +0.00001296 | 0.00021388 | −0.00020093 |
| 23 attention | +0.00002372 | 0.00026373 | −0.00024001 |
| 12 block | −0.00001735 | 0.00049488 | −0.00051224 |

There were 72 recorded interventions and eight capture, unchanged, or repeat calls, for 80 total. Ablation and interchange effects spanned −0.00077157 to +0.00497400 across the recorded roles. That range includes control responses and does not imply specificity. The top-ranked site's first interchange and all unchanged baselines replayed exactly. No hooks remained, the screened projections matched their original hashes, and the official disk checkpoint hash was unchanged.

The stage took **1,039.10 seconds** at **3,788.07 MiB** peak RSS, with no net swap loss. This single-group, last-token screen is insufficient to rule out useful interventions elsewhere. No WSP-inspired proposal was justified. [Full score trace](docs/phase5c/causal-results.json)
