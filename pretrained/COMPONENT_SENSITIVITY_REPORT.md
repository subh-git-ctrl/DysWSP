# Localization audit and independent component sensitivity

## Phase 5C audit

Recomputed all 72 intervention effects as after minus before, and all nine specificities as the mean target interchange effect minus the maximum absolute control interchange effect. Every calculation matched the stored result. Target, supported and withheld anchors were at their own final chat-prefix positions 100, 70 and 79. The hooks preserve tuple structure for attention and replace only the selected hidden-state row for attention, MLP or decoder output. The actual hooks were removed, rerun scores matched, and screened weight hashes were unchanged. The pre-existing sign conventions and negative specificity result stand.

Phase 5C measured expected-answer probability directly. It did not calculate a correct-versus-observed-wrong margin. Last-prefix-token intervention is an interpretable aligned site, with limited resolution for evidence selection elsewhere in the context. The supported and withholding controls test distinct behaviors and can differ in token likelihood despite passing free text. Native BF16 and small probabilities make tiny differences hard to interpret. Those limitations do not justify changing the frozen specificity threshold or rerunning the 80-forward diagnostic. [Original Phase 5C evidence](docs/phase5c/causal-results.json)

## Independent Phase 5D method

This method estimates how to perturb the observed text failure. The component list is frozen at the block 12 and 23 down projections. Late MLP projections can write into the residual stream immediately before later decoder computation or readout. The local key is the normalized input to the projection at the assistant-prefix anchor. The output direction is the normalized gradient of blue-minus-green conditional log probability through the frozen model with a detached, fixed prefix cache. The source directions remain fixed across the six magnitude trials. A cached finite difference checks the sign and scale, and full-context perturbations measure the sensitivity of the same local direction on both target wordings and on both matched controls. Whole-weight changes later affect every position, so the local sensitivity is a proposal diagnostic.

## Observed sensitivity

The unmodified full-context blue-minus-green margins were −0.3125 on the source, −0.5000 on the variant and +4.3125 on supported evidence. The withheld margin uses UNKNOWN minus green and was +4.40625.

| MLP block | Gradient L2 | BF16 finite-difference slope | Source-key L2 before normalization | Source gain | Variant gain | Supported gain | Withheld gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 0.29864 | 0.25 | 12.6573 | +0.68750 | +0.71875 | −0.65625 | 0 |
| 23 | 0.09825 | 0 | 254.6123 | +6.28125 | +6.21875 | +6.34375 | +3.15625 |

The cache and full-prefix base margins were identical at both blocks. At block 23 the small ±0.25 finite difference did not resolve the nonzero differentiable slope at native precision. A larger key-scaled local perturbation produced a positive measured target effect. The block 23 infinitesimal slope is therefore unresolved empirically at the small scale, and no quantitative prediction is inferred. Block 12 illustrates how a locally helpful target direction can harm a matched control. Execute both predefined sets under the frozen behavioral gate. Sensitivity used **20 forwards**, **207.15 seconds**, and **3,791.61 MiB** peak RSS. [Full receipts](docs/phase5d/sensitivity.json)
