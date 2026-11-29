# Independent induced-defect feasibility

## Frozen design

Three archive-family development cases and two registry-family evaluation cases are separate from the naturally occurring failure groups. The bounded edit is a single rank-one update to `model.layers.12.mlp.down_proj.weight`, with nominal strength 0.6 and realized caps of 1.0 absolute and 0.01 relative L2. Its input vector is the normalized pre-projection activation from the red development case. Its output vector is the negative normalized gradient of the red token's log probability. Evaluation prompts are excluded from the direction calculation.

Acceptance requires both red cases to move from classified pass to classified failure and the blue and withheld control cases to pass in both arms. The matched random direction is scored when its post-rounding L2 can be matched. The original checkpoint is immutable and the modified projection must be restored exactly. The natural-failure localization stage receives no induced weights, edit recipe, or direction. Oracle restoration is a control for reversibility.

## Observed result

The rank-one edit changed the BF16 tensor bytes and realized L2 **0.587984**, or **0.00128194** relative to its original norm. The distinct matched random realized L2 was **0.587991**, within about **0.00123%** relative to the edited L2. Original and random arms passed all five prompts. The induction arm retained both red answers and both blue answers; the withheld case moved from classified `UNKNOWN` to the ambiguous `Sari93 is not listed as green.` The declared induced defect was therefore **not established**. The observed collateral ambiguity is a control failure, not evidence of targeted induction.

| Arm | Archive development passes | Registry evaluation passes | Red pass-to-failure transitions |
| --- | ---: | ---: | ---: |
| Original | 3/3 | 2/2 | 0 |
| Rank-one induction | 2/3, one ambiguous | 2/2 | 0 |
| Matched random | 3/3 | 2/2 | 0 |

The original projection SHA-256 and the repeated development red response were exactly restored, and the disk checkpoint checksum remained unchanged. The resumed run took **165.76 seconds** at **4,720.41 MiB** peak RSS, reusing the five saved original outputs from the stopped full-prefix compute trial. The preprojection activation came from the full prefix, while the last-token gradient used the fixed prefix cache. The red log probability was −3.41992 on the full-prefix pass and −3.31385 on the cached gradient pass. This numerical difference is recorded as a limitation of the intervention direction. The frozen positive-control strength and gate were unchanged.

The realized recipe is saved separately under the ignored run's `phase5c/private-positive/` directory. No independent localization ran on induced weights. No induced model was advanced to a blinded Phase 5D repair trial. [Raw responses and edit receipt](docs/phase5c/positive-results.json)
