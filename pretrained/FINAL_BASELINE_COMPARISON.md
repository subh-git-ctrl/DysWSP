# Final baseline and reproducibility comparison

The original, unchanged, targeted and random arms load the frozen original checkpoint independently and use the same prompts, ordering and scoring. Trial 5 and its historical random counterpart use the same projection [2,048 × 8,192]. The random realized L2 differs by 0.008814% relative to the accepted edit and its native tensor hash is distinct. Trial 5's exact program and stored delta produce the same recorded edited bytes; the random reconstruction was accepted only after an exact historical hash match.

The family clusters, case denominators, raw answers, repeated output comparison, paired results and uncertainty are recorded in the machine-readable results. Independent-trial statistics are omitted where assumptions or discordant counts do not support them.

## Observed primary comparison

| Arm | Correct / classified / total | Classified failure rate | Primary raw texts equal to original |
| --- | ---: | ---: | ---: |
| Original | 6 / 17 / 19 | 11/17 | 19/19 |
| Unchanged | 6 / 17 / 19 | 11/17 | 19/19 |
| Frozen trial 5 | 10 / 18 / 19 | 8/18 | 12/19 |
| Matched random | 6 / 17 / 19 | 11/17 | 19/19 |

Original and random had exactly the same primary responses, so the targeted-versus-random behavioral comparison has the same paired counts as the original-versus-targeted comparison. Random matches this one realized direction and norm. This control measures behavior at the observed setting and does not characterize a distribution of possible random edits.

Across the 17 complete primary pairs, the targeted arm reduced the paired classified failure rate by **17.65 percentage points**. The exploratory 500-draw family-cluster 95% bootstrap interval was **−38.46 to 0.00 percentage points**, using 14 observed families. There were three discordant classified pairs. Related cases and the small number of discordant pairs rule out a useful independent-trial McNemar test here. The result supports a scoped descriptive effect. Inferential statistics for single-family strata remain undefined.

All four loads restored the same original projection bytes, and the disk checkpoint SHA-256 was unchanged. The matched random arm and unchanged arm reproduced all 25 original strings, including the six audit prompts. [Exact arm and paired records](FINAL_HELDOUT_RESULTS.json) · [Restoration figure](docs/phase5e/restoration.svg)
