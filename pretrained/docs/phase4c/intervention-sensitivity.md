# Path C development intervention sensitivity

**Observed Result.** The declared attenuation and matched random perturbation changed the parameter bytes and left all sixteen observed free-text responses identical. The experiment measured sensitivity at a single tensor and magnitude on a small development panel.

Four independent checkpoint loads generated once per case in each arm. The cases were twelve items from four predeclared groups plus four ordinary capability probes, for 64 generations. The attenuation scaled `model.layers.15.mlp.down_proj.weight` by about **0.9943034**. The matched random direction used a seeded permutation and sign assignment of the realized target delta entries. Both perturbed the same tensor and stayed below absolute L2 1.0 and relative L2 0.01.

| Arm versus original | Realized L2 | Exact text changes | Failure → pass | Pass → failure | Persistent failure | Stable pass | Inconclusive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged reload | 0 | 0 | 0 | 0 | 2 | 1 | 13 |
| Attenuation | 0.990001871 | 0 | 0 | 0 | 2 | 1 | 13 |
| Matched random | 0.990001335 | 0 | 0 | 0 | 2 | 1 | 13 |

The unchanged arm matched the original response and scoring records exactly. Both perturbations restored the original tensor SHA-256 exactly. The checkpoint was loaded read-only. All capability texts also matched exactly, but all four capability outcomes were ambiguous under the frozen grammar, so the capability preservation rate is undefined. For example, the raw output `A spider has 8 legs.` conveys the expected answer to a reader. The grammar leaves that sentence ungraded. The raw observations are available without changing the frozen outcome. The three complete behavioral pairs came from three families. No discordance gives an exact McNemar p-value of 1 and a degenerate exploratory bootstrap interval. The tiny complete subset and thirteen inconclusive pairs make these summaries weak evidence about sensitivity beyond this panel.

The matched fixed text audit used the same four source–variant pairs and eight observations per arm without additional model calls. It found no repeated classified wrong-answer signature in any arm, and no new, lost or changed signature. The fixed panel retained two individual failures in every comparison. There was no verified antecedent or independent latent migration audit. These results describe a reversible perturbation control only.

[Paired results and tensor hashes](sensitivity-results.json) · [Transition plot](paired-transitions.svg)
