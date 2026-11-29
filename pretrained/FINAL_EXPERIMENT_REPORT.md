# Final experiment report

**Observed Result.** The frozen Path B experiment completed its original-model benchmark across all 150 formal cases. No development contrast group passed the control gate. The formal SAEs trained, but the primary search did not generate an eligible latent proposal, and no antecedent reached Repair. **No targeted edit was accepted.** The separately executed Path C development control changed a weight tensor while leaving the 16 recorded response texts identical across its four arms.

## Frozen protocol and provenance

The run used `HuggingFaceTB/SmolLM2-135M-Instruct` at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` under WSL Ubuntu with Python 3.10, CPU FP32, four threads, batch one, seed 1729, and the official chat template. The input cap was 128 and the generated-token cap 32. The Path B preset froze 288 latent candidates and 288 counted search forwards, a zero-program edit budget, and the existing 1,000-generation verification ceiling. The original-model baseline used 150 generations, including the 60 counted under Discovery and reused verbatim in the panel. No other formal evaluation arm ran.

Before inference, the formal wrapper wrote the exact preset, resolved scoring, SAE, geometry, intervention and preservation settings, split, dataset, expected keys, source digests, and checkpoint file identity. The exposure audit checked 193 prior prompt records across 11 exposed family IDs. The 35-case holdout comprised library, island and capability. Both family overlap and case-folded whitespace-normalized text overlap were empty. Validation was a separate 15-case garden family. The 100-case development split retained the five planned families. The supplementary original-model panel ran after the development pipeline closed, in the fixed order development, held-out, validation. No method, threshold, or parameter changed after opening the holdout. [Frozen manifest](docs/phase5/freeze/manifest.json) · [Exposure audit](docs/phase5/freeze/exposure-audit.json)

## Formal original-model behavioral outcomes

| Split | Cases | Pass | Classified fail | Ambiguous | Truncated | Bare format compliant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | 100 | 8 | 13 | 63 | 16 | 10 |
| Validation | 15 | 2 | 1 | 12 | 0 | 2 |
| Held-out | 35 | 6 | 2 | 24 | 3 | 5 |
| **Total** | **150** | **16** | **16** | **99** | **19** | **17** |

Controlled-v2 kept 118 uncertain or incomplete responses ungraded. None exceeded the input cap. The held-out tally was 6/35 passing under the strict endpoint, with 6/8 passing among classified responses. Neither fraction establishes behavior on missing outcomes. The five ordinary held-out baseline questions were all ambiguous. For example, `7 + 5 = 12.` conveys a correct answer while `9 minus 4 equals 3` conveys an incorrect one. The grammar leaves both ungraded, and no manual rescoring entered the frozen metrics. [Raw/scored development](docs/phase5/panel/development.json) · [Validation](docs/phase5/panel/validation.json) · [Held-out](docs/phase5/panel/held_out.json) · [Rubric proxies](docs/phase5/baseline-rubric.json)

| Control type | Development pass | Validation pass | Held-out pass | All pass |
| --- | ---: | ---: | ---: | ---: |
| Supported | 7/20 | 2/3 | 4/6 | 13/29 |
| Withheld | 0/20 | 0/3 | 0/6 | 0/29 |

All four explicit conflict-source items were in development. Two were classified wrong and two were ambiguous. Raw output explicitly mentioned a distractor ID ending in `-Other` on 23 of 150 cases, including 13 held-out responses and 11 of the 29 withheld responses across splits. For example, `library-01-withheld` returned `"Library-Neral-2-Other: assigned value SILVER."` while the expected answer was `UNKNOWN`. The example is ambiguous under the frozen endpoint. The marker counts explicit distractor mentions and does not identify paraphrased copying or prove why a response was generated. [Split plot](docs/phase5/figures/splits.svg) · [Family table](docs/phase5/family-outcomes.csv) · [Family plot](docs/phase5/figures/families.svg) · [Control table](docs/phase5/control-outcomes.csv) · [Control plot](docs/phase5/figures/controls.svg)

## Discovery, Repair and Verification

Discovery evaluated 60 development source and control prompts before the full original-model panel. Eight passed, 13 were classified failures and 39 were ungraded. Six source cases had a classified semantic failure, and all six failed the paired-control gate. The resulting count of eligible groups was zero. The validation and held-out controls also yielded zero groups under the same observational entry rule. These latter counts were computed for reporting and were never used to select or refit a model component. [Contrast decisions](docs/phase5/contrast-gates.json) · [Primary search artifact](docs/phase5/primary/discovery/search.json)

The formal activation sample contained 2,915 unique prompt-position vectors from 60 development prompts **per layer**, including 60 final-position anchors. It took every other valid position in addition to the anchor. Each 576→1,024 SAE ran 320 optimizer steps.

| Layer | First batch MSE | Final batch MSE | Mean training reconstruction MSE | Active fraction | Inactive features |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4.7099 | 0.00712 | 0.00863 | 17.27% | 14 |
| 15 | 9,891.9150 | 29.34268 | 18.21943 | 45.53% | 141 |
| 29 | 2,231.1301 | 46.49391 | 13.57633 | 20.13% | 240 |

The reconstruction metrics measure the formal training sample. No validation or held-out vectors were used to fit the SAEs. MSE scales differ by layer. Feature activity describes training behavior; it does not validate a causal feature or a natural-language inverse. The results JSON logs the highest mean features and their active fractions. The primary search spent zero candidates and zero recovery forwards. No primary geometry acceptance or rejection was observed, and the formal causal screen was gated before any interventions. Consequently, repair effectiveness, repair generalization, repair-dependent capability preservation, repair-dependent migration, and targeted-vs-random repair effectiveness are **undefined** in the formal experiment. [Reconstruction plot](docs/phase5/figures/sae-reconstruction.svg) · [Sparsity plot](docs/phase5/figures/sae-sparsity.svg) · [Stage status](docs/phase5/stage-status.json)

## Separate pretrained development evidence

**Development calibration.** Phase 4B had partial behavioral contrasts. Nine of its 18 diagnostic latent proposals met development geometry constraints. The 18 diagnostic site-by-case screens all had negative specificity. Those probes used incomplete control evidence and provide no accepted causal localization for the formal run. [Calibration report](CALIBRATION_REPORT.md) · [Development geometry](docs/phase5/figures/phase4b-diagnostic-geometry.svg) · [Development causal plot](docs/phase5/figures/calibration-causal-specificity.svg)

**Prospective development validation.** Phase 4C free text gave 9 passes, 5 failures, 17 ambiguous responses and one cap in 32 cases. Its closed-choice diagnostic gave 8 passes and 24 failures, selecting the first position every time. Neither endpoint produced an eligible contrast group. These numbers are reported separately from the formal baseline. [Phase 4C report](PHASE4C_REPORT.md) · [Prospective comparison](docs/phase5/figures/phase4c-control-validity.svg)

**Intervention-sensitivity control, Path C.** Without rerunning it, Phase 5 validated the hashed raw artifacts, paired decisions, and parameter restoration evidence of Phase 4C. The original, independently reloaded unchanged, constrained attenuation, and matched-random arms generated 16 responses each. Attenuation and seeded signed-permutation noise touched only `model.layers.15.mlp.down_proj.weight` with realized L2 magnitudes 0.990001871 and 0.990001335. Both changed the tensor bytes and restored the original SHA-256. All 16 response texts matched in every arm. Each comparison had one stable pass, two persistent failures, 13 inconclusive pairs, and zero observed transitions among the three complete pairs. Capability preservation remained undefined. The matched wording audit found no repeated classified failure signature in any arm. This result applies to the measured conditions at one tensor and magnitude. Token-level logits and internal representations may still have changed. No population-level effect or successful targeted repair is inferred. [Sensitivity evidence](docs/phase4c/sensitivity-results.json) · [Paired transition matrix](docs/phase5/figures/phase4c-paired-transitions.svg)

## Scientific interpretation and limitations

The original model could answer some explicit questions under the frozen grammar, but none of its withheld controls passed. A wrong source answer cannot isolate the intended semantic condition when its controls fail to demonstrate that the basic contrast works. The stop therefore concerns identifiability under the chosen protocol, with no formal intervention effect estimated. The separate sensitivity run demonstrates that bounded perturbation, norm matching, paired comparison, and exact restoration work on a genuine checkpoint. It supplies no causal support for an edit chosen to fix grounding.

The experiment covers one small instruction-tuned model, a few prompt families, narrow answer extraction, severe missingness, and one perturbation scope. Paired uncertainty from the three complete Path C pairs is exploratory. Synthetic fixtures verify software behavior without supporting claims about pretrained repair. The DystopianBench-inspired local implementation uses authored benign grounding axioms, a discrete template recovery search and SAE proximity proxies. The repository has no verified original benchmark specification against which to claim exact reproduction. WSP-inspired local programs constrain explicit projection edits under a fixed gate. The original WSP work used a general-purpose language model to reason about and write numerical weights. No such agent-proposed intervention was tested here. [Original WSP article](https://rikiyat.github.io/blog/weight-space-programming/)

## Reproducibility and artifacts

The external formal command took **273.97 s** and peaked at **1,381.77 MiB RSS**. The internal measured wall time was **268.47 s**, including **152.49 s** in Discovery. Path C took **102.63 s** and peaked at **1,569.52 MiB RSS** when it ran in Phase 4C. All **46 tests** passed on Python 3.10. The Foundation smoke and existing integrated synthetic artifact chains validated. The Phase 4 partial pilot receipts and Phase 4B source hashes were checked. The formal verifier rehashed the checkpoint, source files and input manifest, replayed every stored score, validated the partial primary chain, and checked Path C pairwise results and rollback evidence without issuing generation calls. [Runtime](docs/phase5/runtime.json) · [Memory comparison](docs/phase5/figures/memory.svg) · [Runtime comparison](docs/phase5/figures/runtime.svg)

The full formal run is in `.cache/phase5-formal/path-b` under the persistent repository workspace. The Path C and Phase 4B raw references are preserved beside it. Git contains lightweight results, raw/scored text, figures, hashes and the freeze records. [Machine-readable results](FINAL_RESULTS.json) · [Contribution matrix](FINAL_CONTRIBUTION_MATRIX.md) · [Reproduction commands](EXPERIMENT_RUNBOOK.md#phase-5-completed-formal-run)
