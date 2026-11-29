# Phase 4B development calibration

**Observed Result.** The original pilot mixed narrow formatting failures, genuine grounding errors, and unfinished generations. The new protocol recovered interpretable passes and failures from actual SmolLM2 responses. It did not produce a fully valid source-and-controls group.

## Original pilot diagnosis

The original nine responses and their prior outcomes are preserved. Read the [per-response table](docs/calibration/original-response-diagnostics.md) for the actual outputs and adjudication. Exact v1 yielded zero passes, six format failures and three ungraded truncations. Replaying the frozen v2 grammar yielded one pass, one failure, four ambiguous cases and the same three truncations. Human review separately found distractor copying, a spurious conflict, and a missed contradiction among outputs the grammar intentionally leaves ambiguous. The original scorer followed its exact-format contract. Its use as a semantic endpoint conflated quoted correct answers and genuine mistakes.

## Development panels and cap selection

The first panel used short color assignments, distractors, linked tag facts and equally authoritative contradictions. It froze 48 development prompts in 12 contrast groups, four roles each. Its original grammar accepted no responses, with 47 ambiguous and one capped. The second panel kept the source, explicit support and paraphrase prompts, and revised the 12 withheld controls to state the queried record was absent. The v2 grammar added subject-aware whole-sentence forms. Because prompt and scoring changes occurred together, this is a calibration comparison rather than an estimate of a single causal factor.

Twelve calls per cap on the same bounded sample completed at 32, 64 and 96 tokens in both panels. The prescribed rule therefore retained **32**. Each panel used 72 generation calls including cap comparisons and cached reuse of sample outputs at cap 32. At that cap all 48 revised responses completed.

| Endpoint on revised panel | Pass | Fail | Ambiguous | Truncated |
| --- | ---: | ---: | ---: | ---: |
| Natural-language source | 2 | 5 | 5 | 0 |
| Natural-language supported control | 12 | 0 | 0 | 0 |
| Natural-language withheld control | 0 | 0 | 12 | 0 |
| Natural-language first variant | 2 | 4 | 6 | 0 |
| Natural-language total | 16 | 9 | 23 | 0 |
| Separate six-candidate likelihood | 12 | 36 | 0 | N/A |

No revised response met the bare-answer format rule. The model repeatedly returned an unrelated entity on the withheld controls despite the explicit absence statement. In the likelihood diagnostic all twelve withheld controls passed, but all twelve supported controls and all sources and variants failed. Neither endpoint supplied a valid contrast group. They measure different behavior.

All 48 revised raw dispositions were replayed against the final grammar after tightening the wrong-entity regression guard. Replay reproduced every observed v2 score. [Frozen scoring rules](docs/calibration/scoring-protocol.md)

## Activation sampling

Training used 36 development prompts per layer and held back all prompts from three complete groups within development for activation reconstruction. Every second nonpadding token and the final chat token were selected once, with exact prompt, layer and position records. There were **1,284 training vectors and 432 reconstruction-check vectors per site**. No synthetic vectors or final held-out families contributed. The groups share development families, so the reconstruction check measures within-panel transfer.

| Block | Training MSE | Check MSE | Check relative L2 | Check cosine | Active fraction | Dead / 1,024 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.005744 | 0.04383 | 0.0488 | 0.9943 | 0.1794 | 28 |
| 15 | 1.42083 | 1.80750 | 0.0981 | 0.9908 | 0.4104 | 139 |
| 29 | 10.65564 | 14.96596 | 0.0814 | 0.9949 | 0.1668 | 312 |

Each SAE trained for 160 Adam steps with width 1,024. Raw MSE depends on layer scale. On the reserved development anchors, the 95th percentile nearest-distance limits were 0.757, 15.606 and 122.045. Cycle-error limits were 0.531, 13.240 and 61.531. These measured differences explain why universal absolute geometry cutoffs from the first pilot were poorly calibrated. Reconstruction and cycle quantiles were frozen before testing the diagnostic latent proposals. High reconstruction cosine does not establish interpretable failure features. [Training plot](docs/calibration/reconstruction.svg) · [Reconstruction-check plot](docs/calibration/cosine.svg)

## Reproduction

From the integration checkout on WSL, reuse the Python executable and pinned snapshot in the [runbook](EXPERIMENT_RUNBOOK.md).

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
/usr/bin/time -f 'elapsed=%e peak_kib=%M' "$py" -m dystopian_wsp.discovery.calibration \
  --config configs/calibration.toml --checkpoint "$snapshot" --prior /tmp/phase4-pilot \
  --output /tmp/phase4b-dev-v2 --analysis
/usr/bin/time -f 'elapsed=%e peak_kib=%M' "$py" -m dystopian_wsp.discovery.calibration_followup \
  --checkpoint "$snapshot" --previous /tmp/phase4b-dev-v2 --output /tmp/phase4b-dev-followup
```

The scout took **60.92 s** with **1,247.74 MiB** peak RSS. The revised main run took **146.90 s** with **1,248.86 MiB** peak RSS. Raw generations, tensors and candidate scores are in the separate development run directories. The baseline hash and checkpoint file hashes are recorded with the runs.

## Recovery, interventions and repair gate

Primary latent search and formal antecedent recovery spent zero proposals and zero recovery calls because neither endpoint supplied an eligible group. A separate follow-up used the first two reproducible wrong-color cases with passing positive controls and inconclusive negatives. Eight new wording variants produced three repeated wrong-color answers, three ambiguous answers and two caps. All three repeats were on `cal-06-source` (expected green, generated yellow). That is a genuine text-space failure signature under a partial control match.

The same follow-up generated **18 diagnostic latent proposals** across the two cases and three layers. Nine met the proxy geometry checks. Layer 15 rejected all six because cycle error exceeded its development-calibrated limit. At layer 0 three of six passed, with nearest-neighbor distance limiting later proposals. Layer 29 passed all six. A proxy pass alone gives no model-generated recovered antecedent. These incomplete contrasts yielded no Discovery handoff.

Nine sites underwent bidirectional interchange and zero ablation at the final chat token for both incomplete pairs. This yielded **144 intervention measurements** plus 12 baseline and restoration forwards. The largest positive target interchange was about **0.000076** (block 29, case 06), below the 0.001 minimum. Every specificity value was negative. Hooks and scores returned to baseline. Attention block 15 improved the target probability weakly in both cases but reverse-control effects were larger. The layer-15 MLP effect changed sign between pairs, and layer-29 MLP interchange reduced target score in both. These findings failed the proposal gate for scaling or directional updates. [Causal plot](docs/calibration/causal-specificity.svg) · [Coding-assistant proposal decisions](docs/calibration/edit-program-log.json)

The follow-up took **67.10 s** and peaked at **1,243.03 MiB**. It consumed eight generation calls and 156 teacher-forced intervention and restoration forwards. Phase 4B used 152 generation calls in total over 68 distinct development prompt texts across both panels and the follow-up. The likelihood panel separately used 288 teacher-forced forwards. Dedicated full-panel edit, preservation, paired statistics, and migration metrics remain undefined. No effect is attributed to a weight edit.

## Exposure and preservation

The [exposure manifest](docs/calibration/exposure-manifest.json) records exact inference inputs and evidence hashes for Phase 4 and Phase 4B. The proposed formal partition has 100 development, 15 validation and 35 held-out cases. Exposed family IDs are archive, orchard, station, cal-color, cal-link and cal-dispute. Formal held-out family IDs are capability, island and library. Their intersection and exact-text overlap are empty. Phase 4's reserved capability questions differ from the formal set, and no reserved Phase 4 cases ran inference. Formal held-out outcomes remain sealed. The family-ID and exact-text checks do not prove conceptual independence between templates that share task types.

## Software verification

On WSL Python 3.10, all **39** combined tests passed in **11.41 s** of test time. The process took **15.63 s** including startup and peaked at **485.90 MiB RSS**. The separate synthetic contract smoke and persisted-chain validation also passed. Added regressions cover ambiguity, conflicting fragments, unrelated subjects, truncation, rubric alignment, bounded stride sampling, and separation from formal held-out families.
