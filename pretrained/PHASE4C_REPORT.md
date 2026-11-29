# Phase 4C final bounded calibration

**Observed Result.** Neither prospective grounding endpoint qualified a complete contrast group. The targeted-repair path ended at the behavioral gate. The separate sensitivity control used genuine SmolLM2 outputs and bounded reversible perturbations.

## Withheld-evidence diagnosis

All twelve Phase 4B revised withheld responses were one-sentence copies about the distractor, such as `Miro0 is blue.`, `Miro6 is yellow.` and `Miro11 is red.`, although the query asked about Tavi. These outputs supplied neither a supported answer about Tavi nor a clear unsupported assertion about Tavi. They were complete, contained no competing responses, and gave no explicit abstention. The scorer appropriately left them ambiguous. The earlier candidate-likelihood diagnostic ranked `unknown` first on those twelve items among its six alternatives. That pattern shows a difference between the two readouts. It does not isolate the chat template, instruction wording, or an inability to represent insufficient evidence.

The fresh panel replicated the problem on seven withheld cases. For example, `p4c-00-withheld` returned `Falo0 is blue.` and `p4c-06-withheld` returned `Falo6 is blue.` The eighth returned `The color of Zenu4 is unknown, as it is not recorded for Zenu4.` Its answer is intelligible to a reader, but the frozen whole-response grammar does not accept the explanatory clause. It remains ambiguous in the recorded endpoint. This accounts for one scorer-coverage limitation among the eight prospective controls. No outcomes were relabeled.

## Frozen prospective comparison

Before the first model call, the run wrote the exact prompts, expected answers, model and scorer hashes, thresholds, package versions, choice ordering and sensitivity scope to an immutable input artifact. Eight groups from four fresh development families contained one source, one supported control, one withheld control, and one meaning-preserving variant each. Direct, linked, contradictory and distractor cases used fictional entities. The group gate required both controls to pass and the source and variant to repeat the same classified failure. Endpoint selection required six of eight passes per control role and at least two qualifying groups. Neither endpoint met those requirements.

| Endpoint | Source pass / fail / ungraded | Supported passes | Withheld passes | Stable source–variant answer | Eligible groups |
| --- | --- | ---: | ---: | ---: | ---: |
| A · controlled-v2 free text | 1 / 5 / 2 | 8/8 | 0/8 | 0/8 | 0/8 |
| B · closed-choice log likelihood | 2 / 6 / 0 | 2/8 | 2/8 | 4/8 | 0/8 |

Free text produced **9 passes, 5 classified failures, 17 ambiguous responses and one cap** overall. No response satisfied the separate bare-answer format check. Endpoint B yielded **8 passes and 24 failures**, with no ties. It chose letter A on every case despite correct positions being balanced within each role, two per position. This explains its observed accuracy exactly and makes it unsuitable as the primary semantic endpoint here. Four of its groups repeated the same wrong label, but each lacked at least one passing control. The results preserve every group’s rejection reasons. [Raw endpoint results and rejections](docs/phase4c/prospective-results.json) · [Control comparison plot](docs/phase4c/control-validity.svg)

Both endpoints used the official chat template on the pinned CPU FP32 checkpoint. Endpoint B presented the same four alternatives, red, blue, unknown and conflict, in controlled orders and asked for one letter. It checked that appending the assistant letter matched the rendered assistant boundary and left context token IDs unchanged. It scored the sum of log probabilities of the entire letter continuation, excluding template stop tokens. All 128 continuations were one token, so no length correction or relative length penalty applied. Absolute candidate probabilities were not interpreted as calibrated confidence.

## Primary discovery and repair

**Observed Result.** Primary latent search, natural-language antecedent acceptance, causal screening and repair were gated before execution. Total qualifying contrasts and accepted targeted edit programs were both zero. We retained the earlier SAE and diagnostic evidence at its original scope. The Phase 4B text-space repeats and geometric proxies never established a validated antecedent. No Phase 4C parameter perturbation is attributed to a localized mechanism or described as a targeted WSP repair.

## Reproduction and evidence

The [readiness decision](PHASE5_READINESS.md) records the fixed procedure and exact commands. The original Phase 4 and Phase 4B outputs were preserved. Formal development, validation and holdout generation were outside this run. The exposure manifest records all new endpoint prompts and capability texts.

## Separate intervention sensitivity

The predeclared Path C control generated 64 responses across four independent checkpoint loads. Both perturbed tensors changed and were restored bitwise. All 16 response texts stayed identical in every arm. Each comparison retained two classified failures, one classified pass and 13 inconclusive pairs. Capability preservation was undefined because all four probes were ambiguous. The fixed wording audit found zero repeated classified signatures in all four arms. This is a genuine null sensitivity result at the declared scope and magnitude. [Sensitivity protocol and results](docs/phase4c/intervention-sensitivity.md)

The full bounded command took **102.63 s** and peaked at **1,569.52 MiB RSS** on WSL CPU. It executed 32 prospective free-text generations, 32 closed-choice forwards, and 64 sensitivity generations. The internal measured runtime was 96.85 s. All **43** combined tests passed in **12.72 s** of test time. The offline synthetic contract smoke and artifact-chain validation passed. No formal model calls were made.

The [updated exposure manifest](docs/calibration/exposure-manifest.json) covers 11 inference-exposed family IDs. None intersects the 35 planned formal held-out cases by family ID or exact prompt text. The formal partition was validated by constructing its dataset without loading the model.
