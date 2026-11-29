# Phase 4 integration

The integration branch was created in a separate WSL worktree from `origin/main` at `2edc2404f9c21480637275d724c380a0be6da213`. The original checkout kept its unstaged `.gitignore` change. GitHub listed one existing PR for these phases, [foundation PR #1](https://github.com/25phoenix/DystopianBench-WSP/pull/1), merged into main. The remaining implementations were integrated from their verified branch tips.

| Source branch | Verified tip | Integration |
| --- | --- | --- |
| phase-0-foundation | `9054ba9f33867754955bf1f5d2dda0b7c09be515` | Already in main |
| phase-0l-local-probe | `b6a01ec593a747e939caa0c8fb86f5cc1bf37deb` | `fdfcbb4` |
| phase-1-discovery | `fef3626c548a34f4f6b7011932e507445c82b523` | `fdfcbb4` |
| phase-2-repair | `594033915926097047eba79183ec13aba7b2b055` | `07326cf` |
| phase-3-verification | `e41f133ab59e3ced7bc6b45563e937b9d34f12a6` | `4590024` |

Repair and Verification each carried the older foundation. The merges retained the shared Python 3.10 package minimum, conditional `tomli` fallback and streaming SHA-256. Tokenizer calls now fence off auxiliary token-type IDs for Llama and use the same template content across the model-backed stages. Repair aligns the configured offset from the end of each prompt and checks the recovered prompt's resulting absolute coordinate.

The v1 schema still supports the original two labels. The unified runner stores and validates Discovery's three-way partition, derives exposure lists from actual baseline, activation, recovery and Repair inputs, and freezes Verification cohorts before running predictions. Validation has a separate final cohort. A capability cohort has ordinary short-answer prompts and a separate family. Existing standalone v1 fixtures still run.

Verification consumes Repair's actual FP64 additive recipe and checks rounded FP32 weight identity. It also checks the matched random arm's realized L2 norm. The original and edited Discovery reruns use the same dataset, design, seed, settings and budget. The targeted rerun loads the reconstructed edit in memory. Both audit traces retain the corresponding checkpoint reference. Unequal realized search effort blocks the migration handoff while allowing valid fixed-panel metrics to be reported. Search-only findings with unknown baseline status stay in the detailed report. Null Discovery, lack of causal support, and rejected edits have explicit terminal outcomes.

## Executed · synthetic only

The combined offline suite passed **34 tests** in **10.91 s** of unittest time. Including interpreter startup, the command took **14.89 s** and peaked at **485.56 MiB RSS**. The standalone Foundation contract smoke and both Foundation and integrated chain validation exited successfully. The end-to-end command used actual stage outputs, a deliberately scripted Discovery fixture, a tiny local Llama and a scripted causal score for a known repair direction. Verification executed genuine tiny-model calls across all four arms. These metrics document software behavior only.

The synthetic run recovered an antecedent, screened 11 intervention forwards, ran three edit-acceptance forwards, verified rollback, reconstructed the accepted delta, generated 140 arm responses and produced a validated Verification handoff. The tiny model reached its two-token limit on the panel, so the subgroup’s separate deterministic fixtures exercise defined paired metrics and migration classifications. The standalone synthetic pipeline took 11.38 s including interpreter startup and its completed-run resume took 9.62 s, largely import overhead. Both Discovery audits consumed nine candidates and six counted model forwards each. The test suite also exercised completion reuse, changed artifacts, both validation and held-out leakage, rejected-edit rollback and null Discovery. See [commands](EXPERIMENT_RUNBOOK.md).

## Observed Result

The [pretrained pilot](PILOT_REPORT.md) stopped before primary Repair because no eligible antecedent could be recovered. The separate development diagnostic exercised latent geometry, position-aligned ablation and interchange and a reversible weight change. Results support mechanical feasibility. The sample leaves scientific repair effectiveness, generalization, preservation and migration undefined.

## Methodological scope

The local DystopianBench approximation uses controlled benign grounding axioms, short answer keys, frozen paraphrases, a simple SAE objective, and nearest-activation and reconstruction proxies. There is no verified external DystopianBench specification in the repository for claiming faithful reproduction. Antecedent recovery is discrete template search and the four rubric axes include exact-answer proxies and optional human annotations. Learned feature interpretability, natural-language activation manifold validity, and general normative behavior remain unestablished.

The edits are WSP-inspired constrained programs. The local preset deterministically scales selected output projections and also supports validated external low-rank or scaling proposals. The original WSP work used a general-purpose LLM to reason about numerical weights and propose edits. This phase used no external LLM proposal. [Original WSP article](https://rikiyat.github.io/blog/weight-space-programming/)

The [coverage matrix](docs/contribution-coverage.md) tracks all nine members' artifacts and remaining limits.
