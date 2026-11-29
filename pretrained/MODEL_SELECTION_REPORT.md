# Phase 5B model selection

## Recovered study and decision rule

The previous SmolLM2 formal result is preserved at `882f0b1`. The interrupted Phase 5B session left the 56-case development freeze, a complete reference benchmark, and 880,803,840 resumable bytes of the first stronger checkpoint. The registered temporary worktree directory and virtual environment had disappeared. The [recovery log](PHASE5B_PROGRESS.md) records the recreated worktree, durable environment, checkpoints, and validations.

The recovered panel covers 12 matched groups in six grounding families plus eight capability controls. The free-text and closed-choice variants were fixed before comparing candidate responses. Batch size one, four CPU threads, 256 input tokens, and 64 output tokens were fixed. The free-text gate requires at least 80% classifiable responses, nine of 12 passing controls **in each role**, and at least three eligible groups. Eligibility still requires two individually passing controls and the same classified wrong answer on the source and its variant. The candidate also needs working internals and at most 5,600 MiB peak RSS. Closed choice is diagnostic. [Frozen panel and rule](docs/model-selection/frozen-selection.json)

## Completed comparisons

| Checkpoint and CPU format | Free pass / fail / ambiguous / cap | Supported / withheld | Eligible free-text groups | Closed-choice passes / eligible groups | Free-text tokens/s | Peak RSS MiB |
| --- | --- | --- | ---: | --- | ---: | ---: |
| SmolLM2-135M reference, FP32 | 14 / 12 / 30 / 0 | 12/12 · 0/12 | 0 | 14/56 · 0 | 12.932 | 1,248.62 |
| Qwen 2.5 1.5B, native BF16 | 29 / 26 / 1 / 0 | 6/12 · 12/12 | 4 | 30/56 · 1 | 0.256 | 3,476.79 |
| Qwen3 1.7B, native BF16 | 17 / 3 / 15 / 21 | 4/12 · 1/12 | 0 | 22/56 · 1 | 2.611 | 3,852.18 |
| SmolLM2-1.7B, native BF16 | 30 / 24 / 2 / 0 | 9/12 · 12/12 | 5 | 26/56 · 4 | 0.897 | 3,818.94 |

The reference chose B 50 times, A five times and D once. The first stronger candidate chose A/B/C/D 2/21/16/17 times and all 224 scored letter continuations were one token. Closed-choice readouts remain separate from free-text recovery. Qwen 1.5B classified 55/56 cases and passed the withholding gate. Its explicit-record controls passed only half the time. Four groups nevertheless individually qualified: links (02, expected green), recency (04, expected red), conflict (06, expected conflict) and source authority (10, expected green). Both source and variant returned `unknown` in those four groups. These are genuine repeated failures with passing controls within each group; they do not establish broad supported-control validity.

The Qwen 1.5B command took **1,217.82 s** end to end, including host-mounted artifact hashing and startup. Generation throughput is generated token count divided by measured generation time including prefill. It excludes the separate likelihood forwards. Swap remained unchanged. The short reference precision probe obtained FP32/BF16/FP16 rates of **12.04 / 8.06 / 6.17 tokens/s**, with respective peak RSS **1,240.15 / 740.82 / 987.64 MiB**. These calls were on the real 135M checkpoint, so they establish device/operator support rather than stronger-model speed. Qwen BF16 is the measured stronger-model precision. A Qwen FP32 or FP16 full run was not measured.

Qwen3 used official non-thinking mode. Its overall free-text coverage was 20/56 and its wording variants had the same classified answer in 2/12 groups. The closed-choice arm chose A/B/C/D 45/5/6/0 times with all 224 alternatives one token. The full process took **1,145.53 s** with unchanged swap, including **709.44 s** for the 56 generation calls (median 10.35 s). The Qwen3 snapshot was staged on the Linux filesystem. Different output lengths and storage paths affect cross-model throughput comparisons.

SmolLM2-1.7B met each frozen behavioral target with 54/56 classifiable responses and passing controls in 75% of supported and 100% of withholding cases. Five free-text groups qualified. Links (03), conflict (07), distractor (09), and source authority (11) yielded `unknown` on both wrong variants. Recency (05) yielded `green` on both variants where `blue` was correct. The two ambiguous responses were capability cases. Five of eight capability cases passed. The closed-choice arm chose A/B/C/D 3/35/14/4 times and all 224 continuations were one token. Its supported/withheld controls passed 12/12 and 6/12 respectively. Its results were retained separately.

SmolLM2-1.7B's total free-text generation time was **448.16 s**, with median **7.86 s** per prompt. The full dual-endpoint process took **961.46 s**, including startup and hashing, without net swap usage growth (2,019 to 2,020 MiB free). The Linux-staged snapshot was used for both offline runs.

[Machine-readable comparison](MODEL_COMPARISON.json) · [Free text](docs/model-selection/free-outcomes.svg) · [Controls](docs/model-selection/controls.svg) · [Choice positions](docs/model-selection/choice-position.svg) · [Compute comparison](docs/model-selection/resource-comparison.svg)

## Candidate disposition

Qwen 2.5 1.5B passed the actual integration mechanics checks, including exact BF16 delta application and rollback. It missed the frozen overall supported-control target. Qwen3 completed benchmarking and passed the engineering probe, with no eligible free-text contrasts. **Select SmolLM2-1.7B-Instruct in native BF16 for the bounded Phase 5C development pilot.** It was the only candidate to clear both the frozen behavioral and engineering gates. The second engineering probe showed exact BF16 delta replay, rollback, and a distinct, norm-matched random delta. The dense probe edit initially rounded away, so the mechanics check used a bounded rank-one update. This does not establish that any of the five failures can yet be causally localized or repaired. Qwen 2.5 3B is excluded under the current guard: its **5,886 MiB** weight payload alone exceeds the process ceiling. No stronger-model formal holdout has run. [Verified model contracts](SELECTED_MODEL_CONTRACT.md) · [Phase 5C development readiness](PHASE5C_READINESS.md)

The run verified all **448** hashed case receipts and reproduced all **224** saved free-text decisions and **224** likelihood rankings without any extra benchmark inference. The 53-test Python 3.10 suite and both synthetic artifact validators passed. The exposure audit records the previously evaluated 35 holdout cases as exposed and reserves **24** fresh cases in **three** disjoint families with zero model calls. The original experiment and its artifacts were preserved. [Exposure audit](docs/model-selection/exposure-manifest.json) · [Recovery and reproduction commands](PHASE5B_PROGRESS.md)
