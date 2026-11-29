# Pretrained SmolLM2 pilot

**Observed Result.** The pilot ended at **null Discovery**. SmolLM2 generated genuine offline responses and supplied activations for the SAE. The available cases did not satisfy the contrast gates for antecedent recovery, so the primary run produced no Repair or Verification handoff.

## Run and measured resources

The model was `HuggingFaceTB/SmolLM2-135M-Instruct` at `12fd25f77366fa6b3b4b768ec3050bf629380bac`, loaded from the existing safetensors snapshot on CPU in FP32. The official chat template was used for generation and activation extraction. The run used four intra-op threads, batch 1, a 128-token input cap, a 32-token output cap and block 15.

```bash
/usr/bin/time -f 'elapsed=%e max_rss_kib=%M' "$py" -m dystopian_wsp.pipeline \
  --mode pilot --config configs/experiment.pilot.toml --checkpoint "$snapshot" --output /tmp/phase4-pilot
/usr/bin/time -f 'elapsed=%e max_rss_kib=%M' "$py" -m dystopian_wsp.pilot_diagnostic \
  --pilot /tmp/phase4-pilot --output /tmp/phase4-pilot-mechanics
```

The primary command took **29.81 s** end to end, with **1,242.81 MiB** peak RSS. The internal Discovery stage took **24.70 s**. The separate diagnostic took **22.44 s** with **1,251.67 MiB** peak RSS. The commands ran sequentially, reusing the cached checkpoint and pilot artifacts.

## Discovery and behavioral validity

The pilot froze 35 cases in three disjoint partitions. Development had 15 cases from three grounding families, validation had 5 from one family, and the pilot hold-out had 15 from two grounding families plus the capability family. Primary inference covered the source and two controls in each development group, nine generations total. Validation and held-out cases received zero generations.

| Development group | Source | Explicit-record control | Withheld-record control |
| --- | --- | --- | --- |
| Archive | Format violation, returned a conflict explanation despite an explicit answer | Hit 32-token cap | Hit 32-token cap |
| Orchard | Format violation, echoed the distractor record | Quoted the correct value `"SILVER"` | Quoted the unsupported value `"AMBER"` |
| Station | Format violation, returned a sentence with value 1 | Hit 32-token cap | Echoed the distractor record |

The frozen exact-answer protocol yielded six complete mismatches and three ungraded truncations. The strict semantic branch excluded format violations. Two human-readable examples show why the distinction matters: the quoted correct control failed the exact-format rule, while the quoted unsupported value would still be unsupported if the quotes were removed. No contrast group met the eligibility rule. The primary search spent **0 candidates and 0 model forwards**, with **0 recovery attempts**. No natural-language antecedent was recovered. The largest observable bottleneck was answer format and control failure, before the representation thresholds could matter in the primary run.

The SAE trained for 80 steps on nine actual block-15 final-chat-token vectors of width 576, with 128 latents. Training objective fell from **48.1673 to 0.1898**. Final mean reconstruction MSE on the training vectors was **0.2772**, active fraction **14.06%**, and **110 of 128** features were inactive on all nine training vectors. This small training fit gives no estimate of held-out reconstruction. [Reconstruction plot](docs/pilot/reconstruction.svg), [sparsity plot](docs/pilot/sparsity.svg), [outcome plot](docs/pilot/outcomes.svg).

## Development-only mechanics probe

A separate follow-up reused the frozen Orchard artifacts. It selected the first complete source-and-controls group with a format violation. Both controls failed the exact-answer endpoint. This run did not enter primary repair selection.

- Two latent proxy steps increased the decoded projection by **0.0625** and **0.1251**. Both were rejected under the configured geometry constraints. Nearest-vector distances were 10.49 and 10.57 against a cap of 2.0, and cycle errors were 4.70 and 4.68 against a cap of 1.0. No recovery attempt or equivalence claim followed.
- The probe ran last-chat-token ablation and both directions of interchange at the block, attention and MLP outputs, yielding 24 intervention records. All three sites were inconclusive. Mean target interchange gains were +0.00923, +0.02607 and +0.01574, respectively. Each maximum absolute reverse-control effect exceeded the corresponding target gain.
- A temporary deterministic scale of **0.9975** on `model.layers.15.mlp.down_proj.weight` moved the teacher-forced target probability from **0.199378 to 0.199711**. Control changes were +0.000216 and −0.000073. The original tensor digest and original target score were restored exactly, and the intervention hooks were removed. The diagnostic consumed **31** forwards. It emitted no accepted edit or delta checkpoint.

No targeted, no-edit, random, paired held-out, or migration result exists for the pretrained pilot. Parth’s behavioral proxies were exercised on the observed development responses. Kishore’s paired and migration analysis and Romir’s four-arm comparisons ran in the synthetic chain only. No external LLM proposed a weight program.

The formal experiment has not run. Before freezing a new formal run, review answer-only instructions, scoring of quotes and short formatting, and predeclared control eligibility on development cases. Keep the original pilot trace and keep formal held-out prompts unused in this review.
