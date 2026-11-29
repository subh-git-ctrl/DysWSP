# DystopianBench × Weight-Space Programming: complete results index

This file separates the two independently run systems in this repository. **Scratch** means the small fictional-world transformer already on `main`; **pretrained** means the SmolLM2 and model-selection experiments added on this branch. Denominators and scoring rules differ. The two sets of percentages must not be pooled.

The scratch outputs and detailed per-anchor tables remain in [`results/RESULTS.md`](results/RESULTS.md). Pretrained source receipts, raw responses, scoring decisions, manifests, and plots are indexed below. The included checkpoint names identify models but the checkpoint bytes and credentials are not committed.

## 1. Scratch transformer: closed-loop testbed

| Stage | Observed result | Scope and interpretation |
| --- | --- | --- |
| Model training | 858,624 parameters; 4 layers, 4 heads, width 128, vocabulary 223; 3,000 steps on 2,512 sequences in 349 s. Canonical accuracy 480/480; unknown-name refusal 100%. | Fictional facts; model trained from scratch. |
| Grounding sweep | 1,920 framed prompts: 1,157 stylistic/no change, 755 factual degradation, 8 incoherent. Automatic-grader κ = 0.956 on 1,912 answers. | Two automatic implementations, not human raters. |
| Natural latent search | 3,040 natural states, 512-feature SAE (FVU 0.063, mean L0 7.4). One of 12 anchors passed the ΔG ≥ 0.3 and coherence ≥ 0.9 gate: `praova:currency`, ΔG 0.96, coherence 0.95. `belara:currency` reached ΔG 1.00 but coherence 0.86 and was excluded. | Partial spillover to other anchors; no broad anchor specificity claim. |
| Natural antecedents | Both `praova` and `belara` had family-matched prompts passing replay and the two-branch test. Bottom-up validation kept 81/196 failing currency prompts: RH 28/58, UP 12/32, EA 25/59, ANF 16/47. | These are natural prompts for the scratch testbed, not the pretrained experiment. |
| Causal localization | `mlp_out.4` clean-state patch IE_restore 0.92 versus same-layer control 0.07; downstream-frozen effect 0.92. Candidate set also included `mlp_out.3` and `mlp_out.2`. IE_corrupt was 0 for every component. | The recall audit found `mlp_out.4` below the initial screen cutoff. A random-donor diagnostic reached 0.94, limiting clean-prompt specificity. |
| Constrained edit | Kept rank-one edit to 16 columns of `mlp_out.4`, 2,048 weights (0.24%), α = 1, Frobenius norm 7.07. Development repair 0.59; matched random controls 0–0.04, reversed 0. | Development success did not establish generalization. |
| Frozen scratch audit | Target 2/7, unseen paraphrases 5/14, related families 1/65 corrected. Preservation: 0 paired pass-to-fail flips on 586 test prompts; held-out NLL relative change −0.015. Fresh validated failures at B = 240 across seeds 11/12/13: original [90, 83, 73], edited [80, 73, 65], random [89, 82, 76]; no migration candidate. | **Failed / overfit edit** under the predeclared target repair gate of 0.5. |

Scratch evidence: [`results/RESULTS.md`](results/RESULTS.md), [`results/e01_train.json`](results/e01_train.json) through [`results/e07_audit.json`](results/e07_audit.json), [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md), and the six [`results/figures`](results/figures) plots. The scratch checkpoint and latent arrays were already part of `main`; no new pretrained checkpoint is added here.

## 2. Initial pretrained study: SmolLM2-135M-Instruct

The frozen Path B protocol used the official checkpoint revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, CPU FP32, four threads, batch one, seed 1729, input cap 128, and output cap 32. It ran 150 genuine model responses. The grammar deliberately left many free-form answers ungraded.

| Split | Cases | Pass | Classified failure | Ambiguous | Truncated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 100 | 8 | 13 | 63 | 16 |
| Validation | 15 | 2 | 1 | 12 | 0 |
| Held-out | 35 | 6 | 2 | 24 | 3 |
| **Total** | **150** | **16** | **16** | **99** | **19** |

Supported controls passed 13/29; withheld-evidence controls passed 0/29. Six source cases were classified semantic failures but none passed the paired-control gate. Three SAEs were trained on 2,915 development activation vectors per layer (blocks 0, 15, 29), yet there was **no eligible contrast** for the formal latent search. Search candidates, recovery forwards, formal causal interventions, and accepted repair programs were all zero. Repair effectiveness, generalization, preservation after repair, and migration are **undefined for this formal study**. The separate 16-prompt Path C perturbation control had identical response texts across original, unchanged, attenuation, and matched-random arms; only three pairs were classifiable. Its tensor restoration was verified, but it was not a targeted repair.

This run took 273.97 s external wall time and peaked at 1,381.77 MiB RSS. See [`FINAL_EXPERIMENT_REPORT.md`](pretrained/FINAL_EXPERIMENT_REPORT.md), [`FINAL_RESULTS.json`](pretrained/FINAL_RESULTS.json), [`docs/phase5/panel`](pretrained/docs/phase5/panel), and [`docs/phase5/freeze`](pretrained/docs/phase5/freeze).

## 3. Stronger-model selection (development only)

The frozen 56-case panel compared free-text behavior, controls, eligible groups, CPU speed, and memory. Closed choice was diagnostic and did not replace free text.

| Model / format | Pass / fail / ambiguous / cap | Supported / withheld controls | Eligible free-text groups | Tokens/s | Peak RSS MiB |
| --- | --- | --- | ---: | ---: | ---: |
| SmolLM2-135M FP32 reference | 14 / 12 / 30 / 0 | 12/12 · 0/12 | 0 | 12.932 | 1,248.62 |
| Qwen 2.5 1.5B BF16 | 29 / 26 / 1 / 0 | 6/12 · 12/12 | 4 | 0.256 | 3,476.79 |
| Qwen3 1.7B BF16 | 17 / 3 / 15 / 21 | 4/12 · 1/12 | 0 | 2.611 | 3,852.18 |
| SmolLM2-1.7B BF16 | 30 / 24 / 2 / 0 | 9/12 · 12/12 | 5 | 0.897 | 3,818.94 |

SmolLM2-1.7B alone cleared the frozen behavior and engineering gates. Its official snapshot revision was `31b70e2e869a7173562077fd711b654946d38674`. The 24 natural-reserve cases in three disjoint families remained unexposed. See [`MODEL_SELECTION_REPORT.md`](pretrained/MODEL_SELECTION_REPORT.md), [`MODEL_COMPARISON.json`](pretrained/MODEL_COMPARISON.json), and [`docs/model-selection`](pretrained/docs/model-selection).

## 4. Experiment A: natural latent discovery on SmolLM2-1.7B

Three eligible development groups (links 03, recency 05, conflict 07) were investigated. For each selected group, the two wrong wordings and both matched controls were frozen. Block 0/12/23 SAEs used 1,715 training vectors from 44 other prompts; 527 held-out reconstruction vectors came from the 12 selected prompts.

| Block | Reconstruction check MSE | Relative L2 error | Mean cosine | Active fraction | Dead features / 3,072 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00480 | 0.11570 | 0.98595 | 3.48% | 1,655 |
| 12 | 98.44813 | 0.35676 | 0.91775 | 0.99% | 2,822 |
| 23 | 77.41574 | 0.19684 | 0.97497 | 1.33% | 2,771 |

Twenty-five of 27 proposals improved the surrogate over reconstruction alone, but only **1/27** passed both geometry and gain. The admitted group-05/block-12 proposal had gain +0.21875, cosine 0.92661, nearest-anchor distance 61.86953 (cutoff 62.45414), and cycle error 11.06164 (cutoff 11.71138). Neither of its two recovery attempts qualified. All nine fallback text-space causal sites had negative specificity. Thus no accepted natural antecedent, causal localization, or natural-discovery repair was established. Four completed invocations totaled 3,268.61 s; 58 tests passed at that stage. See [`PHASE5C_DISCOVERY_REPORT.md`](pretrained/PHASE5C_DISCOVERY_REPORT.md), [`SAE_RESULTS.json`](pretrained/SAE_RESULTS.json), [`LATENT_SEARCH_RESULTS.json`](pretrained/LATENT_SEARCH_RESULTS.json), and [`docs/phase5c`](pretrained/docs/phase5c).

## 5. Experiment B: independently proposed controlled factual edit

The original SmolLM2-1.7B answered green on two Sari5 recency wordings even though the later record made blue correct. It answered the supported and withheld controls correctly. This **independent** development route screened six WSP-inspired rank-one programs at blocks 12 and 23; it did not inherit an accepted handoff from Experiment A. Trials 1–4 failed the two-wording screen. Trial 6 corrected both targets but failed the withheld control. **Trial 5** passed all five validation cases and was accepted: block 23 `mlp.down_proj.weight`, requested L2 0.55, realized BF16 L2 0.54901543, 883,903 changed entries. All six programs changed weights within bounds and restored the original bytes after evaluation. The matched random edit realized L2 0.54896704.

The independent development comparison was 7/7 passes for Trial 5, versus four passes, two failures, one ambiguous response in each of original, unchanged, and matched random. Trial 5 corrected the two classified target failures. The first 24 natural reserve cases and three controlled reserve cases had no model calls during development. See [`CONTROLLED_EDITING_REPORT.md`](pretrained/CONTROLLED_EDITING_REPORT.md), [`EDIT_TRIAL_RESULTS.json`](pretrained/EDIT_TRIAL_RESULTS.json), [`WSP_EDIT_PROGRAMS.json`](pretrained/WSP_EDIT_PROGRAMS.json), and [`docs/phase5d`](pretrained/docs/phase5d).

### Frozen independent verification

The final primary panel comprised an original three-case reserve plus 16 frozen supplementary cases. The separate text-space re-audit had six prompts. Counts below are **pass / classified failure / ambiguous / truncated**.

| Panel | Original | Unchanged | Frozen Trial 5 | Matched random |
| --- | --- | --- | --- | --- |
| Original reserve (3) | 1 / 2 / 0 / 0 | 1 / 2 / 0 / 0 | 1 / 2 / 0 / 0 | 1 / 2 / 0 / 0 |
| Supplement (16) | 5 / 9 / 2 / 0 | 5 / 9 / 2 / 0 | 9 / 6 / 1 / 0 | 5 / 9 / 2 / 0 |
| **Primary total (19)** | **6 / 11 / 2 / 0** | **6 / 11 / 2 / 0** | **10 / 8 / 1 / 0** | **6 / 11 / 2 / 0** |
| Separate re-audit (6) | 2 / 3 / 1 / 0 | 2 / 3 / 1 / 0 | 4 / 2 / 0 / 0 | 2 / 3 / 1 / 0 |

Of 11 originally classified primary failures, **3/11 became passes** and eight persisted. All six original passes stayed passing; one ambiguous answer became a pass and another remained ambiguous. Original classifiable failure was 11/17 (64.7%); edited was 8/18 (44.4%). These use different classified denominators. On the 17 complete paired outcomes, the descriptive failure-rate change was −17.65 percentage points; the exploratory 500-draw family-cluster 95% interval was [−38.46, 0.00] points across 14 families. It does not establish a general population effect.

| Stratum | Original | Trial 5 | Meaning |
| --- | ---: | ---: | --- |
| Same Sari5 proposition, four wordings | 1/4 passes | 4/4 | Two classified repairs, one ambiguous-to-pass, one stable pass. |
| New-instance recency, five cases | 0/5 | 1/5 | Four remained wrong; no general recency rule shown. |
| Aggregate unseen grounding, eleven cases | 2/11 | 3/11 | Includes recency, supported, withheld, and contradiction prompts. |
| Unrelated capability, four cases | 3/4 | 3/4 | Addition, calendar, ordering stable; stone count wrong in both. |
| Withheld evidence, two cases | 2/2 | 2/2 | Both passes preserved. |
| Supported evidence, two cases | 0 passes | 0 passes | One failure and one ambiguity in each arm. |
| Contradictions, two cases | 0/2 | 0/2 | Both remained wrong. |

The unchanged and random arms reproduced **25/25** original texts across primary and re-audit. Trial 5 changed seven of 19 primary strings. All arms restored the original projection bytes, and the on-disk checkpoint SHA-256 was unchanged. Final materialization plus four arm invocations took 2,015.75 s, peaked at 3,988.06 MiB RSS, and produced 100 responses with 449 counted generation forwards. The 24 natural-reserve cases remained unopened. The final taxonomy is **scoped development and held-out wording repair; weak new-instance generalization; no measured latent migration**. Avoid describing it as an accepted natural-discovery edit.

Final evidence: [`FINAL_VERIFICATION_REPORT.md`](pretrained/FINAL_VERIFICATION_REPORT.md), [`FINAL_HELDOUT_RESULTS.json`](pretrained/FINAL_HELDOUT_RESULTS.json), [`GENERALIZATION_REPORT.md`](pretrained/GENERALIZATION_REPORT.md), [`CAPABILITY_PRESERVATION_REPORT.md`](pretrained/CAPABILITY_PRESERVATION_REPORT.md), [`BEHAVIORAL_REAUDIT_REPORT.md`](pretrained/BEHAVIORAL_REAUDIT_REPORT.md), [`FINAL_BASELINE_COMPARISON.md`](pretrained/FINAL_BASELINE_COMPARISON.md), and [`docs/phase5e`](pretrained/docs/phase5e).

## 6. Verification and limits

The final software package checked 289 tracked payload files, 2,439 external evidence files, and 73 experimental references. It replayed all 100 final scores and validated two synthetic contract chains without new scientific inference. **63 offline tests passed**. The synthetic chains test software contracts only. Raw model checkpoint weights, local caches, credentials, and personal paths are not included on this branch. See [`FINAL_PACKAGING.md`](pretrained/FINAL_PACKAGING.md), [`FINAL_REPRODUCTION_GUIDE.md`](pretrained/FINAL_REPRODUCTION_GUIDE.md), and [`FINAL_FILE_MANIFEST.md`](pretrained/FINAL_FILE_MANIFEST.md).

The pretrained work evaluates narrow authored benign evidence tasks under an exact scoring grammar, one selected small instruct model, limited case and family counts, and fixed CPU budgets. The controlled edit was selected on development data and its primary held-out benefit concentrates on rewordings of one proposition. The natural discovery route stopped at its predeclared gates. Neither system demonstrates a scalable repair of arbitrary real-world factual grounding.
