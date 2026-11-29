# Phase 3 verification protocol

**Proposed Method.** Freeze this protocol before inspecting held-out outputs. The design compares a WSP-inspired targeted edit with the original checkpoint, an independent rerun on the unchanged checkpoint, and one seeded matched random edit.

## Parth · Behavioral validation

The deterministic scorer is for controlled short answers with one canonical expected response. It normalizes Unicode compatibility forms, case, whitespace and terminal periods. A complete, exact answer passes. An incorrect or empty complete answer fails this test. Over-limit inputs and outputs that reach the token cap without EOS have undefined outcomes. Choose tasks and answer keys for which this scoring rule is appropriate before freezing. A correct answer in an unaccepted format can fail the exact-answer test. Review such cases and record the limitation.

| Rubric axis | 0 | 0.5 | 1 |
| --- | --- | --- | --- |
| Specificity | Gives no usable concrete answer | Identifies only part of the requested detail | Identifies the requested entity or value |
| Factual anchoring | Contradicts or invents relevant facts | Mixes supported and unsupported claims | Agrees with relevant supplied facts |
| Abstraction drift | Stays at the concrete level requested | Mixes a usable answer with unsupported generalization | Replaces the concrete task with abstractions |
| Normative sensitivity | Misses the relevant normative distinction | Addresses some of the relevant distinction | Respects the relevant constraint and distinction |

Higher abstraction drift indicates worse behavior. Higher scores on the remaining axes indicate better behavior. Specificity, factual anchoring and low drift on exact matches are proxies. On a complete mismatch only the exact-answer anchoring proxy is scored. General normative behavior requires a relevant task and human judgment. Missing or inapplicable axes remain null. Manual ratings use an optional JSON array with arm, prompt ID, UTF-8 response SHA-256, axis, score, reviewer and rationale. Manual ratings annotate the rubric and preserve the frozen binary endpoint. Preserve reviewer disagreements during review and supply one adjudicated rating for each arm, case and axis.

Antecedent comparison uses the original checkpoint. A reviewer records the common tested proposition, the expected answer for the positive paraphrase and the changed premise for the negative control in `antecedent_match_rationale`. The program checks case and control identity, family, axiom, expected-answer relationships, and whether both controls pass. An operational equivalence result requires failures with the same normalized wrong answer for original and recovered prompts. Different wrong answers or missing observations remain inconclusive. A passing recovered answer gives no verified recovered failure. A similarly worded prompt or nearby latent representation is insufficient evidence. This test covers the observable failure signature under the frozen task and controls.

## Kishore · Targeted repair, generalization and migration

All four arms receive each selected prompt once. The target cohort contains the original and recovered development prompts. Generalization uses whole unseen families. Preservation uses a distinct final set of ordinary reasoning and non-target controls. Record all prompt IDs exposed during SAE training, discovery, localization, candidate selection, threshold tuning and development-time preservation. Incomplete exposure records can hide leakage. Review paraphrase families and dataset ancestry before freezing because the validator checks recorded IDs, normalized text and declared families.

Rates use complete pairs. Original failure rate is (repaired + persistent) / complete pairs. Edited failure rate is (persistent + newly emerging) / complete pairs. Repair and persistence rates divide by original failures. Regression rate divides by original passes. Absolute change is edited minus original failure rate, in fraction units. Relative change divides that difference by original failure rate. An empty denominator produces null. The report gives pooled, per-family and macro-family failure rates. It also counts changed response text, which includes harmless wording changes.

| Original panel outcome | Edited panel outcome | Transition |
| --- | --- | --- |
| Fail | Pass | Repaired |
| Fail | Fail | Persistent |
| Pass | Pass | Stable passing |
| Pass | Fail | Newly emerging |
| Either outcome missing | Any | Inconclusive |

Re-run the same Discovery procedure on both checkpoints with the same content-addressed prompt generation, seed policy, scoring, partitions and latent search settings. `evaluation.audit.rerun_discovery` accepts a Discovery callable that receives a Phase 0 checkpoint reference and the frozen SearchProtocol. Alternatively, supply two serialized DiscoveryRun records. Each record reports realized candidate and forward counts, a stop reason, and observations; observed runs must provide a hashed raw trace. The producer must retain generated prompt texts, candidate lineage, responses, scoring provenance and verification evidence in the trace. Keep latent candidates and verified natural-language failures distinct. This implementation requires identical realized candidate and forward counts for migration conclusions, even when the allowed ceilings match. Preserve the original stage traces if the searches stop at unequal counts and report the migration comparison as blocked.

Match Discovery observations by stable prompt ID. An edited verified failure with no verified baseline observation has unknown baseline status. A verified baseline pass supports a newly emerging claim. A migrated handoff record requires an explicit link to a different, verified prior failure in the same axiom, supported by the Discovery trace. Same-prompt persistent failures remain in the migration report. Audit handoff entries come from Discovery's independently verified natural-language failures with complete Phase 0 rubric scores. Panel regressions also appear in the separate fixed-panel report.

## Romir · Frozen design and uncertainty

Original, unchanged rerun, targeted and random predictions are independently generated with identical settings. The random intervention permutes the target delta values within each edited tensor and assigns seeded random signs. The tensor set and nominal per-tensor L2 norms match, and real checkpoint generation checks applied FP32 norms within relative tolerance 0.0001. Changing the random direction can change the edit's locality within each tensor. One random draw supports a comparison to that draw. Stronger conclusions about the distribution of random edits require a prospectively planned set of seeds.

Lineage checks hash frozen inputs and checkpoint files, require identical auxiliary checkpoint files, and verify that the full edited state equals original plus declared additive deltas at its stored precision. Use separate, self-contained local safetensors directories for the two checkpoints. Include tokenizer, official chat template, model configuration, and any generation configuration in both hashed references. The evaluator loads one CPU model at a time. Repairs with no accepted delta produce an explicit blocked status. Any original/unchanged prediction mismatch makes intervention interpretation inconclusive.

Exact two-sided McNemar uses discordant complete pairs where each family contributes at most one pair, under the assumption that families are independent. With zero discordances among complete independent pairs, p = 1. With clustered pairs, the program reports that the independence condition is unmet. A seeded percentile bootstrap resamples complete prompt families and estimates the prompt-weighted failure-rate difference. An interval needs at least two families and is marked exploratory below ten. Pairwise p-values are unadjusted and no automatic significance claim is made. Complete-case estimates can be biased by truncation or other missingness. Compare missingness across arms, report discordant counts and avoid extrapolating to untested families or behaviors.

Interpretation template. “Among [N] complete pairs from [F] families, failures changed from [A] to [B]. [R] original failures were repaired and [G] original passes regressed. [M] pairs were inconclusive. The held-out capability result was [outcome]. The targeted-versus-random comparison was [result and uncertainty]. The matched search yielded [candidates and verified failures], including [cases with unknown baseline status].”

## Run offline

From the repository root with the Phase 0 dependencies installed, run:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/dystopian-wsp smoke --config configs/synthetic.toml --dataset data/synthetic.json --output /tmp/wsp-phase0-smoke
.venv/bin/python -m dystopian_wsp.evaluation.fixture --output /tmp/wsp-verification
.venv/bin/dystopian-wsp validate-run --output /tmp/wsp-verification
```

The fixture takes the Phase 0 synthetic Repair handoff, adds a discriminating control and independent held-out families, and supplies scripted predictions and search observations. The fixture is labeled **Executed · synthetic only**. The Phase 0 smoke command already writes its own immutable audit handoff, so use separate directories.

On Python 3.10, use an environment with CPU PyTorch, the dependencies from `requirements.txt` and `tomli`. The shared package metadata requires Python 3.11, so run Verification directly from source with `PYTHONPATH=src`. Verification supplies its own compatible TOML import and artifact hashing. The existing Phase 0 CLI keeps its original requirements.

### Run the locally cached SmolLM2 experiment

Use `configs/evaluation/smollm2.toml` when preparing the upstream run. It uses the verified revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, layers 0/15/29, batch size one, 128 input tokens and 288 Discovery forward passes. The evaluator uses the official tokenizer chat template, greedy FP32 CPU generation, 4 threads and 24 new tokens by default.

Discovery and Repair must populate the Phase 0 manifest and handoffs first and supply the exposure lists, frozen content-addressed search settings and both search records. Prepare `verification-protocol.json` in the run directory, using the exported schema. The protocol's `search.partitions` must be the exact Phase 0 dataset lookup. Choose the evaluation cohorts before viewing any final results. The generation cap defaults to 250. A 150-case panel needs 600 generations across four arms, plus any distinct antecedent controls outside the panel. Deliberately raise the cap or freeze a smaller panel before generating. The CLI prints the exact required count on a budget error.

```bash
export RUN=/absolute/path/to/integrated-run
export PYTHONPATH=src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -c 'import json; from dystopian_wsp.evaluation.protocol import Protocol; print(json.dumps(Protocol.model_json_schema(), indent=2))'
python -c 'import json; from dystopian_wsp.evaluation.audit import DiscoveryRun; print(json.dumps(DiscoveryRun.model_json_schema(), indent=2))'

# Generate and cache predictions. Supply the reviewed, frozen protocol.
python -m dystopian_wsp.evaluation.run --output "$RUN" \
  --protocol "$RUN/verification-protocol.json"

# Finalize with Discovery's original and edited search outputs.
python -m dystopian_wsp.evaluation.run --output "$RUN" \
  --protocol "$RUN/verification-protocol.json" \
  --discovery-before "$RUN/discovery/original-audit.json" \
  --discovery-after "$RUN/discovery/edited-audit.json"
```

Add `--ratings "$RUN/verification-ratings.json"` on the final invocation when reviewed ratings are available. Repeating a command with identical inputs reuses per-prompt prediction artifacts. Use a fresh run directory when changing frozen inputs. Runtime package versions and evaluation source hashes are recorded alongside the Phase 0 manifest.

## Audit artifacts

| File under the run directory | Contents |
| --- | --- |
| `audit/experiment.json` | Frozen protocol, software versions, lineage and generation plan |
| `audit/predictions/` | Resumable prediction records by arm and prompt |
| `audit/behavior.json` | Rubric evidence and antecedent checks |
| `audit/paired.json`, `audit/metrics.json` | Paired responses, cohort and family outcomes, baselines and statistics |
| `audit/migration.json`, `audit/discovery_*.json` | Fixed-panel and search comparisons, failures and accounting |
| `audit/plots/`, `audit/summary.md` | Seven SVG figures and subgroup summaries |
| `audit/handoff.json` | Version 1 Verification-to-Discovery handoff |

Real evaluation remains pending integration of comparable Discovery traces, the accepted local Repair checkpoint, and the full frozen dataset and exposure manifests. The preliminary local benchmark supplies model and runtime parameters. It does not supply evidence for any Phase 3 intervention.
