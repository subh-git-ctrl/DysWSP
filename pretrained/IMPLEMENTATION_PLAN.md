# Implementation plan

Phase 0 establishes common configuration, validated records, artifact storage, a CPU activation adapter and offline contract tests. The scientific work below is planned.

## Ownership and parallel tracks

[CONTRIBUTIONS.md](CONTRIBUTIONS.md) assigns the exact responsibilities, modules, tests and outputs for Persons 1–9. Discovery owns `discovery/`, Repair owns `repair/`, and Verification owns `evaluation/`. Use subgroup-specific tests and launch modules within those namespaces. Coordinate edits to shared contracts, config, adapters and top-level CLI. Keep local benchmark directories reserved.

- **Person 1** defines grounding axioms, constructs the controlled dataset, and implements operational failure scoring.
- **Person 2** extracts selected hidden states, trains the sparse autoencoder, and runs bounded latent search with manifold proximity and reconstruction constraints to identify candidate features.
- **Person 3** recovers natural-language antecedents, checks reconstruction quality, and builds prompt families with equivalence evidence.
- **Person 4** screens components, runs activation ablations, and records causal localization evidence per component.
- **Person 5** maps causal evidence to WSP-inspired weight edits and records auditable edit programs.
- **Person 6** enforces edit magnitude and capability-preservation constraints, and owns acceptance and rollback.
- **Person 7 (Parth)** defines behavioral validity, scores specificity, factual anchoring, abstraction drift and normative sensitivity, and evaluates antecedent equivalence and matched controls.
- **Person 8 (Kishore)** measures targeted repair, held-out generalization and preservation, runs equal-budget post-edit discovery, and analyzes migrated and new failures.
- **Person 9 (Romir)** freezes the experimental protocol and configuration, owns no-edit and matched-random baselines, records reproducibility and statistical comparisons, and documents literature positioning and limitations.

Each subgroup can begin with fixtures and recorded version 1 handoffs. Discovery supplies the first real handoff. Repair consumes it and emits checkpoint references and edit evidence. Verification consumes the repair handoff, joins original case IDs and controls, and returns a re-audit handoff to Discovery. Develop the rubric and protocol in parallel and freeze them before any final scoring.

## Planned CLI contracts and acceptance

| Task to launch | Planned CLI from repository root | Outputs and acceptance |
| --- | --- | --- |
| Discovery, Persons 1–3 | `python -m dystopian_wsp.discovery.run --config CONFIG --dataset DATASET --checkpoint LOCAL_DIR --output RUN_DIR` | Freeze manifest, validate family-disjoint splits, extract selected activations, record bounded search constraints and antecedent reconstruction evidence with matched controls. Emit `discovery/handoff.json` with valid references. A null discovery is a documented outcome and stops downstream repair for that run. |
| Repair, Persons 4–6 | `python -m dystopian_wsp.repair.run --output RUN_DIR` | Verify input provenance, screen and ablate components with controls, connect each proposal to intervention evidence, record measured constraint and preservation outcomes, and verify rollback. Emit `repair/handoff.json` and accepted deltas or an explicit no-edit outcome. |
| Verification, Persons 7–9 | `python -m dystopian_wsp.evaluation.run --output RUN_DIR` | Freeze rubric anchors for specificity, factual anchoring, abstraction drift and normative sensitivity. Evaluate equivalence, matched controls, paired targeted and held-out effects, preservation and equal-budget re-discovery. Persist all arms, failed cases, changed failure categories and uncertainty. Emit `audit/handoff.json` and pass `validate-run`. |

Launch each task with its row, the corresponding people in CONTRIBUTIONS.md and the version 1 contracts in docs/contracts.md. Require offline tests plus the handoff relevant to that subgroup before integration. CLI commands in the table are implementation targets. The current CLI provides `validate-inputs`, `smoke`, and `validate-run`.

## Proposed final experiment

1. Select a provisional CPU checkpoint based on the independent laptop benchmark. Pin the resolved revision, checkpoint and tokenizer hashes, package versions, seed and search budgets. Freeze a versioned dataset of about 100–200 controlled prompts and 5–10 prompt families. Assign whole families to development or held-out.
2. Run discovery and select edits using development only. Fix the rubric, metrics and acceptance thresholds before inspecting held-out results. Log exclusion rules, edit failures and early stops. Use the same controls, prompts and decoding settings per arm.
3. Compare targeted edit, unchanged checkpoint and a random-edit arm matched on editable scope and delta magnitude. Measure target repairs, held-out generalization and prespecified preservation cases. Report denominators, paired differences and, where supported by sample size, family-aware uncertainty intervals. Disclose low power and inconclusive comparisons.
4. Re-run discovery on the edited model under the frozen candidate and forward-pass budgets and seed. Record actual resource use, failures that disappeared, new failures, and migration links with supporting evidence. Archive all arms and validate the artifact chain before interpreting outcomes.

The final laptop budget is about 7.6 GiB of WSL RAM and 2 GiB swap. Start with batches of two, at most 128 tokens, and two selected blocks; adjust based on measurements before freezing. Process arms sequentially, reuse cached selected activations, release model state between arms, and avoid full-model training. Keep the workflow CPU-only and within the 12–18 hour implementation budget. Present Phase 0 checks as Executed · synthetic only. Local edits are WSP-inspired and claims about actual repair require observed results.
