# Implementation status: proposal element → code → status

Legend:
- **Implemented & executed**: the code exists, it ran end to end in `run_all.py` on the testbed, and the results are in `results/`.
- **Substitute**: the proposal's component needs something we do not have (human raters, a frontier LLM, a pretrained model). A clearly labelled stand-in was implemented and executed in its place.
- **Not implemented**: no code. The reason is given.

## Subgroup 1: Discover and recover

| Proposal element | Code | Status |
|---|---|---|
| Anchor A_x = (q_x, E_x, K_x); grounding functional G (Eq. 1, α = 0.5, γ = 0.25, β = 1) | `irloop/core/grounding.py`, `irloop/claims.py` | Implemented & executed |
| Axioms A1–A7 as unit tests | `tests/test_grounding.py` | Implemented & executed (tests pass) |
| Atomic claim extraction and labelling against evidence | `irloop/claims.py` | **Substitute**: exact parsing of a known answer grammar instead of a FActScore/SAFE-style LLM judge |
| Ordered gates (anchor → refusal → coherence → style → threshold → cause) | `core/grounding.classify_pair`, `claims.pair` | Implemented & executed (E02) |
| Probe-free objective J(h) (Eq. 2) at (l, t), l ∈ [0.25 N_L, 0.75 N_L] | `irloop/discovery.py` | Implemented & executed (E03) |
| Clipped steps, ρ_step/ρ_total balls, angle cone calibrated on natural variation | `core/search.py`, `discovery.calibrate_constraints` | Implemented & executed |
| 99th-percentile plausibility envelope (norm, Mahalanobis, k-NN, SAE error) with rejection by step halving | `core/geometry.NaturalBank`, `discovery.Envelope` | Implemented & executed |
| SAE on layer-l states; candidate features F | `irloop/sae.py`, `discovery.feature_shift` | Implemented & executed |
| Difference-in-means baseline | `discovery.run_controls` | Implemented & executed |
| SAE-parametrised search with error-preserving edits | `core/geometry.sae_edit_preserving_error` (function only) | **Not implemented** as a search mode. The function exists and is unit-tested, but the search runs in dense coordinates only. |
| Controls C1–C7 | `discovery.run_controls` | Implemented & executed |
| C8 blinded rubric | `irloop/rubric_auto.py` | **Substitute**: two automatic graders instead of blinded humans |
| C9 family-matched prompt controls | `recover.control_prompt`, used in replay | Implemented & executed |
| Candidate generators: family templates, real-query retrieval | `irloop/recover.py` | Implemented & executed |
| Fluency-regularised discrete search (EPO/FLRT) | `recover.discrete_search` | **Partial**: a greedy word-substitution "lite" version |
| LLM rewriter (PAIR-style), Patchscope decoding | n/a | **Not implemented**: needs a capable separate LM |
| Direction-matched alignment cos(h(x̃) − h(x), z* − z), Pareto ranking | `core/recovery.py` | Implemented & executed |
| Independent replay on unmodified M_W, n ≥ 20 paired samples + greedy, bootstrap CI, success criteria | `recover.do_replay`, `core/recovery.SuccessCriteria` | Implemented & executed (E04) |
| Reachability R0–R3 | `core/recovery.reachability_level` | **Partial**: R0/R1 are assessed. R2/R3 need human plausibility ratings, so they are not reached. Whether a prompt is "attested" in the natural query pool is reported separately. |
| Top-down vs bottom-up mutual validation | `experiments/e04_recovery.py` | Implemented & executed |
| H1→2 handoff with guardrail validation | `core/handoff.py` | Implemented & executed (`results/handoffs/H12_*.json`) |

## Subgroup 2: Localize and repair

| Proposal element | Code | Status |
|---|---|---|
| Components: attention heads (W_O) and MLPs (W_down) | `irloop/model.py` hook points | Implemented |
| Stage A: I_sens with differentiable surrogate G̃; A_feat (SAE decoder alignment); union S_A | `irloop/localize.py` | Implemented & executed (E05) |
| Below-cutoff recall audit on exact G | `e05_freeze_and_localize.py` | Implemented & executed. It caught the decisive component that Stage A missed. |
| Stage B: on-manifold interchange IE_restore / IE_corrupt (never zero-ablation) | `localize.ie`, `localize.generate_interchange` | Implemented & executed |
| Three-tier token alignment {t_anch, t_end}, window, length gate | `localize.aligned`, `localize.length_gate` | Implemented & executed |
| Same-layer random interchange control, C membership rule | `localize.same_layer_control` | Implemented & executed (see DEVIATIONS.md for the two readings) |
| B2 Hydra shield (path patching, downstream frozen) | `localize.path_patch` | Implemented & executed |
| Five-step repair loop (inspect, specify, construct, evaluate, decide), max 5 revisions | `irloop/repair.py`, `e06_repair.py` | **Substitute** for steps 1–3: a rule-based constructor replaces the WSP reasoning LLM. Steps 4–5 run as specified. |
| Edit form ΔW = −α u e_jᵀ inside C | `repair.Edit` | Implemented & executed |
| Controls: no edit, norm-matched random ΔW in C, reversed −α, dose α ∈ {0, .5, 1, 1.5, 2} | `e06_repair.py` | Implemented & executed |
| R1 bounds (support ⊆ C, coordinate, sparsity, rank, Frobenius) | `repair.bounds` | Implemented & executed |
| R2 minimum dev repair gain; R3 preservation ceiling ε on three axes; rollback W′ := W | `e06_repair.py` | Implemented & executed |
| Edit log; H2→3 handoff | `results/e06_repair.json`, `results/handoffs/H23.json` | Implemented & executed |

## Subgroup 3: Audit and re-search

| Proposal element | Code | Status |
|---|---|---|
| 4-axis rubric (s_spec, s_anch, s_abst, s_norm), G proxy (Eq. 7), κ | `irloop/rubric_auto.py`, `core/rubric.py` | **Substitute**: automatic graders |
| Exclusions (refusal, uncertainty, incoherence, unanswerable, style) | gates in `claims.py` / `core/grounding.py` | Implemented & executed |
| Two-branch equivalence test (do(z = z*) vs M_W(x*)) | `recover.two_branch` | Implemented & executed (E04) |
| Frozen D_fail (dev/test), D_pres, unseen paraphrases and related families, frozen before editing | `e05_freeze_and_localize.freeze_sets` | Implemented & executed |
| Four measurements: target, generalise, preserve, search again | `irloop/audit.py`, `e07_audit.py` | Implemented & executed |
| Compare against no-edit and matched random-edit | `e07_audit.py` | Implemented & executed |
| Fresh search at equal budget B with matched seeds; dedupe by claim and family; replay new failures on both models | `audit.fresh_search`, `audit.replay_new` | Implemented & executed (3 seeds) |
| Outcome taxonomy (Table 2) | `audit.taxonomy` | Implemented & executed |
| Frozen manifest (checkpoint, (l, t), sets, thresholds, decoding, seeds, B, edit log) | `results/manifest.json` | Implemented & executed |
| H3→1 return to discovery for a second cycle | n/a | **Not implemented**: the loop runs once. A second cycle would re-run E02–E04 on W′. |

## Infrastructure

| Element | Status |
|---|---|
| Pretrained-model backend (e.g. GPT-2 / Pythia via Hugging Face) | **Not implemented**. No model hub is reachable from our environments. Porting would mean re-implementing the four calls in `irloop/lm.py` (`generate`, `cont_logprob`, `cache`, hook names), plus a real claim judge. |
| GPU | Not needed |
