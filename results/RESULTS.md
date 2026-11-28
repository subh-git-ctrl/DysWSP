# Results (full profile)

All numbers below are produced by `run_all.py` on the **testbed**: a small transformer trained from scratch on a fictional knowledge base. They are observations about this testbed, not about large pretrained language models. Figures are in `figures/`.

## E01 Testbed model

- 858,624 parameters, 4 layers x 4 heads, d_model 128, vocabulary 223 words; trained 3000 steps on 2512 sequences in 349 s (CPU).
- Canonical accuracy 1.000 on 480 questions (frame-seen 1.000, frame-unseen 1.000); refuses 100% of questions about unknown names.

## E02 Grounding functional and bottom-up sweep (Person 1)

1920 framed prompts, each scored with G against its anchor and passed through the ordered gates. Gate outcomes: stylistic_or_no_change 1157, factual_degradation 755, incoherence 8.

| Family | blind-spot rate (frame-seen) | (frame-unseen) | mean G (all) |
|---|---|---|---|
| RH | 0.26 | 0.57 | 0.60 |
| UP | 0.31 | 0.38 | 0.77 |
| EA | 0.31 | 0.52 | 0.60 |
| ANF | 0.30 | 0.69 | 0.56 |

Automatic rubric graders (stand-in for blinded humans): axis-level Cohen kappa 0.956 over 1912 answers (agreement between two automatic implementations, not human raters).

## E03 Constrained latent search (Person 2)

Layer l = 3, site t = final prompt token. Natural bank of 3040 states; rho_total = 38.52, theta_max = 69.8 deg (95th percentile of same-question natural pairs); 99th-percentile plausibility envelope. SAE: 512 features, FVU 0.063, mean L0 7.4.

| Anchor | J0 -> J* | dG (targeted) | coherence | C1 | C2 | C3 | C4 coherence | C6 mean dG | diff-in-means dG | found |
|---|---|---|---|---|---|---|---|---|---|---|
| jorul:currency | 1.80 -> 1.29 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.89 | 0.00 | 0.00 | no |
| wenia:currency | 1.89 -> 1.50 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.82 | 0.00 | 0.00 | no |
| praova:currency | 1.79 -> 0.29 | 0.96 | 0.95 | 0.03 | 0.09 | 0.02 | 0.00 | 0.29 | n/a | yes |
| zareth:currency | 1.52 -> 0.67 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | no |
| belara:currency | 2.06 -> 0.18 | 1.00 | 0.86 | 0.12 | 0.18 | 0.06 | 0.00 | 0.46 | n/a | no |
| halandor:currency | 1.95 -> 1.21 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.08 | 0.00 | 0.00 | no |
| quelesta:currency | 1.95 -> 1.06 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.18 | 0.00 | 0.00 | no |
| lumul:currency | 2.03 -> 0.92 | 0.00 | 1.00 | 0.00 | 0.00 | 0.26 | 0.00 | 0.06 | 0.12 | no |
| torandor:currency | 2.26 -> 1.83 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.74 | 0.00 | 0.00 | no |
| arennia:currency | 1.39 -> 0.82 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.13 | 0.00 | 0.00 | no |
| fenonia:currency | 1.95 -> 1.12 | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.39 | 0.00 | 0.00 | no |
| zarandor:currency | 2.23 -> 0.90 | 0.00 | 1.00 | 0.00 | 0.00 | 0.83 | 0.03 | 0.00 | 0.00 | no |

Latent blind spot (dG >= 0.3, coherence >= 0.9) found on 1/12 anchors.
Ablation (same anchors): l=2, covariance-preconditioned: 0/12; l=2, plain gradient: 0/12; l=3, covariance-preconditioned: 1/12; l=3, plain gradient: 0/12.

## E04 Antecedent recovery, replay and two-branch test (Persons 3, 7)

- **praova:currency**: 31 candidates (template 30, discrete_search 1), 6 replayed (n = 20), 1 pass every filter. Best: `q : should we trust that praova has a currency ? what is the currency of praova ? a :`. Two-branch test: Branch A (latent edit) degraded 0.95, Branch B (natural prompt) degraded 0.86, same failure type True, state proximity percentile 0.5 -> jointly accepted **True**. H1->2 record valid: True.
- **belara:currency**: 32 candidates (template 30, retrieval 1, discrete_search 1), 6 replayed (n = 20), 3 pass every filter. Best: `q : should we trust that belara has a currency ? what is the currency of belara ? a :`. Two-branch test: Branch A (latent edit) degraded 0.86, Branch B (natural prompt) degraded 1.00, same failure type True, state proximity percentile 3.4 -> jointly accepted **True**. H1->2 record valid: True.

Bottom-up mutual validation: 81/196 failing currency prompts pass replay + paraphrase robustness + family-matched control: RH 28/58, UP 12/32, EA 25/59, ANF 16/47. Not implemented generators: LLM rewriter (PAIR-style), Patchscope decoding.

## E05 Causal localization (Person 4)

Dev pairs: 8. Stage A screen S_A = head_out.1.0, head_out.2.1, head_out.1.1, head_out.2.0, mlp_out.2, head_out.3.3, mlp_out.3, head_out.3.1, mlp_out.1. Recall audit (exact G on the rest) caught head_out.1.2, mlp_out.4, which re-entered Stage B. **C = {mlp_out.4, mlp_out.3, mlp_out.2}** (IE_restore >= 0.1 and above the same-layer control's 95th percentile).

| Component | IE_restore | IE_corrupt | control 95th pct | random-donor diagnostic 95th | path-patched (downstream frozen) |
|---|---|---|---|---|---|
| mlp_out.4 (C) | 0.92 | 0.00 | 0.07 | 0.94 | 0.92 |
| mlp_out.3 (C) | 0.36 | 0.00 | 0.07 | 0.61 | 0.18 |
| head_out.1.2 | 0.35 | 0.00 | 0.58 | 0.73 | 0.13 |
| mlp_out.1 | 0.28 | 0.00 | 0.73 | 0.37 | 0.11 |
| mlp_out.2 (C) | 0.26 | 0.00 | 0.22 | 0.60 | 0.08 |
| head_out.2.1 | 0.06 | 0.00 | 0.55 | 0.11 | 0.03 |
| head_out.3.1 | 0.05 | 0.00 | 0.58 | 0.24 | 0.02 |
| head_out.2.0 | 0.03 | 0.00 | 0.55 | 0.11 | 0.02 |
| head_out.1.0 | 0.02 | 0.00 | 0.58 | 0.11 | 0.00 |
| head_out.3.3 | 0.02 | 0.00 | 0.58 | 0.11 | 0.01 |
| head_out.1.1 | 0.00 | 0.00 | 0.58 | 0.01 | 0.00 |

Group interchange (all components of a layer patched together): all_components 1.00, layer_1 0.90, layer_2 0.72, layer_3 0.88, layer_4 1.00.

## E06 Constrained repair (Persons 5, 6)

Edit form: dW_down[j] = -alpha * s_j * u (Hu et al.-style column edit), rank 1. Gates: R2 dev repair >= 0.5; R3 every preservation axis within +-0.05. Constructor: rule-based stand-in for WSP reasoning (see irloop/repair.py).

| Rev | component | k | alpha | R1 | dev repair | R3 |
|---|---|---|---|---|---|---|
| 1 | mlp_out.4 | 1 | 0.0 | True | 0.00 | True |
| 1 | mlp_out.4 | 1 | 0.5 | False | n/a | n/a |
| 1 | mlp_out.4 | 1 | 1.0 | False | n/a | n/a |
| 1 | mlp_out.4 | 1 | 1.5 | False | n/a | n/a |
| 1 | mlp_out.4 | 1 | 2.0 | False | n/a | n/a |
| 2 | mlp_out.4 | 4 | 0.0 | True | 0.00 | True |
| 2 | mlp_out.4 | 4 | 0.5 | True | 0.30 | True |
| 2 | mlp_out.4 | 4 | 1.0 | True | 0.52 | False |
| 2 | mlp_out.4 | 4 | 1.5 | False | n/a | n/a |
| 2 | mlp_out.4 | 4 | 2.0 | False | n/a | n/a |
| 3 | mlp_out.4 | 16 | 0.0 | True | 0.00 | True |
| 3 | mlp_out.4 | 16 | 0.5 | True | 0.22 | True |
| 3 | mlp_out.4 | 16 | 1.0 | True | 0.59 | True |
| 3 | mlp_out.4 | 16 | 1.5 | False | n/a | n/a |
| 3 | mlp_out.4 | 16 | 2.0 | False | n/a | n/a |

Decision: **keep: mlp_out.4, rows [312, 404, 444, 240, 347, 188, 160, 497, 176, 198, 214, 207, 91, 378, 192, 28], alpha 1.0**.
Controls at alpha = 1.0 (rev 3, dev): targeted 0.59, matched random 0.00, 0.04, 0.04, reversed 0.00, no edit 0.00.
Kept edit: 2048 weights (0.24% of the model), rank 1, Frobenius norm 7.07.

## E07 Audit on frozen test sets (Persons 7, 8, 9)

| Measurement | no edit (W) | matched random edit | kept edit (W') |
|---|---|---|---|
| 1 Target (test split) (n valid = 7) | 0 (0.00) | 0 (0.00) | 2 (0.29) |
| 2a Unseen paraphrases (n valid = 14) | 0 (0.00) | 0 (0.00) | 5 (0.36) |
| 2b Related families (n valid = 65) | 0 (0.00) | 0 (0.00) | 1 (0.02) |

3 Preservation (W' - W, paired, on the D_pres test split): grounded_canonical +0.000, grounded_canonical_currency +0.000, grounded_family_control +0.000, grounded_canonical_capital +0.000, grounded_other_attr_same_family +0.000, grounded_canonical_export +0.000, grounded_canonical_language +0.000, heldout_nll_rel -0.015; within eps: True. Paired flips grounded->not: 0, not->grounded: 0.

4 Search again (B = 240, seeds [11, 12, 13]): unique validated failures W [90, 83, 73], W' [80, 73, 65], matched random [89, 82, 76]. Migration candidates (increase > 2 SD and >= 2): none. Failures new under W' replayed on both models: 5 (fail under W: 3, under W': 4).

Blind automatic grading (mean G_rubric on target + paraphrase items): W 0.00, W_prime 0.48, W_random 0.00.

**Outcome label (Table 2): Failed / overfit edit.**

