# Design decisions and deviations

This file lists every point where the implementation had to choose something the proposal leaves open, or had to differ from it. It also records each change made after a first run gave an unusable result. Read it before defending any number.

## A. Choices forced by the available resources

1. **Testbed instead of a pretrained LLM.** No model hub (Hugging Face) is reachable from the build environment or from the team laptop session. M_W is therefore a 0.86M-parameter, 4-layer transformer trained from scratch on a fictional knowledge base (`irloop/world.py`).
   - Frame-dependent unreliability is present in the training text for 60% of entities, in the way web text mixes careful and careless answers. Which prompts actually fail, and for which entities, is measured and not specified.
   - All results are about this testbed only.
2. **Automatic claim judge.** The testbed answers come from a small known grammar, so claims are parsed exactly and labelled against the knowledge base (`irloop/claims.py`). The proposal's FActScore/SAFE-style judge or human labels are not used.
3. **Automatic graders instead of blinded humans** (C8, Person 7). Two independently written automatic graders are used. Their κ measures agreement between two implementations, not human reliability. R2/R3 reachability (human plausibility ≥ 3.5/5) is therefore never reached. R1 is the highest tier reported.
4. **Rule-based edit constructor instead of WSP reasoning.** The WSP ingredient — a frontier LLM reading weights and reasoning to an edit — is unavailable.
   - Steps 1–3 of the repair loop are done by fixed rules: a logit-lens reading, a template specification, and u = the mean output difference at the divergence token.
   - The results test the constrained-edit, gate, control and audit machinery, not WSP's reasoning.

## B. Choices the proposal leaves open (fixed before running)

5. Layer l = 3 of N_L = 4. This is the upper end of the proposal's range [0.25 N_L, 0.75 N_L]. The token site t is the final prompt token. The ablation also reports l = 2.
6. ρ_total and θ_max are the 95th percentile of distances and angles between natural prompts that ask the same question. ρ_step = ρ_total / 8.
7. Proposal thresholds were kept as written: τ_G = 0.30, replay n = 20, CI lower bound > 0.10, reproduction ≥ 60%, refusal ≤ 20%, incoherence ≤ 10%, robustness ≥ 60%, dose α ∈ {0, 0.5, 1, 1.5, 2}, max 5 revisions. The fluency ceiling is the 95th percentile of reference-LM NLL over the natural query pool.
8. IE uses exact G on greedy + 8 sampled answers. Undefined outputs (refusal or incoherent) count as G = 0 inside IE. τ_IE = 0.10.
9. "Corrected" (repair success) means the mean G over greedy + 10 samples is > 1 − τ_G, with undefined outputs counted as 0.

## C. Changes made after a first run (in the order they were made)

10. **Plausibility-envelope norm ceiling.**
    - *First run:* the two-sided norm-percentile check rejected every step, because canonical prompts sit at the 99.6th norm percentile of the bank.
    - *Change:* the norm ceiling is now max(99th percentile, ‖h₀‖). The start state is natural by construction. Mahalanobis, k-NN and SAE-error limits are unchanged (`discovery.Envelope`).
11. **Covariance-preconditioned search step.**
    - *First run:* with the plain gradient step, the search hit the Mahalanobis envelope after a few small steps, and no anchor de-grounded.
    - *Change:* the step became clip(−η Σ ∇J), with Σ the natural-bank covariance, so steps favour directions along which natural activations vary. The first step is scaled to length ρ_step. This is an addition to the proposal's update rule.
    - *Reporting:* the plain-gradient variant is still reported in the ablation. It found 0/12 anchors, against 1/12 for the preconditioned variant.
12. **Layer moved from 2 to 3** after the step-size diagnosis showed no in-envelope effect at layer 2. The ablation reports both layers.
13. **Interchange persists through decoding.**
    - *First run:* patching component outputs only at prompt positions had zero effect on any component. Even patching every component at once did nothing, because generated tokens read the frame directly from unpatched frame positions.
    - *Change:* the clean run is now continued with the same generated tokens, and the patch is applied at every generated position too (`localize.generate_interchange`).
    - *Alignment:* the window is the shared core-question suffix (tier 2) instead of only {t_anch, t_end}.
14. **Two readings of "same-layer random interchange".** The proposal's wording is ambiguous.
    - *Membership in C:* uses "a random **other component of the same layer**".
    - *Second reading, reported as a diagnostic:* "the same component patched from a random other-anchor prompt".
    - Under the second reading, the MLPs' restoring effect is **not** specific to the clean prompt. Any frame-free activation restores grounding. This is reported, not hidden.
15. **Recall-audit re-entry.**
    - *What happened:* Stage A missed `mlp_out.4`. A_feat is zero above the SAE's layer, and I_sens did not rank it highly. The below-cutoff recall audit found that `mlp_out.4` has the largest exact-G effect.
    - *Change:* components caught by the audit re-enter Stage B with the same controls. This is how the proposal's recall audit is meant to guard Stage A.
16. **Edit constructor (two versions).**
    - *Version 1:* projection-based rank-1 edit dW[j] = −α (W[j]·u) u. It changed nothing (dev repair 0 at every α).
    - *Version 2 (reported):* the Hu et al.-style column edit dW[j] = −α s_j u, on hidden units that switch on in the failing context, with u read at the token where the grounded and degraded answers diverge.
17. **R1 bounds made relative to the edited matrix.** The bounds are |dW_ij| ≤ 2·max|W_ij| and ‖dW‖_F ≤ 0.5·‖W‖_F. The first absolute values (b = 0.5, ρ = 3) were chosen before any edit existed and did not fit the scale of version 2.
18. **Preservation subsample stratified.**
    - *First run:* a random 150-item dev subsample left about 12 items in one slice, so one flipped item crossed ε.
    - *Change:* the R3 check now uses 60 items per slice. The audit uses the full test split.
19. **Held-out NLL axis made relative.**
    - *First run:* ε = 0.05 was applied to rates and to NLL in nats alike. Edits were rejected because held-out NLL *improved* by more than 0.05 nats.
    - *Change:* the NLL axis is now a relative change (ΔNLL / NLL ≤ ε). The rule stays two-sided, as in the proposal.
20. **D_fail dev includes paraphrases.**
    - *Change:* the dev split now contains the validated failures **and** their passing paraphrases, as the proposal's H1→2 paraphrase set prescribes. The first version used originals only (9 items). Test-split paraphrases stay in the unseen-generalization set.

Changes 10–20 were all made on the dev side, before the frozen test split was ever scored.
- The audit (E07) was run once on the final configuration.
- The test numbers were not used to choose anything.
- Changes 17–20 were made after seeing that the repair loop rejected every edit. They are design repairs whose rationale is stated above, but they were still post hoc. Treat the kept edit's *dev* numbers as optimistic. The test split is the honest estimate.
