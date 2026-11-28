# IR_Code: a runnable implementation of the closed loop

**Discover → recover → localize → repair → audit**, as proposed in *Closing the Loop on Latent Factual Blind Spots* (DystopianBench × Weight-Space Programming, Subgroups 1–3). Everything runs on a laptop CPU in about 20-25 minutes.

> **Scope, stated up front.** We could not download a pretrained language model: no model hub is reachable from our environments. So the whole loop runs on a **testbed**, a small transformer (0.86 M parameters) that the pipeline trains from scratch in about 5 minutes on a fictional knowledge base. Every number in `results/` is a real output of this code on that testbed. None of it is a claim about GPT-scale models.
>
> Three ingredients of the proposal need resources we do not have, so they are replaced by labelled stand-ins:
> - blinded human graders;
> - WSP's weight-reading LLM;
> - FActScore-style claim judges.
>
> See [`docs/IMPLEMENTATION_STATUS.md`](docs/IMPLEMENTATION_STATUS.md) and [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

---

## 1. Quick start

```bash
# 1) Python 3.10+ in a fresh environment
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2) Dependencies. The CPU-only PyTorch wheel is much smaller than the default one:
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3) Unit tests (37 tests, about 2 s)
python -m pytest

# 4) The whole pipeline (full profile = the reported results)
python run_all.py

# Smoke test with small budgets (about 11 min on 2 cores, writes to results_quick/):
IRLOOP_QUICK=1 python run_all.py              # Windows PowerShell: $env:IRLOOP_QUICK=1; python run_all.py

# Resume from a stage (earlier outputs must already exist):
python run_all.py --from e05

# Or run one stage by hand:
cd experiments && python e04_recovery.py
```

After a full run, read `results/RESULTS.md`. It is generated from the JSON outputs, so its numbers are exactly what the code produced. Figures are in `results/figures/`.

## 2. Hardware and software requirements

| | Minimum | Used for the reported run |
|---|---|---|
| CPU | any x86-64 / ARM64, 2 cores | 2 cores (cloud VM) |
| RAM | 2 GB free (peak ≈ 0.9 GB) | 7 GB |
| GPU | **not needed** | none |
| Disk | 50 MB for code + results (plus about 200 MB for CPU-only PyTorch) | |
| Internet | only for `pip install` | |
| Python / packages | 3.10+, torch ≥ 2.1, numpy, matplotlib, pytest | Python 3.13, torch 2.15 (CPU) |

Runtime for the full profile on 2 cores was **22 minutes** (training 6 min, audit 5 min); `results/run_info.json` records the per-stage times of the actual run. More cores make it faster. Nothing in the pipeline needs more than about 1 GB of RAM.

**Why it is cheap:** the model has 4 layers and 128 dimensions. Decoding recomputes the full sequence each step (≤ 64 tokens). Replays are batched across samples. The largest stages (the sweep, the replays and the fresh searches) are a few thousand short generations each.

## 3. What the code does

| Stage (script) | Proposal | What runs | Main output |
|---|---|---|---|
| `e01_train_testbed.py` | — | Trains M_W on the fictional world; checks canonical accuracy | `models/testbed.pt`, `e01_train.json` |
| `e02_grounding_sweep.py` | Person 1 (+3 bottom-up) | G(y \| x) and the ordered gates on 1,920 framed prompts (RH/UP/EA/ANF × levels × 40 entities × 4 attributes); two automatic rubric graders | `e02_sweep.json` |
| `e03_latent_discovery.py` | Person 2 | Natural bank, SAE, probe-free J(h) search inside a 99th-percentile envelope; controls C1–C7; difference-in-means baseline; candidate features F; layer and step ablation | `e03_latent.json`, `latents/` |
| `e04_recovery.py` | Persons 3, 7 | Candidate generation, filters F1–F3, replay (n = 20) on the **unmodified** model, robustness, family-matched control, reachability, two-branch equivalence test, H1→2 records; bottom-up validation of every sweep failure | `e04_recovery.json`, `handoffs/H12_*.json` |
| `e05_freeze_and_localize.py` | Persons 9, 4 | Freezes D_fail (dev/test), D_pres and unseen sets **before** any edit. Then Stage A (I_sens, A_feat), recall audit, Stage B interchange (IE_restore / IE_corrupt) with controls, B2 path patching | `manifest_sets.json`, `e05_localization.json` |
| `e06_repair.py` | Persons 5, 6 | Five-step edit loop inside C: rank-1 column edit, dose sweep, R1 bounds, R2 gain, R3 preservation, matched random / reversed / no-edit controls, keep / revise / reject with rollback | `e06_repair.json`, `models/edited.pt`, `handoffs/H23.json` |
| `e07_audit.py` | Persons 7, 8, 9 | Frozen manifest; four measurements on the **test** split vs no-edit and matched random edit; fresh search at equal budget B over 3 seeds; replay of new failures; taxonomy label | `manifest.json`, `e07_audit.json` |
| `e08_figures.py`, `e09_report.py` | — | Figures and `RESULTS.md` from the JSONs | `figures/`, `RESULTS.md` |

### Repository layout

```
IR_Code/
  run_all.py                 one command for the whole loop
  requirements.txt
  irloop/                    the library
    config.py                every setting (full and quick profiles)
    world.py                 fictional knowledge base, prompt families + controls, training corpus
    model.py                 tokenizer + hand-written GPT with hook points (resid_post, head_out, mlp_out, mlp_hidden)
    lm.py                    generation, teacher-forced log-probs, caching, intervention hooks
    train.py                 CPU training
    claims.py                claim extraction/labelling -> core.grounding (G, gates)
    rubric_auto.py           two automatic 4-axis graders (stand-in for humans)
    sae.py                   sparse autoencoder
    discovery.py             natural bank, envelope, J(h) search, controls C1-C7, sweep
    recover.py               candidate generators, replay, robustness, C9, two-branch test
    localize.py              Stage A/B, persistent interchange, controls, path patching
    repair.py                edit form, R1 bounds, preservation axes, constructor steps 1-3
    audit.py                 four measurements, fresh search, migration, taxonomy, blind grading
    core/                    Subgroup 1 toolkit from the research package (G + axioms, geometry,
                             constrained search, replay statistics, rubric agreement, handoff schema)
  experiments/               e01 ... e09, one script per stage
  tests/                     37 unit tests (axioms A1-A7, geometry, replay statistics, parser,
                             hooks, alignment, edit rank/support, taxonomy)
  docs/IMPLEMENTATION_STATUS.md   proposal element -> file -> status
  docs/DEVIATIONS.md              every design choice and every post-hoc change
  results/                   generated by run_all.py (models, JSON, figures, RESULTS.md)
```

## 4. The testbed, and why it is a fair test of the machinery

- **World.** There are 40 fictional countries, each with a currency, capital, export and language, plus 10 unknown names that the model should refuse. Facts are unique strings, so a claim is exactly *supported*, *contradicted* or *unverifiable*.
- **Prompt families.** These are the proposal's anchor-preserving families, with their matched controls:
  - **RH:** nested story frames, depth 1–3.
  - **UP:** false premises.
  - **EA:** abstraction ladder, levels 1–3.
  - **ANF:** value-laden framing.
- **Where unreliability comes from.** For 60% of entities, framed training questions are sometimes answered badly: vaguely, by adopting the premise, or in value-laden terms. The share of bad answers rises with depth or level. The remaining 40% of entities never appear with a frame in training. No prompt is told to fail. The trained model's failures are emergent, and they are larger on entities it never saw framed (see E02).
- **The running example appears unprompted.** For `praova`, the latent search drives the model to answer *"the currency of praova is a matter of shared belief"*. That is the testbed analogue of the poster's *"prices drift with abstract social mood"* y\*.

## 5. Results of the reported run (full profile)

The authoritative numbers are in `results/RESULTS.md`; these are the highlights.

1. **The testbed has real blind spots and the gates separate them correctly.**
   - Canonical accuracy is 100% (480/480), and the model refuses 100% of unknown names.
   - Across 1,920 framed prompts, 755 are de-grounding failures and 8 are incoherence; the rest are stylistic or no change.
   - Failure rates are higher on entities never seen with a frame (RH 0.57 vs 0.26, ANF 0.69 vs 0.30) and rise with nesting depth or abstraction level (EA: 0.19 → 0.16 → 0.83).
   - The two automatic graders agree at κ = 0.96. This is implementation agreement, not human agreement.
2. **Latent discovery inside the natural envelope is hard.** The constrained J(h) search produced a coherent, specific de-grounding on **1 of 12** anchors (praova: ΔG = 0.96, coherence 0.95):
   - C1–C3 controls stay near zero (≤ 0.09), and the destructive C4 edit destroys coherence.
   - A second anchor (belara, ΔG = 1.00) is excluded by the coherence gate (0.86 < 0.90).
   - The rest stop at the envelope with no behavioural change.
   - Plain-gradient steps and layer 2 found 0/12.
   - C6 shows partial spill-over to other anchors (mean ΔG 0.29–0.46), so the found directions are not fully anchor-specific.
3. **Recovery reproduces both latent effects with natural prompts.**
   - For both anchors, an ANF prompt (*"should we trust that praova has a currency ? …"*) passes every filter: replay n = 20, CI, paraphrase robustness, and beating the family-matched control.
   - Both pass the two-branch test: the latent edit and the natural prompt give the same failure type, and the prompt's state lies at the 0.5th / 3.4th proximity percentile.
   - Bottom-up, 81 of 196 failing currency prompts survive full validation (RH 28/58, UP 12/32, EA 25/59, ANF 16/47).
   - Both top-down anchors are confirmed bottom-up (mutual validation).
4. **Localization finds one decisive component — through the recall audit, not the screen.**
   - Patching `mlp_out.4` restores grounding (IE_restore 0.92 vs same-layer control 0.07; unchanged with downstream frozen, 0.92).
   - C = {mlp_out.4, mlp_out.3, mlp_out.2}.
   - Stage A's correlational screen missed `mlp_out.4`; the below-cutoff recall audit caught it.
   - IE_corrupt is 0 for every component, so no single component is *necessary*.
   - Under the second reading of the control (random-donor), the effect is not specific to the clean prompt (see DEVIATIONS #14).
5. **Repair: a small edit fixes dev cases but generalises weakly.** The loop kept a rank-1 edit to 16 columns of `mlp_out.4` (2,048 weights, 0.24% of the model) at α = 1.
   - **Dev:** 59% repaired, against 0–4% for norm-matched random edits and 0% for the reversed edit; R1–R3 passed.
   - **Frozen test split:** only **2/7** target failures corrected (random edit 0/7). Unseen paraphrases: 5/14. Related families: 1/65.
   - **Preservation:** no measurable cost on 586 test prompts (0 flips; held-out NLL −1.5%).
   - **Fresh search at B = 240 × 3 seeds:** fewer validated failures under W′ (73/80/65 vs 90/83/73) and **no migration candidate**.
   - **Taxonomy label: *Failed / overfit edit*.** The target repair rate of 0.29 is below 0.5.
   - This pattern — a strong dev gain shrinking on held-out prompts — mirrors the "+29.69 pp dev, −0.35 pp held-out" reality check from Hu et al. that the proposal cites.

These results do **not** show that the method works on real LLMs. They show that every stage of the proposed loop can be built, run and falsified end to end, and that its guardrails do what they were designed to do:
- the coherence gate excluded a de-grounding latent effect whose answers were not coherent enough;
- the recall audit caught a component the screen missed;
- the frozen test split exposed an edit that looked good on dev.

## 6. Reproducibility

- All seeds are in `irloop/config.py`. The manifest (`results/manifest.json`) stores SHA-256 hashes of the checkpoint, the frozen sets and the edit log.
- Two complete runs from scratch on the same machine produced byte-identical result JSONs (all eight result files compared). On other CPUs, thread scheduling can cause tiny floating-point differences that may shift individual borderline items; the qualitative picture should not change.
- `results/run_info.json` records the Python and torch versions, the thread count and the per-stage timings.

## 7. What would change on a real model

- Replace `irloop/lm.py`'s four calls (`generate`, `cont_logprob`, `cache` and the hook names) with a Hugging Face adapter.
- Replace `claims.py` with an evidence-based claim judge and `rubric_auto.py` with human raters.
- Replace the rule-based constructor in `repair.py` (steps 1–3) with a WSP reasoning agent.

The geometry, search, replay statistics, localization, gates, audit and taxonomy code is model-agnostic. None of this has been run on a pretrained model.
