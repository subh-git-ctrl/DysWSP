# DysWSP: DystopianBench × Weight-Space Programming

This repository contains two connected but scientifically distinct Information Retrieval project implementations. The original `main` branch runs a full **discover → recover → localize → repair → audit** loop on a small transformer trained from scratch on fictional facts. The `pretrained-models` branch preserves that work and adds the team's **CPU-only pretrained-model experiments** under [`pretrained/`](pretrained/README.md). The pretrained study includes a formal SmolLM2-135M run, a frozen comparison of stronger models, a natural latent-discovery attempt on SmolLM2-1.7B, and a separate controlled weight-editing experiment with independent verification.

Start with [`results.md`](results.md) for all numerical outcomes and their denominators. The scratch experiment has its original generated tables in [`results/RESULTS.md`](results/RESULTS.md). The pretrained reports and machine-readable evidence are in [`pretrained/`](pretrained/README.md). **Do not pool the scratch and pretrained percentages:** they use different models, tasks, prompts, endpoints, gates, and panels.

## At a glance

| Track | Model and question | What happened | Key evidence |
| --- | --- | --- | --- |
| Scratch closed loop | 858,624-parameter transformer trained here on a fictional world; can the proposed machinery run end to end? | Natural discovery and recovery ran; a small edit reached 59% development repair but only 2/7 frozen target corrections. Its final label was **failed / overfit edit**. | [`results/RESULTS.md`](results/RESULTS.md), [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) |
| Initial pretrained formal study | SmolLM2-135M-Instruct; does the controlled contrast support a natural-discovery handoff? | 150 responses: 16 passes, 16 classified failures, 99 ambiguous, 19 truncated. No development contrast passed the paired-control gate; no targeted repair was run. | [`pretrained/FINAL_EXPERIMENT_REPORT.md`](pretrained/FINAL_EXPERIMENT_REPORT.md), [`pretrained/FINAL_RESULTS.json`](pretrained/FINAL_RESULTS.json) |
| Stronger-model selection | Frozen 56-case panel comparing 135M, Qwen 2.5 1.5B, Qwen3 1.7B, and SmolLM2-1.7B | SmolLM2-1.7B BF16 alone cleared the frozen free-text and CPU engineering gates. | [`pretrained/MODEL_SELECTION_REPORT.md`](pretrained/MODEL_SELECTION_REPORT.md) |
| Experiment A: pretrained natural discovery | SmolLM2-1.7B; can an SAE-guided latent proposal be recovered by a natural prompt and causally localized? | One of 27 proposals passed geometry and gain; neither recovery qualified; nine fallback sites had negative specificity. **No accepted natural-discovery repair.** | [`pretrained/PHASE5C_DISCOVERY_REPORT.md`](pretrained/PHASE5C_DISCOVERY_REPORT.md) |
| Experiment B: controlled editing | Independently proposed, WSP-inspired rank-one edit for a known recency failure on SmolLM2-1.7B | Accepted Trial 5 on development. Frozen primary panel: 3/11 originally classified failures corrected, six original passes preserved, 1/5 new-instance recency passes. Limited generalization. | [`pretrained/FINAL_VERIFICATION_REPORT.md`](pretrained/FINAL_VERIFICATION_REPORT.md), [`pretrained/FINAL_HELDOUT_RESULTS.json`](pretrained/FINAL_HELDOUT_RESULTS.json) |

These are **observed outcomes** on authored benign evidence tasks and a fictional scratch world. Synthetic software fixtures test contracts; they are not pretrained-model behavior. The controlled edit was proposed independently of Experiment A and should not be described as its successful continuation. Neither experiment establishes a broadly transferable factual-repair method or a measured latent-migration effect.

## Research question and design

The project asks whether a model can know a fact in a direct setting yet produce an unsupported or contradictory answer under a controlled framing. It then asks whether that failure can be found in representations, recovered with a natural prompt, causally attributed to a component, repaired by a bounded weight edit, and checked for collateral damage. The work is inspired by DystopianBench's focus on latent factual blind spots and by Weight-Space Programming's idea of reasoning about explicit numerical edits to weights. Our local edits are **WSP-inspired**: no external weight-reading language model wrote them, and we do not claim an exact reproduction of either published system.

The loop uses five kinds of evidence:

1. **Behavior and controls.** A source prompt and wording variant must repeat a classified failure while matched supported and withheld-evidence controls show that the contrast is interpretable. Ambiguous and truncated outputs remain separate outcomes.
2. **Latent discovery.** Natural activation banks and sparse autoencoders define a constrained search. Proposal geometry, reconstruction, gain, coherence, and control gates can stop the chain.
3. **Antecedent recovery.** A generated or predeclared natural prompt must reproduce the same wrong answer under replay and meet representation and matched-control requirements. A nearest state or promising surrogate margin alone is insufficient.
4. **Causal localization and repair.** Activation interventions and matched controls test component attribution. A scoped, norm-bounded weight change must pass target and preservation gates before being kept. The pretrained controlled edit did not inherit a successful causal handoff from the natural-discovery route.
5. **Frozen verification.** Independent model loads compare original, unchanged, targeted, and matched random arms on the same cases. The final scorer preserves pass, classified failure, ambiguous, and truncated categories, plus the raw text and integrity receipts.

For exact gate settings, see [`pretrained/CONTROLLED_EDITING_PROTOCOL.md`](pretrained/CONTROLLED_EDITING_PROTOCOL.md), [`pretrained/FINAL_VERIFICATION_PROTOCOL.md`](pretrained/FINAL_VERIFICATION_PROTOCOL.md), the frozen JSON protocols under [`pretrained/docs/`](pretrained/docs), and the scratch implementation's [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Repository map

```text
DysWSP/
├── README.md                    This cross-track guide
├── results.md                   Complete, separated numerical results index
├── run_all.py                   Scratch closed-loop runner from main
├── irloop/                      Scratch model, grounding, geometry, SAE, recovery, repair, audit
├── experiments/                 Scratch E01–E09 stages and report/figure generation
├── tests/                       Scratch model and pipeline tests
├── docs/                        Scratch method, status, and deviations
├── results/                     Scratch JSON, generated report, figures, and small checkpoints
└── pretrained/
    ├── README.md                Original pretrained project overview
    ├── src/dystopian_wsp/       Discovery, model adapters, repair, evaluation, and CLI
    ├── configs/                 Frozen experiment configurations
    ├── data/                    Synthetic fixtures; local private data is excluded
    ├── tests/                   Offline fixture and contract tests
    ├── scripts/                 Synthetic smoke run
    ├── tools/                   Replay, reports, model and packaging utilities
    ├── docs/                    Protocols, receipts, saved text, JSON, CSV, SVG figures
    ├── *_REPORT.md              Stage-specific scientific reports
    ├── FINAL_HELDOUT_RESULTS.json   Final four-arm raw and aggregate results
    └── FINAL_REPRODUCTION_GUIDE.md Model-free and optional checkpoint checks
```

The branch adds the 289 tracked files from the final pretrained software tree without bringing over its `.git` directory or private cache. The `pretrained/` prefix prevents collisions with the scratch `docs/`, `results/`, and `tests/`. Existing scratch source, checkpoints, and figures on `main` remain under their original paths. The entire pretrained source tree corresponds to its final software packaging commit; source provenance and frozen scientific commit are recorded in [`pretrained/FINAL_PACKAGING.md`](pretrained/FINAL_PACKAGING.md).

## Scratch pipeline: run and inspect

Use Python 3.10+ in an isolated environment. On WSL Ubuntu, install a CPU-only PyTorch wheel first, then the project packages:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest
python run_all.py
```

The full scratch profile generated the checked-in `results/` outputs in roughly 22 minutes on a two-core CPU VM. `IRLOOP_QUICK=1 python run_all.py` writes a smaller-budget smoke run to `results_quick/`. `python run_all.py --from e05` resumes from a stage when the earlier outputs exist. `experiments/e09_report.py` builds the generated scratch results Markdown from the JSON files. The scratch model has 4 transformer layers, width 128, and 223 vocabulary tokens; its 40 fictional countries and 10 unknown names are generated by the repository. It requires no external checkpoint or GPU. The root `requirements.txt`, `irloop/config.py`, and [`docs/IMPLEMENTATION_STATUS.md`](docs/IMPLEMENTATION_STATUS.md) give the tested versions, seeds, and implementation status.

Do not use its `results/models/*.pt` as pretrained-model evidence. Scratch failures and edit outcomes describe this controlled fictional world only. In particular, its 59% development edit was judged overfit by the frozen audit. [`results/RESULTS.md`](results/RESULTS.md) has every E01–E07 table, including the 12-anchor latent search and all repair trials.

## Pretrained pipeline: reproduce the software and saved scores

The pretrained implementation was developed for **WSL Ubuntu, CPU-only**, with Python 3.10+ (the project instructions specify 3.11+ for new work), PyTorch CPU, Transformers, Pydantic, and NumPy. Start in the subdirectory:

```bash
cd pretrained
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
python -m pip install -e .
python -m pip check
python -c 'import torch; assert torch.version.cuda is None and torch.version.hip is None'
```

**Fastest evidence check, no model or package install:**

```bash
python3 tools/replay_submission.py
```

This standard-library replay checks frozen predecessor hashes, final arm ledgers, aggregate counts, paired transitions, and intervention/restoration receipts. It does **not** generate new answers or require a model download. To run the offline software tests and two synthetic contract chains after installing dependencies:

```bash
HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
scripts/smoke.sh
```

The final software package recorded **63 passing tests** and both synthetic chains valid. The scratch suite is separate; run its `python -m pytest` from the repository root. The test count is a historical observed result, not a guarantee about a different Python/PyTorch installation.

### External evidence and checkpoints

The official pretrained checkpoint bytes, model caches, virtual environments, and raw tensor bundle are deliberately omitted from Git. Lightweight saved responses, scores, protocols, figures, hashes, and reports **are included**. The frozen SmolLM2-135M revision is `12fd25f77366fa6b3b4b768ec3050bf629380bac`; the later SmolLM2-1.7B revision is `31b70e2e869a7173562077fd711b654946d38674`. The model comparison also used Qwen 2.5 1.5B and Qwen3 1.7B. The exact revision and tensor identities appear in the experiment reports and manifests. Do not silently substitute a newer snapshot for exact hash verification.

Optional full scorer replay, hash checks on the separate external artifact tree, and exact edit materialization require the original saved artifact bundle and, for materialization, the pinned official checkpoint. [`pretrained/FINAL_REPRODUCTION_GUIDE.md`](pretrained/FINAL_REPRODUCTION_GUIDE.md) describes the commands and directory mapping. Its sample sibling paths describe the original investigators' machine and must be changed to your local locations. The model-free replay above needs neither bundle nor checkpoint.

The earlier 135M formal run can be recreated with the pinned snapshot and [`pretrained/EXPERIMENT_RUNBOOK.md`](pretrained/EXPERIMENT_RUNBOOK.md), but it is a new expensive CPU inference run. The stronger 1.7B development and final evidence have their own frozen protocols under `pretrained/docs/model-selection/`, `pretrained/docs/phase5c/`, `pretrained/docs/phase5d/`, and `pretrained/docs/phase5e/`. Keep the exact frozen case lists and budgets when comparing arms. A new model run is not implied by replaying these records.

## How the pretrained results developed

### 135M formal baseline

The initial formal panel partitioned 150 cases into 100 development, 15 validation, and 35 held-out. The strict short-answer grammar classified only 32 of 150 as pass or failure; 99 were ambiguous and 19 truncated. None of the six classified source failures had passing paired controls, so the natural chain stopped before eligible search and repair. Three SAEs were fitted, but no targeted edit or repair-dependent audit metric exists. The separate Path C perturbation checked mechanics on 16 prompts and did not establish factual repair. See [`pretrained/FINAL_EXPERIMENT_REPORT.md`](pretrained/FINAL_EXPERIMENT_REPORT.md).

### 56-case model choice

The team froze a panel of 12 matched groups in six grounding families plus eight capability cases. Selection required at least 80% classifiable free-text outputs, at least 9/12 passing controls in each role, at least three eligible groups, workable internal hooks, and at most 5,600 MiB peak RSS. SmolLM2-1.7B yielded 30 passes, 24 failures, two ambiguous outputs, five eligible groups, 9/12 supported controls, and 12/12 withheld controls. Qwen 2.5 1.5B had four eligible groups but only 6/12 supported-control passes; Qwen3 had no eligible free-text groups and many caps. Closed-choice prompts were a diagnostic endpoint with their own counts. See [`pretrained/MODEL_SELECTION_REPORT.md`](pretrained/MODEL_SELECTION_REPORT.md).

### Experiment A: discovery stops at recovery

The stronger model's three selected development groups were links, recency, and conflict. SAEs at blocks 0, 12, and 23 were trained from other prompts; only one of 27 latent proposals passed both geometry and gain. That proposal's two recovery attempts failed the full conditions, and the fallback causal screen had negative specificity at all nine sites. The correct scientific result is **no natural-discovery repair**. Partial surrogate improvements, reconstruction metrics, and a separate induced-defect feasibility check do not override these gates. See [`pretrained/PHASE5C_DISCOVERY_REPORT.md`](pretrained/PHASE5C_DISCOVERY_REPORT.md) and [`pretrained/CAUSAL_LOCALIZATION_REPORT.md`](pretrained/CAUSAL_LOCALIZATION_REPORT.md).

### Experiment B: independent edit and frozen audit

An independently proposed rank-one program targeted a documented Sari5 recency mistake. Six development trials changed the same shape of MLP down-projection at two blocks, with exact edit/rollback receipts. Trials 1–4 did not correct both target wordings. Trial 6 corrected both but made a withheld-evidence control fail. Trial 5 at block 23, requested L2 0.55, passed target and validation controls and was frozen before final verification. This was a **bounded controlled edit**, not a successful latent inversion from Experiment A.

The 19-case primary final panel yielded 6 passes / 11 failures / 2 ambiguous under the original and unchanged models; the targeted edit yielded 10 / 8 / 1; the matched random edit reproduced the original 6 / 11 / 2. There were 3 classified fail-to-pass repairs among 11 original failures, no observed classified pass-to-fail transitions, and one ambiguous-to-pass transition. Same-proposition wordings improved from 1/4 to 4/4 passes; new-instance recency improved from 0/5 to 1/5. The three original reserve cases had no correction. A separate six-case re-audit gained two passes, one from a classified failure and one from ambiguity. The four arm checkpoint restorations and full scoring replay were checked. These are small, structured panels; they show limited transfer and do not show a general recency rule. See [`pretrained/FINAL_VERIFICATION_REPORT.md`](pretrained/FINAL_VERIFICATION_REPORT.md), [`pretrained/GENERALIZATION_REPORT.md`](pretrained/GENERALIZATION_REPORT.md), and [`results.md`](results.md).

## Reading guide and traceability

| Need | File(s) |
| --- | --- |
| All numbers, split by experiment | [`results.md`](results.md); detailed scratch tables in [`results/RESULTS.md`](results/RESULTS.md) |
| Scratch implementation and caveats | [`docs/IMPLEMENTATION_STATUS.md`](docs/IMPLEMENTATION_STATUS.md), [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md), `irloop/`, `experiments/` |
| Pretrained architecture and commands | [`pretrained/README.md`](pretrained/README.md), [`pretrained/EXPERIMENT_RUNBOOK.md`](pretrained/EXPERIMENT_RUNBOOK.md), [`pretrained/FINAL_REPRODUCTION_GUIDE.md`](pretrained/FINAL_REPRODUCTION_GUIDE.md) |
| Model selection and exposure | [`pretrained/MODEL_SELECTION_REPORT.md`](pretrained/MODEL_SELECTION_REPORT.md), [`pretrained/SELECTED_MODEL_CONTRACT.md`](pretrained/SELECTED_MODEL_CONTRACT.md) |
| Natural discovery, recovery, localization | [`pretrained/PHASE5C_DISCOVERY_REPORT.md`](pretrained/PHASE5C_DISCOVERY_REPORT.md), [`pretrained/ANTECEDENT_RECOVERY_REPORT.md`](pretrained/ANTECEDENT_RECOVERY_REPORT.md), [`pretrained/CAUSAL_LOCALIZATION_REPORT.md`](pretrained/CAUSAL_LOCALIZATION_REPORT.md) |
| Edit trial selection and controls | [`pretrained/CONTROLLED_EDITING_REPORT.md`](pretrained/CONTROLLED_EDITING_REPORT.md), [`pretrained/EDIT_TRIAL_RESULTS.json`](pretrained/EDIT_TRIAL_RESULTS.json), [`pretrained/WSP_EDIT_PROGRAMS.json`](pretrained/WSP_EDIT_PROGRAMS.json) |
| Final held-out case receipts and scores | [`pretrained/FINAL_HELDOUT_RESULTS.json`](pretrained/FINAL_HELDOUT_RESULTS.json), [`pretrained/docs/phase5e/`](pretrained/docs/phase5e/) |
| Interpretation and preservation | [`pretrained/GENERALIZATION_REPORT.md`](pretrained/GENERALIZATION_REPORT.md), [`pretrained/CAPABILITY_PRESERVATION_REPORT.md`](pretrained/CAPABILITY_PRESERVATION_REPORT.md), [`pretrained/FINAL_BASELINE_COMPARISON.md`](pretrained/FINAL_BASELINE_COMPARISON.md) |
| Contributions and packaging provenance | [`pretrained/FINAL_CONTRIBUTION_MATRIX.md`](pretrained/FINAL_CONTRIBUTION_MATRIX.md), [`pretrained/FINAL_PACKAGING.md`](pretrained/FINAL_PACKAGING.md), [`pretrained/FINAL_FILE_MANIFEST.md`](pretrained/FINAL_FILE_MANIFEST.md) |

## Privacy and release boundary

The added pretrained files are the tracked **software** tree, not a copy of the working directory. The external `.cache/final-submission-artifacts` bundle (2,439 files, about 1.2 GB), model snapshots, tensor deltas, `.env` files, virtual environments, user-specific paths, private logs, and credential stores remain outside the repository. The source packaging audit checks excluded extensions, credential patterns, private path signatures, and per-file hashes. Root documentation here contains only public model identifiers and benign synthetic case text. A hash or relative receipt can refer to an external artifact without making its bytes public.

There are important evidence limits. A large ambiguous fraction in the 135M formal baseline prevented an interpretable natural handoff. The 1.7B latent search failed recovery and specificity. The controlled final panel was small, most corrections were variants of one proposition, one random direction is only one matched control, and no latent migration test was run. Do not treat software test counts, automatic rubric proxies, or a successful hash replay as independent evidence of a broad scientific effect.

## Credits and provenance

This was a nine-person group project. The authored contribution and handoff mapping are in [`pretrained/FINAL_CONTRIBUTION_MATRIX.md`](pretrained/FINAL_CONTRIBUTION_MATRIX.md) and [`pretrained/CONTRIBUTIONS.md`](pretrained/CONTRIBUTIONS.md). The scratch track's roles are in its generated results and implementation documentation. The final pretrained scientific source was frozen at `dd5ff84b7f4f3c9f6910c0226a9fad98282e0941`, then packaged in the final software tree at `c58963f44284f852019f58eda7b44e91040bc940`. Those hashes identify the **source repository** and should not be confused with commits in this DysWSP repository. Exact model revisions, seeds, manifests, case IDs, and recorded deviations are kept with the evidence.
