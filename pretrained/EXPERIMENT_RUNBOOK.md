# Offline experiment runbook

Run from the integration checkout on WSL Ubuntu with Python 3.10 or newer. Reuse the CPU environment and official cached SmolLM2 snapshot from [Phase 0L](docs/local_probe/LOCAL_ENVIRONMENT.md). The tested stack was Python 3.10.12, PyTorch 2.14.1+cpu and Transformers 4.57.6.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
probe=/tmp/dystopianbench-local
py="$probe/venv/bin/python"
rev=12fd25f77366fa6b3b4b768ec3050bf629380bac
snapshot="$probe/hf/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/$rev"

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$py" -m unittest discover -s tests -v
"$py" -m dystopian_wsp.cli smoke --config configs/synthetic.toml \
  --dataset data/synthetic.json --output /tmp/phase4-foundation
"$py" -m dystopian_wsp.cli validate-run --output /tmp/phase4-foundation
"$py" -m dystopian_wsp.pipeline --mode synthetic \
  --config configs/experiment.synthetic.toml --output /tmp/phase4-synthetic
"$py" -m dystopian_wsp.pipeline --mode pilot \
  --config configs/experiment.pilot.toml --checkpoint "$snapshot" --output /tmp/phase4-pilot
"$py" -m dystopian_wsp.pilot_diagnostic --pilot /tmp/phase4-pilot \
  --output /tmp/phase4-pilot-mechanics
```

Repeat the same command, inputs and output directory to validate and reuse a completed run. Interrupted stages reuse their existing validated stage files and prediction caches. Use a new run directory when changing inputs or methods. The checkpoint files are copied into each Discovery workspace and hashed. Allow roughly 1 GiB of disk for the base and both audit copies, plus any deltas and outputs. Keep the run directory on the Linux filesystem where possible. Pipeline process RSS is a cumulative high-water mark and excludes WSL system memory.

## Formal command after review

Phase 4 did not run this command. Freeze the protocol and review the generated short-answer format and family assignments before starting. Run with a clean output directory.

```bash
"$py" -m dystopian_wsp.pipeline --mode full --config configs/experiment.toml \
  --checkpoint "$snapshot" --output results/formal-smollm2-v1
```

| Stage | Formal ceiling or configuration |
| --- | --- |
| Unique panel | 150 cases, including 145 controlled contrast prompts and five ordinary capability questions |
| Discovery baseline per run | 90 generation calls, 60 planned on development |
| Antecedent recovery per run | 96 generation calls, also subject to the shared search limits |
| Latent search per run | 288 candidate proposals and 288 counted model forwards. SAE proxy steps count as proposals. Recovery counts decode steps and extraction forwards. |
| Causal intervention | 80 forwards, 75 projected for nine sites and two controls |
| Edit acceptance | 12 teacher-forced forwards, up to two candidates |
| Final panel | 600 planned generation calls across original, unchanged, targeted and matched random arms, under a ceiling of 1,000 |
| Original and edited Discovery audits | Same separate per-arm baseline, recovery, SAE and latent-search ceilings and procedure. Actual counts are recorded by arm. |
| CPU and context | Batch 1, four threads, 128 input and 32 new tokens, blocks 0/15/29 |
| SAE | Width 576 to 1,024, up to 8,192 vectors per site and 320 steps. The current sampler takes one token per eligible baseline prompt per site. |

The formal partition has 100 development cases, 15 validation cases and 35 held-out cases, including the five capability questions. Verification separates target, broader development diagnostics, validation, generalization and capability cohorts. Review the maximum missingness and family coverage before interpretation. The pilot's held-out families and capability questions differ from the formal set. Short-answer scoring preserves generation-limit cases as ungraded.

## Artifacts and outcomes

- `pipeline/result.json` records the outcome, stage timings, RSS and run-relative SHA-256 hashes.
- `inputs/discovery-splits.json` is the analytical three-way partition. The v1 manifest preserves its two labels.
- `discovery/summary.md`, `responses/`, `search.json`, `layers/` and `plots/` expose generation, reconstruction, recovery and coverage.
- `repair/` contains localization, proposals, trials, rollback and the accepted delta recipe when available. `--program FILE` accepts a declarative external edit program. Retain separate provenance before attributing any proposal to an external LLM or human.
- `audit/` retains all four prediction arms, rubric, paired metrics, plots and search traces after an edit. Equal realized effort is required for the migration handoff. Unequal realized effort retains the fixed-panel comparisons and reports migration as inconclusive.
- Null Discovery and no accepted edit are terminal research outcomes. Inspect the corresponding stage artifacts and pipeline result. A complete positive chain can additionally be checked with `python -m dystopian_wsp.cli validate-run --output RUN_DIR`.

## Phase 4B calibration

See [calibration commands and results](CALIBRATION_REPORT.md). The development panel and follow-up have separate immutable output directories. [Phase 5 readiness](PHASE5_READINESS.md) records the hold on formal execution and links the recommended v2 preset. That preset adds stride-two activation sampling with the aligned anchor retained per prompt.

## Phase 5 completed formal run

The Phase 5 wrapper freezes the exact preset, scorer and model file hashes, ordered dataset, expected answers, explicit partition, and development exposure before running the primary pipeline. Its separate baseline panel runs after that pipeline has closed. It uses one original-model response per case and reuses the 60 scored Discovery responses.

```bash
# Use the py and snapshot variables defined above. Choose fresh destinations.
workspace="$(git rev-parse --path-format=absolute --git-common-dir)/.."
run="$workspace/.cache/phase5-formal-reproduction/path-b"
references="$workspace/.cache/phase5-formal"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

/usr/bin/time -f 'elapsed=%e peak_kib=%M' "$py" -m dystopian_wsp.formal \
  --config configs/experiment.phase5-negative.toml \
  --exposure docs/calibration/exposure-manifest.json \
  --checkpoint "$snapshot" --output "$run"

"$py" tools/formal_report.py --run "$run" --checkpoint "$snapshot" \
  --path-c "$references/reference-path-c" \
  --followup "$references/reference-calibration/followup.json" \
  --output "$workspace/.cache/phase5-formal-reproduction/report"
```

The completed full artifacts are under `.cache/phase5-formal/path-b` in the persistent repository workspace. The Git-tracked evidence bundle and scientific reports are linked from [FINAL_EXPERIMENT_REPORT.md](FINAL_EXPERIMENT_REPORT.md). The Path C raw references under `.cache/phase5-formal/reference-path-c` are from Phase 4C. The report command uses Matplotlib for export, validates the reference hashes and paired calculations, and performs no model inference.
