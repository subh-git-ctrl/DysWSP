# Final file manifest

## Software ZIP

The sibling file `DystopianBench-WSP-Software.zip` contains only the committed source, configs, tests, documentation and lightweight experimental evidence. Its top-level project directory has a `SHA256SUMS` file for every payload member. A sibling `.zip.sha256` file verifies the whole archive.

| Evidence | Contents and primary locations |
| --- | --- |
| Environment and Phase 0L | `docs/local_probe/`, `ENVIRONMENT.md`, and the original hardware and selected-model reports. |
| Initial pilot and calibrations | `PILOT_REPORT.md`, `PILOT_V2_REPORT.md`, `CALIBRATION_REPORT.md`, `docs/pilot/`, `docs/calibration/`, and `docs/phase4c/`. |
| 135M formal study | `FINAL_RESULTS.json`, `FINAL_EXPERIMENT_REPORT.md`, and `docs/phase5/` with the 150 raw/scored responses, partitions and frozen manifest. |
| Stronger-model selection | `MODEL_COMPARISON.json` and `docs/model-selection/`, including the frozen 56-case panel and all four benchmark ledgers. |
| Natural discovery | `SAE_RESULTS.json`, `LATENT_SEARCH_RESULTS.json`, the separately labeled recovery/localization reports and `docs/phase5c/`. |
| Controlled editing | `WSP_EDIT_PROGRAMS.json`, `EDIT_TRIAL_RESULTS.json`, `docs/phase5d/`, and the independent verification reports. All six trials are covered. |
| Frozen held-out verification | `FINAL_HELDOUT_RESULTS.json`, `docs/phase5e/arms/`, its frozen manifest, exposure audit and eleven Phase 5E figures. |
| Packaging | `FINAL_REPRODUCTION_GUIDE.md`, `FINAL_PACKAGING.md`, `SUBMISSION_READINESS.md`, and the packaging/replay tools. |

## External artifact bundle

The original checkout retains `.cache/final-submission-artifacts`. `ARTIFACT_MANIFEST.json` records every payload file, byte count and SHA-256. `ARTIFACT_SHA256SUMS` is a compatible shell manifest. `EXCLUSIONS.json` identifies intentionally skipped duplicates, transient locks and model weights. Raw historic logs are retained locally and may contain local paths. The ZIP excludes those logs.

| Relative location | Durable evidence |
| --- | --- |
| `tracked-evidence/` | Frozen lightweight reports, prior/final arm ledgers, exposure manifests, tables and figures copied from Git. |
| `runs/phase5-formal/` | Original response and stage receipts, formal manifest, calibration and intervention references, selected tensors and saved logs. The original checkpoint weight file remains in the source cache. |
| `runs/phase5b-results/` | Four benchmark arms, generated responses and candidate likelihoods, actual mechanics receipts, official pins and captured logs. |
| `runs/phase5c-results/` | Position-aligned activations, SAE weights and training histories, latent proposals, recovery responses, causal score receipts and induced-control evidence. |
| `runs/phase5d-results/` | Candidate programs, all six exact FP64 deltas, direction tensors, screening/verification responses and BF16 integrity receipts. |
| `runs/phase5e-results/` | All 100 individual response receipts, exact historical realized random delta, all four complete ledgers and stage logs. |
| `checks/` | Packaging-time software output, copied-evidence audit, and independent tensor materialization receipts. |

`REQUIRED_EDIT_ARTIFACTS.sha256` identifies the six programs, directions, all six deltas and the historical random delta by exact path and hash. Trial 5 is `runs/phase5d-results/phase5c/editing/deltas/5.pt`. The archive does not depend on that tensor for the basic demonstration.

Historical scratch directories from the original Phase 4 pilot and calibration have not survived. The saved reports, raw response excerpts, prospective and perturbation ledgers, and copied Phase 5 references preserve the evidence that remains. The bundle does not claim a complete raw per-call archive of those earlier temporary runs.
