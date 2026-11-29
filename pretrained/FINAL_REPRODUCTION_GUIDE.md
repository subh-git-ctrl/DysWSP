# Final reproduction guide

## Start with artifact replay

On the packaged WSL laptop, open the permanent `DystopianBench-WSP-Final` sibling checkout. A ZIP recipient can open the extracted `DystopianBench-WSP` directory instead. From either directory:

```bash
python3 tools/replay_submission.py
```

This standard-library command needs Python 3.10 or later. It checks the frozen predecessor hashes, the raw result versus every arm ledger, the intervention/restoration receipts, the aggregate counts, and paired transitions. It prints the reserve, supplement, full held-out and six-case re-audit results. It does not load a language model or need internet, Git, the external tensor bundle or Python packages. A typical demonstration takes seconds.

## Laptop paths

From the permanent Git worktree, the following resolves the actual retained cache, installed environment, and selected checkpoint on WSL. The original checkout and its unstaged change are preserved.

```bash
FINAL="$PWD"
ORIGINAL="$(realpath ../DystopianBench-WSP)"
ART="$ORIGINAL/.cache/final-submission-artifacts"
PY="$ORIGINAL/.cache/phase5b-venv/bin/python"
REV=31b70e2e869a7173562077fd711b654946d38674
SNAPSHOT="$ORIGINAL/.cache/phase5b-models/models--HuggingFaceTB--SmolLM2-1.7B-Instruct/snapshots/$REV"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

When using an extracted ZIP or a different machine, set `ART`, `PY`, and `SNAPSHOT` to the installed equivalents. The lightweight ZIP ships separately from the evidence directory. For transfer, copy `final-submission-artifacts` as a tree, preserving subdirectories and filenames. The exact-edit SHA manifest is relative to that tree.

## Replay scoring and verify the evidence bundle

```bash
"$PY" tools/replay_submission.py --scorer --artifacts "$ART"
(cd "$ART" && sha256sum -c "$FINAL/REQUIRED_EDIT_ARTIFACTS.sha256")
```

`--scorer` recomputes selection-v3 decisions and rubric records for the 100 final calls, plus saved free-text decisions from Phase 5 and Phase 5B. `--artifacts` additionally checks the complete external payload manifest and Phase 5C–5E references, including the saved tensors. For a shell-only check of all copied files:

```bash
(cd "$ART" && sha256sum -c ARTIFACT_SHA256SUMS)
```

## Check the exact edit with the official checkpoint

This optional command reads only the recorded projection and materializes the frozen intervention for a hash check. It performs zero inference. Point `CHECK` at a fresh local directory for an independent verification run.

```bash
CHECK="$ART/checks/tensor-materialization"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$PY" -m dystopian_wsp.evaluation.phase5e materialize \
  --source "$ART/runs/phase5d-results" --output "$CHECK" --checkpoint "$SNAPSHOT"
cmp "$CHECK/phase5e/random-delta.pt" "$ART/runs/phase5e-results/phase5e/random-delta.pt"
```

The later study requires the pinned official snapshot, native BF16 and the saved FP64 delta. The program, factors, realized norms, and exact historical hashes are in the tracked evidence. The checkpoint file is intentionally external to both the ZIP and the artifact copy. If the cache is moved, retain the official tokenizer, config and safetensors files alongside the revision directory. Earlier benchmark weights are external dependencies with recorded IDs and revisions.

## Run the software checks

From the project root in the same CPU environment:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CHECKS="$ART/checks"
"$PY" -m unittest discover -s tests -v
"$PY" -m dystopian_wsp.cli smoke --config configs/synthetic.toml \
  --dataset data/synthetic.json --output "$CHECKS/foundation"
"$PY" -m dystopian_wsp.cli validate-run --output "$CHECKS/foundation"
"$PY" -m dystopian_wsp.pipeline --mode synthetic \
  --config configs/experiment.synthetic.toml --output "$CHECKS/integration"
"$PY" -m dystopian_wsp.cli validate-run --output "$CHECKS/integration"
```

The software suite uses CPU fixtures. It does not run the frozen scientific experiment. For new installations, the [README](README.md) has CPU dependency installation instructions. Dependencies are external to the ZIP. Keep the pinned local environment or use equivalent wheels for exact low-precision tensor reconstruction. A model, accelerator, or dependency install is not needed for the basic replay.

## Verify or rebuild the software ZIP

From the permanent Git worktree:

```bash
ZIP="$(realpath ../DystopianBench-WSP-Software.zip)"
python3 tools/package_submission.py --verify "$ZIP"
```

After extraction, `sha256sum -c SHA256SUMS` verifies its source and evidence files. The external `.zip.sha256` sidecar verifies the archive itself. The builder can reproduce the ZIP from the committed packaging revision using `python3 tools/package_submission.py "$ZIP"`. It uses a tracked-file archive and does not collect workspace caches, model weights, virtual environments, or local logs.
