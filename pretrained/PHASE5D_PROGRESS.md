# Phase 5D progress

Recovered the clean Phase 5C worktree at `262761991500513ef79ac7775eb9438a9759c467`, the 58-test record, the persistent official checkpoint and the CPU Python 3.10 environment. The original checkout's unstaged `.gitignore` is preserved. No earlier benchmark, SAE, recovery or causal run is repeated.

Froze the separate [editing protocol](CONTROLLED_EDITING_PROTOCOL.md) before applying any parameter change. Durable run outputs will live below the original checkout's ignored `.cache/phase5d-results`. The selected natural reserve and newly declared controlled reserve will stay untouched.

- Replayed group 05 source and variant plus matched controls from the saved Phase 5B evidence. Audited all Phase 5C causal arithmetic and token positions. The observed negative specificity stands. [Audit](COMPONENT_SENSITIVITY_REPORT.md)
- Started cached-prefix sensitivity followed by six predeclared candidate trials. Each scored response and margin writes a content-hashed receipt. Rejected trials retain measured deltas, pass/fail evidence and exact rollback checks. Nothing from the new reserve is passed to the model.

## Resume commands

Use from the branch worktree. Keep the same ignored run directory to recover verified receipts. A fast Linux-filesystem copy of the official snapshot is equivalent when its SHA-256 and revision check out.

```bash
workspace="$(git rev-parse --path-format=absolute --git-common-dir)/.."
run="$workspace/.cache/phase5d-results"
py="$workspace/.cache/phase5b-venv/bin/python"
rev=31b70e2e869a7173562077fd711b654946d38674
ckpt="$workspace/.cache/phase5b-models/models--HuggingFaceTB--SmolLM2-1.7B-Instruct/snapshots/$rev"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$run"
for stage in sensitivity trials verification; do
  /usr/bin/time -f 'elapsed=%e peak_kib=%M' "$py" -m dystopian_wsp.repair.phase5d \
    "$stage" --checkpoint "$ckpt" --output "$run" >"$run/$stage.log" 2>&1 || break
done
```

- Sensitivity completed with 20 forwards, 207.15 s elapsed and 3,791.61 MiB peak RSS. Cached and full-context source margins agreed exactly for both tested projections. Block 12's measured small-difference slope agreed in sign with the gradient, and the small BF16 difference at block 23 was unresolved. Key-scaled full-context perturbations gave positive target sensitivity at both blocks; block 12 also reduced the supported-control margin. The six-model-edit screen is underway. All 61 tests passed, along with both offline contract validators in `.cache/phase5d-results/tests.log`.

- All six candidate trials finished. Full raw screen at `docs/phase5d/screening.json`. Trials 1–4 failed the free-text two-wording gate; trials 5 and 6 changed both wordings from green to Blue. All projection deltas replayed and restored exactly. Screening used 12 generations, 92 counted generation forwards and 24 additional margin forwards in 496.30 s at 4,284.07 MiB peak RSS. Full validation and the unchanged/random comparisons are underway. Passing the screen is insufficient for acceptance.

- Both screen-positive programs finished the frozen validation. Trial 6 failed the withheld-evidence control despite repairing the same-family paraphrase. Trial 5 passed all five validation prompts and the margin criteria. Its target behavior is accepted only within the controlled development experiment. The original validation paraphrase was ambiguous and remains ungraded in before/after summaries. The independent unchanged and matched-random arms are still running.

- Final four-arm verification completed. Trial 5 passed all seven development prompts, with two classified fail-to-pass transitions, four stable passes and one ungraded-to-pass case. Original, unchanged and norm-matched random reproduced all seven strings. The realized random mismatch was 0.008814%, and the before/restored projection checksum matched exactly. Validation and verification took 390.93 s at 4,729.56 MiB peak RSS. No reserve prompt was scored.
- Exported the lightweight trial, program, rubric, paired, runtime, exposure and figure artifacts. The export verified activation and delta lineage, raw decisions, distinct random hashes and magnitude tolerance. Exact command after the stages: `"$py" tools/phase5d_report.py --results "$run"`. Raw tensor and replay artifacts remain in the persistent ignored run store.
- Re-ran the verification stage against the completed artifact store. It reused cached responses and reconstructed all edit conditions, producing a byte-identical verification result. The resumed invocation took 48.77 s. The durable checksum receipt is `.cache/phase5d-results/resume.log`.
