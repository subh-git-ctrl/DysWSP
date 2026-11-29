# Phase 5E progress

Recovered the durable Phase 5D reports and exact Trial 5 FP64 delta from `.cache/phase5d-results`. Its old temporary integration worktree and Linux staging copy had disappeared. Created a fresh isolated WSL worktree from verified commit `b86f74aad2edd25eb1144044e76be95e837d936f`. The original checkout retains its unstaged `.gitignore`. The official model and persistent Python environment survived.

Froze three original reserved cases, sixteen supplemental cases and six re-audit prompts before new model outputs. The earlier 24-case natural reserve stays sealed. [Frozen protocol](FINAL_VERIFICATION_PROTOCOL.md)

## Resume

From the Phase 5E worktree, the durable artifacts are in `.cache/phase5e-results` under the original checkout. Each response has a hash-checked receipt. Use the same output directory to resume, and start at the first incomplete stage. A Linux-filesystem staging copy is optional; its revision directory and weight SHA-256 must match.

```bash
root="$(git rev-parse --path-format=absolute --git-common-dir)/../.cache"
out="$root/phase5e-results"
py="$root/phase5b-venv/bin/python"
rev=31b70e2e869a7173562077fd711b654946d38674
checkpoint="$root/phase5b-models/models--HuggingFaceTB--SmolLM2-1.7B-Instruct/snapshots/$rev"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for stage in materialize original unchanged targeted random; do
  /usr/bin/time -f 'elapsed=%e peak_kib=%M exit=%x' "$py" -m dystopian_wsp.evaluation.phase5e "$stage" \
    --source "$root/phase5d-results" --output "$out" --checkpoint "$checkpoint" >"$out/$stage.log" 2>&1 || break
done
"$py" tools/phase5e_report.py --results "$out"
```

- The exposure validator replayed untouched original-reserve records and checked all 25 frozen texts. Supplemental family reuse was limited to the declared target family. A partial disposable virtual-environment copy lacked its dependency path during preflight. The runner uses the intact persistent environment and a staged official checkpoint. No final response was produced by the failed environment preflight.

- Exact intervention preflight passed before inference. Replayed Trial 5's saved FP64 delta, independently materialized the rank-one factors, matched the original and edited hashes, and reconstructed the historical random BF16 bytes exactly. Persisted the realized random delta locally. The preflight took 34.34 s at 1,294.84 MiB peak RSS. The first independently loaded arm is now generating the frozen panel. [Materialization receipt](docs/phase5e/intervention-receipt.json)

- Original arm finished all 19 panel and six re-audit responses. The run took 455.81 s at 3,798.56 MiB peak RSS. Projection and checkpoint identity were verified after the arm. [Original response ledger](docs/phase5e/arms/original.json)
- All 63 tests passed in the persistent Python environment. The independent offline foundation and integrated synthetic artifact-chain validations passed. The saved transcript is `.cache/phase5e-results/tests.log`.

- The unchanged arm independently loaded the original checkpoint and completed all 25 calls in 479.97 s at 3,772.25 MiB peak RSS. All 25 response strings exactly matched the original arm. The targeted arm is now executing with the exact recorded Trial 5 tensor. [Unchanged ledger](docs/phase5e/arms/unchanged.json)

- Targeted arm finished all 25 calls in 497.27 s at 3,960.55 MiB peak RSS, using the exact Trial 5 hash and restoring the original projection exactly. The primary paired evidence has three classified fail-to-pass transitions and zero pass-to-failure transitions. All four Sari5 wordings passed; one of five new recency instances passed. Both withheld controls and the three originally passing capability cases were retained. The separately measured random arm is running. [Targeted ledger](docs/phase5e/arms/targeted.json)

- The matched random arm completed all 25 calls in 548.36 s at 3,988.06 MiB peak RSS. Its realized projection matched the historical random hash; it restored the official original projection exactly and reproduced all 25 original response strings. [Random ledger](docs/phase5e/arms/random.json)

- The completed-run exporter verified the 100 case receipts, recomputed each frozen score and rubric, confirmed all projection identities and restored hashes, and generated the contribution reports, figures and exposure audit. All 24 natural reserve cases remain untouched. Total measured stage runtime was 2,015.75 s and maximum peak RSS was 3,988.06 MiB. Final results include three classified corrections on the 19-case primary panel, limited transfer beyond the same Sari5 proposition, and no observed primary or audit pass-to-failure regression.
