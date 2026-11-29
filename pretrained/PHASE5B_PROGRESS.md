# Phase 5B checkpoint and recovery log

| Item | Recovered state | Action |
| --- | --- | --- |
| Git | Original checkout still has its unstaged `.gitignore`. Stronger-model branch existed locally at Phase 5 commit `882f0b1`. The registered temporary worktree directory was absent. | Recreated tracked worktree files from the branch and reconnected its existing Git metadata. |
| Earlier experiments | Phase 5 evidence and the original model snapshot survived under `.cache/phase5-formal`. | Preserve them as the completed initial study. |
| Phase 5B benchmark | Frozen 56-case panel and complete SmolLM2-135M reference survived under `.cache/phase5b-results`. IDs and both response ledgers were cross-checked against the freeze. | Reuse the panel and reference. |
| Qwen 1.5B | The HTTP partial had 880,803,840 bytes. The Xet partial was separate and incomplete. There was no running job or completed Qwen benchmark. | Resume only the original HTTP partial and verify official size/SHA-256. |
| Environment | CPU PyTorch survived in the existing local Python environment. The temporary Transformers environment was gone. | Rebuild a persistent ignored venv that reuses CPU PyTorch. |
| Previous uncommitted work | Temporary source, tests, logs and precision records were absent. | Reconstruct the minimal adapter and scoring implementation from the recorded methods, replay saved scoring decisions, and run new tests. |

## Persistent paths

From the original checkout, `.cache/phase5b-models` stores checkpoint bytes, `.cache/phase5b-results` stores raw response receipts and benchmarks, and `.cache/phase5-formal` stores the previous study. The worktree is `/tmp/dystopian-phase4`. Git-tracked copies contain lightweight manifests and reports only.

The recovered freeze is [frozen-selection.json](docs/model-selection/frozen-selection.json). Only natural-language results that pass the frozen gate can qualify for the natural-failure experiment. Choice remains a distinct endpoint.

## Resumed execution

- Rebuilt `.cache/phase5b-venv` and reused CPU PyTorch using a site-packages path entry. The original weak-model weights are available at `.cache/phase5-formal/path-b/primary/checkpoints/original`.
- Qwen 1.5B resume uses the official revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The HTTP job logs to `.cache/phase5b-results/qwen25-download.log`. The file is promoted from `.incomplete` only after size 3,087,467,144 and SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee` match.
- Rebuilt the scoring/adapter runners and deterministic regressions. The persistent panel is the benchmark input, not regenerated code. The runner hashes per-case responses through the existing ArtifactStore receipts; repeating the same command reuses validated records. Throughput is computed from the stored generation timings, even after resume.
- Benchmark command, from the stronger-model worktree, using paths rooted at the original checkout:

```bash
workspace="$(git rev-parse --path-format=absolute --git-common-dir)/.."
r="$workspace/.cache/phase5b-results"
py="$workspace/.cache/phase5b-venv/bin/python"
rev=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
snap="$workspace/.cache/phase5b-models/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/$rev"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$py" -m dystopian_wsp.models.selection_probe --freeze "$r/frozen-selection.json" \
  --checkpoint "$snap" --model Qwen/Qwen2.5-1.5B-Instruct --dtype bf16 --mechanics --output "$r/qwen25-probe"
"$py" -m dystopian_wsp.discovery.model_selection --freeze "$r/frozen-selection.json" \
  --checkpoint "$snap" --model Qwen/Qwen2.5-1.5B-Instruct --revision "$rev" --dtype bf16 --output "$r/qwen25-1.5b"
```

Outstanding at recovery milestone: finish official download and run the stronger benchmark and probes, apply the frozen selection rule, evaluate later candidates if required, freeze the fresh future holdout, publish final readiness and evidence.

- The recovery milestone is on the remote stronger-model branch. The suite passed **51 tests** on the restored environment. Replayed all 56 saved free-text scores and validated 112 saved single-case cache receipts and choice rank identities. The authoritative test and replay logs are `.cache/phase5b-results/runtime-tests.log` and `.cache/phase5b-results/reference-validation.log`.
- Reserved 24 cases across three fresh families and verified empty family and normalized-text intersections. Their model-call count is zero. The committed exposure export will be refreshed when stronger-model results close.

- The resumed Qwen 1.5B HTTP transfer completed and matched the official SHA-256. The verified blob is linked into the pinned snapshot. The download output is durable in `.cache/phase5b-results/qwen25-download.log`. The native-BF16 mechanics and panel commands are running sequentially. New candidate downloads use `tools/acquire_selection_model.py` with the pinned config and persist official per-shard receipts.

- Qwen 1.5B native BF16 mechanics passed. Peak process RSS was 3,880.43 MiB and swap stayed completely free. It verified aligned activations at blocks 0/14/27, exact hook cleanup, a finite FP32 latent gradient, and exact low-precision weight replay/rollback. Mechanism output is `.cache/phase5b-results/qwen25-probe/bf16.json` and the [tracked probe](docs/model-selection/qwen25-mechanics.json).
- Reference precision probes completed at FP32/BF16/FP16. The 135M model produced 12.04, 8.06 and 6.17 tokens/s on the short precision sample. The 51-test rerun also passed. The Qwen full panel is now started in `.cache/phase5b-results/qwen25-1.5b` with per-case receipts.

- Real Qwen BF16 revealed a 1.20% post-rounding random-norm mismatch. The correction retains the existing 0.01% tolerance, using a deterministic scale and seeded sign-preserving tie-breaking dither only when necessary. The actual tensor replay reached 0.00394%. The full **52-test** suite passed afterward. The stronger benchmark is writing durable per-case receipts. A conditional sequential job starts Qwen3 only if Qwen 1.5B fails the gate, then SmolLM2-1.7B only if Qwen3 also fails. The 3B weights alone exceed the frozen process ceiling.

- Qwen 1.5B completed all 56 cases on both endpoints. Free text was 29 pass, 26 fail, one ambiguous, zero truncated. Eligible groups 02, 04, 06 and 10 passed the case-level gate. Supported controls were 6/12 and withheld controls 12/12, so the aggregate target failed. Full free-text throughput was 0.256 tokens/s, peak 3,476.79 MiB RSS, swap unchanged. The 56-case dual-endpoint command took 1,217.82 seconds with hashing/import. Closed choice was 30/56 with one eligible choice-only group. Raw output and the retained checkpoint receipt are in `.cache/phase5b-results/qwen25-1.5b`; the [tracked raw file](docs/model-selection/qwen25-benchmark.json) is a durable copy.
- After four supported failures made 9/12 mathematically impossible, the next checkpoint transfer began. This happened after the complete Qwen 1.5B download and without loading a second model. Qwen3 transfer logs are `.cache/phase5b-results/qwen3-early-download.log` and `qwen3-1.7b-download.log`. The conditional downstream benchmark uses official non-thinking templating. Earlier candidate results remain immutable.

- Remaining official download command with the same variables as above:

```bash
model=Qwen/Qwen3-1.7B
key=qwen3-1.7b
export PYTHONPATH=src
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=240 \
  "$py" tools/acquire_selection_model.py --model "$model" --config configs/phase5b-candidates.toml \
  --cache "$workspace/.cache/phase5b-models" --receipt "$r/$key-official.json"
```

  Then use the same `selection_probe` and `model_selection` commands with the Qwen3 pin in the candidate TOML and persistent per-model output directories. The benchmark automatically uses `enable_thinking=False` for Qwen3.

- Added a verified Qwen 1.5B [development profile](configs/phase5c-qwen25-development-profile.toml) as a fallback while the remaining comparison runs. Its real measured median generation latency was 7.84 s. No Phase 5C model calls were made. The Qwen3 download has one completed shard and a resumable large shard.

- Qwen3's pinned tokenizer files were already available while the large weight shard transferred. Offline, `enable_thinking=False` produced the expected empty thought preamble on all 56 choice prompts. The official tokenized prefix matched exactly and the 224 continuations were all one token. No model forward occurred in this check. [Tokenizer audit](docs/model-selection/qwen3-template-audit.json)

- The active Qwen3 transfer is the early download. A second Hub lock waiter was stopped before it read or wrote checkpoint bytes, avoiding duplicate checksumming. The continuation now waits for the official receipt, stages an ephemeral Linux-filesystem copy of the complete verified snapshot, and runs one model at a time. The authoritative files and all outcomes remain in the persistent cache. Its status is in `sequential-candidates.log`.

- Qwen3 completed download and verification, including both official per-shard SHA-256s. Its offline non-thinking BF16 mechanics probe passed (4,238.52 MiB peak RSS, 2,048-wide hidden states, blocks 0/14/27). The probe and official receipts are tracked. The full Qwen3 panel is running with persistent incremental receipts in `.cache/phase5b-results/qwen3-1.7b`. Its staged Linux copy can be rebuilt from the verified persistent snapshot if necessary.

- Qwen3 had 12 ungraded responses in its first 14 cases, making the frozen 80% free-text coverage target mathematically unattainable. The full Qwen3 benchmark remains in progress. Since both Qwen3 shards were already complete and no second model will be loaded, the final feasible candidate's download started. SmolLM2-1.7B is pinned at `31b70e2e869a7173562077fd711b654946d38674` and logs to `.cache/phase5b-results/smol-1.7b-early-download.log`. Use the same download/probe/benchmark commands shown above with `model=HuggingFaceTB/SmolLM2-1.7B` and `key=smol-1.7b` if resuming. The acquire helper serializes the transfer and initial verification behind a receipt lock, so the pending continuation can reuse the completed receipt without reading weights twice.

- Re-ran the complete 52-test suite, foundational synthetic smoke and artifact validator, and the integrated synthetic Discovery–Repair–Verification pipeline and artifact validator. All passed. Exact CLI commands follow the [experiment runbook](EXPERIMENT_RUNBOOK.md); the combined output is persisted at `.cache/phase5b-results/final-verification.log`. This is software verification. The prospective reserve was not used.

- Qwen3 finished 56/56 cases per endpoint. Free text was 17 pass, three fail, 15 ambiguous and 21 truncated. Supported controls were 4/12, withheld 1/12, and no free-text group was eligible. Closed choice was 22/56, with 45 A selections and one eligible choice-only group. The full command took 1,145.53 s at 3,852.18 MiB peak RSS, with unchanged swap. Token throughput was 2.611 tokens/s; per-case generation latency median was 10.35 s. The comparison figures and the exposure audit include Qwen3. Full inference receipts are in `.cache/phase5b-results/qwen3-1.7b`.
- SmolLM2-1.7B completed transfer and matched the published SHA-256 and size. Its verified durable snapshot and official receipt will be reused for the two sequential offline processes. No additional candidate download is pending.

- SmolLM2-1.7B loaded from the official BF16 snapshot. Its first mechanics probe passed the activation and hook code up to the weight test, where the conservative dense attenuation rounded to zero. The failed probe log was retained at `.cache/phase5b-results/smol-1.7b-mechanics.log`. The probe now uses a bounded rank-one row update when the dense attenuation would be a no-op. Both choices enforce the same realized limits, absolute L2 at most 1.0 and relative L2 at most 0.01. The new regression reproduces the BF16 zero rounding and checks exact rollback; all **53 tests** passed. This change affects only the engineering probe. Frozen scoring, prompts, and model-selection thresholds are unchanged.
- The primary SmolLM2-1.7B benchmark continued after the engineering probe's zero-edit check; it records incremental responses under `.cache/phase5b-results/smol-1.7b`. A fresh mechanics-only invocation is queued after the benchmark process finishes, using the existing pinned snapshot and the `selection_probe --mechanics` command above. The retry log is `.cache/phase5b-results/smol-1.7b-mechanics-rounded.log`. Only one model is loaded at a time.

- SmolLM2-1.7B completed the frozen 56-case panel at 00:18 local time, with 30 pass, 24 fail, two ambiguous and zero truncated. Supported controls 9/12, withheld 12/12, and five eligible groups met every frozen behavioral threshold. Closed choice was 26/56 and had four eligible groups on that separate endpoint. The benchmark used 3,818.94 MiB peak RSS, 0.897 tokens/s, and 961.46 s end-to-end. Both raw response ledgers and the updated plots are published. The isolated rounded-edit re-probe started after both benchmark endpoints completed.

- Final selected model is SmolLM2-1.7B-Instruct in native BF16. The follow-up probe passed exact mask alignment, ablation/interchange, hook cleanup, FP32 latent differentiation, nonzero rank-one BF16 update, exact delta replay and rollback. Peak probe RSS was 4,255.22 MiB over 159.30 seconds. The one-tensor random-control check matched the rounded norm with relative error 0.00006087 and yielded a distinct update. Durable logs are `.cache/phase5b-results/smol-1.7b-mechanics-rounded.log` and `.cache/phase5b-results/smol17-random-match.log`.
- Final evidence audit reproduced all 224 free-text scores and all 224 closed-choice rankings from the 448 hashed receipts. The replay log is `.cache/phase5b-results/final-ledger-validation.log`. Regenerate the comparative summary and figures from the worktree with:

```bash
"$py" tools/selection_report.py --results "$r" --output .
"$py" tools/selection_exposure.py --results "$r" --output docs/model-selection
```

- The selected Phase 5C development configuration and readiness assessment are tracked. The reserved 24 future cases have zero model calls and no normalized-text or family overlap. No formal stronger-model run or final packaging was started.
