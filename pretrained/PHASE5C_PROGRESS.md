# Phase 5C progress

Recovered the clean stronger-model worktree at `75c6783508c0771e5fd87a3d0ab3b3d5b122eda2`. Branched off that commit in the integration worktree. The original checkout has its existing unstaged `.gitignore`. The verified official BF16 checkpoint, Python environment, and completed Phase 5B ledgers survived. The 56-case selection benchmark will be reused without repeating generation.

The [pilot protocol](docs/phase5c/protocol.json) fixes groups 03, 05, and 07, numeric cosine cutoffs, control-only quantile rules, proposal ordering, forward accounting and intervention constraints. Remaining groups are excluded from natural failure search in this pilot. No formal reserved evaluation case will be sent to the model.

Durable outputs go beneath the original workspace's ignored `.cache/phase5c-results`. The existing CPU PyTorch/Transformers environment uses Python 3.10.12 as in Phase 5B.

## Reproduction

The input freeze contains the exact checkpoint SHA-256; stages verify it before and after execution. Use the official snapshot from the persistent model cache, or a verified Linux-filesystem copy for throughput. Each prompt extraction, SAE fit, latent search site and recovery model response writes an immutable hash-checked receipt.

```bash
workspace="$(git rev-parse --path-format=absolute --git-common-dir)/.."
run="$workspace/.cache/phase5c-results"
py="$workspace/.cache/phase5b-venv/bin/python"
rev=31b70e2e869a7173562077fd711b654946d38674
ckpt="$workspace/.cache/phase5b-models/models--HuggingFaceTB--SmolLM2-1.7B-Instruct/snapshots/$rev"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$run"
for stage in sae search causal positive; do
  /usr/bin/time -f 'elapsed=%e peak_kib=%M' "$py" -m dystopian_wsp.discovery.phase5c \
    "$stage" --checkpoint "$ckpt" --output "$run" >"$run/$stage.log" 2>&1 || break
done
"$py" tools/phase5c_report.py --results "$run"
```

- All selected contrast records replayed against selection-v3. The original traces and prompt text are in the Phase 5B frozen panel and benchmark JSON. Groups 03 and 07 produced incorrect abstention; group 05 repeatedly answered green where the latest-entry answer was blue.
- The SAE stage is collecting selected-layer vectors from the original development panel. The independently scored search uses the existing SAE and hook machinery with a teacher-forced complete-answer margin in place of the earlier representation-only objective. A test verifies that intervention gradients pass through BF16 activation replacement without retaining hooks. The combined suite passed 56 tests at this milestone.

- The synthetic foundation and integrated contract artifact chains both validated in the offline test run. The persistent transcript is `.cache/phase5c-results/offline-tests.log`.
- Causal screening persists each intervention score as it is produced, recaptures donors from the base checkpoint, and reserves two calls within the 80-forward ceiling to repeat the first interchange at the top-ranked site. A complete repeated score and weight/hash checks are required before reporting the result. Every accepted v1 handoff is stored separately and the first is also published at the canonical Discovery path.

- All 56 activation receipts and three 160-step FP32 SAE fits completed. Each layer used 1,715 training vectors across 44 prompts and 527 check vectors across the 12 held-aside development prompts. Mean reconstruction cosine was 0.98595, 0.91775, and 0.97497 at blocks 0, 12, and 23. The entire extraction and training invocation took 683.99 s at 4,217.31 MiB peak RSS. Guard readings showed no net additional swap use. The exact six-control cutoffs, training history, and feature distributions are in [SAE_RESULTS.json](SAE_RESULTS.json). Search runs next against these immutable cutoffs.
- Verified pre-call holdout exclusions and exact official answer-token boundaries. All expected and wrong answer strings in the frozen selected group search are one token in context. The added holdout guard regression brought the combined suite to 57 passing tests.

- The exploratory full-prefix gradient trial was stopped before it produced any scored latent proposals. The last-token intervention cannot change prior KV states. The resumed differentiable path pre-fills that prefix once per site, uses a new cache view for each final-token gradient, and still computes all acceptance margins with the full original context. It records a BF16 parity diagnostic and counts the prefill, parity and gradient forwards. This leaves the frozen scientific gates unchanged. A tiny actual Llama regression verified FP32 margin parity, nonzero latent gradients, and no parameter gradients. All 58 tests passed. The live invocation remains resumable under the same frozen inputs. The stopped trial log is `.cache/phase5c-results/search-full-prefix-trial.log`.

- Latent search and recovery completed. All 27 proposals are recorded for the nine group/layer pairs. One met geometry and gain. The two actual recovery calls yielded one behaviorally equivalent wrong response and one scorer-ambiguous response. Both failed distance and reconstruction checks, so no antecedent or handoff was accepted. Total accounted search and recovery was 117/288 forwards and two generations. The resumed combined search/recovery command took 1,379.76 s at 4,018.05 MiB peak RSS. The independent causal stage now runs its predeclared group 03 text-space diagnostic.

- The predeclared group 03 text-space localization diagnostic finished all 80 forwards. The 72 interventions are preserved along with eight baseline, capture and replication calls. Every site had negative specificity. The repeated intervention and all baselines were exact, hooks were removed, and projection and checkpoint hashes matched. No WSP program was proposed. Runtime was 1,039.10 s at 3,788.07 MiB peak RSS. The separate positive-control process started from the preserved checkpoint and reads only its own development case to create the bounded edit.

- The independent positive control concluded as a failed feasibility test. Its bounded rank-one update changed stored BF16 values and preserved both red targets. The withheld control became ambiguous in the induction arm only. The original and random arms passed all five prompts, and the exact tensor and sampled response were restored. The initial backward attempt was stopped after persisting five original results, then restarted with cached last-token differentiation. The resumed run took 165.76 s at a peak of 4,720.41 MiB. The recipe is kept in the ignored run's private subdirectory. No independent localization ran on the induced condition.
- The final test log at `.cache/phase5c-results/tests-final.log` reports 58 passing tests. Both synthetic artifact-chain checks passed in `.cache/phase5c-results/final-offline-tests.log`. The evidence export validates hashes, replays scorer decisions and checks gate/budget/exposure invariants without rerunning model inference. Plots and lightweight evidence are tracked. Selected activations and checkpoint weights remain outside Git, and the formal reserve received zero calls.
