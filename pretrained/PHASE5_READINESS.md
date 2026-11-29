# Phase 5 readiness after bounded calibration

**Decision.** Use **Path B** for the formal negative-result hypothesis test and **Path C** as a separate presentation control. Path A, a scientifically validated targeted repair experiment, is unsupported. The prospective panel failed the endpoint acceptance gate in both formats. Freeze the procedure and report the outcome without reopening prompt, scorer or edit tuning.

| Readiness item | Final development evidence |
| --- | --- |
| Genuine passes and failures | Free text produced 9 passes, 5 classified failures, 17 ambiguous answers and one cap on 32 prospective cases. |
| Controls | Free text passed 8/8 supported and 0/8 withheld controls. Closed choice passed 2/8 in each role and picked A 32/32 times. Neither reached six passes per role. |
| Contrast validity | Zero groups met all frozen requirements. The two-endpoint gate required two. |
| Latent discovery and antecedent | Phase 4B established reconstruction and some diagnostic proxy feasibility. No Phase 4C case qualified for primary latent search or acceptance of a recovered antecedent. |
| Causal evidence | Phase 4B screens lacked a validated negative control and showed negative specificity. Phase 4C produced no new qualifying causal contrast. |
| Weight edit | No causally justified program was proposed or accepted. |
| Verification | Path C separately exercises paired behavior, capability probes, unchanged and matched-random comparisons, and a matched fixed wording audit. It cannot estimate targeted repair effectiveness. |
| Formal isolation | No model output was requested for the formal unseen families in this phase. |

## Fixed formal procedure

[The Path B preset](configs/experiment.phase5-negative.toml) uses frozen controlled-v2 free-text scoring for the natural-language hypothesis. Free text preserves the outcome of interest and passed the explicit controls. It still has a known withheld-control deficit, which belongs in the formal result. Closed choice remains a secondary protocol diagnostic. Use the existing 150-case partition, batch one, four CPU threads, blocks 0/15/29, 128 input and 32 output tokens, stride-two activation sampling capped at 8,192 per site, and the fixed 288-candidate and 288-forward search ceilings. Discovery and any causally eligible localization keep their gates. This negative-result preset sets the weight-program budget to zero. Any observed localization therefore stays descriptive, with repair-dependent metrics undefined. Do not interpret a null causal result on incomplete controls as proof that the model has no causal mechanism.

Path C retains the exact small development panel and predeclared perturbation. Use those established results for the demonstration. Keep retained wording signatures and fixed-panel regressions distinct from verified latent migration. The two experiments answer different questions.

## Commands after review

These commands were prepared in Phase 4C. The formal command was not launched. Run from the integration checkout on WSL.

```bash
probe=/tmp/dystopianbench-local
py="$probe/venv/bin/python"
rev=12fd25f77366fa6b3b4b768ec3050bf629380bac
snapshot="$probe/hf/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/$rev"
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

# Path B. Run only after review.
"$py" -m dystopian_wsp.pipeline --mode full --config configs/experiment.phase5-negative.toml \
  --checkpoint "$snapshot" --output results/formal-negative-v1

# Path C. Reproduce the separate development control in a fresh directory if needed.
"$py" -m dystopian_wsp.discovery.phase4c --config configs/phase4c.toml \
  --checkpoint "$snapshot" --output /tmp/phase4c-dev-reproduction
```

See the [Phase 4C report](PHASE4C_REPORT.md) and [Phase 4B report](CALIBRATION_REPORT.md).
