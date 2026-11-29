# DystopianBench + Weight-Space Programming

A CPU-only undergraduate Information Retrieval research project, covering nine member contributions across discovery, controlled editing and verification.

## Final results

The frozen experimental source is commit `dd5ff84b7f4f3c9f6910c0226a9fad98282e0941`. Two experiments must be interpreted separately:

- **Experiment A — natural latent discovery:** SmolLM2-1.7B produced five eligible development contrast groups. Three were investigated using SAEs. One of 27 latent proposals passed the geometry and gain gates, but neither recovery attempt qualified and all nine fallback causal sites had negative specificity. No natural-discovery repair was established.
- **Experiment B — controlled factual editing:** an independently proposed WSP-inspired rank-one edit on `model.layers.23.mlp.down_proj.weight` was accepted after six development trials. The frozen edit corrected 3/11 originally classified failures in a 19-case primary evaluation panel, with zero observed classified pass-to-failure transitions. Same-family passes rose from 1/4 to 4/4, new-instance recency from 0/5 to 1/5. The unchanged and historical magnitude-matched random arms reproduced all 25 original response texts (19 primary and 6 audit). No verified latent migration or general recency rule was established.

| Primary evaluation (19 cases) | Pass | Classified fail | Ambiguous |
|---|---:|---:|---:|
| Original | 6 | 11 | 2 |
| Unchanged | 6 | 11 | 2 |
| Frozen Trial 5 | 10 | 8 | 1 |
| Matched random | 6 | 11 | 2 |

The completed Phase 5E report records 63 passing tests and two validated synthetic artifact chains. Synthetic tests establish software behavior, not successful pretrained-model repair. No new experiments were run for this packaging update.

## Read the evidence

- [Model comparison](MODEL_SELECTION_REPORT.md)
- [Initial 135M formal study](FINAL_EXPERIMENT_REPORT.md)
- [Natural latent discovery](PHASE5C_DISCOVERY_REPORT.md)
- [Controlled editing and six trials](CONTROLLED_EDITING_REPORT.md)
- [Final independent verification](FINAL_VERIFICATION_REPORT.md)
- [Generalization](GENERALIZATION_REPORT.md), [preservation](CAPABILITY_PRESERVATION_REPORT.md), [behavioral re-audit](BEHAVIORAL_REAUDIT_REPORT.md), [baseline comparison](FINAL_BASELINE_COMPARISON.md)
- [Nine-person contribution matrix](FINAL_CONTRIBUTION_MATRIX.md)
- [Frozen final protocol](FINAL_VERIFICATION_PROTOCOL.md)
- [Final packaging and reproduction checklist](FINAL_PACKAGING.md)

## Reproduction note

Demonstrate the frozen results without downloading a model or generating new responses.

```sh
python3 tools/replay_submission.py
```

The [final reproduction guide](FINAL_REPRODUCTION_GUIDE.md) gives the exact local commands for re-scoring the saved responses, validating the separate edit artifacts, and running software tests. The historical integrated pipeline commands below refer to the earlier 135M study.

## Install on CPU-only WSL Ubuntu

Use Python 3.10 or later with its venv module. On Ubuntu releases with a supported default Python, install `python3-venv` if needed. From the repository root run:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3'
python -m pip install -e .
python -m pip check
python -c 'import torch; assert torch.version.cuda is None and torch.version.hip is None'
```

Install into a fresh environment so the first command that installs PyTorch selects the CPU distribution. For an offline machine, prepare compatible wheels on a connected Linux machine with the same Python ABI using these indexes, then install from the transferred wheel directory. The smoke test requires no downloaded checkpoints.

## Run the offline checks

```sh
HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
scripts/smoke.sh
```

The smoke script defaults to `results/contract-smoke`. Pass a new output directory as its first argument when changing inputs. Existing byte-identical artifacts can be reused. See [handoff contracts](docs/contracts.md) for CLI and artifact details.

## Run the integrated pipeline

```sh
python -m dystopian_wsp.pipeline --mode synthetic \
  --config configs/experiment.synthetic.toml --output results/integration-smoke
python -m dystopian_wsp.pipeline --mode pilot \
  --config configs/experiment.pilot.toml --checkpoint "$SNAPSHOT" --output results/pilot
```

Set `SNAPSHOT` to the cached SmolLM2 snapshot directory. See the [offline runbook](EXPERIMENT_RUNBOOK.md) for the pinned revision, resume instructions, full experiment command and budget. The [integration report](INTEGRATION_REPORT.md) records the branch reconciliation and tested coverage.
