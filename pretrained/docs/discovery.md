# Discovery for Persons 1–3

## Run on the WSL laptop

Use the offline snapshot for SmolLM2-135M-Instruct at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Point `--checkpoint` at the snapshot directory containing the safetensors, config and tokenizer files. Use a new run directory when freezing different inputs. The runner copies the checkpoint into the run directory and hashes its files. Supply a trusted snapshot path because the declared revision alone does not authenticate the snapshot's origin.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m dystopian_wsp.discovery.run \
  --config configs/discovery-model.toml --settings configs/discovery.toml \
  --checkpoint /path/to/12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --output results/discovery-smollm2-v1
```

For the scripted offline fixture and full contract smoke test, run the following commands from the repository root.

```bash
python -m unittest discover -s tests -v
python -m dystopian_wsp.discovery.run --config configs/synthetic.toml \
  --settings configs/discovery-fixture.toml --output results/discovery-fixture-v1
python -m dystopian_wsp.cli smoke --config configs/synthetic.toml \
  --dataset data/synthetic.json --output results/foundation-smoke-v1
python -m dystopian_wsp.cli validate-run --output results/foundation-smoke-v1
```

## Proposed Method

- **Person 1.** `axioms.py` generates 150 controlled prompts in eight families by default. Each contrast group freezes a source, two rewordings, an explicit-evidence control and a withheld-evidence control. Families are disjoint across development, validation and held-out. The shared v1 manifest represents validation families using its development label. Use `inputs/discovery-splits.json` as the authoritative three-way partition when deciding eligibility. Discovery performs inference, fits SAEs and selects handoffs using the analytical development split only. With the shipped settings that gives 120 development, 15 validation and 15 held-out prompts. The baseline grades the source and both controls of each development group. Recovery grades alternate wording on demand. `scoring.py` exports exact-answer scoring for verification. It preserves normalized invalid responses and distinguishes semantic errors, output-format errors and ungraded truncation. A context that exceeds the input cap is marked ungraded before model generation.
- **Person 2.** `backend.py` uses the official tokenizer chat template for both decoding and extraction. Inference uses CPU FP32, one prompt per generation, greedy decoding and a hard token cap. The Phase 0 adapter hooks selected decoder blocks with `use_cache=False` for activations. By default `latent.py` trains one 576→1024→576 ReLU SAE per selected layer (0, 15, 29), using at most 320 optimizer steps and up to 8,192 activations per site. The runner collects a single configurable nonpadding position per prompt, indexed from the end of the formatted sequence. The training objective combines hidden-space MSE and mean absolute latent activation. Search takes bounded projected gradient steps in code space to increase alignment of the decoded vector with the observed failure-minus-controls direction. It records displacement, proxy gain, nearest development activation distance, and encode–decode consistency error. The resulting feature ranking compares the terminal code and original code with passing controls from the same group. These empirical checks are proximity proxies. The model's failure score and natural-language activation manifold are unverified at this stage.
- **Person 3.** `antecedents.py` searches two frozen, meaning-preserving alternate wordings. A recovery must reproduce the same semantic failure category and normalized wrong answer with both contrast controls passing. It must also meet the cosine, decoder-to-activation distance and reconstruction-error thresholds. The runner records attempts, rejection reasons and unrecovered cases. It uses the first accepted recovery in frozen group and layer order for the singular v1 handoff. The search uses a small discrete set of transformations with no token-level inversion. The v1 handoff's `t` is the recovered prompt's activation position. The source token position and both activation references are available in the search and layer artifacts.

The search candidate cap counts each latent proposal and discrete attempt. Search forward passes count each generated token and each recovery extraction, with up to 24 generation forwards and one activation forward reserved before starting an attempt. Baseline generation and SAE data extraction are outside this search-forward budget. The generation budget covers baseline and recovery calls. The default upper bound for comparing all 150 prompts once plus trying both transformations at all three sites for 24 development groups is 294 generation calls. The shipped 250-generation and 288-search-forward caps can stop exhaustive recovery. The trace records skipped sites and stop reasons. Validation and held-out comparisons belong to the downstream experiment and should be planned against their own frozen generation requirements.

## Inspect outputs and integrate

| Artifact | Contents |
| --- | --- |
| `manifest.json`, `inputs/` | Checkpoint/config hashes, dataset and families, analytical splits, settings and contrast groups |
| `discovery/baseline.json`, `discovery/responses/` | Raw response, normalized answer, expected answer, truncation flags and behavioral score |
| `discovery/layers/<layer>/` | Activation row/position metadata, hashed tensor caches, SAE weights, training history and reconstruction/sparsity statistics |
| `discovery/search.json`, `discovery/latents/` | Latent trace, feature ranks, terminal references, budget consumption, recovery metrics and rejection evidence |
| `discovery/handoff.json` | Version 1 record emitted when the run has a verified recovery |
| `discovery/summary.json`, `discovery/summary.md`, `discovery/plots/` | Outcome, provenance, budget use, reconstruction loss, sparsity, similarity and outcomes |

A null discovery has a complete summary and trace. Stop Repair for that run because there is no version 1 handoff. For a recovered case, resolve the IDs from the frozen dataset and treat the four handoff rubric values as Discovery proxies. The rationale flags normative sensitivity as unmeasured. Verification owns the final rubric. Resume with the same command and run directory. Cached stages verify artifact hashes, and an interrupted search stage restarts from the frozen baseline and SAE caches.

The shared compatibility changes enable Python 3.10 through a conditional TOML dependency and streaming SHA-256. The v1 schemas, main CLI and Phase 0 adapter interfaces retain their existing contracts.
