# Subgroup 2 repair

## Run on the offline WSL checkpoint

Start with a fresh run directory populated by Discovery. Its version 1 handoff,
latent tensor, dataset, experiment configuration, manifest, and local model
files must be present, with references relative to the run directory. Place the
complete safetensors checkpoint and official tokenizer together in a
subdirectory such as `checkpoints/base` before freezing the manifest. Include
all files in that directory in the checkpoint reference.

Use `configs/repair.experiment.toml` as the shared-format experiment input
when creating the Discovery run. It pins the verified SmolLM2 revision and
sets layers 0, 15 and 29, batch size one, and a 128-token prompt limit.
The Repair settings use four CPU threads. The base checkpoint is loaded on
CPU and parameters are handled in FP32. Choose any additional development
capability prompts in `preservation_prompt_ids` and freeze the subgroup
settings before evaluating any proposals.

From the repository root with CPU dependencies installed in the Python
environment, run:

```sh
export PYTHONPATH=src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
RUN_DIR=results/local-smollm2-run
python -m dystopian_wsp.repair.run --output "$RUN_DIR" --config configs/repair.toml
MPLBACKEND=Agg python -m dystopian_wsp.repair.plots --output "$RUN_DIR" --figures /tmp/wsp-repair-figures
```

Plotting uses the optional `matplotlib` package. Supply a human-reviewed JSON
program by repeating `--program path/to/program.json` on the Repair command.
To inspect causal evidence before supplying a program, first use a settings
copy with `max_programs = 0` in a screening run. Use a fresh run directory
with the same frozen Discovery inputs when adding proposals. External programs
run before heuristics. The first proposal meeting all constraints is selected,
and subsequent proposals are logged as unevaluated. Identical invocations reuse
committed localization and trial records. Changed inputs require a new run.

## Person 4 · Causal localization

Repair validates the Discovery tensor metadata, prompt-family membership and
development split. It places the Discovery layer first and records the
activation ID, feature IDs and token position. Decoder blocks, attention
outputs and MLP outputs at the selected layers form the screening candidates.
Feature IDs anchor provenance. Interventions on individual SAE features and
individual attention heads are outside this implementation.

Discovery and Repair must use identical tokenization coordinates. In
particular, Discovery must supply `t` for the official user chat template with
the generation prompt added, without padding, after the frozen truncation.
The Phase 0 extraction helper tokenizes its input text directly, so the
integrated Discovery producer needs to render and tokenize consistently.
Version 1 does not report the producer's tokenization protocol, so this
alignment is an integration requirement. Repair rejects a position unavailable
in any matched prompt and assumes the same token index is meaningful across
the matched family.

Each site uses target and matched-control baselines, zero ablation in both
roles, control-to-target interchange, and the reverse target-to-control
interchange. Hooks modify only the specified output token and are removed on
success or exception. All comparisons use the same prompt, expected answer,
tokenization and scoring rule for a given receiver. With `use_cache=False`,
the scorer takes the geometric mean of the probabilities of the expected
answer tokens under teacher forcing. It supplies the answer token IDs as a
continuation after the chat prompt. The score tracks a reference answer and
does not measure semantic equivalence or the behavior of generated responses.
Answers longer than the configured 24-token limit are rejected. This stage
does not generate text.

Effects are after minus before, so a positive score means higher expected
answer probability. Selection requires a minimum mean target interchange
gain and a minimum specificity score. Specificity subtracts the largest
absolute reverse-control effect from the mean target gain. Negative and
inconclusive observations remain in the report. These are local intervention
effects for the supplied prompts and position.

Let S be the number of sites, M the number of matched controls, D the total
number of development prompts scored, and P the maximum number of edit
programs. The projected ceiling is `D + 4*S*M + P*D` forwards, with
`S + P` screened or edited candidates. With nine sites, one matched control,
two edit slots and no additional preservation prompts, Repair reserves 42
forwards. Both the Repair and manifest budgets apply. The runner reports the
required budget and exits before model loading when the comparisons exceed it.

## Person 5 · WSP-inspired weight edits

Programs are declarative JSON validated by `EditProgram`. For example, this
proposal can be used if the cited intervention and parameter appear in the
selected ranking:

```json
{
  "schema_version": 1,
  "program_id": "reviewed-mlp",
  "origin": "external",
  "rationale": "Test mild attenuation of the selected MLP output projection.",
  "operations": [
    {
      "operation": "scale",
      "parameter": "model.layers.15.mlp.down_proj.weight",
      "component_id": "layer-15-mlp",
      "intervention_id": "layer-15-mlp-interchange-target-control-01",
      "factor": 0.9975
    }
  ]
}
```

A `low_rank` operation uses the same three target and evidence fields and
supplies `left`, `right`, and `strength` instead of `factor`. For an
output-by-input matrix, the factor shapes are output-by-rank and rank-by-input.
The update is `strength * (left @ right)` before casting back to parameter
dtype. Editable attention and MLP targets are the output projection weights.
Block effects are screened but have no single declared parameter mapping.

The proposal interface supports programmatic reasoning by a human or external
coding assistant and runs locally. The built-in deterministic heuristic
tests attenuation factors on causally selected projections. The mapping and
heuristic are methodological approximations to WSP. No learned edit policy,
inference API or training loop is used.

Verification can use `matched_random_deltas(program, deltas, seed)` to generate
seeded directions with the same tensor scope and absolute L2 magnitude
before rounding. The low-rank path matches the nominal factor rank. The
scaling path uses a dense random direction. Verification owns the final
comparison and should measure the realized magnitude after applying the
random delta in model dtype under the frozen protocol.

## Person 6 · Constraints and rollback

The acceptance gate measures absolute and relative L2 change for each tensor
and globally across the targeted tensors. It rejects non-finite values,
over-budget steps, zero change, insufficient target gain and excessive
drops on any development control. Matched controls are always checked, and
additional capability prompts can be frozen in the configuration. Each
applied proposal is restored in memory and verified bitwise immediately after
its trial. The final selection is saved as an exact weight-delta recipe with
before and after tensor hashes.

| Artifact | Contents |
| --- | --- |
| `repair/inputs.json` | Frozen Repair settings, input digests, Discovery coordinates and projected cost |
| `repair/localization.json` | Screening scores, ablations, paired interchange, component ranking and baselines |
| `repair/programs.json` | External and deterministically generated candidate programs |
| `repair/trials/*.json` | Program parameters, measured norms, before/after scores, reasons and restoration evidence |
| `repair/decision.json` | Selection status, actual cumulative forward count and hashed trial references |
| `repair/delta-checkpoint.json` and `repair/deltas/` | Accepted reproducible edit and exact parameter hashes, when applicable |
| `repair/handoff.json` | Version 1 Repair handoff with the base and edited checkpoint references |

Use `dystopian_wsp.repair.checkpoint.reconstruct(store, handoff)` in Verification
to load the CPU adapter and verify the accepted recipe against the base.
A no-edit handoff uses the original reference as `W_prime` with empty
`delta_W`. Its decision artifact reports `no_acceptable_repair`. When
Discovery has no version 1 handoff, orchestration stops before launching
Repair. The full Phase 0 chain validator still expects all three handoffs.

## Offline checks and integration

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
PYTHONPATH=src python -m dystopian_wsp.cli smoke --config configs/synthetic.toml --dataset data/synthetic.json --output "$(mktemp -d)"
```

Executed · synthetic only. The Phase 0 fixture supplies the Discovery handoff.
Repair tests pair it with a locally initialized one-layer Llama and a
synthetic tokenizer. One test uses actual logits from this tiny model and
others use a controlled scorer to verify known acceptance and rollback cases.
Neither establishes pretrained-model grounding or repair.

Python 3.10 requires the conditional `tomli` dependency and the shared
configuration fallback included with this change. The version 1 schemas,
shared adapter interfaces, and CLI commands are unchanged. Merge the Phase 0
foundation before reviewing the Repair changes against main. The local WSL
checkpoint and integrated Discovery artifacts are required for the first
pretrained run.
