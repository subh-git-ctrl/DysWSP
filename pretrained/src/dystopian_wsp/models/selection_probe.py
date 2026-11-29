"""Measure precision and verify editable internals with a single local model."""
import argparse
import json
from math import sqrt
from pathlib import Path
import resource
from time import perf_counter

import torch

from ..common.artifacts import ArtifactStore, digest_file
from ..common.config import ModelConfig
from ..discovery.latent import SAE
from ..discovery.model_selection import DTYPES, free_response, guard, load, memory, prompt
from ..discovery.run import write_json
from ..repair.acceptance import measure, tensor_digest
from ..repair.edit import EditProgram, LowRank, Scale, temporary_program
from ..repair.localize import components, intervention_hooks


def logits(backend, inputs):
    with torch.inference_mode():
        return backend.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()


def probe_operation(weight, name, site):
    """Choose a bounded mechanics probe that can survive native tensor rounding."""
    target = {"parameter": name, "component_id": site, "intervention_id": "smoke"}
    norm = weight.float().norm().item()
    factor = 1 - min(0.009, 0.8 / norm)
    if not torch.equal(weight * factor, weight):
        return Scale(operation="scale", factor=factor, **target)
    rows, columns = weight.shape
    return LowRank(operation="low_rank", left=[[1.0]] + [[0.0] for _ in range(rows - 1)],
                   right=[[1 / sqrt(columns)] * columns], strength=min(0.5, 0.006 * norm), **target)


def mechanics(backend, config, samples):
    first, second = [prompt(row) for row in samples[:2]]
    second = second.model_copy(update={"text": second.text + "\nUse only the stated evidence."})
    batched = backend.extract([first, second], config.model_copy(update={"batch_size": 2}))
    single = backend.extract([first], config)
    alignment = []
    for item in single:
        peer = next(r for r in batched if (r.prompt_id, r.layer) == (first.prompt_id, item.layer))
        a, b = item.values.float(), peer.values.float()
        if a.shape != b.shape:
            raise ValueError("padding changed the aligned token count")
        cosine = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        if cosine < 0.999:
            raise ValueError("padded batch and unpadded activation positions differ")
        alignment.append({"layer": item.layer, "shape": list(a.shape),
                          "max_abs_delta": (a - b).abs().max().item(), "cosine": cosine})
    layer = config.layers[1]
    sites = components(backend.model, [layer], ["block", "attention", "mlp"])
    a, b = [backend.tokenizer(backend.tokenizer.render(p.text), return_tensors="pt") for p in (first, second)]
    baseline = logits(backend, a)
    capture = {}
    with intervention_hooks(sites, b.input_ids.shape[1] - 1, capture=capture):
        logits(backend, b)
    effects = {}
    for site in sites:
        position = a.input_ids.shape[1] - 1
        act = capture[site.id]
        with intervention_hooks([site], position, replacement=torch.zeros_like(act)):
            ablated = logits(backend, a)
        with intervention_hooks([site], position, replacement=act):
            swapped = logits(backend, a)
        effects[site.id] = {"ablation_max_logit_delta": (baseline - ablated).abs().max().item(),
                            "interchange_max_logit_delta": (baseline - swapped).abs().max().item()}
    if any(site.module._forward_hooks for site in sites) or not torch.equal(logits(backend, a), baseline):
        raise RuntimeError("hooks or baseline not restored")
    point = single[0].values[-1].float().clone()
    sae = SAE(point.numel(), 64)
    code = sae.encode(point).detach().requires_grad_(True)
    grad, = torch.autograd.grad(sae.decoder(code).square().mean(), code)
    if not torch.isfinite(grad).all() or not grad.any():
        raise RuntimeError("invalid FP32 latent gradient")
    name = sites[-1].parameter
    weight = dict(backend.model.named_parameters())[name]
    original = weight.detach().clone()
    base_hash = tensor_digest(weight)
    operation = probe_operation(original, name, sites[-1].id)
    program = EditProgram(program_id="smoke", origin="deterministic_heuristic",
                          rationale="Measure rounding, reversible execution and exact delta replay.",
                          operations=[operation])
    with temporary_program(backend.model, program) as (before, parameters):
        stats, deltas = measure(before, parameters)
        changed = logits(backend, a)
    delta = deltas[name]
    realized = stats[name]
    if not 0 < realized["absolute_l2"] <= 1 or not 0 < realized["relative_l2"] <= 0.01:
        raise RuntimeError("mechanics probe edit violated rounded magnitude bounds")
    try:
        with torch.no_grad():
            weight.copy_(original.double() + delta)
        if tensor_digest(weight) != stats[name]["after_sha256"] or not torch.equal(logits(backend, a), changed):
            raise RuntimeError("delta replay differs from edited state")
    finally:
        with torch.no_grad():
            weight.copy_(original)
    if tensor_digest(weight) != base_hash or not torch.equal(logits(backend, a), baseline):
        raise RuntimeError("weight or baseline not restored")
    return {"layers": config.layers, "alignment": alignment, "interventions": effects,
            "fp32_latent_gradient_norm": grad.norm().item(), "block": f"model.layers.{layer}",
            "attention": f"model.layers.{layer}.self_attn", "mlp": f"model.layers.{layer}.mlp",
            "edit": {"parameter": name, "operation": operation.operation,
                     **({"factor": operation.factor} if isinstance(operation, Scale) else
                        {"strength": operation.strength, "output_row": 0, "input_direction": "uniform"}),
                     **realized,
                     "fraction_changed": (delta != 0).float().mean().item(),
                     "max_logit_delta": (changed - baseline).abs().max().item()},
            "hooks_removed": True, "exact_delta_replay": True, "exact_rollback": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "freeze", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", required=True, choices=DTYPES)
    parser.add_argument("--mechanics", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.freeze.read_bytes())
    cfg, rows = data["settings"], data["panel"]
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    initial = memory()
    source = {p.name: digest_file(p) for p in args.checkpoint.glob("*.safetensors")}
    started = perf_counter()
    backend = load(args.model, args.checkpoint, args.dtype)
    load_s = perf_counter() - started
    guard(initial, cfg)
    arch = backend.model.config
    layers = [0, arch.num_hidden_layers // 2, arch.num_hidden_layers - 1]
    config = ModelConfig(model_id=args.model, revision=args.checkpoint.name, layers=layers, batch_size=1,
                         max_length=cfg["input_cap"])
    samples = [rows[i] for i in (0, 9, 18, 27)]
    free_response(backend, config, samples[0], 4)
    timed = [free_response(backend, config, row, 12) for row in samples]
    result = {"model": args.model, "dtype": args.dtype, "revision": args.checkpoint.name,
              "architecture": type(backend.model).__name__, "hidden": arch.hidden_size,
              "layers": arch.num_hidden_layers, "attention_heads": arch.num_attention_heads,
              "key_value_heads": arch.num_key_value_heads, "parameters": sum(p.numel() for p in backend.model.parameters()),
              "load_s": load_s, "tokens_per_second": sum(r["tokens"] for r in timed) / sum(r["seconds"] for r in timed),
              "rows": timed, "initial_memory": initial, "checkpoint_weights": source}
    if args.mechanics:
        result["mechanics"] = mechanics(backend, config, samples)
    if source != {p.name: digest_file(p) for p in args.checkpoint.glob("*.safetensors")}:
        raise RuntimeError("checkpoint weights changed on disk")
    guard(initial, cfg)
    result.update(peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, end_memory=memory())
    write_json(ArtifactStore(args.output), f"{args.dtype}.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
