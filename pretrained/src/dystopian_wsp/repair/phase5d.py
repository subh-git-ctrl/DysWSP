"""Controlled factual editing with frozen directions, portable receipts and exact rollback."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import resource

import torch
from torch.nn import functional as F

from ..common.artifacts import ArtifactStore, digest_file
from ..common.config import ModelConfig
from ..discovery.model_selection import free_response, guard, load, memory
from ..discovery.phase5c import DOCS, encoding, read, save, tensor
from ..discovery.phase5c_stages import answer_tokens, get, assert_no_reserved_overlap
from ..discovery.run import cache, write_json
from ..evaluation.selection import free_score
from ..evaluation.predictions import match_realized_random, random_deltas
from .acceptance import measure, tensor_digest
from .edit import EditProgram, LowRank, temporary_program


def context(backend, row, wrong):
    rendered, ids = encoding(backend, row["text"])
    alternatives = [answer_tokens(backend, rendered, ids, answer) for answer in (row["expected"], wrong)]
    if not all(len(x) == 1 for x in alternatives) or alternatives[0] == alternatives[1]:
        raise ValueError(f'invalid margin alternatives: {row["id"]}')
    return torch.tensor([ids]), [x[0] for x in alternatives]


def margin(model, ids, alternatives, past=None, length=None):
    mask = torch.ones((1, length or ids.size(1)), dtype=torch.long)
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=1, use_cache=past is not None,
                   past_key_values=past).logits[0, 0].float()
    return logits[alternatives[0]] - logits[alternatives[1]]


@contextmanager
def output_hook(module, operation):
    handle = module.register_forward_hook(operation)
    try:
        yield
    finally:
        handle.remove()


def derive(backend, source, layer, wrong):
    from transformers import DynamicCache

    model = backend.model
    projection = model.base_model.layers[layer].mlp.down_proj
    ids, choices = context(backend, source, wrong)
    prefix = ids[:, :-1]
    with torch.no_grad():
        cached = model(input_ids=prefix, attention_mask=torch.ones_like(prefix), logits_to_keep=1,
                       use_cache=True).past_key_values
    prefix_keys = [(item.keys.detach(), item.values.detach()) for item in cached.layers]
    seen = {}

    def estimate(module, inputs, output):
        seen["input"] = inputs[0][0, 0].detach().float()
        value = output[0, 0].detach().float().requires_grad_()
        seen["output"] = value
        altered = output.clone()
        altered[0, 0] = value
        return altered

    def step():
        past = DynamicCache(ddp_cache_data=prefix_keys, config=model.config)
        return margin(model, ids[:, -1:], choices, past, ids.size(1))

    with output_hook(projection, estimate):
        cached_base = step()
    gradient, = torch.autograd.grad(cached_base, seen["output"])
    if not torch.isfinite(gradient).all() or not gradient.any() or not seen["input"].any():
        raise ValueError("unusable rank-one gradient or key")
    directions = F.normalize(gradient, dim=0), F.normalize(seen["input"], dim=0)
    write, key = directions
    eps = 0.25
    audit = []
    for sign in (1, -1):
        def perturb(module, inputs, output):
            altered = output.clone()
            altered[0, 0] = output[0, 0].float() + sign * eps * write
            return altered
        with torch.no_grad(), output_hook(projection, perturb):
            audit.append(step().item())
    return directions, {"cached_baseline_margin": cached_base.item(), "gradient_norm": gradient.norm().item(),
                        "input_norm": seen["input"].norm().item(), "finite_difference_epsilon": eps,
                        "cached_plus": audit[0], "cached_minus": audit[1],
                        "finite_difference_slope": (audit[0] - audit[1]) / (2 * eps), "forwards": 4}


@torch.no_grad()
def full_margin(backend, row, wrong):
    ids, choices = context(backend, row, wrong)
    return margin(backend.model, ids, choices).item()


def module_name(layer):
    return f"model.layers.{layer}.mlp.down_proj.weight"


def sensitivity(store, protocol, backend, rows):
    target = rows[protocol["primary"]]
    wrong = protocol["wrong"]
    ids = [protocol[key] for key in ("primary", "variant", "support", "withheld")]
    baseline = cache(store, "phase5d/margins-original",
                     lambda: {key: full_margin(backend, rows[key], wrong) for key in ids})
    results = []
    for layer in protocol["projections"]:
        def compute():
            (write, key), review = derive(backend, target, layer, wrong)
            projected = {}
            component = backend.model.base_model.layers[layer].mlp.down_proj
            for case in ids:
                tokens, choices = context(backend, rows[case], wrong)

                def directional(module, inputs, output):
                    updated = output.clone()
                    k = torch.dot(inputs[0][0, -1].float(), key)
                    updated[0, -1] = output[0, -1].float() + 0.25 * k * write
                    return updated
                with torch.no_grad(), output_hook(component, directional):
                    after = margin(backend.model, tokens, choices).item()
                projected[case] = {"before": baseline[case], "after": after, "gain": after-baseline[case]}
            return {**review, "block": layer, "tensor": module_name(layer),
                    "shape": list(component.weight.shape), "direction": {
                        "write": save(store, f"editing/directions/{layer}-u", write),
                        "key": save(store, f"editing/directions/{layer}-v", key)},
                    "local_sensitivity": projected,
                    "full_minus_cached_margin": baseline[protocol["primary"]] - review["cached_baseline_margin"],
                    "forwards": review["forwards"] + len(ids)}
        results.append(cache(store, f"phase5d/sensitivity/{layer}", compute))
    return {"baseline": baseline, "directions": results, "forwards": len(ids)+sum(r["forwards"] for r in results)}


def program(store, case, strength, index):
    direction = case["direction"]
    left, right = [tensor(store, direction[k]).double() for k in ("write", "key")]
    return EditProgram(
        program_id=f"candidate-{index}", origin="external",
        rationale="Assistant-proposed rank-one program using the development source key and local blue-minus-green gradient.",
        operations=[LowRank(operation="low_rank", parameter=case["tensor"],
                            component_id=f'layer-{case["block"]}-mlp', intervention_id="local-sensitivity",
                            left=left[:, None].tolist(), right=right[None, :].tolist(), strength=strength)],
    )


@contextmanager
def bounded_program(backend, edit, protocol):
    name = edit.operations[0].parameter
    weight = dict(backend.model.named_parameters())[name]
    checksum = tensor_digest(weight)
    with temporary_program(backend.model, edit) as (original, params):
        stats, deltas = measure(original, params)
        detail, delta = stats[name], deltas[name]
        detail["changed_entries"] = delta.count_nonzero().item()
        detail["bounded"] = (0 < detail["absolute_l2"] <= protocol["max_absolute_l2"]
                             and 0 < detail["relative_l2"] <= protocol["max_relative_l2"])
        old = original[name]
        if tensor_digest((old.double()+delta).to(weight.dtype)) != detail["after_sha256"]:
            raise ValueError("delta replay mismatch")
        yield detail, delta
    if tensor_digest(weight) != checksum:
        raise ValueError("rollback failed")


def candidates(store, p, backend, cfg, rows):
    sens = read(store.path("phase5d/sensitivity.json"))
    target_ids = [p[k] for k in ("primary", "variant")]
    margin_ids = [p[k] for k in ("primary", "variant", "support", "withheld")]
    arm_rows = {}
    results = []
    start = memory()
    limits = read(DOCS / "model-selection/frozen-selection.json")["settings"]
    for case in sens["directions"]:
        for strength in p["strengths"]:
            index = len(results)+1
            edit = program(store, case, strength, index)
            ref = store.json(f"phase5d/programs/{index}.json", edit)
            def trial():
                with bounded_program(backend, edit, p) as (detail, delta):
                    if detail["bounded"]:
                        for key in target_ids:
                            arm_rows[key] = cache(store, f"phase5d/trials/{index}/responses/{key}",
                                                  lambda: free_response(backend, cfg, rows[key], p["max_new_tokens"]))
                        scores = {key: cache(store, f"phase5d/trials/{index}/margin/{key}",
                                             lambda: full_margin(backend, rows[key], p["wrong"])) for key in margin_ids}
                        delta_ref = save(store, f"editing/deltas/{index}", delta)
                    else:
                        scores, delta_ref = {}, None
                evidence = dict(arm_rows) if detail["bounded"] else {}
                gains = {key: value-sens["baseline"][key] for key, value in scores.items()}
                return {"index": index, "tensor": case["tensor"], "layer": case["block"], "strength": strength,
                        "program": ref.model_dump(), "edit": detail, "responses": evidence, "margins": scores,
                        "margin_gain": gains, "delta": delta_ref, "exact_rollback": True,
                        "target_passes": sum(v["passed"] is True for v in evidence.values())}
            results.append(cache(store, f"phase5d/trial-{index}", trial))
            guard(start, limits)
    assert len(results) <= p["max_trials"]
    assert sum(len(x["responses"]) for x in results) <= p["max_screen_generations"]
    return results


def load_inputs():
    protocol_path = DOCS / "phase5d/protocol.json"
    panel_path = DOCS / "model-selection/frozen-selection.json"
    original_path = DOCS / "model-selection/smol17-benchmark.json"
    p, panel, original = map(read, (protocol_path, panel_path, original_path))
    rows = {r["id"]: r for r in panel["panel"]}
    selected = [p[k] for k in ("primary", "variant", "support", "withheld")] + p["capabilities"]
    rows = {key: rows[key] for key in selected}
    for r in p["validation"]:
        rows[r["id"]] = r
    assert_no_reserved_overlap(rows.values())
    future = p["future"]
    normalize = lambda text: " ".join(text.casefold().split())
    if {normalize(r["text"]) for r in rows.values()} & {normalize(r["text"]) for r in future}:
        raise ValueError("controlled reserve overlaps live prompts")
    before = {key: original["free_records"][key] for key in selected}
    for key, evidence in before.items():
        r = rows[key]
        replay = free_score(r["expected"], evidence["raw"], "complete", r["entity"])
        if any(evidence[k] != v for k, v in replay.items()):
            raise ValueError("historic baseline differs from frozen scorer")
    for key in (p["primary"], p["variant"]):
        if before[key]["passed"] is not False or before[key]["answer"] != p["wrong"]:
            raise ValueError("target lacks repeated classified error")
    if not all(before[key]["passed"] is True for key in selected[2:]):
        raise ValueError("frozen baseline control failed")
    return p, rows, before, {f.name: digest_file(f) for f in (protocol_path, panel_path, original_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sensitivity", "trials", "verification"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    p, rows, before, freeze = load_inputs()
    weights = args.checkpoint / "model.safetensors"
    if args.checkpoint.name != p["checkpoint"] or digest_file(weights) != p["weight_sha256"]:
        raise ValueError("checkpoint does not match protocol")
    store = ArtifactStore(args.output)
    write_json(store, "phase5d/freeze.json", freeze)
    torch.set_num_threads(p["threads"])
    torch.manual_seed(p["seed"])
    backend = load(p["model"], args.checkpoint, p["precision"])
    backend.model.requires_grad_(False)
    cfg = ModelConfig(model_id=p["model"], revision=p["checkpoint"], layers=p["projections"],
                      batch_size=p["batch"], max_length=p["max_input_tokens"], precision=p["precision"])
    initial = memory()
    if args.stage == "sensitivity":
        result = sensitivity(store, p, backend, rows)
    elif args.stage == "trials":
        result = candidates(store, p, backend, cfg, rows)
    else:
        from .phase5d_verification import verify
        result = verify(store, p, backend, cfg, rows, before)
    if any(x.grad is not None for x in backend.model.parameters()) or digest_file(weights) != p["weight_sha256"]:
        raise ValueError("checkpoint or model grad changed")
    guard(initial, read(DOCS / "model-selection/frozen-selection.json")["settings"])
    write_json(store, f"phase5d/{args.stage}.json", result)
    print(json.dumps({"stage": args.stage, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      "memory_before": initial, "memory_after": memory()}))


if __name__ == "__main__":
    main()
