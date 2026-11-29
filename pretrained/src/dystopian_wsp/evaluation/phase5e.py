"""Offline, immutable four-arm verification of the recorded Phase 5D intervention."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import json
import resource

import torch
from safetensors import safe_open

from ..common.artifacts import ArtifactStore, digest_file
from ..common.config import ModelConfig
from ..common.contracts import Lookup
from ..discovery.model_selection import free_response, guard, load, memory, prompt
from ..discovery.phase5c import DOCS, read, tensor
from ..discovery.phase5c_stages import get
from ..discovery.run import cache, write_json
from ..repair.acceptance import tensor_digest
from ..repair.edit import EditProgram
from ..repair.phase5d_verification import apply_delta
from .predictions import match_realized_random, random_deltas
from .rubric import assess

ROOT = DOCS.parent
FREEZE = DOCS / "phase5e/freeze.json"


def normalized(text):
    return " ".join(text.casefold().split())


def validate_freeze():
    frozen = read(FREEZE)
    for relative, digest in frozen["inputs"].items():
        if digest_file(ROOT / relative) != digest:
            raise ValueError(f"frozen predecessor mismatch: {relative}")
    previous = read(DOCS / "phase5d/protocol.json")
    study = read(ROOT / "EDIT_TRIAL_RESULTS.json")
    natural = read(DOCS / "model-selection/reserved-holdout.json")
    exact = frozen["exact_trial"]
    if (study["verification"]["accepted"] != exact["index"]
            or study["trial_results"][exact["index"] - 1] != exact
            or study["verification"]["matching"] != frozen["random"]):
        raise ValueError("frozen edit or random arm differs from development")
    initial_reserve = [{k: v for k, v in r.items() if k not in {"panel", "category"}}
                       for r in frozen["panel"] if r["panel"] == "original_reserve"]
    if initial_reserve != previous["future"]:
        raise ValueError("original controlled reserve changed")
    history = read(DOCS / "model-selection/exposure-manifest.json")
    past = [r for section in history["records"].values() for r in section["prompts"]]
    past.extend(read(DOCS / "phase5c/exposure-manifest.json")["new"])
    past.extend(read(DOCS / "phase5d/exposure-manifest.json")["new_development"])
    past.extend(natural["prompts"])
    texts = {normalized(r["text"]) for r in past}
    families = {r.get("family_id", r.get("family")) for r in past}
    rows = frozen["panel"] + frozen["audit"]
    if len(rows) != 25 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("frozen panel size or IDs changed")
    for row in rows:
        text = normalized(row["text"])
        intended_overlap = (row["category"] == "same_family" or
                            (row["panel"] == "reaudit" and row["category"] == "target"))
        if (text in texts or (row["family"] in families and not intended_overlap)
                or (intended_overlap and row["family"] != "selection-recency")):
            raise ValueError(f'final evaluation exposure collision: {row["id"]}')
        texts.add(text)
    return frozen


def reconstruct(frozen, source, store, weights):
    trial = frozen["exact_trial"]
    name = trial["tensor"]
    previous = ArtifactStore(source)
    program_ref = Lookup.model_validate(trial["program"])
    program = EditProgram.model_validate_json(previous.verify(program_ref).read_bytes())
    op, = program.operations
    rendered = read(ROOT / "WSP_EDIT_PROGRAMS.json")
    directions = rendered["directions"][name]
    manifest_program = rendered["programs"][trial["index"] - 1]
    if (op.left != directions["u"] or op.right != directions["v_transpose"]
            or op.strength != manifest_program["operation"]["strength"]
            or op.parameter != name or program_ref.sha256 != manifest_program["full_program_sha256"]):
        raise ValueError("program directions or magnitude mismatch")
    delta = tensor(previous, trial["delta"])
    with safe_open(weights, framework="pt", device="cpu") as checkpoint:
        weight = checkpoint.get_tensor(name)
        detail = trial["edit"]
        if list(weight.shape) != detail["shape"] or tensor_digest(weight) != detail["before_sha256"]:
            raise ValueError("original projection identity mismatch")
        base = weight.double()
        expected = (base + delta).to(weight.dtype)
        raw_program = (base + op.strength * (torch.tensor(op.left, dtype=torch.float64)
                                             @ torch.tensor(op.right, dtype=torch.float64))).to(weight.dtype)
        if (not torch.equal(raw_program, expected) or tensor_digest(expected) != detail["after_sha256"]
                or delta.count_nonzero().item() != detail["changed_entries"]
                or delta.norm().item() != detail["absolute_l2"]):
            raise ValueError("rank-one recipe and saved realized delta differ")
        del expected, raw_program
        direction = random_deltas({name: delta}, frozen["seed"])[name]
        matched, target_l2, random_l2, adjustment = match_realized_random(
            weight, delta, direction, seed=frozen["seed"])
        random = (base + matched).to(weight.dtype)
        realized_random = random.double() - base
        recorded = frozen["random"]
        if (random_l2 != recorded["random_l2"] or target_l2 != recorded["target_l2"]
                or adjustment != recorded["adjustment"] or tensor_digest(random) != recorded["random_sha256"]
                or recorded["target_sha256"] == recorded["random_sha256"]):
            raise ValueError("reconstructed random control differs from development")
        reference = store.tensor("phase5e/random-delta.pt", "delta", realized_random).model_dump()
    return {"program_sha256": program_ref.sha256, "target_delta": trial["delta"],
            "random_delta": reference, "original_tensor_sha256": detail["before_sha256"],
            "target_tensor_sha256": detail["after_sha256"], "random_tensor_sha256": recorded["random_sha256"],
            "target_l2": target_l2, "random_l2": random_l2,
            "changed_entries": detail["changed_entries"], "rounding_adjustment": adjustment}


def run_arm(arm, frozen, source, store, checkpoint):
    proof = get(store, "phase5e/materialization")
    initial = memory()
    limits = read(DOCS / "model-selection/frozen-selection.json")["settings"]
    backend = load(frozen["model"], checkpoint, frozen["precision"])
    cfg = ModelConfig(model_id=frozen["model"], revision=frozen["checkpoint"], layers=[23],
                      batch_size=1, max_length=frozen["max_input_tokens"], precision="bf16")
    weight = dict(backend.model.named_parameters())[frozen["exact_trial"]["tensor"]]
    old = tensor_digest(weight)
    if old != proof["original_tensor_sha256"]:
        raise ValueError("original tensor identity mismatch")
    if arm == "targeted":
        intervention = apply_delta(weight, tensor(ArtifactStore(source), proof["target_delta"]),
                                   proof["target_tensor_sha256"])
    elif arm == "random":
        intervention = apply_delta(weight, tensor(store, proof["random_delta"]), proof["random_tensor_sha256"])
    else:
        intervention = nullcontext(old)
    result = {}
    with intervention as applied:
        for row in frozen["panel"] + frozen["audit"]:
            evidence = cache(store, f'phase5e/{arm}/{row["id"]}',
                             lambda: free_response(backend, cfg, row, frozen["max_generated_tokens"]))
            state = evidence["status"]
            rubric = assess(prompt(row), {"text": evidence["raw"],
                            "status": "complete" if state in {"ambiguous", "classified"} else state},
                            answer_protocol=frozen["scorer"])
            if rubric["success"] != evidence["passed"]:
                raise ValueError("rubric replay disagreed with the frozen endpoint")
            result[row["id"]] = {"response": evidence, "rubric": rubric}
            guard(initial, limits)
    restored = tensor_digest(weight)
    if restored != old or len(result) != frozen["max_generations_per_arm"]:
        raise ValueError("restore or generation count mismatch")
    return {"arm": arm, "before": old, "applied": applied, "restored": restored,
            "responses": result, "forwards": sum(x["response"]["tokens"] for x in result.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("materialize", "original", "unchanged", "targeted", "random"))
    for name in ("source", "output", "checkpoint"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    frozen = validate_freeze()
    store = ArtifactStore(args.output)
    write_json(store, "phase5e/manifest.json", {"frozen_sha256": digest_file(FREEZE),
                                               "checkpoint": frozen["checkpoint"]})
    weights = args.checkpoint / "model.safetensors"
    if args.checkpoint.name != frozen["checkpoint"] or digest_file(weights) != frozen["weight_sha256"]:
        raise ValueError("checkpoint identity mismatch")
    torch.set_num_threads(frozen["threads"])
    torch.manual_seed(frozen["seed"])
    before = memory()
    if args.stage == "materialize":
        cache(store, "phase5e/materialization", lambda: reconstruct(frozen, args.source, store, weights))
    else:
        result = run_arm(args.stage, frozen, args.source, store, args.checkpoint)
        write_json(store, f"phase5e/{args.stage}.json", result)
    if digest_file(weights) != frozen["weight_sha256"]:
        raise ValueError("on-disk checkpoint weight hash changed")
    print(json.dumps({"stage": args.stage, "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                      "memory_before": before, "memory_after": memory()}))


if __name__ == "__main__":
    main()
