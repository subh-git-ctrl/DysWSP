"""Replay reduced-precision norm matching on the probed tensor only."""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
import torch

from dystopian_wsp.evaluation.predictions import match_realized_random, random_deltas


def check(checkpoint, probe, seed):
    edit = json.loads(probe.read_bytes())["mechanics"]["edit"]
    name = edit["parameter"]
    weight = None
    for shard in checkpoint.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as f:
            if name in f.keys():
                weight = f.get_tensor(name)
                break
    if weight is None:
        raise ValueError(f"missing {name}")
    base = weight.double()
    target = (weight * edit["factor"]).double() - base
    direction = random_deltas({name: target}, seed)[name]
    before = ((base + direction).to(weight.dtype).double() - base).norm().item()
    matched, t, r, info = match_realized_random(weight, target, direction, seed=seed)
    if torch.equal((base + matched).to(weight.dtype), (base + target).to(weight.dtype)):
        raise ValueError("random edit equals target at checkpoint precision")
    return {"tensor": name, "target_l2": t, "initial_random_l2": before, "matched_random_l2": r,
            "initial_relative_error": abs(t - before) / t, "matched_relative_error": abs(t - r) / t,
            "dtype": str(weight.dtype), "distinct_after_rounding": True, "adjustment": info}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "probe", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    result = check(args.checkpoint, args.probe, args.seed)
    payload = json.dumps(result, indent=2) + "\n"
    if args.output.exists() and args.output.read_text() != payload:
        raise ValueError("existing numerical receipt differs")
    args.output.write_text(payload)
    print(payload, end="")
