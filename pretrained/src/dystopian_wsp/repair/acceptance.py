"""Development-only edit acceptance and restoration checks."""
import hashlib
import math

import torch

from .edit import temporary_program, validate_targets
from .localize import checked_score


def tensor_digest(tensor):
    raw = tensor.detach().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def measure(originals, parameters):
    stats, deltas = {}, {}
    for name, original in originals.items():
        current = parameters[name].detach()
        delta = current.double() - original.double()
        if not torch.isfinite(delta).all():
            raise ValueError(f"non-finite parameters after edit: {name}")
        magnitude = delta.norm().item()
        base = original.double().norm().item()
        if not math.isfinite(magnitude) or not math.isfinite(base):
            raise ValueError(f"non-finite norm after edit: {name}")
        if not torch.equal((original.double() + delta).to(original.dtype).view(torch.uint8),
                           current.contiguous().view(torch.uint8)):
            raise ValueError(f"delta cannot reproduce edited parameter bitwise: {name}")
        stats[name] = {
            "shape": list(original.shape), "dtype": str(original.dtype),
            "before_sha256": tensor_digest(original), "after_sha256": tensor_digest(current),
            "absolute_l2": magnitude, "base_l2": base,
            "relative_l2": relative(magnitude, base),
        }
        deltas[name] = delta
    return stats, deltas


def relative(change, base):
    if base:
        ratio = change / base
        return ratio if math.isfinite(ratio) else None
    return None if change else 0.0


def over(value, maximum):
    return value is None or value > maximum


def evaluate(model, program, ranking, target, controls, scorer, baseline, config):
    report = {
        "program": program.model_dump(), "outcome": "rejected", "reasons": [],
        "tensor_stats": {}, "development": [], "rollback": None, "forward_passes": 0,
    }
    deltas = {}
    try:
        validate_targets(program, ranking, dict(model.named_parameters()), config.max_rank)
    except ValueError as error:
        report["reasons"].append(str(error))
        return report, deltas

    with temporary_program(model, program) as (originals, parameters):
        try:
            stats, deltas = measure(originals, parameters)
            report["tensor_stats"] = stats
            absolute = math.hypot(*(row["absolute_l2"] for row in stats.values()))
            base = math.hypot(*(row["base_l2"] for row in stats.values()))
            report["global"] = {"absolute_l2": absolute, "base_l2": base,
                                "relative_l2": relative(absolute, base)}
            for name, row in stats.items():
                if not row["absolute_l2"]:
                    report["reasons"].append(f"zero weight change: {name}")
                if row["absolute_l2"] > config.per_tensor_absolute or over(
                    row["relative_l2"], config.per_tensor_relative,
                ):
                    report["reasons"].append(f"per-tensor budget exceeded: {name}")
            if absolute > config.global_absolute or over(
                report["global"]["relative_l2"], config.global_relative,
            ):
                report["reasons"].append("global budget exceeded")
            if not report["reasons"]:
                for prompt in [target, *controls]:
                    report["forward_passes"] += 1
                    after = checked_score(scorer, prompt)
                    before = baseline[prompt.prompt_id]
                    report["development"].append({
                        "prompt_id": prompt.prompt_id,
                        "role": "target" if prompt == target else "control",
                        "before": before, "after": after, "effect": after - before,
                    })
                target_result, *control_results = report["development"]
                if target_result["effect"] < config.min_repair_gain:
                    report["reasons"].append("development repair gain below minimum")
                if any(row["effect"] < -config.max_control_drop for row in control_results):
                    report["reasons"].append("development control drop exceeds maximum")
        except (ValueError, OverflowError) as error:
            report["reasons"].append(str(error))
    report["rollback"] = {
        "verified_bitwise": True,
        "restored_sha256": {name: tensor_digest(parameters[name]) for name in originals},
    }
    report["outcome"] = "rolled_back" if report["reasons"] else "accepted"
    return report, {} if report["reasons"] else deltas
