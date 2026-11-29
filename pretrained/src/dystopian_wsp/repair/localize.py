"""Position-aligned intervention screening over development prompts."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import torch

Kind = Literal["block", "attention", "mlp"]
METRIC = "expected_answer_geometric_mean_token_probability"


@dataclass(frozen=True)
class Component:
    layer: int
    kind: Kind
    module: torch.nn.Module
    parameter: str | None

    @property
    def id(self):
        return f"layer-{self.layer}-{self.kind}"


def components(model, layers, kinds):
    blocks = getattr(model.base_model, "layers", ())
    names = {id(module): name for name, module in model.named_modules()}
    result = []
    for layer in layers:
        if layer >= len(blocks):
            raise ValueError(f"decoder block {layer} is unavailable")
        block = blocks[layer]
        for kind in kinds:
            if kind == "attention":
                module, projection = block.self_attn, block.self_attn.o_proj
            elif kind == "mlp":
                module, projection = block.mlp, block.mlp.down_proj
            else:
                module, projection = block, None
            parameter = f"{names[id(projection)]}.weight" if projection is not None else None
            result.append(Component(layer, kind, module, parameter))
    return result


@contextmanager
def intervention_hooks(sites, position, *, capture=None, replacement=None):
    """Capture one token or temporarily replace it. Preserve all other outputs."""
    if (capture is None) == (replacement is None):
        raise ValueError("choose exactly one hook mode")

    def hook_for(component_id):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
                raise ValueError("expected [batch, tokens, hidden] activation")
            if hidden.size(0) != 1 or not 0 <= position < hidden.size(1):
                raise ValueError("intervention requires one unpadded prompt and a valid position")
            if capture is not None:
                capture[component_id] = hidden[0, position].detach().clone()
                return None
            if replacement.shape != hidden[0, position].shape:
                raise ValueError("interchange activation shape mismatch")
            changed = hidden.clone()
            changed[0, position] = replacement
            return (changed, *output[1:]) if isinstance(output, tuple) else changed
        return hook

    handles = []
    try:
        for site in sites:
            handles.append(site.module.register_forward_hook(hook_for(site.id)))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()


def checked_score(scorer, prompt):
    value = float(scorer(prompt))
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("scoring requires a finite probability in [0, 1]")
    return value


def screen(sites, target, controls, position, scorer, threshold, min_specificity):
    prompts = [target, *controls]
    before, activations = {}, {}

    def token(prompt):
        return getattr(scorer, "positions", {}).get(prompt.prompt_id, position)
    for prompt in prompts:
        captured = {}
        with intervention_hooks(sites, token(prompt), capture=captured):
            before[prompt.prompt_id] = checked_score(scorer, prompt)
        if captured.keys() != {site.id for site in sites}:
            raise ValueError("a selected component did not execute")
        if not all(torch.isfinite(value).all() for value in captured.values()):
            raise ValueError("non-finite activation in screening")
        activations[prompt.prompt_id] = captured

    rows = []
    for site in sites:
        for control in controls:
            for method in ("ablation", "interchange"):
                for role, receiver, donor in (
                    ("target", target, control), ("control", control, target),
                ):
                    activation = activations[donor.prompt_id][site.id]
                    if method == "ablation":
                        activation = torch.zeros_like(activation)
                    with intervention_hooks([site], token(receiver), replacement=activation):
                        after = checked_score(scorer, receiver)
                    baseline = before[receiver.prompt_id]
                    rows.append({
                        "intervention_id": f"{site.id}-{method}-{role}-{control.prompt_id}",
                        "component_id": site.id, "method": method, "role": role,
                        "prompt_id": receiver.prompt_id, "matched_control_id": control.prompt_id,
                        "donor_id": donor.prompt_id if method == "interchange" else None,
                        "position": token(receiver), "donor_position": token(donor), "before": baseline, "after": after,
                        "effect": after - baseline,
                    })

    ranking = []
    for site in sites:
        evidence = [row for row in rows if row["component_id"] == site.id]
        target_rows = [row for row in evidence
                       if row["method"] == "interchange" and row["role"] == "target"]
        gain = sum(row["effect"] for row in target_rows) / len(target_rows)
        control_cost = max(abs(row["effect"]) for row in evidence
                           if row["method"] == "interchange" and row["role"] == "control")
        specificity = gain - control_cost
        status = "negative" if gain < 0 else "inconclusive"
        if gain >= threshold and specificity >= min_specificity:
            status = "selected"
        ranking.append({
            "component_id": site.id, "parameter": site.parameter, "status": status,
            "mean_target_interchange_effect": gain, "max_absolute_control_effect": control_cost,
            "specificity": specificity,
            "intervention_ids": [row["intervention_id"] for row in target_rows],
        })
    ranking.sort(key=lambda row: (-row["specificity"], row["component_id"]))
    return {"baseline": before, "interventions": rows, "ranking": ranking}
