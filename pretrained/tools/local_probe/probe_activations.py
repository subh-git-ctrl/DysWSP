"""Smoke-test token-level hooks and reversible CPU interventions."""
import argparse
import json
from pathlib import Path

from benchmark_model import MODEL, encode, load, peak_mib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        MODEL, revision=args.revision, cache_dir=args.cache, local_files_only=True,
    )
    torch, tokenizer, model = load(snapshot, 4)
    inputs = encode(tokenizer, "Neral has silver leaves. What color are its leaves?")
    positions = (-2, -1)
    layers = (0, len(model.model.layers) // 2, len(model.model.layers) - 1)
    captures = {}
    modules = dict(model.named_modules())
    capture_paths = [f"model.layers.{i}.{name}" for i in layers for name in ("self_attn", "mlp")]
    hooks = []

    def capture(path):
        def hook(module, args, output):
            tensor = output[0] if isinstance(output, tuple) else output
            captures[path] = tensor[:, positions, :].detach().clone()
        return hook

    def ablate(module, args, output):
        result = output.clone()
        result[:, -1, :] = 0
        return result

    mlp_path = f"model.layers.{layers[1]}.mlp"
    weight_name = mlp_path + ".down_proj.weight"
    weight = dict(model.named_parameters())[weight_name]
    with torch.inference_mode():
        try:
            for path in capture_paths:
                hooks.append(modules[path].register_forward_hook(capture(path)))
            baseline = model(**inputs, use_cache=False, output_hidden_states=True)
        finally:
            for handle in hooks:
                handle.remove()
        hidden = {
            str(i): baseline.hidden_states[i][:, positions, :].detach().clone()
            for i in (0, layers[1], len(model.model.layers))
        }
        capture_snapshot = captures.copy()
        assert all(torch.isfinite(tensor).all()
                   for tensor in (*hidden.values(), *capture_snapshot.values()))
        captures.clear()
        handle = modules[mlp_path].register_forward_hook(ablate)
        try:
            ablated = model(**inputs, use_cache=False).logits
        finally:
            handle.remove()
        after_hook = model(**inputs, use_cache=False).logits
        assert not captures and torch.equal(after_hook, baseline.logits)
        original = weight.detach().clone()
        try:
            weight.zero_()
            changed = model(**inputs, use_cache=False).logits
        finally:
            weight.copy_(original)
        assert torch.equal(weight, original)
        restored = model(**inputs, use_cache=False).logits
        assert torch.equal(restored, baseline.logits)
        ablation_delta = (ablated - baseline.logits).abs().max().item()
        weight_delta = (changed - baseline.logits).abs().max().item()
        assert ablation_delta > 0 and weight_delta > 0
        assert torch.equal(ablated[:, :-1], baseline.logits[:, :-1])
    print(json.dumps(dict(revision=Path(snapshot).name, input_tokens=inputs.input_ids.shape[1],
                          positions=positions,
                          hidden_shapes={key: list(tensor.shape) for key, tensor in hidden.items()},
                          captures={key: list(tensor.shape) for key, tensor in capture_snapshot.items()},
                          ablation_max_logit_delta=ablation_delta, weight=weight_name,
                          weight_shape=list(weight.shape), weight_max_logit_delta=weight_delta,
                          finite_activations=True, earlier_logits_unchanged=True,
                          hooks_removed=True, weight_restored=True, baseline_restored=True,
                          peak_mib=peak_mib()), indent=2))


if __name__ == "__main__":
    main()
