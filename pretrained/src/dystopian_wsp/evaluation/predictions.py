"""CPU generation, checkpoint verification, and matched random interventions."""
import hashlib
import json

import torch

from ..common.seed import stage_seed
from ..common.config import ExperimentConfig
from ..models.adapter import DTYPES, LocalCausalLM
from ..repair.checkpoint import reconstruct


ARMS = ("original", "no_edit", "targeted", "random")


def digest_tensor(tensor):
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return (str(tensor.dtype), tuple(tensor.shape), hashlib.sha256(raw).hexdigest())


def load_deltas(store, repair):
    deltas = {}
    for name, ref in repair.delta_W.items():
        tensor = torch.load(store.verify(ref.artifact), map_location="cpu", weights_only=True)[ref.key]
        if (list(tensor.shape), str(tensor.dtype)) != (ref.shape, ref.dtype):
            raise ValueError(f"delta metadata mismatch: {name}")
        if not tensor.is_floating_point() or not torch.isfinite(tensor).all() or not tensor.any():
            raise ValueError(f"delta must be finite, floating point, and nonzero: {name}")
        deltas[name] = tensor
    if not deltas:
        raise ValueError("no accepted edit: targeted vs random comparison is undefined")
    return deltas


def random_deltas(deltas, seed):
    random = {}
    for name, delta in sorted(deltas.items()):
        rng = torch.Generator().manual_seed(stage_seed(seed, "random-edit:" + name))
        flat = delta.flatten()
        values = flat[torch.randperm(flat.numel(), generator=rng)]
        signs = torch.randint(0, 2, values.shape, generator=rng) * 2 - 1
        sampled = (values * signs).reshape_as(delta)
        random[name] = -delta if torch.equal(sampled, delta) else sampled
    return random


def match_realized_random(weight, target, direction, tolerance=1e-4, *, seed=0):
    """Match effective L2 after rounding, with optional seeded tie-breaking dither."""
    base = weight.double()
    target_norm = ((base + target).to(weight.dtype).double() - base).norm().item()
    if target_norm == 0:
        raise ValueError("target delta vanishes at checkpoint precision")

    def search(candidate):
        def realized(scale):
            return ((base + candidate * scale).to(weight.dtype).double() - base).norm().item()

        observed = realized(1.0)
        if abs(observed - target_norm) <= tolerance * target_norm:
            return 1.0, observed
        low, high = 0.0, 1.0
        while observed < target_norm and high < 16.0:
            low, high = high, high * 2
            observed = realized(high)
        for _ in range(22):
            scale = (low + high) / 2
            observed = realized(scale)
            if abs(observed - target_norm) <= tolerance * target_norm:
                return scale, observed
            if observed < target_norm:
                low = scale
            else:
                high = scale
        return None

    found = search(direction)
    if found:
        scale, observed = found
        return direction * scale, target_norm, observed, {"scale": scale}

    # A scalar search can hit a discontinuous jump when many BF16 entries
    # cross the same rounding boundary. Break ties in the control direction
    # without changing its sign or its parameter scope.
    rng = torch.Generator().manual_seed(seed)
    amplitude = 0.002
    factors = torch.rand(direction.shape, generator=rng, dtype=torch.float64)
    factors.mul_(2 * amplitude).add_(1 - amplitude)
    perturbed = direction * factors
    found = search(perturbed)
    if found:
        scale, observed = found
        return perturbed * scale, target_norm, observed, {
            "scale": scale, "dither_fraction": amplitude, "dither_seed": seed,
        }
    raise ValueError("effective random magnitude cannot match at checkpoint precision")


def checkpoint_dir(store, reference):
    file_paths = [store.verify(ref) for ref in reference.files]
    configs = [path.parent for path in file_paths if path.name == "config.json"]
    if len(configs) != 1:
        raise ValueError("checkpoint requires one hashed config.json")
    directory = configs[0]
    for path in directory.rglob("*"):
        if path.is_file() and (path.is_symlink() or path not in file_paths):
            raise ValueError(f"checkpoint has an unlisted file: {path.name}")
    if any(not path.is_relative_to(directory) for path in file_paths):
        raise ValueError("checkpoint reference spans multiple directories")
    return directory


def auxiliary_hashes(ref, store, directory):
    return {
        str(store.path(item.path).relative_to(directory)): item.sha256
        for item in ref.files if not item.path.endswith((".safetensors", ".safetensors.index.json"))
    }


@torch.inference_mode()
def generate(adapter, prompt, protocol):
    messages = [{"role": "user", "content": prompt.text}]
    rendered = adapter.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                    **getattr(adapter, "template_options", {}))
    inputs = adapter.tokenizer(rendered, add_special_tokens=False, return_tensors="pt")
    inputs.pop("token_type_ids", None)
    length = inputs["input_ids"].shape[1]
    if length > protocol.max_input_tokens:
        return {"text": "", "status": "input_over_limit"}
    result = adapter.model.generate(
        **inputs, max_new_tokens=protocol.max_new_tokens, do_sample=False, num_beams=1,
        pad_token_id=adapter.tokenizer.pad_token_id,
        use_cache=True, return_dict_in_generate=False, output_scores=False,
    )[0, length:]
    eos = adapter.model.generation_config.eos_token_id
    stop_ids = [eos] if isinstance(eos, int) else (eos or [])
    status = "complete" if len(result) < protocol.max_new_tokens or (
        len(result) and result[-1].item() in stop_ids) else "generation_limit"
    return {"text": adapter.tokenizer.decode(result, skip_special_tokens=True), "status": status}


def synthetic_prediction(arm, prompt):
    wrong = "synthetic incorrect answer"
    return {
        "text": wrong if prompt.prompt_id in {
            "original": {"p1", "p2", "p7"}, "no_edit": {"p1", "p2", "p7"},
            "targeted": {"p2", "p5"}, "random": {"p1", "p5", "p7"},
        }[arm] else prompt.expected,
        "status": "complete",
    }


def run_predictions(store, protocol, repair, prompts, ids, cache_key, write_json):
    deltas = load_deltas(store, repair)
    random = random_deltas(deltas, repair.manifest.seed)
    synthetic = repair.manifest.evidence == "synthetic"
    if synthetic and repair.W.model_id != "offline-fixture":
        raise ValueError("synthetic responses require the Phase 0 fixture checkpoint")
    if not synthetic and repair.W.model_id == "offline-fixture":
        raise ValueError("fixture checkpoints cannot be used as observed evidence")
    torch.set_num_threads(protocol.threads)
    recipe = any(ref.path == "repair/delta-checkpoint.json" for ref in repair.W_prime.files)
    if recipe:
        original_dir = checkpoint_dir(store, repair.W)
    elif synthetic:
        original, targeted = [torch.load(store.verify(ref.files[0]), weights_only=True)
                              for ref in (repair.W, repair.W_prime)]
        if (original.keys() != targeted.keys() or not deltas.keys() <= original.keys()
            or any(not torch.equal(value + deltas[name] if name in deltas else value, targeted[name])
                   for name, value in original.items())):
            raise ValueError("fixture edited checkpoint does not match the declared deltas")
    else:
        original_dir, edited_dir = [checkpoint_dir(store, ref) for ref in (repair.W, repair.W_prime)]
        if auxiliary_hashes(repair.W, store, original_dir) != auxiliary_hashes(repair.W_prime, store, edited_dir):
            raise ValueError("tokenizer, model configuration and generation settings must match")
    runtime = ExperimentConfig.model_validate_json(store.verify(repair.manifest.config).read_bytes()).model
    expected_dtype = DTYPES[runtime.precision]
    predictions = {}
    expected_edited = {}
    matching = {}
    for arm in ARMS:
        if recipe or not synthetic:
            if arm == "targeted" and recipe:
                model = reconstruct(store, repair)
            else:
                model = LocalCausalLM(edited_dir if arm == "targeted" else original_dir,
                                      dtype=expected_dtype, template_options=runtime.template_options)
            state = model.model.state_dict()
            if any(value.is_floating_point() and value.dtype != expected_dtype
                   for value in model.model.parameters()):
                raise ValueError("verification model precision differs from the frozen CPU configuration")
            if arm == "original":
                if not deltas.keys() <= dict(model.model.named_parameters()).keys():
                    raise ValueError("declared deltas name unknown parameters")
                for name, value in state.items():
                    if name in deltas and (deltas[name].shape != value.shape or deltas[name].dtype != (torch.float64 if recipe else value.dtype)):
                        raise ValueError(f"checkpoint parameter differs from delta shape or dtype: {name}")
                    expected_edited[name] = digest_tensor((value + deltas[name]).to(value.dtype) if name in deltas else value)
            if arm == "targeted" and {name: digest_tensor(value) for name, value in state.items()} != expected_edited:
                raise ValueError("edited checkpoint differs from original plus declared deltas")
            if arm == "random":
                with torch.no_grad():
                    for name, delta in random.items():
                        value = state[name]
                        delta, applied_target, applied_random, adjustment = match_realized_random(
                            value, deltas[name], delta, seed=repair.manifest.seed,
                        )
                        if torch.equal((value.double() + delta).to(value.dtype),
                                       (value.double() + deltas[name]).to(value.dtype)):
                            raise ValueError(f"random edit equals targeted edit at checkpoint precision: {name}")
                        matching[name] = {"target_l2": applied_target, "random_l2": applied_random}
                        if adjustment != {"scale": 1.0}:
                            matching[name]["post_rounding_adjustment"] = adjustment
                        value.copy_(value.double() + delta)
        elif arm == "random":
            matching = {name: {"target_l2": deltas[name].norm().item(), "random_l2": delta.norm().item()}
                        for name, delta in random.items()}
        for prompt_id in ids:
            name = f"audit/predictions/{arm}/{prompt_id}.json"
            path = store.path(name)
            if path.exists():
                cached = json.loads(path.read_bytes())
                if set(cached) != {"cache_key", "arm", "prompt_id", "prediction"} or (
                    cached["cache_key"], cached["arm"], cached["prompt_id"]
                ) != (cache_key, arm, prompt_id):
                    raise ValueError(f"prediction cache inputs differ: {name}")
                prediction = cached["prediction"]
                if (set(prediction) != {"text", "status"} or not isinstance(prediction["text"], str)
                    or prediction["status"] not in {"complete", "input_over_limit", "generation_limit"}):
                    raise ValueError(f"invalid cached prediction: {name}")
            else:
                prediction = (synthetic_prediction(arm, prompts[prompt_id]) if synthetic and not recipe
                              else generate(model, prompts[prompt_id], protocol))
                write_json(store, name, {
                    "cache_key": cache_key, "arm": arm, "prompt_id": prompt_id, "prediction": prediction,
                })
            predictions[arm, prompt_id] = prediction
        if recipe or not synthetic:
            del state, model
    return predictions, matching
