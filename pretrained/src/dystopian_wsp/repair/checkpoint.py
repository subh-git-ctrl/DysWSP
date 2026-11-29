"""Check base checkpoint identity and reconstruct edited models from recorded deltas."""
from pathlib import PurePosixPath

import torch

from ..common.manifest import checkpoint_reference
from ..common.config import ExperimentConfig
from ..common.contracts import ModelRef, Record, TensorRef
from ..models.adapter import DTYPES, LocalCausalLM
from .acceptance import tensor_digest

TARGET_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
TARGET_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


class DeltaRecipe(Record):
    base: ModelRef
    deltas: dict[str, TensorRef]
    before_sha256: dict[str, str]
    after_sha256: dict[str, str]


def read_tensor(store, reference):
    payload = torch.load(store.verify(reference.artifact), map_location="cpu", weights_only=True)
    value = payload.get(reference.key) if isinstance(payload, dict) else None
    if (not isinstance(value, torch.Tensor) or list(value.shape) != reference.shape
            or str(value.dtype) != reference.dtype or not value.is_floating_point()
            or not torch.isfinite(value).all()):
        raise ValueError(f"invalid tensor at {reference.artifact.path}")
    return value


def load_base(store, reference, runtime=None):
    if reference.model_id == TARGET_MODEL and reference.revision != TARGET_REVISION:
        raise ValueError(f"SmolLM2 checkpoint revision must be {TARGET_REVISION}")
    parents = {PurePosixPath(file.path).parent for file in reference.files}
    if len(parents) != 1 or next(iter(parents)) == PurePosixPath("."):
        raise ValueError("base checkpoint files must reside in one run-relative checkpoint directory")
    paths = {store.verify(file) for file in reference.files}
    directory = store.path(next(iter(parents)).as_posix())
    if paths != {path for path in directory.rglob("*") if path.is_file()}:
        raise ValueError("checkpoint directory has files outside its frozen identity")
    if directory / "config.json" not in paths or not any(path.suffix == ".safetensors" for path in paths):
        raise ValueError("expected a local Hugging Face safetensors checkpoint")
    adapter = LocalCausalLM(
        directory, dtype=DTYPES[runtime.precision] if runtime else torch.float32,
        template_options=runtime.template_options if runtime else None,
    )
    if reference.model_id == TARGET_MODEL:
        model = adapter.model
        config = model.config
        signature = (type(model).__name__, config.num_hidden_layers, config.hidden_size,
                     config.num_attention_heads, config.num_key_value_heads, config.vocab_size,
                     sum(parameter.numel() for parameter in model.parameters()))
        if signature != ("LlamaForCausalLM", 30, 576, 9, 3, 49_152, 134_515_008):
            raise ValueError("local checkpoint architecture differs from the verified SmolLM2 model")
    for name, parameter in adapter.model.named_parameters():
        if not torch.isfinite(parameter).all():
            raise ValueError(f"non-finite base parameter: {name}")
    return adapter


def save_delta_checkpoint(store, base, program_id, deltas, stats):
    references = {
        name: store.tensor(f"repair/deltas/{index}.pt", name, delta)
        for index, (name, delta) in enumerate(sorted(deltas.items()))
    }
    recipe = DeltaRecipe(
        base=base, deltas=references,
        before_sha256={name: stats[name]["before_sha256"] for name in references},
        after_sha256={name: stats[name]["after_sha256"] for name in references},
    )
    ref = store.json("repair/delta-checkpoint.json", recipe)
    model = checkpoint_reference(
        store, f"repair-{program_id}-{ref.sha256[:12]}", base.model_id, base.revision,
        [ref.path, *(value.artifact.path for value in references.values())],
    )
    return model, references


@torch.no_grad()
def reconstruct(store, handoff):
    """Load the immutable base, verify the recipe, and apply exact accepted deltas."""
    runtime = ExperimentConfig.model_validate_json(store.verify(handoff.manifest.config).read_bytes()).model
    for ref in handoff.W_prime.files:
        store.verify(ref)
    if not handoff.delta_W:
        if handoff.W_prime != handoff.W:
            raise ValueError("no-edit handoff must reference the original checkpoint")
        return load_base(store, handoff.W, runtime)
    ref = next((file for file in handoff.W_prime.files
                if file.path == "repair/delta-checkpoint.json"), None)
    if ref is None:
        raise ValueError("missing checkpoint recipe")
    recipe = DeltaRecipe.model_validate_json(store.verify(ref).read_bytes())
    names = handoff.delta_W.keys()
    if (recipe.base != handoff.W or recipe.deltas != handoff.delta_W
            or recipe.before_sha256.keys() != names or recipe.after_sha256.keys() != names
            or {file.path: file for file in handoff.W_prime.files}
            != {file.path: file for file in [ref, *(value.artifact for value in recipe.deltas.values())]}
            or (handoff.W_prime.model_id, handoff.W_prime.revision) != (
                handoff.W.model_id, handoff.W.revision)):
        raise ValueError("checkpoint recipe differs from the handoff")
    adapter = load_base(store, handoff.W, runtime)
    parameters = dict(adapter.model.named_parameters())
    for name, reference in recipe.deltas.items():
        weight = parameters.get(name)
        delta = read_tensor(store, reference)
        if (weight is None or delta.shape != weight.shape or delta.dtype != torch.float64
                or tensor_digest(weight) != recipe.before_sha256[name]):
            raise ValueError(f"checkpoint parameter identity mismatch: {name}")
        weight.copy_(weight.double() + delta)
        if tensor_digest(weight) != recipe.after_sha256[name]:
            raise ValueError(f"edited checkpoint digest mismatch: {name}")
    return adapter
