"""Freeze inputs and package versions for a run."""
from importlib.metadata import version
from pathlib import Path
import platform

from .artifacts import ArtifactStore, digest_file
from .config import load_config
from .contracts import Lookup, Manifest, ModelRef
from .dataset import load_dataset


def checkpoint_reference(store: ArtifactStore, checkpoint_id: str, model_id: str,
                         revision: str, paths: list[str]) -> ModelRef:
    """Hash explicitly selected files without loading checkpoint tensors."""
    return ModelRef(
        checkpoint_id=checkpoint_id, model_id=model_id, revision=revision,
        files=[Lookup(path=name, sha256=digest_file(store.path(name))) for name in sorted(paths)],
    )


def freeze_manifest(store: ArtifactStore, run_id: str, config_path: Path,
                    dataset_path: Path, model: ModelRef, *,
                    evidence: str) -> Manifest:
    config = load_config(config_path)
    dataset = load_dataset(dataset_path)
    if (config.model.model_id, config.model.revision, config.dataset_version) != (
        model.model_id, model.revision, dataset.version
    ):
        raise ValueError("model identity, revision and dataset must match configuration")
    for ref in model.files:
        store.verify(ref)
    packages = {name: version(name) for name in ("torch", "transformers", "numpy", "pydantic")}
    manifest = Manifest(
        run_id=run_id, evidence=evidence, model=model, dataset_version=dataset.version,
        dataset=store.json("inputs/dataset.json", dataset), splits=dataset.splits(),
        seed=config.seed, budgets=config.budgets,
        package_versions={"python": platform.python_version(), **packages},
        config=store.json("inputs/config.json", config),
    )
    store.json("manifest.json", manifest)
    return manifest
