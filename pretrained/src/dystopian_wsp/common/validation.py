"""Validate a persisted three-stage artifact chain."""
import torch

from .artifacts import ArtifactStore
from .contracts import AuditHandoff, DiscoveryHandoff, Manifest, RepairHandoff, validate_audit
from .config import ExperimentConfig
from .dataset import load_dataset


def validate_chain(store: ArtifactStore) -> None:
    discovery = DiscoveryHandoff.model_validate_json(store.path("discovery/handoff.json").read_bytes())
    repair = RepairHandoff.model_validate_json(store.path("repair/handoff.json").read_bytes())
    audit = AuditHandoff.model_validate_json(store.path("audit/handoff.json").read_bytes())
    manifest = Manifest.model_validate_json(store.path("manifest.json").read_bytes())
    if repair.manifest != manifest:
        raise ValueError("repair manifest differs from the frozen manifest")
    for ref, expected in ((repair.discovery, "discovery/handoff.json"),
                          (audit.repair, "repair/handoff.json")):
        if ref.path != expected:
            raise ValueError(f"expected lineage reference to {expected}")
        store.verify(ref)
    validate_audit(audit, repair)
    dataset = load_dataset(store.verify(manifest.dataset))
    if dataset.splits() != manifest.splits or dataset.version != manifest.dataset_version:
        raise ValueError("manifest does not match the frozen dataset")
    families = {prompt.prompt_id: prompt.family_id for prompt in dataset.prompts}
    if any(families.get(key) != value for key, value in discovery.prompt_families.items()):
        raise ValueError("discovery family membership differs from the frozen dataset")
    config = ExperimentConfig.model_validate_json(store.verify(manifest.config).read_bytes())
    if (
        config.model.model_id, config.model.revision, config.dataset_version,
        config.seed, config.budgets,
    ) != (
        manifest.model.model_id, manifest.model.revision, manifest.dataset_version,
        manifest.seed, manifest.budgets,
    ) or discovery.l not in config.model.layers or discovery.t >= config.model.max_length:
        raise ValueError("manifest or discovery coordinates differ from the frozen configuration")
    for ref in repair.W.files + repair.W_prime.files:
        store.verify(ref)
    for ref in [discovery.z_star, *repair.delta_W.values()]:
        path = store.verify(ref.artifact)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        value = payload.get(ref.key)
        if not isinstance(value, torch.Tensor) or list(value.shape) != ref.shape or str(value.dtype) != ref.dtype:
            raise ValueError(f"tensor metadata mismatch: {ref.artifact.path}")
