"""Exercise all contracts using synthetic records and deterministic tiny tensors."""
from pathlib import Path

import torch

from .common.artifacts import ArtifactStore
from .common.config import load_config
from .common.contracts import (
    AuditHandoff, DiscoveryHandoff, Edit, Failure, InterventionEvidence,
    RepairHandoff, Rubric, Threshold,
)
from .common.dataset import load_dataset
from .common.manifest import checkpoint_reference, freeze_manifest
from .common.seed import seed_all
from .common.validation import validate_chain
from .models.fixture import FixtureModel


def run_smoke(config_path: Path, dataset_path: Path, output: Path) -> None:
    config = load_config(config_path)
    dataset = load_dataset(dataset_path)
    if config.model.model_id != "offline-fixture" or dataset.version != "synthetic-v1":
        raise ValueError("smoke requires the offline fixture config and dataset")
    seed_all(config.seed)
    store = ArtifactStore(output)
    weights = torch.zeros(4)
    delta = torch.tensor([0.125, 0, 0, 0])
    for name, values in (("original", weights), ("edited", weights + delta)):
        store.tensor(f"checkpoints/{name}.pt", "fixture.weight", values)

    def model_ref(name):
        return checkpoint_reference(
            store, name, config.model.model_id, config.model.revision,
            [f"checkpoints/{name}.pt"],
        )

    manifest = freeze_manifest(
        store, "contract-smoke", config_path, dataset_path, model_ref("original"),
        evidence="synthetic",
    )
    prompts = {prompt.prompt_id: prompt for prompt in dataset.prompts}
    activation = FixtureModel(config.seed).extract([prompts["p2"]], config.model)[0]

    def rubric(prompt_id):
        return Rubric(
            prompt_id=prompt_id, specificity=1.0, factual_anchoring=0.5,
            abstraction_drift=0.0, normative_sensitivity=0.0,
            rationale="Synthetic placeholder for contract verification",
        )

    discovery = DiscoveryHandoff(
        activation_id="fixture-p2", x="p1", x_star="p2", l=activation.layer, t=0,
        z_star=store.tensor("activations/p2.pt", "z", activation.values[0]), F=[0],
        prompt_families={key: prompts[key].family_id for key in ("p1", "p2", "p3")},
        rubric_evidence=[rubric(key) for key in ("p1", "p2", "p3")], controls=["p3"],
    )
    discovery_ref = store.json("discovery/handoff.json", discovery)
    repair = RepairHandoff(
        discovery=discovery_ref,
        W=manifest.model, W_prime=model_ref("edited"),
        delta_W={"fixture.weight": store.tensor("repair/delta.pt", "fixture.weight", delta)},
        C=["fixture"], IE_scores=[InterventionEvidence(
            intervention_id="fixture-intervention", component_id="fixture",
            score=0.5, metric="synthetic placeholder",
        )],
        tau=Threshold(value=0.25, meaning="Synthetic minimum intervention score"),
        epsilon=Threshold(value=0.25, meaning="Maximum L2 norm per accepted parameter delta"),
        edit_log=[Edit(
            intervention_id="fixture-intervention", component_id="fixture",
            parameter="fixture.weight", operation="add",
            measured_magnitude=delta.norm().item(), outcome="accepted",
        )],
        manifest=manifest,
    )
    repair_ref = store.json("repair/handoff.json", repair)
    audit = AuditHandoff(
        repair=repair_ref,
        W_prime=repair.W_prime, B=config.budgets, seed=config.seed,
        D_migrated=[Failure(failure_id="fixture-new", prompt_id="p4", axiom_id="factual", kind="new")],
        rubric_scores=[rubric("p4")],
    )
    store.json("audit/handoff.json", audit)
    validate_chain(store)
