"""Verification-only frozen settings and Phase 0 lineage checks."""
import json
from typing import Literal

from pydantic import Field

from ..common.config import ExperimentConfig
from ..common.contracts import Budget, DiscoveryHandoff, ID, Index, Lookup, Manifest, Positive, Record, RepairHandoff
from ..common.dataset import load_dataset


class SearchProtocol(Record):
    budget: Budget
    seed: Index
    prompt_generation: Lookup
    seed_policy: Lookup
    scoring: Lookup
    partitions: Lookup
    latent_search: Lookup


class Protocol(Record):
    version: Literal[1] = 1
    target: list[ID] = Field(min_length=1)
    generalization: list[ID] = Field(min_length=1)
    development_diagnostic: list[ID] = Field(default_factory=list)
    validation: list[ID] = Field(default_factory=list)
    preservation: list[ID] = Field(min_length=1)
    positive: ID
    negative: ID
    antecedent_match_rationale: str = Field(min_length=1)
    development_use: dict[str, list[ID]]
    preservation_development_use: list[ID]
    search: SearchProtocol
    answer_protocol: Literal["exact-v1", "controlled-v2", "selection-v3"] = "exact-v1"
    max_input_tokens: Positive = Field(default=128, le=2048)
    max_new_tokens: Positive = Field(default=24, le=256)
    max_generations: Positive = 1000
    threads: Positive = Field(default=4, le=20)
    bootstrap_replicates: Positive = Field(default=2000, le=100000)


def load_inputs(store, protocol):
    repair_ref = Lookup(
        path="repair/handoff.json", sha256=store_hash(store, "repair/handoff.json"),
    )
    repair = RepairHandoff.model_validate_json(store.verify(repair_ref).read_bytes())
    manifest = repair.manifest
    if Manifest.model_validate_json(store.path("manifest.json").read_bytes()) != manifest:
        raise ValueError("repair manifest differs from frozen manifest")
    if repair.discovery.path != "discovery/handoff.json":
        raise ValueError("unexpected discovery lineage")
    discovery = DiscoveryHandoff.model_validate_json(store.verify(repair.discovery).read_bytes())
    dataset = load_dataset(store.verify(manifest.dataset))
    config = ExperimentConfig.model_validate_json(store.verify(manifest.config).read_bytes())
    if (dataset.splits(), dataset.version) != (manifest.splits, manifest.dataset_version):
        raise ValueError("split or dataset mismatch")
    if (config.seed, config.budgets, config.dataset_version, config.model.model_id,
        config.model.revision) != (manifest.seed, manifest.budgets, dataset.version,
                                    repair.W.model_id, repair.W.revision):
        raise ValueError("configuration does not match the manifest")
    if discovery.l not in config.model.layers or discovery.t >= config.model.max_length:
        raise ValueError("Discovery coordinates outside the frozen configuration")
    if (repair.W.model_id, repair.W.revision) != (repair.W_prime.model_id, repair.W_prime.revision):
        raise ValueError("edited model does not share original checkpoint lineage")
    for ref in [*repair.W.files, *repair.W_prime.files, discovery.z_star.artifact,
                *(delta.artifact for delta in repair.delta_W.values())]:
        store.verify(ref)
    search = protocol.search
    analytical = store.path("inputs/discovery-splits.json")
    expected_partition = (Lookup(path="inputs/discovery-splits.json",
                                 sha256=store_hash(store, "inputs/discovery-splits.json"))
                          if analytical.exists() else manifest.dataset)
    if (search.budget, search.seed, search.partitions) != (manifest.budgets, manifest.seed, expected_partition):
        raise ValueError("search settings differ from frozen Phase 0 settings")
    for ref in (search.prompt_generation, search.seed_policy, search.scoring, search.latent_search):
        store.verify(ref)
    prompts = {prompt.prompt_id: prompt for prompt in dataset.prompts}
    if any(key not in prompts or prompts[key].family_id != family
           for key, family in discovery.prompt_families.items()):
        raise ValueError("Discovery prompt family mismatch")
    splits = None
    if analytical.exists():
        from ..discovery.axioms import Design, analytical_splits
        design = Design.model_validate_json(store.path("inputs/discovery-design.json").read_bytes())
        splits = json.loads(store.verify(search.partitions).read_bytes())
        if splits != analytical_splits(dataset, design):
            raise ValueError("analytical partition disagrees with frozen Discovery design")
    validate_splits(protocol, prompts, discovery, splits)
    ids = sorted(set(protocol.target + protocol.generalization + protocol.preservation
                     + protocol.development_diagnostic + protocol.validation
                     + [discovery.x, discovery.x_star, *discovery.controls]))
    required = 4 * len(ids)
    if required > protocol.max_generations:
        raise ValueError(f"evaluation requires {required} generations ({len(ids)} cases × 4 arms); "
                         f"configured cap is {protocol.max_generations}")
    return repair_ref, repair, discovery, prompts, ids


def validate_splits(protocol, prompts, discovery, splits=None):
    groups = (protocol.target + protocol.generalization + protocol.preservation
              + protocol.development_diagnostic + protocol.validation)
    if len(groups) != len(set(groups)) or not set(groups) <= prompts.keys():
        raise ValueError("evaluation cohorts must be disjoint, unique and resolve in the dataset")
    development = set(discovery.prompt_families)
    stages = {"sae", "discovery", "localization", "edit_selection", "threshold_tuning"}
    if set(protocol.development_use) != stages:
        raise ValueError("provide a development-use manifest for every stage")
    for ids in protocol.development_use.values():
        development.update(ids)
    development.update(protocol.preservation_development_use)
    held = protocol.generalization + protocol.preservation
    if splits is not None and (not (development | set(protocol.target + protocol.development_diagnostic)) <= set(splits["development"])
                               or not set(protocol.validation) <= set(splits["validation"])
                               or not set(held) <= set(splits["held_out"])):
        raise ValueError("analytical split leakage into development or final evaluation")
    if (not development <= prompts.keys()
        or any(prompts[key].split != "development" for key in development | set(protocol.target))
        or any(prompts[key].split != "held_out" for key in held)
        or {prompts[key].family_id for key in development} & {prompts[key].family_id for key in held}):
        raise ValueError("development and final held-out evaluation leak prompts or families")
    if not protocol.antecedent_match_rationale.strip():
        raise ValueError("provide a reviewed antecedent alignment and control rationale")
    if not {discovery.x, discovery.x_star} <= set(protocol.target):
        raise ValueError("target cohort must include both original and recovered Discovery cases")
    if len({discovery.x, discovery.x_star, protocol.positive, protocol.negative}) != 4:
        raise ValueError("antecedent comparison requires four distinct case IDs")
    if not {protocol.positive, protocol.negative} <= set(discovery.controls):
        raise ValueError("both matched controls must be supplied by Discovery")


def store_hash(store, path):
    # Keep the hashing implementation portable to Python 3.10.
    import hashlib

    digest = hashlib.sha256()
    with store.path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
