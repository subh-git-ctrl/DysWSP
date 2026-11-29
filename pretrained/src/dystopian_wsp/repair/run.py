"""Run or resume causal localization and constrained local repair."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from ..common.artifacts import ArtifactStore
from ..common.config import ExperimentConfig
from ..common.contracts import (
    DiscoveryHandoff, Edit, InterventionEvidence, Lookup, Manifest, RepairHandoff, Threshold,
)
from ..common.dataset import load_dataset
from .acceptance import evaluate, measure
from .checkpoint import TARGET_MODEL, TARGET_REVISION, load_base, read_tensor, save_delta_checkpoint
from .edit import EditProgram, heuristic_programs, temporary_program
from .localize import METRIC, checked_score, components, screen
from .scoring import ExpectedAnswerScorer
from .settings import load_settings


def lookup(store, name):
    data = store.path(name).read_bytes()
    return Lookup(path=name, sha256=hashlib.sha256(data).hexdigest()), data


def json_artifact(store, name, value):
    return store.write(name, (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def saved_stage(store, name):
    receipt = name.removesuffix(".json") + ".ref.json"
    if not store.path(receipt).is_file():
        return None
    reference = Lookup.model_validate_json(store.path(receipt).read_bytes())
    if reference.path != name:
        raise ValueError(f"unexpected stage reference: {reference.path}")
    return json.loads(store.verify(reference).read_bytes())


def commit_stage(store, name, value):
    reference = json_artifact(store, name, value)
    store.json(name.removesuffix(".json") + ".ref.json", reference)
    return reference


def discovery_inputs(store, config):
    manifest_ref, manifest_data = lookup(store, "manifest.json")
    manifest = Manifest.model_validate_json(manifest_data)
    frozen = ExperimentConfig.model_validate_json(store.verify(manifest.config).read_bytes())
    dataset = load_dataset(store.verify(manifest.dataset))
    discovery_ref, handoff_data = lookup(store, "discovery/handoff.json")
    handoff = DiscoveryHandoff.model_validate_json(handoff_data)
    latent = read_tensor(store, handoff.z_star)
    if latent.ndim != 1 or latent.numel() == 0:
        raise ValueError("Discovery terminal latent must be a nonempty vector")
    if len(set(handoff.F)) != len(handoff.F):
        raise ValueError("duplicate Discovery feature IDs")
    if (dataset.version, dataset.splits()) != (manifest.dataset_version, manifest.splits):
        raise ValueError("manifest does not match the frozen dataset")
    if (frozen.model.model_id, frozen.model.revision, frozen.dataset_version,
        frozen.budgets, frozen.seed) != (manifest.model.model_id, manifest.model.revision,
                                        manifest.dataset_version, manifest.budgets, manifest.seed):
        raise ValueError("frozen experiment settings differ from the manifest")
    split_file = store.path("inputs/discovery-splits.json")
    development = set(json.loads(split_file.read_bytes())["development"]) if split_file.exists() else set(
        manifest.splits["development"])
    if split_file.exists() and not {*handoff.prompt_families, *config.preservation_prompt_ids} <= development:
        raise ValueError("repair input leaks a non-development analytical split")
    max_length = frozen.model.max_length
    if manifest.model.model_id == TARGET_MODEL and manifest.model.revision != TARGET_REVISION:
        raise ValueError(f"SmolLM2 checkpoint revision must be {TARGET_REVISION}")
    if (handoff.l not in config.layers or not set(config.layers) <= set(frozen.model.layers)
            or handoff.t >= max_length):
        raise ValueError("Discovery coordinates or screening layers differ from frozen settings")
    by_id = {prompt.prompt_id: prompt for prompt in dataset.prompts}
    for prompt_id, family_id in handoff.prompt_families.items():
        prompt = by_id.get(prompt_id)
        if prompt is None or prompt.family_id != family_id or prompt.split != "development":
            raise ValueError(f"Discovery prompt must match a frozen development family: {prompt_id}")
    if len(set(handoff.controls)) != len(handoff.controls):
        raise ValueError("duplicate matched control")
    if len({row.prompt_id for row in handoff.rubric_evidence}) != len(handoff.rubric_evidence):
        raise ValueError("duplicate Discovery rubric evidence")
    target = by_id[handoff.x_star]
    controls = [by_id[prompt_id] for prompt_id in handoff.controls]
    preservation = []
    for prompt_id in config.preservation_prompt_ids:
        prompt = by_id.get(prompt_id)
        if prompt is None or prompt.split != "development" or prompt == target or prompt in controls:
            raise ValueError(f"invalid additional development preservation prompt: {prompt_id}")
        preservation.append(prompt)
    return manifest_ref, manifest, discovery_ref, handoff, max_length, target, controls, preservation


def run(output, config, external_programs=(), *, fixture=None):
    store = ArtifactStore(output)
    inputs = discovery_inputs(store, config)
    manifest_ref, manifest, discovery_ref, discovery, max_length, target, controls, preservation = inputs
    external_programs = list(external_programs)
    if (len(external_programs) > config.max_programs
            or len({program.program_id for program in external_programs}) != len(external_programs)
            or any(program.origin != "external" or program.program_id.startswith("heuristic-")
                   or len(program.operations) > config.max_operations for program in external_programs)):
        raise ValueError("invalid external program origin, ID or search budget")
    layers = [discovery.l, *(layer for layer in config.layers if layer != discovery.l)]
    site_count = len(layers) * len(config.kinds)
    possible_programs = config.max_programs if config.heuristic_factors else len(external_programs)
    development_count = 1 + len(controls) + len(preservation)
    screen_cost = development_count + 4 * site_count * len(controls)
    projected = screen_cost + possible_programs * development_count
    limit = min(config.forward_passes, manifest.budgets.forward_passes)
    if (projected > limit or site_count + possible_programs > manifest.budgets.candidates
            or screen_cost > config.causal_forward_passes
            or possible_programs * development_count > config.acceptance_forward_passes):
        raise ValueError(
            f"Repair requires up to {projected} forwards and {site_count + possible_programs} "
            f"candidates; frozen limits are {limit} and {manifest.budgets.candidates}"
        )

    settings_file = store.path("inputs/discovery-settings.json")
    token_from_end = json.loads(settings_file.read_bytes())["token_from_end"] if settings_file.exists() else None
    json_artifact(store, "repair/inputs.json", {
        "manifest": manifest_ref.model_dump(), "discovery": discovery_ref.model_dump(),
        "config": config.model_dump(), "external_programs": [p.model_dump() for p in external_programs],
        "metric": METRIC, "position_protocol": "official_chat_template_unpadded", "token_from_end": token_from_end,
        "discovery_coordinates": {"activation_id": discovery.activation_id, "layer": discovery.l,
                                  "position": discovery.t, "feature_ids": discovery.F},
        "projected_forward_passes": projected, "evidence": manifest.evidence,
    })
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(config.cpu_threads)
        if fixture is not None:
            if manifest.evidence != "synthetic":
                raise ValueError("scripted scorer requires synthetic evidence")
            adapter, scorer = fixture()
        else:
            runtime = ExperimentConfig.model_validate_json(store.verify(manifest.config).read_bytes()).model
            adapter = load_base(store, manifest.model, runtime)
            position_options = {} if token_from_end is None else {"token_from_end": token_from_end}
            scorer = ExpectedAnswerScorer(adapter, max_length, discovery.t, config.max_answer_tokens,
                                         **position_options)
        scorer.prepare([target, *controls, *preservation])
        if fixture is None and token_from_end is not None and scorer.positions[target.prompt_id] != discovery.t:
            raise ValueError("recovered activation token differs from the frozen Discovery template")
        sites = components(adapter.model, layers, config.kinds)
        return finish(store, config, manifest, discovery_ref, discovery, target, controls,
                      preservation, sites, adapter.model, scorer, external_programs, screen_cost)
    finally:
        torch.set_num_threads(previous_threads)


def finish(store, config, manifest, discovery_ref, discovery, target, controls, preservation,
           sites, model, scorer, external_programs, screen_cost):
    localization_path = "repair/localization.json"
    localization = saved_stage(store, localization_path)
    if localization is None:
        localization = screen(sites, target, controls, discovery.t, scorer,
                              config.min_interchange_gain, config.min_specificity)
        for prompt in preservation:
            localization["baseline"][prompt.prompt_id] = checked_score(scorer, prompt)
        localization["forward_passes"] = screen_cost
        commit_stage(store, localization_path, localization)
    ranking = localization["ranking"]
    proposals = external_programs + heuristic_programs(
        ranking, config.heuristic_factors, config.max_programs - len(external_programs),
    )
    json_artifact(store, "repair/programs.json", [program.model_dump() for program in proposals])

    evidence = [
        InterventionEvidence(component_id=row["component_id"], intervention_id=row["intervention_id"],
                             score=row["effect"], metric=f"{METRIC}:after-minus-before")
        for row in localization["interventions"] if row["method"] == "interchange"
    ]
    evidence_by_id = {row.intervention_id: row.component_id for row in evidence}
    edited, deltas, edit_log, summaries = manifest.model, {}, [], []
    accepted = None
    for index, program in enumerate(proposals):
        trial = f"repair/trials/{index}.json"
        if accepted is not None:
            report = {
                "program": program.model_dump(), "outcome": "rejected", "forward_passes": 0,
                "reasons": ["search stopped after first acceptable proposal"],
                "tensor_stats": {}, "development": [], "rollback": None,
            }
        elif (report := saved_stage(store, trial)) is not None:
            if report["program"] != program.model_dump():
                raise ValueError("saved trial program differs from frozen proposal")
            if report["outcome"] == "accepted":
                with temporary_program(model, program) as (originals, parameters):
                    stats, changes = measure(originals, parameters)
                if stats != report["tensor_stats"]:
                    raise ValueError("resumed edit differs from the accepted trial")
        else:
            report, changes = evaluate(
                model, program, ranking, target, [*controls, *preservation], scorer,
                localization["baseline"], config,
            )
        trial_ref = commit_stage(store, trial, report)
        summaries.append({
            "ref": trial_ref.model_dump(), "program_id": program.program_id,
            "outcome": report["outcome"], "forward_passes": report["forward_passes"],
        })
        if report["outcome"] == "accepted":
            accepted = program.program_id
            edited, deltas = save_delta_checkpoint(
                store, manifest.model, accepted, changes, report["tensor_stats"],
            )
        for operation in program.operations:
            if evidence_by_id.get(operation.intervention_id) != operation.component_id:
                continue  # Invalid references are retained in the detailed trial artifact.
            statistics = report["tensor_stats"].get(operation.parameter, {})
            edit_log.append(Edit(
                intervention_id=operation.intervention_id, component_id=operation.component_id,
                parameter=operation.parameter, operation=operation.operation,
                measured_magnitude=statistics.get("absolute_l2", 0.0),
                outcome=report["outcome"],
            ))

    json_artifact(store, "repair/decision.json", {
        "outcome": "accepted" if accepted else "no_acceptable_repair",
        "accepted_program": accepted, "trials": summaries, "evidence": manifest.evidence,
        "reason": ("accepted" if accepted else "no_causally_supported_projection" if not any(
            row["status"] == "selected" and row["parameter"] for row in ranking) else "no_edit_passed_constraints"),
        "causal_forward_passes": screen_cost,
        "acceptance_forward_passes": sum(row["forward_passes"] for row in summaries),
        "forward_passes": screen_cost + sum(row["forward_passes"] for row in summaries),
    })
    handoff = RepairHandoff(
        discovery=discovery_ref, W=manifest.model, W_prime=edited, delta_W=deltas,
        C=[row["component_id"] for row in ranking], IE_scores=evidence, edit_log=edit_log,
        tau=Threshold(value=config.min_interchange_gain,
                      meaning="Minimum mean target interchange effect in after-minus-before probability"),
        epsilon=Threshold(value=config.per_tensor_absolute,
                          meaning="Maximum absolute L2 norm of an accepted tensor delta"),
        manifest=manifest,
    )
    store.json("repair/handoff.json", handoff)
    return handoff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/repair.toml"))
    parser.add_argument("--program", action="append", type=Path, default=[])
    args = parser.parse_args()
    try:
        run(args.output, load_settings(args.config),
            [EditProgram.model_validate_json(path.read_bytes()) for path in args.program])
    except (ValueError, OSError) as error:
        parser.exit(1, f"Repair failed: {error}\n")


if __name__ == "__main__":
    main()
