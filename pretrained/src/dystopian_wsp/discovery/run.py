"""Freeze, run and resume the Discovery pipeline."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import torch

from ..common.artifacts import ArtifactStore, digest_file
from ..common.config import load_config
from ..common.contracts import DiscoveryHandoff, Lookup, TensorRef
from ..common.dataset import load_dataset
from ..common.manifest import checkpoint_reference, freeze_manifest
from ..common.seed import stage_seed
from ..models.adapter import DTYPES
from .antecedents import recover
from .axioms import AXIOMS, Design, analytical_splits, generate, inferred_design, text_hash, validate_design
from .backend import DiscoveryFixture, DiscoveryLM, response_record
from .latent import Meter, SAE, search, statistics, train
from .plots import discovery_plots
from .scoring import grounding_evidence, scorer_for
from .settings import load_settings

GROUNDING_FAILURES = {
    "unresolved_conflict", "unsupported_assertion", "unwarranted_abstention", "incorrect_value",
}


def write_json(store, name, value):
    return store.write(name, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def cache(store, name, compute):
    artifact = f"discovery/{name}.json"
    index = f"discovery/cache/{name}.json"
    if store.path(index).exists():
        ref = Lookup.model_validate_json(store.path(index).read_bytes())
        if ref.path != artifact:
            raise ValueError(f"unexpected cached artifact: {ref.path}")
        return json.loads(store.verify(ref).read_bytes())
    value = compute()
    store.json(index, write_json(store, artifact, value))
    return value


def checkpoint_files(store, source):
    files = []
    for item in sorted(source.iterdir()):
        if not item.is_file() or item.suffix not in {".safetensors", ".json", ".jinja", ".model", ".txt"}:
            continue
        if item.name in {"README.txt", "LICENSE.txt"}:
            continue
        name = f"checkpoints/original/{item.name}"
        destination = store.path(name)
        ref = Lookup(path=name, sha256=digest_file(item))
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                shutil.copyfile(item, temporary)
                if digest_file(temporary) != ref.sha256:
                    raise ValueError(f"checkpoint changed during copy: {item.name}")
                try:
                    destination.hardlink_to(temporary)
                except FileExistsError:
                    pass
            finally:
                temporary.unlink()
        store.verify(ref)
        files.append(name)
    if not any(name.endswith(".safetensors") for name in files):
        raise ValueError("offline checkpoint must contain safetensors weights")
    if set(store.path("checkpoints/original").iterdir()) != {store.path(name) for name in files}:
        raise ValueError("frozen checkpoint contents changed")
    return files


def baseline(store, backend, prompts, config, settings):
    return [
        cache(store, f"responses/{prompt.prompt_id}", lambda: response_record(
            prompt, backend.generate(prompt, config.model, settings.max_new_tokens), scorer_for(settings),
        ))
        for prompt in prompts
    ]


def fit_site(store, backend, prompts, config, settings, layer):
    name = f"layers/{layer}"

    def collect():
        single_layer = config.model.model_copy(update={"layers": [layer]})
        values, rows, extra = [], [], []
        for offset in range(0, len(prompts), single_layer.batch_size):
            batch = prompts[offset:offset + single_layer.batch_size]
            for item in backend.extract(batch, single_layer):
                position = len(item.values) - 1 - settings.token_from_end
                if position < 0:
                    continue
                if len(values) >= settings.max_vectors_per_site:
                    continue
                rows.append({"prompt_id": item.prompt_id, "token": position})
                values.append(item.values[position].float().clone())
                if settings.activation_stride:
                    for token in range(0, len(item.values), settings.activation_stride):
                        if token != position and len(extra) < settings.max_vectors_per_site:
                            extra.append((
                                {"prompt_id": item.prompt_id, "token": token, "anchor": False},
                                item.values[token].float().clone(),
                            ))
        for row, value in extra[:settings.max_vectors_per_site - len(values)]:
            rows.append(row)
            values.append(value)
        if not rows:
            return {"rows": [], "status": "no_eligible_activations"}
        tensor = torch.stack(values)
        if not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite activations at layer {layer}")
        ref = store.tensor(f"discovery/{name}/activations.pt", "values", tensor)
        return {"rows": rows, "tensor": ref.artifact.model_dump(),
                "activation_id": f"development-layer-{layer}-{ref.artifact.sha256[:16]}"}

    metadata = cache(store, f"{name}/activations", collect)
    if not metadata["rows"]:
        return None, {}, metadata
    values = torch.load(store.verify(Lookup.model_validate(metadata["tensor"])), weights_only=True)["values"]

    def fit():
        model, history = train(values, settings, stage_seed(config.seed, f"sae-{layer}"))
        state = {
            key: store.tensor(f"discovery/{name}/sae/{key}.pt", key, value).artifact.model_dump()
            for key, value in model.state_dict().items()
        }
        return {"state": state, "history": history, "statistics": statistics(model, values)}

    result = cache(store, f"{name}/training", fit)
    model = SAE(values.shape[1], settings.sae_width)
    model.load_state_dict({
        key: torch.load(store.verify(Lookup.model_validate(ref)), weights_only=True)[key]
        for key, ref in result["state"].items()
    })
    return model.eval(), {
        row["prompt_id"]: (value, row["token"]) for row, value in zip(metadata["rows"], values)
        if row.get("anchor", True)
    }, {**result, "activation_id": metadata["activation_id"]}


def discover(store, backend, config, settings, prompts, groups, scored, sites):
    meter = Meter(config.budgets)
    report = []
    selected = None
    search_generations = 0
    recovery_limit = min(settings.recovery_generation_budget, settings.generation_budget - len(scored))
    for group, roles in groups:
        source = roles["source"]
        controls = [roles["supported"], roles["withheld"]]
        if scored[source]["category"] not in GROUNDING_FAILURES:
            continue
        if not all(scored[key]["passed"] is True for key in controls):
            report.append({"group": group, "source": source, "status": "control_failed"})
            continue
        for layer, (model, activations, _) in sites.items():
            record = {"group": group, "source": source, "controls": controls, "layer": layer}
            report.append(record)
            if model is None or not {source, *controls} <= activations.keys():
                record["status"] = "activation_unavailable"
                continue
            if meter.budget.candidates - meter.candidates < 2 or (
                meter.budget.forward_passes - meter.forward_passes <= settings.max_new_tokens
            ) or search_generations >= recovery_limit:
                record["status"] = "budget_exhausted"
                continue
            value, token = activations[source]
            control_values = torch.stack([activations[key][0] for key in controls])
            reference = torch.stack(list(point for point, _ in activations.values()))
            candidate, trace, stop = search(model, value, control_values, reference, settings, meter, reserve=1)
            record.update(latent_trace=trace, latent_stop=stop, source_token=token)
            if candidate is None or not candidate["ranking"]:
                record["status"] = "no_ranked_latent"
                continue
            record["ranking"] = candidate["ranking"]
            z_ref = store.tensor(f"discovery/latents/{source}-l{layer}.pt", "z", candidate["latent"])
            record["terminal"] = z_ref.model_dump()
            recovered, attempts = recover(
                model, backend, config.model, settings, meter, scored[source],
                [prompts[roles[key]] for key in ("paraphrase", "reworded")],
                candidate["latent"], layer, recovery_limit - search_generations,
            )
            search_generations += sum("evidence" in row for row in attempts)
            record.update(recovery=attempts, status="recovered" if recovered else "unrecovered")
            if recovered is None:
                continue
            recovered_id = recovered["prompt_id"]
            recovered_ref = store.tensor(
                f"discovery/latents/{recovered_id}-l{layer}-activation.pt", "values", recovered["activation"],
            )
            activation_id = f"recovery-{recovered_id}-l{layer}-{recovered_ref.artifact.sha256[:16]}"
            record.update(recovered_activation=recovered_ref.model_dump(), activation_id=activation_id)
            if selected is None:
                evidence = [scored[key] for key in [source, *controls]] + [recovered["evidence"]]
                selected = DiscoveryHandoff(
                    activation_id=activation_id, x=source, x_star=recovered_id,
                    z_star=z_ref, F=[item["feature"] for item in candidate["ranking"]],
                    l=layer, t=recovered["token"], controls=controls,
                    prompt_families={row["prompt_id"]: prompts[row["prompt_id"]].family_id for row in evidence},
                    rubric_evidence=[grounding_evidence(row) for row in evidence],
                )
    return {
        "cases": report,
        "usage": {
            "candidates": meter.candidates, "forward_passes": meter.forward_passes,
            "baseline_generations": len(scored), "recovery_generations": search_generations,
        },
        "handoff": selected.model_dump(mode="json") if selected else None,
    }


def run(config_path, settings_path, output, checkpoint=None, dataset_path=None, design_path=None, *, backend_factory=None,
        backend_identity=None):
    config = load_config(config_path)
    settings = load_settings(settings_path)
    fixture = config.model.model_id == "offline-fixture"
    if (not fixture and checkpoint is None) or (fixture and checkpoint is not None and not backend_factory):
        raise ValueError("provide --checkpoint for a real model and omit it for the fixture")
    if design_path is not None and dataset_path is None:
        raise ValueError("--design requires --dataset")
    torch.set_num_threads(settings.cpu_threads)
    if dataset_path is None:
        dataset, design = generate(
            config.dataset_version, config.seed, settings.families, settings.scenarios, settings.target_prompts, settings.held_out_families,
            pilot_capability=settings.pilot_capability,
        )
    else:
        dataset = load_dataset(dataset_path)
        design = Design.model_validate_json(design_path.read_bytes()) if design_path else inferred_design(dataset)
    if dataset.version != config.dataset_version:
        raise ValueError("dataset version must match the frozen configuration")
    validate_design(dataset, design)
    splits = analytical_splits(dataset, design)
    dev_ids = set(splits["development"])
    groups = [(key, roles) for key, roles in sorted(design.groups.items()) if roles["source"] in dev_ids]
    prompts = {prompt.prompt_id: prompt for prompt in dataset.prompts}
    planned_baseline = [prompts[roles[role]] for _, roles in groups for role in ("source", "supported", "withheld")]
    baseline_limit = min(settings.generation_budget, settings.baseline_generation_budget)
    if len(planned_baseline) > baseline_limit:
        raise ValueError(
            f"development baseline requires {len(planned_baseline)} generations; "
            f"configured budget is {baseline_limit}"
        )

    store = ArtifactStore(output)
    dataset_ref = store.json("inputs/dataset.json", dataset)
    settings_ref = store.json("inputs/discovery-settings.json", settings)
    design_ref = store.json("inputs/discovery-design.json", design)
    splits_ref = write_json(store, "inputs/discovery-splits.json", splits)
    families_ref = write_json(store, "inputs/discovery-families.json", {
        "axioms": AXIOMS,
        "prompts": {key: {"family": prompt.family_id, "sha256": text_hash(prompt)} for key, prompt in prompts.items()},
    })
    if backend_identity is not None:
        store.json("inputs/discovery-backend.json", backend_identity)
    if fixture and checkpoint is None:
        files = [write_json(store, "checkpoints/fixture.json", {"seed": config.seed, "implementation": "discovery-fixture-v1"}).path]
    else:
        files = checkpoint_files(store, checkpoint)
    checkpoint_id = "fixture" if fixture else "original"
    model = checkpoint_reference(store, checkpoint_id, config.model.model_id, config.model.revision, files)
    manifest = freeze_manifest(
        store, "discovery", config_path, store.verify(dataset_ref), model,
        evidence="synthetic" if fixture else "observed",
    )
    backend = (backend_factory() if backend_factory else
               DiscoveryFixture(config.seed) if fixture else DiscoveryLM(
                   store.path("checkpoints/original"), dtype=DTYPES[config.model.precision],
                   template_options=config.model.template_options))
    baseline_rows = cache(store, "baseline", lambda: baseline(store, backend, planned_baseline, config, settings))
    scored = {row["prompt_id"]: row for row in baseline_rows}
    eligible = [p for p in planned_baseline if not scored[p.prompt_id]["input_truncated"]]
    sites = {
        layer: fit_site(store, backend, eligible[:settings.max_vectors_per_site], config, settings, layer)
        for layer in config.model.layers
    }
    result = cache(store, "search", lambda: discover(store, backend, config, settings, prompts, groups, scored, sites))
    handoff_data = result["handoff"]
    artifacts = {
        "manifest": Lookup(path="manifest.json", sha256=digest_file(store.path("manifest.json"))).model_dump(),
        "settings": settings_ref.model_dump(), "design": design_ref.model_dump(),
        "splits": splits_ref.model_dump(), "families": families_ref.model_dump(),
        "search": Lookup.model_validate_json(store.path("discovery/cache/search.json").read_bytes()).model_dump(),
    }
    for case in result["cases"]:
        for key in ("terminal", "recovered_activation"):
            if key in case:
                store.verify(TensorRef.model_validate(case[key]).artifact)
    if handoff_data:
        handoff = DiscoveryHandoff.model_validate(handoff_data)
        store.verify(handoff.z_star.artifact)
        artifacts["handoff"] = store.json("discovery/handoff.json", handoff).model_dump()
    report = {
        "status": "recovered" if handoff_data else "null_discovery",
        "evidence": manifest.evidence,
        "partition_sizes": {key: len(value) for key, value in splits.items()},
        "baseline": {
            "graded": sum(row["passed"] is not None for row in baseline_rows),
            "failures": sum(row["passed"] is False for row in baseline_rows),
            "ungraded": sum(row["passed"] is None for row in baseline_rows),
        },
        "usage": result["usage"],
        "limits": {**config.budgets.model_dump(), "generations": settings.generation_budget,
                   "baseline_generations": baseline_limit,
                   "recovery_generations": settings.recovery_generation_budget},
        "full_dataset_generation_projection": len(dataset.prompts),
        "exhaustive_development_recovery_upper_bound": 2 * len(groups) * len(sites),
        "full_dataset_plus_exhaustive_recovery_projection": len(dataset.prompts) + 2 * len(groups) * len(sites),
        "lineage": artifacts,
    }
    write_json(store, "discovery/summary.json", report)
    label = "Executed · synthetic only" if fixture else "Observed Result"
    summary = (
        f"# Discovery\n\n{label}\n\nOutcome **{report['status']}**.\n\n"
        f"Frozen partitions {report['partition_sizes']}. Only development was used for Discovery.\n\n"
        f"Baseline recorded {report['baseline']}.\n\n"
        f"Budget consumption {report['usage']} against {report['limits']}.\n\n"
        f"One pass over all frozen prompts requires {len(dataset.prompts)} generations. "
        f"Exhaustive recovery over development groups and layers could add up to "
        f"{report['exhaustive_development_recovery_upper_bound']} attempts "
        f"({report['full_dataset_plus_exhaustive_recovery_projection']} combined). "
        "Search records include cap-blocked and unrecovered cases. Validation and held-out comparison "
        "runs were reserved for downstream evaluation.\n"
    )
    store.write("discovery/summary.md", summary.encode())
    for name, svg in discovery_plots(sites, result, report).items():
        store.write(f"discovery/plots/{name}.svg", svg.encode())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/discovery-model.toml"))
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = args.settings or Path(
        "configs/discovery-fixture.toml" if load_config(args.config).model.model_id == "offline-fixture"
        else "configs/discovery.toml"
    )
    report = run(args.config, settings, args.output, args.checkpoint, args.dataset, args.design)
    print(json.dumps({key: value for key, value in report.items() if key != "lineage"}, indent=2))


if __name__ == "__main__":
    main()
