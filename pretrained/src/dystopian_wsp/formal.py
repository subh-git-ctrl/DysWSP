"""Freeze and execute Path B, including the independent original-model panel."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
from time import perf_counter

import torch

from .common.artifacts import ArtifactStore, digest_file
from .common.config import ExperimentConfig, tomllib
from .common.contracts import Manifest
from .discovery.axioms import analytical_splits, generate, text_hash, validate_design
from .discovery.backend import DiscoveryLM, response_record
from .discovery.run import cache, write_json
from .discovery.scoring import scorer_for
from .discovery.settings import Settings
from .pipeline import pipeline
from .repair.settings import RepairConfig


def exposure_audit(dataset, splits, exposure):
    records = [row for stage in exposure["exposure_records"].values() for row in stage["prompts"]]
    fold = lambda text: " ".join(text.casefold().split())
    families = {row["family_id"] for row in records}
    texts = {fold(row["text"]) for row in records}
    held = [p for p in dataset.prompts if p.prompt_id in splits["held_out"]]
    family_overlap = sorted(families & {p.family_id for p in held})
    text_overlap = sorted(p.prompt_id for p in held if fold(p.text) in texts)
    if family_overlap or text_overlap:
        raise ValueError("formal held-out cases overlap prior development exposure")
    return {"exposed_families": sorted(families), "exposure_records": len(records),
            "held_out_families": sorted({p.family_id for p in held}), "held_out_cases": len(held),
            "family_overlap": family_overlap, "normalized_text_overlap": text_overlap}


def run(config_path, exposure_path, checkpoint, output):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    started = perf_counter()
    store = ArtifactStore(output)
    raw = tomllib.loads(config_path.read_text())
    experiment = ExperimentConfig.model_validate(raw["experiment"])
    settings = Settings.model_validate(raw["discovery"])
    repair = RepairConfig.model_validate(raw["repair"])
    if repair.max_programs or repair.heuristic_factors or settings.answer_protocol != "controlled-v2":
        raise ValueError("expected frozen Path B with zero weight programs and controlled-v2 scoring")
    dataset, design = generate(experiment.dataset_version, experiment.seed, settings.families,
                                 settings.scenarios, settings.target_prompts, settings.held_out_families,
                                 pilot_capability=settings.pilot_capability)
    validate_design(dataset, design)
    splits = analytical_splits(dataset, design)
    if len(dataset.prompts) > raw["evaluation"]["max_generations"]:
        raise ValueError("original-model panel exceeds frozen evaluation ceiling")
    exposure = json.loads(exposure_path.read_bytes())
    audit = exposure_audit(dataset, splits, exposure)
    refs = {
        "preset": store.write("freeze/preset.toml", config_path.read_bytes()),
        "dataset": store.json("freeze/dataset.json", dataset),
        "design": store.json("freeze/design.json", design),
        "partition": write_json(store, "freeze/partition.json", splits),
        "exposure": store.write("freeze/exposure.json", exposure_path.read_bytes()),
        "exposure_audit": write_json(store, "freeze/exposure-audit.json", audit),
        "membership_and_keys": write_json(store, "freeze/membership-and-keys.json", {
            p.prompt_id: {"family_id": p.family_id, "text_sha256": text_hash(p), "expected": p.expected}
            for p in dataset.prompts}),
    }
    source = Path(__file__).parent
    write_json(store, "freeze/manifest.json", {
        "artifacts": {key: ref.model_dump() for key, ref in refs.items()},
        "experiment": experiment.model_dump(), "discovery_defaults": settings.model_dump(),
        "repair_defaults": repair.model_dump(), "evaluation": raw["evaluation"],
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("torch", "transformers", "pydantic", "numpy")},
        "checkpoint": {p.name: digest_file(p) for p in sorted(checkpoint.iterdir()) if p.is_file()},
        "sources": {p.relative_to(source).as_posix(): digest_file(p) for p in sorted(source.rglob("*.py"))},
        "operational_plan": {
            "baseline": "After the development pipeline closes, report all splits on original checkpoint. Reuse exact development baseline rows. Validation and held-out never feed Discovery, Repair or thresholds.",
            "baseline_panel_unique_cases": len(dataset.prompts),
            "baseline_panel_generation_ceiling": raw["evaluation"]["max_generations"],
            "eligibility": "Frozen integrated Discovery uses classified semantic source failure and both controls passing before latent search. Recovery additionally requires repeated failure and representation checks.",
            "missingness": "Ambiguous, capped and over-limit responses retain null correctness.",
            "distractor_copy_indicator": "Case-insensitive explicit Archive-Neral-1-Other style entity reference in raw output. A descriptive text indicator, independent of correctness.",
            "capability": "Five original-model sentinel questions in the frozen held-out partition. Edit-dependent preservation is undefined without an accepted edit.",
        },
    })
    print("Frozen formal inputs and checked exposure before model calls", flush=True)
    phase = pipeline(config_path, checkpoint, store.path("primary"), "full")
    primary = ArtifactStore(store.path("primary"))
    if primary.path("inputs/dataset.json").read_bytes() != store.verify(refs["dataset"]).read_bytes():
        raise ValueError("pipeline dataset differs from pre-inference freeze")
    if json.loads(primary.path("inputs/discovery-splits.json").read_bytes()) != splits:
        raise ValueError("pipeline split differs from pre-inference freeze")
    print("Primary stages closed", phase["discovery"], phase["repair"], flush=True)
    baseline_rows = json.loads(primary.path("discovery/baseline.json").read_bytes())
    recorded = {row["prompt_id"]: row for row in baseline_rows}
    labels = {key: split for split, keys in splits.items() for key in keys}
    roles = {key: role for group in design.groups.values() for role, key in group.items()}
    torch.set_num_threads(settings.cpu_threads)
    manifest = Manifest.model_validate_json(primary.path("manifest.json").read_bytes())
    frozen_checkpoint = json.loads(store.path("freeze/manifest.json").read_bytes())["checkpoint"]
    for ref in manifest.model.files:
        if frozen_checkpoint.get(Path(ref.path).name) != ref.sha256:
            raise ValueError(f"pipeline checkpoint differs from frozen identity: {ref.path}")
        primary.verify(ref)
    backend = DiscoveryLM(primary.path("checkpoints/original"))
    for split, keys in splits.items():
        panel = []
        for p in dataset.prompts:
            if labels[p.prompt_id] != split:
                continue
            row = recorded.get(p.prompt_id)
            if row is None:
                row = cache(store, f"formal-panel/{split}/{p.prompt_id}", lambda: response_record(
                    p, backend.generate(p, experiment.model, settings.max_new_tokens), scorer_for(settings)))
            panel.append({**row, "family_id": p.family_id, "partition": split,
                          "role": roles.get(p.prompt_id, "capability"), "expected_raw": p.expected,
                          "reused_discovery_response": p.prompt_id in recorded})
        if len(panel) != len(keys):
            raise ValueError("baseline panel failed to cover the frozen partition")
        write_json(store, f"panel/{split}.json", panel)
        print(split, len(panel), flush=True)
    write_json(store, "runtime.json", {"wall_seconds": perf_counter() - started,
               "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               "primary": phase["runtime"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "exposure", "checkpoint", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.exposure, args.checkpoint, args.output)


if __name__ == "__main__":
    main()
