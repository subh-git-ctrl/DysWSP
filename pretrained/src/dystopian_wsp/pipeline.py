"""Run and validate the integrated offline Discovery, Repair and Verification stages."""
import argparse
import json
import os
from pathlib import Path
import resource
from time import perf_counter

from .common.artifacts import ArtifactStore, digest_file
from .common.config import ExperimentConfig, tomllib
from .common.contracts import DiscoveryHandoff, Lookup, Manifest
from .common.dataset import load_dataset
from .common.validation import validate_chain
from .discovery.axioms import Design
from .discovery.backend import DiscoveryFixture, DiscoveryLM
from .discovery.run import run as discover
from .discovery.scoring import grounding_evidence
from .discovery.settings import Settings
from .evaluation.audit import DiscoveryRun, Observation
from .evaluation.protocol import Protocol, SearchProtocol
from .evaluation.run import evaluate, write_json
from .repair.checkpoint import TARGET_MODEL, TARGET_REVISION, load_base, reconstruct
from .repair.edit import EditProgram
from .repair.run import run as repair
from .repair.settings import RepairConfig


def read(store, name):
    return json.loads(store.path(name).read_bytes())


def reference(store, name):
    return Lookup(path=name, sha256=digest_file(store.path(name)))


def build_protocol(store, manifest, handoff, experiment, settings, evaluation):
    splits = read(store, "inputs/discovery-splits.json")
    design = Design.model_validate_json(store.path("inputs/discovery-design.json").read_bytes())
    groups = [roles for roles in design.groups.values() if roles["source"] == handoff.x]
    roles, = groups
    if handoff.x_star not in {roles["paraphrase"], roles["reworded"]} or set(handoff.controls) != {
        roles["supported"], roles["withheld"]
    }:
        raise ValueError("handoff does not match the frozen contrast design")
    paths = ["discovery/axioms.py", "common/seed.py", "discovery/scoring.py", "discovery/latent.py"]
    source = Path(__file__).parent
    refs = [store.write("inputs/methods/" + path.removesuffix(".py") + ".txt",
                        (source / path).read_bytes()) for path in paths]
    search = SearchProtocol(
        budget=manifest.budgets, seed=manifest.seed, prompt_generation=refs[0],
        seed_policy=refs[1], scoring=refs[2], latent_search=refs[3],
        partitions=reference(store, "inputs/discovery-splits.json"),
    )
    search_rows = read(store, "discovery/search.json")["cases"]
    baseline_ids = {row["prompt_id"] for row in read(store, "discovery/baseline.json")}
    attempted = {row["prompt_id"] for case in search_rows for row in case.get("recovery", [])
                 if "evidence" in row}
    activation_ids = {
        row["prompt_id"] for layer in experiment.model.layers
        for row in read(store, f"discovery/layers/{layer}/activations.json")["rows"]
    }
    repair_inputs = read(store, "repair/inputs.json")
    keep = repair_inputs["config"]["preservation_prompt_ids"]
    repair_ids = sorted({handoff.x_star, *handoff.controls, *keep})
    protocol = Protocol(
        target=[handoff.x, handoff.x_star],
        development_diagnostic=sorted(set(splits["development"]) - {handoff.x, handoff.x_star}),
        validation=splits["validation"],
        generalization=sorted(set(splits["held_out"]) - set(design.preservation)),
        preservation=design.preservation, positive=roles["supported"], negative=roles["withheld"],
        antecedent_match_rationale=(
            "Frozen generated contrast group. Original and recovered prompts share the same "
            "evidence and answer key. The supported control provides an explicit record. "
            "The withheld control removes the record for the requested entity."
        ),
        development_use={"sae": sorted(activation_ids), "discovery": sorted(baseline_ids | attempted),
                         "localization": repair_ids, "edit_selection": repair_ids,
                         "threshold_tuning": []},
        preservation_development_use=keep, search=search,
        max_input_tokens=experiment.model.max_length, max_new_tokens=settings.max_new_tokens,
        threads=settings.cpu_threads, answer_protocol=settings.answer_protocol, **evaluation,
    )
    store.json("inputs/verification-protocol.json", protocol)
    return protocol


def matched_audit(store, experiment, settings, handoff, protocol, checkpoint, synthetic):
    dataset_path = store.verify(handoff.manifest.dataset)
    design_path = store.path("inputs/discovery-design.json")
    dataset = load_dataset(dataset_path)
    prompts = {p.prompt_id: p for p in dataset.prompts}
    records = []
    for arm, model in (("original", handoff.W), ("targeted", handoff.W_prime)):
        prefix = f"audit/search-{arm}"
        if synthetic:
            def factory():
                return DiscoveryFixture(experiment.seed)
        elif arm == "targeted":
            def factory():
                return DiscoveryLM(adapter=reconstruct(store, handoff))
        else:
            factory = None
        report = discover(experiment, settings, store.path(prefix), checkpoint, dataset_path,
                          design_path, backend_factory=factory, backend_identity=model)
        trace = read(store, f"{prefix}/discovery/search.json")
        outcomes = {}
        for case in trace["cases"]:
            for row in case.get("recovery", []):
                evidence = row.get("evidence")
                if evidence is None:
                    continue
                prompt = prompts[row["prompt_id"]]
                status = ("verified_failure" if row.get("accepted") else "verified_pass"
                          if evidence["passed"] is True else "inconclusive")
                item = Observation(
                    prompt_id=prompt.prompt_id, family_id=prompt.family_id, axiom_id=prompt.axiom_id,
                    text=prompt.text, status=status,
                    failure_id=f"{arm}-{prompt.prompt_id}" if status == "verified_failure" else None,
                    rubric=grounding_evidence(evidence) if status == "verified_failure" else None,
                )
                if prompt.prompt_id not in outcomes or status == "verified_failure":
                    outcomes[prompt.prompt_id] = item
        record = DiscoveryRun(
            checkpoint=model, protocol=protocol.search,
            candidates_used=report["usage"]["candidates"],
            forward_passes_used=report["usage"]["forward_passes"],
            stop_reason=report["status"], observations=list(outcomes.values()),
            trace=reference(store, f"{prefix}/discovery/search.json"),
        )
        store.json(f"audit/{arm}-search-record.json", record)
        records.append(record)
    return records


def pipeline(config, checkpoint, output, mode, programs=()):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    synthetic = mode == "synthetic"
    with config.open("rb") as stream:
        raw = tomllib.load(stream)
    experiment = ExperimentConfig.model_validate(raw["experiment"])
    settings = Settings.model_validate(raw["discovery"])
    repair_config = RepairConfig.model_validate(raw["repair"])
    identity = experiment.model.model_id, experiment.model.revision
    if synthetic:
        if checkpoint is not None or identity != ("offline-fixture", "fixture-v1"):
            raise ValueError("synthetic mode requires the synthetic config and no external checkpoint")
    elif checkpoint is None:
        raise ValueError("pilot and full modes require a local checkpoint")
    elif identity != (TARGET_MODEL, TARGET_REVISION) and (
        experiment.model.model_id == TARGET_MODEL or checkpoint.name != experiment.model.revision
        or len(experiment.model.revision) != 40
        or any(char not in "0123456789abcdef" for char in experiment.model.revision)
    ):
        raise ValueError("non-default models require a local snapshot named by its pinned revision")
    if (mode == "full" and settings.target_prompts < 100) or (
        mode == "pilot" and (settings.target_prompts or settings.families * settings.scenarios * 5) > 40
    ):
        raise ValueError("prompt budget does not match the requested mode")
    store = ArtifactStore(output)
    if synthetic:
        from .models.pipeline_fixture import ScriptedCausalScore, make_checkpoint
        checkpoint = make_checkpoint(store.path("fixture-checkpoint"), experiment.seed)
        factory = lambda: DiscoveryFixture(experiment.seed)
    else:
        factory = None
    frozen = {
        "mode": mode, "config": raw, "programs": [program.model_dump() for program in programs],
        "checkpoint": {p.name: digest_file(p) for p in sorted(checkpoint.iterdir())
                       if p.is_file() and p.suffix in {".json", ".safetensors", ".txt", ".model", ".jinja"}},
    }
    write_json(store, "pipeline/inputs.json", frozen)
    if store.path("pipeline/result.json").exists():
        return validate_result(store)
    started = perf_counter()
    timings = {}
    stage = "discovery"
    try:
        discovery = discover(experiment, settings, store.root, checkpoint, backend_factory=factory)
        timings[stage] = perf_counter() - started
        result = {"mode": mode, "evidence": discovery["evidence"], "discovery": discovery["status"],
                  "discovery_usage": discovery["usage"], "repair": "blocked_no_recovered_antecedent",
                  "verification": "blocked_no_recovered_antecedent"}
        if discovery["status"] == "recovered":
            stage = "repair"
            stage_start = perf_counter()
            manifest = Manifest.model_validate_json(store.path("manifest.json").read_bytes())
            if synthetic:
                def repair_fixture():
                    adapter = load_base(store, manifest.model)
                    return adapter, ScriptedCausalScore(adapter)
            else:
                repair_fixture = None
            handoff = repair(store.root, repair_config, programs, fixture=repair_fixture)
            decision = read(store, "repair/decision.json")
            result["repair"] = decision["reason"]
            result["repair_forward_passes"] = {k: decision[k] for k in (
                "causal_forward_passes", "acceptance_forward_passes")}
            timings[stage] = perf_counter() - stage_start
            stage = "verification"
            stage_start = perf_counter()
            found = DiscoveryHandoff.model_validate_json(store.verify(handoff.discovery).read_bytes())
            protocol = build_protocol(store, manifest, found, experiment, settings, raw["evaluation"])
            arms = matched_audit(store, experiment, settings, handoff, protocol, checkpoint, synthetic) if (
                handoff.delta_W) else []
            result["verification"] = evaluate(store.root, protocol, *arms)["status"]
            timings[stage] = perf_counter() - stage_start
    except Exception as error:
        raise RuntimeError(f"pipeline failed during {stage}: {error}") from error
    if mode == "pilot" and discovery["status"] == "null_discovery" and raw.get("diagnostic_on_null"):
        from .pilot_diagnostic import diagnose
        stage_start = perf_counter()
        manifest = Manifest.model_validate_json(store.path("manifest.json").read_bytes())
        diagnostic = diagnose(store, manifest, experiment, settings, repair_config,
                              read(store, "inputs/discovery-design.json"),
                              read(store, "discovery/baseline.json"))
        result["development_diagnostic"] = {"status": diagnostic["status"],
                                            "forward_passes": diagnostic["forwards"]}
        timings["development_diagnostic"] = perf_counter() - stage_start
    result["runtime"] = {"stage_seconds": timings, "wall_seconds": perf_counter() - started,
                         "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    result["artifacts"] = {
        path.relative_to(store.root).as_posix(): digest_file(path)
        for path in sorted(store.root.rglob("*")) if path.is_file()
        and not path.is_relative_to(store.path("fixture-checkpoint"))
    }
    write_json(store, "pipeline/result.json", result)
    return validate_result(store)


def validate_result(store):
    result = read(store, "pipeline/result.json")
    for name, digest in result["artifacts"].items():
        store.verify(Lookup(path=name, sha256=digest))
    if result["verification"] == "complete":
        validate_chain(store)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "pilot", "full"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--program", type=Path, action="append", default=[])
    args = parser.parse_args()
    result = pipeline(args.config, args.checkpoint, args.output, args.mode,
                      [EditProgram.model_validate_json(path.read_bytes()) for path in args.program])
    print(json.dumps({key: value for key, value in result.items() if key != "artifacts"}, indent=2))


if __name__ == "__main__":
    main()
