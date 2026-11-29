"""Bounded development-only diagnostics for pilots with no recovered antecedent."""
import argparse
from pathlib import Path

import torch

from .common.artifacts import ArtifactStore
from .common.config import ExperimentConfig
from .common.contracts import Manifest
from .common.dataset import load_dataset
from .discovery.latent import Meter, search
from .discovery.run import GROUNDING_FAILURES, fit_site
from .discovery.settings import Settings
from .evaluation.rubric import assess
from .evaluation.run import write_json
from .repair.acceptance import tensor_digest
from .repair.checkpoint import load_base
from .repair.edit import EditProgram, Scale, temporary_program
from .repair.localize import checked_score, components, screen
from .repair.scoring import ExpectedAnswerScorer
from .repair.settings import RepairConfig


def diagnose(store, manifest, experiment, settings, config, design, baseline, *,
             report_store=None, format_probe=False):
    prompts = {p.prompt_id: p for p in load_dataset(store.verify(manifest.dataset)).prompts}
    rows = {row["prompt_id"]: row for row in baseline}
    behavior = [assess(prompts[key], {
        "text": row["response"],
        "status": ("input_over_limit" if row["input_truncated"] else
                   "generation_limit" if row["truncated"] else "complete"),
    }) for key, row in rows.items()]
    result = {"evidence": "Observed Result · development-only diagnostic",
              "behavioral_proxy": behavior, "forwards": 0, "edit_eligible": False}
    eligible = {"format_violation"} if format_probe else GROUNDING_FAILURES
    group = next((roles for roles in sorted(design["groups"].values(), key=lambda item: item["source"])
                  if roles["source"] in rows and rows[roles["source"]]["category"] in eligible
                  and all((rows[roles[role]]["passed"] is not None if format_probe
                            else not rows[roles[role]]["input_truncated"])
                          for role in ("source", "supported", "withheld"))), None)
    if group is None:
        result["status"] = "no_eligible_development_failure"
    else:
        target, *controls = [prompts[group[role]] for role in ("source", "supported", "withheld")]
        torch.set_num_threads(settings.cpu_threads)
        if format_probe:
            sae, activations, _ = fit_site(store, None, [], experiment, settings, 15)
            points = torch.stack([item[0] for item in activations.values()])
            meter = Meter(experiment.budgets)
            _, trace, stop = search(sae, activations[target.prompt_id][0], torch.stack(
                [activations[p.prompt_id][0] for p in controls]), points, settings, meter)
            result["latent_proxy_probe"] = {"trace": trace, "stop": stop, "candidates": meter.candidates,
                                              "model_forwards": meter.forward_passes}
        adapter = load_base(store, manifest.model)
        scorer = ExpectedAnswerScorer(adapter, experiment.model.max_length, 0,
                                     config.max_answer_tokens, token_from_end=settings.token_from_end)
        scorer.prepare([target, *controls])
        sites = components(adapter.model, [15], ["block", "attention", "mlp"])
        forwards = 3 + 4 * len(sites) * len(controls) + 4
        if forwards > config.causal_forward_passes:
            raise ValueError("development diagnostic exceeds the frozen causal forward ceiling")
        localization = screen(sites, target, controls, scorer.positions[target.prompt_id],
                              scorer, config.min_interchange_gain, config.min_specificity)
        mlp = sites[-1]
        program = EditProgram(
            program_id="diagnostic-fixed-scale", origin="deterministic_heuristic",
            rationale="Temporary MLP scale to exercise parameter execution and rollback on development data.",
            operations=[Scale(operation="scale", parameter=mlp.parameter, component_id=mlp.id,
                              intervention_id="diagnostic-only", factor=0.9975)],
        )
        weight = dict(adapter.model.named_parameters())[mlp.parameter]
        original = tensor_digest(weight)
        with temporary_program(adapter.model, program):
            changed = tensor_digest(weight)
            scores = {p.prompt_id: checked_score(scorer, p) for p in [target, *controls]}
        restored = tensor_digest(weight)
        restored_score = checked_score(scorer, target)
        verified = (original != changed and original == restored
                    and restored_score == localization["baseline"][target.prompt_id])
        if not verified or any(site.module._forward_hooks for site in sites):
            raise RuntimeError("diagnostic hook cleanup or parameter rollback failed")
        result.update(status="diagnostic_only", target=target.prompt_id,
                      eligibility="format-only stress test" if format_probe else "semantic failure probe",
                      controls={p.prompt_id: rows[p.prompt_id]["passed"] for p in controls},
                      localization=localization, program=program.model_dump(),
                      temporary_scores=scores, rollback_verified=verified, forwards=forwards)
    write_json(report_store or store, "diagnostic/development.json", result)
    return result


def main():
    """Exercise mechanics on a complete-case format error from a frozen null pilot."""
    from .pipeline import read, validate_result

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--pilot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    store = ArtifactStore(args.pilot)
    output = ArtifactStore(args.output)
    if output.root.is_relative_to(store.root):
        parser.error("diagnostic output must be separate from the validated pilot")
    result = validate_result(store)
    if (result["mode"], result["discovery"]) != ("pilot", "null_discovery"):
        parser.error("supply a validated null pretrained pilot")
    frozen = read(store, "pipeline/inputs.json")["config"]
    manifest = Manifest.model_validate_json(store.path("manifest.json").read_bytes())
    report = diagnose(store, manifest, ExperimentConfig.model_validate(frozen["experiment"]),
                      Settings.model_validate(frozen["discovery"]), RepairConfig.model_validate(frozen["repair"]),
                      read(store, "inputs/discovery-design.json"), read(store, "discovery/baseline.json"),
                      report_store=output, format_probe=True)
    print(report["status"])


if __name__ == "__main__":
    main()
