"""Bounded exploratory text and activation stress test on incomplete contrast groups."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import torch

from ..common.artifacts import ArtifactStore, digest_file
from ..common.config import ModelConfig
from ..common.contracts import Budget, TensorRef
from ..common.dataset import Prompt
from ..repair.checkpoint import TARGET_MODEL, TARGET_REVISION, read_tensor
from ..repair.localize import components, screen, checked_score
from ..repair.scoring import ExpectedAnswerScorer
from .backend import DiscoveryLM
from .calibration import VARIANTS, make_prompt, observe
from .calibration_analysis import backend_adapter, group_id
from .latent import Meter, search, train
from .run import write_json
from .settings import Settings


def run(checkpoint, previous, output):
    start = perf_counter()
    prior, out = ArtifactStore(previous), ArtifactStore(output)
    if out.root.is_relative_to(prior.root):
        raise ValueError("follow-up output must preserve the primary calibration")
    rows = json.loads(prior.path("panel.json").read_bytes())
    frozen = json.loads(prior.path("inputs.json").read_bytes())
    actual = {p.name: digest_file(p) for p in sorted(checkpoint.iterdir()) if p.is_file()}
    if actual != frozen["checkpoint"]:
        raise ValueError("follow-up checkpoint differs from calibration")
    options = frozen["settings"]
    config = ModelConfig(model_id=TARGET_MODEL, revision=TARGET_REVISION, layers=options["layers"],
                         batch_size=1, max_length=options["max_input_tokens"])
    torch.set_num_threads(options["threads"])
    backend = DiscoveryLM(checkpoint)
    by_id = {row["prompt"]["prompt_id"]: row for row in rows}
    pairs = []
    for source in rows:
        key = source["prompt"]["prompt_id"]
        if not key.endswith("-source") or source["passed"] is not False:
            continue
        prefix = key.removesuffix("-source")
        supported, withheld, variant = (by_id[f"{prefix}-{role}"] for role in ("supported", "withheld", "variant"))
        if (supported["passed"] is True and withheld["passed"] is None
                and variant["passed"] is False and variant["answer"] == source["answer"]):
            pairs.append((source, supported, withheld))
    pairs = pairs[:2]
    write_json(out, "inputs.json", {"prior_panel_sha256": digest_file(prior.path("panel.json")),
                                    "prior_sae_sha256": digest_file(prior.path("sae.json")),
                                    "checkpoint": actual, "selection": [r[0]["prompt"]["prompt_id"] for r in pairs]})
    reports = []
    for source, support, withheld in pairs:
        target, positive, negative = [Prompt.model_validate(row["prompt"]) for row in (source, support, withheld)]
        i = group_id(target)
        context = target.text.splitlines()[i % 2]
        attempts = [
            observe(backend, config, make_prompt(i, target.family_id, f"Tavi{i}", f"followup-{j}",
                                                context, target.expected, j), source["cap"])
            for j in range(2, len(VARIANTS))
        ]
        scorer = ExpectedAnswerScorer(backend_adapter(backend), config.max_length, 0, 8, token_from_end=0)
        scorer.prepare([target, positive, negative])
        sites = components(backend.model, config.layers, ["block", "attention", "mlp"])
        effects = screen(sites, target, [positive, negative], scorer.positions[target.prompt_id], scorer,
                         options["min_interchange_gain"], options["min_specificity"])
        if any(site.module._forward_hooks for site in sites):
            raise RuntimeError("intervention hook cleanup failed")
        if not all(checked_score(scorer, p) == effects["baseline"][p.prompt_id]
                   for p in (target, positive, negative)):
            raise RuntimeError("intervention did not restore baseline scores")
        reports.append({"source": target.prompt_id, "control_status": [True, None],
                        "attempts": attempts, "effects": effects,
                        "repeated_failures": sum(row["passed"] is False and row["answer"] == source["answer"]
                                                 for row in attempts)})
    geometry = []
    saes = json.loads(prior.path("sae.json").read_bytes())
    for layer in config.layers:
        detail = saes[str(layer)]
        values = read_tensor(prior, TensorRef.model_validate(detail["activation_tensor"]))
        metadata = detail["positions"]
        indices = [i for i, row in enumerate(metadata) if row["training"]][:options["max_vectors"]]
        anchors = {row["prompt_id"]: vector for row, vector in zip(metadata, values)}
        reference = torch.stack([anchors[key] for key in dict.fromkeys(metadata[i]["prompt_id"] for i in indices)])
        settings = Settings(sae_width=options["sae_width"], training_steps=options["sae_steps"],
                            batch_size=options["training_batch"], search_steps=options["latent_steps"],
                            **detail["geometry_limits"])
        model, _ = train(values[indices], settings, options["seed"] + layer)
        meter = Meter(Budget(candidates=24, forward_passes=24))
        for case in pairs:
            keys = [row["prompt"]["prompt_id"] for row in case]
            point, *controls = (anchors[key] for key in keys)
            control = torch.stack(controls)
            candidate, trace, stop = search(model, point, control, reference, settings, meter)
            with torch.no_grad():
                delta = model.encode(point) - model.encode(control).mean(0)
                contrast = {str(k): delta[k].item() for k in delta.abs().topk(5).indices.tolist()}
            geometry.append({"source": keys[0], "layer": layer, "trace": trace, "stop": stop,
                             "proxy_candidate": bool(candidate), "feature_contrasts": contrast})
    report = {"scope": "development diagnostic with an unverified negative control",
              "text_and_causal": reports, "geometry": geometry,
              "wall_seconds": perf_counter() - start,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    write_json(out, "report.json", report)
    print({k: v for k, v in report.items() if k not in {"text_and_causal", "geometry"}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "previous", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(args.checkpoint, args.previous, args.output)


if __name__ == "__main__":
    main()
