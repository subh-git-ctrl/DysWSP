"""SAE, recovery and causal analyses for a frozen development calibration panel."""
from collections import defaultdict
from statistics import mean
from time import perf_counter
import resource

import torch
from torch.nn import functional as F

from ..common.contracts import Budget
from ..evaluation.answer_protocol import judge
from ..repair.localize import components, screen
from ..repair.scoring import ExpectedAnswerScorer
from .calibration import COLORS, VARIANTS, make_prompt, observe
from .latent import Meter, search, statistics, train
from .plots import plot
from .run import cache, write_json
from .settings import Settings


def group_id(prompt):
    return int(prompt.prompt_id.split("-")[1])


def measurements(model, points):
    with torch.no_grad():
        decoded, _ = model(points)
        error = (points - decoded).norm(dim=1)
        return {"mse": (points - decoded).square().mean().item(),
                "relative_l2": (error / points.norm(dim=1).clamp_min(1e-12)).mean().item(),
                "mean_cosine": F.cosine_similarity(points, decoded).mean().item()}


def fit(backend, config, prompts, settings, fit_settings, store):
    train_ids = {prompt.prompt_id for prompt in prompts if group_id(prompt) % 4 != 3}
    vectors = defaultdict(list)
    index = defaultdict(list)
    anchors = defaultdict(dict)
    for prompt in prompts:
        for activation in backend.extract([prompt], config):
            layer, points = activation.layer, activation.values.float()
            anchors[layer][prompt.prompt_id] = points[-1].clone()
            positions = sorted({*range(0, len(points), 2), len(points) - 1})
            for position in positions:
                vectors[layer].append(points[position].clone())
                index[layer].append({"prompt_id": prompt.prompt_id, "position": position,
                                     "training": prompt.prompt_id in train_ids})
    fitted, reports = {}, {}
    for layer in config.layers:
        rows = index[layer]
        training = [i for i, row in enumerate(rows) if row["training"]][:settings["max_vectors"]]
        held = [i for i, row in enumerate(rows) if not row["training"]]
        values = torch.stack(vectors[layer])
        training_values, check_values = values[training], values[held]
        model, history = train(training_values, fit_settings, settings["seed"] + layer)
        train_end = torch.stack([value for key, value in anchors[layer].items() if key in train_ids])
        check_end = torch.stack([value for key, value in anchors[layer].items() if key not in train_ids])
        with torch.no_grad():
            latent = model.encode(check_end)
            decoded = model.decoder(latent)
            quantile = settings["geometry_quantile"]
            limits = {
                "max_neighbor_distance": torch.quantile(torch.cdist(decoded, train_end).amin(1), quantile).item(),
                "max_cycle_error": torch.quantile((model.encode(decoded) - latent).norm(dim=1), quantile).item(),
                "max_recovery_distance": torch.quantile((decoded - check_end).norm(dim=1), quantile).item(),
                "max_reconstruction_error": torch.quantile((decoded - check_end).norm(dim=1), quantile).item(),
                "min_cosine": 0.8,
            }
        report = statistics(model, training_values)
        reports[str(layer)] = {
            "history": history, "train": measurements(model, training_values),
            "reconstruction_check": measurements(model, check_values), "geometry_limits": limits,
            "active_fraction": report["mean_active_fraction"], "dead_features": report["dead_features"],
            "train_vectors": len(training), "check_vectors": len(held), "train_prompts": len(train_ids),
            "check_prompts": len(prompts) - len(train_ids),
            "activation_tensor": store.tensor(f"activations/layer-{layer}.pt", "values", values).model_dump(),
            "positions": rows,
        }
        fitted[layer] = model, anchors[layer], train_end, fit_settings.model_copy(update=limits)
    write_json(store, "sae.json", reports)
    return fitted, reports


def cohorts(prompts, outcomes, *, require_variant=False):
    groups = defaultdict(dict)
    for prompt in prompts:
        groups[group_id(prompt)][prompt.prompt_id.rsplit("-", 1)[1]] = prompt
    def result(group, role):
        return outcomes[group[role].prompt_id]
    return [group for group in groups.values()
            if result(group, "source")["passed"] is False
            and all(result(group, role)["passed"] is True for role in ("supported", "withheld"))
            and (not require_variant or (result(group, "variant")["passed"] is False and
                 result(group, "variant")["answer"] == result(group, "source")["answer"]))]


def likelihoods(backend, config, prompts):
    """Score fixed completions by normalized sequence log likelihood."""
    scorer = ExpectedAnswerScorer(backend_adapter(backend), config.max_length, 0, 8, token_from_end=0)
    alternatives = [p.model_copy(update={"prompt_id": f"{p.prompt_id}-{label}", "expected": label})
                    for p in prompts for label in (*COLORS, "unknown", "conflict")]
    scorer.prepare(alternatives)
    scores = defaultdict(dict)
    for prompt in alternatives:
        base, _, label = prompt.prompt_id.rpartition("-")
        scores[base][label] = scorer(prompt)
    rows = {}
    for prompt in prompts:
        candidates = scores[prompt.prompt_id]
        order = sorted(candidates, key=lambda key: (-candidates[key], key))
        answer = order[0] if candidates[order[0]] > candidates[order[1]] else None
        rows[prompt.prompt_id] = {"answer": answer, "passed": None if answer is None else answer == prompt.expected,
                                  "scores": candidates}
    return rows


def backend_adapter(backend):
    from types import SimpleNamespace
    return SimpleNamespace(model=backend.model, tokenizer=backend.raw_tokenizer)


def latent(backend, config, groups, scores, fitted, options, cap, store):
    meter = Meter(Budget(candidates=96, forward_passes=options["max_search_forwards"]))
    used, records, recovered = 0, [], []
    for group in groups:
        source = group["source"]
        controls = [group[key] for key in ("supported", "withheld")]
        for layer, (model, anchors, reference, settings) in fitted.items():
            point = anchors[source.prompt_id]
            matches = torch.stack([anchors[p.prompt_id] for p in controls])
            candidate, trace, stop = search(model, point, matches, reference, settings, meter)
            with torch.no_grad():
                differences = model.encode(point) - model.encode(matches).mean(0)
                features = [{"id": k, "delta": differences[k].item()}
                            for k in differences.abs().topk(5).indices.tolist()]
            row = {"source": source.prompt_id, "layer": layer, "trace": trace, "stop": stop,
                   "feature_contrasts": features, "ranked": bool(candidate and candidate["ranking"]),
                   "attempts": []}
            records.append(row)
            if not row["ranked"]:
                continue
            for variant in range(1, len(VARIANTS)):
                if used >= options["recovery_calls"] or not meter.admit(forwards=cap + 1):
                    row["recovery_stop"] = "budget"
                    break
                if variant == 1:
                    prompt = group["variant"]
                else:
                    parts = source.text.splitlines()
                    context = parts[0 if group_id(source) % 2 == 0 else 1]
                    prompt = make_prompt(group_id(source), source.family_id, f"Tavi{group_id(source)}",
                                         f"reword-{variant}", context, source.expected, variant)
                evidence = cache(store, f"calibration/recovery/{prompt.prompt_id}",
                                 lambda: observe(backend, config, prompt, cap))
                used += 1
                meter.forward(evidence["tokens"])
                attempt = {"evidence": evidence, "accepted": False, "reason": "behavior_not_equivalent"}
                row["attempts"].append(attempt)
                if evidence["passed"] is not False or evidence["answer"] != scores[source.prompt_id]["answer"]:
                    continue
                activation, = backend.extract([prompt], config.model_copy(update={"layers": [layer]}))
                meter.forward(1)
                value = activation.values[-1]
                with torch.no_grad():
                    code = model.encode(value)
                    target = candidate["latent"]
                    cosine = F.cosine_similarity(code, target, dim=0).item()
                    distance = (model.decoder(target) - value).norm().item()
                    reconstruction = (model.decoder(code) - value).norm().item()
                ok = cosine >= settings.min_cosine and distance <= settings.max_recovery_distance and (
                    reconstruction <= settings.max_reconstruction_error)
                attempt.update(cosine=cosine, distance=distance, reconstruction=reconstruction,
                               accepted=ok, reason="accepted" if ok else "representation_threshold")
                if ok:
                    recovered.append((group, prompt, layer))
                    break
    result = {"eligible": len(groups), "records": records, "candidates": meter.candidates,
              "search_forwards": meter.forward_passes, "recovery_calls": used,
              "recoveries": [{"source": group["source"].prompt_id, "recovered": prompt.prompt_id, "layer": layer}
                             for group, prompt, layer in recovered]}
    write_json(store, "latent.json", result)
    return recovered, result


def analyze(store, backend, config, options, prompts, rows, start):
    cap = rows[0]["cap"]
    scores = {r["prompt"]["prompt_id"]: r for r in rows}
    fit_settings = Settings(sae_width=options["sae_width"], training_steps=options["sae_steps"],
                            batch_size=options["training_batch"], search_steps=options["latent_steps"],
                            max_new_tokens=cap)
    fitted, fit_report = fit(backend, config, prompts, options, fit_settings, store)
    groups = cohorts(prompts, scores)
    recovered, latent_report = latent(backend, config, groups, scores, fitted, options, cap, store)
    text = cohorts(prompts, scores, require_variant=True)
    write_json(store, "text-baseline.json", {"eligible": len(groups), "matches": [
        {"source": group["source"].prompt_id, "variant": group["variant"].prompt_id,
         "answer": scores[group["source"].prompt_id]["answer"]} for group in text]})
    scored = likelihoods(backend, config, prompts)
    write_json(store, "candidate-likelihood.json", scored)
    pairs = [(group, group["source"]) for group in groups[:4]]
    mode = "natural_language_development"
    if not pairs:
        pairs = [(group, group["source"]) for group in cohorts(prompts, scored)[:4]]
        mode = "candidate_likelihood_diagnostic"
    scorer = ExpectedAnswerScorer(backend_adapter(backend), config.max_length, 0, 8, token_from_end=0)
    sites = components(backend.model, config.layers, ["block", "attention", "mlp"])
    cases = []
    for group, source in pairs:
        controls = [group["supported"], group["withheld"]]
        scorer.prepare([source, *controls])
        report = screen(sites, source, controls, scorer.positions[source.prompt_id], scorer,
                        options["min_interchange_gain"], options["min_specificity"])
        report["pair"] = source.prompt_id
        cases.append(report)
    if any(site.module._forward_hooks for site in sites):
        raise RuntimeError("intervention hooks remain after screening")
    aggregate = []
    for site in sites:
        evidence = [row for case in cases for row in case["ranking"] if row["component_id"] == site.id]
        if evidence:
            aggregate.append({"site": site.id, "parameter": site.parameter,
                              "target_gain": mean(r["mean_target_interchange_effect"] for r in evidence),
                              "specificity": mean(r["specificity"] for r in evidence),
                              "selected_pairs": sum(r["status"] == "selected" for r in evidence)})
    torch.testing.assert_close(torch.tensor([scorer(p) for group, source in pairs
                                           for p in [source, group["supported"], group["withheld"]]]),
                               torch.tensor([value for row in cases for value in row["baseline"].values()]),
                               rtol=0, atol=0)
    write_json(store, "causal.json", {"mode": mode, "cases": cases, "aggregate": aggregate,
                                     "forwards": len(cases) * (6 + 8 * len(sites)), "hooks_restored": True})
    write_json(store, "programs.json", {"programs": [], "accepted": None,
               "reason": "Await development evidence review for any eligible cross-pair edits."})
    for name, svg in {
        "reconstruction": plot("Development SAE training", "Step", "MSE", {
            layer: [row["mse"] for row in details["history"]] for layer, details in fit_report.items()}),
        "cosine": plot("Reconstruction on withheld development groups", "Decoder block", "Cosine",
                       {"Cosine": [v["reconstruction_check"]["mean_cosine"] for v in fit_report.values()]},
                       xlabels=tuple(fit_report), upper=1, dots=True),
        "causal": plot("Development intervention specificity", "Component", "Gain minus control cost",
                       {"Mean": [x["specificity"] for x in aggregate]},
                       lower=min([-0.001, *(x["specificity"] for x in aggregate)]), dots=True),
    }.items():
        store.write(f"plots/{name}.svg", svg.encode())
    report = {"eligible": len(groups), "latent_candidates": latent_report["candidates"],
              "recovered": len(recovered), "text_matches": len(text), "causal_mode": mode,
              "causal_pairs": len(cases), "wall_seconds": perf_counter() - start,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    write_json(store, "analysis-summary.json", report)
    print(report, flush=True)
