"""Latent proposals, behavioral recovery and intervention paths for Phase 5C."""
import torch
from torch.nn import functional as F

from ..common.contracts import DiscoveryHandoff, Lookup, TensorRef
from ..evaluation.predictions import match_realized_random, random_deltas
from ..repair.acceptance import measure, tensor_digest
from ..repair.edit import EditProgram, LowRank, temporary_program
from ..repair.localize import components, intervention_hooks, screen
from ..repair.scoring import ExpectedAnswerScorer
from .latent import SAE
from .model_selection import free_response, guard, memory, prompt
from .phase5c import DOCS, encoding, read, save, tensor, validate_group
from .run import cache, write_json
from .scoring import grounding_evidence, score_v3


def get(store, name):
    def missing():
        raise ValueError(f"required stage artifact missing: {name}")
    return cache(store, name, missing)


def assert_no_reserved_overlap(rows):
    reserved = read(DOCS / "model-selection/reserved-holdout.json")["prompts"]
    def normalize(text):
        return " ".join(text.casefold().split())
    families = {row["family_id"] for row in reserved}
    texts = {normalize(row["text"]) for row in reserved}
    if any(row["family"] in families or normalize(row["text"]) in texts for row in rows):
        raise ValueError("prompt or family overlaps reserved evaluation")


def answer_tokens(backend, rendered, ids, answer):
    combined = backend.raw_tokenizer.encode(rendered + answer, add_special_tokens=False)
    if combined[:len(ids)] != ids or len(combined) == len(ids):
        raise ValueError("unstable answer token boundary")
    return combined[len(ids):]


def logp(backend, ids, answer):
    tokens = torch.tensor([ids + answer[:-1]])
    out = backend.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                        logits_to_keep=len(answer), use_cache=False).logits[0].float()
    return out.log_softmax(-1).gather(1, torch.tensor(answer)[:, None]).sum()


def synthesize(store, protocol, backend, layer, source, wrong, model, source_point, reference, limits):
    rendered, ids = encoding(backend, source["text"])
    expected_ids, wrong_ids = [answer_tokens(backend, rendered, ids, a) for a in (source["expected"], wrong)]
    site, = components(backend.model, [layer], ["block"])
    position = len(ids) - 1
    forwards = 0

    one_token = len(wrong_ids) == len(expected_ids) == 1
    token_ids = torch.tensor([ids])

    def margin(out):
        return out[wrong_ids[0]] - out[expected_ids[0]]

    def objective():
        nonlocal forwards
        if one_token:
            out = backend.model(input_ids=token_ids, attention_mask=torch.ones_like(token_ids),
                                logits_to_keep=1, use_cache=False).logits[0, 0].float()
            forwards += 1
            return margin(out)
        forwards += 2
        return logp(backend, ids, wrong_ids) - logp(backend, ids, expected_ids)

    prefix_cache = None
    if one_token:
        from transformers import DynamicCache
        # The intervention is at the final token. Causality prevents it from changing the prefix KV state.
        with torch.no_grad():
            prefix = token_ids[:, :-1]
            prior = backend.model(input_ids=prefix, attention_mask=torch.ones_like(prefix),
                                  logits_to_keep=1, use_cache=True).past_key_values
            prefix_cache = [(layer.keys.detach(), layer.values.detach()) for layer in prior.layers]
        forwards += 1

    def last_token_margin():
        nonlocal forwards
        if prefix_cache is None:
            return objective()
        past = DynamicCache(ddp_cache_data=prefix_cache, config=backend.model.config)
        out = backend.model(input_ids=token_ids[:, -1:], attention_mask=torch.ones_like(token_ids),
                            past_key_values=past, logits_to_keep=1, use_cache=True).logits[0, 0].float()
        forwards += 1
        return margin(out)

    def hooked(latent, *, cached=False):
        prefix_position = 0 if cached and prefix_cache is not None else position
        with intervention_hooks([site], prefix_position, replacement=model.decoder(latent)):
            return last_token_margin() if cached else objective()

    with torch.no_grad():
        start = model.encode(source_point)
        original = objective().item()
        reconstructed = hooked(start).item()
        cached_margin = hooked(start, cached=True).item() if prefix_cache is not None else reconstructed
    current = start
    stage = f'latents/{source["id"]}-{layer}'
    origin_ref = save(store, stage + "-anchor", source_point)
    code_ref = save(store, stage + "-start", start)
    ceiling = float(start.norm()) * 0.05
    rows = []
    for index in range(protocol["search"]["proposals_per_group_layer"]):
        variable = current.detach().requires_grad_(True)
        gradient, = torch.autograd.grad(hooked(variable, cached=True), variable)
        if not torch.isfinite(gradient).all():
            raise ValueError("nonfinite latent gradient")
        with torch.no_grad():
            proposed = (current + 0.02 * start.norm() * F.normalize(gradient, dim=0)).clamp_min(0)
            shift = proposed - start
            current = start + shift * min(1., ceiling / max(1e-9, float(shift.norm())))
            decoded = model.decoder(current)
            change = hooked(current).item() - reconstructed
            nearest = (reference - decoded).norm(dim=1).min().item()
            cycle = (model.encode(decoded) - current).norm().item()
            cosine = F.cosine_similarity(source_point, decoded, dim=0).item()
            geom = nearest <= limits["distance"] and cycle <= limits["cycle"] and cosine >= 0.9
            # Stable feature order in the event of equal absolute changes.
            shift = (current - start).abs().tolist()
            top = sorted(range(len(shift)), key=lambda k: (-shift[k], k))[:8]
            rows.append({"step": index + 1, "gain": change, "cycle": cycle, "cosine": cosine,
                         "neighbor_distance": nearest, "geometry_pass": geom, "feature_ids": top,
                         "accepted": geom and change >= 0.0001 and bool(gradient.count_nonzero()),
                         "gradient_norm": gradient.norm().item(), "latent_displacement": (current-start).norm().item(),
                         "latent": save(store, stage + f"-{index + 1}", current)})
    return {"source": source["id"], "layer": layer, "anchor": position, "answer_ids": expected_ids,
            "wrong_ids": wrong_ids, "original": original, "reconstructed": reconstructed,
            "cached_reconstruction_margin": cached_margin, "cached_minus_full_margin": cached_margin-reconstructed,
            "original_activation": origin_ref, "original_latent": code_ref,
            "thresholds": limits, "proposals": rows, "forwards": forwards}


def recover_one(store, backend, cfg, row, layer, model, target, wrong, limits, outcome):
    item, = backend.extract([prompt(row)], cfg.model_copy(update={"layers": [layer]}))
    values = item.values[-1].float()
    with torch.no_grad():
        code = model.encode(values)
        cosine = F.cosine_similarity(target, code, dim=0).item()
        distance = (model.decoder(target) - values).norm().item()
        error = (model.decoder(code) - values).norm().item()
    same = outcome["passed"] is False and outcome["answer"] == wrong
    rep = cosine >= 0.9 and distance <= limits["distance"] and error <= limits["error"]
    return {"prompt": row, "layer": layer, "position": len(item.values) - 1, "cosine": cosine,
            "distance": distance, "error": error, "behaviorally_equivalent": same,
            "representation_pass": rep, "accepted": same and rep, "evidence": outcome,
            "activation": save(store, f'recovery/{row["id"]}-{layer}', values)}


def make_handoff(store, source, controls, row, best, source_rows):
    accepted = row["prompt"]
    index = row["layer"]
    entities = [source, *controls, accepted]
    scoring = [score_v3(prompt(r), evidence["raw"]) for r, evidence in zip(
        entities, [*source_rows, row["evidence"]])]
    if any(x["passed"] is None for x in scoring):
        raise ValueError("shared Discovery rubric could not replay scoring")
    handoff = DiscoveryHandoff(
        x=source["id"], x_star=accepted["id"], controls=[r["id"] for r in controls],
        activation_id=f'recovery-{accepted["id"]}-l{index}', l=index, t=row["position"],
        z_star=TensorRef.model_validate(best["latent"]), F=best["feature_ids"],
        prompt_families={r["id"]: r["family"] for r in entities},
        rubric_evidence=[grounding_evidence(x) for x in scoring],
    )
    store.verify(handoff.z_star.artifact)
    return store.json(f'discovery/phase5c/handoffs/{source["id"]}-l{index}.json', handoff).model_dump()


def search_stage(store, protocol, panel, benchmark, backend, cfg):
    backend.model.requires_grad_(False)
    starting_memory = memory()
    resource_limits = read(DOCS / "model-selection/frozen-selection.json")["settings"]
    cases, recoveries, handoffs = [], [], []
    ledger = benchmark["free_records"]
    forwards = generations = 0
    groups = {number: {r["role"]: r for r in panel if r["group"] == number} for number in protocol["groups"]}
    models, anchors = {}, {}
    for layer in cfg.layers:
        fit = get(store, f"phase5c/sae/{layer}")
        model = SAE(backend.model.config.hidden_size, protocol["sae_width"])
        model.load_state_dict({k: tensor(store, v) for k, v in fit["state"].items()})
        model.eval().requires_grad_(False)
        models[layer] = model, fit
        anchors[layer] = {r["id"]: tensor(store, get(store, f'phase5c/activation/{r["id"]}')["layers"][str(layer)])[-1]
                          for r in panel}
    for number, roles in groups.items():
        source = roles["source"]
        raw = validate_group(list(roles.values()), ledger)
        wrong = raw["source"]["answer"]
        for layer in cfg.layers:
            model, fit = models[layer]
            points = anchors[layer]
            reference = torch.stack([points[k] for k in fit["train_ids"]])
            key = f"phase5c/search/{number}-{layer}"
            record = cache(store, key, lambda: synthesize(store, protocol, backend, layer, source, wrong, model,
                                                           points[source["id"]], reference, fit["limits"]))
            forwards += record["forwards"]
            cases.append(record)
            guard(starting_memory, resource_limits)
    if forwards > protocol["search"]["scored_forward_ceiling"]:
        raise ValueError("search forward ceiling exceeded")
    baseline = []
    counted = set()
    for record in cases:
        source = next(r for r in panel if r["id"] == record["source"])
        roles = groups[source["group"]]
        model, _ = models[record["layer"]]
        wrong = ledger[source["id"]]["answer"]
        controls = [roles["supported"], roles["withheld"]]
        variant = roles["variant"]
        if not any(r["source"] == source["id"] for r in baseline):
            baseline.append({"source": source["id"], "variant": variant["id"],
                             "equivalent_wrong_answer": wrong, "controls": [r["id"] for r in controls]})
        valid = [p for p in record["proposals"] if p["accepted"]]
        if not valid:
            continue
        best = max(valid, key=lambda p: p["gain"])
        target = tensor(store, best["latent"])
        fresh = dict(variant, id=f'phase5c-{source["group"]}-alternate',
                     text=variant["text"].replace(f'Which color belongs to {source["entity"]}?',
                                                  protocol["search"]["fresh_question"].format(entity=source["entity"])))
        assert_no_reserved_overlap([variant, fresh])
        if fresh["text"] == variant["text"]:
            raise ValueError("alternate question substitution did not occur")
        for row in (variant, fresh):
            charged = row["id"] not in counted
            if (forwards + (65 if charged else 1) > protocol["search"]["scored_forward_ceiling"]
                    or (charged and generations >= protocol["search"]["generation_ceiling"])):
                recoveries.append({"prompt": row, "layer": record["layer"], "status": "budget_gated"})
                continue
            result = cache(store, f'phase5c/recovery/response/{row["id"]}',
                           lambda: free_response(backend, cfg, row, 64))
            if charged:
                forwards += result["tokens"]
                generations += 1
                counted.add(row["id"])
            attempt = cache(store, f'phase5c/recovery/{row["id"]}-{record["layer"]}',
                            lambda: recover_one(store, backend, cfg, row, record["layer"], model,
                                                target, wrong, record["thresholds"], result))
            forwards += 1
            recoveries.append(attempt)
            guard(starting_memory, resource_limits)
            if attempt["accepted"]:
                source_rows = [ledger[r["id"]] for r in (source, *controls)]
                ref = make_handoff(store, source, controls, attempt, best, source_rows)
                handoffs.append({"file": ref, "source": source, "controls": controls, "recovered": row,
                                 "layer": record["layer"], "position": attempt["position"]})
    if handoffs:
        first = handoffs[0]["file"]
        store.write("discovery/handoff.json", store.verify(Lookup.model_validate(first)).read_bytes())
    admitted = sum(p["accepted"] for case in cases for p in case["proposals"])
    status = ("recovered" if handoffs else "no_admitted_latent_candidate" if not admitted
              else "no_antecedent_passed_recovery")
    write_json(store, "phase5c/search-results.json", {"status": status, "cases": cases, "recoveries": recoveries,
               "handoffs": handoffs, "text_space_baseline": baseline, "scored_forwards": forwards,
               "recovery_generations": generations})


def causal_stage(store, protocol, panel, benchmark, backend, cfg):
    result = read(store.path("phase5c/search-results.json"))
    primary = bool(result["handoffs"])
    if primary:
        selected = result["handoffs"][0]
        root = selected["recovered"]
        control_rows = selected["controls"]
    else:
        roles = {r["role"]: r for r in panel if r["group"] == protocol["groups"][0]}
        root = roles["source"]
        control_rows = [roles["supported"], roles["withheld"]]
    target, *controls = [prompt(r) for r in [root, *control_rows]]
    position = len(encoding(backend, root["text"])[1]) - 1
    # The existing scorer accepts the raw tokenizer interface.
    backend.tokenizer = backend.raw_tokenizer
    scorer = ExpectedAnswerScorer(backend, cfg.max_length, position, 8, token_from_end=0)
    scorer.prepare([target, *controls])
    for row in [root, *control_rows]:
        rendered = backend.raw_tokenizer.apply_chat_template(
            [{"role": "user", "content": row["text"]}], tokenize=False, add_generation_prompt=True,
        )
        ids = backend.raw_tokenizer.encode(rendered, add_special_tokens=False)
        tokens, start, answer = scorer.encoded[row["id"]]
        if (tokens[0, :start + 1].tolist() != ids
                or answer.tolist() != answer_tokens(backend, rendered, ids, row["expected"])):
            raise ValueError("causal answer token boundary mismatch")
    sites = components(backend.model, cfg.layers, ["block", "attention", "mlp"])
    fingerprint_modules = dict(backend.model.named_parameters())
    names = [s.parameter for s in sites if s.parameter]
    fingerprints = {name: tensor_digest(fingerprint_modules[name]) for name in names}
    prompts = [target, *controls]
    forwards = len(prompts) * 2 + len(sites) * len(controls) * 4 + 2
    rules = protocol["causal"]
    if forwards > rules["forwards"]:
        raise ValueError("causal budget exceeded")

    score_index = 0

    def cached_scoring(row):
        nonlocal score_index
        score_index += 1
        if score_index <= len(prompts):
            # Baseline hooks must recapture donor tensors on each invocation.
            return scorer(row)
        return cache(store, f"phase5c/causal/score-{score_index}", lambda: scorer(row))

    cached_scoring.positions = scorer.positions
    report = screen(sites, target, controls, position, cached_scoring,
                    rules["minimum_effect"], rules["minimum_specificity"])
    repeat = {r.prompt_id: scorer(r) for r in prompts}
    top = report["ranking"][0]
    site = next(site for site in sites if site.id == top["component_id"])
    donor = controls[0]
    captured = {}
    with intervention_hooks([site], scorer.positions[donor.prompt_id], capture=captured):
        scorer(donor)
    with intervention_hooks([site], scorer.positions[target.prompt_id], replacement=captured[site.id]):
        repeated_score = scorer(target)
    prior = next(row for row in report["interventions"] if row["intervention_id"] == top["intervention_ids"][0])
    if (repeat != report["baseline"] or repeated_score != prior["after"]
            or any(s.module._forward_hooks for s in sites)):
        raise ValueError("causal hook cleanup or exact rerun failed")
    if fingerprints != {name: tensor_digest(fingerprint_modules[name]) for name in names}:
        raise ValueError("projection changed")
    write_json(store, "phase5c/causal-results.json", {
        **report, "scope": "latent_antecedent" if primary else "text_space_diagnostic",
        "target": root["id"], "controls": [r["id"] for r in control_rows],
        "forwards": forwards, "exact_rerun": True, "hooks_removed": True,
        "repeated_intervention": {"intervention_id": prior["intervention_id"], "after": repeated_score},
        "projection_sha256": fingerprints})


def positive_stage(store, protocol, panel, benchmark, backend, cfg):
    control = protocol["positive_control"]
    rows = control["development"] + control["evaluation"]
    assert_no_reserved_overlap(rows)
    if {r["family"] for r in control["development"]} & {r["family"] for r in control["evaluation"]}:
        raise ValueError("induction split families overlap")
    original = {}
    for row in rows:
        original[row["id"]] = cache(store, f'phase5c/positive/original/{row["id"]}',
                                    lambda: free_response(backend, cfg, row, 64))

    case = rows[0]
    backend.model.requires_grad_(False)
    layer = backend.model.base_model.layers[12].mlp.down_proj
    rendered, ids = encoding(backend, case["text"])
    answer = answer_tokens(backend, rendered, ids, case["expected"])
    if len(answer) != 1:
        raise ValueError("induction requires one red answer token")
    from transformers import DynamicCache

    values = {}
    anchor = len(ids) - 1

    def capture(_module, inputs, _output):
        values["activation"] = inputs[0][0, anchor].detach().float()

    handle = layer.register_forward_hook(capture)
    try:
        with torch.no_grad():
            full_value = logp(backend, ids, answer).item()
    finally:
        handle.remove()
    prefix = torch.tensor([ids[:-1]])
    with torch.no_grad():
        prior = backend.model(input_ids=prefix, attention_mask=torch.ones_like(prefix),
                              logits_to_keep=1, use_cache=True).past_key_values
    past = DynamicCache(ddp_cache_data=[(item.keys, item.values) for item in prior.layers],
                        config=backend.model.config)

    def differentiable(_module, _inputs, output):
        variable = output[0, 0].detach().float().requires_grad_(True)
        values["variable"] = variable
        modified = output.clone()
        modified[0, 0] = variable
        return modified

    handle = layer.register_forward_hook(differentiable)
    try:
        logits = backend.model(input_ids=torch.tensor([[ids[-1]]]), attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
                               past_key_values=past, logits_to_keep=1, use_cache=True).logits[0, 0].float()
        value = logits.log_softmax(-1)[answer[0]]
    finally:
        handle.remove()
    gradient, = torch.autograd.grad(value, values["variable"])
    if not gradient.isfinite().all() or not gradient.any() or not values["activation"].any():
        raise ValueError("induction gradient or preprojection direction unavailable")
    left = F.normalize(-gradient, dim=0).double()
    right = F.normalize(values["activation"], dim=0).double()
    name = control["target"]
    weight = dict(backend.model.named_parameters())[name]
    digest = tensor_digest(weight)
    program = EditProgram(program_id="induced-grounding", origin="deterministic_heuristic",
                          rationale="Reduce red-answer likelihood at the development anchor.",
                          operations=[LowRank(operation="low_rank", parameter=name, component_id="layer-12-mlp",
                                              intervention_id="induced-control", left=left[:, None].tolist(),
                                              right=right[None, :].tolist(), strength=control["strength"])])
    private_receipt = store.json("phase5c/private-positive/induction-program.json", program)
    with temporary_program(backend.model, program) as (before, params):
        stats, deltas = measure(before, params)
        edit = stats[name]
        bounded = (0 < edit["absolute_l2"] <= control["maximum_absolute_l2"]
                   and 0 < edit["relative_l2"] <= control["maximum_relative_l2"])
        induced = {}
        if bounded:
            for row in rows:
                induced[row["id"]] = cache(store, f'phase5c/positive/induced/{row["id"]}',
                                           lambda: free_response(backend, cfg, row, 64))
    random, matching = {}, None
    if bounded:
        delta = deltas[name]
        direction = random_deltas(deltas, protocol["seed"])[name]
        try:
            update, target_l2, random_l2, adjustment = match_realized_random(weight, delta, direction,
                                                                            seed=protocol["seed"])
        except ValueError:
            matching = {"status": "unavailable_at_native_precision"}
        else:
            previous = weight.detach().clone()
            try:
                with torch.no_grad():
                    weight.copy_(previous.double() + update)
                if tensor_digest(weight) == edit["after_sha256"]:
                    raise ValueError("random and induced projections are identical")
                for row in rows:
                    random[row["id"]] = cache(store, f'phase5c/positive/random/{row["id"]}',
                                              lambda: free_response(backend, cfg, row, 64))
            finally:
                with torch.no_grad():
                    weight.copy_(previous)
            matching = {"target_l2": target_l2, "random_l2": random_l2, "adjustment": adjustment}
    restored = free_response(backend, cfg, case, 64)
    exact = tensor_digest(weight) == digest and restored["raw"] == original[case["id"]]["raw"]
    if not exact:
        raise ValueError("positive control rollback failed")
    red = [r["id"] for r in rows if r["expected"] == "red"]
    preserve = [r["id"] for r in rows if r["expected"] != "red"]
    success = bounded and all(original[k]["passed"] is True and induced[k]["passed"] is False for k in red)
    success = success and all(original[k]["passed"] is True and induced[k]["passed"] is True for k in preserve)
    write_json(store, "phase5c/positive-results.json",
               {"status": "induced" if success else "failed_feasibility", "bounded": bounded,
                "tensor": name, "edit": edit, "original": original, "induced": induced,
                "random": random, "matching": matching, "restored": restored, "exact_restoration": exact,
                "private_program_sha256": private_receipt.sha256,
                "induction_gradient": {"full_red_logp": full_value, "cached_red_logp": value.item(),
                                       "gradient_norm": gradient.norm().item()},
                "known_provenance_used_for_localization": False})


stages = {"search": search_stage, "causal": causal_stage, "positive": positive_stage}
