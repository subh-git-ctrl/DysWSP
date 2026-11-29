"""Independent development-only verification for the controlled editing experiment."""
from contextlib import contextmanager

import torch

from ..discovery.model_selection import free_response
from ..discovery.phase5c import read, tensor
from ..discovery.run import cache
from ..discovery.model_selection import prompt
from ..evaluation.predictions import match_realized_random, random_deltas
from ..evaluation.rubric import antecedent, assess
from ..evaluation.statistics import grouped, metrics, paired_statistics
from .acceptance import tensor_digest
from .phase5d import full_margin


@contextmanager
def apply_delta(weight, update, expected=None):
    base = weight.detach().clone()
    original = tensor_digest(base)
    try:
        with torch.no_grad():
            weight.copy_(base.double() + update)
        edited = tensor_digest(weight)
        if edited == original or (expected is not None and edited != expected):
            raise ValueError("delta did not reproduce changed BF16 bytes")
        yield edited
    finally:
        with torch.no_grad():
            weight.copy_(base)
        if tensor_digest(weight) != original:
            raise ValueError("exact delta rollback failed")


def rank_trials(trials):
    def key(row):
        gains = list(row["margin_gain"].values())[:2]
        return (-row["target_passes"], -sum(gains)/max(1, len(gains)), row["index"])
    return sorted((row for row in trials if row["edit"]["bounded"]), key=key)


def rejection_reasons(row, p, validation):
    if not row["edit"]["bounded"]:
        return ["unusable_realized_bf16_delta"]
    if row["target_passes"] != 2:
        return ["both_target_wordings_did_not_pass"]
    if validation is None:
        return ["validation_gated_by_candidate_budget_or_prior_acceptance"]
    reasons = [f"required_case_did_not_pass:{key}" for key, outcome in validation.items()
               if outcome["passed"] is not True]
    if any(row["margin_gain"][p[k]] <= p["minimum_target_margin_gain"] for k in ("primary", "variant")):
        reasons.append("target_margin_did_not_increase")
    if any(row["margin_gain"][p[k]] < -p["maximum_control_margin_drop"] for k in ("support", "withheld")):
        reasons.append("matched_control_margin_degraded")
    return reasons


def verify(store, p, backend, cfg, rows, previous):
    trials = read(store.path("phase5d/trials.json"))
    ranked = rank_trials(trials)
    validations, acceptance = {}, None
    generations = {"new_original": 0, "validation": 0, "diagnostic": 0,
                   "unchanged": 0, "random": 0, "rollback": 0}
    generation_forwards = dict.fromkeys(generations, 0)
    verification_ids = [r["id"] for r in p["validation"]]
    controls = [p[k] for k in ("support", "withheld")] + p["capabilities"]
    validation_ids = verification_ids + controls
    margins = [p[k] for k in ("primary", "variant", "support", "withheld")]
    original = dict(previous)
    params = dict(backend.model.named_parameters())

    def responses(ids, name, budget_key):
        out = {}
        for key in ids:
            out[key] = cache(store, f"phase5d/{name}/response/{key}",
                             lambda: free_response(backend, cfg, rows[key], p["max_new_tokens"]))
            generations[budget_key] += 1
            generation_forwards[budget_key] += out[key]["tokens"]
        return out

    original.update(responses(verification_ids, "original", "new_original"))

    def replay(row):
        name, receipt = row["tensor"], row["edit"]
        param = params[name]
        if tensor_digest(param) != receipt["before_sha256"]:
            raise ValueError("wrong original BF16 projection")
        return apply_delta(param, tensor(store, row["delta"]), receipt["after_sha256"])

    for row in [candidate for candidate in ranked if candidate["target_passes"] == 2][:p["max_validation_finals"]]:
        with replay(row):
            result = responses(validation_ids, f'verify/{row["index"]}', "validation")
        validations[str(row["index"])] = result
        if not rejection_reasons(row, p, result):
            acceptance = row["index"]
            break
    audited = next((x for x in ranked if x["index"] == acceptance), None) if acceptance is not None else next(iter(ranked), None)
    dispositions = [{"index": row["index"], "status": "accepted" if row["index"] == acceptance else "rejected",
                     "reasons": rejection_reasons(row, p, validations.get(str(row["index"])))}
                    for row in trials]
    unchanged = responses(list(rows), "unchanged", "unchanged")
    agreement = {k: original[k]["raw"] == unchanged[k]["raw"] for k in rows}
    targets, random, match, restored, random_margins = {}, {}, None, None, {}
    edit_sha, random_sha = None, None
    if audited:
        targets = dict(audited["responses"])
        reviewed = validations.get(str(audited["index"]))
        if reviewed is None:
            with replay(audited):
                reviewed = responses(validation_ids, f'diagnostic/{audited["index"]}', "diagnostic")
        targets.update(reviewed)
        edit_sha = audited["edit"]["after_sha256"]
        name = audited["tensor"]
        param = params[name]
        delta = tensor(store, audited["delta"])
        random_direction = random_deltas({name: delta}, p["seed"])[name]
        try:
            matched, target_norm, random_norm, adjustment = match_realized_random(
                param, delta, random_direction, tolerance=p["random_relative_tolerance"], seed=p["seed"])
        except ValueError as error:
            match = {"status": "unavailable_at_bf16_precision", "reason": str(error)}
        else:
            with apply_delta(param, matched) as random_sha:
                if random_sha == edit_sha:
                    raise ValueError("matched random realized tensor equals targeted edit")
                random = responses(list(rows), "random", "random")
                random_margins = {key: cache(store, f"phase5d/random/margins/{key}",
                                             lambda: full_margin(backend, rows[key], p["wrong"])) for key in margins}
            match = {"status": "matched", "target_l2": target_norm, "random_l2": random_norm,
                     "relative_error": abs(random_norm-target_norm)/target_norm, "adjustment": adjustment,
                     "target_sha256": edit_sha, "random_sha256": random_sha}
        baseline_check = responses([p["primary"]], "restored", "rollback")[p["primary"]]
        restored = {"tensor_sha256": tensor_digest(param),
                    "expected_sha256": audited["edit"]["before_sha256"], "raw": baseline_check["raw"],
                    "exact_text": original[p["primary"]]["raw"] == baseline_check["raw"]}
        if restored["tensor_sha256"] != restored["expected_sha256"] or not restored["exact_text"]:
            raise ValueError("post-verification restoration differs")
    if generations["validation"] > p["max_validation_generations"]:
        raise ValueError("validation generation budget exceeded")
    if sum(v for k, v in generations.items() if k != "validation") > p["max_verification_generations"]:
        raise ValueError("verification generation budget exceeded")
    surrogate_forwards = 4 + len(p["projections"])*8 + sum(len(row["margins"]) for row in trials) + len(random_margins)
    if surrogate_forwards > p["max_surrogate_forwards"]:
        raise ValueError("surrogate budget exceeded")
    prompts = {key: prompt(row) for key, row in rows.items()}
    scores, wording = {}, {}
    for arm, observations in (("original", original), ("unchanged", unchanged), ("targeted", targets), ("random", random)):
        if not observations:
            continue
        arm_scores = {}
        for key, response in observations.items():
            state = response["status"]
            arm_scores[key] = assess(prompts[key], {"text": response["raw"],
                "status": "complete" if state in {"ambiguous", "classified"} else state}, answer_protocol="selection-v3")
            if arm_scores[key]["success"] != response["passed"]:
                raise ValueError("Verification score did not replay selection-v3")
        scores[arm] = arm_scores
        keys = [p[k] for k in ("primary", "variant", "support", "withheld")]
        wording[arm] = antecedent(*keys, prompts, arm_scores, keys[2:],
                                 {k: observations[k]["answer"] or "" for k in keys})
    paired = {}
    for left, right in (("original", "unchanged"), ("original", "targeted"), ("original", "random"), ("random", "targeted")):
        if left in scores and right in scores:
            pairs = [{"prompt_id": k, "family_id": rows[k]["family"], "before": a["success"],
                      "after": scores[right][k]["success"]} for k, a in scores[left].items()]
            summary = metrics(pairs)
            # The helper's repaired cell counts fail-to-pass transitions; the inference about repair is accepted-only.
            if acceptance is None or right != "targeted":
                summary["repair_success_rate"] = None
            paired[f"{left}_vs_{right}"] = {"pairs": pairs, "metrics": summary,
                                           "statistics": paired_statistics(pairs, p["seed"], 500)}
    return {"accepted": acceptance, "comparison": audited["index"] if audited else None,
            "comparison_scope": "accepted_development_edit" if acceptance is not None else "rejected_edit_diagnostic",
            "trial_dispositions": dispositions, "validation": validations, "original": original,
            "arms": {"original": original, "unchanged": unchanged, "targeted": targets, "random": random},
            "rubric": scores, "wording_audits": wording, "paired": paired,
            "unchanged_exact_text": agreement, "matching": match, "random_margins": random_margins,
            "restoration": restored, "generation_counts": generations, "generation_forward_calls": generation_forwards,
            "surrogate_forwards": surrogate_forwards,
            "natural_discovery_handoff": None, "latent_migration": None,
            "repair_effectiveness": paired.get("original_vs_targeted", {}).get("metrics", {}).get("repair_success_rate")
                if acceptance is not None else None}
