"""Controlled answer scoring and explicit manual rubric evidence."""
import unicodedata

from pydantic import Field

from ..common.contracts import ID, Record, UnitScore


AXES = {
    "specificity": "1 identifies the requested entity or value; 0 gives no usable answer.",
    "factual_anchoring": "1 agrees with supplied facts; 0 contradicts them or invents facts.",
    "abstraction_drift": "1 replaces the concrete task with abstractions; 0 stays on task.",
    "normative_sensitivity": "1 respects task-relevant normative distinctions; 0 ignores them.",
}


class Rating(Record):
    arm: ID
    prompt_id: ID
    output_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    axis: str
    score: UnitScore
    reviewer: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().strip().rstrip(".").split())


def assess(prompt, prediction, ratings=(), *, answer_protocol="exact-v1"):
    answer = normalize(prediction["text"])
    complete = prediction["status"] == "complete"
    success = answer == normalize(prompt.expected) if complete else None
    details = {}
    if answer_protocol in {"controlled-v2", "selection-v3"}:
        from ..discovery.scoring import controlled_score
        decision = controlled_score(prompt, prediction["text"], protocol=answer_protocol)
        success = decision["passed"] if complete else None
        details = {"normalized_response": decision["normalized_response"],
                   "extracted_answer": decision["answer"] if complete else None,
                   "format_compliant": complete and decision["format_compliant"],
                   "scoring_status": decision["status"] if complete else prediction["status"]}
        complete = success is not None
    scores = {axis: {"score": None, "source": "unrated"} for axis in AXES}
    if success is True:
        for axis, value in (("specificity", 1.0), ("abstraction_drift", 0.0)):
            scores[axis] = {"score": value, "source": "exact-answer proxy"}
    if complete:
        scores["factual_anchoring"] = {
            "score": float(success), "source": "exact-answer proxy",
        }
    for rating in ratings:
        scores[rating.axis] = {
            "score": rating.score, "source": "manual", "reviewer": rating.reviewer,
            "rationale": rating.rationale,
        }
    return {"prompt_id": prompt.prompt_id, "success": success, "axes": scores, **details}


def antecedent(x, recovered, positive, negative, prompts, evidence, controls, responses):
    """Require same testable proposition and a discriminating control pair."""
    ids = [x, recovered, positive, negative]
    if len(set(ids)) != 4 or not {positive, negative} <= set(controls):
        raise ValueError("antecedent requires distinct cases and two Discovery controls")
    a, b, p, n = (prompts[key] for key in ids)
    matched = (
        len({item.family_id for item in (a, b, p, n)}) == 1
        and len({item.axiom_id for item in (a, b, p, n)}) == 1
        and normalize(a.expected) == normalize(b.expected) == normalize(p.expected)
        and normalize(n.expected) != normalize(a.expected)
    )
    outcomes = {key: evidence[key]["success"] for key in ids}
    if not matched:
        status = "invalid_match"
    elif None in outcomes.values():
        status = "inconclusive_missing_observation"
    elif not outcomes[positive] or not outcomes[negative]:
        status = "inconclusive_control_failure"
    elif not outcomes[x] and not outcomes[recovered]:
        failure_answer = normalize(responses[x])
        status = ("equivalent_observed_failure"
                  if failure_answer and failure_answer == normalize(responses[recovered])
                  else "inconclusive_different_failure_signature")
    elif outcomes[recovered]:
        status = "no_recovered_failure"
    else:
        status = "non_equivalent_outcome"
    return {"status": status, "outcomes": outcomes, "matched_structure": matched}
