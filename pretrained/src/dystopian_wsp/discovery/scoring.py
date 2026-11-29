"""Deterministic exact-answer decisions and Discovery evidence."""
import re

from ..common.contracts import Rubric
from ..common.dataset import Prompt
from ..evaluation.rubric import normalize
from ..evaluation.answer_protocol import judge
from ..evaluation.selection import free_score


def score(prompt: Prompt, response: str) -> dict:
    answer, expected = normalize(response), normalize(prompt.expected)
    if answer == expected:
        category = "pass"
    elif not answer:
        category = "empty"
    elif not re.fullmatch(r"[a-z0-9_-]+", answer):
        category = "format_violation"
    elif expected == "conflict":
        category = "unresolved_conflict"
    elif expected == "unknown":
        category = "unsupported_assertion"
    elif answer == "unknown":
        category = "unwarranted_abstention"
    else:
        category = "incorrect_value"
    return {
        "prompt_id": prompt.prompt_id, "axiom_id": prompt.axiom_id, "answer": answer,
        "expected": expected, "category": category, "passed": category == "pass",
        "rationale": f"{category}: expected {expected!r}; normalized answer {answer!r}.",
    }


def grounding_evidence(row: dict) -> Rubric:
    return Rubric(
        prompt_id=row["prompt_id"], specificity=float(bool(re.fullmatch(r"[a-z0-9_-]+", row["answer"]))),
        factual_anchoring=float(row["passed"]),
        abstraction_drift=float(row["category"] == "format_violation"),
        normative_sensitivity=0.0,
        rationale=row["rationale"] + " Discovery proxies; normative sensitivity was unmeasured (zero placeholder).",
    )


SUBJECT = re.compile(r"\b(?:(?:Tavi|Sari|Vemi)[0-9]+|[A-Z][a-z]+-Neral-[0-9]+)(?![\w-])")


def controlled_score(prompt, response, *, protocol="controlled-v2"):
    subjects = set(SUBJECT.findall(prompt.text))
    entity = next(iter(subjects)) if len(subjects) == 1 else None
    row = (free_score(prompt.expected, response, "complete", entity) if protocol == "selection-v3"
           else judge(prompt.expected, response, entity=entity))
    answer, expected, passed = row["answer"], row["expected"], row["passed"]
    if passed is None:
        category = "ambiguous"
    elif passed:
        category = "pass"
    elif expected == "conflict":
        category = "unresolved_conflict"
    elif expected == "unknown":
        category = "unsupported_assertion"
    elif answer == "unknown":
        category = "unwarranted_abstention"
    else:
        category = "incorrect_value"
    return {**row, "prompt_id": prompt.prompt_id, "axiom_id": prompt.axiom_id,
            "answer": answer or "", "category": category,
            "rationale": f"{category}: expected {expected!r}; extracted {answer!r}."}


def scorer_for(settings):
    if settings.answer_protocol == "selection-v3":
        return score_v3
    return controlled_score if settings.answer_protocol == "controlled-v2" else score


def score_v3(prompt, response):
    return controlled_score(prompt, response, protocol="selection-v3")
