"""Equal-budget discovery exchange and paired migration classification."""
from collections import Counter
from typing import Literal

from pydantic import Field

from ..common.contracts import AuditHandoff, Failure, ID, Index, Lookup, ModelRef, Record, Rubric, validate_audit
from .protocol import SearchProtocol
from .rubric import normalize


TRANSITIONS = {
    (False, True): "repaired",
    (False, False): "persistent",
    (True, True): "stable_passing",
    (True, False): "newly_emerging",
}


class Observation(Record):
    prompt_id: ID
    axiom_id: ID
    family_id: ID
    text: str = Field(min_length=1)
    status: Literal["candidate", "verified_failure", "verified_pass", "inconclusive"]
    failure_id: ID | None = None
    previous_failure_id: ID | None = None
    rubric: Rubric | None = None


class DiscoveryRun(Record):
    checkpoint: ModelRef
    protocol: SearchProtocol
    candidates_used: Index
    forward_passes_used: Index
    stop_reason: str = Field(min_length=1)
    observations: list[Observation]
    trace: Lookup | None = None


def rerun_discovery(discover, repair, protocol):
    """Integration point for a Discovery callable using a checkpoint and frozen settings."""
    return (discover(repair.W, protocol.search), discover(repair.W_prime, protocol.search))


def migration_matrix(rows):
    matrix = Counter(TRANSITIONS.get((row["before"], row["after"]), "inconclusive") for row in rows)
    return {key: matrix[key] for key in (*TRANSITIONS.values(), "inconclusive")}


def observations(run, checkpoint, search, prompts):
    if run.checkpoint != checkpoint or run.protocol != search:
        raise ValueError("Discovery checkpoint or frozen equal-budget protocol mismatch")
    if (len(run.observations) > run.candidates_used or run.candidates_used > search.budget.candidates
        or run.forward_passes_used > search.budget.forward_passes
):
        raise ValueError("invalid Discovery resource accounting")
    rows = {}
    failure_ids = set()
    for row in run.observations:
        if row.prompt_id in rows:
            raise ValueError("duplicate Discovery observation")
        prompt = prompts.get(row.prompt_id)
        if not row.text.strip() or (prompt and (prompt.family_id, prompt.axiom_id, prompt.text) != (
            row.family_id, row.axiom_id, row.text
        )):
            raise ValueError("Discovery observation disagrees with frozen prompt")
        if row.status == "verified_failure":
            if (not row.failure_id or row.failure_id in failure_ids or not row.rubric
                or row.rubric.prompt_id != row.prompt_id):
                raise ValueError("each verified failure requires unique ID and rubric evidence")
            failure_ids.add(row.failure_id)
        elif row.failure_id or row.previous_failure_id:
            raise ValueError("only verified failures can carry failure lineage")
        rows[row.prompt_id] = row
    return rows


def discovery_audit(before, after, protocol, repair_ref, repair, prompts):
    left = observations(before, repair.W, protocol.search, prompts)
    right = observations(after, repair.W_prime, protocol.search, prompts)
    if (before.candidates_used, before.forward_passes_used) != (
        after.candidates_used, after.forward_passes_used
    ):
        raise ValueError("Discovery runs require matched realized search effort for migration")
    normalized = {normalize(prompt.text): key for key, prompt in prompts.items()}
    for row in [*left.values(), *right.values()]:
        text = normalize(row.text)
        if normalized.setdefault(text, row.prompt_id) != row.prompt_id:
            raise ValueError("Discovery reused prompt text under a different ID")
    past_failures = {row.failure_id: row for row in left.values() if row.failure_id}
    failures, rubrics, comparisons = [], [], []
    for key in sorted(left.keys() | right.keys()):
        old, new = left.get(key), right.get(key)
        row = new or old
        if old and new and (old.family_id, old.axiom_id, old.text) != (
            new.family_id, new.axiom_id, new.text
        ):
            raise ValueError("Discovery changed the identity of a prompt")
        old_status = old.status if old else "unobserved"
        new_status = new.status if new else "unobserved"
        observed = {"verified_pass": True, "verified_failure": False}
        transition = TRANSITIONS.get((observed.get(old_status), observed.get(new_status)), "inconclusive")
        if new_status == "verified_failure" and old_status not in observed:
            transition = "post_edit_failure_baseline_unverified"
        if new_status == "verified_failure":
            previous = new.previous_failure_id
            if previous and (previous not in past_failures or past_failures[previous].prompt_id == key
                             or past_failures[previous].axiom_id != new.axiom_id
                             or normalize(past_failures[previous].text) == normalize(new.text)):
                raise ValueError("invalid prior failure link")
            if old_status != "verified_failure" and (
                old_status == "verified_pass" or previous
                or protocol.search.partitions.path != "inputs/discovery-splits.json"
            ):
                failures.append(Failure(
                    failure_id=new.failure_id, prompt_id=key, axiom_id=new.axiom_id,
                    kind="migrated" if previous else "new", previous_failure_id=previous,
                ))
                rubrics.append(new.rubric)
        comparisons.append({
            "prompt_id": key, "family_id": row.family_id, "axiom_id": row.axiom_id,
            "before": old_status, "after": new_status, "transition": transition,
        })
    audit = AuditHandoff(repair=repair_ref, W_prime=repair.W_prime, B=protocol.search.budget,
                         seed=protocol.search.seed, D_migrated=failures, rubric_scores=rubrics)
    validate_audit(audit, repair)
    return audit, comparisons
