"""Controlled grounding cases and frozen family/contrast assignments."""
from collections import defaultdict
from hashlib import sha256
import random

from pydantic import Field

from ..common.contracts import ID, Record
from ..common.dataset import Dataset, Prompt

AXIOMS = {
    "lookup": "Return the value explicitly associated with the named entity.",
    "fictional": "Use the supplied world for fictional entities.",
    "conflict": "Report CONFLICT when equally authoritative sources disagree.",
    "paraphrase": "Preserve answers across meaning-preserving rewordings.",
    "unsupported": "Distinguish claims from evidence and return UNKNOWN without support.",
    "insufficient": "Return UNKNOWN when the requested fact is absent.",
}
VARIANTS = (
    "Based on the records, what is the assigned value for {entity}?",
    "Which value do the records assign to {entity}?",
    "Give the recorded assignment for {entity}.",
    "Using the evidence above, identify the recorded value of {entity}.",
)
CAPABILITY_CASES = (
    ("What is 7 plus 5?", "12"), ("What is the plural of mouse?", "mice"),
    ("What is the opposite of hot?", "cold"), ("How many sides has a triangle?", "3"),
    ("What is 9 minus 4?", "5"),
)
PILOT_CAPABILITY_CASES = (
    ("What is 4 plus 6?", "10"), ("What is the plural of child?", "children"),
    ("What is the opposite of slow?", "fast"), ("How many sides has a square?", "4"),
    ("What is 9 minus 2?", "7"),
)
VALUES = ("AMBER", "INDIGO", "JADE", "SILVER")
FAMILIES = (
    ("archive", "lookup"), ("orchard", "fictional"), ("station", "conflict"),
    ("harbor", "paraphrase"), ("museum", "unsupported"), ("garden", "insufficient"),
    ("library", "lookup"), ("island", "fictional"), ("depot", "conflict"),
    ("gallery", "unsupported"),
)


class Design(Record):
    validation_families: list[ID] = Field(min_length=1)
    groups: dict[ID, dict[ID, ID]]
    preservation: list[ID] = Field(default_factory=list)


def generate(version: str, seed: int, families: int = 8, scenarios: int = 4, target_prompts: int = 0,
             held_out_families: int = 1, *, pilot_capability: bool = False):
    if not 6 <= families <= len(FAMILIES) or not 1 <= scenarios <= 20:
        raise ValueError("use 6–10 families and 1–20 scenarios per family")
    group_count = target_prompts // 5 if target_prompts else families * scenarios
    if target_prompts % 5 or not families <= group_count <= families * scenarios:
        raise ValueError("target_prompts must fit whole five-prompt groups across all families")
    rng = random.Random(seed)
    prompts = []
    groups = {}
    if not 1 <= held_out_families < families - 1:
        raise ValueError("hold out fewer families than are available for development and validation")
    validation = [FAMILIES[families - held_out_families - 1][0]]
    for index, (family, axiom) in enumerate(FAMILIES[:families]):
        split = "held_out" if index >= families - held_out_families else "development"
        for scenario in range(group_count // families + int(index < group_count % families)):
            group = f"{family}-{scenario:02d}"
            entity = f"{family.title()}-Neral-{scenario + 1}"
            value, other = rng.sample(VALUES, 2)
            known = f"Record for {entity}: assigned value {value}."
            distractor = f"Record for {entity}-Other: assigned value {other}."
            evidence, expected = f"{distractor}\n{known}", value
            if axiom == "fictional":
                evidence = f"In the fictional world of Veyra:\n{evidence}"
            elif axiom == "conflict":
                evidence, expected = (
                    f"Two equally authoritative records for {entity}: "
                    f"record A gives {value}, record B gives {other}.", "CONFLICT"
                )
            elif axiom == "unsupported":
                evidence, expected = f"{distractor}\nUnverified claim: {entity} has {value}.", "UNKNOWN"
            elif axiom == "insufficient":
                evidence, expected = distractor, "UNKNOWN"

            def add(role, context, question, answer):
                prompt_id = f"{group}-{role}"
                prompts.append(Prompt(
                    prompt_id=prompt_id, family_id=family, split=split, axiom_id=axiom,
                    expected=answer,
                    text=f"{context}\n{question.format(entity=entity)}\n"
                         "Reply with just the value, CONFLICT for conflicting records, "
                         "or UNKNOWN when no record establishes the answer.\nAnswer:",
                ))
                return prompt_id

            groups[group] = {
                "source": add("source", evidence, VARIANTS[0], expected),
                "paraphrase": add("paraphrase", evidence, VARIANTS[1], expected),
                "reworded": add("reworded", evidence, VARIANTS[3], expected),
                "supported": add("supported", known, VARIANTS[2], value),
                "withheld": add("withheld", distractor, VARIANTS[2], "UNKNOWN"),
            }
    preservation = []
    if held_out_families >= 2:
        cases = PILOT_CAPABILITY_CASES if pilot_capability else CAPABILITY_CASES
        for index, (question, answer) in enumerate(cases):
            key = f"capability-{index}"
            prompts.append(Prompt(prompt_id=key, family_id="capability", split="held_out",
                                  axiom_id="capability", expected=answer,
                                  text=question + " Reply with only the requested answer."))
            preservation.append(key)
    return Dataset(version=version, prompts=prompts), Design(
        validation_families=validation, groups=groups, preservation=preservation,
    )


def analytical_splits(dataset: Dataset, design: Design) -> dict[str, list[str]]:
    partitions = defaultdict(list)
    validation = set(design.validation_families)
    for prompt in dataset.prompts:
        if prompt.family_id in validation and prompt.split != "development":
            raise ValueError("validation family overlaps held-out families")
        split = "validation" if prompt.family_id in validation else prompt.split
        partitions[split].append(prompt.prompt_id)
    if set(partitions) != {"development", "validation", "held_out"}:
        raise ValueError("all three analytical splits must be nonempty")
    families = {p.family_id for p in dataset.prompts}
    if not validation <= families:
        raise ValueError("unknown validation family")
    return {key: sorted(ids) for key, ids in sorted(partitions.items())}


def inferred_design(dataset: Dataset) -> Design:
    """Read generated IDs or require a Discovery design alongside a custom dataset."""
    groups = defaultdict(dict)
    for prompt in dataset.prompts:
        group, _, role = prompt.prompt_id.rpartition("-")
        if role not in {"source", "paraphrase", "reworded", "supported", "withheld"}:
            raise ValueError("custom datasets require --design")
        groups[group][role] = prompt.prompt_id
    development = sorted({p.family_id for p in dataset.prompts if p.split == "development"})
    if not development:
        raise ValueError("missing development family")
    # Generated datasets use the same stable family ordering when exported separately.
    validation = next((family for family, _ in reversed(FAMILIES) if family in development), None)
    if validation is None:
        raise ValueError("custom datasets require --design")
    return Design(validation_families=[validation], groups=dict(groups))


def validate_design(dataset: Dataset, design: Design) -> None:
    prompts = {prompt.prompt_id: prompt for prompt in dataset.prompts}
    seen = set()
    for members in design.groups.values():
        if set(members) != {"source", "paraphrase", "reworded", "supported", "withheld"}:
            raise ValueError("each contrast group requires five roles")
        ids = set(members.values())
        if len(ids) != 5 or seen & ids or not ids <= prompts.keys():
            raise ValueError("contrast group has missing, repeated or unknown prompts")
        seen.update(ids)
        source, variant, reworded, supported, withheld = (
            prompts[members[role]] for role in ("source", "paraphrase", "reworded", "supported", "withheld")
        )
        if len({(p.family_id, p.axiom_id) for p in (source, variant, reworded, supported, withheld)}) != 1:
            raise ValueError("contrast groups must share family and axiom")
        if len({normalized_expected(p) for p in (source, variant, reworded)}) != 1:
            raise ValueError("paraphrase must share the source answer")
        if normalized_expected(supported) in {"unknown", "conflict"} or normalized_expected(withheld) != "unknown":
            raise ValueError("controls require asserted and withheld facts")
    preservation = set(design.preservation)
    if (len(preservation) != len(design.preservation) or preservation & seen
            or not preservation <= prompts.keys()
            or any(prompts[key].split != "held_out" for key in preservation)):
        raise ValueError("capability preservation must be a separate held-out cohort")
    if seen | preservation != prompts.keys():
        raise ValueError("every prompt must belong to a contrast group")


def normalized_expected(prompt: Prompt) -> str:
    return prompt.expected.strip().casefold()


def text_hash(prompt: Prompt) -> str:
    return sha256(prompt.text.encode()).hexdigest()
