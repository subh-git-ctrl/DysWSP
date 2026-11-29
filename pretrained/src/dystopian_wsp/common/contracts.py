"""Version 1 of the artifact exchange contracts."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

ID = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Index = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]
UnitScore = Annotated[FiniteFloat, Field(ge=0, le=1)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Lookup(Record):
    path: str
    sha256: Digest

    @model_validator(mode="after")
    def relative_path(self):
        if any(p in {"", ".", ".."} for p in self.path.split("/")) or any(
            c in self.path for c in ("\\", ":", "\x00")
        ):
            raise ValueError("expected a normalized relative POSIX path")
        return self


class TensorRef(Record):
    artifact: Lookup
    key: str = Field(min_length=1)
    shape: list[Index]
    dtype: str = Field(min_length=1)


class ModelRef(Record):
    checkpoint_id: ID
    model_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    files: list[Lookup] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_files(self):
        if len({file.path for file in self.files}) != len(self.files):
            raise ValueError("duplicate checkpoint file path")
        return self


class Budget(Record):
    candidates: Positive
    forward_passes: Positive


class Manifest(Record):
    schema_version: Literal[1] = 1
    run_id: ID
    evidence: Literal["synthetic", "observed"]
    model: ModelRef
    dataset_version: ID
    dataset: Lookup
    splits: dict[Literal["development", "held_out"], list[ID]]
    seed: Index
    budgets: Budget
    package_versions: dict[str, str] = Field(min_length=1)
    config: Lookup

    @model_validator(mode="after")
    def validate_membership(self):
        if set(self.splits) != {"development", "held_out"} or not all(self.splits.values()):
            raise ValueError("both splits must be nonempty")
        ids = [item for split in self.splits.values() for item in split]
        if len(ids) != len(set(ids)):
            raise ValueError("prompt IDs must occur in exactly one split")
        return self


class Rubric(Record):
    prompt_id: ID
    specificity: UnitScore
    factual_anchoring: UnitScore
    abstraction_drift: UnitScore
    normative_sensitivity: UnitScore
    rationale: str = Field(min_length=1)


class DiscoveryHandoff(Record):
    schema_version: Literal[1] = 1
    activation_id: ID
    x: ID
    x_star: ID
    z_star: TensorRef
    F: list[Index] = Field(min_length=1)
    l: Index
    t: Index
    prompt_families: dict[ID, ID]
    rubric_evidence: list[Rubric] = Field(min_length=1)
    controls: list[ID] = Field(min_length=1)

    @model_validator(mode="after")
    def linked_prompts(self):
        cases = {self.x, self.x_star, *self.controls}
        if set(self.controls) & {self.x, self.x_star}:
            raise ValueError("controls must differ from discovery prompts")
        if not cases <= self.prompt_families.keys():
            raise ValueError("missing prompt family membership")
        if {row.prompt_id for row in self.rubric_evidence} != cases:
            raise ValueError("rubric evidence must cover discovery prompts and controls")
        return self


class Threshold(Record):
    value: FiniteFloat
    meaning: str = Field(min_length=1)


class InterventionEvidence(Record):
    intervention_id: ID
    component_id: ID
    score: FiniteFloat
    metric: str = Field(min_length=1)


class Edit(Record):
    intervention_id: ID
    component_id: ID
    parameter: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    measured_magnitude: Annotated[FiniteFloat, Field(ge=0)]
    outcome: Literal["accepted", "rejected", "rolled_back"]


class RepairHandoff(Record):
    schema_version: Literal[1] = 1
    discovery: Lookup
    W: ModelRef
    W_prime: ModelRef
    delta_W: dict[str, TensorRef]
    C: list[ID] = Field(min_length=1)
    IE_scores: list[InterventionEvidence]
    tau: Threshold
    epsilon: Threshold
    edit_log: list[Edit]
    manifest: Manifest

    @model_validator(mode="after")
    def validate_lineage(self):
        if self.W != self.manifest.model:
            raise ValueError("original checkpoint must match the manifest")
        if self.epsilon.value < 0 or any(
            edit.outcome == "accepted" and edit.measured_magnitude > self.epsilon.value
            for edit in self.edit_log
        ):
            raise ValueError("edit exceeds the declared magnitude constraint")
        evidence = {row.intervention_id: row.component_id for row in self.IE_scores}
        if len(evidence) != len(self.IE_scores) or not set(evidence.values()) <= set(self.C):
            raise ValueError("intervention evidence must identify unique candidate interventions")
        if any(evidence.get(edit.intervention_id) != edit.component_id for edit in self.edit_log):
            raise ValueError("edit must cite evidence for the same component")
        accepted = {edit.parameter for edit in self.edit_log if edit.outcome == "accepted"}
        if accepted != self.delta_W.keys():
            raise ValueError("deltas must match the accepted edits")
        if accepted and self.W.checkpoint_id == self.W_prime.checkpoint_id:
            raise ValueError("accepted edits require a distinct checkpoint ID")
        return self


class Failure(Record):
    failure_id: ID
    prompt_id: ID
    axiom_id: ID
    kind: Literal["new", "migrated"]
    previous_failure_id: ID | None = None

    @model_validator(mode="after")
    def validate_previous(self):
        if (self.kind == "migrated") != (self.previous_failure_id is not None):
            raise ValueError("only migrated failures require a prior ID")
        return self


class AuditHandoff(Record):
    schema_version: Literal[1] = 1
    repair: Lookup
    W_prime: ModelRef
    D_migrated: list[Failure]
    B: Budget
    rubric_scores: list[Rubric]
    seed: Index

    @model_validator(mode="after")
    def audit_evidence(self):
        if not {row.prompt_id for row in self.D_migrated} <= {
            score.prompt_id for score in self.rubric_scores
        }:
            raise ValueError("each audit failure requires rubric evidence")
        return self


def validate_audit(audit: AuditHandoff, repair: RepairHandoff) -> None:
    if (audit.W_prime, audit.B, audit.seed) != (
        repair.W_prime, repair.manifest.budgets, repair.manifest.seed
    ):
        raise ValueError("audit must use the edited checkpoint, matched budget and frozen seed")
