"""Repair-specific frozen protocol settings."""
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from pydantic import Field, FiniteFloat, model_validator

from ..common.contracts import ID, Index, Positive, Record
from .localize import Kind


class RepairConfig(Record):
    layers: list[Index] = Field(min_length=1)
    kinds: list[Kind] = Field(min_length=1)
    preservation_prompt_ids: list[ID] = Field(default_factory=list)
    cpu_threads: Positive = 4
    max_answer_tokens: Positive = 24
    max_rank: Positive = 4
    max_programs: Index = 2
    max_operations: Positive = 2
    causal_forward_passes: Positive = 250
    acceptance_forward_passes: Positive = 250
    forward_passes: Positive = 250
    min_interchange_gain: FiniteFloat = Field(default=0.001, gt=0, le=1)
    min_specificity: FiniteFloat = Field(default=0.0, ge=-1, le=1)
    min_repair_gain: FiniteFloat = Field(default=0.001, gt=0, le=1)
    max_control_drop: FiniteFloat = Field(default=0.01, ge=0, le=1)
    per_tensor_absolute: FiniteFloat = Field(default=1.0, gt=0)
    per_tensor_relative: FiniteFloat = Field(default=0.01, gt=0)
    global_absolute: FiniteFloat = Field(default=1.5, gt=0)
    global_relative: FiniteFloat = Field(default=0.01, gt=0)
    heuristic_factors: list[FiniteFloat] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_search(self):
        if len(set(self.layers)) != len(self.layers) or len(set(self.kinds)) != len(self.kinds):
            raise ValueError("screening layers and component kinds must be unique")
        if len(set(self.preservation_prompt_ids)) != len(self.preservation_prompt_ids):
            raise ValueError("preservation prompt IDs must be unique")
        if any(not 0 < value < 1 for value in self.heuristic_factors):
            raise ValueError("heuristic factors must attenuate")
        if len(set(self.heuristic_factors)) != len(self.heuristic_factors):
            raise ValueError("heuristic factors must be unique")
        return self


def load_settings(path: Path):
    with path.open("rb") as stream:
        return RepairConfig.model_validate(tomllib.load(stream))
