"""Load frozen experiment settings from TOML."""
from pathlib import Path
from typing import Literal
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from pydantic import Field, model_validator

from .contracts import Budget, ID, Index, Positive, Record


class ModelConfig(Record):
    model_id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    layers: list[Index] = Field(min_length=1)
    batch_size: Positive = 2
    max_length: Positive = 128
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    non_thinking: bool = False

    @property
    def template_options(self):
        return {"enable_thinking": False} if self.non_thinking else {}

    @model_validator(mode="after")
    def unique_layers(self):
        if len(self.layers) != len(set(self.layers)):
            raise ValueError("configured layers must be unique")
        return self


class ExperimentConfig(Record):
    schema_version: int = Field(default=1, ge=1, le=1)
    seed: Index = Field(lt=2**32)
    dataset_version: ID
    model: ModelConfig
    budgets: Budget


def load_config(path: Path | ExperimentConfig) -> ExperimentConfig:
    if isinstance(path, ExperimentConfig):
        return path
    with path.open("rb") as stream:
        return ExperimentConfig.model_validate(tomllib.load(stream))
