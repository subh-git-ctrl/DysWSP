"""Discovery-only settings, separate from the frozen shared config schema."""
from pathlib import Path
from typing import Literal
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from pydantic import Field

from ..common.contracts import Index, Positive, Record


class Settings(Record):
    answer_protocol: Literal["exact-v1", "controlled-v2", "selection-v3"] = "exact-v1"
    families: int = Field(default=8, ge=6, le=10)
    held_out_families: int = Field(default=1, ge=1, le=3)
    pilot_capability: bool = False
    scenarios: int = Field(default=4, ge=1, le=20)
    target_prompts: Index = 0
    activation_stride: Index = 0
    max_vectors_per_site: Positive = 8192
    baseline_generation_budget: Positive = 250
    recovery_generation_budget: Positive = 250
    generation_budget: Positive = 250
    sae_width: Positive = 32
    training_steps: Positive = 80
    batch_size: Positive = 16
    learning_rate: float = Field(default=0.003, gt=0)
    sparsity: float = Field(default=0.01, ge=0)
    token_from_end: Index = 0
    features: Positive = 5
    search_steps: Positive = 2
    step_size: float = Field(default=0.10, gt=0)
    max_displacement: float = Field(default=0.50, gt=0)
    max_neighbor_distance: float = Field(default=2.0, gt=0)
    max_cycle_error: float = Field(default=1.0, gt=0)
    min_cosine: float = Field(default=0.80, ge=-1, le=1)
    max_recovery_distance: float = Field(default=2.0, gt=0)
    max_reconstruction_error: float = Field(default=2.0, gt=0)
    max_new_tokens: Positive = 8
    cpu_threads: Positive = 2


def load_settings(path: Path | Settings | None) -> Settings:
    if isinstance(path, Settings):
        return path
    if path is None:
        return Settings()
    with path.open("rb") as stream:
        return Settings.model_validate(tomllib.load(stream))
