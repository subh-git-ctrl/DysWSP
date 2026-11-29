"""Controlled prompt records and family-disjoint dataset validation."""
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .contracts import ID, Record


class Prompt(Record):
    prompt_id: ID
    family_id: ID
    split: Literal["development", "held_out"]
    text: str = Field(min_length=1)
    axiom_id: ID
    expected: str = Field(min_length=1)


class Dataset(Record):
    version: ID
    prompts: list[Prompt] = Field(min_length=2)

    @model_validator(mode="after")
    def check_splits(self):
        families = {}
        seen = set()
        texts = set()
        for prompt in self.prompts:
            if prompt.prompt_id in seen:
                raise ValueError(f"duplicate prompt ID: {prompt.prompt_id}")
            seen.add(prompt.prompt_id)
            normalized = " ".join(prompt.text.casefold().split())
            if not normalized or normalized in texts:
                raise ValueError("blank or duplicate prompt text")
            texts.add(normalized)
            if families.setdefault(prompt.family_id, prompt.split) != prompt.split:
                raise ValueError(f"prompt family leaks across splits: {prompt.family_id}")
        if set(families.values()) != {"development", "held_out"}:
            raise ValueError("dataset requires development and held-out families")
        return self

    def splits(self) -> dict[str, list[str]]:
        return {
            split: sorted(p.prompt_id for p in self.prompts if p.split == split)
            for split in ("development", "held_out")
        }


def load_dataset(path: Path) -> Dataset:
    return Dataset.model_validate_json(path.read_bytes())
