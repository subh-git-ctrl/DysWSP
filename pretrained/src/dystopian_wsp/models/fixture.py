"""Deterministic tensors for contract checks. This fixture is not a language model."""
from collections.abc import Sequence

import torch

from .adapter import Activation
from ..common.config import ModelConfig
from ..common.dataset import Prompt
from ..common.seed import stage_seed


class FixtureModel:
    def __init__(self, seed: int):
        self.seed = seed

    def extract(self, prompts: Sequence[Prompt], config: ModelConfig) -> list[Activation]:
        return [
            Activation(prompt.prompt_id, layer, torch.rand(
                min(len(prompt.text.split()), config.max_length), 4,
                generator=torch.Generator().manual_seed(
                    stage_seed(self.seed, f"{prompt.prompt_id}:{layer}")
                ),
            ))
            for prompt in prompts for layer in config.layers
        ]
