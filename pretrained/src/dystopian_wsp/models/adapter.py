"""CPU model adapter. Layer indexes are zero-based transformer block indexes."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import torch

from ..common.config import ModelConfig
from ..common.dataset import Prompt


DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


@dataclass(frozen=True)
class Activation:
    prompt_id: str
    layer: int
    values: torch.Tensor  # [non-padding tokens, hidden size]


class ModelAdapter(Protocol):
    def extract(self, prompts: Sequence[Prompt], config: ModelConfig) -> list[Activation]:
        """Return activations keyed by prompt ID and block index."""
        ...


class LocalCausalLM:
    def __init__(self, checkpoint: Path, *, dtype=torch.float32, template_options=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if dtype not in {torch.float32, torch.float16, torch.bfloat16}:
            raise ValueError("expected editable floating-point precision")
        self.template_options = dict(template_options or {})
        if not checkpoint.is_dir():
            raise ValueError("checkpoint must be a local directory")
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if self.tokenizer.pad_token is None:
            raise ValueError("tokenizer needs a padding token or EOS token")
        self.model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, low_cpu_mem_usage=True, dtype=dtype,
        ).cpu().eval()

    @torch.inference_mode()
    def extract(self, prompts: Sequence[Prompt], config: ModelConfig) -> list[Activation]:
        decoder = self.model.base_model
        layers = getattr(decoder, "layers", None)
        if layers is None or max(config.layers) >= len(layers):
            raise ValueError("checkpoint must expose the selected decoder blocks via base_model.layers")
        results = []
        for offset in range(0, len(prompts), config.batch_size):
            batch = prompts[offset:offset + config.batch_size]
            inputs = self.tokenizer(
                [prompt.text for prompt in batch], padding=True, truncation=True,
                max_length=config.max_length, return_tensors="pt", return_token_type_ids=False,
            )
            selected = {}
            handles = []

            def capture(layer):
                def hook(_module, _inputs, output):
                    selected[layer] = output[0] if isinstance(output, tuple) else output
                return hook

            try:
                for layer in config.layers:
                    handles.append(layers[layer].register_forward_hook(capture(layer)))
                decoder(**inputs, use_cache=False)
            finally:
                for handle in handles:
                    handle.remove()
            for row, prompt in enumerate(batch):
                for layer in config.layers:
                    mask = inputs["attention_mask"][row].bool()
                    results.append(Activation(prompt.prompt_id, layer, selected[layer][row, mask].clone()))
        return results
