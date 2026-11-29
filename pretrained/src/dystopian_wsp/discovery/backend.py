"""Chat-formatted CPU inference through the Phase 0 extraction adapter."""
from dataclasses import asdict, dataclass

import torch

from ..models.adapter import Activation, LocalCausalLM
from ..models.fixture import FixtureModel


@dataclass(frozen=True)
class Generation:
    response: str
    generated_tokens: int
    truncated: bool = False
    input_truncated: bool = False


class ChatTokenizer:
    """The chat template already inserts the model's special tokens."""
    def __init__(self, tokenizer, *, template_options=None):
        self.tokenizer = tokenizer
        self.template_options = dict(template_options or {})

    def __call__(self, *args, **kwargs):
        kwargs.setdefault("return_token_type_ids", False)
        return self.tokenizer(*args, **kwargs, add_special_tokens=False)

    def render(self, text):
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, **self.template_options,
        )


class DiscoveryLM(LocalCausalLM):
    def __init__(self, checkpoint=None, *, adapter=None, dtype=torch.float32, template_options=None):
        if adapter is None:
            super().__init__(checkpoint, dtype=dtype, template_options=template_options)
        else:
            self.model, self.tokenizer = adapter.model, adapter.tokenizer
            self.template_options = dict(template_options or getattr(adapter, "template_options", {}))
        self.raw_tokenizer = self.tokenizer
        self.tokenizer = ChatTokenizer(self.raw_tokenizer, template_options=self.template_options)

    def extract(self, prompts, config):
        rendered = [p.model_copy(update={"text": self.tokenizer.render(p.text)}) for p in prompts]
        return super().extract(rendered, config)

    @torch.inference_mode()
    def generate(self, prompt, config, token_limit):
        inputs = self.tokenizer(self.tokenizer.render(prompt.text), return_tensors="pt")
        length = inputs["input_ids"].shape[1]
        if length > config.max_length:
            return Generation("", 0, input_truncated=True)
        output = self.model.generate(
            **inputs, max_new_tokens=token_limit, do_sample=False, num_beams=1,
            pad_token_id=self.raw_tokenizer.pad_token_id, use_cache=True,
            return_dict_in_generate=False,
        )[0, length:]
        eos = self.model.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
        truncated = len(output) == token_limit and int(output[-1]) not in eos_ids
        return Generation(self.raw_tokenizer.decode(output, skip_special_tokens=True), len(output), truncated)


class DiscoveryFixture(FixtureModel):
    """Scripted responses and tiny representations for integration tests only."""
    def generate(self, prompt, config, token_limit):
        response = prompt.expected
        if prompt.prompt_id.endswith(("-source", "-paraphrase", "-reworded")):
            response = "UNKNOWN" if prompt.expected != "UNKNOWN" else "AMBER"
        return Generation(response, 1)

    def extract(self, prompts, config):
        by_id = {p.prompt_id: p for p in prompts}
        results = []
        for activation in super().extract(prompts, config):
            prompt = by_id[activation.prompt_id]
            values = activation.values * 0.02
            if prompt.prompt_id.endswith(("-source", "-paraphrase", "-reworded")):
                values[:, 0] += 1
            else:
                values[:, 1] += 1
            results.append(Activation(prompt.prompt_id, activation.layer, values))
        return results


def response_record(prompt, generation, scorer):
    row = scorer(prompt, generation.response)
    if generation.input_truncated or generation.truncated:
        reason = "input_over_limit" if generation.input_truncated else "generation_truncated"
        if "protocol" in row:
            row.update(status=reason, format_compliant=False, answer="")
        row.update(passed=None, category=reason, rationale=f"{reason}; excluded from behavioral scoring.")
    return {**row, **asdict(generation)}
