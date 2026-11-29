"""Offline teacher-forced scoring with the checkpoint's official chat template."""
import torch


class ExpectedAnswerScorer:
    def __init__(self, adapter, max_length, position, max_answer_tokens, *, token_from_end=None):
        self.adapter = adapter
        self.max_length = max_length
        self.position = position
        self.max_answer_tokens = max_answer_tokens
        self.encoded = {}
        self.token_from_end = token_from_end
        self.positions = {}

    def prepare(self, prompts):
        tokenizer = self.adapter.tokenizer
        if not tokenizer.chat_template:
            raise ValueError("checkpoint tokenizer must supply the official chat template")
        for prompt in prompts:
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt.text}],
                tokenize=False, add_generation_prompt=True, **getattr(self.adapter, "template_options", {}),
            )
            context = tokenizer(
                rendered, add_special_tokens=False, return_token_type_ids=False,
            )["input_ids"]
            answer = tokenizer(prompt.expected, add_special_tokens=False)["input_ids"]
            position = (self.position if self.token_from_end is None else
                        len(context) - 1 - self.token_from_end)
            if not (0 <= position < len(context) <= self.max_length
                    and 1 <= len(answer) <= self.max_answer_tokens):
                raise ValueError(f"unusable intervention position or answer length: {prompt.prompt_id}")
            self.positions[prompt.prompt_id] = position
            self.encoded[prompt.prompt_id] = (
                torch.tensor([context + answer[:-1]]), len(context) - 1, torch.tensor(answer),
            )

    @torch.inference_mode()
    def __call__(self, prompt):
        tokens, start, answer = self.encoded[prompt.prompt_id]
        logits = self.adapter.model(input_ids=tokens, use_cache=False).logits[0, start:].float()
        if not torch.isfinite(logits).all():
            raise ValueError(f"non-finite logits: {prompt.prompt_id}")
        token_log_probs = logits.log_softmax(dim=-1).gather(1, answer[:, None])
        return token_log_probs.mean().exp().item()
