"""Deterministic tiny checkpoint and causal score for synthetic integration only."""
import torch

from ..common.seed import seed_all


def make_checkpoint(path, seed):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    if path.exists():
        return path
    seed_all(seed)
    words = ["[UNK]", "[PAD]", "user", "assistant", "AMBER", "INDIGO", "JADE", "SILVER",
             "UNKNOWN", "CONFLICT", "12", "mice", "cold", "3", "5"]
    tokenizer = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}"
        "{{ 'assistant' if add_generation_prompt else '' }}"
    )
    tokenizer.save_pretrained(path)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(words), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, bos_token_id=None, eos_token_id=None,
        pad_token_id=1,
    ))
    with torch.no_grad():
        model.model.layers[0].mlp.gate_proj.weight.fill_(0.25)
        model.model.layers[0].mlp.up_proj.weight.fill_(0.25)
        model.model.layers[0].mlp.down_proj.weight.fill_(0.01)
    model.save_pretrained(path)
    return path


class ScriptedCausalScore:
    """Force a known edit direction while exercising real hooks and parameter edits."""
    def __init__(self, adapter):
        self.site = adapter.model.model.layers[0].mlp

    def prepare(self, prompts):
        self.target = prompts[0].prompt_id
        self.positions = {prompt.prompt_id: 0 for prompt in prompts}

    @torch.inference_mode()
    def __call__(self, prompt):
        target = prompt.prompt_id == self.target
        value = 1.0 if target else -1.0
        activation = self.site(torch.full((1, 1, 16), value))
        return 0.5 - 0.01 * activation.mean().item() if target else 0.7
