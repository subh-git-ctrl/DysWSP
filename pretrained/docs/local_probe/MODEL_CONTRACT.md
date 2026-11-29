# SmolLM2 adapter contract

Use `HuggingFaceTB/SmolLM2-135M-Instruct` at revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` with Transformers 4.57.6. Resolve the cached snapshot, then load the tokenizer and `AutoModelForCausalLM` with `local_files_only=True`. Load safetensors on CPU as FP32 and call `.eval()`. Preserve the tokenizer's official chat template. For single-prompt generation, pass the input IDs and attention mask from `apply_chat_template(..., tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")` and decode only the generated suffix.

Module paths below are relative to the Transformers `LlamaForCausalLM` instance. Layer indices are zero-based, from 0 to 29.

| Use | Path or API | Shape and semantics |
| --- | --- | --- |
| Embedding and output head | `model.embed_tokens`, `lm_head` | Tied weights, vocabulary 49,152 |
| Decoder residual output | `model.layers.{i}` | Tensor `[batch, sequence, 576]`, after both residual additions |
| Attention branch output | `model.layers.{i}.self_attn` | Tuple element 0 is the projected residual contribution `[batch, sequence, 576]` |
| Attention projections | `model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj}` | 9 query heads, 3 KV heads, 64 dimensions per head |
| MLP branch output | `model.layers.{i}.mlp` | Tensor `[batch, sequence, 576]` before residual addition |
| MLP projections | `model.layers.{i}.mlp.{gate_proj,up_proj,down_proj}` | Intermediate width 1,536. The input to `down_proj` is the gated intermediate activation. |
| Final normalization | `model.norm` | Final normalized residual stream |
| Hidden-state API | `model(**inputs, use_cache=False, output_hidden_states=True).hidden_states` | Index 0 is the embedding, index 15 is the input to layer 15, index 30 is the final normalized state. Hook the block itself for its exact output before final normalization. |
| Named parameters | `dict(model.named_parameters())` | Projection names end in `.weight`. Linear weights use `[out_features, in_features]`. |

Use a full forward with `use_cache=False` for token-position probes. Index aligned positions on sequence axis 1 of the exact templated token IDs. During cached decoding the hook's sequence axis can contain only the current token. Treat the hook's token index as local to that forward. Clone replacement outputs and preserve the attention tuple when perturbing its first element. Remove every hook in `finally`. For temporary dense weight edits, clone the original, restore it in-place with `copy_` in `finally`, and verify both tensor equality and baseline logits. Run inference in `torch.inference_mode()` and collect selected positions before aggregating across prompts.

## Executed smoke test

The official template produced 42 input tokens. Activations at positions −2 and −1 were finite, with shape `[1, 2, 576]` at hidden-state indices 0, 15 and 30 and at the attention and MLP outputs of layers 0, 15 and 29. Last-token MLP zeroing at layer 15 changed logits by a maximum absolute 3.0924. Earlier-token logits were bitwise identical. Zeroing `model.layers.15.mlp.down_proj.weight` (shape `[576, 1536]`) changed logits by a maximum absolute 15.8734. Hook removal and exact weight restoration each reproduced the baseline logits bitwise. Peak process RSS was 1,238.05 MiB.

See [reproduction commands](LOCAL_ENVIRONMENT.md).
