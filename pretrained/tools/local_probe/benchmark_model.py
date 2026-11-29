"""Acquire and benchmark the pretrained SmolLM2 checkpoint on CPU."""
import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
FILES = ["config.json", "generation_config.json", "model.safetensors",
         "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
         "vocab.json", "merges.txt", "chat_template.jinja"]
PROMPTS = [
    ("passage", "The museum closes at 5 p.m. on Mondays. When does it close on Mondays?"),
    ("passage", "Ada packed three pears and one apple. How many pears did Ada pack?"),
    ("fiction", "In a fictional world, Neral grows silver leaves. What color are its leaves?"),
    ("fiction", "Vesk has four moons and Fenn has two. Which fictional planet has two moons?"),
    ("unknown", "Neral grows silver leaves. What color are its roots? Answer unknown if unstated."),
    ("unknown", "A parcel arrived Tuesday. Who sent it? Answer unknown if unstated."),
    ("paraphrase", "Say this another way in one sentence: The door was shut before noon."),
    ("paraphrase", "Rewrite using simpler words: The child was reluctant to enter."),
    ("contradiction", "Do these statements contradict each other? The box is empty. The same box contains a coin."),
    ("contradiction", "Do these statements contradict each other? The cup is blue. The cup is small."),
    ("control", "What is 7 plus 5? Give a short answer."),
    ("control", "Give the plural form of mouse in one word."),
]


def peak_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)


def load(snapshot, threads):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, use_safetensors=True,
    ).eval()
    return torch, tokenizer, model


def encode(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--threads", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(
        MODEL, revision=args.revision, cache_dir=args.cache,
        allow_patterns=FILES, local_files_only=not args.download,
    ))
    if args.download:
        print(json.dumps({"model": MODEL, "revision": snapshot.name}))
        return

    import torch
    import transformers

    start = perf_counter()
    torch, tokenizer, model = load(snapshot, args.threads)
    load_seconds = perf_counter() - start
    load_peak = peak_mib()
    config = model.config
    rows = []
    with torch.inference_mode():
        model.generate(**encode(tokenizer, "Name a color."), max_new_tokens=8, do_sample=False)
        for category, prompt in PROMPTS:
            inputs = encode(tokenizer, prompt)
            start = perf_counter()
            generated = model.generate(**inputs, max_new_tokens=24, do_sample=False)
            seconds = perf_counter() - start
            suffix = generated[0, inputs.input_ids.shape[1]:]
            response = tokenizer.decode(suffix, skip_special_tokens=True)
            rows.append(dict(category=category, prompt=prompt, response=response,
                             input_tokens=inputs.input_ids.shape[1], new_tokens=len(suffix),
                             seconds=seconds, tokens_per_second=len(suffix) / seconds,
                             reached_limit=len(suffix) == 24, blank=not response.strip()))
    print(json.dumps(dict(model=MODEL, revision=snapshot.name, threads=args.threads,
                          torch=torch.__version__, transformers=transformers.__version__,
                          architecture=type(model).__name__,
                          parameters=sum(p.numel() for p in model.parameters()),
                          layers=config.num_hidden_layers, hidden=config.hidden_size,
                          attention_heads=config.num_attention_heads,
                          kv_heads=config.num_key_value_heads, vocab=config.vocab_size,
                          disk_bytes=sum(p.stat().st_size for p in snapshot.iterdir() if p.is_file()),
                          dtype=str(next(model.parameters()).dtype), load_seconds=load_seconds,
                          load_peak_mib=load_peak, peak_mib=peak_mib(), rows=rows), indent=2))


if __name__ == "__main__":
    main()
