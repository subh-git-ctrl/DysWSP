# Local SmolLM2 benchmark

The official pretrained `HuggingFaceTB/SmolLM2-135M-Instruct` snapshot at `12fd25f77366fa6b3b4b768ec3050bf629380bac` downloaded successfully. Both benchmark processes loaded the tokenizer and weights from the cached snapshot with `local_files_only=True` and `HF_HUB_OFFLINE=1`. [Checkpoint configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json)

| Model property | Value |
| --- | --- |
| Architecture | LlamaForCausalLM |
| Unique parameter count | 134,515,008 |
| Decoder layers | 30 |
| Hidden and intermediate dimensions | 576 and 1,536 |
| Attention and KV heads | 9 and 3 |
| Vocabulary | 49,152 |
| Cached snapshot file bytes | 272,437,573 bytes (259.82 MiB), counting targets once |
| Checkpoint weights | BF16 safetensors (256.60 MiB) |
| CPU runtime dtype | FP32 |

Each fresh process used one warm-up generation, batch size 1, the official chat template, greedy decoding, and at most 24 new tokens. Timings cover the generation call from prefill to final token, excluding input tokenization and output decoding. Throughput divides generated token count including EOS by generation wall time. Load includes tokenizer and model initialization after top-level imports. Process RSS is a cumulative high-water mark. The runs used one pass per setting in 4-then-8 order, so load timings can reflect filesystem cache and initialization effects.

| Threads | Load (s) | 12 prompts (s) | Median prompt (s) | Tokens/s | Load and run peak RSS (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8.30 | 10.16 | 0.73 | 19.10 | 1,234.95 |
| 8 | 5.29 | 9.77 | 0.77 | 19.85 | 1,236.42 |

Generated text and token counts matched in both runs. There were no execution failures or blank responses. Five outputs reached the token limit, some mid-sentence. The model sometimes repeated the question context, invented details, or missed a contradiction. This small sample checks local feasibility and does not establish benchmark performance.

| Category | Prompt | Generated response | Input / new tokens | 4 threads (s / tok/s) | 8 threads (s / tok/s) |
| --- | --- | --- | ---: | ---: | ---: |
| passage | The museum closes at 5 p.m. on Mondays. When does it close on Mondays? | The museum closes at 5 p.m. on Mondays. | 52 / 15 | 0.812 / 18.5 | 0.803 / 18.7 |
| passage | Ada packed three pears and one apple. How many pears did Ada pack? | Ada packed three pears and one apple.<br><br>To find the number of pears, we need to subtract the number | 46 / 24 | 1.133 / 21.2 | 1.151 / 20.9 |
| fiction | In a fictional world, Neral grows silver leaves. What color are its leaves? | In a fictional world, Neral grows silver leaves. | 47 / 12 | 0.595 / 20.2 | 0.665 / 18.0 |
| fiction | Vesk has four moons and Fenn has two. Which fictional planet has two moons? | Based on the information provided, it is not possible for a fictional planet to have two moons. The information only mentions that | 49 / 24 | 1.390 / 17.3 | 1.244 / 19.3 |
| unknown | Neral grows silver leaves. What color are its roots? Answer unknown if unstated. | Neral's roots are typically green, but they can also be a deep, dark green color, especially in the early | 48 / 24 | 1.160 / 20.7 | 1.156 / 20.8 |
| unknown | A parcel arrived Tuesday. Who sent it? Answer unknown if unstated. | The answer to this question is: "A parcel arrived Tuesday." | 45 / 14 | 0.588 / 23.8 | 0.728 / 19.2 |
| paraphrase | Say this another way in one sentence: The door was shut before noon. | The door was shut before noon. | 45 / 8 | 0.548 / 14.6 | 0.408 / 19.6 |
| paraphrase | Rewrite using simpler words: The child was reluctant to enter. | The child was afraid to go into the store. | 44 / 11 | 0.652 / 16.9 | 0.576 / 19.1 |
| contradiction | Do these statements contradict each other? The box is empty. The same box contains a coin. | The statements do not contradict each other. The statement "The box is empty" is true, as the box is indeed | 49 / 24 | 1.203 / 20.0 | 1.161 / 20.7 |
| contradiction | Do these statements contradict each other? The cup is blue. The cup is small. | The statements do not contradict each other. The first statement, "The cup is blue," is true, as the cup | 47 / 24 | 1.306 / 18.4 | 1.098 / 21.9 |
| control | What is 7 plus 5? Give a short answer. | 7 plus 5 is 12. | 43 / 10 | 0.564 / 17.7 | 0.547 / 18.3 |
| control | Give the plural form of mouse in one word. | Mouse. | 40 / 4 | 0.206 / 19.4 | 0.234 / 17.1 |

See [reproduction commands](LOCAL_ENVIRONMENT.md). Raw JSON records were written outside the repository.
