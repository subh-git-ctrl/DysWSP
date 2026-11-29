# CPU experiment budget

Start with 150 unique prompts and keep the complete experiment between 100 and 200. A first split is 100 development prompts and 50 held-out evaluation prompts. Include capability controls in both splits and keep variants of a prompt in the same split.

| Knob | Initial setting |
| --- | --- |
| Maximum input and output | 128 input tokens including the chat template, 24 generated tokens. Format examples to fit and preserve all evidence. |
| Inference batch and threads | One prompt at a time, 4 intra-op threads and 1 inter-op thread. Eight threads raised aggregate throughput by about 4% in one pass. |
| Layers examined | Begin with 0, 15 and 29. Carry one site forward to the SAE smoke run. |
| Activation samples | Cap at 8,192 development-token vectors per inspected site. Store only selected vectors in FP32 and exclude padding. |
| SAE dimensions | Input width 576, latent width 1,024, one SAE at a time. The 1,536-wide MLP intermediate is a separate potential probe site. |
| SAE training | Batch 128 activation vectors, up to 5 passes or 320 optimizer steps. Check reconstruction on a development validation split. |
| Candidate components | At most 12 screened candidates across the three layers. |
| Bounded search | At most 3 rounds over 12 candidates and 8 development prompts per round, up to 288 scored forwards. Prefer forward-only scoring here. |
| Generation evaluation | 150 baseline generations plus at most 2 finalists on the same 50 held-out prompts, up to 250 generations total. |

Measured on the 12-prompt smoke test, 4 threads generated 194 tokens in 10.16 seconds total, or 19.10 tokens/s including prefill. The longest prompt was 52 tokens. The highest process RSS across inference and the intervention smoke test was about 1.21 GiB. Memory and swap are global properties as well, so keep one model process resident and check WSL memory between stages. Use a working target under 3 GiB process RSS and pause expansion if available WSL memory falls below 2 GiB or swap usage rises. At the stated cap, 8,192 FP32 vectors of width 576 use 18 MiB per site, or 54 MiB across three sites before bookkeeping.

Projected at the measured rate, 100–200 prompts at the full 24-token cap take roughly 2–4 minutes, and 250 generations take about 5.2 minutes at the smoke test input lengths. Reserve about 10 minutes for generation to allow for longer inputs and evaluation overhead. Prefill, activation collection, search and SAE training at these budgets were not timed. Give each forward-scoring and training stage a 15-minute wall-clock cap, time its first small tranche, and reduce the number of candidates or steps if the extrapolation exceeds the cap. Keep the larger 12–18-hour project window for integration, debugging, and reruns.
