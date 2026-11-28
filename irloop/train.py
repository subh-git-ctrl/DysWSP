"""Train the testbed model M_W on the fictional-world corpus (CPU, a few minutes)."""
from __future__ import annotations

import random
import time
from dataclasses import asdict
from typing import Dict, List

import torch

from .model import GPTConfig, Tokenizer, TinyGPT
from .world import CorpusConfig, heldout_text, make_corpus, make_world


def batches(seqs: List[List[int]], bs: int, pad: int, rng: random.Random):
    idx = list(range(len(seqs)))
    while True:
        rng.shuffle(idx)
        for i in range(0, len(idx) - bs + 1, bs):
            chunk = [seqs[j] for j in idx[i:i + bs]]
            L = max(len(s) for s in chunk)
            x = torch.full((bs, L), pad, dtype=torch.long)
            for r, s in enumerate(chunk):
                x[r, :len(s)] = torch.tensor(s)
            yield x


def train_testbed(out_path: str, world_seed: int = 0, train_seed: int = 0, steps: int = 3000,
                  bs: int = 64, lr: float = 2e-3, gpt: GPTConfig = GPTConfig(),
                  corpus_cfg: CorpusConfig = CorpusConfig(), log_every: int = 250,
                  n_threads: int = 0) -> Dict:
    if n_threads:
        torch.set_num_threads(n_threads)
    torch.manual_seed(train_seed)
    rng = random.Random(train_seed)
    world = make_world(seed=world_seed)
    corpus = make_corpus(world, corpus_cfg, seed=world_seed)
    tok = Tokenizer.build(corpus + heldout_text(world) + [f"q : {u}" for u in world.unknown])
    seqs = [tok.encode(t) + [tok.eos] for t in corpus]
    gpt = GPTConfig(**{**asdict(gpt), "vocab": len(tok)})
    assert max(len(s) for s in seqs) <= gpt.ctx, "context too short for corpus"
    model = TinyGPT(gpt)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.08)
    it = batches(seqs, bs, tok.pad, rng)
    log, t0 = [], time.time()
    model.train()
    for step in range(1, steps + 1):
        x = next(it)
        logits = model(x[:, :-1])
        tgt = x[:, 1:].clone()
        tgt[tgt == tok.pad] = -100
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                                 ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % log_every == 0 or step == 1:
            log.append({"step": step, "loss": round(loss.item(), 4), "sec": round(time.time() - t0, 1)})
            print(f"  step {step:5d}  loss {loss.item():.4f}  ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    meta = {"world_seed": world_seed, "train_seed": train_seed, "steps": steps, "batch": bs, "lr": lr,
            "n_params": n_params, "corpus_size": len(corpus), "vocab": len(tok),
            "train_seconds": round(time.time() - t0, 1), "loss_log": log,
            "corpus_cfg": asdict(corpus_cfg), "gpt": asdict(gpt)}
    model.save(out_path, tok, meta)
    return meta
