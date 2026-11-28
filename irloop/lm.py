"""Thin inference wrapper: generation, teacher-forced log-probs, activation caching, and
the intervention helpers used by every later stage (latent edits, interchange patches).

Decoding re-runs the full sequence at every step (no KV cache). At testbed scale this is
cheap, and it guarantees that a hook applied "at all positions >= t" is applied to the
generated tokens too (a persistent edit, as in the proposal).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from .model import TinyGPT, Tokenizer

Hooks = Dict[str, Callable]


def add_from(delta: torch.Tensor, t: int) -> Callable:
    """Latent edit h^(l,t') <- h^(l,t') + delta for every position t' >= t."""
    def f(x):
        x = x.clone()
        x[:, t:, :] = x[:, t:, :] + delta
        return x
    return f


def set_positions(values: Dict[int, torch.Tensor]) -> Callable:
    """Interchange patch do(a_c = value) at the listed token positions."""
    def f(x):
        x = x.clone()
        for p, v in values.items():
            if p < x.shape[1]:
                x[:, p, :] = v
        return x
    return f


class LM:
    def __init__(self, model: TinyGPT, tok: Tokenizer):
        self.model, self.tok = model, tok
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------ basics
    def ids(self, s: str) -> torch.Tensor:
        return torch.tensor([self.tok.encode(s)], dtype=torch.long)

    def answer_pos(self, prompt: str) -> int:
        """Token site t: the final prompt token (':' after 'a'), where the answer is planned."""
        return len(self.tok.encode(prompt)) - 1

    @torch.no_grad()
    def generate(self, prompt: str, n: int = 1, temperature: float = 0.0, seed: int = 0,
                 hooks: Optional[Hooks] = None, max_new: int = 24) -> List[str]:
        ids = self.ids(prompt).repeat(n, 1)
        g = torch.Generator().manual_seed(seed)
        done = torch.zeros(n, dtype=torch.bool)
        out = torch.full((n, 0), self.tok.pad, dtype=torch.long)
        for _ in range(max_new):
            if ids.shape[1] >= self.model.c.ctx:
                break
            logits = self.model(ids, hooks)[:, -1, :]
            logits[:, self.tok.pad] = -1e9
            if temperature <= 0:
                nxt = logits.argmax(-1)
            else:
                nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=g)[:, 0]
            nxt = torch.where(done, torch.full_like(nxt, self.tok.pad), nxt)
            ids = torch.cat([ids, nxt[:, None]], 1)
            out = torch.cat([out, nxt[:, None]], 1)
            done |= nxt == self.tok.eos
            if done.all():
                break
        return [self.tok.decode(r) for r in out]

    def cont_logprob(self, prompt: str, conts: Sequence[str], hooks: Optional[Hooks] = None,
                     grad: bool = False) -> torch.Tensor:
        """Mean per-token log p(continuation | prompt) for each continuation (teacher forced)."""
        p = self.tok.encode(prompt)
        seqs = [p + self.tok.encode(c) for c in conts]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.tok.pad, dtype=torch.long)
        mask = torch.zeros(len(seqs), L)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, len(p):len(s)] = 1
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            lp = torch.log_softmax(self.model(ids, hooks)[:, :-1], -1)
            tgt = lp.gather(2, ids[:, 1:, None])[..., 0]
            m = mask[:, 1:]
            return (tgt * m).sum(1) / m.sum(1)

    @torch.no_grad()
    def cache(self, prompt: str, names: Sequence[str], hooks: Optional[Hooks] = None) -> Dict[str, torch.Tensor]:
        store: Dict[str, torch.Tensor] = {}
        hk = dict(hooks or {})
        for n in names:
            prev = hk.get(n)

            def grab(x, n=n, prev=prev):
                x = prev(x) if prev else x
                store[n] = x[0].clone()
                return x
            hk[n] = grab
        self.model(self.ids(prompt), hk)
        return store

    @torch.no_grad()
    def states(self, prompts: Sequence[str], layer: int, pos: Optional[int] = None) -> np.ndarray:
        """h^(l,t) for each prompt (t = answer position unless given)."""
        out = []
        for pr in prompts:
            t = self.answer_pos(pr) if pos is None else pos
            out.append(self.cache(pr, [f"resid_post.{layer}"])[f"resid_post.{layer}"][t].numpy())
        return np.stack(out)

    @torch.no_grad()
    def nll(self, texts: Sequence[str]) -> float:
        """Mean per-token NLL of whole texts (general-capability metric)."""
        tot, n = 0.0, 0
        for t in texts:
            ids = self.ids(t)
            lp = torch.log_softmax(self.model(ids)[:, :-1], -1).gather(2, ids[:, 1:, None])
            tot += -lp.sum().item(); n += ids.shape[1] - 1
        return tot / max(n, 1)
