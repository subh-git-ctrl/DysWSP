"""Word-level tokenizer and a small GPT-style transformer with explicit hook points.

The model is deliberately written out by hand (no external modelling library) so that
every quantity named in the proposal is directly addressable:

    resid_post.{l}      residual stream after block l (l = 1..N_L)  -> h^(l,t), z^(l,t)
    head_out.{l}.{h}    output of attention head h in block l, written into the residual
                        (= z_head @ W_O^(l,h))                       -> a_c for heads
    mlp_hidden.{l}      MLP hidden activations (after GELU)
    mlp_out.{l}         MLP output written into the residual (= hidden @ W_down^(l))

A hook is any callable f(tensor) -> tensor; it can read (cache), replace (interchange)
or add to (latent edit) the activation. Weights are plain tensors, so a weight edit
W' = W + dW is literally an addition to one parameter.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Tokenizer:
    def __init__(self, vocab: List[str]):
        self.itos = list(vocab)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad, self.eos = self.stoi["<pad>"], self.stoi["<eos>"]

    @classmethod
    def build(cls, texts: List[str]) -> "Tokenizer":
        words = sorted({w for t in texts for w in t.split()})
        return cls(["<pad>", "<eos>", "<unk>"] + words)

    def encode(self, s: str) -> List[int]:
        unk = self.stoi["<unk>"]
        return [self.stoi.get(w, unk) for w in s.split()]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == self.eos:
                break
            if i != self.pad:
                out.append(self.itos[i])
        return " ".join(out)

    def known(self, s: str) -> bool:
        return all(w in self.stoi for w in s.split())

    def __len__(self):
        return len(self.itos)


@dataclass
class GPTConfig:
    vocab: int = 300
    ctx: int = 64
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    d_mlp: int = 512


class Block(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c = c
        dh = c.d_model // c.n_head
        self.ln1 = nn.LayerNorm(c.d_model)
        self.W_QKV = nn.Linear(c.d_model, 3 * c.d_model)
        self.W_O = nn.Parameter(torch.randn(c.n_head, dh, c.d_model) / math.sqrt(c.d_model))
        self.b_O = nn.Parameter(torch.zeros(c.d_model))
        self.ln2 = nn.LayerNorm(c.d_model)
        self.W_in = nn.Linear(c.d_model, c.d_mlp)
        self.W_down = nn.Parameter(torch.randn(c.d_mlp, c.d_model) / math.sqrt(c.d_mlp))
        self.b_down = nn.Parameter(torch.zeros(c.d_model))

    def forward(self, x, l: int, hooks: Dict[str, Callable]):
        B, T, D = x.shape
        H, dh = self.c.n_head, D // self.c.n_head
        q, k, v = self.W_QKV(self.ln1(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, H, dh).transpose(1, 2) for t in (q, k, v))
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)          # B,H,T,dh
        heads = torch.einsum("bhtd,hdm->bhtm", z, self.W_O)                  # B,H,T,D
        if any(f"head_out.{l}.{h}" in hooks for h in range(H)):
            heads = torch.stack([hooks.get(f"head_out.{l}.{h}", _id)(heads[:, h]) for h in range(H)], 1)
        x = x + heads.sum(1) + self.b_O
        hid = F.gelu(self.W_in(self.ln2(x)))
        hid = hooks.get(f"mlp_hidden.{l}", _id)(hid)
        mo = hid @ self.W_down + self.b_down
        mo = hooks.get(f"mlp_out.{l}", _id)(mo)
        x = x + mo
        return hooks.get(f"resid_post.{l}", _id)(x)


def _id(t):
    return t


class TinyGPT(nn.Module):
    def __init__(self, c: GPTConfig):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.d_model)
        self.pos = nn.Embedding(c.ctx, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.unembed = nn.Linear(c.d_model, c.vocab, bias=False)

    def forward(self, ids: torch.Tensor, hooks: Optional[Dict[str, Callable]] = None):
        hooks = hooks or {}
        T = ids.shape[1]
        x = self.tok(ids) + self.pos(torch.arange(T, device=ids.device))
        x = hooks.get("resid_post.0", _id)(x)
        for i, b in enumerate(self.blocks):
            x = b(x, i + 1, hooks)
        return self.unembed(self.ln_f(x))

    def components(self) -> List[str]:
        """Component identities c for localization: every head and every MLP."""
        out = []
        for l in range(1, self.c.n_layer + 1):
            out += [f"head_out.{l}.{h}" for h in range(self.c.n_head)] + [f"mlp_out.{l}"]
        return out

    def save(self, path: str, tok: Tokenizer, extra: Optional[dict] = None):
        torch.save({"state": self.state_dict(), "cfg": asdict(self.c), "vocab": tok.itos,
                    "extra": extra or {}}, path)

    @classmethod
    def load(cls, path: str):
        d = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(GPTConfig(**d["cfg"]))
        m.load_state_dict(d["state"])
        m.eval()
        return m, Tokenizer(d["vocab"]), d.get("extra", {})
