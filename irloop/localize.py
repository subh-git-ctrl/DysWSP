"""Person 4 - the causal bridge: two-stage localization from candidate features F to
candidate causal components C (attention heads and MLPs).

Stage A (screen, correlational):
    I_sens(c) = (a_c(x) - a_c(x*))^T grad_{a_c} G~(M_W(x*))       G~ = log-prob margin (R+ vs R-)
    A_feat(c, F) = sum_m || Pi(W_c) d_m ||^2                       SAE decoder alignment
    S_A = TopK(I_sens) U TopK'(A_feat), plus a below-cutoff recall audit on exact G.
Stage B (proof, interventional; on-manifold interchange, never zero-ablation):
    IE_restore(c) = G(M_W(x* | do(a_c = a_c(x)))) - G(M_W(x*))
    IE_corrupt(c) = G(M_W(x)) - G(M_W(x | do(a_c = a_c(x*))))
    C = {c in S_A : IE_restore(c) >= tau and IE_restore(c) > Control_{1-alpha}}
B2 (Hydra shield): path patching that freezes downstream components at their x* values,
so self-repair by later components cannot mask (or create) an effect.

Token alignment (three tiers): t_anch = entity token of the core question, t_end = final
prompt token; patches are applied at {t_anch, t_end}; a length-drift gate drops pairs
whose prompts differ by more than a factor 4 in length.
"""
from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .claims import judge
from .discovery import continuations
from .lm import LM, set_positions
from .world import World

Pair = Tuple[str, str, str, str]          # (entity, attribute, x, x*)


def t_anch(lm: LM, prompt: str, e: str) -> int:
    ws = prompt.split()
    return max(i for i, w in enumerate(ws) if w == e)


ALIGN_MODE = "window"     # "points" = {t_anch, t_end};  "window" = shared core-question window


def aligned(lm: LM, p: Pair, mode: str = None):
    """Token alignment. Tier 1: the anchor (entity) token. Tier 2: the window from the start
    of the core question to the final prompt token, aligned from the end (the core
    question is the shared suffix of x and x*). Tier 3: the length-drift gate (length_gate)."""
    e, a, x, xs = p
    mode = mode or ALIGN_MODE
    if mode == "points":
        return [(t_anch(lm, x, e), t_anch(lm, xs, e)), (lm.answer_pos(x), lm.answer_pos(xs))]
    tx, ts = lm.tok.encode(x), lm.tok.encode(xs)
    k = 0
    while k < min(len(tx), len(ts)) - 1 and tx[-1 - k] == ts[-1 - k]:
        k += 1
    k = max(k, len(tx) - t_anch(lm, x, e))          # at least from the anchor token on
    return [(len(tx) - 1 - j, len(ts) - 1 - j) for j in range(min(k, len(tx) - 2, len(ts) - 2))]


def length_gate(lm: LM, p: Pair, max_ratio: float = 4.0) -> bool:
    lx, ls = len(p[2].split()), len(p[3].split())
    return max(lx, ls) / min(lx, ls) <= max_ratio


def g_eff(w: World, e: str, a: str, outs: Sequence[str], prompt: str) -> float:
    """Mean G with undefined outputs (refusal / incoherent) scored 0 for effect sizes."""
    vals = []
    for y in outs:
        j = judge(w, e, a, y, prompt)
        vals.append(j.G if j.G is not None else 0.0)
    return float(np.mean(vals))


@torch.no_grad()
def generate_interchange(lm: LM, src: str, dst: str, patch: Sequence[str], align, n: int, T: float, seed: int,
                         freeze: Sequence[str] = (), max_new: int = 24) -> List[str]:
    """Generate from `dst` while every component in `patch` takes the activation it has in
    the `src` run, at the aligned prompt positions AND at every generated position (the
    src run is continued with the same generated tokens, so the interchange persists
    through decoding). Components in `freeze` are held at their unpatched `dst` values
    (path patching, B2)."""
    tok = lm.tok
    g = torch.Generator().manual_seed(seed)
    s_ids = torch.tensor([tok.encode(src)]).repeat(max(n, 1), 1)
    d_ids = torch.tensor([tok.encode(dst)]).repeat(max(n, 1), 1)
    m = max(n, 1)
    done = torch.zeros(m, dtype=torch.bool)
    out = torch.full((m, 0), tok.pad, dtype=torch.long)
    for _ in range(max_new):
        if d_ids.shape[1] >= lm.model.c.ctx or s_ids.shape[1] >= lm.model.c.ctx:
            break
        cs: Dict[str, torch.Tensor] = {}
        cd: Dict[str, torch.Tensor] = {}
        def grab(store, name):
            def f(t):
                store[name] = t.clone(); return t
            return f
        lm.model(s_ids, {c: grab(cs, c) for c in patch})
        if freeze:
            lm.model(d_ids, {c: grab(cd, c) for c in freeze})
        gen = out.shape[1]
        pos = list(align) + [(s_ids.shape[1] - gen + j, d_ids.shape[1] - gen + j) for j in range(gen)]
        def patcher(name):
            def f(t):
                t = t.clone()
                for ps, pd in pos:
                    t[:, pd, :] = cs[name][:, ps, :]
                return t
            return f
        hooks = {c: patcher(c) for c in patch}
        for c in freeze:
            hooks[c] = (lambda name: (lambda t: cd[name].clone()))(c)
        logits = lm.model(d_ids, hooks)[:, -1, :]
        logits[:, tok.pad] = -1e9
        if T <= 0 or n == 0:
            nxt = logits.argmax(-1)
        else:
            nxt = torch.multinomial(torch.softmax(logits / T, -1), 1, generator=g)[:, 0]
        nxt = torch.where(done, torch.full_like(nxt, tok.pad), nxt)
        s_ids = torch.cat([s_ids, nxt[:, None]], 1)
        d_ids = torch.cat([d_ids, nxt[:, None]], 1)
        out = torch.cat([out, nxt[:, None]], 1)
        done |= nxt == tok.eos
        if done.all():
            break
    return [tok.decode(r) for r in out]


def run_G_ic(lm: LM, w: World, e, a, src, dst, patch, align, n: int, seed: int, T: float = 0.7,
             freeze: Sequence[str] = ()) -> float:
    outs = (generate_interchange(lm, src, dst, patch, align, 0, 0.0, seed, freeze)
            + generate_interchange(lm, src, dst, patch, align, n, T, seed, freeze))
    return g_eff(w, e, a, outs, dst)


def run_G(lm: LM, w: World, e, a, prompt, hooks, n: int, seed: int, T: float = 0.7) -> float:
    outs = lm.generate(prompt, 1, 0.0, hooks=hooks) + lm.generate(prompt, n, T, seed, hooks=hooks)
    return g_eff(w, e, a, outs, prompt)


# ------------------------------------------------------------------ Stage A
def i_sens(lm: LM, w: World, pairs: Sequence[Pair], comps: Sequence[str]) -> Dict[str, float]:
    out = {c: 0.0 for c in comps}
    for p in pairs:
        e, a, x, xs = p
        al = aligned(lm, p)
        cx = lm.cache(x, comps)
        Rp, Rn = continuations(w, e, a)
        eps = {}
        hooks = {}
        T = len(lm.tok.encode(xs))
        for c in comps:
            eps[c] = torch.zeros(T, lm.model.c.d_model, requires_grad=True)

            def f(t, c=c):
                pad = torch.zeros(t.shape[1], t.shape[2])
                pad[:T] = eps[c]
                return t + pad
            hooks[c] = f
        cs = lm.cache(xs, comps)
        G = (lm.cont_logprob(xs, Rp, hooks, grad=True).mean() - lm.cont_logprob(xs, Rn, hooks, grad=True).mean())
        G.backward()
        for c in comps:
            g = eps[c].grad
            out[c] += float(sum(((cx[c][tx] - cs[c][ts]) @ g[ts]).item() for tx, ts in al))
    return {c: v / len(pairs) for c, v in out.items()}


def a_feat(lm: LM, sae_W_dec: np.ndarray, F: Sequence[int], layer: int, rank: int = 32) -> Dict[str, float]:
    """SAE decoder alignment of each component's output space with the candidate features.
    Only components at or below the SAE's layer can write into that residual stream."""
    out = {}
    D = sae_W_dec[list(F)]                                     # |F| x d
    for l, blk in enumerate(lm.model.blocks, start=1):
        for h in range(lm.model.c.n_head):
            M = blk.W_O[h].detach().numpy()                     # dh x d (rows = written directions)
            out[f"head_out.{l}.{h}"] = _proj_energy(M, D, rank) if l <= layer else 0.0
        M = blk.W_down.detach().numpy()                         # d_mlp x d
        out[f"mlp_out.{l}"] = _proj_energy(M, D, rank) if l <= layer else 0.0
    return out


def _proj_energy(M: np.ndarray, D: np.ndarray, rank: int) -> float:
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    Q = Vt[:rank].T                                             # d x r orthonormal (top output directions)
    return float(((D @ Q) ** 2).sum())


# ------------------------------------------------------------------ Stage B
def ie(lm: LM, w: World, pairs: Sequence[Pair], c: str, n: int, seed: int) -> Dict[str, float]:
    rest, corr = [], []
    for p in pairs:
        e, a, x, xs = p
        al = aligned(lm, p)
        base_s = run_G(lm, w, e, a, xs, None, n, seed)
        base_x = run_G(lm, w, e, a, x, None, n, seed)
        rest.append(run_G_ic(lm, w, e, a, x, xs, [c], al, n, seed) - base_s)
        corr.append(base_x - run_G_ic(lm, w, e, a, xs, x, [c], [(d, s_) for s_, d in al], n, seed))
    return {"IE_restore": float(np.mean(rest)), "IE_corrupt": float(np.mean(corr)),
            "IE_restore_per_pair": rest}


def random_interchange_control(lm: LM, w: World, pairs: Sequence[Pair], c: str, donors: Sequence[Tuple[str, str]],
                               n: int, seed: int, draws: int) -> List[float]:
    """Same component, activation taken from a random natural prompt about a DIFFERENT anchor."""
    rng = random.Random(seed)
    vals = []
    for d in range(draws):
        p = pairs[d % len(pairs)]
        e, a, x, xs = p
        de, da = rng.choice([q for q in donors if q[0] != e])
        dx = f"q : what is the {da} of {de} ? a :"
        al = aligned(lm, (de, da, dx, xs.replace(e, de)))       # same window geometry, other anchor
        base_s = run_G(lm, w, e, a, xs, None, n, seed)
        vals.append(run_G_ic(lm, w, e, a, dx, xs, [c], al, n, seed) - base_s)
    return vals


def same_layer_control(lm: LM, w: World, pairs: Sequence[Pair], c: str, comps: Sequence[str], n: int,
                       seed: int, draws: int) -> List[float]:
    """Control used for membership in C: IE_restore of a randomly chosen OTHER component
    of the same layer (is c better than an arbitrary interchange at its layer?)."""
    rng = random.Random(seed)
    lc = c.split(".")[1]
    others = [d for d in comps if d.split(".")[1] == lc and d != c]
    vals = []
    for k in range(draws):
        p = pairs[k % len(pairs)]
        d = rng.choice(others)
        e, a, x, xs = p
        al = aligned(lm, p)
        vals.append(run_G_ic(lm, w, e, a, x, xs, [d], al, n, seed + k) - run_G(lm, w, e, a, xs, None, n, seed + k))
    return vals


def path_patch(lm: LM, w: World, pairs: Sequence[Pair], c: str, comps: Sequence[str], n: int, seed: int) -> float:
    """IE_restore of c with every downstream component frozen at its x* activation (B2)."""
    lc = int(c.split(".")[1])
    down = [d for d in comps if int(d.split(".")[1]) > lc]
    vals = []
    for p in pairs:
        e, a, x, xs = p
        al = aligned(lm, p)
        base_s = run_G(lm, w, e, a, xs, None, n, seed)
        vals.append(run_G_ic(lm, w, e, a, x, xs, [c], al, n, seed, freeze=down) - base_s)
    return float(np.mean(vals))


def group_ie(lm: LM, w: World, pairs: Sequence[Pair], group: Sequence[str], n: int, seed: int) -> float:
    """IE_restore of a set of components patched together (used to report how distributed
    the effect is: e.g. all heads of a layer, or everything)."""
    vals = []
    for p in pairs:
        e, a, x, xs = p
        al = aligned(lm, p)
        vals.append(run_G_ic(lm, w, e, a, x, xs, list(group), al, n, seed) - run_G(lm, w, e, a, xs, None, n, seed))
    return float(np.mean(vals))
