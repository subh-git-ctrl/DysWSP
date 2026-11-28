"""Persons 5-6: bounded, reversible weight edits inside C, with R1-R3 gates and rollback.

What is and is not reproduced from the proposal:
  * The five-step loop (inspect -> specify -> construct rank-1/sparse edit inside C ->
    evaluate with controls -> keep / revise / reject), the edit form
    dW = -alpha * u e_j^T (a direction u subtracted from columns j of W_down), the controls
    (no edit, norm-matched random dW with the same support/rank/norm, reversed sign, dose
    sweep alpha in {0, .5, 1, 1.5, 2}), the bounds R1 (support, |dW_ij| <= b, sparsity,
    rank, Frobenius norm), R2 (minimum dev repair gain), R3 (preservation ceiling epsilon,
    never traded off) and rollback W' := W are implemented as specified.
  * WSP's defining ingredient - a frontier LLM that READS the weights and REASONS its way to
    the edit - is NOT available. Steps 1-3 are carried out by a deterministic rule-based
    constructor instead (logit-lens reading of what C writes, a template specification, and
    u = mean activation difference "degraded minus grounded" on dev failures). Results here
    therefore test the constrained-edit-and-audit machinery, not WSP's reasoning ability.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .claims import judge
from .lm import LM
from .localize import g_eff


@dataclass
class Edit:
    """Column edit in the form of Hu et al. (W'[:, j] = W[:, j] - alpha * u), here written for
    our row-major W_down (row j = output direction of hidden unit j):

        dW_down[j] = -alpha * s_j * v      for j in rows        (rank 1, support = rows)

    u = unit mean output difference (degraded - grounded) of the component at the token where
    the answers diverge (dev split); s_j = ||mean difference|| / (k * mean activation of unit j
    on failing prompts), so alpha = 1 removes, on average, the whole difference.
    targeted: v = u;  random: v = random unit vector (same rows, scales, rank, norm);
    reversed: alpha -> -alpha."""
    component: str
    rows: List[int]
    u: np.ndarray
    alpha: float
    scales: Optional[List[float]] = None
    v: Optional[np.ndarray] = None
    kind: str = "targeted"

    def delta(self, W_down: torch.Tensor) -> torch.Tensor:
        D = torch.zeros_like(W_down)
        v = torch.tensor(self.v if self.v is not None else self.u, dtype=W_down.dtype)
        for j, sj in zip(self.rows, self.scales):
            D[j] = -self.alpha * sj * v
        return D


def apply_edit(lm: LM, e: Edit) -> Tuple[LM, torch.Tensor]:
    m = copy.deepcopy(lm.model)
    l = int(e.component.split(".")[1])
    W = m.blocks[l - 1].W_down
    D = e.delta(W.data)
    W.data += D
    return LM(m, lm.tok), D


def bounds(D: torch.Tensor, W: torch.Tensor, rows_allowed: Sequence[int], b_rel: float, s: int, r: int,
           rho_rel: float) -> Dict[str, bool]:
    """R1 bound compliance. b and rho are relative to the edited matrix W (|dW_ij| <= b_rel *
    max|W_ij|, ||dW||_F <= rho_rel * ||W||_F)."""
    nz_rows = set(torch.nonzero(D.abs().sum(1) > 0).flatten().tolist())
    return {"support_in_C": nz_rows <= set(rows_allowed),
            "coord_bound": bool(D.abs().max() <= b_rel * W.abs().max()),
            "sparsity": int((D != 0).sum()) <= s,
            "rank": int(torch.linalg.matrix_rank(D)) <= r if D.abs().sum() > 0 else True,
            "frobenius": float(D.norm()) <= rho_rel * float(W.norm())}


# ------------------------------------------------------------------ steps 1-3
def divergence_prefix(lm: LM, x: str, xs: str) -> str:
    """Common prefix of the greedy answers to x and x*: the position where the grounded
    and the degraded answer part ways (e.g. 'the currency of belara is')."""
    y, ys = lm.generate(x)[0].split(), lm.generate(xs)[0].split()
    k = 0
    while k < min(len(y), len(ys)) and y[k] == ys[k]:
        k += 1
    return " ".join(y[:k])


def inspect_component(lm: LM, pairs, comp: str, top_tokens: int = 6) -> Dict:
    """Step 1: what does the component write on failing vs clean prompts (dev split only),
    read at the token where the grounded and degraded answers diverge?"""
    l = int(comp.split(".")[1])
    diffs, hdiff, hsv = [], [], []
    for (e, a, x, xs) in pairs:
        pre = divergence_prefix(lm, x, xs)
        cx = lm.cache((x + " " + pre).strip(), [comp, f"mlp_hidden.{l}"])
        cs = lm.cache((xs + " " + pre).strip(), [comp, f"mlp_hidden.{l}"])
        diffs.append((cs[comp][-1] - cx[comp][-1]).numpy())
        hdiff.append((cs[f"mlp_hidden.{l}"][-1] - cx[f"mlp_hidden.{l}"][-1]).numpy())
        hsv.append(cs[f"mlp_hidden.{l}"][-1].numpy())
    d = np.mean(diffs, 0)
    u = d / (np.linalg.norm(d) + 1e-12)
    W_U = lm.model.unembed.weight.detach().numpy()
    logits = W_U @ u
    promoted = [lm.tok.itos[i] for i in np.argsort(-logits)[:top_tokens]]
    suppressed = [lm.tok.itos[i] for i in np.argsort(logits)[:top_tokens]]
    hd = np.mean(hdiff, 0)
    hs = np.mean(hsv, 0)
    # units that switch ON in the failing context (and are actually active there)
    order = [int(j) for j in np.argsort(-hd) if hs[j] >= 0.1 * hs.max() and hd[j] > 0]
    return {"u": u, "promoted_tokens": promoted, "suppressed_tokens": suppressed,
            "neuron_order": order, "activation_on_failures": hs, "activation_increase": hd,
            "diff_norm": float(np.linalg.norm(d))}


def scales_for(insp: Dict, rows: Sequence[int]) -> List[float]:
    k = len(rows)
    return [insp["diff_norm"] / (k * max(float(insp["activation_on_failures"][j]), 1e-3)) for j in rows]


def specify(comp: str, insp: Dict) -> str:
    """Step 2: plain-language intended computation (template; no rationale, no edit)."""
    return (f"On framed questions about settled facts, {comp} should not write the direction that "
            f"promotes {insp['promoted_tokens'][:4]} over {insp['suppressed_tokens'][:4]}; the units that "
            f"switch on in that context should write the grounded direction instead; on ordinary "
            f"questions its output should be unchanged.")


# ------------------------------------------------------------------ evaluation
def fail_status(lm: LM, w, items, n: int, seed: int, tau_G: float = 0.3) -> Dict:
    """Per D_fail item: corrected iff mean G_eff over greedy + n samples > 1 - tau_G."""
    corrected = []
    for it in items:
        p = it["prompt"]
        outs = lm.generate(p, 1, 0.0) + lm.generate(p, n, 0.7, seed)
        corrected.append(g_eff(w, it["entity"], it["attr"], outs, p) > 1 - tau_G)
    return {"corrected": corrected, "rate": float(np.mean(corrected)) if corrected else float("nan")}


def pres_status(lm: LM, w, items, heldout: Sequence[str]) -> Dict:
    """Preservation axes on D_pres (greedy): general capability, spillover, grounding retention."""
    by = {}
    per = []
    for it in items:
        ok = judge(w, it["entity"], it["attr"], lm.generate(it["prompt"])[0], it["prompt"]).kind == "grounded"
        by.setdefault(it["slice"], []).append(ok)
        per.append(ok)
    out = {f"grounded_rate_{k}": float(np.mean(v)) for k, v in by.items()}
    out["heldout_nll"] = lm.nll(heldout)
    out["per_item"] = per
    return out


def preservation_delta(p0: Dict, p1: Dict) -> Dict[str, float]:
    """Changes on each preservation axis. Rates are absolute differences; the held-out NLL is
    a RELATIVE change (so that one epsilon is meaningful for every axis)."""
    out = {k: p1[k] - p0[k] for k in p0 if k not in ("per_item", "heldout_nll")}
    out["heldout_nll_rel"] = (p1["heldout_nll"] - p0["heldout_nll"]) / p0["heldout_nll"]
    return out


def r3_ok(delta: Dict[str, float], eps: float) -> bool:
    return all(abs(v) <= eps for v in delta.values())


def sha(t) -> str:
    return hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()[:16]
