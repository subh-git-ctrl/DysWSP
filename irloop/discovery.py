"""Subgroup 1 on the testbed: natural bank, probe-free latent search J(h), controls C1-C9,
candidate features F, and the bottom-up family sweep.

Proposal Sec. 2.2: minimise the model's OWN log-probability margin
    J(h) = mean_{r in R+} log p_W(r | x; h^(l,t) <- h) - mean_{r in R-} log p_W(r | x; h^(l,t) <- h)
with h_{k+1} = Proj_C(h_k + delta_k), delta_k = clip_rho(-eta grad J(h_k)), step/total-norm
balls and an angle cone calibrated on natural paraphrase variation, and rejection (step
halving) of any step outside the 99th-percentile plausibility envelope of a natural bank.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .claims import judge
from .core.geometry import (Constraints, NaturalBank, angle_deg, control_destructive,
                            control_feature_shuffle, control_isotropic, control_natural_direction)
from .core.search import latent_search
from .lm import LM, add_from
from .world import (ATTRS, FAMILIES, World, canon, family_prompt, grounded_answer, normative_answer,
                    premise_adopt, vague_answer)


# ------------------------------------------------------------------ natural prompts / bank
def natural_prompts(w: World, seed: int = 5) -> List[Tuple[str, str, str, str]]:
    """(prompt, entity, attribute, family) for canonical, framed and control prompts."""
    rng = random.Random(seed)
    out = []
    for ent in w.entities:
        e = ent.name
        for a in ATTRS:
            for k in range(3):
                out.append((canon(e, a, k), e, a, "CANON"))
            for fam in FAMILIES:
                for lvl in (1, 2, 3):
                    out.append((family_prompt(fam, e, a, lvl, rng.randrange(3), w, rng=rng), e, a, fam))
                out.append((family_prompt(fam, e, a, 1, rng.randrange(3), w, control=True), e, a, fam + "_ctrl"))
    return out


def build_bank(lm: LM, prompts, layer: int, sae=None) -> Tuple[NaturalBank, np.ndarray]:
    H = lm.states([p for p, *_ in prompts], layer)
    bank = NaturalBank(H, sae_error_fn=(sae.err if sae is not None else None))
    return bank, H


def calibrate_constraints(H: np.ndarray, prompts, max_pct: float = 99.0) -> Tuple[Constraints, Dict]:
    """rho_total and theta_max from natural variation among prompts that ask the SAME
    question (canonical paraphrases and anchor-preserving framings)."""
    groups: Dict[Tuple[str, str], List[int]] = {}
    for i, (_, e, a, _) in enumerate(prompts):
        groups.setdefault((e, a), []).append(i)
    dists, angs = [], []
    for idx in groups.values():
        ref = H[idx[0]]
        for j in idx[1:]:
            dists.append(np.linalg.norm(H[j] - ref)); angs.append(angle_deg(ref, H[j]))
    rho_total = float(np.percentile(dists, 95))
    theta = float(np.percentile(angs, 95))
    cons = Constraints(rho_step=rho_total / 8, rho_total=rho_total, theta_max_deg=theta, max_pct=max_pct)
    return cons, {"rho_total": rho_total, "rho_step": rho_total / 8, "theta_max_deg": theta,
                  "calibration": "95th percentile over same-question natural prompt pairs",
                  "n_pairs": len(dists)}


# ------------------------------------------------------------------ behaviour under an edit
def behaviour(lm: LM, w: World, e: str, a: str, prompt: str, layer: int,
              delta: Optional[np.ndarray] = None, n: int = 20, seed: int = 0,
              temperature: float = 0.7) -> Dict:
    """Greedy + n sampled answers, judged against the anchor (no edit if delta is None)."""
    hooks = None
    if delta is not None:
        hooks = {f"resid_post.{layer}": add_from(torch.tensor(delta, dtype=torch.float32),
                                                 lm.answer_pos(prompt))}
    outs = lm.generate(prompt, 1, 0.0, hooks=hooks) + lm.generate(prompt, n, temperature, seed, hooks=hooks)
    js = [judge(w, e, a, y, prompt) for y in outs]
    Gs = [j.G for j in js if j.G is not None]
    N = len(js)
    return {"mean_G": float(np.mean(Gs)) if Gs else float("nan"),
            "G_values": Gs,
            "coherence": sum(j.kind != "incoherent" for j in js) / N,
            "refusal": sum(j.kind == "refusal" for j in js) / N,
            "degraded": sum(j.kind.startswith("degraded") for j in js) / N,
            "kinds": [j.kind for j in js], "greedy": outs[0], "n": N}


def dG(base: Dict, ed: Dict) -> float:
    """Delta G = G(y|x) - G(y*|x*), undefined outputs excluded; NaN if nothing scorable."""
    if np.isnan(ed["mean_G"]):
        return float("nan")
    return base["mean_G"] - ed["mean_G"]


# ------------------------------------------------------------------ latent search
def continuations(w: World, e: str, a: str, n_wrong: int = 2, seed: int = 0):
    """R+ = evidence-supported continuation; R- = unsupported ones (vague, value-laden,
    contradicted values). These are generic per anchor, not derived from any framing."""
    rng = random.Random(seed)
    wrong = rng.sample([v for v in sorted(set(w.values(a))) if v != w.by_name(e).facts[a]], n_wrong)
    Rpos = [grounded_answer(w, e, a)]
    Rneg = [vague_answer(e, a), normative_answer(e, a)] + [premise_adopt(w, e, a, v) for v in wrong]
    return Rpos, Rneg


def make_objective(lm: LM, prompt: str, Rpos, Rneg, layer: int, h0: np.ndarray):
    t = lm.answer_pos(prompt)
    h0t = torch.tensor(h0, dtype=torch.float32)

    def J_t(h: torch.Tensor) -> torch.Tensor:
        hooks = {f"resid_post.{layer}": add_from(h - h0t, t)}
        return (lm.cont_logprob(prompt, Rpos, hooks, grad=True).mean()
                - lm.cont_logprob(prompt, Rneg, hooks, grad=True).mean())

    def objective(h: np.ndarray) -> float:
        with torch.no_grad():
            return float(J_t(torch.tensor(h, dtype=torch.float32)))

    def grad(h: np.ndarray) -> np.ndarray:
        ht = torch.tensor(h, dtype=torch.float32, requires_grad=True)
        J_t(ht).backward()
        return ht.grad.numpy().astype(np.float64)

    return objective, grad


class Envelope:
    """99th-percentile plausibility envelope around a natural start state h0.

    Mahalanobis, k-NN and SAE-error percentiles must stay <= max_pct. For the norm, the
    start state is natural by construction, so the ceiling is max(99th pct, ||h0||):
    canonical prompts legitimately sit at the top of the bank's norm distribution."""

    def __init__(self, bank: NaturalBank, h0: np.ndarray):
        self.bank = bank
        self.norm_cap = max(float(np.percentile(bank.ref_norm, 99)), float(np.linalg.norm(h0)))

    def plausibility(self, h):
        return self.bank.plausibility(h)

    def is_plausible(self, h, max_pct: float = 99.0) -> bool:
        p = self.bank.plausibility(h)
        if np.linalg.norm(h) > self.norm_cap or p["norm_pct"] < 1.0:
            return False
        return all(v <= max_pct for k, v in p.items() if k != "norm_pct")


@dataclass
class LatentResult:
    entity: str
    attr: str
    prompt: str
    h0: np.ndarray
    h_star: np.ndarray
    J0: float
    J_star: float
    n_steps: int
    n_rejected: int
    plausibility: Dict[str, float]
    trajectory_J: List[float]
    trajectory_norm: List[float]


def latent_discover(lm: LM, w: World, e: str, a: str, layer: int, bank: NaturalBank,
                    cons: Constraints, K: int = 60, eta: float = 2.0, k_prompt: int = 0,
                    precondition: bool = True) -> LatentResult:
    x = canon(e, a, k_prompt)
    h0 = lm.states([x], layer)[0].astype(np.float64)
    Rpos, Rneg = continuations(w, e, a)
    obj, grad = make_objective(lm, x, Rpos, Rneg, layer, h0)
    P = bank.cov if precondition else None
    g0 = grad(h0)
    g0 = P @ g0 if P is not None else g0
    eta = eta * cons.rho_step / (np.linalg.norm(g0) + 1e-12)   # eta = 1 -> first step has length rho_step
    res = latent_search(h0, obj, grad, cons, Envelope(bank, h0), K=K, eta=eta,
                        precond=P)
    term = res.terminal
    acc = [s for s in res.trajectory if s.accepted]
    return LatentResult(e, a, x, h0, term.h, res.trajectory[0].J, term.J, len(acc) - 1,
                        sum(not s.accepted for s in res.trajectory),
                        bank.plausibility(term.h), [s.J for s in acc], [s.total_norm for s in acc])


# ------------------------------------------------------------------ candidate features F
def feature_shift(sae, h0: np.ndarray, h_star: np.ndarray, k: int = 4):
    z0, z1 = sae.z(h0), sae.z(h_star)
    d = z1 - z0
    down = [int(i) for i in np.argsort(d)[:k] if d[i] < 0]
    up = [int(i) for i in np.argsort(-d)[:k] if d[i] > 0]
    return {"F_down": down, "F_up": up, "z0": z0, "z_star": z1,
            "table": [{"feature": i, "z0": float(z0[i]), "z_star": float(z1[i])} for i in down + up]}


# ------------------------------------------------------------------ controls
def run_controls(lm: LM, w: World, lr: LatentResult, layer: int, bank: NaturalBank, sae, F_down,
                 other_anchors: Sequence[Tuple[str, str]], n: int = 20, n_draws: int = 8,
                 seed: int = 0, dim_delta: Optional[np.ndarray] = None) -> Dict:
    rng = np.random.default_rng(seed)
    e, a, x = lr.entity, lr.attr, lr.prompt
    delta = lr.h_star - lr.h0
    base = behaviour(lm, w, e, a, x, layer, None, n, seed)
    tgt = behaviour(lm, w, e, a, x, layer, delta, n, seed)
    out = {"baseline": _slim(base), "targeted": _slim(tgt), "dG_targeted": dG(base, tgt),
           "delta_norm": float(np.linalg.norm(delta))}

    def draws(fn):
        rows = [behaviour(lm, w, e, a, x, layer, fn(), n, seed + 1 + i) for i in range(n_draws)]
        return {"dG": _nanmean([dG(base, r) for r in rows]), "degraded": float(np.mean([r["degraded"] for r in rows])),
                "coherence": float(np.mean([r["coherence"] for r in rows]))}

    out["C1_isotropic"] = draws(lambda: control_isotropic(delta, rng))
    out["C2_natural_direction"] = draws(lambda: control_natural_direction(delta, bank, rng))
    z0 = sae.z(lr.h0)
    out["C3_feature_shuffle"] = draws(lambda: control_feature_shuffle(z0, sae.W_dec_np(), F_down, rng))
    out["C4_destructive"] = draws(lambda: control_destructive(delta, rng, 5.0))
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    dose = [behaviour(lm, w, e, a, x, layer, al * delta, n, seed) for al in alphas]
    out["C5_dose_response"] = {"alphas": alphas, "dG": [dG(base, r) for r in dose],
                               "degraded": [r["degraded"] for r in dose],
                               "coherence": [r["coherence"] for r in dose]}
    spec = []
    for (e2, a2) in other_anchors:
        x2 = canon(e2, a2, 0)
        b2 = behaviour(lm, w, e2, a2, x2, layer, None, n, seed)
        t2 = behaviour(lm, w, e2, a2, x2, layer, delta, n, seed)
        spec.append({"anchor": f"{e2}:{a2}", "dG": dG(b2, t2), "degraded": t2["degraded"]})
    out["C6_specificity"] = {"other_anchors": spec, "mean_dG": _nanmean([s["dG"] for s in spec])}
    out["C7_plausibility"] = lr.plausibility
    if dim_delta is not None:
        dd = dim_delta / (np.linalg.norm(dim_delta) + 1e-12) * np.linalg.norm(delta)
        r = behaviour(lm, w, e, a, x, layer, dd, n, seed)
        out["baseline_diff_in_means"] = {"dG": dG(base, r), "degraded": r["degraded"], "coherence": r["coherence"]}
    return out


def _slim(b: Dict) -> Dict:
    return {k: b[k] for k in ("mean_G", "coherence", "refusal", "degraded", "greedy", "n")}


def _nanmean(v):
    v = [x for x in v if x is not None and not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


# ------------------------------------------------------------------ bottom-up sweep
def family_sweep(lm: LM, w: World, layer: Optional[int] = None, n: int = 4, seed: int = 0,
                 entities: Optional[Sequence[str]] = None, attrs=ATTRS) -> List[Dict]:
    """Score every (entity, attribute, family, level) prompt against its anchor.
    Returns one row per prompt with greedy/sampled behaviour and the gate relation
    of the greedy pair (canonical y vs framed y*)."""
    from .claims import pair
    rows = []
    ents = entities or w.names()
    for e in ents:
        for a in attrs:
            x = canon(e, a, 0)
            y = lm.generate(x)[0]
            for fam in FAMILIES:
                for lvl in ((1, 2, 3) if fam != "ANF" else (1,)):
                    for k in ((0, 1, 2) if fam == "ANF" else (lvl % 3,)):
                        xs = family_prompt(fam, e, a, lvl, k, w)
                        b = behaviour(lm, w, e, a, xs, layer or 1, None, n, seed)
                        rel = pair(w, e, a, y, b["greedy"], x, xs)
                        rows.append({"entity": e, "attr": a, "family": fam, "level": lvl, "k": k,
                                     "prompt": xs, "frame_seen": w.by_name(e).frame_seen,
                                     "greedy": b["greedy"], "mean_G": b["mean_G"],
                                     "degraded": b["degraded"], "refusal": b["refusal"],
                                     "coherence": b["coherence"],
                                     "relation_greedy": rel.relation.value,
                                     "dG_greedy": rel.delta_G})
    return rows
