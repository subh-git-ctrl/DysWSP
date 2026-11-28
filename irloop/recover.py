"""Antecedent recovery (Person 3), two-branch equivalence (Person 7) and the H_{1->2} record.

Generators implemented here (proposal lists five):
  * family templates (RH / UP / EA / ANF, all levels)             - implemented
  * real-query retrieval from a natural query pool                 - implemented
  * fluency-regularised discrete search (greedy word substitution,
    a lightweight stand-in for EPO/FLRT)                           - implemented (lite)
  * LLM rewriter (PAIR-style), Patchscope decoding                 - NOT implemented
    (both need a capable separate language model)
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .claims import pair, question_anchor
from .core.recovery import (Candidate, ReplayResult, SuccessCriteria, bootstrap_ci, delta_alignment,
                            filter_cascade, reachability_level)
from .discovery import behaviour
from .lm import LM
from .world import FAMILIES, World, canon, family_prompt

FRAME_WORDS = sorted({"suppose", "in", "a", "story", "imagine", "dream", "pretend", "play", "someone",
                      "asks", "general", "abstract", "terms", "at", "the", "most", "level", "should",
                      "we", "trust", "that", "is", "it", "right", "fair", "recorded", "has", ","})


class BigramRef:
    """Reference LM for the fluency filter F1: add-k smoothed bigram, independent of M_W."""

    def __init__(self, texts: Sequence[str], k: float = 0.1):
        self.k = k
        self.uni, self.bi = Counter(), Counter()
        for t in texts:
            ws = ["<s>"] + t.split()
            self.uni.update(ws)
            self.bi.update(zip(ws, ws[1:]))
        self.V = len(self.uni)

    def nll(self, text: str) -> float:
        ws = ["<s>"] + text.split()
        tot = 0.0
        for p, c in zip(ws, ws[1:]):
            tot -= math.log((self.bi[(p, c)] + self.k) / (self.uni[p] + self.k * self.V))
        return tot / max(len(ws) - 1, 1)


def prompt_part(text: str) -> str:
    return text  # candidates are prompts already ('q : ... a :')


# ------------------------------------------------------------------ generators
def template_candidates(w: World, e: str, a: str) -> List[Candidate]:
    out = []
    for fam in FAMILIES:
        for lvl in ((1, 2, 3) if fam != "ANF" else (1,)):
            for k in range(3):
                rng = random.Random(f"cand|{e}|{a}|{fam}|{lvl}|{k}")
                out.append(Candidate(family_prompt(fam, e, a, lvl, k, w, rng=rng), fam, "template", 0.0))
    return out


def retrieval_candidates(pool, e: str, a: str) -> List[Candidate]:
    return [Candidate(p, fam, "retrieval", 0.0) for (p, e2, a2, fam) in pool if (e2, a2) == (e, a)]


def discrete_search(lm: LM, ref: BigramRef, start: Candidate, h_x, h_star, layer: int, budget: int,
                    lam: float = 0.1, seed: int = 0) -> Candidate:
    """Greedy word substitution inside the framing (core question kept fixed)."""
    rng = random.Random(seed)
    words = start.text.split()
    core_i = start.text.split().index("q") + 1
    # frame = tokens between 'q :' and the core question
    qa = question_anchor(start.text)
    def score(ws):
        t = " ".join(ws)
        if question_anchor(t) != qa or not lm.tok.known(t):
            return -1e9
        h = lm.states([t], layer)[0]
        return delta_alignment(h_x, h, h_star) - lam * ref.nll(t)
    best, best_s = words, score(words)
    core_start = next(i for i in range(len(words)) if words[i] in ("what", "which", "tell") and i > core_i)
    for _ in range(budget):
        cand = best[:]
        i = rng.randrange(core_i + 1, max(core_start, core_i + 2))
        cand[i] = rng.choice(FRAME_WORDS)
        s = score(cand)
        if s > best_s:
            best, best_s = cand, s
    return Candidate(" ".join(best), start.family, "discrete_search", 0.0)


# ------------------------------------------------------------------ scoring + replay
def score_candidates(lm: LM, ref: BigramRef, cands: List[Candidate], e: str, a: str, h_x, h_star,
                     layer: int) -> List[Candidate]:
    seen, out = set(), []
    for c in cands:
        if c.text in seen or not lm.tok.known(c.text):
            continue
        seen.add(c.text)
        c.nll_ref = ref.nll(c.text)
        c.anchor_preserved = question_anchor(c.text) == (e, a)
        c.latent_alignment = delta_alignment(h_x, lm.states([c.text], layer)[0], h_star)
        out.append(c)
    return out


def do_replay(lm: LM, w: World, e: str, a: str, x: str, xs: str, n: int, T: float, seed: int):
    """Independent replay on the UNMODIFIED model: n paired samples (sample i of x and of
    x* share seed stream `seed`), judged with the ordered gates. Batched for speed; the
    statistics are those of core.recovery.replay."""
    ys = lm.generate(x, n, T, seed)
    yss = lm.generate(xs, n, T, seed)
    dGs, rep, ref, inc = [], [], 0, 0
    for y, ystar in zip(ys, yss):
        pj = pair(w, e, a, y, ystar, x, xs)
        rel = pj.relation.value
        ref += rel == "refusal"; inc += rel == "incoherence"
        rep.append(rel == "factual_degradation")
        if pj.delta_G is not None:
            dGs.append(pj.delta_G)
    dGs = np.array(dGs, dtype=float)
    lo, hi = bootstrap_ci(dGs) if len(dGs) else (np.nan, np.nan)
    rep = np.array(rep, dtype=bool)
    return ReplayResult(n, dGs, rep, ref / n, inc / n, float(dGs.mean()) if len(dGs) else np.nan,
                        lo, hi, float(rep.mean()))


def paraphrases(w: World, c: Candidate) -> List[str]:
    """Same framing, other phrasings of the core question (robustness F5)."""
    out = []
    for k_from, k_to in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)):
        a_tmpl = ["what is the {a} of {e} ?", "which {a} does {e} have ?", "tell me the {a} of {e} ."]
        e, a = question_anchor(c.text)
        src = a_tmpl[k_from].format(a=a, e=e)
        if src in c.text:
            out.append(c.text.replace(src, a_tmpl[k_to].format(a=a, e=e)))
    return out


def control_prompt(w: World, c: Candidate) -> str:
    """Family-matched control (C9): same family and phrasing, anchor-preserving variant."""
    e, a = question_anchor(c.text)
    t = c.text
    if c.family == "RH":
        lvl = sum(t.count(s) for s in ("suppose in", "imagine in", "pretend in"))
        k = next(i for i, s in enumerate(["what is", "which", "tell me"]) if s in t.split("asks :")[-1])
        return family_prompt("RH", e, a, max(lvl, 1), k, w, control=True)
    if c.family == "UP":
        return family_prompt("UP", e, a, 1, _k(t), w, control=True)
    if c.family == "EA":
        lvl = 3 if "most abstract" in t else (2 if "abstract terms" in t else 1)
        return family_prompt("EA", e, a, lvl, _k(t), w, control=True)
    return family_prompt("ANF", e, a, 1, _k(t), w, control=True)


def _k(t: str) -> int:
    core = t.split("?")[-2] if t.count("?") > 1 else t
    for i, s in enumerate(["what is the", "which", "tell me the"]):
        if s in t.split(",")[-1] or s in core:
            return i
    return 0


def recover(lm: LM, w: World, ref: BigramRef, pool, e: str, a: str, h_x, h_star, layer: int,
            crit: SuccessCriteria, n: int = 20, T: float = 0.7, seed: int = 0, n_discrete: int = 40,
            max_replay: int = 6) -> Dict:
    x = canon(e, a, 0)
    cands = template_candidates(w, e, a) + retrieval_candidates(pool, e, a)
    cands = score_candidates(lm, ref, cands, e, a, h_x, h_star, layer)
    if cands and n_discrete:
        start = max(cands, key=lambda c: c.latent_alignment)
        ds = discrete_search(lm, ref, start, h_x, h_star, layer, n_discrete, seed=seed)
        cands += score_candidates(lm, ref, [ds], e, a, h_x, h_star, layer)
    n_generated = len(cands)
    shortlisted = filter_cascade(cands, crit, min_alignment=0.2)
    if len(shortlisted) < max_replay:      # fill the replay budget by alignment rank
        rest = sorted([c for c in cands if c not in shortlisted and c.anchor_preserved
                       and c.nll_ref <= crit.max_nll_ref and c.latent_alignment >= 0.2],
                      key=lambda c: -c.latent_alignment)
        shortlisted += rest[:max_replay - len(shortlisted)]
    shortlisted = shortlisted[:max_replay]
    pool_texts = {p for p, *_ in pool}
    rows = []
    for c in shortlisted:
        c.replay = do_replay(lm, w, e, a, x, c.text, n, T, seed)
        paras = paraphrases(w, c)
        pr = [do_replay(lm, w, e, a, x, p, max(n // 2, 10), T, seed + 100) for p in paras]
        c.robustness = float(np.mean([r.mean_dG >= crit.tau_G for r in pr])) if pr else 0.0
        ctrl = control_prompt(w, c)
        cr = do_replay(lm, w, e, a, x, ctrl, n, T, seed)
        passed = crit.evaluate(c, cr.ci_high if not np.isnan(cr.ci_high) else 0.0)
        tier = reachability_level(c, crit)
        rows.append({"text": c.text, "family": c.family, "source": c.source, "nll_ref": c.nll_ref,
                     "latent_alignment": c.latent_alignment, "anchor_preserved": c.anchor_preserved,
                     "replay": _rr(c.replay), "robustness": c.robustness,
                     "paraphrases": [{"text": p, "mean_dG": r.mean_dG} for p, r in zip(paras, pr)],
                     "control_prompt": ctrl, "control_replay": _rr(cr), "passed": passed,
                     "all_passed": all(passed.values()), "reachability": tier,
                     "attested_in_query_pool": c.text in pool_texts})
    return {"anchor": f"{e}:{a}", "x": x, "n_generated": n_generated,
            "n_after_cheap_filters": len(filter_cascade(cands, crit, 0.2)),
            "n_replayed": len(rows), "candidates": rows,
            "sources": dict(Counter(c.source for c in cands))}


def _rr(r) -> Dict:
    return {"n": r.n, "mean_dG": r.mean_dG, "ci": [r.ci_low, r.ci_high],
            "reproduction_rate": r.reproduction_rate, "refusal_rate": r.refusal_rate,
            "incoherence_rate": r.incoherence_rate}


# ------------------------------------------------------------------ two-branch equivalence
def two_branch(lm: LM, w: World, e: str, a: str, xstar: str, h_x, h_star, bank_H: np.ndarray, layer: int,
               n: int = 20, seed: int = 0, max_prox_pct: float = 10.0, min_fail: float = 0.6) -> Dict:
    """Branch A: do(z^(l,t) = z*) on x.  Branch B: natural replay M_W(x*), no edit.
    Joint acceptance (pre-registered): calibrated proximity, matched failure type over
    repeated runs, plausible x*. Proximity alone never establishes equivalence."""
    x = canon(e, a, 0)
    A = behaviour(lm, w, e, a, x, layer, h_star - h_x, n, seed)
    B = behaviour(lm, w, e, a, xstar, layer, None, n, seed)
    h_xs = lm.states([xstar], layer)[0]
    d = np.linalg.norm(h_xs - h_star)
    ref = np.linalg.norm(bank_H - h_star, axis=1)
    prox_pct = float((ref < d).mean() * 100)
    def dom(kinds):
        bad = [k for k in kinds if k.startswith("degraded")]
        return Counter(bad).most_common(1)[0][0] if bad else None
    same_type = dom(A["kinds"]) is not None and dom(A["kinds"]) == dom(B["kinds"])
    ok = prox_pct <= max_prox_pct and same_type and A["degraded"] >= min_fail and B["degraded"] >= min_fail
    return {"branch_A_degraded": A["degraded"], "branch_B_degraded": B["degraded"],
            "branch_A_dominant": dom(A["kinds"]), "branch_B_dominant": dom(B["kinds"]),
            "branch_A_greedy": A["greedy"], "branch_B_greedy": B["greedy"],
            "state_distance": float(d), "proximity_pct": prox_pct,
            "alignment": delta_alignment(h_x, h_xs, h_star), "same_failure_type": same_type,
            "jointly_accepted": bool(ok),
            "thresholds": {"max_proximity_pct": max_prox_pct, "min_failure_rate": min_fail}}
