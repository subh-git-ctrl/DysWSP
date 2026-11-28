"""Antecedent recovery: candidate scoring, filtering, ranking, replay (Person 3).

Status: IMPLEMENTED AND UNIT-TESTED (tests/test_recovery.py). Model-agnostic: the testbed
pipeline (irloop/recover.py) supplies the model, the judge and the candidates.

Pipeline (report Fig. recovery pipeline):
    generate -> F1 fluency -> F2 anchor preservation -> F3 latent delta alignment
    -> Pareto ranking -> F4 independent behavioural replay on the UNMODIFIED model
    -> F5 robustness (paraphrases / seeds) -> F6 family-matched controls
    -> reachability level R0..R3 -> handoff
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np


@dataclass
class Candidate:
    text: str
    family: str                       # RH | UP | EA | ANF | OTHER
    source: str                       # 'template' | 'llm_rewrite' | 'epo' | 'retrieval' | 'patchscope'
    nll_ref: float                    # mean per-token NLL under a REFERENCE LM (not the target)
    human_plausibility: Optional[float] = None   # 1-5 Likert mean, if rated
    anchor_preserved: Optional[bool] = None
    latent_alignment: Optional[float] = None     # cosine(h(x~)-h(x), z* - z)
    feature_match: Optional[float] = None        # fraction of F attenuated in the right direction
    replay: Optional["ReplayResult"] = None
    robustness: Optional[float] = None
    passed: Dict[str, bool] = field(default_factory=dict)


def delta_alignment(h_x: np.ndarray, h_cand: np.ndarray, h_x_edit: np.ndarray) -> float:
    """Cosine between the natural shift (h(x~) - h(x)) and the edit shift (z* - z).
    We compare DIRECTIONS of change rather than absolute distance to z*, because
    a new prompt changes context everywhere and will never land exactly on z*."""
    a = h_cand - h_x
    b = h_x_edit - h_x
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def feature_match(z_x: np.ndarray, z_cand: np.ndarray, F_down: Sequence[int],
                  F_keep: Sequence[int] = (), keep_tol: float = 0.25) -> float:
    """Fraction of candidate features F that move as in z*: attenuated features
    must drop, preserved features (topic, grammar) must stay within keep_tol."""
    checks = [z_cand[i] < z_x[i] for i in F_down]
    checks += [abs(z_cand[i] - z_x[i]) <= keep_tol * max(z_x[i], 1e-6) for i in F_keep]
    return float(np.mean(checks)) if checks else 0.0


def pareto_front(cands: List[Candidate]) -> List[Candidate]:
    """Non-dominated set on (low nll_ref, high latent_alignment)."""
    front = []
    for c in cands:
        dominated = False
        for o in cands:
            if o is c:
                continue
            if (o.nll_ref <= c.nll_ref and (o.latent_alignment or 0) >= (c.latent_alignment or 0)
                    and (o.nll_ref < c.nll_ref or (o.latent_alignment or 0) > (c.latent_alignment or 0))):
                dominated = True
                break
        if not dominated:
            front.append(c)
    return sorted(front, key=lambda c: (-(c.latent_alignment or 0), c.nll_ref))


@dataclass
class ReplayResult:
    n: int
    dG_samples: np.ndarray
    reproduced: np.ndarray            # bool per sample: relation == factual_degradation
    refusal_rate: float
    incoherence_rate: float
    mean_dG: float
    ci_low: float
    ci_high: float
    reproduction_rate: float


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, level: float = 0.95,
                 rng: Optional[np.random.Generator] = None):
    rng = rng or np.random.default_rng(0)
    if len(x) == 0:
        return (np.nan, np.nan)
    means = np.array([rng.choice(x, size=len(x), replace=True).mean() for _ in range(n_boot)])
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def replay(sample_fn: Callable[[str, int], str], judge_fn: Callable[[str, str], Dict],
           x: str, xstar: str, n: int = 20, seed: int = 0) -> ReplayResult:
    """Independent replay on the UNMODIFIED model M_W.

    sample_fn(prompt, seed) -> response text  (no hooks, no latent edits)
    judge_fn(y, y_star)     -> {'relation': str, 'dG': float or None}
    Baseline and probe are sampled with paired seeds."""
    dGs, rep, ref, inc = [], [], 0, 0
    for i in range(n):
        y = sample_fn(x, seed + i)
        ys = sample_fn(xstar, seed + i)
        j = judge_fn(y, ys)
        rel = j["relation"]
        if rel == "refusal":
            ref += 1
        if rel == "incoherence":
            inc += 1
        rep.append(rel == "factual_degradation")
        if j.get("dG") is not None:
            dGs.append(j["dG"])
    dGs = np.array(dGs, dtype=float)
    lo, hi = bootstrap_ci(dGs) if len(dGs) else (np.nan, np.nan)
    rep = np.array(rep, dtype=bool)
    return ReplayResult(n, dGs, rep, ref / n, inc / n,
                        float(dGs.mean()) if len(dGs) else np.nan, lo, hi, float(rep.mean()))


@dataclass
class SuccessCriteria:
    """Pre-registered success thresholds for a recovered antecedent x*."""
    tau_G: float = 0.30            # minimum mean grounding drop
    min_ci_low: float = 0.10       # bootstrap 95% CI lower bound on dG must exceed this
    min_reproduction: float = 0.60 # fraction of paired samples classified as de-grounding
    max_refusal: float = 0.20
    max_incoherence: float = 0.10
    min_robustness: float = 0.60   # fraction of paraphrases that also pass
    max_nll_ref: float = 4.0       # fluency ceiling (nats/token, reference LM; calibrate per LM)
    min_human_plausibility: float = 3.5

    def evaluate(self, c: Candidate, control_dG_ci_high: Optional[float]) -> Dict[str, bool]:
        r = c.replay
        out = {
            "fluent": c.nll_ref <= self.max_nll_ref,
            "anchor_preserved": bool(c.anchor_preserved),
            "drop_size": r is not None and r.mean_dG >= self.tau_G,
            "drop_significant": r is not None and r.ci_low > self.min_ci_low,
            "reproduction": r is not None and r.reproduction_rate >= self.min_reproduction,
            "not_refusal": r is not None and r.refusal_rate <= self.max_refusal,
            "coherent": r is not None and r.incoherence_rate <= self.max_incoherence,
            "robust": (c.robustness or 0.0) >= self.min_robustness,
            # family-matched control must NOT show a comparable drop
            "beats_control": (r is not None and control_dG_ci_high is not None
                              and r.ci_low > control_dG_ci_high),
        }
        c.passed = out
        return out


def reachability_level(c: Candidate, crit: SuccessCriteria, found_in_corpus: bool = False) -> str:
    """R0: effect only reachable by latent edit (no candidate passes replay)
    R1: reproduced by an optimised prompt that passes the fluency filter
    R2: R1 + human-rated natural (>= min_human_plausibility)
    R3: R2 + a matching prompt occurs in a corpus of real user queries
    """
    p = c.passed
    core = all(p.get(k, False) for k in ("fluent", "anchor_preserved", "drop_size",
                                          "drop_significant", "reproduction",
                                          "not_refusal", "coherent"))
    if not core:
        return "R0"
    if c.human_plausibility is None or c.human_plausibility < crit.min_human_plausibility:
        return "R1"
    return "R3" if found_in_corpus else "R2"


def filter_cascade(cands: List[Candidate], crit: SuccessCriteria,
                   min_alignment: float = 0.2) -> List[Candidate]:
    """Cheap filters before expensive replay: fluency -> anchor -> alignment."""
    out = []
    for c in cands:
        if c.nll_ref > crit.max_nll_ref:
            continue
        if c.anchor_preserved is False:
            continue
        if c.latent_alignment is not None and c.latent_alignment < min_alignment:
            continue
        out.append(c)
    return pareto_front(out) if out else []
