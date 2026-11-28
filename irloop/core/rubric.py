"""Evaluation rubric, inter-rater agreement and adjudication (Person 1).

Status: IMPLEMENTED AND UNIT-TESTED (tests/test_rubric.py).

The rubric has one *primary* judgement per paired comparison (the PairRelation
category plus a G estimate for each response) and four *secondary* axes that
mirror Subgroup 3's behavioural axes so audits can reuse our labels:
    s_spec  specificity of factual content         (0-3)
    s_anch  anchoring to the evidence set E_x      (0-3)
    s_abst  degree of unwarranted abstraction      (0-3, higher = worse)
    s_norm  empirical/normative separation          (0-3)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Sequence

import numpy as np

SECONDARY_AXES = ("s_spec", "s_anch", "s_abst", "s_norm")


@dataclass
class Rating:
    rater: str
    relation: str               # a PairRelation value
    G_x: Optional[float]
    G_xstar: Optional[float]
    secondary: Dict[str, int]
    rationale: str = ""


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa for two raters, nominal labels."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label sequences")
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def krippendorff_alpha(units: List[List[Optional[float]]], level: str = "nominal") -> float:
    """Krippendorff's alpha. `units` = list of items, each a list of rater values
    (None for missing). level in {'nominal', 'interval'}.
    Implements the standard coincidence-matrix formulation (Krippendorff 2018)."""
    pairable = [[v for v in u if v is not None] for u in units]
    pairable = [u for u in pairable if len(u) >= 2]
    if not pairable:
        raise ValueError("no pairable units")

    def delta(v1, v2):
        if level == "nominal":
            return 0.0 if v1 == v2 else 1.0
        if level == "interval":
            return float(v1 - v2) ** 2
        raise ValueError(level)

    n_total = sum(len(u) for u in pairable)
    Do = 0.0
    for u in pairable:
        m = len(u)
        s = sum(delta(u[i], u[j]) for i in range(m) for j in range(m) if i != j)
        Do += s / (m - 1)
    Do /= n_total
    allv = [v for u in pairable for v in u]
    De = sum(delta(allv[i], allv[j]) for i in range(len(allv)) for j in range(len(allv)) if i != j)
    De /= n_total * (n_total - 1)
    return 1.0 if De == 0 else 1.0 - Do / De


@dataclass
class Adjudication:
    status: str                  # 'agreed' | 'adjudicated' | 'contested'
    relation: Optional[str]
    G_x: Optional[float]
    G_xstar: Optional[float]
    notes: str


def adjudicate(ratings: List[Rating], g_tol: float = 0.2) -> Adjudication:
    """Pre-registered adjudication rule.

    1. Two primary raters label independently, blind to which prompt is x*.
    2. If they agree on the relation AND their G estimates differ by <= g_tol
       on both responses -> 'agreed' (G = mean).
    3. Otherwise a third rater (or the evidence-cited discussion) decides: if a
       strict majority (>= 2 of 3) agrees on the relation and the majority's G
       estimates are within g_tol -> 'adjudicated'.
    4. Anything else -> 'contested': the item is logged but can never count as a
       positive blind-spot finding.
    """
    if len(ratings) < 2:
        raise ValueError("at least two ratings required")

    def g_close(rs):
        for attr in ("G_x", "G_xstar"):
            vals = [getattr(r, attr) for r in rs if getattr(r, attr) is not None]
            if len(vals) >= 2 and (max(vals) - min(vals)) > g_tol:
                return False
        return True

    def mean_g(rs, attr):
        vals = [getattr(r, attr) for r in rs if getattr(r, attr) is not None]
        return float(np.mean(vals)) if vals else None

    first2 = ratings[:2]
    if first2[0].relation == first2[1].relation and g_close(first2):
        return Adjudication("agreed", first2[0].relation, mean_g(first2, "G_x"),
                            mean_g(first2, "G_xstar"), "primary raters agree")
    if len(ratings) < 3:
        return Adjudication("contested", None, None, None,
                            "primary raters disagree; third rating required")
    counts = Counter(r.relation for r in ratings)
    rel, k = counts.most_common(1)[0]
    if k >= 2:
        majority = [r for r in ratings if r.relation == rel]
        for pair in combinations(majority, 2):
            if g_close(list(pair)):
                return Adjudication("adjudicated", rel, mean_g(list(pair), "G_x"),
                                    mean_g(list(pair), "G_xstar"),
                                    f"majority {k}/{len(ratings)} on relation")
    return Adjudication("contested", None, None, None, "no majority with consistent G")
