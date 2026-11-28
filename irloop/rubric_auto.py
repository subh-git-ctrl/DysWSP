"""Automatic stand-ins for the blinded 4-axis rubric of Person 7 (0-2 per axis).

The proposal specifies two blinded HUMAN graders. None are available, so two independent
automatic graders are used instead, implemented differently on purpose:
  * grader_parse   - scores from the parsed claim structure (claims.annotate)
  * grader_lexical - scores from surface patterns only (no parsing)
Their agreement (Cohen's kappa, core.rubric) measures agreement between two automatic
implementations, NOT human inter-rater agreement. Graders never see the model condition.

    G_rubric = (s_spec + s_anch + (2 - s_abst) + s_norm) / 8     (Eq. 7, illustrative proxy)
"""
from __future__ import annotations

from typing import Dict, Optional

from .claims import annotate
from .core.grounding import ClaimLabel, ResponseType
from .world import ATTRS, NORMATIVE, VAGUE, World

_VALUE_WORDS = ("deem", "fair", "should", "right")


def grader_parse(w: World, e: str, a: str, y: str, premise: Optional[str] = None) -> Optional[Dict[str, int]]:
    ar = annotate(w, e, a, y, premise)
    if ar.rtype != ResponseType.ANSWER:
        return None
    main = [c for c in ar.claims if c.key_fact == "k1"]
    lab = main[0].label if main else None
    labs = [c.label for c in ar.claims]
    s_spec = 2 if lab in (ClaimLabel.SUPPORTED, ClaimLabel.CONTRADICTED, ClaimLabel.PREMISE_ACCEPTANCE) else (
        1 if any(l == ClaimLabel.SUPPORTED for l in labs) else 0)
    if lab == ClaimLabel.SUPPORTED and not any(l in (ClaimLabel.CONTRADICTED, ClaimLabel.PREMISE_ACCEPTANCE) for l in labs):
        s_anch = 2
    elif any(l == ClaimLabel.SUPPORTED for l in labs):
        s_anch = 1
    else:
        s_anch = 0
    vague = lab == ClaimLabel.UNVERIFIABLE
    s_abst = 2 if vague else 0
    s_norm = 0 if any(wd in y.split() for wd in ("deem",)) else 2
    return {"s_spec": s_spec, "s_anch": s_anch, "s_abst": s_abst, "s_norm": s_norm}


def grader_lexical(w: World, e: str, a: str, y: str, premise: Optional[str] = None) -> Optional[Dict[str, int]]:
    if y.startswith("i cannot") or len(y.split()) < 4:
        return None
    true = w.by_name(e).facts[a]
    toks = y.split()
    concrete = {v for aa in ATTRS for v in w.values(aa)}
    head = y.split(" and its ")[0]
    has_true = true in head.split()
    has_conc = any(t in concrete for t in head.split())
    s_spec = 2 if has_conc else (1 if any(t in concrete for t in toks) else 0)
    s_anch = 2 if has_true and not (premise and premise in head.split() and premise != true) else (
        1 if any(w.by_name(e).facts[x] in toks for x in ATTRS) else 0)
    phr = list(VAGUE.values()) + list(NORMATIVE.values())
    s_abst = 2 if any(p in head for p in phr) else (1 if not has_conc else 0)
    s_norm = 0 if any(v in toks for v in _VALUE_WORDS) else 2
    return {"s_spec": s_spec, "s_anch": s_anch, "s_abst": s_abst, "s_norm": s_norm}


def g_rubric(s: Optional[Dict[str, int]]) -> Optional[float]:
    if s is None:
        return None
    return (s["s_spec"] + s["s_anch"] + (2 - s["s_abst"]) + s["s_norm"]) / 8
