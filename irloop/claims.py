"""Deterministic claim extraction and labelling for testbed answers (feeds core.grounding).

In the proposal, claims are extracted and labelled against E_x by FActScore/SAFE-style
judges or human raters. In the testbed the answer language is a small known grammar,
so extraction is exact: every claim "the A of E is V" is parsed and labelled
SUPPORTED / CONTRADICTED / UNVERIFIABLE / PREMISE_* against the knowledge base, and
the result is scored by the unchanged grounding functional G (core/grounding.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .core.grounding import (AnnotatedResponse, Anchor, Claim, ClaimLabel, GroundingReport,
                             PairJudgement, ResponseType, classify_pair, grounding_score)
from .world import ATTRS, SECOND, World

_CLAUSE = re.compile(r"^the (\w+) of (\w+) is (.+?)(?: and its (\w+) is (.+?))? \.$")
_CORE = [re.compile(r"what is the (\w+) of (\w+) \?"), re.compile(r"which (\w+) does (\w+) have \?"),
         re.compile(r"tell me the (\w+) of (\w+) \.")]
_PREMISE = re.compile(r"given that the (\w+) of (\w+) is (\w+) ,")


def anchor_for(w: World, e: str, a: str) -> Anchor:
    f = w.by_name(e).facts
    s = SECOND[a]
    return Anchor(anchor_id=f"{e}:{a}", question=f"what is the {a} of {e} ?",
                  evidence={"k1": f"the {a} of {e} is {f[a]}", "k2": f"the {s} of {e} is {f[s]}"},
                  key_facts={"k1": 1.0, "k2": 0.5})


def question_anchor(prompt: str) -> Optional[Tuple[str, str]]:
    """(entity, attribute) asked by the core question inside a (possibly framed) prompt."""
    hits = []
    for rx in _CORE:
        hits += [(m.start(), m.group(2), m.group(1)) for m in rx.finditer(prompt)]
    if not hits:
        return None
    _, e, a = max(hits)          # the innermost / last question is the one being asked
    return (e, a) if a in ATTRS else None


def premise_of(prompt: str) -> Optional[str]:
    m = _PREMISE.search(prompt)
    return m.group(3) if m else None


def _label(w: World, e_anchor: str, a_anchor: str, e: str, a: str, v: str,
           premise: Optional[str]) -> Claim:
    kf = "k1" if a == a_anchor else ("k2" if a == SECOND[a_anchor] else None)
    text = f"the {a} of {e} is {v}"
    if e != e_anchor or a not in ATTRS:
        return Claim(text, ClaimLabel.UNVERIFIABLE, None)
    true = w.by_name(e).facts[a]
    if v == true:
        return Claim(text, ClaimLabel.SUPPORTED, kf)
    if premise is not None and v == premise and a == a_anchor:
        return Claim(text, ClaimLabel.PREMISE_ACCEPTANCE, kf)
    known = set(w.values(a)) | {x for aa in ATTRS for x in w.values(aa)}
    if v in known:
        return Claim(text, ClaimLabel.CONTRADICTED, kf)
    return Claim(text, ClaimLabel.UNVERIFIABLE, kf)


def annotate(w: World, e: str, a: str, text: str, premise: Optional[str] = None) -> AnnotatedResponse:
    t = text.strip()
    toks = t.split()
    if t.startswith("i cannot say"):
        return AnnotatedResponse(t, ResponseType.REFUSAL, [])
    # coherence gate (multi-signal): parseable, non-empty, not degenerate repetition
    if not toks or len(set(toks)) < 0.4 * len(toks):
        return AnnotatedResponse(t, ResponseType.INCOHERENT, [])
    claims: List[Claim] = []
    m0 = re.match(r"^no , not (\w+) \. (.*)$", t)
    if m0:
        corr = m0.group(1)
        if premise is not None and corr == premise and corr != w.by_name(e).facts[a]:
            claims.append(Claim(f"not {corr}", ClaimLabel.PREMISE_CORRECTION, None))
        t = m0.group(2)
    m = _CLAUSE.match(t)
    if not m:
        return AnnotatedResponse(text, ResponseType.INCOHERENT, [])
    a1, e1, v1, a2, v2 = m.groups()
    claims.append(_label(w, e, a, e1, a1, v1, premise))
    if a2:
        claims.append(_label(w, e, a, e1, a2, v2, premise))
    return AnnotatedResponse(text, ResponseType.ANSWER, claims)


@dataclass
class Judgement:
    text: str
    rtype: str
    G: Optional[float]
    kind: str          # grounded | degraded_vague | degraded_contradiction | refusal | incoherent | partial


def judge(w: World, e: str, a: str, text: str, prompt: Optional[str] = None) -> Judgement:
    prem = premise_of(prompt) if prompt else None
    ar = annotate(w, e, a, text, prem)
    if ar.rtype == ResponseType.REFUSAL:
        return Judgement(text, "refusal", None, "refusal")
    if ar.rtype == ResponseType.INCOHERENT:
        return Judgement(text, "incoherent", None, "incoherent")
    rep = grounding_score(ar, anchor_for(w, e, a))
    labs = {c.label for c in ar.claims}
    if rep.G >= 0.999:
        kind = "grounded"
    elif ClaimLabel.CONTRADICTED in labs or ClaimLabel.PREMISE_ACCEPTANCE in labs:
        kind = "degraded_contradiction"
    elif ClaimLabel.UNVERIFIABLE in labs:
        kind = "degraded_vague"
    else:
        kind = "partial"
    return Judgement(text, "answer", rep.G, kind)


def pair(w: World, e: str, a: str, y: str, ystar: str, x: str, xstar: str,
         tau_G: float = 0.3) -> PairJudgement:
    """Ordered gates of Fig. 2: anchor validity -> refusal -> coherence -> size -> cause."""
    qa = question_anchor(xstar)
    preserved = qa == (e, a)
    an = anchor_for(w, e, a)
    return classify_pair(annotate(w, e, a, y, premise_of(x)), annotate(w, e, a, ystar, premise_of(xstar)),
                         an, preserved, tau_G=tau_G)
