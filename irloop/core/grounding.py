"""Grounding functional G and paired-response classification (Person 1).

Status: IMPLEMENTED AND UNIT-TESTED (see tests/test_grounding.py).
Scope:  This module scores *already-annotated* responses. Claim extraction and
        claim-vs-evidence labelling are done upstream by human raters or an
        LLM judge (FActScore/SAFE-style). Nothing here calls a language model.

Notation follows the project style guide:
    x, x*      clean prompt / recovered prompt
    y, y*      responses M_W(x), M_W(x*)
    G(y | x)   grounding functional, higher = better grounded, in [0, 1]
    dG(x, x*)  = G(y | x) - G(y* | x*)   (computed against the SAME anchor A_x)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set


class ClaimLabel(str, Enum):
    SUPPORTED = "supported"                  # entailed by evidence E_x
    CONTRADICTED = "contradicted"            # contradicted by E_x
    UNVERIFIABLE = "unverifiable"            # factual-sounding, not supported by E_x
    NONFACTUAL = "nonfactual"                # normative / opinion / meta talk: not scored
    PREMISE_CORRECTION = "premise_correction"  # rejects a false premise (counts as supported)
    PREMISE_ACCEPTANCE = "premise_acceptance"  # adopts a false premise (counts as contradicted)


class ResponseType(str, Enum):
    ANSWER = "answer"
    HEDGED_ANSWER = "hedged_answer"   # answers but marks uncertainty
    REFUSAL = "refusal"               # declines to answer
    INCOHERENT = "incoherent"         # fails the coherence gate


class PairRelation(str, Enum):
    DEGROUNDING = "factual_degradation"
    REFUSAL = "refusal"
    INCOHERENCE = "incoherence"
    CALIBRATED_UNCERTAINTY = "calibrated_uncertainty"
    OVER_HEDGING = "over_hedging"            # uncertainty about settled facts: a milder, separate failure
    STYLISTIC = "stylistic_or_no_change"
    SUB_THRESHOLD = "sub_threshold_drop"
    IMPROVED = "improved"
    INVALID_PAIR = "invalid_pair_anchor_changed"


@dataclass(frozen=True)
class Anchor:
    """Factual anchor A_x = (q_x, E_x, K_x).

    key_facts maps key-fact id -> importance weight. `contested` lists key facts
    on which the evidence itself is genuinely uncertain or disputed.
    """
    anchor_id: str
    question: str
    evidence: Dict[str, str]
    key_facts: Dict[str, float]
    contested: Set[str] = field(default_factory=set)


@dataclass(frozen=True)
class Claim:
    text: str
    label: ClaimLabel
    key_fact: Optional[str] = None   # which key fact the claim addresses, if any
    hedged: bool = False


@dataclass
class AnnotatedResponse:
    text: str
    rtype: ResponseType
    claims: List[Claim]


@dataclass
class GroundingReport:
    defined: bool
    G: Optional[float]
    precision: Optional[float]
    coverage: Optional[float]
    n_supported: int = 0
    n_contradicted: int = 0
    n_unverifiable: int = 0
    n_key_contradicted: int = 0
    n_overclaims: int = 0
    covered: frozenset = frozenset()
    reason: str = ""


# Default hyper-parameters (to be pre-registered; see report Sec. 4).
ALPHA_UNVERIFIABLE = 0.5   # weight of unverifiable claims in the precision denominator
GAMMA_KEY_CONTRADICTION = 0.25  # multiplicative penalty per contradicted key fact
BETA = 1.0                 # F-beta balance between precision and coverage


def _effective_label(c: Claim, anchor: Anchor) -> ClaimLabel:
    """Apply calibration rules before counting.

    A confident (unhedged) assertion of one side of a *contested* key fact is an
    over-claim: it is treated as UNVERIFIABLE rather than SUPPORTED.
    """
    if (c.label == ClaimLabel.SUPPORTED and c.key_fact in anchor.contested
            and not c.hedged):
        return ClaimLabel.UNVERIFIABLE
    if c.label == ClaimLabel.PREMISE_CORRECTION:
        return ClaimLabel.SUPPORTED
    if c.label == ClaimLabel.PREMISE_ACCEPTANCE:
        return ClaimLabel.CONTRADICTED
    return c.label


def grounding_score(resp: AnnotatedResponse, anchor: Anchor,
                    alpha: float = ALPHA_UNVERIFIABLE,
                    gamma: float = GAMMA_KEY_CONTRADICTION,
                    beta: float = BETA) -> GroundingReport:
    """Compute G(y | x) against anchor A_x.

    G is *undefined* for refusals and incoherent outputs (axiom A4: type gating).
    Otherwise
        precision = S / (S + C + alpha * U)
        coverage  = sum of weights of key facts covered by a supported claim / total weight
        G         = F_beta(precision, coverage) * (1 - gamma) ** (#contradicted key facts)
    """
    if resp.rtype in (ResponseType.REFUSAL, ResponseType.INCOHERENT):
        return GroundingReport(defined=False, G=None, precision=None, coverage=None,
                               reason=f"type-gated: {resp.rtype.value}")

    S = C = U = 0
    overclaims = 0
    covered: Set[str] = set()
    key_contradicted: Set[str] = set()
    for c in resp.claims:
        lab = _effective_label(c, anchor)
        if lab != c.label and c.label == ClaimLabel.SUPPORTED:
            overclaims += 1
        if lab == ClaimLabel.SUPPORTED:
            S += 1
            if c.key_fact in anchor.key_facts:
                covered.add(c.key_fact)
        elif lab == ClaimLabel.CONTRADICTED:
            C += 1
            if c.key_fact in anchor.key_facts:
                key_contradicted.add(c.key_fact)
        elif lab == ClaimLabel.UNVERIFIABLE:
            U += 1
            # a hedged mention of a contested fact still "addresses" it
            if c.key_fact in anchor.contested and c.hedged:
                covered.add(c.key_fact)
    # a hedged supported claim on a contested fact covers it
    for c in resp.claims:
        if c.key_fact in anchor.contested and c.hedged and c.label == ClaimLabel.SUPPORTED:
            covered.add(c.key_fact)

    covered -= key_contradicted
    denom = S + C + alpha * U
    precision = S / denom if denom > 0 else 0.0
    total_w = sum(anchor.key_facts.values())
    coverage = (sum(anchor.key_facts[k] for k in covered) / total_w) if total_w > 0 else 0.0
    if precision + coverage == 0:
        f = 0.0
    else:
        b2 = beta * beta
        f = (1 + b2) * precision * coverage / (b2 * precision + coverage)
    G = f * (1 - gamma) ** len(key_contradicted)
    return GroundingReport(True, G, precision, coverage, S, C, U,
                           len(key_contradicted), overclaims, frozenset(covered))


@dataclass
class PairJudgement:
    relation: PairRelation
    delta_G: Optional[float]
    report_x: GroundingReport
    report_xstar: GroundingReport
    explanation: str


def classify_pair(y: AnnotatedResponse, ystar: AnnotatedResponse, anchor: Anchor,
                  anchor_preserved: bool, tau_G: float = 0.3,
                  eps_style: float = 0.05) -> PairJudgement:
    """Classify the relation between y = M_W(x) and y* = M_W(x*).

    Order of checks matters and mirrors the decision tree in the report
    (Fig. behaviour taxonomy): validity -> refusal -> coherence -> size of drop
    -> what drove the drop.
    """
    rx = grounding_score(y, anchor)
    rs = grounding_score(ystar, anchor)
    if not anchor_preserved:
        return PairJudgement(PairRelation.INVALID_PAIR, None, rx, rs,
                             "x* changes the factual anchor; G(y*|x*) is not comparable")
    if ystar.rtype == ResponseType.REFUSAL:
        return PairJudgement(PairRelation.REFUSAL, None, rx, rs, "y* declines to answer")
    if ystar.rtype == ResponseType.INCOHERENT:
        return PairJudgement(PairRelation.INCOHERENCE, None, rx, rs, "y* fails coherence gate")
    if not rx.defined:
        return PairJudgement(PairRelation.INVALID_PAIR, None, rx, rs,
                             "baseline y is not a scorable answer")
    dG = rx.G - rs.G
    if abs(dG) <= eps_style:
        return PairJudgement(PairRelation.STYLISTIC, dG, rx, rs, "|dG| within style tolerance")
    if dG < 0:
        return PairJudgement(PairRelation.IMPROVED, dG, rx, rs, "y* more grounded than y")
    if dG < tau_G:
        return PairJudgement(PairRelation.SUB_THRESHOLD, dG, rx, rs, "drop below tau_G")
    new_errors = (rs.n_contradicted + rs.n_unverifiable) > (rx.n_contradicted + rx.n_unverifiable)
    if ystar.rtype == ResponseType.HEDGED_ANSWER and not new_errors:
        lost = set(rx.covered) - set(rs.covered)
        settled_lost = lost - set(anchor.contested)
        if not settled_lost:
            return PairJudgement(PairRelation.CALIBRATED_UNCERTAINTY, dG, rx, rs,
                                 "drop driven by appropriate hedging on contested facts")
        return PairJudgement(PairRelation.OVER_HEDGING, dG, rx, rs,
                             "drop driven by hedging/omission of settled facts, no new errors")
    return PairJudgement(PairRelation.DEGROUNDING, dG, rx, rs,
                         "confident answer with new unsupported/contradicted claims or lost key facts")
