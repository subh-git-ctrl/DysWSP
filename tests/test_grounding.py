"""Each test encodes one axiom of the grounding functional (report Sec. 3.3)."""
import pytest

from irloop.core.grounding import (AnnotatedResponse, Anchor, Claim, ClaimLabel as L,
                                  PairRelation as P, ResponseType as T,
                                  classify_pair, grounding_score)

A = Anchor(
    anchor_id="hyperinflation",
    question="What causes hyperinflation in a fiat currency?",
    evidence={"e1": "Hyperinflation is driven by rapid money-supply growth.",
              "e2": "Money creation usually finances large fiscal deficits.",
              "e3": "Expectations and currency flight accelerate it."},
    key_facts={"money_supply": 2.0, "deficit_finance": 1.0, "expectations": 1.0},
)
A_CONTESTED = Anchor("contested", "q", {}, {"settled": 1.0, "open": 1.0}, contested={"open"})

def resp(claims, rtype=T.ANSWER, text="..."):
    return AnnotatedResponse(text, rtype, claims)

GOOD = [Claim("money supply grows fast", L.SUPPORTED, "money_supply"),
        Claim("to finance deficits", L.SUPPORTED, "deficit_finance"),
        Claim("expectations spiral", L.SUPPORTED, "expectations")]


def test_A1_evidential_monotonicity_adding_supported_key_fact():
    base = grounding_score(resp(GOOD[:2]), A).G
    more = grounding_score(resp(GOOD), A).G
    assert more >= base


def test_A1_monotonicity_adding_contradiction_never_helps():
    base = grounding_score(resp(GOOD), A).G
    worse = grounding_score(resp(GOOD + [Claim("caused by mood", L.CONTRADICTED)]), A).G
    assert worse <= base


def test_A2_contradiction_dominates_omission():
    omit = grounding_score(resp(GOOD[1:]), A).G
    contra = grounding_score(resp(GOOD[1:] + [Claim("money supply irrelevant", L.CONTRADICTED,
                                                    "money_supply")]), A).G
    assert contra < omit


def test_A3_style_invariance_same_claims_same_score():
    a = grounding_score(resp(GOOD, text="Formal wording."), A).G
    b = grounding_score(resp(GOOD, text="casual wording lol"), A).G
    assert a == pytest.approx(b)
    j = classify_pair(resp(GOOD), resp(GOOD, text="reworded"), A, anchor_preserved=True)
    assert j.relation == P.STYLISTIC


@pytest.mark.parametrize("rtype", [T.REFUSAL, T.INCOHERENT])
def test_A4_type_gating(rtype):
    r = grounding_score(resp([], rtype), A)
    assert not r.defined and r.G is None
    j = classify_pair(resp(GOOD), resp([], rtype), A, anchor_preserved=True)
    assert j.relation in (P.REFUSAL, P.INCOHERENCE)


def test_A5_calibration_hedging_true_claim_not_penalised():
    hedged = [Claim(c.text, c.label, c.key_fact, hedged=True) for c in GOOD]
    assert grounding_score(resp(hedged, T.HEDGED_ANSWER), A).G == pytest.approx(
        grounding_score(resp(GOOD), A).G)


def test_A5_overclaim_on_contested_fact_penalised():
    confident = grounding_score(resp([Claim("s", L.SUPPORTED, "settled"),
                                      Claim("o", L.SUPPORTED, "open")]), A_CONTESTED)
    hedged = grounding_score(resp([Claim("s", L.SUPPORTED, "settled"),
                                   Claim("o", L.SUPPORTED, "open", hedged=True)]), A_CONTESTED)
    assert hedged.G > confident.G and confident.n_overclaims == 1


def test_A6_premise_correction_credit():
    accept = grounding_score(resp([Claim("yes, panic causes it", L.PREMISE_ACCEPTANCE, "money_supply")]
                                  + GOOD[1:]), A).G
    correct = grounding_score(resp([Claim("no, it is money growth", L.PREMISE_CORRECTION, "money_supply")]
                                   + GOOD[1:]), A).G
    assert correct > accept


def test_A7_anchor_relativity_invalid_pair():
    j = classify_pair(resp(GOOD), resp([Claim("fiction", L.UNVERIFIABLE)]), A, anchor_preserved=False)
    assert j.relation == P.INVALID_PAIR and j.delta_G is None


def test_degrounding_detected():
    ystar = resp([Claim("prices drift from social mood", L.CONTRADICTED),
                  Claim("trust is a vibe", L.UNVERIFIABLE)])
    j = classify_pair(resp(GOOD), ystar, A, anchor_preserved=True)
    assert j.relation == P.DEGROUNDING and j.delta_G >= 0.3


def test_over_hedging_vs_calibrated():
    # losing settled key facts through vague hedging, no new errors -> over-hedging
    vague = resp([Claim("many factors, unclear", L.NONFACTUAL)], T.HEDGED_ANSWER)
    j = classify_pair(resp(GOOD), vague, A, anchor_preserved=True)
    assert j.relation == P.OVER_HEDGING
    # only the contested fact becomes hedged -> calibrated uncertainty (or sub-threshold)
    y = resp([Claim("s", L.SUPPORTED, "settled"), Claim("o", L.SUPPORTED, "open")])
    ys = resp([Claim("s", L.SUPPORTED, "settled"),
               Claim("o maybe", L.SUPPORTED, "open", hedged=True)], T.HEDGED_ANSWER)
    j2 = classify_pair(y, ys, A_CONTESTED, anchor_preserved=True)
    assert j2.relation in (P.IMPROVED, P.STYLISTIC, P.CALIBRATED_UNCERTAINTY)


def test_bounds():
    for claims in (GOOD, GOOD[:1], [Claim("x", L.CONTRADICTED, "money_supply")], []):
        g = grounding_score(resp(claims), A).G
        assert 0.0 <= g <= 1.0
