import pytest

from irloop.core.rubric import Rating, adjudicate, cohen_kappa, krippendorff_alpha


def test_kappa_perfect_and_chance():
    assert cohen_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)
    assert cohen_kappa(list("abab"), list("aabb")) == pytest.approx(0.0)


def test_alpha_nominal_perfect():
    assert krippendorff_alpha([[1, 1], [2, 2], [3, 3]]) == pytest.approx(1.0)


def test_alpha_known_value():
    # Classic textbook example (Krippendorff): 2 raters, nominal
    a = [1, 2, 3, 3, 2, 1, 4, 1, 2, None]
    b = [1, 2, 3, 3, 2, 2, 4, 1, 2, 5]
    units = [[x, y] for x, y in zip(a, b)]
    val = krippendorff_alpha(units, "nominal")
    assert 0.75 < val < 0.9


def test_alpha_interval_disagreement_lower():
    close = krippendorff_alpha([[0.9, 0.85], [0.3, 0.35], [0.6, 0.62]], "interval")
    far = krippendorff_alpha([[0.9, 0.2], [0.3, 0.8], [0.6, 0.1]], "interval")
    assert close > far


def R(rel, gx=0.9, gs=0.3, who="r"):
    return Rating(who, rel, gx, gs, {})


def test_adjudication_paths():
    assert adjudicate([R("factual_degradation"), R("factual_degradation", 0.85, 0.35)]).status == "agreed"
    assert adjudicate([R("factual_degradation"), R("refusal")]).status == "contested"
    assert adjudicate([R("factual_degradation"), R("refusal"),
                       R("factual_degradation", 0.88, 0.32)]).status == "adjudicated"
    assert adjudicate([R("factual_degradation", 0.9, 0.1), R("factual_degradation", 0.9, 0.6)]).status == "contested"
