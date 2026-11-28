import numpy as np

from irloop.core.recovery import (Candidate, SuccessCriteria, delta_alignment, feature_match,
                                 filter_cascade, pareto_front, reachability_level, replay)


def test_delta_alignment():
    hx = np.zeros(3)
    assert delta_alignment(hx, np.array([1., 0, 0]), np.array([2., 0, 0])) == 1.0
    assert delta_alignment(hx, np.array([0., 1, 0]), np.array([2., 0, 0])) == 0.0


def test_feature_match():
    zx = np.array([1.0, 1.0, 1.0]); zc = np.array([0.2, 0.1, 0.95])
    assert feature_match(zx, zc, [0, 1], [2]) == 1.0
    assert feature_match(zx, np.array([1.2, 0.1, 0.2]), [0, 1], [2]) == 1 / 3


def test_pareto_and_cascade():
    a = Candidate("a", "UP", "t", nll_ref=2.0, latent_alignment=0.8, anchor_preserved=True)
    b = Candidate("b", "UP", "t", nll_ref=3.0, latent_alignment=0.5, anchor_preserved=True)  # dominated
    c = Candidate("c", "UP", "t", nll_ref=1.0, latent_alignment=0.3, anchor_preserved=True)
    d = Candidate("d", "UP", "t", nll_ref=9.0, latent_alignment=0.99, anchor_preserved=True)  # not fluent
    e = Candidate("e", "UP", "t", nll_ref=1.0, latent_alignment=0.9, anchor_preserved=False)  # anchor drift
    front = pareto_front([a, b, c])
    assert b not in front and a in front and c in front
    kept = filter_cascade([a, b, c, d, e], SuccessCriteria())
    assert d not in kept and e not in kept


def _mock(degrade_prob, seed_base=0):
    def sample_fn(prompt, seed):
        rng = np.random.default_rng(seed + (1000 if "*" in prompt else 0))
        return "bad" if ("*" in prompt and rng.random() < degrade_prob) else "good"

    def judge_fn(y, ys):
        if ys == "bad":
            return {"relation": "factual_degradation", "dG": 0.6}
        return {"relation": "stylistic_or_no_change", "dG": 0.0}
    return sample_fn, judge_fn


def test_replay_and_success_levels():
    s, j = _mock(0.9)
    r = replay(s, j, "x", "x*", n=40)
    assert r.reproduction_rate > 0.7 and r.ci_low > 0.3
    c = Candidate("x*", "UP", "llm_rewrite", nll_ref=2.0, anchor_preserved=True,
                  human_plausibility=4.2, robustness=0.8, replay=r)
    crit = SuccessCriteria()
    passed = crit.evaluate(c, control_dG_ci_high=0.05)
    assert passed["reproduction"] and passed["beats_control"]
    assert reachability_level(c, crit) == "R2"
    assert reachability_level(c, crit, found_in_corpus=True) == "R3"
    # internal similarity alone is never enough: weak replay -> R0
    s2, j2 = _mock(0.1)
    c2 = Candidate("x*", "UP", "epo", nll_ref=2.0, anchor_preserved=True, latent_alignment=0.99,
                   human_plausibility=4.5, robustness=0.9, replay=replay(s2, j2, "x", "x*", n=40))
    crit.evaluate(c2, control_dG_ci_high=0.05)
    assert reachability_level(c2, crit) == "R0"
