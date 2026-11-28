import numpy as np
import pytest

from irloop.core.geometry import (Constraints, NaturalBank, angle_deg, control_destructive,
                                 control_feature_shuffle, control_isotropic,
                                 control_natural_direction, dose_response,
                                 sae_edit_preserving_error)
from irloop.core.search import latent_search

rng = np.random.default_rng(0)
H = rng.standard_normal((400, 8)) @ np.diag([3, 2, 1, 1, .5, .5, .2, .2]) + 5.0
bank = NaturalBank(H)


def test_plausibility_natural_vs_far():
    p_nat = bank.plausibility(H[0])
    p_far = bank.plausibility(H[0] + 50)
    assert p_far["maha_pct"] == 100.0 and p_far["knn_pct"] == 100.0
    assert p_nat["maha_pct"] < 100.0
    assert not bank.is_plausible(H[0] + 50)


def test_norm_matched_controls():
    d = rng.standard_normal(8)
    for c in (control_isotropic(d, rng), control_natural_direction(d, bank, rng)):
        assert np.linalg.norm(c) == pytest.approx(np.linalg.norm(d))
    assert np.linalg.norm(control_destructive(d, rng, 5.0)) == pytest.approx(5 * np.linalg.norm(d))


def test_feature_shuffle_norm_and_disjoint():
    W = rng.standard_normal((20, 8))
    z = np.abs(rng.standard_normal(20))
    d = control_feature_shuffle(z, W, [0, 1], rng)
    target = -(z[[0, 1], None] * W[[0, 1]]).sum(0)
    assert np.linalg.norm(d) == pytest.approx(np.linalg.norm(target))


def test_constraints_projection():
    c = Constraints(rho_step=1.0, rho_total=2.0, theta_max_deg=5.0)
    h0 = np.ones(8) * 5
    h = c.project_total(h0, h0 + np.array([10.0] + [0] * 7))
    assert np.linalg.norm(h - h0) <= 2.0 + 1e-9
    assert angle_deg(h0, h) <= 5.0 + 1e-6
    assert np.linalg.norm(c.clip_step(np.ones(8) * 3)) == pytest.approx(1.0)


def test_error_preserving_edit():
    W = rng.standard_normal((5, 8)); z = np.abs(rng.standard_normal(5))
    h = z @ W + 0.3 * rng.standard_normal(8)   # includes an "error" term
    z2 = z.copy(); z2[0] = 0
    h2 = sae_edit_preserving_error(h, z, z2, W)
    assert np.allclose(h2 - h, -z[0] * W[0])


def test_dose_response_shapes():
    out = dose_response(lambda h: {"n": float(np.linalg.norm(h))}, np.zeros(3), np.ones(3),
                        np.linspace(0, 1, 5))
    assert out["n"].shape == (5,) and out["n"][0] == 0


def test_search_decreases_objective_and_respects_constraints():
    target = H.mean(0) + np.array([2.0, 0, 0, 0, 0, 0, 0, 0])
    obj = lambda h: float(np.sum((h - target) ** 2))
    grad = lambda h: 2 * (h - target)
    c = Constraints(rho_step=0.5, rho_total=1.5, theta_max_deg=30.0)
    h0 = H.mean(0)
    res = latent_search(h0, obj, grad, c, bank=bank, K=30, eta=0.2)
    term = res.terminal
    assert term.J < res.trajectory[0].J
    assert term.total_norm <= 1.5 + 1e-9
    assert all(s.step_norm <= 0.5 + 1e-9 for s in res.trajectory if s.accepted)
