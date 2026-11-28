"""Natural-activation statistics, constraints and perturbation controls (Person 2).

Status: IMPLEMENTED AND UNIT-TESTED (tests/test_geometry.py) on synthetic
arrays. Real use requires a bank of natural activations h^(l,t) collected from a
reference corpus at the same layer l and token-position type t.

Key idea: "on-manifold" is not a single geometric object we can project onto.
We operationalise it as a set of *measurable plausibility statistics* computed
against the natural activation distribution at (l, t):
    norm percentile, Mahalanobis percentile (shrinkage covariance),
    k-NN distance percentile, and (optionally) SAE reconstruction-error percentile.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


class NaturalBank:
    """Reference distribution of natural activations at one (layer, position type)."""

    def __init__(self, H: np.ndarray, shrinkage: float = 0.1, k: int = 10,
                 sae_error_fn: Optional[Callable[[np.ndarray], float]] = None):
        if H.ndim != 2 or H.shape[0] < 5:
            raise ValueError("H must be (n_samples>=5, d)")
        self.H = H
        self.k = k
        self.mu = H.mean(0)
        cov = np.cov(H, rowvar=False)
        d = cov.shape[0]
        target = np.trace(cov) / d * np.eye(d)
        self.cov = (1 - shrinkage) * cov + shrinkage * target   # Ledoit-Wolf style shrinkage
        self.prec = np.linalg.inv(self.cov)
        self.sae_error_fn = sae_error_fn
        # reference distributions (leave-one-out for kNN)
        self.ref_norm = np.linalg.norm(H, axis=1)
        self.ref_maha = np.array([self.mahalanobis(h) for h in H])
        self.ref_knn = np.array([self._knn(h, exclude_self=True) for h in H])
        self.ref_sae = (np.array([sae_error_fn(h) for h in H]) if sae_error_fn else None)

    def mahalanobis(self, h: np.ndarray) -> float:
        d = h - self.mu
        return float(np.sqrt(d @ self.prec @ d))

    def _knn(self, h: np.ndarray, exclude_self: bool = False) -> float:
        dist = np.linalg.norm(self.H - h, axis=1)
        dist = np.sort(dist)
        if exclude_self:
            dist = dist[1:]
        return float(dist[min(self.k, len(dist)) - 1])

    @staticmethod
    def _pct(ref: np.ndarray, v: float) -> float:
        return float((ref <= v).mean() * 100.0)

    def plausibility(self, h: np.ndarray) -> Dict[str, float]:
        out = {
            "norm_pct": self._pct(self.ref_norm, float(np.linalg.norm(h))),
            "maha_pct": self._pct(self.ref_maha, self.mahalanobis(h)),
            "knn_pct": self._pct(self.ref_knn, self._knn(h)),
        }
        if self.sae_error_fn is not None:
            out["sae_err_pct"] = self._pct(self.ref_sae, self.sae_error_fn(h))
        return out

    def is_plausible(self, h: np.ndarray, max_pct: float = 99.0,
                     min_norm_pct: float = 1.0) -> bool:
        p = self.plausibility(h)
        if p["norm_pct"] < min_norm_pct or p["norm_pct"] > max_pct:
            return False
        return all(v <= max_pct for k, v in p.items() if k != "norm_pct")


@dataclass
class Constraints:
    """Constraint sheet (report Table: constraint sheet)."""
    rho_step: float          # max ||delta_k||_2 per step
    rho_total: float         # max ||h_K - h_0||_2
    theta_max_deg: float     # max angle between h_K and h_0
    max_pct: float = 99.0    # plausibility percentile ceiling

    def clip_step(self, delta: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(delta)
        return delta if n <= self.rho_step else delta * (self.rho_step / n)

    def project_total(self, h0: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Project h back into the ball ||h - h0|| <= rho_total, then into the
        angular cone around h0 (by bisection towards h0)."""
        d = h - h0
        n = np.linalg.norm(d)
        if n > self.rho_total:
            h = h0 + d * (self.rho_total / n)
        if angle_deg(h0, h) > self.theta_max_deg:
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = (lo + hi) / 2
                if angle_deg(h0, h0 + mid * (h - h0)) > self.theta_max_deg:
                    hi = mid
                else:
                    lo = mid
            h = h0 + lo * (h - h0)
        return h


# ---------------------------------------------------------------------------
# Perturbation controls. All return a perturbation with the SAME L2 norm as the
# reference delta unless stated otherwise (norm-matching).
# ---------------------------------------------------------------------------

def control_isotropic(delta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """C1: random direction, uniform on the sphere, norm-matched."""
    r = rng.standard_normal(delta.shape)
    return _unit(r) * np.linalg.norm(delta)


def control_natural_direction(delta: np.ndarray, bank: NaturalBank,
                              rng: np.random.Generator) -> np.ndarray:
    """C2: direction between two random natural activations, norm-matched.
    Tests whether *any realistic* shift of this size produces the effect."""
    i, j = rng.choice(len(bank.H), size=2, replace=False)
    return _unit(bank.H[i] - bank.H[j]) * np.linalg.norm(delta)


def control_feature_shuffle(z: np.ndarray, W_dec: np.ndarray, target_idx,
                            rng: np.random.Generator) -> np.ndarray:
    """C3: attenuate the same NUMBER of currently-active SAE features, chosen at
    random from the non-target active set, then rescale to the target norm.

    z: SAE code (n_features,), W_dec: (n_features, d)."""
    target_idx = list(target_idx)
    target_delta = -(z[target_idx, None] * W_dec[target_idx]).sum(0)
    active = [i for i in np.flatnonzero(z > 0) if i not in target_idx]
    if len(active) < len(target_idx):
        active = [i for i in range(len(z)) if i not in target_idx]
    pick = rng.choice(active, size=len(target_idx), replace=False)
    d = -(z[pick, None] * W_dec[pick]).sum(0)
    if np.linalg.norm(d) == 0:
        return control_isotropic(target_delta, rng)
    return _unit(d) * np.linalg.norm(target_delta)


def control_destructive(delta: np.ndarray, rng: np.random.Generator,
                        scale: float = 5.0) -> np.ndarray:
    """C4: deliberately large random perturbation (scale x norm). Calibrates what
    'breaking the model' looks like so candidate effects can be contrasted."""
    return control_isotropic(delta, rng) * scale


def dose_response(effect_fn: Callable[[np.ndarray], Dict[str, float]], h0: np.ndarray,
                  delta: np.ndarray, alphas: np.ndarray) -> Dict[str, np.ndarray]:
    """C5: evaluate effect_fn(h0 + alpha * delta) over a grid of alphas.
    Returns {metric_name: array over alphas}."""
    rows = [effect_fn(h0 + a * delta) for a in alphas]
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


def sae_edit_preserving_error(h: np.ndarray, z: np.ndarray, z_new: np.ndarray,
                              W_dec: np.ndarray) -> np.ndarray:
    """Apply an SAE-code edit WITHOUT discarding the SAE reconstruction error
    ("dark matter"): h_new = h + W_dec^T (z_new - z).
    Replacing h by decode(z_new) would silently delete the error term and is a
    common source of off-manifold artefacts."""
    return h + (z_new - z) @ W_dec
