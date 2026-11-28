"""Constrained iterative latent search (Person 2).

Status: IMPLEMENTED, UNIT-TESTED on synthetic objectives (tests/test_geometry.py) and
EXECUTED on the testbed model, where `objective` and `grad` are teacher-forced
log-probabilities computed through a forward hook at (l, t) (irloop/discovery.py).

Update rule (style-guide notation, delta_k = step at iteration k):
    h_{k+1} = Proj_C( h_k + delta_k ),  delta_k = clip(-eta * grad J(h_k), rho_step)
where J is the BEHAVIOURAL grounding objective (low = de-grounded), and Proj_C
enforces the constraint sheet. Steps that leave the plausibility envelope of
the natural bank are rejected (step size halved), rather than "projected onto
the manifold", because no exact projection onto M_l is available.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .geometry import Constraints, NaturalBank, angle_deg


@dataclass
class TrajectoryStep:
    k: int
    h: np.ndarray
    J: float
    step_norm: float
    total_norm: float
    angle: float
    plausibility: dict
    accepted: bool


@dataclass
class SearchResult:
    trajectory: List[TrajectoryStep] = field(default_factory=list)

    @property
    def terminal(self) -> TrajectoryStep:
        acc = [s for s in self.trajectory if s.accepted]
        return acc[-1]


def latent_search(h0: np.ndarray, objective: Callable[[np.ndarray], float],
                  grad: Callable[[np.ndarray], np.ndarray], cons: Constraints,
                  bank: Optional[NaturalBank] = None, K: int = 50, eta: float = 0.1,
                  min_eta: float = 1e-4, tol: float = 1e-6,
                  precond: Optional[np.ndarray] = None) -> SearchResult:
    """Minimise objective(h) (e.g. supported-minus-unsupported log-prob margin).

    precond: optional positive-definite matrix P; the step becomes
    clip(-eta * P grad J). With P = covariance of the natural bank the step favours
    directions along which natural activations actually vary (testbed default; the
    plain gradient step of the proposal is precond=None)."""
    res = SearchResult()
    h = h0.copy()
    J = objective(h)
    plaus = bank.plausibility(h) if bank is not None else {}
    res.trajectory.append(TrajectoryStep(0, h.copy(), J, 0.0, 0.0, 0.0, plaus, True))
    step_eta = eta
    for k in range(1, K + 1):
        g = grad(h)
        if precond is not None:
            g = precond @ g
        delta = cons.clip_step(-step_eta * g)
        cand = cons.project_total(h0, h + delta)
        ok = bank.is_plausible(cand, cons.max_pct) if bank is not None else True
        Jc = objective(cand)
        accepted = ok and (Jc <= J + tol)
        plaus = bank.plausibility(cand) if bank is not None else {}
        res.trajectory.append(TrajectoryStep(
            k, cand.copy(), Jc, float(np.linalg.norm(cand - h)),
            float(np.linalg.norm(cand - h0)), angle_deg(h0, cand), plaus, accepted))
        if accepted:
            if abs(J - Jc) < tol:
                break
            h, J = cand, Jc
        else:
            step_eta /= 2
            if step_eta < min_eta:
                break
    return res
