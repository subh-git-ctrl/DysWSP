"""All experiment settings in one place (the frozen manifest records a copy of these).

Two profiles:
  full   (default)  - the configuration used for the reported results (~22 min on a 2-core CPU)
  quick  (IRLOOP_QUICK=1) - a smoke-test profile (~11 min on 2 cores) with smaller budgets; numbers
                            from it are NOT the reported results.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    profile: str = "full"
    results: str = os.path.join(ROOT, "results")
    world_seed: int = 0
    train_seed: int = 0
    train_steps: int = 3000
    layer: int = 3                      # l in [0.25 N_L, 0.75 N_L] = [1, 3] for N_L = 4
    precondition: bool = True           # covariance-preconditioned search step (see core/search.py)
    ablation_layers: Tuple[int, ...] = (2, 3)
    tau_G: float = 0.30                 # failure threshold on Delta G
    # replay (Person 3): n >= 20 paired samples + greedy
    n_replay: int = 20
    temperature: float = 0.7
    # latent search (Person 2)
    search_K: int = 80
    search_eta: float = 1.0      # in units of rho_step for the first step
    n_anchors_latent: int = 12          # anchors on which top-down latent search is run
    sae_features: int = 512
    sae_l1: float = 3e-3
    sae_steps: int = 3000
    # recovery budget
    n_discrete_search: int = 40         # greedy word-substitution proposals per anchor
    # localization (Person 4)
    topK: int = 6
    topK_feat: int = 4
    n_ie_samples: int = 8               # samples per IE evaluation (plus greedy)
    n_random_interchange: int = 12      # same-layer random interchange control draws
    tau_IE: float = 0.10                # minimum IE_restore for membership in C
    # repair (Persons 5-6)
    alphas: Tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0)
    max_revisions: int = 5
    eps_preserve: float = 0.05          # R3 preservation ceiling
    min_repair_gain: float = 0.5        # R2: minimum dev repair success
    b_coord: float = 2.0                # R1: |dW_ij| <= b * max|W_ij| of the edited matrix
    rho_frob: float = 0.5               # R1: ||dW||_F <= rho * ||W||_F of the edited matrix
    # audit (Persons 7-9)
    budget_B: int = 240                 # fresh-search budget (candidate prompts replayed)
    audit_seeds: Tuple[int, ...] = (11, 12, 13)
    n_audit_samples: int = 10

    def to_dict(self):
        return asdict(self)


def get_config() -> Config:
    if os.environ.get("IRLOOP_QUICK"):
        return Config(profile="quick", train_steps=1200, n_replay=20, search_K=30, n_anchors_latent=3,
                      sae_steps=800, n_discrete_search=10, n_ie_samples=4, n_random_interchange=6,
                      budget_B=80, audit_seeds=(11,), n_audit_samples=6,
                      results=os.path.join(ROOT, "results_quick"))
    return Config()
