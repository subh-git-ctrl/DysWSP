"""Subgroup 1 -> Subgroup 2 handoff record H_{1->2} (Person 1-3 joint).

Status: IMPLEMENTED AND UNIT-TESTED (tests/test_handoff.py).

    H_{1->2} = (x, x*, z*, F ; l, t, F_fam, rubric_evidence, controls)

plus the extra metadata the subgroup agreed to carry: uncertainty notes,
reachability level, evidence level, replay statistics, model/SAE identifiers
and seeds. Validation enforces the epistemic guardrails of the style guide:
F is always a CANDIDATE feature set; no causal claim may be asserted by S1.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

FAMILIES = {"RH", "UP", "EA", "ANF", "OTHER"}
REACHABILITY = {"R0", "R1", "R2", "R3"}
# E0 hypothesis | E1 behaviour reproduced | E2 latent co-variation (correlational)
# E3 sufficiency under intervention (steering reproduces the drop)
# E4 necessity via interchange intervention -- reserved for Subgroup 2.
EVIDENCE_LEVELS = {"E0", "E1", "E2", "E3"}
CONTROL_IDS = {"C1_isotropic", "C2_natural_direction", "C3_feature_shuffle",
               "C4_destructive", "C5_dose_response", "C6_specificity",
               "C7_plausibility", "C8_blinded_behaviour", "C9_family_matched"}


@dataclass
class ControlOutcome:
    control_id: str
    passed: bool
    statistic: Optional[float]
    note: str = ""


@dataclass
class Handoff12:
    # core tuple
    x: str
    x_star: str
    z_star_ref: str                 # path/hash of the stored latent tensor (not inlined)
    F: List[str]                    # candidate feature ids, e.g. "gemmascope-l20-16k/1234"
    # location
    model_id: str
    sae_id: Optional[str]
    layer: int                      # l in 1..N_L
    token_position: str             # t: e.g. "final_prompt_token", "subject_last_token"
    # labels and evidence
    family: str                     # F_fam
    rubric_evidence: Dict           # G(y|x), G(y*|x*), dG CI, rater agreement, adjudication status
    controls: List[ControlOutcome]
    reachability: str
    evidence_level: str
    uncertainty_notes: List[str]
    seeds: List[int] = field(default_factory=list)
    F_status: str = "candidate"     # must stay 'candidate'
    causal_claim: bool = False      # must stay False for S1
    paraphrase_set: List[str] = field(default_factory=list)   # contributes to D_fail
    preservation_controls: List[str] = field(default_factory=list)  # contributes to D_pres

    def validate(self) -> List[str]:
        errs = []
        if not self.x or not self.x_star:
            errs.append("x and x* must be non-empty")
        if self.family not in FAMILIES:
            errs.append(f"family must be one of {sorted(FAMILIES)}")
        if self.reachability not in REACHABILITY:
            errs.append("reachability must be R0..R3")
        if self.evidence_level not in EVIDENCE_LEVELS:
            errs.append("evidence_level must be E0..E3 (E4 is Subgroup 2's job)")
        if self.layer < 1:
            errs.append("layer index l starts at 1")
        if self.F_status != "candidate":
            errs.append("F must be labelled 'candidate' (style guide guardrail)")
        if self.causal_claim:
            errs.append("Subgroup 1 may not assert a causal claim")
        for c in self.controls:
            if c.control_id not in CONTROL_IDS:
                errs.append(f"unknown control id {c.control_id}")
        required = {"G_x", "G_xstar", "dG_ci", "agreement", "adjudication"}
        missing = required - set(self.rubric_evidence)
        if missing:
            errs.append(f"rubric_evidence missing {sorted(missing)}")
        if self.reachability != "R0" and not self.paraphrase_set:
            errs.append("a reachable blind spot must ship paraphrases for D_fail")
        if not self.uncertainty_notes:
            errs.append("at least one uncertainty note is required")
        return errs

    def to_json(self) -> str:
        errs = self.validate()
        if errs:
            raise ValueError("; ".join(errs))
        return json.dumps(asdict(self), indent=2)

    @staticmethod
    def from_json(s: str) -> "Handoff12":
        d = json.loads(s)
        d["controls"] = [ControlOutcome(**c) for c in d["controls"]]
        return Handoff12(**d)
