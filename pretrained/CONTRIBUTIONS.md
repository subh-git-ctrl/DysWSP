# Planned contributions

| Person | Responsibility | Owned modules | Planned tests and inspectable outputs |
| --- | --- | --- | --- |
| 1 | Grounding axioms, controlled dataset and operational failure scoring | `discovery/axioms.py`, `discovery/scoring.py`, `data/` real dataset | Family-split and scored-case checks; versioned prompt records and per-case failure evidence |
| 2 | Hidden states, sparse autoencoder, bounded feature search, manifold and reconstruction constraints | `discovery/latent.py` | Selected-layer shape and budget tests; activation cache, SAE metadata, distances and feature candidates |
| 3 | Antecedent recovery, reconstruction checks and prompt-family equivalence evidence | `discovery/antecedents.py` | Recovery and matched-control tests; prompt candidates, reconstruction scores and discovery handoff |
| 4 | Screen components, ablate activations and localize causal effects | `repair/localize.py` | Ablation reversal and control tests; component rankings and intervention evidence |
| 5 | Map causal evidence to WSP-inspired targeted edits and auditable edit programs | `repair/edit.py` | Parameter targeting and exact delta tests; edit programs, deltas and edited checkpoint |
| 6 | Constrain edit size, check preservation, accept or roll back edits | `repair/acceptance.py` | Threshold and rollback tests; acceptance decisions, restoration hashes and repair handoff |
| 7, Parth | Behavioral validity, four rubric axes, antecedent equivalence and matched controls | `evaluation/rubric.py` | Boundary and control tests; item scores, rationales and rubric calibration |
| 8, Kishore | Targeted and held-out repair, preservation, equal-budget re-audit and migration | `evaluation/audit.py` | Paired-case and budget tests; before/after scores, search traces and audit handoff |
| 9, Romir | Frozen protocol, no-edit and matched-random baselines, statistics, reproducibility and literature limitations | `evaluation/protocol.py`, `docs/protocol.md` | Baseline-matching and repeatability tests; frozen settings, paired summaries and limitations |
