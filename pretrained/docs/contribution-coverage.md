# Contribution coverage

All nine software responsibilities ran in the combined synthetic chain or their subgroup tests. The pretrained pilot exercised the subset made eligible by the observed development data.

| Person | Algorithm and source | Test coverage | Real pilot output | Planned formal output | Limitation |
| --- | --- | --- | --- | --- | --- |
| 1 | Controlled axioms, contrast families, split and exact scoring in `discovery/axioms.py`, `scoring.py` | `test_discovery.py`, `test_pipeline.py` | 35 frozen cases, 9 development responses, outcome plot | Family-disjoint controlled dataset and generation evidence | Template and exact-format sensitivity |
| 2 | Token hooks, SAE and projected search in `models/adapter.py`, `discovery/backend.py`, `latent.py` | `test_discovery.py`, `test_foundation.py` | 9 actual activations, 80 SAE steps, two development-only rejected proxy steps | 3 selected sites, training metadata, feature traces | Single token per sampled prompt, weak geometric proxies |
| 3 | Frozen antecedent candidates in `discovery/antecedents.py`, `run.py` | `test_discovery.py`, `test_pipeline.py` | Eligibility search ran, zero eligible attempts and null outcome | Matched controls, reconstruction and recovered handoff if eligible | Fixed paraphrase set and strict repeated wrong-answer criterion |
| 4 | Causal screen, ablation and bidirectional interchange in `repair/localize.py`, `scoring.py` | `test_repair.py` | Three layer-15 sites in the mechanics probe, all inconclusive | Causal rankings with target and reverse-control effects | Local expected-answer probability proxy |
| 5 | Validated scale and low-rank programs in `repair/edit.py`, `checkpoint.py` | `test_repair.py`, `test_pipeline.py` | Temporary MLP scale in the mechanics probe | Selected program and exact delta recipe if accepted | Deterministic heuristic, external proposal provenance required |
| 6 | Magnitude, preservation, rollback in `repair/acceptance.py`, `run.py` | `test_repair.py`, `test_pipeline.py` | Exact rollback and development control scores in the mechanics probe | Acceptance record and reproducible edited checkpoint | Primary acceptance was blocked in the pilot |
| 7 · Parth | Rubric, missingness, equivalence and control alignment in `evaluation/rubric.py` | `test_evaluation.py`, `test_pipeline.py` | Development behavior proxies, no eligible equivalence comparison | Rubric by case and family with optional adjudicated human ratings | Normative sensitivity unmeasured on pilot tasks |
| 8 · Kishore | Paired outcomes, equal-budget audit, migration in `evaluation/audit.py`, `run.py` | `test_evaluation.py`, `test_pipeline.py` | Primary paired and migration outcomes undefined | Targeted, held-out, preservation and migration comparisons | Migration depends on comparable search and verified lineage |
| 9 · Romir | Frozen protocol, baselines and statistics in `evaluation/protocol.py`, `predictions.py`, `statistics.py` | `test_evaluation.py`, `test_pipeline.py` | Frozen input/measurement lineage, no pretrained intervention comparison | Four matched arms, uncertainty and reproducibility artifacts | Single random draw, small family counts and complete-case uncertainty |

## Phase 4B observed coverage

| Person | Observed Phase 4B execution | Conditional or unmeasured |
| --- | --- | --- |
| 1 | 68 distinct development texts across prompt formats and diagnostic variants, scored with explicit ambiguity | Formal held-out evaluation |
| 2 | Three genuine SAEs, reserved development reconstruction checks and eighteen diagnostic latent proposals | Primary search gated by controls |
| 3 | Eight bounded text-space variants, three repeated wrong answers on one case | No valid recovered antecedent or matched behavioral and representation evidence |
| 4 | Eighteen site-by-case screens with ablation, both interchange directions and exact baseline restoration | All specificity values negative |
| 5 | Coding-assistant reviewed scale and directional targets against observed tensor-role and intervention evidence | No eligible executable program |
| 6 | Applied frozen proposal gate and verified intervention cleanup and baseline restoration | Weight acceptance and rollback not invoked in 4B. Phase 4 had a reversible mechanics check. |
| 7 · Parth | Deterministic controlled answer grammar, response diagnosis, ambiguity and control audit | Formal antecedent equivalence and normative ratings |
| 8 · Kishore | Recorded failure signatures and enforced blocked paired and migration outcomes | No genuine paired edit effects or matched post-edit audit |
| 9 · Romir | Frozen config, cap comparison, exposure lineage, separate likelihood endpoint and reproducibility tests | No real unchanged vs edited or random-edit comparisons and no paired certainty estimate |

## Phase 4C final bounded coverage

All nine members’ implementation and synthetic test coverage remains as above. The following observations use the pretrained checkpoint.

| Person | Executed on pretrained evidence | Positive observation | Negative, inconclusive or undefined |
| --- | --- | --- | --- |
| 1 | Generated and scored the fixed 32-case two-endpoint panel | Eight supported free-text controls passed | No complete contrast group |
| 2 | Applied the prospective eligibility gate using prior SAE evidence | Phase 4B reconstruction and diagnostic geometry remain reproducible evidence | Phase 4C primary search gated before SAE fitting or proposals |
| 3 | Checked wording stability and identical wrong answers | Four closed-choice pairs were stable | No eligible antecedent. A-position bias limits interpretation. |
| 4 | Enforced causal gate on prospective controls | Explicit eligibility accounting | No new qualified causal screen. Earlier diagnostic specificity was negative. |
| 5 | Applied one declared attenuation and one norm-matched random direction as controls | Real tensor changes with recorded hashes and magnitudes | Targeted program not justified or accepted |
| 6 | Checked caps and restored both perturbed weights exactly | Verified rollback after real-model generation | Capability outcomes were ungraded. No repair acceptance trial. |
| 7 · Parth | Recorded free-text judgments, known grammar limitation, matched controls and rubric proxies | Genuine supported controls and explicit ambiguity | No validated antecedent. Normative ratings remain unmeasured. |
| 8 · Kishore | Paired all sensitivity responses, checked capabilities and ran a matched fixed wording audit | Complete comparison pipeline on genuine evidence | No behavioral changes, capability rates undefined, no verified latent migration |
| 9 · Romir | Ran independent unchanged and matched-random baselines, frozen gate and paired statistics | Exact unchanged-model reproduction and verified random magnitude | Only three complete pairs. No reliable population-level effect estimate. |
