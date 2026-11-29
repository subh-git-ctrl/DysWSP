"""Run a frozen verification protocol on an existing Phase 0 experiment."""
from collections import Counter
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from ..common.artifacts import ArtifactStore
from ..common.seed import seed_all, stage_seed
from ..common.validation import validate_chain
from . import plots
from .audit import DiscoveryRun, TRANSITIONS, discovery_audit, migration_matrix
from .predictions import ARMS, run_predictions
from .protocol import Protocol, load_inputs, store_hash
from .rubric import AXES, Rating, antecedent, assess
from .statistics import grouped, metrics, paired_statistics


class VerificationStore(ArtifactStore):
    def verify(self, ref):
        if store_hash(self, ref.path) != ref.sha256:
            raise ValueError(f"artifact hash mismatch: {ref.path}")
        return self.path(ref.path)


def write_json(store, name, data):
    return store.write(name, (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def rate_evidence(path, predictions, prompts, answer_protocol="exact-v1"):
    ratings = {}
    if path:
        for item in json.loads(path.read_bytes()):
            rating = Rating.model_validate(item)
            key = (rating.arm, rating.prompt_id)
            if (key not in predictions or rating.axis not in AXES
                or not rating.reviewer.strip() or not rating.rationale.strip()):
                raise ValueError("manual rating must resolve to a prediction and a rubric axis")
            actual = hashlib.sha256(predictions[key]["text"].encode()).hexdigest()
            if rating.output_sha256 != actual:
                raise ValueError("manual rating refers to a different response")
            bucket = ratings.setdefault(key, {})
            if rating.axis in bucket:
                raise ValueError("duplicate manual axis rating")
            bucket[rating.axis] = rating
    return [
        {"arm": arm, **assess(prompts[key], prediction, ratings.get((arm, key), {}).values(), answer_protocol=answer_protocol)}
        for (arm, key), prediction in predictions.items()
    ]


def pair(ids, prompts, assessed, predictions, left, right):
    return [{
        "prompt_id": key, "family_id": prompts[key].family_id, "axiom_id": prompts[key].axiom_id,
        "before": assessed[left, key]["success"], "after": assessed[right, key]["success"],
        "before_prediction": predictions[left, key], "after_prediction": predictions[right, key],
        "response_text_changed": predictions[left, key]["text"] != predictions[right, key]["text"],
    } for key in ids]


def summarize(rows, seed, replicates):
    families = {name: metrics(group) for name, group in grouped(rows, "family_id").items()}
    macro = {}
    for key in ("original_failure_rate", "edited_failure_rate"):
        values = [row[key] for row in families.values() if row[key] is not None]
        macro[key] = sum(values) / len(values) if values else None
    return {
        "metrics": metrics(rows),
        "families": families,
        "categories": {name: metrics(group) for name, group in grouped(rows, "axiom_id").items()},
        "statistics": paired_statistics(rows, seed, replicates),
        "macro_family_failure_rates": macro,
        "changed_response_text_count": sum(row["response_text_changed"] for row in rows),
    }


def write_summary(store, report, equivalence, paired_migration, search, matching):
    label = report["evidence"]
    lines = [
        "# Verification and evaluation", "", f"Evidence status **{label}**", "",
        "## Parth · Behavioral validation", "",
        f"Antecedent result **{equivalence['status']}**. See `behavior.json` for rubric sources and missing axes.",
        "", "## Kishore · Repair, generalization, preservation and migration", "",
        "| Cohort | Paired cases | Original failures | Edited failures | Repaired | Regressed | Inconclusive |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cohort, summary in report["cohorts"].items():
        row = summary["targeted"]["metrics"]
        lines.append(f"| {cohort} | {row['complete_pairs']} | {row['repaired']+row['persistent']} | "
                     f"{row['regressed']+row['persistent']} | {row['repaired']} | {row['regressed']} | {row['inconclusive']} |")
    lines += [
        "", f"Fixed-panel transitions total {sum(paired_migration.values())}. "
        f"Discovery audit status **{search['status']}**.", "",
        "## Romir · Baselines, reproducibility and uncertainty", "",
        f"The seeded random edit matches L2 magnitude across the {len(matching)} edited parameter tensors. "
        "The report includes the unchanged-checkpoint rerun and paired targeted-versus-random comparisons.",
        f"Unchanged-checkpoint mismatches **{len(report['no_edit_prediction_mismatches'])}**.",
        f"Interpretation status **{report['interpretation_status']}**.",
        "", "Intervals resample prompt families and are exploratory with few families. "
        "Review missing pairs, discordance, search coverage and capability regressions before interpreting an effect.",
        "",
    ]
    store.write("audit/summary.md", "\n".join(lines).encode())


def evaluate(output, protocol, discovery_before=None, discovery_after=None, ratings=None):
    store = VerificationStore(output)
    repair_ref, repair, discovery, prompts, ids = load_inputs(store, protocol)
    source = Path(__file__).parent
    frozen = write_json(store, "audit/experiment.json", {
        "protocol": protocol.model_dump(), "phase0": repair.manifest.model_dump(),
        "repair": repair_ref.model_dump(), "checkpoints": {
            "original": repair.W.model_dump(), "targeted": repair.W_prime.model_dump(),
        },
        "arms": list(ARMS), "rubric": AXES, "planned_generations": 4 * len(ids),
        "runtime": {"python": platform.python_version(), **{
            package: version(package) for package in ("torch", "transformers", "numpy", "pydantic")
        }},
        "evaluation_source": {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(source.glob("*.py"))
        },
    })
    audit, discovery_comparisons = None, []
    search_status = "awaiting_discovery_runs"
    if discovery_before is not None and discovery_after is not None:
        for run in (discovery_before, discovery_after):
            if run.trace:
                store.verify(run.trace)
            elif repair.manifest.evidence == "observed":
                raise ValueError("observed Discovery audit requires content-addressed search traces")
        from .audit import observations
        observations(discovery_before, repair.W, protocol.search, prompts)
        observations(discovery_after, repair.W_prime, protocol.search, prompts)
        if (discovery_before.candidates_used, discovery_before.forward_passes_used) == (
            discovery_after.candidates_used, discovery_after.forward_passes_used
        ):
            audit, discovery_comparisons = discovery_audit(
                discovery_before, discovery_after, protocol, repair_ref, repair, prompts)
            search_status = "equal_budget_compared"
        elif protocol.search.partitions.path != "inputs/discovery-splits.json":
            raise ValueError("Discovery runs require matched realized search effort for migration")
        else:
            search_status = "unequal_realized_search_effort"
    if not repair.delta_W:
        outcome = {"status": "inconclusive_no_accepted_edit", "evidence": repair.manifest.evidence}
        write_json(store, "audit/blocked.json", outcome)
        return outcome
    seed_all(repair.manifest.seed)
    predictions, matching = run_predictions(store, protocol, repair, prompts, ids, frozen.sha256, write_json)
    # A prediction-only invocation can be resumed after a reviewer or Discovery supplies artifacts.
    behavior = rate_evidence(ratings, predictions, prompts, protocol.answer_protocol)
    assessed = {(row["arm"], row["prompt_id"]): row for row in behavior}
    equivalence = antecedent(discovery.x, discovery.x_star, protocol.positive, protocol.negative,
                           prompts, {key: assessed["original", key] for key in ids}, discovery.controls,
                           {key: assessed["original", key].get("extracted_answer") or predictions["original", key]["text"]
                            for key in ids})
    equivalence["reviewed_match_rationale"] = protocol.antecedent_match_rationale
    cohorts, paired = {}, {}
    for cohort in ("target", "generalization", "preservation", "development_diagnostic", "validation"):
        keys = getattr(protocol, cohort)
        if not keys:
            continue
        comparisons = {
            arm: pair(keys, prompts, assessed, predictions, "original", arm)
            for arm in ("targeted", "no_edit", "random")
        }
        comparisons["targeted_vs_random"] = pair(keys, prompts, assessed, predictions, "random", "targeted")
        paired[cohort] = comparisons
        cohorts[cohort] = {
            arm: summarize(rows, stage_seed(repair.manifest.seed, f"bootstrap:{cohort}:{arm}"),
                           protocol.bootstrap_replicates)
            for arm, rows in comparisons.items()
        }
    all_rows = [row for arms in paired.values() for row in arms["targeted"]]
    matrix = migration_matrix(all_rows)
    mismatches = [key for key in ids if predictions["original", key] != predictions["no_edit", key]]
    report = {
        "evidence": "Executed · synthetic only" if repair.manifest.evidence == "synthetic" else "Observed Result",
        "cohorts": cohorts, "baseline_matching": matching,
        "no_edit_prediction_mismatches": mismatches,
        "interpretation_status": "inconclusive_no_edit_mismatch" if mismatches else "review_uncertainty",
    }
    if discovery_before is None or discovery_after is None:
        return {"status": "predictions_ready", "planned_generations": 4 * len(ids)}
    search = {
        "status": search_status, "comparisons": discovery_comparisons,
        "realized_effort_per_arm": {
            arm: {"candidates": run.candidates_used, "forward_passes": run.forward_passes_used}
            for arm, run in (("original", discovery_before), ("targeted", discovery_after))
        },
        "matrix": {key: len(rows) for key, rows in grouped(discovery_comparisons, "transition").items()},
        "families": {key: rows for key, rows in grouped(discovery_comparisons, "family_id").items()},
        "categories": {key: rows for key, rows in grouped(discovery_comparisons, "axiom_id").items()},
        "status_counts": {
            arm: {status: sum(row.status == status for row in run.observations)
                  for status in ("candidate", "verified_failure", "verified_pass", "inconclusive")}
            for arm, run in (("original", discovery_before), ("targeted", discovery_after))
        },
        "failure_reports": {kind: [row for row in discovery_comparisons if row["transition"] == kind]
                            for kind in ("persistent", "newly_emerging", "post_edit_failure_baseline_unverified")},
    }
    if ratings:
        store.write("audit/manual_ratings.json", ratings.read_bytes())
    store.json("audit/discovery_original.json", discovery_before)
    store.json("audit/discovery_targeted.json", discovery_after)
    family_evidence = {}
    for arm in ARMS:
        rows = [{**row, "family_id": prompts[row["prompt_id"]].family_id}
                for row in behavior if row["arm"] == arm]
        family_evidence[arm] = {
            family: {
                "outcomes": {
                    "pass": sum(row["success"] is True for row in items),
                    "fail": sum(row["success"] is False for row in items),
                    "inconclusive": sum(row["success"] is None for row in items),
                },
                "axis_sources": {
                    axis: dict(Counter(row["axes"][axis]["source"] for row in items)) for axis in AXES
                },
            }
            for family, items in grouped(rows, "family_id").items()
        }
    write_json(store, "audit/behavior.json", {
        "records": behavior, "axes": AXES, "antecedent": equivalence, "families": family_evidence,
    })
    write_json(store, "audit/paired.json", paired)
    write_json(store, "audit/metrics.json", report)
    write_json(store, "audit/migration.json", {
        "matrix": matrix,
        "families": {name: migration_matrix(rows) for name, rows in grouped(all_rows, "family_id").items()},
        "categories": {name: migration_matrix(rows) for name, rows in grouped(all_rows, "axiom_id").items()},
        "failure_reports": {kind: [
            row for row in all_rows if TRANSITIONS.get((row["before"], row["after"])) == kind
        ] for kind in ("persistent", "newly_emerging")},
        "discovery": search,
    })
    target = cohorts["target"]["targeted"]
    images = {
        "before_after": plots.failure_rates("Targeted before/after failure rates", target["metrics"]),
        "repair": plots.repair_effectiveness(target["metrics"]),
        "generalization": plots.held_out_generalization(cohorts["generalization"]["targeted"]["metrics"]),
        "preservation": plots.capability_preservation(cohorts["preservation"]["targeted"]["metrics"]),
        "baselines": plots.intervention_comparison(cohorts),
        "migration": plots.failure_migration(matrix),
        "families": plots.family_outcomes({
            f"{cohort} / {family}": value for cohort, results in cohorts.items()
            for family, value in results["targeted"]["families"].items()
        }),
    }
    for name, svg in images.items():
        store.write(f"audit/plots/{name}.svg", svg)
    write_summary(store, report, equivalence, matrix, search, matching)
    if audit is not None:
        store.json("audit/handoff.json", audit)
        validate_chain(store)
    return {"status": "complete" if audit is not None else "migration_inconclusive", "evidence": report["evidence"], "migration": matrix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="existing Phase 0 run directory")
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--discovery-before", type=Path)
    parser.add_argument("--discovery-after", type=Path)
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    if bool(args.discovery_before) != bool(args.discovery_after):
        parser.error("supply both Discovery records or omit both for a prediction-only run")
    before, after = [
        DiscoveryRun.model_validate_json(path.read_bytes()) if path else None
        for path in (args.discovery_before, args.discovery_after)
    ]
    print(json.dumps(evaluate(args.output, Protocol.model_validate_json(args.protocol.read_bytes()),
                              before, after, args.ratings), sort_keys=True))


if __name__ == "__main__":
    main()
