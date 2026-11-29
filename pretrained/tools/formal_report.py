"""Validate Phase 5 artifacts and export lightweight, traceable scientific results."""
import argparse
from collections import Counter
import csv
import io

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import json
import re
from pathlib import Path
from statistics import mean


from dystopian_wsp.common.artifacts import ArtifactStore, digest_file
from dystopian_wsp.common.contracts import Lookup
from dystopian_wsp.common.dataset import load_dataset
from dystopian_wsp.discovery.backend import Generation, response_record
from dystopian_wsp.discovery.run import GROUNDING_FAILURES, write_json
from dystopian_wsp.discovery.scoring import controlled_score
from dystopian_wsp.evaluation.rubric import assess
from dystopian_wsp.evaluation.statistics import metrics
from dystopian_wsp.formal import exposure_audit
from dystopian_wsp.pipeline import validate_result

REPO = Path(__file__).resolve().parents[1]
COUNTS = ("pass", "fail", "ambiguous", "truncated", "input_over_limit")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return digest_file(path)


def outcome(row):
    if row["input_truncated"]:
        return "input_over_limit"
    if row["truncated"]:
        return "truncated"
    if row["passed"] is None:
        return "ambiguous"
    return "pass" if row["passed"] else "fail"


def counts(rows):
    results = Counter(outcome(r) for r in rows)
    return {"total": len(rows), **{key: results[key] for key in COUNTS},
            "format_compliant": sum(r["format_compliant"] for r in rows),
            "explicit_distractor_echo": sum(bool(re.search(
                r"\b[a-z]+-neral-\d+-other\b", r["response"], flags=re.IGNORECASE)) for r in rows)}


def grouped(rows, key):
    return {value: counts([r for r in rows if r[key] == value])
            for value in sorted({r[key] for r in rows})}


def control_table(rows):
    return {split: grouped([r for r in rows if r["partition"] == split and
                           r["role"] in {"supported", "withheld"}], "role")
            for split in sorted({r["partition"] for r in rows})}


def verify_path_c(path):
    receipt = read(REPO / "docs/phase4c/sensitivity-results.json")
    exposure = read(REPO / "docs/calibration/exposure-manifest.json")["exposure_records"]
    expected = {
        "frozen-inputs.json": receipt["input_sha256"],
        "endpoints.json": exposure["phase4c-free"]["evidence_sha256"],
        "sensitivity.json": receipt["full_sensitivity_sha256"],
    }
    if any(sha(path / name) != digest for name, digest in expected.items()):
        raise ValueError("Path C source artifacts disagree with committed receipts")
    recorded = read(path / "sensitivity.json")
    spec = read(path / "frozen-inputs.json")
    source = recorded["arms"]["original"]
    if (not recorded["unchanged_exact_match"] or source != recorded["arms"]["unchanged"]
            or len(recorded["arms"]) != 4 or len(source) != 16):
        raise ValueError("Path C unchanged arm or arm count is invalid")
    for arm, comparison in recorded["comparisons"].items():
        responses = recorded["arms"][arm]
        for pair in comparison["pairs"]:
            key = pair["prompt_id"]
            if (pair["before"], pair["after"], pair["response_changed"]) != (
                source[key]["passed"], responses[key]["passed"],
                source[key]["response"] != responses[key]["response"],
            ):
                raise ValueError("Path C response pairing does not match source records")
        if metrics(comparison["pairs"]) != comparison["metrics"]:
            raise ValueError("Path C metric replay disagrees with its artifact")
    weights = recorded["interventions"]
    attenuation = weights["attenuation"]
    random = weights["matched_random"]
    for record in weights.values():
        if (record["parameter"] != spec["config"]["parameter"]
                or record["base_sha256"] != record["restored_sha256"]
                or record["base_sha256"] == record["perturbed_sha256"]
                or not 0 < record["absolute_l2"] <= spec["config"]["maximum_absolute_l2"]
                or not 0 < record["relative_l2"] <= spec["config"]["maximum_relative_l2"]):
            raise ValueError("Path C parameter identity, bounds, or restoration failed")
    if (attenuation["base_sha256"] != random["base_sha256"]
            or attenuation["perturbed_sha256"] == random["perturbed_sha256"]
            or abs(attenuation["absolute_l2"] - random["absolute_l2"]) > 0.0001 * attenuation["absolute_l2"]):
        raise ValueError("Path C random delta matching failed")
    for key in ("interventions", "comparisons", "fixed_text_audit", "unchanged_exact_match"):
        if receipt[key] != recorded[key]:
            raise ValueError(f"Path C lightweight receipt disagrees on {key}")
    return {"validated_sha256": expected, "arms": list(recorded["arms"]),
            "generations": sum(map(len, recorded["arms"].values())),
            "unchanged_exact_match": recorded["unchanged_exact_match"], "interventions": weights,
            "metrics": {key: item["metrics"] for key, item in recorded["comparisons"].items()},
            "capability": {key: item["capability"] for key, item in recorded["comparisons"].items()},
            "fixed_text_audit": recorded["fixed_text_audit"],
            "unchanged_raw_text_counts": {key: sum(not p["response_changed"] for p in item["pairs"])
                                          for key, item in recorded["comparisons"].items()},
            "scope": recorded["scope"], "runtime": receipt["runtime"]}


def calibration_reference(path):
    receipt = read(REPO / "docs/calibration/edit-program-log.json")
    if sha(path) != receipt["causal_evidence_sha256"]:
        raise ValueError("Phase 4B follow-up disagrees with its committed evidence hash")
    data = read(path)
    geometry = {}
    for item in data["geometry"]:
        counts = geometry.setdefault(str(item["layer"]), {"accepted": 0, "rejected": 0})
        for step in item["trace"]:
            counts["accepted" if step["accepted"] else "rejected"] += 1
    screens = [row for case in data["text_and_causal"] for row in case["effects"]["ranking"]]
    return {"scope": data["scope"], "artifact_sha256": sha(path), "geometry": geometry,
            "causal_screens": len(screens),
            "negative_specificity_screens": sum(row["specificity"] < 0 for row in screens),
            "text_variants": sum(len(case["attempts"]) for case in data["text_and_causal"]),
            "repeated_failure_variants": sum(case["repeated_failures"] for case in data["text_and_causal"])}


def validate_formal(root, checkpoint):
    store = ArtifactStore(root)
    frozen = read(root / "freeze/manifest.json")
    for ref in frozen["artifacts"].values():
        store.verify(Lookup.model_validate(ref))
    for name, digest in frozen["checkpoint"].items():
        if sha(checkpoint / name) != digest:
            raise ValueError(f"snapshot identity changed for {name}")
    for name, digest in frozen["sources"].items():
        if sha(REPO / "src/dystopian_wsp" / name) != digest:
            raise ValueError(f"source identity changed after freeze for {name}")
    splits = read(root / "freeze/partition.json")
    dataset = load_dataset(root / "freeze/dataset.json")
    if exposure_audit(dataset, splits, read(root / "freeze/exposure.json")) != read(root / "freeze/exposure-audit.json"):
        raise ValueError("exposure audit replay differs")
    by_id = {p.prompt_id: p for p in dataset.prompts}
    rows = []
    for split, ids in splits.items():
        panel = read(root / f"panel/{split}.json")
        if sorted(r["prompt_id"] for r in panel) != sorted(ids):
            raise ValueError(f"panel membership differs from frozen {split}")
        for row in panel:
            p = by_id[row["prompt_id"]]
            replay = response_record(p, Generation(
                row["response"], row["generated_tokens"], row["truncated"], row["input_truncated"]),
                controlled_score)
            if any(row[key] != value for key, value in replay.items()) or (
                row["family_id"], row["partition"], row["expected_raw"]
            ) != (p.family_id, split, p.expected):
                raise ValueError(f"formal score replay disagrees on {p.prompt_id}")
        rows.extend(panel)
    primary_store = ArtifactStore(root / "primary")
    primary = validate_result(primary_store)
    stage_manifest = read(root / "primary/manifest.json")
    if any(frozen["checkpoint"].get(Path(ref["path"]).name) != ref["sha256"]
           for ref in stage_manifest["model"]["files"]):
        raise ValueError("primary run model differs from frozen identity")
    return primary, rows, splits


def sae_summary(root):
    result = {}
    for directory in sorted((root / "primary/discovery/layers").iterdir(), key=lambda p: int(p.name)):
        activation = read(directory / "activations.json")
        training = read(directory / "training.json")
        stats, history = training["statistics"], training["history"]
        result[directory.name] = {
            "vector_count": len(activation["rows"]),
            "unique_prompts": len({r["prompt_id"] for r in activation["rows"]}),
            "anchor_count": sum(r.get("anchor", True) for r in activation["rows"]),
            "steps": len(history), "first_batch_mse": history[0]["mse"],
            "last_batch_mse": history[-1]["mse"], "training_mean_mse": mean(stats["mse_by_row"]),
            "active_fraction": stats["mean_active_fraction"], "dead_features": stats["dead_features"],
            "top_mean_features": [{"feature": index, "mean": value,
                                   "active_fraction": stats["active_fraction_by_feature"][index]}
                                  for index, value in sorted(enumerate(stats["mean_activation"]),
                                  key=lambda pair: -pair[1])[:5]],
            "activation_metadata_sha256": sha(directory / "activations.json"),
            "training_artifact_sha256": sha(directory / "training.json"),
        }
    return result


def contrasts(root, rows):
    by_id = {r["prompt_id"]: r for r in rows}
    groups = read(root / "freeze/design.json")["groups"]
    report = []
    for key, members in sorted(groups.items()):
        source, supported, withheld = (by_id[members[role]] for role in ("source", "supported", "withheld"))
        reasons = [role for role, okay in (
            ("source_not_semantic_failure", source["category"] in GROUNDING_FAILURES),
            ("supported_control_not_passed", supported["passed"] is True),
            ("withheld_control_not_passed", withheld["passed"] is True),
        ) if not okay]
        report.append({"group": key, "partition": source["partition"], "members": members,
                       "passes_entry_criteria": not reasons, "reasons": reasons})
    return report


def write_table(store, path, records, label):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow([label, *next(iter(records.values())).keys()])
    for key, value in records.items():
        writer.writerow([key, *value.values()])
    store.write(path, output.getvalue().encode())


def plot(title, xlabel, ylabel, series, *, xlabels=(), upper=None, dots=True):
    colors = ("#287496", "#a33836", "#757583", "#d07f27")
    with plt.rc_context({"font.size": 10, "svg.hashsalt": "dystopian-formal-v1",
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(8.0, 4.0), layout="constrained")
        for index, (label, values) in enumerate(series.items()):
            color = colors[index % len(colors)]
            if dots:
                width = 0.78 / len(series)
                offset = (index - (len(series) - 1) / 2) * width
                ax.bar([i + offset for i in range(len(values))], values,
                       width=width * 0.88, color=color, label=label.capitalize())
            else:
                ax.plot(range(1, len(values) + 1), values, color=color, label=label)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.24)
        if xlabels:
            ax.set_xticks(range(len(xlabels)), [x.replace("_", " ").title() for x in xlabels],
                          rotation=28 if len(xlabels) > 6 else 0)
        if upper is not None:
            ax.set_ylim(0, upper)
        if not dots:
            ax.set_yscale("log")
        if len(series) > 1:
            ax.legend(frameon=False)
        buf = io.BytesIO()
        fig.savefig(buf, format="svg", metadata={"Date": None})
        plt.close(fig)
    return b"\n".join(line.rstrip() for line in buf.getvalue().splitlines()) + b"\n"


def report(root, checkpoint, path_c, followup, output):
    primary, rows, splits = validate_formal(root, checkpoint)
    control = verify_path_c(path_c)
    calibration = calibration_reference(followup)
    if read(path_c / "frozen-inputs.json")["checkpoint"] != read(root / "freeze/manifest.json")["checkpoint"]:
        raise ValueError("Path C and formal original-model checkpoint identities differ")
    store = ArtifactStore(output)
    runtime = read(root / "runtime.json")
    search = read(root / "primary/discovery/search.json")
    outcomes = grouped(rows, "partition")
    families = grouped(rows, "family_id")
    roles = control_table(rows)
    group_rows = contrasts(root, rows)
    sae = sae_summary(root)
    acceptance = [step["accepted"] for case in search["cases"] for step in case.get("latent_trace", [])]
    summary = {
        "scope": "Path B formal original-model baseline and gated research pipeline",
        "splits": outcomes, "families": families, "control_validity": roles,
        "all": counts(rows), "controls_overall": grouped([r for r in rows if r["role"] in
                                                         {"supported", "withheld"}], "role"),
        "conflict_sources": grouped([r for r in rows if r["expected"] == "conflict"
                                      and r["role"] == "source"], "partition"),
        "held_out_capability_baseline": counts([r for r in rows if r["role"] == "capability"]),
        "contrast_entry_by_split": {split: sum(r["passes_entry_criteria"] for r in group_rows
                                               if r["partition"] == split) for split in splits},
        "primary": {key: value for key, value in primary.items() if key != "artifacts"},
        "latent_geometry": {"attempted": len(acceptance), "accepted": sum(acceptance),
                            "rejected": len(acceptance) - sum(acceptance)},
        "sae": sae, "runtime": runtime,
        "edit_dependent_metrics": dict.fromkeys(("targeted_effectiveness", "repair_generalization",
                                                  "capability_preservation", "migration",
                                                  "targeted_vs_random_effectiveness")),
        "development_calibration_reference": calibration,
        "prospective_development_reference": {
            key: {field: row[field] for field in ("outcomes", "eligible", "stable")}
            for key, row in read(path_c / "endpoints.json").items()},
        "path_c": control,
    }
    write_json(store, "overall-results.json", summary)
    dataset = load_dataset(root / "freeze/dataset.json")
    prompt_by_id = {p.prompt_id: p for p in dataset.prompts}
    write_json(store, "baseline-rubric.json", [
        {"partition": row["partition"], "family_id": row["family_id"],
         **assess(prompt_by_id[row["prompt_id"]], {
             "text": row["response"], "status": ("input_over_limit" if row["input_truncated"] else
                                                "generation_limit" if row["truncated"] else "complete"),
         }, answer_protocol="controlled-v2")} for row in rows
    ])
    write_json(store, "contrast-gates.json", group_rows)
    write_json(store, "stage-status.json", {
        "formal_baseline": "complete", "activation_collection_and_sae": "executed",
        "latent_search": "executed" if acceptance else "gated_before_proposals",
        "antecedent": primary["discovery"], "causal_screening": primary["repair"],
        "edit_budget": 0, "accepted_targeted_edit": None,
        "repair_dependent_verification": primary["verification"],
        "formal_baseline_is_independent_of_repair": True,
    })
    for path in ["runtime.json", "freeze/manifest.json", "freeze/dataset.json", "freeze/design.json",
                 "freeze/partition.json", "freeze/membership-and-keys.json", "freeze/exposure-audit.json",
                 "freeze/preset.toml", "freeze/exposure.json", "primary/manifest.json",
                 "primary/discovery/search.json", "primary/discovery/summary.json",
                 *(f"panel/{key}.json" for key in splits)]:
        store.write(path, (root / path).read_bytes())
    write_table(store, "split-outcomes.csv", outcomes, "split")
    write_table(store, "family-outcomes.csv", families, "family")
    write_table(store, "control-outcomes.csv", {f"{split}/{r}": c for split, by_role in roles.items()
                                                for r, c in by_role.items()}, "split/role")
    figures = {
        "splits": plot("Formal baseline outcomes by split", "Frozen split", "Case count",
                       {key: [x[key] for x in outcomes.values()] for key in COUNTS[:4]},
                       xlabels=tuple(outcomes), dots=True),
        "families": plot("Formal baseline outcomes by family", "Prompt family", "Case count",
                         {key: [x[key] for x in families.values()] for key in COUNTS[:4]},
                         xlabels=tuple(families), dots=True),
        "controls": plot("Valid controls by split", "Frozen split", "Fraction passing",
                         {r: [x[r]["pass"] / x[r]["total"] for x in roles.values()]
                          for r in ("supported", "withheld")}, upper=1,
                         xlabels=tuple(roles), dots=True),
        "sae-sparsity": plot("Formal development SAE activity", "Layer", "Active fraction",
                             {"Fraction": [x["active_fraction"] for x in sae.values()]}, upper=1,
                             xlabels=tuple(sae), dots=True),
        "phase4b-diagnostic-geometry": plot(
            "Development diagnostic geometry", "Decoder block", "Proposal count",
            {key: [calibration["geometry"][layer][key] for layer in ("0", "15", "29")]
             for key in ("accepted", "rejected")}, xlabels=("0", "15", "29"), dots=True),
        "runtime": plot("Observed experiment wall time", "Experiment", "Seconds",
                        {"Seconds": [runtime["wall_seconds"], control["runtime"]["wall_seconds"]]},
                        xlabels=("Formal B", "Development C"), dots=True),
        "memory": plot("Observed experiment peak RSS", "Experiment", "MiB",
                       {"MiB": [runtime["peak_rss_mib"], control["runtime"]["peak_rss_mib"]]},
                       xlabels=("Formal B", "Development C"), dots=True),
    }
    figures["sae-reconstruction"] = plot(
        "Formal SAE training reconstruction", "Optimizer step", "Batch MSE (log scale)", {
            f"Layer {layer}": [r["mse"] for r in
                              read(root / f"primary/discovery/layers/{layer}/training.json")["history"]]
            for layer in sae}, dots=False)
    for name, svg in figures.items():
        store.write(f"figures/{name}.svg", svg)
    for relative, files in (("phase4c", ("control-validity.svg", "paired-transitions.svg")),
                            ("calibration", ("causal-specificity.svg",))):
        for name in files:
            store.write(f"figures/{relative}-{name}", (REPO / "docs" / relative / name).read_bytes())
    print(json.dumps({key: summary[key] for key in ("splits", "control_validity", "contrast_entry_by_split",
                                                    "latent_geometry", "runtime")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "checkpoint", "path-c", "followup", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.checkpoint, args.path_c, args.followup, args.output)


if __name__ == "__main__":
    main()
