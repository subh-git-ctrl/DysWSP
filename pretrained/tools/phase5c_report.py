"""Validate Phase 5C receipts and export lightweight observed evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from dystopian_wsp.common.artifacts import ArtifactStore
from dystopian_wsp.common.contracts import DiscoveryHandoff, Lookup, TensorRef
from dystopian_wsp.discovery.phase5c import read
from dystopian_wsp.discovery.phase5c_stages import get
from dystopian_wsp.evaluation.selection import free_score


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def validate_subrefs(store, node):
    if isinstance(node, dict):
        if {"artifact", "key", "dtype", "shape"} <= node.keys():
            store.verify(TensorRef.model_validate(node).artifact)
            return
        if node.keys() == {"path", "sha256"}:
            store.verify(Lookup.model_validate(node))
            return
        for child in node.values():
            validate_subrefs(store, child)
    elif isinstance(node, list):
        for child in node:
            validate_subrefs(store, child)


def footer():
    return "Phase 5C · SmolLM2-1.7B · development only"


def figure(root, name, titles, plots):
    with plt.rc_context({"svg.hashsalt": "phase5c", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10}):
        fig, axes = plt.subplots(1, len(plots), figsize=(max(6, len(plots)*4.3), 4.5),
                                 squeeze=False, layout="constrained")
        for ax, title, draw in zip(axes[0], titles, plots):
            draw(ax)
            ax.set_title(title)
        fig.suptitle(footer())
        file = root / (name + ".svg")
        fig.savefig(file, format="svg", metadata={"Date": None})
        plt.close(fig)
        file.write_text("\n".join(line.rstrip() for line in file.read_text().splitlines()) + "\n")


def plots(root, sae, latent, causal, positive):
    layers = [str(r["layer"]) for r in sae]
    def metric(key):
        def draw(ax):
            ax.bar(layers, [r["checking"][key] for r in sae], color="#347c92")
            ax.set_xlabel("Decoder block")
        return draw
    figure(root, "sae", ["Check reconstruction cosine", "Check relative error", "Active fraction"],
           [metric("mean_cosine"), metric("relative_error"), metric("mean_active_fraction")])
    def contrast(ax):
        for fit in sae:
            row = fit["contrasts"]
            ax.scatter(list(row), [max(abs(x["difference"]) for x in parts) for parts in row.values()],
                       label=f'block {fit["layer"]}')
        ax.legend(frameon=False)
        ax.set(xlabel="Group", ylabel="Largest absolute latent difference")
    figure(root, "feature-contrasts", ["Failure vs matched controls"], [contrast])

    def traj(ax):
        for case in latent["cases"]:
            ps = case["proposals"]
            ax.plot([r["step"] for r in ps], [r["gain"] for r in ps], marker=".", alpha=.64)
        ax.axhline(0, color="#696969", lw=.8)
        ax.set(xlabel="Step", ylabel="Wrong-minus-expected log-probability gain")
    def geometry(ax):
        case = [r for c in latent["cases"] for r in c["proposals"]]
        ax.bar(["Geometry pass", "Rejected"], [sum(r["geometry_pass"] for r in case),
                                               sum(not r["geometry_pass"] for r in case)],
               color=["#347c92", "#875059"])
        ax.set_ylabel("Proposals")
    figure(root, "latent-search", ["Objective trajectories", "Geometry outcomes"], [traj, geometry])

    def recovery(ax):
        rows = [r for r in latent["recoveries"] if "cosine" in r]
        if rows:
            for same, label, color in ((True, "Equivalent free text", "#347c92"),
                                       (False, "Non-equivalent free text", "#875059")):
                eligible = [r for r in rows if r["behaviorally_equivalent"] == same]
                if eligible:
                    ax.scatter([r["cosine"] for r in eligible], [r["distance"] for r in eligible],
                               label=label, color=color)
            ax.axvline(.9, lw=.8, linestyle="--", color="#696969")
            ax.legend(frameon=False)
            ax.set(xlabel="Latent cosine", ylabel="Activation distance")
        else:
            ax.set_axis_off()
            ax.text(.5, .5, "Recovery not run\nNo candidate admitted or insufficient budget",
                    ha="center", va="center", transform=ax.transAxes)
    figure(root, "recovery", ["Antecedent recovery"], [recovery])

    def intervention(ax):
        ranking = causal["ranking"]
        names = [row["component_id"].removeprefix("layer-") for row in ranking]
        ax.barh(names, [row["specificity"] for row in ranking], color="#347c92")
        ax.axvline(0, lw=.8, color="#696969")
        ax.set_xlabel("Target gain minus maximum control effect")
    figure(root, "causal", [causal["scope"].replace("_", " ").capitalize()], [intervention])

    def induction(ax):
        arms = [a for a in ("original", "induced", "random") if positive[a]]
        ax.bar(arms, [sum(r["passed"] is True for r in positive[a].values()) for a in arms],
               color="#716fa0")
        ax.set(ylabel="Passing development + evaluation cases", ylim=(0, 5.5))
    figure(root, "positive-control", ["Independent induced-defect feasibility"], [induction])


def proposals(causal):
    """Describe prospective Phase 5D programs only for editable selected primary sites."""
    if causal["scope"] != "latent_antecedent":
        return []
    proposed = []
    for result in causal["ranking"]:
        name = result["parameter"]
        if result["status"] != "selected" or not name:
            continue
        target_interchanges = [r for r in causal["interventions"]
                               if r["intervention_id"] in result["intervention_ids"]]
        # A one-donor-only gain is insufficient to motivate this directional edit.
        if not all(r["effect"] > 0 for r in target_interchanges):
            continue
        donor = max(target_interchanges, key=lambda r: r["effect"])["donor_id"]
        shape = [2048, 8192] if name.endswith(".down_proj.weight") else [2048, 2048]
        for fraction in (0.15, 0.35):
            proposed.append({
                "id": f'{result["component_id"]}-donor-direction-{fraction}',
                "provenance": "coding-assistant proposal based on observed downstream interchange",
                "status": "not_applied", "tensor": name, "shape": shape,
                "structure": "rank one",
                "operation": "W' = cast_BF16(W_FP64 + strength * normalized(donor_output - target_output) outer normalized(target_projection_input))",
                "nominal_l2": fraction, "maximum_realized_l2": 1.0, "maximum_realized_relative_l2": 0.01,
                "target": causal["target"], "donor": donor,
                "intended_effect": "nudge the failure anchor toward the passing control output and raise expected-answer probability",
                "evidence": result,
                "preservation_risk": "shared projection affects other sequences and positions; require matched-control and capability checks",
                "rounding_check": "reject rounded zero, limit overflow or replay mismatch",
            })
    return proposed[:6]


def export(root, repo):
    docs = repo / "docs"
    out = docs / "phase5c"
    store = ArtifactStore(root)
    frozen = read(docs / "model-selection/frozen-selection.json")
    protocol = read(out / "protocol.json")
    freeze = read(root / "phase5c/freeze.json")
    for name, path in (("protocol.json", out / "protocol.json"),
                       ("frozen-selection.json", docs / "model-selection/frozen-selection.json"),
                       ("smol17-benchmark.json", docs / "model-selection/smol17-benchmark.json")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != freeze[name]:
            raise ValueError(f"freeze mismatch: {name}")
    activation = [get(store, f"phase5c/activation/{r['id']}") for r in frozen["panel"]]
    sae = [get(store, f"phase5c/sae/{layer}") for layer in protocol["layers"]]
    latent, causal, positive = [read(root / f"phase5c/{name}-results.json")
                               for name in ("search", "causal", "positive")]
    for artifact in [*activation, *sae, latent]:
        validate_subrefs(store, artifact)
    for item in latent["handoffs"]:
        DiscoveryHandoff.model_validate_json(store.verify(Lookup.model_validate(item["file"])).read_bytes())
    def verify_score(row, evidence):
        recorded = evidence["status"]
        status = recorded if recorded in {"generation_limit", "input_over_limit"} else "complete"
        calculated = free_score(row["expected"], evidence["raw"], status, row["entity"])
        if any(evidence[k] != value for k, value in calculated.items()):
            raise ValueError(f"selection-v3 score mismatch: {row['id']}")

    for recovery in latent["recoveries"]:
        if "evidence" in recovery:
            verify_score(recovery["prompt"], recovery["evidence"])
    control = {r["id"]: r for role in ("development", "evaluation")
               for r in protocol["positive_control"][role]}
    for arm in ("original", "induced", "random"):
        for key, evidence in positive[arm].items():
            verify_score(control[key], evidence)
    assert len(latent["cases"]) == len(protocol["groups"]) * len(protocol["layers"])
    assert latent["scored_forwards"] <= protocol["search"]["scored_forward_ceiling"]
    assert latent["recovery_generations"] <= protocol["search"]["generation_ceiling"]
    assert causal["forwards"] <= protocol["causal"]["forwards"] and causal["hooks_removed"]
    assert causal["exact_rerun"] and positive["exact_restoration"]
    store.verify(Lookup(path="phase5c/private-positive/induction-program.json",
                        sha256=positive["private_program_sha256"]))
    outcomes = read(docs / "model-selection/smol17-benchmark.json")["free_records"]
    for row in activation:
        row["behavior"] = outcomes[row["prompt_id"]]["passed"]
        row["raw_outcome_status"] = outcomes[row["prompt_id"]]["status"]
    dump(out / "activation-provenance.json", activation)
    dump(repo / "SAE_RESULTS.json", {"status": "observed", "freeze": freeze, "fits": sae})
    dump(repo / "LATENT_SEARCH_RESULTS.json", latent)
    dump(out / "causal-results.json", causal)
    dump(out / "positive-results.json", positive)
    candidate_edits = proposals(causal)
    if candidate_edits:
        dump(repo / "WSP_CANDIDATE_PROPOSALS.json", {"status": "proposed_only", "programs": candidate_edits})
    # Preserve the Phase 5B history byte-for-byte and add only actual new exposures.
    historical = read(docs / "model-selection/exposure-manifest.json")
    reserved = read(docs / "model-selection/reserved-holdout.json")
    new = {r["prompt"]["id"]: r["prompt"] for r in latent["recoveries"]
           if "evidence" in r and r["prompt"]["id"].startswith("phase5c-")}
    for row in protocol["positive_control"]["development"] + protocol["positive_control"]["evaluation"]:
        if row["id"] in positive["original"]:
            new[row["id"]] = row
    old = [r for entry in historical["records"].values() for r in entry["prompts"]]
    fold = lambda x: " ".join(x.casefold().split())
    families = {r["family_id"] for r in old} | {r["family"] for r in new.values()}
    texts = {fold(r["text"]) for r in old + list(new.values())}
    assert not families & {r["family_id"] for r in reserved["prompts"]}
    assert not texts & {fold(r["text"]) for r in reserved["prompts"]}
    assert reserved["model_calls"] == 0
    dump(out / "exposure-manifest.json", {"prior_manifest": "docs/model-selection/exposure-manifest.json",
         "prior_sha256": hashlib.sha256((docs / "model-selection/exposure-manifest.json").read_bytes()).hexdigest(),
         "reserved_manifest_sha256": hashlib.sha256((docs / "model-selection/reserved-holdout.json").read_bytes()).hexdigest(),
         "reused": [r["id"] for r in frozen["panel"]], "new": list(new.values()),
         "reserved_cases": len(reserved["prompts"]), "reserved_model_calls": 0,
         "family_overlap": [], "normalized_text_overlap": []})
    runtime = {}
    for stage in ("sae", "search", "causal", "positive"):
        log = (root / f"{stage}.log").read_text()
        row = next(json.loads(l) for l in log.splitlines() if l.startswith('{"stage":'))
        row["elapsed_seconds"] = float(re.search(r"elapsed=([0-9.]+)", log)[1])
        runtime[stage] = row
    dump(out / "runtime.json", runtime)
    plots(out, sae, latent, causal, positive)
    print("Validated frozen inputs, activation/SAE/latent tensor references and every available handoff.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    export(args.results, args.repo)
