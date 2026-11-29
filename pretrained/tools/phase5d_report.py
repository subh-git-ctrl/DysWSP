"""Export the Phase 5D controlled-editing evidence with runtime and exposure checks."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from dystopian_wsp.common.artifacts import ArtifactStore, digest_file
from dystopian_wsp.common.contracts import Lookup
from dystopian_wsp.discovery.phase5c import read
from dystopian_wsp.discovery.phase5c_stages import get
from dystopian_wsp.evaluation.selection import free_score
from dystopian_wsp.repair.edit import EditProgram
from dystopian_wsp.repair.phase5d import load_inputs
from phase5c_report import validate_subrefs


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def figure(out, name, draw, title):
    with plt.rc_context({"svg.hashsalt": "phase5d", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10}):
        fig, ax = plt.subplots(figsize=(8.5, 4.5), layout="constrained")
        draw(ax)
        ax.set_title(title)
        fig.suptitle("Controlled editing · SmolLM2-1.7B · development evidence")
        file = out / (name + ".svg")
        fig.savefig(file, format="svg", metadata={"Date": None})
        plt.close(fig)
        file.write_text("\n".join(line.rstrip() for line in file.read_text().splitlines()) + "\n")


def plots(out, p, trials, verification):
    targets = [p[k] for k in ("primary", "variant")]
    controls = [p[k] for k in ("support", "withheld")]
    audited = [r for r in trials if r["responses"]]

    def margin(ax):
        for i, prompt in enumerate(targets):
            xpos = [r["index"] for r in audited]
            ax.plot(xpos, [r["margins"][prompt] for r in audited], marker="o", label=("Source", "Variant")[i])
            if audited:
                baseline = audited[0]["margins"][prompt] - audited[0]["margin_gain"][prompt]
                ax.axhline(baseline, ls=(":", "--")[i], alpha=.5)
        ax.set(xlabel="Candidate", ylabel="Blue − green log probability")
        ax.legend(frameon=False)
    figure(out, "target-margins", margin, "Full-context margins and original baselines")

    def behavior(ax):
        x = [r["index"] for r in audited]
        bottom = [0]*len(x)
        for status, label, color in ((True, "Pass", "#347c92"), (False, "Classified failure", "#a45459"),
                                     (None, "Ungraded", "#8d8b96")):
            counts = [sum(v["passed"] is status for v in r["responses"].values()) for r in audited]
            ax.bar(x, counts, bottom=bottom, color=color, label=label)
            bottom = [a+b for a,b in zip(bottom, counts)]
        ax.set(xlabel="Candidate", ylabel="Target wordings", yticks=[0,1,2])
        ax.legend(frameon=False)
    figure(out, "trial-behavior", behavior, "Free-text screening outcomes")

    def controls_vs_margin(ax):
        for r in audited:
            g = r["margin_gain"]
            x, y = sum(g[k] for k in targets)/len(targets), min(g[k] for k in controls)
            ax.scatter(x, y, color="#347c92")
            ax.annotate(str(r["index"]), (x, y), xytext=(4,4), textcoords="offset points")
        ax.axvline(0, lw=.9, ls="--")
        ax.axhline(-p["maximum_control_margin_drop"], lw=.9, ls="--")
        ax.set(xlabel="Mean target margin gain", ylabel="Worst matched-control margin change")
    figure(out, "target-control-tradeoff", controls_vs_margin, "Surrogate target gain and control cost")

    def norm(ax):
        x = [r["index"] for r in trials]
        ax.bar(x, [r["edit"]["absolute_l2"] for r in trials], color="#347c92", label="Realized BF16")
        ax.scatter(x, [r["strength"] for r in trials], marker="_", color="black", label="Requested")
        ax.set(xlabel="Candidate", ylabel="Frobenius L2")
        ax.legend(frameon=False)
    figure(out, "realized-norm", norm, "Native BF16 materialization")

    def comparison(ax):
        arms = [k for k, observations in verification["arms"].items() if observations]
        bottom = [0]*len(arms)
        for status, label, color in ((True, "Pass", "#347c92"), (False, "Classified failure", "#a45459"),
                                     (None, "Ungraded", "#8d8b96")):
            counts = [sum(v["passed"] is status for v in verification["arms"][arm].values()) for arm in arms]
            ax.bar(arms, counts, bottom=bottom, label=label, color=color)
            bottom = [a+b for a,b in zip(bottom,counts)]
        ax.set_ylabel("Development cases")
        ax.legend(frameon=False)
    scope = verification["comparison_scope"].replace("_", " ")
    figure(out, "four-arm", comparison, f"Independent four-arm comparison · {scope}")

    def transitions(ax):
        entries = verification["paired"].get("original_vs_targeted")
        if not entries:
            ax.set_axis_off()
            ax.text(.5,.5,"No usable targeted edit arm",ha="center")
            return
        counts = Counter((r["before"],r["after"]) for r in entries["pairs"])
        order = [True,False,None]
        matrix = [[counts[a,b] for b in order] for a in order]
        ax.imshow(matrix, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j,i,str(matrix[i][j]),ha="center",va="center",
                        color="white" if matrix[i][j] > max(map(max,matrix))*.7 else "black")
        labels = ["Pass","Failure","Ungraded"]
        ax.set(xticks=range(3), xticklabels=labels, yticks=range(3), yticklabels=labels,
               xlabel="Targeted", ylabel="Original")
    figure(out, "transitions", transitions, "Paired behavioral transitions")

    def restoration(ax):
        ax.set_axis_off()
        caption = ["All candidate trials restored original projection bytes." if all(
            r["exact_rollback"] for r in trials) else "Candidate restoration incomplete."]
        result = verification["restoration"]
        if result:
            caption.extend([f'Original  {result["expected_sha256"][:24]}…',
                            f'Restored {result["tensor_sha256"][:24]}…',
                            f'Baseline response exactly reproduced: {result["exact_text"]}'])
        else:
            caption.append("Verification restoration was gated.")
        ax.text(.08,.78,"\n\n".join(caption),va="top",transform=ax.transAxes, family="monospace")
    figure(out, "restoration", restoration, "Projection and baseline restoration evidence")


def export(root, repo):
    store = ArtifactStore(root)
    p, rows, historical, freeze = load_inputs()
    if read(store.path("phase5d/freeze.json")) != freeze:
        raise ValueError("frozen inputs fail replay")
    sensitivity, trials, verification = [read(store.path(f"phase5d/{name}.json"))
                                        for name in ("sensitivity", "trials", "verification")]
    out = repo / "docs/phase5d"
    validate_subrefs(store, sensitivity)
    assert sensitivity["baseline"] == get(store, "phase5d/margins-original")
    for entry in sensitivity["directions"]:
        assert entry == get(store, f'phase5d/sensitivity/{entry["block"]}')
    programs, directions = [], {}
    for row in trials:
        validate_subrefs(store, row)
        edit = EditProgram.model_validate_json(store.verify(Lookup.model_validate(row["program"])).read_bytes())
        op = edit.operations[0].model_dump()
        name = op["parameter"]
        factors = {"u": op.pop("left"), "v_transpose": op.pop("right")}
        if directions.setdefault(name, factors) != factors:
            raise ValueError("a candidate changed its frozen block direction")
        programs.append({"id": edit.program_id, "origin": edit.origin, "rationale": edit.rationale,
                         "operation": op, "direction_key": name, "realized": row["edit"],
                         "full_program_sha256": row["program"]["sha256"]})
        assert row == get(store, f'phase5d/trial-{row["index"]}')

    def verify_scores(arm):
        for key, evidence in arm.items():
            row = rows[key]
            status = evidence["status"] if evidence["status"] in ("generation_limit", "input_over_limit") else "complete"
            expectation = free_score(row["expected"], evidence["raw"], status, row["entity"])
            if any(expectation[k] != evidence[k] for k in expectation):
                raise ValueError(f"scorer mismatch for {key}")

    for row in trials:
        verify_scores(row["responses"])
    for values in verification["arms"].values():
        verify_scores(values)
    for values in verification["validation"].values():
        verify_scores(values)
    match = verification["matching"]
    if match and match["status"] == "matched":
        assert match["relative_error"] <= p["random_relative_tolerance"]
        assert match["target_sha256"] != match["random_sha256"]
    assert all(row["exact_rollback"] for row in trials)
    assert {r["id"] for r in p["future"]}.isdisjoint(rows)
    phase5c_exposure = repo / "docs/phase5c/exposure-manifest.json"
    reserve_path = repo / "docs/model-selection/reserved-holdout.json"
    history = read(repo / "docs/model-selection/exposure-manifest.json")
    phase5c = read(phase5c_exposure)
    experiments = [r for dataset in history["records"].values() for r in dataset["prompts"]]
    observed = [*experiments, *phase5c["new"], *rows.values()]
    family = {r.get("family",r.get("family_id")) for r in observed}
    normalized = {" ".join(r["text"].casefold().split()) for r in observed}
    reserve = read(reserve_path)
    assert not family & {r["family_id"] for r in reserve["prompts"]}
    assert not normalized & {" ".join(r["text"].casefold().split()) for r in reserve["prompts"]+p["future"]}
    assert all(r["family"] not in family for r in p["future"][1:])
    assert reserve["model_calls"] == 0
    dump(out / "exposure-manifest.json", {
        "prior_manifest": str(phase5c_exposure.relative_to(repo)), "prior_sha256": digest_file(phase5c_exposure),
        "new_development": p["validation"], "reused_development": list(historical),
        "natural_reserve_total": len(reserve["prompts"]), "natural_reserve_model_calls": 0,
        "controlled_reserve_total": len(p["future"]), "controlled_reserve_model_calls": 0,
        "controlled_same_family": [p["future"][0]["id"]], "controlled_unseen_families": [r["family"] for r in p["future"][1:]],
        "normalized_text_overlap": [], "natural_family_overlap": []})
    runtime = {}
    for stage in ("sensitivity", "trials", "verification"):
        log = (root / f"{stage}.log").read_text()
        runtime[stage] = next(json.loads(line) for line in log.splitlines() if line.startswith('{"stage":'))
        runtime[stage]["elapsed_seconds"] = float(re.search(r"elapsed=([0-9.]+)", log)[1])
    dump(out / "runtime.json", runtime)
    dump(out / "sensitivity.json", sensitivity)
    dump(repo / "WSP_EDIT_PROGRAMS.json", {"checkpoint_sha256": p["weight_sha256"], "programs": programs,
                                          "directions": directions})
    dump(repo / "EDIT_TRIAL_RESULTS.json", {"freeze": freeze, "trial_results": trials,
                                            "verification": verification, "runtime": runtime,
                                            "scored_forwards": verification["surrogate_forwards"],
                                            "generation_forwards": sum(v["tokens"] for trial in trials for v in trial["responses"].values()) +
                                            sum(verification["generation_forward_calls"].values())})
    plots(out, p, trials, verification)
    print("Validated frozen inputs, candidate/activation/delta hashes, score replay, norm matching, and reserve isolation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    export(args.results, args.repo)
