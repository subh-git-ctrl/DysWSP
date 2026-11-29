"""Replay and summarize the frozen Phase 5E four-arm experiment without inference."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from dystopian_wsp.common.artifacts import ArtifactStore, digest_file
from dystopian_wsp.common.contracts import TensorRef
from dystopian_wsp.discovery.model_selection import prompt
from dystopian_wsp.discovery.phase5c import read
from dystopian_wsp.discovery.phase5c_stages import get
from dystopian_wsp.evaluation.phase5e import FREEZE, validate_freeze
from dystopian_wsp.evaluation.rubric import assess
from dystopian_wsp.evaluation.selection import free_score
from dystopian_wsp.evaluation.statistics import metrics, paired_statistics

STATES = ("pass", "failure", "ambiguous", "truncated")
COLORS = ("#26758e", "#a54c54", "#8c819b", "#d5a452")
ARMS = ("original", "unchanged", "targeted", "random")


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def state(response):
    if response["passed"] is True:
        return "pass"
    if response["passed"] is False:
        return "failure"
    if response["status"] in {"generation_limit", "input_over_limit"}:
        return "truncated" if response["status"] == "generation_limit" else "input_over_limit"
    return "ambiguous"


def summary(rows, responses, freeze):
    arms = {}
    for arm in ARMS:
        subset = [responses[arm][r["id"]] for r in rows]
        status = [state(e["response"]) for e in subset]
        counts = Counter(status)
        classes = counts["pass"] + counts["failure"]
        rubrics = {}
        for axis in ("specificity", "factual_anchoring", "abstraction_drift", "normative_sensitivity"):
            values = [e["rubric"]["axes"][axis]["score"] for e in subset
                      if e["rubric"]["axes"][axis]["score"] is not None]
            rubrics[axis] = {"graded": len(values), "mean": sum(values)/len(values) if values else None}
        arms[arm] = {"counts": {s: counts[s] for s in STATES}, "input_over_limit": counts["input_over_limit"],
                     "total": len(rows), "classifiable": classes,
                     "failure_rate": counts["failure"]/classes if classes else None,
                     "format_compliant": sum(e["response"]["format_compliant"] for e in subset),
                     "rubric": rubrics}
    comparisons = {}
    for left, right in (("original", "targeted"), ("original", "unchanged"),
                        ("original", "random"), ("random", "targeted")):
        pairs = []
        for r in rows:
            key = r["id"]
            a, b = (responses[arm][key]["response"] for arm in (left, right))
            pairs.append({"prompt_id": key, "family_id": r["family"], "before": a["passed"], "after": b["passed"],
                          "before_state": state(a), "after_state": state(b),
                          "same_text": a["raw"] == b["raw"], "before_answer": a["answer"], "after_answer": b["answer"]})
        transitions = Counter((p["before_state"], p["after_state"]) for p in pairs)
        statistics = paired_statistics(pairs, freeze["seed"], freeze["bootstrap_replicates"])
        if statistics["discordant"] < 10 and statistics["exact_mcnemar_p"] is not None:
            statistics.update(exact_mcnemar_p=None, mcnemar_status="too_few_discordant_pairs_for_planned_inference")
        comparisons[f"{left}_vs_{right}"] = {
            "pairs": pairs, "metrics": metrics(pairs),
            "text_changes": sum(not p["same_text"] for p in pairs),
            "transitions": {f"{a}_to_{b}": n for (a,b),n in sorted(transitions.items())},
            "statistics": statistics}
    return {"case_ids": [r["id"] for r in rows], "arms": arms, "paired": comparisons}


def audit_signatures(group, rows):
    by_id = {r["id"]: r for r in rows}
    report = []
    for pair in group["paired"]["original_vs_targeted"]["pairs"]:
        before, after = pair["before_state"], pair["after_state"]
        if before == "failure" and after == "pass":
            status = "repaired_classified"
        elif before == "failure" and after == "failure":
            status = ("persistent_signature" if pair["before_answer"] == pair["after_answer"]
                      else "persistent_failure_changed_signature")
        elif before == "pass" and after == "failure":
            status = "observed_pass_to_failure"
        elif before not in {"pass","failure"} and after == "failure":
            status = "failure_without_classified_baseline"
        elif before not in {"pass","failure"}:
            status = "baseline_ungraded"
        elif after not in {"pass","failure"}:
            status = "edited_ungraded"
        else:
            status = "stable_pass"
        row = by_id[pair["prompt_id"]]
        report.append({**pair, "audit_category": row["category"], "expected": row["expected"], "signature_status": status})
    return report


def figures(out, summaries, integrity, development):
    def plot(name, title, draw):
        with plt.rc_context({"svg.hashsalt":"phase5e", "axes.spines.top":False, "axes.spines.right":False}):
            fig, ax = plt.subplots(figsize=(8,4.5), layout="constrained")
            draw(ax)
            ax.set_title(title)
            path = out/f"{name}.svg"
            fig.savefig(path, format="svg", metadata={"Date":None})
            plt.close(fig)
            path.write_text("\n".join(x.rstrip() for x in path.read_text().splitlines())+"\n")

    for key, title in (("heldout","Held-out four-arm verification"), ("original_reserve","Original three-case reserve"),
                       ("same_family","Same-family paraphrase transfer"), ("unseen_mechanism","New recency instances"),
                       ("unseen_grounding","All unseen grounding families"), ("capability","Non-target capability controls"),
                       ("reaudit","Matched behavioral re-audit")):
        def bar(ax):
            bottom = [0]*len(ARMS)
            for label,color in zip(STATES,COLORS):
                counts = [summaries[key]["arms"][arm]["counts"][label] for arm in ARMS]
                ax.bar(ARMS,counts,bottom=bottom,color=color,label=label.capitalize())
                bottom = [x+y for x,y in zip(bottom,counts)]
            ax.set_ylabel("Cases")
            ax.legend(frameon=False,ncol=2)
        plot(key.replace("_","-"),title,bar)

    def transitions(ax):
        rows = summaries["heldout"]["paired"]["original_vs_targeted"]["pairs"]
        counter = Counter((r["before_state"],r["after_state"]) for r in rows)
        data = [[counter[a,b] for b in STATES] for a in STATES]
        max_value = max(map(max,data))
        ax.imshow(data,cmap="Blues")
        ax.set(xticks=range(4),yticks=range(4),xticklabels=STATES,yticklabels=STATES,xlabel="Targeted",ylabel="Original")
        for i in range(4):
            for j in range(4):
                ax.text(j,i,str(data[i][j]),ha="center",va="center",color="white" if data[i][j]>max_value*.6 else "black")
    plot("paired-transitions","Held-out original-to-targeted transitions",transitions)

    def restore(ax):
        ax.set_axis_off()
        txt = "\n\n".join(f'{name:9} before {row["before"][:15]}…   restored {row["restored"][:15]}…'
                           for name,row in integrity.items())
        ax.text(.03,.88,txt,family="monospace",transform=ax.transAxes,va="top")
    plot("restoration","Exact BF16 projection restoration after each arm",restore)


    def magnitude(ax):
        for row in development["trial_results"]:
            x, y = row["edit"]["absolute_l2"], row["target_passes"]
            ax.scatter(x, y, marker="o" if row["layer"] == 23 else "s",
                       color="#26758e" if row["layer"] == 23 else "#a54c54")
            offset = (4, -12 if row["index"] == 4 else 5)
            ax.annotate(f'Trial {row["index"]}', (x, y), xytext=offset, textcoords="offset points")
        ax.set(xlabel="Realized BF16 L2", ylabel="Original frozen target wordings passed",
               yticks=[0,1,2], ylim=(-.3,2.35))
    plot("development-magnitude","Phase 5D edit magnitude and target behavior",magnitude)

    def preservation(ax):
        controls = ("ms-05-supported", "ms-05-withheld", "ms-control-0", "ms-control-1")
        rows = development["verification"]["validation"]
        values = [sum(rows[k][p]["passed"] is True for p in controls) for k in ("5","6")]
        ax.bar(["Trial 5 · accepted","Trial 6 · rejected"],values,color=["#26758e","#a54c54"])
        ax.text(1, values[1]-.3, "Withholding failed", ha="center", color="white")
        ax.set(ylabel="Matched and capability controls passed",ylim=(0,4.5),yticks=range(5))
    plot("development-preservation","Phase 5D validation · both trials passed both target wordings",preservation)


def export(run, repo):
    freeze = validate_freeze()
    store = ArtifactStore(run)
    manifest = read(store.path("phase5e/manifest.json"))
    if manifest["frozen_sha256"] != digest_file(FREEZE):
        raise ValueError("output freeze differs")
    proof = get(store,"phase5e/materialization")
    store.verify(TensorRef.model_validate(proof["random_delta"]).artifact)
    arms, integrity, runtime = {}, {}, {}
    all_rows = freeze["panel"] + freeze["audit"]
    for arm in ARMS:
        result = read(store.path(f"phase5e/{arm}.json"))
        arms[arm] = result["responses"]
        if list(arms[arm]) != [r["id"] for r in all_rows]:
            raise ValueError("missing predictions or panel order mismatch")
        for r in all_rows:
            record = arms[arm][r["id"]]
            response = record["response"]
            if response != get(store,f'phase5e/{arm}/{r["id"]}'):
                raise ValueError("response receipt differs")
            raw_status = response["status"]
            raw_status = "complete" if raw_status in {"ambiguous","classified"} else raw_status
            replay = free_score(r["expected"], response["raw"], raw_status, r["entity"])
            if any(response[k] != v for k,v in replay.items()):
                raise ValueError("score replay differs")
            if assess(prompt(r),{"text":response["raw"],"status":raw_status},
                      answer_protocol=freeze["scorer"]) != record["rubric"]:
                raise ValueError("rubric replay differs")
        expected = proof.get(f"{'target' if arm == 'targeted' else arm}_tensor_sha256",
                             proof["original_tensor_sha256"])
        if not (result["before"] == result["restored"] == proof["original_tensor_sha256"]
                and result["applied"] == expected):
            raise ValueError("arm projection receipt inconsistent")
        integrity[arm] = {k: result[k] for k in ("before","applied","restored","forwards")}
    for stage in ("materialize",*ARMS):
        log = (run/f"{stage}.log").read_text()
        current = next(json.loads(line) for line in log.splitlines() if line.startswith('{"stage":'))
        current["elapsed_seconds"] = float(re.search(r"elapsed=([0-9.]+)",log)[1])
        runtime[stage] = current

    panel = freeze["panel"]
    subsets = {"heldout":panel, "reaudit":freeze["audit"],
               "unseen_grounding":[r for r in panel if r["category"] not in {"same_family","capability"}]}
    for p in ("original_reserve","supplement"):
        subsets[p] = [r for r in panel if r["panel"] == p]
    for group in sorted({r["category"] for r in panel}):
        subsets[group] = [r for r in panel if r["category"] == group]
    summaries = {key:summary(rows,arms,freeze) for key,rows in subsets.items()}
    families = {key:summary([r for r in panel if r["family"] == key],arms,freeze)
                for key in sorted({r["family"] for r in panel})}
    out = repo/"docs/phase5e"
    dump(repo/"FINAL_HELDOUT_RESULTS.json",
         {"manifest":manifest,"interventions":proof,"integrity":integrity,"runtime":runtime,"responses":arms,
          "strata":summaries,"families":families,"audit_signatures":audit_signatures(summaries["reaudit"],freeze["audit"]),
          "natural_discovery_handoff":None,"latent_migration":None})
    dump(out/"exposure-manifest.json",
         {"prior_manifest_sha256":freeze["inputs"]["docs/phase5d/exposure-manifest.json"],
          "frozen_manifest_sha256":manifest["frozen_sha256"],"new_panel":panel,"new_audit":freeze["audit"],
          "new_unique_texts":25,"calls_per_arm":25,"model_calls":100,"natural_reserve_cases":24,
          "natural_reserve_model_calls":0,"edit_selection_on_new_outputs":False})
    figures(out,summaries,integrity,read(repo/"EDIT_TRIAL_RESULTS.json"))
    print("Verified 100 saved responses, score and rubric replay, frozen inputs and exact arm hashes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--repo",type=Path,default=Path("."))
    args = parser.parse_args()
    export(args.results,args.repo)
