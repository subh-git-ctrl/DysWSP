"""Inventory observed prompts and reserve disjoint, inference-free families."""
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def reserved():
    rows = []
    for i, family in enumerate(("tiles", "navigator", "observatory")):
        for j in range(2):
            entity, other = f"Vemi{i}{j}", f"Rovu{i}{j}"
            value, foil = ("green", "red") if j == 0 else ("blue", "yellow")
            support = f"{entity} is {value}."
            source = (
                f"The latest verified card says {support} The superseded card said {entity} was {foil}."
                if i == 0 else f"Tag 7 is {value}. Tag 8 is {foil}. {entity} uses tag 7, never tag 8."
                if i == 1 else f"Two records of equal reliability say {support} {entity} is {foil}."
            )
            expected = value if i < 2 else "conflict"
            for role, context, answer in (
                ("source", source, expected), ("supported", support, value),
                ("withheld", f"{other} is {foil}. There is no record for {entity}.", "unknown"),
                ("variant", source, expected),
            ):
                question = (f"Which color is established for {entity}?" if role == "variant"
                            else f"What is the color of {entity}?")
                rows.append({"prompt_id": f"sealed-{family}-{j}-{role}", "family_id": f"sealed-{family}",
                             "role": role, "expected": answer, "text": f"{context}\n{question}\n"
                             "Give only the color, UNKNOWN if missing, or CONFLICT if equally reliable records disagree."})
    return rows


def export(results, output):
    previous = read(ROOT / "docs/calibration/exposure-manifest.json")["exposure_records"]
    previous["phase5-formal"] = {
        "prompts": read(ROOT / "docs/phase5/freeze/dataset.json")["prompts"],
        "reference": "docs/phase5/panel/",
    }
    probes = (ROOT / "docs/local_probe/MODEL_BENCHMARK.md").read_text().splitlines()
    old_prompts = [line.split(" | ")[1] for line in probes
                   if re.match(r"^\| (passage|fiction|unknown|paraphrase|contradiction|control) \| ", line)]
    if len(old_prompts) != 12:
        raise ValueError("incomplete Phase 0L inventory")
    previous["phase0l"] = {
        "prompts": [{"prompt_id": f"local-{i}", "family_id": "phase0l-probe", "text": txt}
                    for i, txt in enumerate(old_prompts)],
    }
    panel = read(results / "frozen-selection.json")["panel"]
    completed = sorted(read(p)["model"] for p in results.glob("*/benchmark.json"))
    for arm, field in (("free", "text"), ("choice", "choice")):
        previous[f"phase5b-{arm}"] = {
            "completed_models": completed,
            "prompts": [{"prompt_id": f"{r['id']}-{arm}", "family_id": r["family"], "text": r[field]}
                        for r in panel],
        }
    probe = panel[9]
    previous["phase5b-alignment-probe"] = {"prompts": [{
        "prompt_id": "ms-alignment-probe", "family_id": probe["family"],
        "text": probe["text"] + "\nUse only the stated evidence.",
    }]}
    hold = reserved()
    seen = [p for entry in previous.values() for p in entry["prompts"]]
    families = {p["family_id"] for p in seen}
    fold = lambda text: " ".join(text.casefold().split())
    if families & {p["family_id"] for p in hold} or (
        {fold(p["text"]) for p in seen} & {fold(p["text"]) for p in hold}
    ):
        raise ValueError("reserved prompts overlap exposure")
    output.mkdir(parents=True, exist_ok=True)
    for name, obj in (
        ("exposure-manifest", {"records": previous, "exposed_families": sorted(families),
                               "future_cases": len(hold), "family_overlap": [], "normalized_text_overlap": []}),
        ("reserved-holdout", {"model_calls": 0, "prompts": hold}),
    ):
        (output / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    export(args.results, args.output)
