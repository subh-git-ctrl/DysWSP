"""Replay frozen submission evidence. This tool never imports or loads a model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("original", "unchanged", "targeted", "random")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else fallback(stream)


def fallback(stream):
    value = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(chunk)
    return value.hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def member(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f"Path outside artifact tree: {relative}")
    return path


def validate_manifest(root):
    rows = read(root / "ARTIFACT_MANIFEST.json")
    seen = set()
    for row in rows:
        relative = row["path"]
        path = member(root, relative)
        require(relative not in seen and path.is_file(), f"Invalid manifest entry: {relative}")
        require(path.stat().st_size == row["bytes"] and digest(path) == row["sha256"],
                f"Artifact digest or size mismatch: {relative}")
        seen.add(relative)
    return len(rows)


def check_refs(root, node):
    if isinstance(node, list):
        return sum(check_refs(root, child) for child in node)
    if not isinstance(node, dict):
        return 0
    if set(node) == {"path", "sha256"}:
        path = member(root, node["path"])
        require(digest(path) == node["sha256"], f"Broken experimental reference: {node['path']}")
        return 1
    return sum(check_refs(root, child) for child in node.values())


def state(response):
    if response["passed"] is True:
        return "pass"
    if response["passed"] is False:
        return "failure"
    return {"generation_limit": "truncated", "input_over_limit": "input_over_limit"}.get(
        response["status"], "ambiguous")


def replay_earlier_scoring():
    from dystopian_wsp.common.dataset import Dataset
    from dystopian_wsp.discovery.backend import Generation, response_record
    from dystopian_wsp.discovery.scoring import controlled_score
    from dystopian_wsp.evaluation.selection import free_score

    panel = read(ROOT / "docs/model-selection/frozen-selection.json")["panel"]
    count = 0
    for filename in ("smol135-reference.json", "qwen25-benchmark.json",
                     "qwen3-benchmark.json", "smol17-benchmark.json"):
        outcomes = read(ROOT / "docs/model-selection" / filename)["free_records"]
        require(set(outcomes) == {row["id"] for row in panel}, f"Selection panel differs: {filename}")
        for row in panel:
            record = outcomes[row["id"]]
            status = record["status"] if record["status"] in {
                "input_over_limit", "generation_limit"} else "complete"
            actual = free_score(row["expected"], record["raw"], status, row["entity"])
            require(all(record[k] == v for k, v in actual.items()),
                    f"Selection score mismatch: {filename} {row['id']}")
            count += 1

    path = ROOT / "docs/phase5"
    dataset = Dataset.model_validate_json((path / "freeze/dataset.json").read_bytes())
    prompts = {row.prompt_id: row for row in dataset.prompts}
    seen = set()
    for split in ("development", "validation", "held_out"):
        for row in read(path / "panel" / f"{split}.json"):
            key = row["prompt_id"]
            require(key not in seen, f"Duplicate formal prediction: {key}")
            seen.add(key)
            gen = Generation(row["response"], row["generated_tokens"], row["truncated"], row["input_truncated"])
            actual = response_record(prompts[key], gen, controlled_score)
            require(all(row[k] == v for k, v in actual.items()), f"Historical formal score mismatch: {key}")
    require(seen == prompts.keys(), "Formal scope mismatch")
    print(f"Recomputed {count} Phase 5B and {len(seen)} Phase 5 saved free-text decisions.")


def replay(artifacts, scorer):
    freeze_file = ROOT / "docs/phase5e/freeze.json"
    freeze = read(freeze_file)
    results = read(ROOT / "FINAL_HELDOUT_RESULTS.json")
    require(results["manifest"]["frozen_sha256"] == digest(freeze_file), "Phase 5E freeze mismatch")
    for name, expected in freeze["inputs"].items():
        require(digest(member(ROOT, name)) == expected, f"Frozen predecessor mismatch: {name}")
    exposure = read(ROOT / "docs/phase5e/exposure-manifest.json")
    require(exposure["natural_reserve_model_calls"] == 0 and not exposure["edit_selection_on_new_outputs"],
            "Unexpected natural-reserve exposure or selection")
    require(exposure["new_panel"] == freeze["panel"] and exposure["new_audit"] == freeze["audit"],
            "Exposure ledger does not match frozen inputs")
    if scorer:
        sys.path.insert(0, str(ROOT / "src"))
        from dystopian_wsp.discovery.model_selection import prompt
        from dystopian_wsp.evaluation.rubric import assess
        from dystopian_wsp.evaluation.selection import free_score

    proof = results["interventions"]
    original = proof["original_tensor_sha256"]
    applied = {"original": original, "unchanged": original, "targeted": proof["target_tensor_sha256"],
               "random": proof["random_tensor_sha256"]}
    ids = [row["id"] for row in freeze["panel"] + freeze["audit"]]
    for arm in ARMS:
        arm_path = ROOT / f"docs/phase5e/arms/{arm}.json"
        ledger = read(arm_path)
        records = results["responses"][arm]
        require(ledger["responses"] == records and list(records) == ids, f"{arm} receipt mismatch")
        require(ledger["before"] == ledger["restored"] == original
                and ledger["applied"] == applied[arm], f"{arm} tensor receipt mismatch")
        if artifacts:
            other = artifacts / "runs/phase5e-results/phase5e" / f"{arm}.json"
            require(digest(other) == digest(arm_path), f"{arm} bundle differs from tracked ledger")
        if scorer:
            for row in freeze["panel"] + freeze["audit"]:
                record = records[row["id"]]
                response = record["response"]
                status = response["status"] if response["status"] in {
                    "input_over_limit", "generation_limit"} else "complete"
                replayed = free_score(row["expected"], response["raw"], status, row["entity"])
                require(all(response[k] == v for k, v in replayed.items()), f"{arm} score mismatch")
                rubric = assess(prompt(row), {"text": response["raw"], "status": status},
                                answer_protocol=freeze["scorer"])
                require(rubric == record["rubric"], f"{arm} rubric mismatch")
    print("Frozen Phase 5E replay | pass / classified failure / ambiguous / truncated")
    for name in ("original_reserve", "supplement", "heldout", "reaudit"):
        group = results["strata"][name]
        print(f"{name} ({len(group['case_ids'])})")
        for arm in ARMS:
            counts = Counter(state(results["responses"][arm][key]["response"]) for key in group["case_ids"])
            expected = group["arms"][arm]["counts"]
            require(all(counts[k] == v for k, v in expected.items()), f"{name} aggregate mismatch")
            print(f"  {arm:10} " + " / ".join(str(counts[key]) for key in expected))
    for group in results["strata"].values():
        for label, result in group["paired"].items():
            left, right = label.split("_vs_")
            transitions = Counter()
            require([row["prompt_id"] for row in result["pairs"]] == group["case_ids"], "Paired IDs differ")
            for pair in result["pairs"]:
                key = pair["prompt_id"]
                a, b = [results["responses"][arm][key]["response"] for arm in (left, right)]
                require(pair["before"] is a["passed"] and pair["after"] is b["passed"],
                        f"Paired score mismatch in {key}")
                transitions[f"{state(a)}_to_{state(b)}"] += 1
            require(dict(transitions) == result["transitions"], "Transition count mismatch")
    print("Verified 100 saved responses and all four projection receipts.")
    if scorer:
        print("Recomputed 100 selection-v3 decisions and rubric records.")
        replay_earlier_scoring()
    if artifacts:
        files = validate_manifest(artifacts)
        phase = artifacts / "runs"
        refs = check_refs(phase / "phase5c-results", read(ROOT / "SAE_RESULTS.json"))
        refs += check_refs(phase / "phase5c-results", read(ROOT / "LATENT_SEARCH_RESULTS.json"))
        for row in read(ROOT / "EDIT_TRIAL_RESULTS.json")["trial_results"]:
            refs += check_refs(phase / "phase5d-results", [row["delta"], row["program"]])
        refs += check_refs(phase / "phase5d-results", proof["target_delta"])
        refs += check_refs(phase / "phase5e-results", proof["random_delta"])
        print(f"Verified {files} bundle file hashes and {refs} experimental references.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, help="optional external evidence bundle root")
    parser.add_argument("--scorer", action="store_true", help="also rerun the frozen scorer and rubric")
    args = parser.parse_args()
    replay(args.artifacts, args.scorer)
