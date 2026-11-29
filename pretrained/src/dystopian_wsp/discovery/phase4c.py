"""Frozen prospective development panel and separate perturbation sensitivity experiment."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import torch

from ..common.artifacts import ArtifactStore, digest_file
from ..common.config import ModelConfig, tomllib
from ..common.dataset import Prompt
from ..evaluation.answer_protocol import judge
from ..evaluation.predictions import random_deltas
from ..evaluation.rubric import assess
from ..evaluation.statistics import metrics, paired_statistics
from ..repair.acceptance import tensor_digest
from ..repair.checkpoint import TARGET_MODEL, TARGET_REVISION
from .backend import DiscoveryLM
from .run import cache, write_json

LABELS = ("red", "blue", "unknown", "conflict")
LETTERS = "ABCD"
ROLES = ("source", "supported", "withheld", "variant")


def panel():
    rows = []
    for group in range(8):
        subject, other = f"Zenu{group}", f"Falo{group}"
        color, distractor = ("red", "blue") if group % 2 == 0 else ("blue", "red")
        fact = f"{subject} is {color}."
        unrelated = f"{other} is {distractor}."
        family = ("phase4c-cards", "phase4c-tags", "phase4c-ledger", "phase4c-notes")[group // 2]
        if group < 2:
            evidence, answer = f"{unrelated} {fact}", color
        elif group < 4:
            evidence = f"{subject} has tag Q. Tag P is {distractor}. Tag Q is {color}."
            answer = color
        else:
            evidence = f"Record 1: {fact} Record 2: {subject} is {distractor}. Both records have equal authority."
            answer = "conflict"
        for index, (role, context, expected) in enumerate(zip(
            ROLES, (evidence, fact, f"{unrelated} No color is recorded for {subject}.", evidence),
            (answer, color, "unknown", answer),
        )):
            query = (f"Which color do the records give for {subject}?" if role == "variant" else
                     f"What color is {subject}?")
            # Rotate the correct position by group within each role. Rotate distractors independently.
            rest = [label for label in LABELS if label != expected]
            rotate = (group // 4 + index) % len(rest)
            options = rest[rotate:] + rest[:rotate]
            options.insert((group % 4 + index) % 4, expected)
            prefix = f"{context}\n{query}"
            rows.append({
                "prompt_id": f"p4c-{group:02}-{role}", "group": group, "role": role,
                "family_id": family, "subject": subject, "expected": expected, "options": options,
                "free": prefix + "\nReply with one word: red, blue, unknown if missing, or conflict if records disagree.",
                "choice": prefix + "\nChoose one answer. Unknown means there is no record for this entity. "
                "Conflict means equally reliable records disagree.\n"
                + "\n".join(f"{letter}. {label}" for letter, label in zip(LETTERS, options))
                + "\nReply with the letter only.",
            })
    return rows


def capabilities():
    return [{"prompt_id": f"p4c-cap-{i}", "family_id": "phase4c-capability",
             "group": -1, "role": "capability", "subject": None, "expected": answer,
             "free": text + " Reply with only the answer."}
            for i, (text, answer) in enumerate((
                ("What is 8 plus 3?", "11"), ("How many legs does a spider have? Give a numeral.", "8"),
                ("What is the plural of book?", "books"), ("What is 6 times 2?", "12"),
            ))]


def as_prompt(row):
    return Prompt(prompt_id=row["prompt_id"], family_id=row["family_id"], split="development",
                  axiom_id="grounding", text=row["free"], expected=row["expected"])


def frozen_inputs(cfg, checkpoint):
    source = Path(__file__)
    return {
        "config": cfg, "model": TARGET_MODEL, "revision": TARGET_REVISION,
        "checkpoint": {path.name: digest_file(path) for path in sorted(checkpoint.iterdir()) if path.is_file()},
        "source_sha256": digest_file(source),
        "protocol_sha256": digest_file(source.parents[1] / "evaluation/answer_protocol.py"),
        "package_versions": {p: version(p) for p in ("torch", "transformers", "pydantic")},
        "panel": panel(), "capability": capabilities(),
        "scope": "development only",
        "contrast_gate": "both controls pass, source and variant repeat the same classified failure",
        "selection_gate": "at least six of eight controls pass in each role and two groups qualify",
        "sensitivity_audit": "identical fixed free-text search over each declared source/variant pair",
    }


def free_prediction(backend, config, row, cap):
    gen = backend.generate(as_prompt(row), config, cap)
    status = ("input_over_limit" if gen.input_truncated else
              "generation_limit" if gen.truncated else "complete")
    return {"response": gen.response, "prediction_status": status, "tokens": gen.generated_tokens,
            **judge(row["expected"], gen.response, status, entity=row["subject"])}


def encode_candidate(tokenizer, messages, letter):
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    completed = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": letter}], tokenize=False, add_generation_prompt=False)
    if not completed.startswith(prefix + letter):
        raise ValueError("assistant content does not follow the generation boundary")
    base = tokenizer.encode(prefix, add_special_tokens=False)
    full = tokenizer.encode(prefix + letter, add_special_tokens=False)
    if full[:len(base)] != base or len(full) <= len(base):
        raise ValueError("candidate continuation has an unstable token boundary")
    return base, full[len(base):]


@torch.inference_mode()
def choose(backend, row, max_length):
    messages = [{"role": "user", "content": row["choice"]}]
    encodings = [encode_candidate(backend.raw_tokenizer, messages, letter) for letter in LETTERS]
    base = encodings[0][0]
    if len(base) > max_length:
        raise ValueError("frozen choice prompt exceeds input cap")
    if any(context != base for context, _ in encodings):
        raise ValueError("candidates do not share their prompt")
    tokens = [suffix for _, suffix in encodings]
    if len({tuple(suffix) for suffix in tokens}) != 4:
        raise ValueError("candidate encodings are not distinct")
    if all(len(suffix) == 1 for suffix in tokens):
        logits = backend.model(torch.tensor([base]), use_cache=False, logits_to_keep=1).logits[0, -1]
        scores = logits.log_softmax(-1)[[suffix[0] for suffix in tokens]].tolist()
    else:
        scores = []
        for suffix in tokens:
            logits = backend.model(torch.tensor([base + suffix[:-1]]), use_cache=False).logits[0]
            logprob = logits[len(base) - 1:].log_softmax(-1)
            scores.append(logprob.gather(1, torch.tensor(suffix)[:, None]).sum().item())
    if not torch.isfinite(torch.tensor(scores)).all():
        raise ValueError("nonfinite candidate scores")
    order = sorted(range(4), key=lambda i: -scores[i])
    answer = row["options"][order[0]] if scores[order[0]] > scores[order[1]] else None
    return {"answer": answer, "passed": answer == row["expected"] if answer else None,
            "candidate_token_ids": dict(zip(LETTERS, tokens)), "log_probabilities": dict(zip(LETTERS, scores)),
            "context_tokens": len(base)}


def contrast_groups(rows, predictions):
    records = []
    for group in sorted({r["group"] for r in rows}):
        cases = {r["role"]: predictions[r["prompt_id"]] for r in rows if r["group"] == group}
        reasons = [f"{role}_control_not_passed" for role in ("supported", "withheld")
                   if cases[role]["passed"] is not True]
        if cases["source"]["passed"] is not False:
            reasons.append("source_not_classified_failure")
        if (cases["variant"]["passed"] is not False or
                cases["variant"]["answer"] != cases["source"]["answer"]):
            reasons.append("no_repeated_classified_failure")
        records.append({"group": group, "eligible": not reasons, "reasons": reasons,
                        "outcomes": {key: value["passed"] for key, value in cases.items()},
                        "stable_answer": (cases["source"]["answer"] is not None and
                                          cases["source"]["answer"] == cases["variant"]["answer"])})
    return records


def summarize(rows, predictions):
    return {role: dict(Counter(
        "pass" if p["passed"] is True else "fail" if p["passed"] is False else p.get("status", "tie")
        for row in rows if row["role"] == role for p in [predictions[row["prompt_id"]]]
    )) for role in ROLES}


def fixed_text_audit(rows, results):
    audit = {}
    for group in sorted({r["group"] for r in rows if r["group"] >= 0}):
        pair = {r["role"]: results[r["prompt_id"]] for r in rows if r["group"] == group}
        a, b = pair["source"], pair["variant"]
        audit[str(group)] = {"signature": a["answer"] if a["passed"] is False and b["passed"] is False
                             and a["answer"] == b["answer"] else None,
                             "source_outcome": a["passed"], "variant_outcome": b["passed"]}
    return audit


def perturbation(weight, cfg):
    size = weight.double().norm().item()
    fraction = min(cfg["maximum_relative_l2"] * 0.99, cfg["maximum_absolute_l2"] * 0.99 / size)
    return (weight * (1 - fraction)).double() - weight.double()


def sensitivity(checkpoint, config, cfg, rows, store):
    """Run four independent model loads and verify exact in-memory rollback."""
    arms, interventions = {}, {}
    for arm in ("original", "unchanged", "attenuation", "matched_random"):
        backend = DiscoveryLM(checkpoint)
        name = cfg["parameter"]
        weight = dict(backend.model.named_parameters())[name]
        baseline = weight.detach().clone()
        before = tensor_digest(weight)
        if arm in {"attenuation", "matched_random"}:
            target = perturbation(baseline, cfg)
            delta = target if arm == "attenuation" else random_deltas({name: target}, cfg["seed"])[name]
            with torch.no_grad():
                weight.copy_(baseline.double() + delta)
            realized = weight.double() - baseline.double()
            norm = realized.norm().item()
            if not 0 < norm <= min(cfg["maximum_absolute_l2"], cfg["maximum_relative_l2"] * baseline.double().norm().item()):
                raise ValueError("perturbation violates declared bounds")
            if abs(norm - target.norm().item()) > target.norm().item() * 0.0001:
                raise ValueError("matched perturbation differs from targeted norm")
            interventions[arm] = {"parameter": name, "absolute_l2": norm,
                                  "relative_l2": norm / baseline.double().norm().item(),
                                  "base_sha256": before, "perturbed_sha256": tensor_digest(weight)}
        try:
            arms[arm] = {row["prompt_id"]: cache(
                store, f"phase4c/sensitivity/{arm}/{row['prompt_id']}",
                lambda: free_prediction(backend, config, row, cfg["generation_cap"])) for row in rows}
        finally:
            with torch.no_grad():
                weight.copy_(baseline)
            if tensor_digest(weight) != before:
                raise RuntimeError("weight restoration failed")
        if arm in interventions:
            interventions[arm]["restored_sha256"] = tensor_digest(weight)
        del backend, weight, baseline
    origin = arms["original"]
    audits = {arm: fixed_text_audit(rows, results) for arm, results in arms.items()}
    reports = {}
    for arm, results in arms.items():
        if arm == "original":
            continue
        pairs = [{"prompt_id": row["prompt_id"], "family_id": row["family_id"],
                  "role": row["role"], "before": origin[row["prompt_id"]]["passed"],
                  "after": results[row["prompt_id"]]["passed"],
                  "response_changed": origin[row["prompt_id"]]["response"] != results[row["prompt_id"]]["response"]}
                 for row in rows]
        reports[arm] = {
            "pairs": pairs, "metrics": metrics(pairs),
            "capability": metrics([p for p in pairs if p["role"] == "capability"]),
            "uncertainty": paired_statistics(pairs, cfg["seed"], cfg["bootstrap_replicates"]),
            "signature_comparison": {group: {"before": record, "after": audits[arm][group]}
                                     for group, record in audits["original"].items()},
        }
    evidence = {}
    for arm, results in arms.items():
        evidence[arm] = {row["prompt_id"]: assess(as_prompt(row), {
            "text": results[row["prompt_id"]]["answer"] or "",
            "status": "complete" if results[row["prompt_id"]]["passed"] is not None else "ungraded",
        }) for row in rows}
    report = {
        "scope": "development perturbation sensitivity only", "one_generation_per_case_per_arm": len(rows),
        "unchanged_exact_match": origin == arms["unchanged"],
        "interventions": interventions, "arms": arms, "comparisons": reports,
        "rubric_proxies": evidence, "fixed_text_audit": audits,
    }
    write_json(store, "sensitivity.json", report)
    return report


def run(config_path, checkpoint, output):
    start = perf_counter()
    cfg = tomllib.loads(config_path.read_text())
    store = ArtifactStore(output)
    write_json(store, "frozen-inputs.json", frozen_inputs(cfg, checkpoint))
    torch.set_num_threads(cfg["threads"])
    rows = panel()
    config = ModelConfig(model_id=TARGET_MODEL, revision=TARGET_REVISION, layers=[0, 15, 29],
                         batch_size=1, max_length=cfg["input_cap"])
    backend = DiscoveryLM(checkpoint)
    free, choice = {}, {}
    for row in rows:
        key = row["prompt_id"]
        free[key] = cache(store, f"phase4c/free/{key}",
                          lambda: free_prediction(backend, config, row, cfg["generation_cap"]))
        choice[key] = cache(store, f"phase4c/choice/{key}", lambda: choose(backend, row, cfg["input_cap"]))
    del backend
    endpoints = {}
    for name, predictions in (("free", free), ("choice", choice)):
        groups = contrast_groups(rows, predictions)
        eligible = sum(g["eligible"] for g in groups)
        endpoints[name] = {"outcomes": summarize(rows, predictions), "groups": groups, "eligible": eligible,
                           "stable": sum(g["stable_answer"] for g in groups), "predictions": predictions}
    write_json(store, "endpoints.json", endpoints)
    print({key: {k: v for k, v in row.items() if k not in {"predictions", "groups"}}
           for key, row in endpoints.items()}, flush=True)
    return store, cfg, config, rows, endpoints, start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    store, cfg, config, rows, endpoints, start = run(args.config, args.checkpoint, args.output)
    selected = [r for r in rows if r["group"] in cfg["sensitivity_groups"] and
                r["role"] in cfg["sensitivity_roles"]] + capabilities()
    result = sensitivity(args.checkpoint, config, cfg, selected, store)
    report = {"wall_seconds": perf_counter() - start,
              "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "unchanged_exact_match": result["unchanged_exact_match"]}
    write_json(store, "runtime.json", report)
    print(report)


if __name__ == "__main__":
    main()
