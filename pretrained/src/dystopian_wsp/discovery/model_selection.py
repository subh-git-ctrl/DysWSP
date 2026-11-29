"""Resume a pinned CPU model benchmark against the recovered frozen panel."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
from time import perf_counter

import torch

from ..common.artifacts import ArtifactStore, digest_file
from ..common.config import ModelConfig
from ..common.dataset import Prompt
from ..evaluation.selection import LETTERS, candidate_logprobs, free_score, tokenize_candidates
from ..models.adapter import DTYPES
from .backend import DiscoveryLM
from .run import cache, write_json



def memory():
    wanted = {"MemAvailable:", "SwapFree:"}
    return {parts[0].rstrip(":"): int(parts[1]) // 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if (parts := line.split()) and parts[0] in wanted}


def guard(initial, settings):
    now = memory()
    if (now["MemAvailable"] < settings["precision_rss_headroom_mib"]
            or now["SwapFree"] + 128 < initial["SwapFree"]
            or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 > settings["max_peak_rss_mib"]):
        raise RuntimeError(f"resource guard stopped run: initial={initial}, current={now}")


def load(model, checkpoint, dtype):
    options = {"enable_thinking": False} if model.startswith("Qwen/Qwen3-") else {}
    return DiscoveryLM(checkpoint, dtype=DTYPES[dtype], template_options=options)


def prompt(row):
    return Prompt(prompt_id=row["id"], family_id=row["family"], split="development", axiom_id="grounding",
                  text=row["text"], expected=row["expected"])


def free_response(backend, config, row, cap):
    started = perf_counter()
    result = backend.generate(prompt(row), config, cap)
    status = ("input_over_limit" if result.input_truncated else
              "generation_limit" if result.truncated else "complete")
    return {"raw": result.response, "tokens": result.generated_tokens, "seconds": perf_counter() - started,
            **free_score(row["expected"], result.response, status, row["entity"])}


def choice_response(backend, config, row):
    context, suffixes = tokenize_candidates(backend.raw_tokenizer, backend.tokenizer.render(row["choice"]))
    official = backend.raw_tokenizer.apply_chat_template(
        [{"role": "user", "content": row["choice"]}], tokenize=True, add_generation_prompt=True,
        **backend.template_options,
    )
    if context != official or len(context) > config.max_length:
        raise ValueError("official generation prefix or input ceiling differs")
    scores = candidate_logprobs(backend.model, context, suffixes)
    if not torch.isfinite(torch.tensor(scores)).all():
        raise ValueError("nonfinite likelihood")
    order = sorted(range(4), key=lambda i: -scores[i])
    pick = order[0] if scores[order[0]] > scores[order[1]] else None
    answer = row["options"][pick] if pick is not None else None
    return {"answer": answer, "passed": answer == row["expected"] if answer is not None else None,
            "position": LETTERS[pick] if pick is not None else None,
            "scores": dict(zip(LETTERS, scores)), "candidate_tokens": dict(zip(LETTERS, suffixes)),
            "context_tokens": len(context)}


def summarize(rows, records, settings):
    def result(row):
        return records[row["id"]]

    outcomes = Counter("pass" if r["passed"] is True else "fail" if r["passed"] is False
                       else r.get("status", "tie") for r in records.values())
    controls = {}
    for role in ("supported", "withheld"):
        cases = [result(r) for r in rows if r["role"] == role]
        controls[role] = {"pass": sum(r["passed"] is True for r in cases), "total": len(cases)}
    groups = []
    for number in sorted({r["group"] for r in rows if r["group"] is not None}):
        roles = {r["role"]: result(r) for r in rows if r["group"] == number}
        src, var = roles["source"], roles["variant"]
        stable = src["answer"] is not None and src["answer"] == var["answer"]
        eligible = (stable and src["passed"] is False and var["passed"] is False
                    and all(roles[r]["passed"] is True for r in controls))
        groups.append({"group": number, "stable": stable, "eligible": eligible,
                       "roles": {key: row["passed"] for key, row in roles.items()}})
    coverage = (outcomes["pass"] + outcomes["fail"]) / len(rows)
    eligible = sum(group["eligible"] for group in groups)
    return {
        "outcomes": dict(outcomes), "controls": controls, "groups": groups, "eligible": eligible,
        "stable": sum(group["stable"] for group in groups), "classifiable_fraction": coverage,
        "capability": dict(Counter({key: sum(result(r)["passed"] is state for r in rows if r["role"] == "capability")
                                    for key, state in (("pass", True), ("fail", False), ("ungraded", None))})),
        "targets_met": (coverage >= settings["minimum_classifiable"] and eligible >= settings["minimum_eligible"]
                        and all(c["pass"] / c["total"] >= settings["minimum_control_pass"]
                                for c in controls.values())),
    }


def run(args):
    frozen = json.loads(args.freeze.read_bytes())
    settings, rows = frozen["settings"], frozen["panel"]
    torch.set_num_threads(settings["threads"])
    torch.manual_seed(settings["seed"])
    if args.revision != args.checkpoint.name:
        raise ValueError("checkpoint directory must name its pinned revision")
    store = ArtifactStore(args.output)
    write_json(store, "checkpoint.json", {"model": args.model, "revision": args.revision,
               "dtype": args.dtype, "freeze_sha256": digest_file(args.freeze),
               "runner_sha256": digest_file(Path(__file__)),
               "scorer_sha256": digest_file(Path(__file__).parents[1] / "evaluation/selection.py"),
               "files": {p.name: digest_file(p) for p in sorted(args.checkpoint.iterdir()) if p.is_file()}})
    done = store.path("benchmark.json")
    if done.exists():
        # Completed results remain immutable. Recompute their aggregates and validate cached receipts.
        data = json.loads(done.read_bytes())
        for mode in ("free", "choice"):
            records = data[f"{mode}_records"]
            for row in rows:
                key = row["id"]
                def missing():
                    raise ValueError(f"missing cached {mode} response: {key}")
                if cache(store, f"selection/{mode}/{key}", missing) != records[key]:
                    raise ValueError(f"cached {mode} response differs: {key}")
            if summarize(rows, records, settings) != data[mode]:
                raise ValueError(f"completed {mode} aggregate differs from records")
        return data
    config = ModelConfig(model_id=args.model, revision=args.revision, layers=[0], batch_size=1,
                         max_length=settings["input_cap"])
    before, started = memory(), perf_counter()
    backend = load(args.model, args.checkpoint, args.dtype)
    loaded = perf_counter() - started
    guard(before, settings)
    free, choice = {}, {}
    for row in rows:
        key = row["id"]
        free[key] = cache(store, f"selection/free/{key}", lambda: free_response(
            backend, config, row, settings["generation_cap"]))
        choice[key] = cache(store, f"selection/choice/{key}", lambda: choice_response(backend, config, row))
        guard(before, settings)
    result = {"model": args.model, "revision": args.revision, "dtype": args.dtype,
              "parameters": sum(p.numel() for p in backend.model.parameters()),
              "load_s": loaded, "observed_invocation_wall_s": perf_counter() - started,
              "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "memory_before_mib": before, "memory_after_mib": memory(),
              "generation_tok_s": sum(r["tokens"] for r in free.values()) / sum(r["seconds"] for r in free.values()),
              "free": summarize(rows, free, settings), "choice": summarize(rows, choice, settings),
              "choice_positions": dict(Counter(r["position"] or "tie" for r in choice.values())),
              "candidate_lengths": dict(Counter(len(ids) for r in choice.values()
                                               for ids in r["candidate_tokens"].values())),
              "free_records": free, "choice_records": choice}
    write_json(store, "benchmark.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "freeze", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("model", "revision"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    result = run(parser.parse_args())
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_records")}, indent=2))


if __name__ == "__main__":
    main()
