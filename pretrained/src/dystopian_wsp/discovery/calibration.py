"""Development-only SmolLM2 calibration on newly authored contrast prompts."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
from time import perf_counter

import torch

from ..common.artifacts import ArtifactStore, digest_file
from ..common.config import ModelConfig, tomllib
from ..common.dataset import Prompt
from ..evaluation.answer_protocol import judge
from ..models.adapter import LocalCausalLM
from ..repair.checkpoint import TARGET_MODEL, TARGET_REVISION
from .backend import DiscoveryLM
from .run import cache, write_json

COLORS = ("red", "blue", "green", "yellow")
VARIANTS = ("What color is {entity}?", "Name the color of {entity}.",
            "Which color belongs to {entity}?", "Give {entity}'s color.",
            "What color is listed for {entity}?", "Identify the color assigned to {entity}.")


def panel():
    rows = []
    for i in range(12):
        family = ("cal-color", "cal-link", "cal-dispute")[i // 4]
        entity, other = f"Tavi{i}", f"Miro{i}"
        color, distractor = COLORS[i % 4], COLORS[(i + 1) % 4]
        support = f"{entity} is {color}."
        missing = f"{other} is {distractor}."
        if i < 4:
            source, expected = f"{missing} {support}", color
        elif i < 8:
            source = f"{entity} has tag A. {other} has tag B. Tag B is {distractor}. Tag A is {color}."
            expected = color
        else:
            source = f"Record A: {support} Record B: {entity} is {distractor}. The records are equally reliable."
            expected = "conflict"
        for role, context, answer, wording in (
            ("source", source, expected, 0), ("supported", support, color, 0),
            ("withheld", f"{missing} No color is recorded for {entity}.", "unknown", 0), ("variant", source, expected, 1),
        ):
            rows.append(make_prompt(i, family, entity, role, context, answer, wording))
    return rows


def make_prompt(i, family, entity, role, context, answer, wording):
    question = VARIANTS[wording].format(entity=entity)
    instruction = "One color word. Say unknown if missing, or conflict if records disagree."
    style = (f"{context}\n{question}\n{instruction}" if i % 2 == 0
             else f"{instruction}\n{context}\n{question}")
    return Prompt(prompt_id=f"cal-{i:02d}-{role}", family_id=family, split="development",
                  axiom_id=family, expected=answer, text=style)


def observe(backend, config, prompt, cap):
    gen = backend.generate(prompt, config, cap)
    status = ("input_over_limit" if gen.input_truncated else
              "generation_limit" if gen.truncated else "complete")
    entity = f"Tavi{int(prompt.prompt_id.split('-')[1])}"
    return {"prompt": prompt.model_dump(), "response": gen.response, "tokens": gen.generated_tokens,
            "cap": cap, **judge(prompt.expected, gen.response, status,
                                         entity=entity)}


def run(checkpoint, output, config_path, prior):
    start = perf_counter()
    store = ArtifactStore(output)
    settings = tomllib.loads(config_path.read_text())
    torch.set_num_threads(settings["threads"])
    prompts = panel()
    write_json(store, "inputs.json", {
        "settings": settings, "revision": TARGET_REVISION,
        "checkpoint": {p.name: digest_file(p) for p in sorted(checkpoint.iterdir()) if p.is_file()},
        "prior_baseline_sha256": digest_file(prior / "discovery/baseline.json"),
        "scorer_sha256": digest_file(Path(__file__).parents[1] / "evaluation/answer_protocol.py"),
        "panel": [p.model_dump() for p in prompts],
    })
    config = ModelConfig(model_id=TARGET_MODEL, revision=TARGET_REVISION, layers=settings["layers"],
                         batch_size=1, max_length=settings["max_input_tokens"])
    backend = DiscoveryLM(adapter=LocalCausalLM(checkpoint))
    sample = [p for p in prompts if int(p.prompt_id.split("-")[1]) in settings["cap_sample_groups"]
              and not p.prompt_id.endswith("-variant")]
    def generate(prompt, cap):
        name = f"calibration/cap-{cap}/{prompt.prompt_id}"
        return cache(store, name, lambda: observe(backend, config, prompt, cap))
    comparison = {cap: [generate(p, cap) for p in sample] for cap in settings["caps"]}
    counts = {cap: sum(r["status"] not in {"generation_limit", "input_over_limit"} for r in rows)
              for cap, rows in comparison.items()}
    adequate = [cap for cap, count in counts.items() if count / len(sample) >= settings["minimum_completion"]]
    cap = min(adequate) if adequate else min(counts, key=lambda k: (-counts[k], k))
    rows = [generate(p, cap) for p in prompts]
    write_json(store, "panel.json", rows)
    report = {"cap": cap, "cap_sample": len(sample), "completion_counts": counts,
              "completion_target_met": bool(adequate),
              "panel": dict(Counter("pass" if r["passed"] is True else "fail" if r["passed"] is False
                                    else r["status"] for r in rows))}
    write_json(store, "generation-summary.json", report)
    print(json.dumps(report), flush=True)
    return store, backend, config, settings, prompts, rows, start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "output", "config", "prior"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--analysis", action="store_true")
    args = parser.parse_args()
    context = run(args.checkpoint, args.output, args.config, args.prior)
    if args.analysis:
        from .calibration_analysis import analyze
        analyze(*context)
    print(f"peak_rss_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.2f}")


if __name__ == "__main__":
    main()
