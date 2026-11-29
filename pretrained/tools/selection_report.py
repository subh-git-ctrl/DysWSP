"""Export small Phase 5B tables and figures from completed benchmark receipts."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def read(file):
    return json.loads(file.read_bytes())


def report(root, output):
    frozen_path = root / "frozen-selection.json"
    frozen = read(frozen_path)
    model_order = frozen["settings"]["model_order"]
    keys = {row["id"] for row in frozen["panel"]}
    results = []
    for source in sorted(root.glob("*/benchmark.json")):
        record = read(source)
        for arm in ("free", "choice"):
            if record[f"{arm}_records"].keys() != keys:
                raise ValueError(f"incomplete {arm} panel: {source.parent.name}")
        results.append({
            **{k: v for k, v in record.items() if not k.endswith("_records")},
            "format_compliant": sum(r["format_compliant"] for r in record["free_records"].values()),
            "receipt": source.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        })
    results.sort(key=lambda r: (model_order.index(r["model"]) + 1 if r["model"] in model_order else 0))
    probes = {}
    for path in sorted(root.glob("*/*.json")):
        if path.name not in {"fp32.json", "bf16.json", "fp16.json"}:
            continue
        item = read(path)
        probes.setdefault(item["model"], {})[item["dtype"]] = {
            key: value for key, value in item.items() if key != "rows"
        }
    candidates = []
    for model in model_order:
        benchmark = next((r for r in results if r["model"] == model), None)
        probe = probes.get(model, {}).get(benchmark["dtype"] if benchmark else "", {})
        eligible = bool(benchmark and benchmark["free"]["targets_met"]
                        and probe.get("mechanics", {}).get("exact_delta_replay")
                        and max(benchmark["peak_mib"], probe["peak_mib"]) <= frozen["settings"]["max_peak_rss_mib"])
        candidates.append({"model": model, "benchmarked": benchmark is not None,
                           "mechanics_validated": bool(probe.get("mechanics")), "natural_failure_gate": eligible})
    summary = {"frozen_sha256": hashlib.sha256(frozen_path.read_bytes()).hexdigest(),
               "panel_cases": len(keys), "benchmarks": results, "precision_probes": probes,
               "candidates": candidates, "natural_failure_selection": next(
                   (row["model"] for row in candidates if row["natural_failure_gate"]), None)}
    output.mkdir(parents=True, exist_ok=True)
    (output / "MODEL_COMPARISON.json").write_text(json.dumps(summary, indent=2) + "\n")
    figures = output / "docs/model-selection"
    figures.mkdir(parents=True, exist_ok=True)
    names = [row["model"].split("/")[-1] for row in results]
    with plt.rc_context({"svg.hashsalt": "phase5b", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10}):
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        bottom = [0] * len(results)
        for state, label, color in (("pass", "Pass", "#317999"), ("fail", "Classified fail", "#a43d38"),
                                    ("ambiguous", "Ambiguous", "#888996"),
                                    ("generation_limit", "Truncated", "#c38432"),
                                    ("input_over_limit", "Input limit", "#6a3e79")):
            counts = [row["free"]["outcomes"].get(state, 0) for row in results]
            ax.bar(names, counts, bottom=bottom, label=label, color=color)
            bottom = [a + b for a, b in zip(bottom, counts)]
        ax.set(title="Frozen development panel · Free-text outcomes", ylabel="Cases")
        ax.tick_params(axis="x", labelrotation=12)
        ax.legend(frameon=False, ncol=3)
        _save(fig, figures / "free-outcomes.svg")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained", sharey=True)
        for ax, arm in zip(axes, ("free", "choice")):
            for i, role in enumerate(("supported", "withheld")):
                value = [r[arm]["controls"][role]["pass"] / r[arm]["controls"][role]["total"] for r in results]
                ax.bar([x + (i - 0.5) * 0.35 for x in range(len(names))], value, width=0.34,
                       label=role.capitalize(), color=("#317999", "#c38432")[i])
            ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
            ax.set(title="Free text" if arm == "free" else "Closed choice", ylim=(0, 1.05))
            ax.legend(frameon=False)
        axes[0].set_ylabel("Fraction passing")
        _save(fig, figures / "controls.svg")
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        bottom = [0] * len(results)
        for position, color in zip("ABCD", ("#317999", "#c38432", "#77788a", "#a43d38")):
            counts = [row["choice_positions"].get(position, 0) for row in results]
            ax.bar(names, counts, bottom=bottom, label=position, color=color)
            bottom = [a + b for a, b in zip(bottom, counts)]
        ax.set(title="Closed-choice selections by position", ylabel="Cases")
        ax.tick_params(axis="x", labelrotation=12)
        ax.legend(frameon=False, ncol=4)
        _save(fig, figures / "choice-position.svg")
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
        for ax, field, label in zip(axes, ("generation_tok_s", "peak_mib"),
                                    ("Tokens per second", "Peak process RSS (MiB)")):
            ax.bar(names, [row[field] for row in results], color="#317999")
            ax.set(ylabel=label)
            ax.tick_params(axis="x", labelrotation=20)
        fig.suptitle("Generation throughput and process memory · batch one, four threads")
        _save(fig, figures / "resource-comparison.svg")


def _save(fig, path):
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    path.write_bytes(b"\n".join(line.rstrip() for line in path.read_bytes().splitlines()) + b"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report(args.results, args.output)
