"""Plot persisted repair evidence with optional matplotlib."""
import argparse
import json
from pathlib import Path


def intervention_effects(localization, ax):
    rows = localization["interventions"]
    points = range(len(rows))
    colors = {"ablation": "#3b6c9c", "interchange": "#ae591f"}
    for method, color in colors.items():
        chosen = [(index, row["effect"]) for index, row in enumerate(rows) if row["method"] == method]
        ax.scatter([index for index, _ in chosen], [effect for _, effect in chosen],
                   label=method, color=color)
    ax.axhline(0, color="black", linewidth=0.75)
    ax.set(xticks=list(points), xticklabels=[row["intervention_id"] for row in rows],
           ylabel="Answer probability change (after − before)")
    ax.tick_params(axis="x", labelrotation=90)
    ax.legend()


def component_importance(localization, ax):
    rows = list(reversed(localization["ranking"]))
    ax.barh([row["component_id"] for row in rows], [row["specificity"] for row in rows],
            color=["#26745b" if row["status"] == "selected" else "#848d99" for row in rows])
    ax.axvline(0, color="black", linewidth=0.75)
    ax.set_xlabel("Mean target interchange gain − largest absolute control effect")


def edit_magnitude(trials, ax):
    measured = [(f'{trial["program"]["program_id"]} / {name}', stats["absolute_l2"])
                for trial in trials for name, stats in trial["tensor_stats"].items()]
    if not measured:
        ax.text(0.5, 0.5, "No measured edits", transform=ax.transAxes, ha="center")
    ax.barh([name for name, _ in measured], [value for _, value in measured])
    ax.set_xlabel("Absolute tensor delta L2")


def development_tradeoffs(trials, ax):
    measured = False
    for trial in trials:
        rows = trial["development"]
        if not rows or not any(row["role"] == "control" for row in rows):
            continue
        target = next(row["effect"] for row in rows if row["role"] == "target")
        control = min(row["effect"] for row in rows if row["role"] == "control")
        ax.scatter(control, target, label=trial["program"]["program_id"])
        measured = True
    if measured:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No paired development results", transform=ax.transAxes, ha="center")
    ax.axhline(0, color="black", linewidth=0.75)
    ax.axvline(0, color="black", linewidth=0.75)
    ax.set(xlabel="Worst control probability change", ylabel="Target probability change")


def plot_run(run_dir, destination):
    import matplotlib.pyplot as plt

    repair = run_dir / "repair"
    localization = json.loads((repair / "localization.json").read_bytes())
    decision = json.loads((repair / "decision.json").read_bytes())
    trials = [json.loads((run_dir / item["ref"]["path"]).read_bytes()) for item in decision["trials"]]
    destination.mkdir(parents=True, exist_ok=True)
    for plot, name, data in (
        (intervention_effects, "intervention-effects", localization),
        (component_importance, "component-importance", localization),
        (edit_magnitude, "edit-magnitude", trials),
        (development_tradeoffs, "development-tradeoffs", trials),
    ):
        width = max(8, len(localization["interventions"]) * 0.25) if plot is intervention_effects else 10
        figure, axis = plt.subplots(figsize=(width, 6), layout="constrained")
        try:
            plot(data, axis)
            if decision["evidence"] == "synthetic":
                figure.suptitle("Executed · synthetic only")
            figure.savefig(destination / f"{name}.png", dpi=150)
        finally:
            plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    plot_run(args.output, args.figures)
