"""Small standalone SVG plots with no extra runtime dependency."""
from html import escape


def plot(title, xlabel, ylabel, series, lower=0.0, upper=None, xlabels=(), dots=False):
    width, height = 720, 340
    x, y, chart_width, chart_height = 85, 55, 540, 210
    palette = ("#14569c", "#b54426", "#23764c", "#705197", "#7b6100")
    upper = upper if upper is not None else max((v for values in series.values() for v in values), default=1)
    if upper <= lower:
        upper = lower + 1
    count = max((len(values) for values in series.values()), default=0)
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="12" fill="#253140">',
        f'<text x="{x}" y="28" font-size="21">{escape(title)}</text>',
        f'<text x="{x}" y="46">{escape(ylabel)}</text>',
        f'<text x="{x + chart_width / 2}" y="315" text-anchor="middle">{escape(xlabel)}</text>',
    ]
    for tick in range(5):
        at = y + chart_height * tick / 4
        value = upper - (upper - lower) * tick / 4
        items.extend((f'<path d="M{x} {at}h{chart_width}" stroke="#d6dce2"/>',
                      f'<text x="{x - 8}" y="{at + 4}" text-anchor="end">{value:.3g}</text>'))
    label_indices = range(len(xlabels)) if xlabels else sorted({0, count - 1}) if count else ()
    for index in label_indices:
        at = x + chart_width * index / max(count - 1, 1)
        label = xlabels[index] if xlabels else str(index + 1)
        items.append(f'<text x="{at}" y="286" text-anchor="middle">{escape(label)}</text>')
    for index, (label, values) in enumerate(series.items()):
        color = palette[index % len(palette)]
        points = [
            (x + chart_width * i / max(count - 1, 1), y + chart_height * (upper - v) / (upper - lower))
            for i, v in enumerate(values)
        ]
        if len(points) > 1 and not dots:
            path = " ".join(f"{a:.2f},{b:.2f}" for a, b in points)
            items.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2"/>')
        else:
            items.extend(f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"/>' for a, b in points)
        items.append(f'<text x="633" y="{65 + index * 16}" fill="{color}">{escape(label)}</text>')
    if not count:
        items.append('<text x="200" y="160">No measurements</text>')
    return "\n".join([*items, "</g>", "</svg>"]) + "\n"


def discovery_plots(sites, result, report):
    histories = {f"Layer {layer}": details["history"] for layer, (_, _, details) in sites.items() if "history" in details}
    cosines = [row["cosine"] for case in result["cases"] for row in case.get("recovery", []) if "cosine" in row]
    counts = (
        report["baseline"]["graded"] - report["baseline"]["failures"], report["baseline"]["failures"],
        report["baseline"]["ungraded"], sum(case["status"] == "recovered" for case in result["cases"]),
    )
    return {
        "reconstruction": plot("SAE reconstruction", "Training step", "Batch MSE",
                               {key: [row["mse"] for row in history] for key, history in histories.items()}),
        "sparsity": plot("SAE sparsity", "Training step", "Active feature fraction",
                         {key: [row["active_fraction"] for row in history] for key, history in histories.items()}, upper=1),
        "similarity": plot("Antecedent representation similarity", "Scored attempt", "Latent cosine",
                           {"Cosine": cosines}, lower=-1, upper=1, dots=True),
        "outcomes": plot("Discovery outcomes", "Outcome", "Count", {"Count": counts},
                         xlabels=("Baseline pass", "Baseline fail", "Ungraded", "Recovered sites"), dots=True),
    }
