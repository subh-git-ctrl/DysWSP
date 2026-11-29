"""Dependency-free SVG plots rendered from the saved evaluation summaries."""
from html import escape


def bars(title, rows):
    rows = list(rows)
    height = 48 + 26 * len(rows)
    maximum = max([1.0, *(value for _, value in rows if value is not None)])
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="780" height="{height}" role="img">',
        f"<title>{escape(title)}</title>",
        f'<rect width="780" height="{height}" fill="white"/>',
        '<g font-family="sans-serif" fill="#16293a" font-size="13">',
        f'<text x="12" y="21" font-size="16">{escape(title)}</text>',
    ]
    for index, (label, value) in enumerate(rows):
        y = 43 + 26 * index
        lines.append(f'<text x="12" y="{y}">{escape(label)}</text>')
        if value is not None:
            lines.append(f'<rect x="355" y="{y-13}" width="{300 * value / maximum:.2f}" height="15" fill="#157f86"/>')
        label = "undefined" if value is None else f"{value:.3g}"
        lines.append(f'<text x="670" y="{y}">{label}</text>')
    return "\n".join([*lines, "</g></svg>", ""]).encode()


def failure_rates(title, summary):
    return bars(title, [(label, summary[key]) for label, key in (
        ("Original", "original_failure_rate"), ("Targeted edit", "edited_failure_rate"),
    )])


def repair_effectiveness(summary):
    return bars("Targeted repair effectiveness", (
        (label, summary[key]) for label, key in (
            ("Repair among original failures", "repair_success_rate"),
            ("Persistence among original failures", "persistent_failure_rate"),
            ("Regression among original passes", "regression_rate"),
        )
    ))


def held_out_generalization(summary):
    return failure_rates("Held-out generalization failure rates", summary)


def capability_preservation(summary):
    return failure_rates("Held-out capability preservation failure rates", summary)


def intervention_comparison(summaries):
    return bars("Targeted vs matched random edit failure rates", (
        (f"{cohort} / {arm}", row["metrics"]["edited_failure_rate"])
        for cohort, comparisons in summaries.items()
        for arm, row in comparisons.items() if arm in {"targeted", "random"}
    ))


def failure_migration(matrix):
    return bars("Paired failure migration (counts)", matrix.items())


def family_outcomes(summaries):
    return bars("Prompt family failure rates", (
        (f"{family} / {arm}", row[key]) for family, row in summaries.items()
        for arm, key in (("original", "original_failure_rate"), ("targeted", "edited_failure_rate"))
    ))
