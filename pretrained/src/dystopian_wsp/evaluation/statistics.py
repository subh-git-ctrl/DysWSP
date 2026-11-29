"""Paired outcome accounting and seeded family-cluster resampling."""
from collections import Counter, defaultdict
from math import comb
import random

import numpy as np


def ratio(a, b):
    return a / b if b else None


def metrics(pairs):
    counts = Counter((row["before"], row["after"]) for row in pairs)
    repaired, persistent = counts[False, True], counts[False, False]
    stable, regressed = counts[True, True], counts[True, False]
    before, after = repaired + persistent, regressed + persistent
    total = before + stable + regressed
    return {
        "total": len(pairs), "complete_pairs": total, "inconclusive": len(pairs) - total,
        "repaired": repaired, "persistent": persistent, "stable": stable, "regressed": regressed,
        "original_failure_rate": ratio(before, total), "edited_failure_rate": ratio(after, total),
        "repair_success_rate": ratio(repaired, before), "persistent_failure_rate": ratio(persistent, before),
        "regression_rate": ratio(regressed, stable + regressed),
        "absolute_failure_rate_change": ratio(after - before, total),
        "relative_failure_rate_change": ratio(after - before, before),
    }


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return dict(sorted(groups.items()))


def paired_statistics(rows, seed, replicates):
    counts = metrics(rows)
    b, c = counts["repaired"], counts["regressed"]
    discordant = b + c
    complete = [row for row in rows if None not in (row["before"], row["after"])]
    families = list(grouped(complete, "family_id").values())
    independent = len(families) == len(complete)
    p_value = None
    if complete and independent:
        p_value = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(b, c) + 1)) / 2**discordant)
    interval = None
    if len(families) >= 2:
        rng = random.Random(seed)
        clusters = [
            (sum(int(row["before"]) - int(row["after"]) for row in group), len(group))
            for group in families
        ]
        draws = []
        for _ in range(replicates):
            sample = rng.choices(clusters, k=len(clusters))
            draws.append(sum(item[0] for item in sample) / sum(item[1] for item in sample))
        interval = np.quantile(draws, [0.025, 0.975]).tolist()
    return {
        "exact_mcnemar_p": p_value, "discordant": discordant,
        "mcnemar_status": "no_complete_pairs" if not complete else
        "clustered_pairs" if not independent else "computed_unadjusted",
        "family_cluster_bootstrap_95": interval, "families": len(families),
        "bootstrap_status": "too_few_families" if interval is None else
        "exploratory_fewer_than_ten_families" if len(families) < 10 else "computed",
        "replicates": replicates,
    }
