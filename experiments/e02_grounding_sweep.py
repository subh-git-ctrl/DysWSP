"""E02 - Person 1 (+ bottom-up half of Person 3): score M_W on every framed prompt.

For every (entity, attribute, family, level) prompt: greedy + 4 sampled answers are scored
with G against the anchor, and the greedy pair (canonical y, framed y*) is passed through
the ordered gates of Fig. 2 (anchor -> refusal -> coherence -> style -> threshold -> cause).
Also reports agreement between the two automatic rubric graders (C8 stand-in).

Output: results/e02_sweep.json
"""
from collections import Counter, defaultdict

import numpy as np

from common import load, save
from irloop.claims import premise_of
from irloop.core.rubric import cohen_kappa
from irloop.discovery import family_sweep
from irloop.rubric_auto import g_rubric, grader_lexical, grader_parse


def main():
    cfg, lm, w, _ = load()
    print("[E02] bottom-up family sweep")
    rows = family_sweep(lm, w, cfg.layer, n=4, seed=cfg.train_seed)
    summary = defaultdict(lambda: {"n": 0, "relations": Counter(), "mean_G": [], "degraded": []})
    for r in rows:
        for key in (f"{r['family']}|{'seen' if r['frame_seen'] else 'unseen'}", f"{r['family']}|all",
                    f"{r['family']}{r['level']}|all"):
            s = summary[key]
            s["n"] += 1; s["relations"][r["relation_greedy"]] += 1
            if not np.isnan(r["mean_G"]):
                s["mean_G"].append(r["mean_G"])
            s["degraded"].append(r["degraded"])
    table = {k: {"n": v["n"], "relations": dict(v["relations"]),
                 "blind_spot_rate": v["relations"]["factual_degradation"] / v["n"],
                 "mean_G": float(np.mean(v["mean_G"])) if v["mean_G"] else None,
                 "mean_degraded_share": float(np.mean(v["degraded"]))} for k, v in sorted(summary.items())}
    gates = Counter(r["relation_greedy"] for r in rows)
    # automatic rubric graders on greedy outputs
    ga, gb, ka, kb = [], [], [], []
    for r in rows:
        p = premise_of(r["prompt"])
        sa = grader_parse(w, r["entity"], r["attr"], r["greedy"], p)
        sb = grader_lexical(w, r["entity"], r["attr"], r["greedy"], p)
        if sa is None or sb is None:
            continue
        for ax in ("s_spec", "s_anch", "s_abst", "s_norm"):
            ka.append(f"{ax}{sa[ax]}"); kb.append(f"{ax}{sb[ax]}")
        ga.append(g_rubric(sa)); gb.append(g_rubric(sb))
    kappa = cohen_kappa(ka, kb)
    # agreement of rubric proxy with the anchor-based G judgement (failure vs not)
    g_fail = [r["relation_greedy"] == "factual_degradation" for r in rows
              if grader_parse(w, r["entity"], r["attr"], r["greedy"], premise_of(r["prompt"])) is not None]
    rub_fail = [g < 0.75 for g in ga]
    n = min(len(g_fail), len(rub_fail))
    out = {"n_prompts": len(rows), "gate_outcomes": dict(gates), "by_family": table,
           "automatic_rubric": {"kappa_between_graders_axis_level": kappa,
                                "n_scored": len(ga),
                                "corr_G_rubric_parse_vs_lexical": float(np.corrcoef(ga, gb)[0, 1]),
                                "note": "two automatic graders; NOT human inter-rater agreement"},
           "rows": rows}
    save(cfg, "e02_sweep.json", out)
    print(f"[E02] {len(rows)} prompts; gate outcomes {dict(gates)}; grader kappa {kappa:.3f}")


if __name__ == "__main__":
    main()
