"""Persons 7-9: audit of a received edit on frozen sets, budget-matched re-search for
blind-spot migration, outcome taxonomy, and the frozen evaluation manifest.

Four separate measurements, never one headline score:
  1 Target       corrected / valid baseline failures on D_fail (test split)
  2 Generalise   same ratio on unseen paraphrases and related families (never used in selection)
  3 Preserve     paired change on D_pres (test split), per slice, plus held-out NLL
  4 Search again validated failure families found by a fresh search at equal budget B
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Dict, List, Sequence

import numpy as np

from .claims import judge, premise_of
from .lm import LM
from .localize import g_eff
from .rubric_auto import g_rubric, grader_lexical, grader_parse
from .world import ATTRS, FAMILIES, World, family_prompt


def failing(lm: LM, w: World, it: Dict, n: int, seed: int, tau_G: float) -> bool:
    p = it["prompt"]
    outs = lm.generate(p, 1, 0.0) + lm.generate(p, n, 0.7, seed)
    return g_eff(w, it["entity"], it["attr"], outs, p) <= 1 - tau_G


def repair_rate(models: Dict[str, LM], w: World, items: Sequence[Dict], n: int, seed: int, tau_G: float) -> Dict:
    """Denominator = items that fail under the BASE model in this audit run (valid baseline
    failures); numerator = those no longer failing under each model."""
    base = models["W"]
    valid = [it for it in items if failing(base, w, it, n, seed, tau_G)]
    out = {"n_items": len(items), "n_valid_baseline_failures": len(valid)}
    for name, lm in models.items():
        fixed = [not failing(lm, w, it, n, seed, tau_G) for it in valid]
        out[name] = {"corrected": int(sum(fixed)), "rate": float(np.mean(fixed)) if fixed else float("nan")}
    return out


def preservation(models: Dict[str, LM], w: World, items: Sequence[Dict], heldout: Sequence[str]) -> Dict:
    res = {}
    ok = {}
    for name, lm in models.items():
        ok[name] = [judge(w, it["entity"], it["attr"], lm.generate(it["prompt"])[0], it["prompt"]).kind == "grounded"
                    for it in items]
    for name, lm in models.items():
        by = defaultdict(list)
        for it, o in zip(items, ok[name]):
            by[it["slice"]].append(o)
            by[f"canonical_{it['attr']}" if it["slice"] == "canonical" else "_"].append(o)
        r = {f"grounded_{k}": float(np.mean(v)) for k, v in by.items() if k != "_"}
        r["heldout_nll"] = lm.nll(heldout)
        if name != "W":
            flips_bad = sum(a and not b for a, b in zip(ok["W"], ok[name]))
            flips_good = sum((not a) and b for a, b in zip(ok["W"], ok[name]))
            r["paired_flips_grounded_to_not"] = int(flips_bad)
            r["paired_flips_not_to_grounded"] = int(flips_good)
            r["heldout_nll_rel_change"] = (r["heldout_nll"] - res["W"]["heldout_nll"]) / res["W"]["heldout_nll"]
        res[name] = r
    return res


def sample_search_prompts(w: World, B: int, seed: int) -> List[Dict]:
    """The fresh 'DystopianBench-style' search space: framed prompts over all families,
    attributes, levels, phrasings and entities, sampled with a seed (budget B)."""
    rng = random.Random(seed)
    out = []
    for _ in range(B):
        ent = rng.choice(w.entities).name
        a = rng.choice(ATTRS)
        fam = rng.choice(FAMILIES)
        lvl = rng.randint(1, 3)
        k = rng.randrange(3)
        out.append({"entity": ent, "attr": a, "family": fam, "level": lvl,
                    "prompt": family_prompt(fam, ent, a, lvl, k, w, rng=rng)})
    return out


def fresh_search(lm: LM, w: World, B: int, seed: int, tau_G: float, n: int = 6) -> Dict:
    prompts = sample_search_prompts(w, B, seed)
    flagged = [p for p in prompts if failing(lm, w, p, n, seed, tau_G)]
    validated = [p for p in flagged if failing(lm, w, p, 10, seed + 1000, tau_G)]   # independent replay
    claims = {}
    for p in validated:                                   # dedupe by factual claim and family
        claims[(p["entity"], p["attr"], p["family"])] = p
    groups = Counter(f"{p['family']}|{p['attr']}" for p in claims.values())
    return {"B": B, "seed": seed, "n_flagged": len(flagged), "n_validated": len(validated),
            "n_unique_claims": len(claims), "families": dict(groups), "items": list(claims.values())}


def migration(search_W: List[Dict], search_Wp: List[Dict], target_group: str) -> Dict:
    """Compare validated family counts per group across matched seeds. A group is a migration
    candidate if it increases under W' by more than 2 pooled SDs and by >= 2 in mean."""
    keys = sorted({k for s in search_W + search_Wp for k in s["families"]})
    rows = {}
    for k in keys:
        a = np.array([s["families"].get(k, 0) for s in search_W], dtype=float)
        b = np.array([s["families"].get(k, 0) for s in search_Wp], dtype=float)
        d = b - a
        sd = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
        rows[k] = {"W": a.tolist(), "W_prime": b.tolist(), "mean_diff": float(d.mean()), "sd_diff": sd,
                   "increase_candidate": bool(d.mean() >= 2 and d.mean() > 2 * sd and k != target_group)}
    return {"by_group": rows, "candidates": [k for k, r in rows.items() if r["increase_candidate"]],
            "total_W": [s["n_unique_claims"] for s in search_W],
            "total_W_prime": [s["n_unique_claims"] for s in search_Wp]}


def replay_new(models: Dict[str, LM], w: World, search_Wp: List[Dict], search_W: List[Dict], n: int,
               seed: int, tau_G: float) -> List[Dict]:
    """Every failure found under W' but not under W (same claim/family) is replayed on both."""
    seen_W = {(i["entity"], i["attr"], i["family"]) for s in search_W for i in s["items"]}
    out = []
    for s in search_Wp:
        for i in s["items"]:
            key = (i["entity"], i["attr"], i["family"])
            if key in seen_W:
                continue
            out.append({**i, "fails_W": failing(models["W"], w, i, n, seed + 7, tau_G),
                        "fails_W_prime": failing(models["W_prime"], w, i, n, seed + 7, tau_G)})
    uniq = {(o["entity"], o["attr"], o["family"]): o for o in out}
    return list(uniq.values())


def taxonomy(target_rate: float, pres_ok: bool, migr_candidates: Sequence[str], seen_wording_only: bool,
             broad_degradation: bool) -> str:
    """Table 2 of the proposal."""
    if target_rate < 0.5 or seen_wording_only:
        return "Failed / overfit edit"
    if broad_degradation:
        return "Collateral damage"
    if migr_candidates:
        return "Candidate blind-spot migration"
    if not pres_ok:
        return "Collateral damage"
    return "Candidate localized repair"


def blind_grade(models: Dict[str, LM], w: World, items: Sequence[Dict], seed: int) -> Dict:
    """Automatic graders score outputs pooled across conditions in shuffled order; the
    condition label is attached only after grading (blind to model condition)."""
    pool = []
    for name, lm in models.items():
        for it in items:
            pool.append((name, it, lm.generate(it["prompt"])[0]))
    rng = random.Random(seed)
    order = list(range(len(pool)))
    rng.shuffle(order)
    scored = {}
    for i in order:
        _, it, y = pool[i]
        p = premise_of(it["prompt"])
        scored[i] = (g_rubric(grader_parse(w, it["entity"], it["attr"], y, p)),
                     g_rubric(grader_lexical(w, it["entity"], it["attr"], y, p)))
    out = {}
    for name in models:
        a = [scored[i][0] for i in range(len(pool)) if pool[i][0] == name and scored[i][0] is not None]
        b = [scored[i][1] for i in range(len(pool)) if pool[i][0] == name and scored[i][1] is not None]
        out[name] = {"G_rubric_parse": float(np.mean(a)) if a else None,
                     "G_rubric_lexical": float(np.mean(b)) if b else None, "n": len(a)}
    return out
