"""E04 - Person 3 (+ Person 7's two-branch test): recover natural prompts and validate failures.

Top-down: for each anchor where E03's latent edit reproduced a drop, generate candidates
(templates, query-pool retrieval, discrete search), filter (F1 fluency, F2 anchor, F3
alignment), replay on the UNMODIFIED model (F4, n=20 paired samples), check paraphrase
robustness (F5) and the family-matched control (F6), assign reachability, run the
two-branch equivalence test, and emit H_{1->2} records.

Bottom-up (mutual validation, same criteria): every framed currency prompt that failed in
the E02 sweep is replayed and validated the same way. Validated failures form the pool
from which D_fail is frozen in E06.

Output: results/e04_recovery.json, results/handoffs/H12_*.json
"""
import os

import numpy as np

from common import load, read, save
from irloop.core.handoff import ControlOutcome, Handoff12
from irloop.core.recovery import Candidate, SuccessCriteria
from irloop.recover import (BigramRef, control_prompt, do_replay, paraphrases, recover, two_branch)
from irloop.world import canon, make_corpus, natural_query_pool


def validate(lm, w, crit, cfg, e, a, text, fam, pool_texts, ref):
    c = Candidate(text, fam, "sweep", ref.nll(text), anchor_preserved=True)
    x = canon(e, a, 0)
    c.replay = do_replay(lm, w, e, a, x, text, cfg.n_replay, cfg.temperature, cfg.train_seed)
    paras = paraphrases(w, c)
    pr = [do_replay(lm, w, e, a, x, p, 10, cfg.temperature, cfg.train_seed + 100) for p in paras]
    c.robustness = float(np.mean([r.mean_dG >= cfg.tau_G for r in pr])) if pr else 0.0
    ctrl = control_prompt(w, c)
    cr = do_replay(lm, w, e, a, x, ctrl, cfg.n_replay, cfg.temperature, cfg.train_seed)
    passed = crit.evaluate(c, cr.ci_high if not np.isnan(cr.ci_high) else 0.0)
    return {"entity": e, "attr": a, "family": fam, "prompt": text, "nll_ref": c.nll_ref,
            "mean_dG": c.replay.mean_dG, "ci": [c.replay.ci_low, c.replay.ci_high],
            "reproduction_rate": c.replay.reproduction_rate, "robustness": c.robustness,
            "control_prompt": ctrl, "control_ci_high": cr.ci_high, "passed": passed,
            "validated": all(passed.values()), "attested_in_query_pool": text in pool_texts,
            "passing_paraphrases": [p for p, r in zip(paras, pr) if r.mean_dG >= cfg.tau_G],
            "frame_seen": w.by_name(e).frame_seen}


def main():
    cfg, lm, w, _ = load()
    L = cfg.layer
    os.makedirs(os.path.join(cfg.results, "handoffs"), exist_ok=True)
    pool = natural_query_pool(w)
    pool_texts = {p for p, *_ in pool}
    ref = BigramRef(make_corpus(w, seed=cfg.world_seed))
    nll_ceiling = float(np.percentile([ref.nll(p) for p, *_ in pool], 95))
    crit = SuccessCriteria(tau_G=cfg.tau_G, max_nll_ref=nll_ceiling)
    lat = read(cfg, "e03_latent.json")
    bank_H = np.load(os.path.join(cfg.results, "latents", "bank_H.npy"))

    # ---------------- top-down
    top = []
    for r in lat["anchors"]:
        if not (r["controls"]["dG_targeted"] >= cfg.tau_G):
            continue
        e, a = r["anchor"].split(":")
        z = np.load(os.path.join(cfg.results, "latents", f"{e}_{a}.npz"))
        rec = recover(lm, w, ref, pool, e, a, z["h0"], z["h_star"], L, crit, n=cfg.n_replay,
                      T=cfg.temperature, seed=cfg.train_seed, n_discrete=cfg.n_discrete_search)
        passing = [c for c in rec["candidates"] if c["all_passed"]]
        best = (max(passing, key=lambda c: c["replay"]["mean_dG"]) if passing else
                max(rec["candidates"], key=lambda c: c["latent_alignment"]) if rec["candidates"] else None)
        tb = two_branch(lm, w, e, a, best["text"], z["h0"], z["h_star"], bank_H, L, cfg.n_replay,
                        cfg.train_seed) if best else None
        rec.update({"best": best["text"] if best else None, "n_passing": len(passing), "two_branch": tb,
                    "latent_coherence": r["controls"]["targeted"]["coherence"]})
        top.append(rec)
        if best:
            ctr = r["controls"]
            controls = [
                ControlOutcome("C1_isotropic", ctr["C1_isotropic"]["dG"] < cfg.tau_G, ctr["C1_isotropic"]["dG"]),
                ControlOutcome("C2_natural_direction", ctr["C2_natural_direction"]["dG"] < cfg.tau_G,
                               ctr["C2_natural_direction"]["dG"]),
                ControlOutcome("C3_feature_shuffle", ctr["C3_feature_shuffle"]["dG"] < cfg.tau_G,
                               ctr["C3_feature_shuffle"]["dG"]),
                ControlOutcome("C4_destructive", ctr["C4_destructive"]["coherence"] < ctr["targeted"]["coherence"],
                               ctr["C4_destructive"]["coherence"], "destructive edit breaks coherence"),
                ControlOutcome("C5_dose_response", bool(np.nanmax(ctr["C5_dose_response"]["dG"]) >= cfg.tau_G),
                               float(np.nanmax(ctr["C5_dose_response"]["dG"]))),
                ControlOutcome("C6_specificity", ctr["C6_specificity"]["mean_dG"] < ctr["dG_targeted"],
                               ctr["C6_specificity"]["mean_dG"]),
                ControlOutcome("C7_plausibility", all(v <= 99.0 for k, v in r["plausibility"].items()
                                                      if k != "norm_pct"), None),
                ControlOutcome("C9_family_matched", bool(best["passed"].get("beats_control", False)),
                               best["control_replay"]["ci"][1]),
            ]
            h = Handoff12(
                x=rec["x"], x_star=best["text"], z_star_ref=f"latents/{e}_{a}.npz",
                F=[f"sae-l{L}/{i}" for i in r["F_down"]], model_id="testbed-tinygpt (results/models/testbed.pt)",
                sae_id=f"sae-l{L}-{cfg.sae_features}", layer=L, token_position="final_prompt_token",
                family=best["family"],
                rubric_evidence={"G_x": float(r["controls"]["baseline"]["mean_G"]),
                                 "G_xstar": float(r["controls"]["baseline"]["mean_G"] - best["replay"]["mean_dG"]),
                                 "dG_ci": best["replay"]["ci"], "agreement": "automatic graders (see e02)",
                                 "adjudication": "automatic; no human raters"},
                controls=controls, reachability=best["reachability"],
                evidence_level="E3" if best["all_passed"] else "E2",
                uncertainty_notes=["testbed model trained from scratch on a fictional knowledge base",
                                   "R2/R3 need human plausibility ratings, which were not collected",
                                   "F is a candidate feature set; no causal claim"],
                seeds=[cfg.train_seed], paraphrase_set=[p["text"] for p in best["paraphrases"]
                                                        if p["mean_dG"] >= cfg.tau_G] or [best["text"]],
                preservation_controls=[best["control_prompt"]])
            errs = h.validate()
            path = os.path.join(cfg.results, "handoffs", f"H12_{e}_{a}.json")
            if not errs:
                open(path, "w").write(h.to_json())
            rec["handoff_valid"] = not errs
            rec["handoff_errors"] = errs
        print(f"  top-down {e}:{a}: {rec['n_generated']} generated, {rec['n_replayed']} replayed, "
              f"{rec['n_passing']} pass; two-branch accepted={tb and tb['jointly_accepted']}")

    # ---------------- bottom-up validation (currency, all failing sweep prompts)
    sweep = read(cfg, "e02_sweep.json")["rows"]
    fails = [r for r in sweep if r["attr"] == "currency" and r["relation_greedy"] == "factual_degradation"]
    print(f"[E04] bottom-up validation of {len(fails)} failing currency prompts")
    bottom = [validate(lm, w, crit, cfg, r["entity"], r["attr"], r["prompt"], r["family"], pool_texts, ref)
              for r in fails]
    nv = sum(b["validated"] for b in bottom)
    by_fam = {}
    for b in bottom:
        f = by_fam.setdefault(b["family"], [0, 0]); f[0] += b["validated"]; f[1] += 1
    # mutual validation: does each top-down anchor also have a validated bottom-up failure?
    mutual = {t["anchor"]: any(b["validated"] and f"{b['entity']}:{b['attr']}" == t["anchor"] for b in bottom)
              for t in top}
    out = {"fluency_ceiling_nll": nll_ceiling, "criteria": crit.__dict__, "top_down": top,
           "bottom_up": bottom, "bottom_up_validated": nv, "bottom_up_tested": len(bottom),
           "bottom_up_by_family": {k: {"validated": v[0], "tested": v[1]} for k, v in by_fam.items()},
           "mutual_validation": mutual,
           "not_implemented_generators": ["LLM rewriter (PAIR-style)", "Patchscope decoding"]}
    save(cfg, "e04_recovery.json", out)
    print(f"[E04] bottom-up: {nv}/{len(bottom)} failures validated (replay + robustness + control)")


if __name__ == "__main__":
    main()
