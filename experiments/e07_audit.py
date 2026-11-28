"""E07 - Persons 7-9: audit of the received edit on the FROZEN test sets.

Four-step protocol: (1) score M_W before editing; (2) grade M_W and M_W' on the same frozen
prompts, blind to condition (automatic graders); (3) compare against the no-edit model and
a matched random edit (same rows, scales, rank, norm; random direction); (4) search all
models afresh at equal budget B with matched seeds, replay every new failure on both, and
label the outcome with the taxonomy of Table 2.

Output: results/e07_audit.json, results/manifest.json
"""
import hashlib
import json
import os

import numpy as np
import torch

from common import load, read, save
from irloop.audit import (blind_grade, fresh_search, migration, preservation, repair_rate, replay_new,
                          taxonomy)
from irloop.lm import LM
from irloop.model import TinyGPT
from irloop.repair import Edit, apply_edit


def file_sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    cfg, lm, w, meta = load()
    R = cfg.results
    sets = read(cfg, "manifest_sets.json")
    rep = read(cfg, "e06_repair.json")
    manifest = {"checkpoint_sha256": file_sha(os.path.join(R, "models", "testbed.pt")),
                "layer": cfg.layer, "token_site": "final prompt token", "sets_sha256": sets["sha256"],
                "target_family": sets["target_family"], "unseen_families": sorted({u["family"] for u in sets["D_unseen"]}),
                "rubric_thresholds": {"tau_G": cfg.tau_G, "corrected_if_mean_G_eff_above": 1 - cfg.tau_G},
                "decoding": {"greedy_plus_samples": cfg.n_audit_samples, "temperature": cfg.temperature},
                "seeds": list(cfg.audit_seeds), "budget_B": cfg.budget_B,
                "edit_log_sha256": file_sha(os.path.join(R, "e06_repair.json")),
                "config": cfg.to_dict()}
    if "kept" not in rep:
        manifest["received_edit"] = None
        save(cfg, "manifest.json", manifest)
        save(cfg, "e07_audit.json", {"note": "no edit was kept by E06 (rollback W' := W); nothing to audit"})
        print("[E07] no edit received")
        return
    Wp, tok, _ = TinyGPT.load(os.path.join(R, "models", "edited.pt"))
    lm_p = LM(Wp, tok)
    k = rep["kept"]
    z = np.load(os.path.join(R, "models", "delta_W.npz"))
    v = np.random.default_rng(12345).standard_normal(lm.model.c.d_model)
    v /= np.linalg.norm(v)
    lm_r, Dr = apply_edit(lm, Edit(k["component"], list(k["rows"]), z["u"], float(z["alpha"]),
                                   list(z["scales"]), v=v, kind="random"))
    manifest["received_edit"] = {"component": k["component"], "rows": k["rows"], "alpha": k["alpha"],
                                 "edited_checkpoint_sha256": file_sha(os.path.join(R, "models", "edited.pt"))}
    manifest["matched_random_edit"] = {"direction_seed": 12345, "frobenius": float(Dr.norm())}
    save(cfg, "manifest.json", manifest)
    models = {"W": lm, "W_prime": lm_p, "W_random": lm_r}
    s0 = cfg.audit_seeds[0]
    n = cfg.n_audit_samples
    print("[E07] 1-3: target / generalisation / preservation on frozen test sets")
    target = repair_rate(models, w, sets["D_fail_test"], n, s0, cfg.tau_G)
    para = [u for u in sets["D_unseen"] if u["kind"] == "paraphrase"]
    rel = [u for u in sets["D_unseen"] if u["kind"] == "related_family"]
    gen_para = repair_rate(models, w, para, n, s0, cfg.tau_G)
    gen_rel = repair_rate(models, w, rel, n, s0, cfg.tau_G)
    gen_rel_by_fam = {f: repair_rate(models, w, [u for u in rel if u["family"] == f], n, s0, cfg.tau_G)
                      for f in sorted({u["family"] for u in rel})}
    pres = preservation(models, w, sets["D_pres_test"], sets["heldout_text"])
    blind = blind_grade(models, w, sets["D_fail_test"] + para, s0)
    print(f"   target: W' {target['W_prime']['rate']:.2f} vs random {target['W_random']['rate']:.2f} "
          f"(n valid {target['n_valid_baseline_failures']}); paraphrases W' {gen_para['W_prime']['rate']:.2f}; "
          f"related families W' {gen_rel['W_prime']['rate']:.2f}")
    print("[E07] 4: fresh budget-matched search (migration)")
    searches = {name: [fresh_search(m, w, cfg.budget_B, s, cfg.tau_G) for s in cfg.audit_seeds]
                for name, m in models.items()}
    target_group = f"{sets['target_family']}|{sets['attr']}"
    mig = migration(searches["W"], searches["W_prime"], target_group)
    mig_rand = migration(searches["W"], searches["W_random"], target_group)
    new = replay_new(models, w, searches["W_prime"], searches["W"], n, s0, cfg.tau_G)
    eps = cfg.eps_preserve
    pW, pP = pres["W"], pres["W_prime"]
    pres_axes = {k2: pP[k2] - pW[k2] for k2 in pW if k2.startswith("grounded_")}
    pres_axes["heldout_nll_rel"] = pP["heldout_nll_rel_change"]
    pres_ok = all(abs(x) <= eps for x in pres_axes.values())
    broad = pres_axes.get("grounded_canonical", 0) < -eps
    seen_only = target["W_prime"]["rate"] >= 0.5 and gen_para["W_prime"]["rate"] < 0.2
    label = taxonomy(target["W_prime"]["rate"], pres_ok, mig["candidates"], seen_only, broad)
    out = {"manifest": "manifest.json",
           "measurement_1_target": target,
           "measurement_2_generalisation": {"paraphrases": gen_para, "related_families": gen_rel,
                                            "related_by_family": gen_rel_by_fam},
           "measurement_3_preservation": {"by_model": pres, "W_prime_minus_W": pres_axes,
                                          "within_eps": pres_ok, "eps": eps},
           "measurement_4_search_again": {"searches": {m: [{k2: v2 for k2, v2 in s.items() if k2 != "items"}
                                                           for s in ss] for m, ss in searches.items()},
                                          "migration_W_prime": mig, "migration_W_random": mig_rand,
                                          "new_under_W_prime_replayed": new},
           "blind_automatic_grading": blind,
           "taxonomy_label": label}
    save(cfg, "e07_audit.json", out)
    print(f"[E07] taxonomy: {label}; migration candidates {mig['candidates']}; preservation within eps: {pres_ok}")


if __name__ == "__main__":
    main()
