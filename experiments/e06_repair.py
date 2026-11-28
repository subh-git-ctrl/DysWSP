"""E06 - Persons 5-6: constrained rank-1 repair inside C with R1-R3 gates and rollback.

Uses ONLY the dev split (D_fail_dev, a fixed subsample of D_pres_dev). Test sets frozen in
E05 are never touched here.

Output: results/e06_repair.json, results/models/edited.pt (if an edit is kept),
        results/handoffs/H23.json
"""
import json
import os
import random

import numpy as np
import torch

from common import load, read, save
from irloop.repair import (Edit, apply_edit, bounds, fail_status, inspect_component, pres_status,
                           preservation_delta, r3_ok, scales_for, sha, specify)
from irloop.world import canon


def main():
    cfg, lm, w, meta = load()
    sets = read(cfg, "manifest_sets.json")
    loc = read(cfg, "e05_localization.json")
    C = loc["C"]
    dev = sets["D_fail_dev"]
    pairs = [(b["entity"], b["attr"], canon(b["entity"], b["attr"], 0), b["prompt"]) for b in dev]
    rng = random.Random(cfg.train_seed)
    # stratified dev subsample: 60 items per preservation slice (equal precision per R3 axis)
    pres_sub = []
    for sl in ("canonical", "family_control", "other_attr_same_family"):
        items = [p for p in sets["D_pres_dev"] if p["slice"] == sl]
        pres_sub += rng.sample(items, min(60, len(items)))
    held = sets["heldout_text"]
    n = cfg.n_audit_samples
    base_f = fail_status(lm, w, dev, n, cfg.train_seed, cfg.tau_G)
    base_p = pres_status(lm, w, pres_sub, held)
    d_model = lm.model.c.d_model
    s_max, r_max = 16 * d_model, 1
    log = {"C": C, "edit_form": "dW_down[j] = -alpha * s_j * u (Hu et al.-style column edit), rank 1", "baseline_dev_repair_rate": base_f["rate"],
           "baseline_dev_preservation": {k: v for k, v in base_p.items() if k != "per_item"},
           "bounds": {"b": cfg.b_coord, "s": s_max, "r": r_max, "rho": cfg.rho_frob},
           "gates": {"R2_min_dev_repair": cfg.min_repair_gain, "R3_eps": cfg.eps_preserve},
           "constructor": "rule-based stand-in for WSP reasoning (see irloop/repair.py)",
           "revisions": []}
    if not C:
        log["decision"] = "reject: C is empty (no edit without causal evidence); W' := W"
        save(cfg, "e06_repair.json", log)
        print("[E06] C empty -> no edit")
        return
    schedule = [(c, k) for c in C for k in (1, 4, 16)][:cfg.max_revisions]
    kept = None
    insp_cache = {}
    for rev, (comp, k) in enumerate(schedule, start=1):
        if comp not in insp_cache:
            insp_cache[comp] = inspect_component(lm, pairs, comp)
        insp = insp_cache[comp]
        rows = insp["neuron_order"][:k]
        entry = {"revision": rev, "component": comp, "support_rows": rows,
                 "step1_inspect": {"promoted_tokens": insp["promoted_tokens"],
                                   "suppressed_tokens": insp["suppressed_tokens"],
                                   "mean_output_difference_norm": insp["diff_norm"]},
                 "step2_specify": specify(comp, insp), "dose": []}
        for al in cfg.alphas:
            ed = Edit(comp, rows, insp["u"], al, scales_for(insp, rows))
            lm2, D = apply_edit(lm, ed)
            W0 = lm.model.blocks[int(comp.split(".")[1]) - 1].W_down.data
            b = bounds(D, W0, rows, cfg.b_coord, s_max, r_max, cfg.rho_frob)
            row = {"alpha": al, "R1": b, "R1_pass": all(b.values()), "frobenius": float(D.norm()),
                   "max_abs": float(D.abs().max())}
            if row["R1_pass"]:
                f = fail_status(lm2, w, dev, n, cfg.train_seed, cfg.tau_G)
                p = pres_status(lm2, w, pres_sub, held)
                dp = preservation_delta(base_p, p)
                row.update({"dev_repair_rate": f["rate"], "preservation_delta": dp,
                            "R2_pass": f["rate"] >= cfg.min_repair_gain, "R3_pass": r3_ok(dp, cfg.eps_preserve)})
            entry["dose"].append(row)
            print(f"  rev {rev} {comp} k={k} alpha={al}: R1 {row['R1_pass']}"
                  + (f" dev repair {row['dev_repair_rate']:.2f} R3 {row['R3_pass']}" if row["R1_pass"] else ""))
        ok = [r for r in entry["dose"] if r["alpha"] > 0 and r.get("R2_pass") and r.get("R3_pass")]
        if ok:
            best = min(ok, key=lambda r: r["alpha"])
            al = best["alpha"]
            rnd = []
            for i in range(3):
                v = np.random.default_rng(cfg.train_seed + i).standard_normal(d_model)
                v /= np.linalg.norm(v)
                lm_r, _ = apply_edit(lm, Edit(comp, rows, insp["u"], al, scales_for(insp, rows), v=v, kind="random"))
                rnd.append(fail_status(lm_r, w, dev, n, cfg.train_seed, cfg.tau_G)["rate"])
            lm_v, _ = apply_edit(lm, Edit(comp, rows, insp["u"], -al, scales_for(insp, rows), kind="reversed"))
            rev_rate = fail_status(lm_v, w, dev, n, cfg.train_seed, cfg.tau_G)["rate"]
            entry["controls_at_alpha"] = {"alpha": al, "no_edit": base_f["rate"], "random_matched": rnd,
                                          "reversed": rev_rate, "targeted": best["dev_repair_rate"]}
            beats = best["dev_repair_rate"] > max(rnd)
            entry["decision"] = "keep" if beats else "revise (does not beat matched random edit)"
            if beats:
                kept = (comp, rows, al, insp)
        else:
            entry["decision"] = "revise (no alpha passes R1-R3)"
        log["revisions"].append(entry)
        if kept:
            break
    if not kept:
        log["decision"] = "reject after %d revisions: rollback W' := W" % len(log["revisions"])
        save(cfg, "e06_repair.json", log)
        print("[E06] no edit kept -> rollback")
        return
    comp, rows, al, insp = kept
    lm2, D = apply_edit(lm, Edit(comp, rows, insp["u"], al, scales_for(insp, rows)))
    path = os.path.join(cfg.results, "models", "edited.pt")
    lm2.model.save(path, lm2.tok, {"base": "testbed.pt", "edit": {"component": comp, "rows": rows, "alpha": al}})
    np.savez(os.path.join(cfg.results, "models", "delta_W.npz"), delta=D.numpy(), u=insp["u"],
             rows=np.array(rows), alpha=al, scales=np.array(scales_for(insp, rows)))
    log["decision"] = f"keep: {comp}, rows {rows}, alpha {al}"
    log["kept"] = {"component": comp, "rows": rows, "alpha": al, "frobenius": float(D.norm()),
                   "rank": int(torch.linalg.matrix_rank(D)), "nnz": int((D != 0).sum()),
                   "fraction_of_parameters": int((D != 0).sum()) / meta.get("n_params", 1)}
    save(cfg, "e06_repair.json", log)
    W = torch.load(os.path.join(cfg.results, "models", "testbed.pt"), weights_only=False)["state"]
    h23 = {"W": "models/testbed.pt", "W_prime": "models/edited.pt", "delta_W": "models/delta_W.npz",
           "C": loc["C"], "IE_scores": {c: loc["stage_B"][c]["IE_restore"] for c in loc["C"]},
           "tau_IE": cfg.tau_IE, "eps": cfg.eps_preserve, "edit_log": "e06_repair.json",
           "edit_log_sha256": sha(json.dumps(log, sort_keys=True, default=str).encode()),
           "manifest_sets_sha256": sets["sha256"],
           "delta_W_sha": sha(D.numpy())}
    os.makedirs(os.path.join(cfg.results, "handoffs"), exist_ok=True)
    json.dump(h23, open(os.path.join(cfg.results, "handoffs", "H23.json"), "w"), indent=1)
    print(f"[E06] kept edit {log['decision']}  ({log['kept']['nnz']} weights changed)")


if __name__ == "__main__":
    main()
