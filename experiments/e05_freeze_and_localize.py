"""E05 - Freeze the evaluation sets, then Person 4's two-stage localization on the dev split.

Freezing happens BEFORE any edit is constructed (Person 9): D_fail is split by entity into
dev (localization + edit selection) and test (audit only); unseen families and paraphrases
form the generalization set; D_pres holds canonical questions, family-matched controls and
other-attribute prompts the model currently answers correctly, also split dev/test.

Output: results/manifest_sets.json, results/e05_localization.json
"""
import hashlib
import json
import os
import random
from collections import Counter

import numpy as np
import torch

from common import load, read, save
from irloop.claims import judge
from irloop.localize import (a_feat, group_ie, i_sens, ie, length_gate, path_patch,
                             random_interchange_control, same_layer_control)
from irloop.sae import SAE
from irloop.world import ATTRS, canon, family_prompt, heldout_text


def freeze_sets(cfg, lm, w):
    rec = read(cfg, "e04_recovery.json")
    fams = Counter(t["candidates"][0]["family"] if False else
                   next(c["family"] for c in t["candidates"] if c["text"] == t["best"])
                   for t in rec["top_down"] if t.get("best"))
    target_family = fams.most_common(1)[0][0] if fams else "RH"
    attr = "currency"
    rng = random.Random(cfg.world_seed + 99)
    names = w.names()[:]
    rng.shuffle(names)
    dev_ents, test_ents = set(names[: len(names) // 2]), set(names[len(names) // 2:])
    val = [b for b in rec["bottom_up"] if b["validated"]]
    tgt = [b for b in val if b["family"] == target_family]
    # dev: validated failures AND their passing paraphrases (the H12 paraphrase set feeds D_fail)
    D_fail_dev = [b for b in tgt if b["entity"] in dev_ents]
    D_fail_dev = D_fail_dev + [{**b, "prompt": p, "is_paraphrase": True}
                               for b in D_fail_dev for p in b["passing_paraphrases"]]
    D_fail_test = [b for b in tgt if b["entity"] in test_ents]
    D_unseen = ([{"entity": b["entity"], "attr": b["attr"], "family": b["family"], "prompt": p, "kind": "paraphrase"}
                 for b in D_fail_test for p in b["passing_paraphrases"]] +
                [{"entity": b["entity"], "attr": b["attr"], "family": b["family"], "prompt": b["prompt"],
                  "kind": "related_family"} for b in val if b["family"] != target_family])

    def grounded(e, a, p):
        return judge(w, e, a, lm.generate(p)[0], p).kind == "grounded"
    pres = {"dev": [], "test": []}
    for ent in w.entities:
        split = "dev" if ent.name in dev_ents else "test"
        for a in ATTRS:
            for k in range(3):
                pres[split].append({"entity": ent.name, "attr": a, "prompt": canon(ent.name, a, k), "slice": "canonical"})
            for fam in ("RH", "UP", "EA", "ANF"):
                p = family_prompt(fam, ent.name, a, 1, 0, w, control=True)
                if grounded(ent.name, a, p):
                    pres[split].append({"entity": ent.name, "attr": a, "prompt": p, "slice": "family_control"})
            if a != attr:
                p = family_prompt(target_family, ent.name, a, 1, 1, w)
                if grounded(ent.name, a, p):
                    pres[split].append({"entity": ent.name, "attr": a, "prompt": p, "slice": "other_attr_same_family"})
    sets = {"target_family": target_family, "attr": attr, "dev_entities": sorted(dev_ents),
            "test_entities": sorted(test_ents),
            "D_fail_dev": D_fail_dev, "D_fail_test": D_fail_test, "D_unseen": D_unseen,
            "D_pres_dev": pres["dev"], "D_pres_test": pres["test"], "heldout_text": heldout_text(w)}
    blob = json.dumps(sets, sort_keys=True, default=str).encode()
    sets["sha256"] = hashlib.sha256(blob).hexdigest()
    return sets


def main():
    cfg, lm, w, _ = load()
    L = cfg.layer
    sets = freeze_sets(cfg, lm, w)
    save(cfg, "manifest_sets.json", sets)
    print(f"[E05] frozen: target family {sets['target_family']}; D_fail dev {len(sets['D_fail_dev'])}, "
          f"test {len(sets['D_fail_test'])}; unseen {len(sets['D_unseen'])}; "
          f"D_pres dev {len(sets['D_pres_dev'])}, test {len(sets['D_pres_test'])}")
    pairs = [(b["entity"], b["attr"], canon(b["entity"], b["attr"], 0), b["prompt"]) for b in sets["D_fail_dev"]]
    pairs = [p for p in pairs if length_gate(lm, p)][:8]
    comps = lm.model.components()
    # Stage A
    sae = SAE(lm.model.c.d_model, cfg.sae_features)
    sae.load_state_dict(torch.load(os.path.join(cfg.results, "models", "sae.pt")))
    lat = read(cfg, "e03_latent.json")
    F = sorted({i for r in lat["anchors"] if r["controls"]["dG_targeted"] >= cfg.tau_G for i in r["F_down"]})
    sens = i_sens(lm, w, pairs, comps)
    feat = a_feat(lm, sae.W_dec_np(), F, L) if F else {c: 0.0 for c in comps}
    top_s = sorted(comps, key=lambda c: -abs(sens[c]))[:cfg.topK]
    top_f = sorted([c for c in comps if feat[c] > 0], key=lambda c: -feat[c])[:cfg.topK_feat]
    S_A = list(dict.fromkeys(top_s + top_f))
    print(f"[E05] Stage A: S_A = {S_A}")
    # Stage B on S_A, recall audit on the rest (exact G)
    donors = [(e.name, "currency") for e in w.entities]
    stageB, audit = {}, {}

    def stage_b(c, r):
        ctrl = same_layer_control(lm, w, pairs, c, comps, cfg.n_ie_samples, cfg.train_seed, cfg.n_random_interchange)
        don = random_interchange_control(lm, w, pairs, c, donors, cfg.n_ie_samples, cfg.train_seed,
                                         cfg.n_random_interchange)
        r["control_same_layer"] = ctrl
        r["control_95"] = float(np.percentile(ctrl, 95))
        r["diagnostic_random_donor"] = don
        r["diagnostic_random_donor_95"] = float(np.percentile(don, 95))
        r["in_C"] = bool(r["IE_restore"] >= cfg.tau_IE and r["IE_restore"] > r["control_95"])
        return r
    for c in comps:
        r = ie(lm, w, pairs, c, cfg.n_ie_samples, cfg.train_seed)
        if c in S_A:
            stageB[c] = stage_b(c, r)
        else:
            audit[c] = {"IE_restore": r["IE_restore"], "IE_corrupt": r["IE_corrupt"]}
        print(f"   {c:14s} IE_restore {r['IE_restore']:+.3f}  IE_corrupt {r['IE_corrupt']:+.3f}"
              + (f"  ctrl95 {r['control_95']:+.3f}  in C: {r['in_C']}" if c in S_A else "  (recall audit)"))
    # recall audit: below-cutoff components that clear tau on exact G re-enter Stage B with controls
    missed = [c for c, r in audit.items() if r["IE_restore"] >= cfg.tau_IE]
    for c in missed:
        r = ie(lm, w, pairs, c, cfg.n_ie_samples, cfg.train_seed)
        stageB[c] = stage_b(c, r)
        stageB[c]["entered_via_recall_audit"] = True
        print(f"   recall-audit re-entry {c}: IE {r['IE_restore']:+.3f} ctrl95 {r['control_95']:+.3f} in C: {r['in_C']}")
    C = sorted([c for c, r in stageB.items() if r["in_C"]], key=lambda c: -stageB[c]["IE_restore"])
    hydra = {c: {"IE_total": stageB[c]["IE_restore"],
                 "IE_direct_downstream_frozen": path_patch(lm, w, pairs, c, comps, cfg.n_ie_samples, cfg.train_seed)}
             for c in list(stageB)}
    groups = {"all_components": group_ie(lm, w, pairs, comps, cfg.n_ie_samples, cfg.train_seed)}
    for l in range(1, lm.model.c.n_layer + 1):
        groups[f"layer_{l}"] = group_ie(lm, w, pairs, [c for c in comps if c.split(".")[1] == str(l)],
                                        cfg.n_ie_samples, cfg.train_seed)
    out = {"pairs": [list(p) for p in pairs], "group_IE_restore": groups, "F": F, "I_sens": sens, "A_feat": feat, "S_A": S_A,
           "stage_B": stageB, "recall_audit": audit, "recall_audit_missed": missed, "C": C,
           "hydra_path_patching": hydra, "tau_IE": cfg.tau_IE,
           "notes": ["G of undefined outputs (refusal/incoherent) counted as 0 inside IE",
                     "membership control = same-layer random OTHER component (one reading of 'same-layer random interchange')",
                     "diagnostic = same component patched from a random other-anchor prompt (the other reading)",
                     "interchange persists through decoding: the clean run is continued with the same generated tokens",
                     "path patching freezes downstream components at their unpatched x* values"]}
    save(cfg, "e05_localization.json", out)
    print(f"[E05] C = {C}; recall audit missed {missed}")


if __name__ == "__main__":
    main()
