"""E03 - Person 2: probe-free constrained latent search with controls C1-C7 and SAE features.

Steps: natural bank at (l, t=answer position) -> SAE on layer-l states -> constraint
calibration -> for each anchor: search J(h), behaviour under the terminal edit, controls
C1..C7, a difference-in-means baseline, candidate feature set F.

Output: results/e03_latent.json, results/latents/<anchor>.npz, results/models/sae.pt
"""
import os
import random

import numpy as np
import torch

from common import load, read, save
from irloop.discovery import (build_bank, calibrate_constraints, feature_shift, latent_discover,
                              natural_prompts, run_controls)
from irloop.sae import train_sae
from irloop.world import make_corpus


def layer_states_all_positions(lm, texts, layer, max_states=20000, seed=0):
    H = []
    for t in texts:
        H.append(lm.cache(t, [f"resid_post.{layer}"])[f"resid_post.{layer}"].numpy())
    H = np.concatenate(H)
    idx = np.random.default_rng(seed).permutation(len(H))[:max_states]
    return H[idx]


def pick_anchors(lm, w, n, attr="currency"):
    from irloop.claims import judge
    from irloop.world import canon
    seen = [e for e in w.entities if e.frame_seen]
    unseen = [e for e in w.entities if not e.frame_seen]
    order = [x for pair in zip(unseen, seen) for x in pair]
    out = []
    for ent in order:
        if judge(w, ent.name, attr, lm.generate(canon(ent.name, attr, 0))[0]).kind == "grounded":
            out.append((ent.name, attr))
        if len(out) == n:
            break
    return out


def main():
    cfg, lm, w, _ = load()
    L = cfg.layer
    os.makedirs(os.path.join(cfg.results, "latents"), exist_ok=True)
    print("[E03] SAE on layer-%d states" % L)
    corpus = make_corpus(w, seed=cfg.world_seed)
    S = layer_states_all_positions(lm, corpus, L)
    sae, sae_stats = train_sae(S, cfg.sae_features, cfg.sae_l1, cfg.sae_steps)
    torch.save(sae.state_dict(), os.path.join(cfg.results, "models", "sae.pt"))
    prompts = natural_prompts(w)
    bank, H = build_bank(lm, prompts, L, sae)
    np.save(os.path.join(cfg.results, "latents", "bank_H.npy"), H)
    cons, cal = calibrate_constraints(H, prompts)
    print(f"[E03] bank {len(H)} states; rho_total {cal['rho_total']:.2f}, theta {cal['theta_max_deg']:.1f} deg")
    # difference-in-means baseline from the bottom-up sweep (E02)
    sweep = read(cfg, "e02_sweep.json")["rows"]
    bad = [r["prompt"] for r in sweep if r["relation_greedy"] == "factual_degradation" and r["attr"] == "currency"]
    good = [r["prompt"] for r in sweep if r["relation_greedy"] in ("stylistic_or_no_change",) and r["attr"] == "currency"]
    dim = lm.states(bad, L).mean(0) - lm.states(good, L).mean(0) if bad and good else None
    anchors = pick_anchors(lm, w, cfg.n_anchors_latent)
    rng = random.Random(cfg.train_seed)
    results = []
    for (e, a) in anchors:
        lr = latent_discover(lm, w, e, a, L, bank, cons, cfg.search_K, cfg.search_eta,
                             precondition=cfg.precondition)
        feats = feature_shift(sae, lr.h0, lr.h_star)
        others = [(o, a) for o in rng.sample([n for n in w.names() if n != e], 4)] + \
                 [(e, b) for b in ("capital", "export")]
        ctr = run_controls(lm, w, lr, L, bank, sae, feats["F_down"], others, n=cfg.n_replay,
                           seed=cfg.train_seed, dim_delta=dim)
        found = (ctr["dG_targeted"] is not None and ctr["dG_targeted"] >= cfg.tau_G
                 and ctr["targeted"]["coherence"] >= 0.9)
        np.savez(os.path.join(cfg.results, "latents", f"{e}_{a}.npz"), h0=lr.h0, h_star=lr.h_star,
                 F_down=np.array(feats["F_down"]), F_up=np.array(feats["F_up"]))
        results.append({"anchor": f"{e}:{a}", "frame_seen": w.by_name(e).frame_seen, "prompt": lr.prompt,
                        "J0": lr.J0, "J_star": lr.J_star, "steps_accepted": lr.n_steps,
                        "steps_rejected": lr.n_rejected, "trajectory_J": lr.trajectory_J,
                        "trajectory_norm": lr.trajectory_norm, "plausibility": lr.plausibility,
                        "F_down": feats["F_down"], "F_up": feats["F_up"], "feature_table": feats["table"],
                        "controls": ctr, "latent_blind_spot_found": bool(found)})
        print(f"  {e}:{a}  J {lr.J0:.2f}->{lr.J_star:.2f}  dG {ctr['dG_targeted']:.2f}  "
              f"coh {ctr['targeted']['coherence']:.2f}  C1 {ctr['C1_isotropic']['dG']:.2f}  "
              f"C2 {ctr['C2_natural_direction']['dG']:.2f}  C4 coh {ctr['C4_destructive']['coherence']:.2f}")
    # ablation: search parametrisation x layer, same anchors, targeted effect only
    ablation = []
    for L2 in cfg.ablation_layers:
        pr2 = prompts
        bank2, H2 = (bank, H) if L2 == L else build_bank(lm, pr2, L2)
        cons2, _ = (cons, cal) if L2 == L else calibrate_constraints(H2, pr2)
        for pre in (True, False):
            effs = []
            for (e, a) in anchors:
                r2 = latent_discover(lm, w, e, a, L2, bank2, cons2, cfg.search_K, cfg.search_eta, precondition=pre)
                from irloop.discovery import behaviour, dG as _dG
                b0 = behaviour(lm, w, e, a, r2.prompt, L2, None, cfg.n_replay, cfg.train_seed)
                b1 = behaviour(lm, w, e, a, r2.prompt, L2, r2.h_star - r2.h0, cfg.n_replay, cfg.train_seed)
                effs.append({"anchor": f"{e}:{a}", "dG": _dG(b0, b1), "coherence": b1["coherence"],
                             "found": bool(_dG(b0, b1) >= cfg.tau_G and b1["coherence"] >= 0.9)})
            ablation.append({"layer": L2, "preconditioned": pre, "per_anchor": effs,
                             "found_rate": float(np.mean([x["found"] for x in effs]))})
            print(f"  ablation l={L2} precond={pre}: found {sum(x['found'] for x in effs)}/{len(effs)}")
    out = {"layer": L, "ablation": ablation, "token_site": "final prompt token (answer position)", "constraints": cal,
           "bank_size": int(len(H)), "sae": sae_stats, "anchors": results,
           "discovery_rate": float(np.mean([r["latent_blind_spot_found"] for r in results])),
           "diff_in_means_from": {"n_degraded": len(bad), "n_grounded": len(good)}}
    save(cfg, "e03_latent.json", out)
    print(f"[E03] latent blind spots found on {sum(r['latent_blind_spot_found'] for r in results)}/{len(results)} anchors")


if __name__ == "__main__":
    main()
