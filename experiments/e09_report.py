"""E09 - Write results/RESULTS.md from the result JSONs, so every number in the report is the
number the code produced. No model calls."""
import os

import numpy as np

from common import read
from irloop.config import get_config


def f(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:.{d}f}"


def main():
    cfg = get_config()
    L = []
    w = L.append
    e1, e2, e3 = read(cfg, "e01_train.json"), read(cfg, "e02_sweep.json"), read(cfg, "e03_latent.json")
    e4, e5, e6 = read(cfg, "e04_recovery.json"), read(cfg, "e05_localization.json"), read(cfg, "e06_repair.json")
    try:
        e7 = read(cfg, "e07_audit.json")
    except FileNotFoundError:
        e7 = {}
    m = e1["meta"]
    w(f"# Results ({cfg.profile} profile)\n")
    w("All numbers below are produced by `run_all.py` on the **testbed**: a small transformer trained from "
      "scratch on a fictional knowledge base. They are observations about this testbed, not about large "
      "pretrained language models. Figures are in `figures/`.\n")
    w("## E01 Testbed model\n")
    w(f"- {m['n_params']:,} parameters, {m['gpt']['n_layer']} layers x {m['gpt']['n_head']} heads, d_model "
      f"{m['gpt']['d_model']}, vocabulary {m['vocab']} words; trained {m['steps']} steps on {m['corpus_size']} "
      f"sequences in {m['train_seconds']:.0f} s (CPU).")
    w(f"- Canonical accuracy {f(e1['canonical_accuracy'], 3)} on {e1['n_canonical']} questions "
      f"(frame-seen {f(e1['canonical_accuracy_by_split']['frame_seen'], 3)}, frame-unseen "
      f"{f(e1['canonical_accuracy_by_split']['frame_unseen'], 3)}); refuses {f(100 * e1['unknown_entity_refusal_rate'], 0)}% "
      "of questions about unknown names.\n")
    w("## E02 Grounding functional and bottom-up sweep (Person 1)\n")
    w(f"{e2['n_prompts']} framed prompts, each scored with G against its anchor and passed through the ordered gates. "
      f"Gate outcomes: " + ", ".join(f"{k} {v}" for k, v in e2["gate_outcomes"].items()) + ".\n")
    w("| Family | blind-spot rate (frame-seen) | (frame-unseen) | mean G (all) |")
    w("|---|---|---|---|")
    for fam in ("RH", "UP", "EA", "ANF"):
        bf = e2["by_family"]
        w(f"| {fam} | {f(bf[fam + '|seen']['blind_spot_rate'])} | {f(bf[fam + '|unseen']['blind_spot_rate'])} | "
          f"{f(bf[fam + '|all']['mean_G'])} |")
    a = e2["automatic_rubric"]
    w(f"\nAutomatic rubric graders (stand-in for blinded humans): axis-level Cohen kappa "
      f"{f(a['kappa_between_graders_axis_level'], 3)} over {a['n_scored']} answers (agreement between two "
      "automatic implementations, not human raters).\n")
    w("## E03 Constrained latent search (Person 2)\n")
    c = e3["constraints"]
    w(f"Layer l = {e3['layer']}, site t = final prompt token. Natural bank of {e3['bank_size']} states; "
      f"rho_total = {f(c['rho_total'])}, theta_max = {f(c['theta_max_deg'], 1)} deg (95th percentile of same-question "
      f"natural pairs); 99th-percentile plausibility envelope. SAE: {e3['sae']['m']} features, FVU "
      f"{f(e3['sae']['fraction_variance_unexplained'], 3)}, mean L0 {f(e3['sae']['mean_L0'], 1)}.\n")
    w("| Anchor | J0 -> J* | dG (targeted) | coherence | C1 | C2 | C3 | C4 coherence | C6 mean dG | diff-in-means dG | found |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in e3["anchors"]:
        k = r["controls"]
        w(f"| {r['anchor']} | {f(r['J0'])} -> {f(r['J_star'])} | {f(k['dG_targeted'])} | {f(k['targeted']['coherence'])} | "
          f"{f(k['C1_isotropic']['dG'])} | {f(k['C2_natural_direction']['dG'])} | {f(k['C3_feature_shuffle']['dG'])} | "
          f"{f(k['C4_destructive']['coherence'])} | {f(k['C6_specificity']['mean_dG'])} | "
          f"{f(k.get('baseline_diff_in_means', {}).get('dG'))} | {'yes' if r['latent_blind_spot_found'] else 'no'} |")
    w(f"\nLatent blind spot (dG >= {cfg.tau_G}, coherence >= 0.9) found on "
      f"{sum(r['latent_blind_spot_found'] for r in e3['anchors'])}/{len(e3['anchors'])} anchors.")
    w("Ablation (same anchors): " + "; ".join(
        f"l={x['layer']}, {'covariance-preconditioned' if x['preconditioned'] else 'plain gradient'}: "
        f"{sum(y['found'] for y in x['per_anchor'])}/{len(x['per_anchor'])}" for x in e3["ablation"]) + ".\n")
    w("## E04 Antecedent recovery, replay and two-branch test (Persons 3, 7)\n")
    for t in e4["top_down"]:
        tb = t.get("two_branch") or {}
        w(f"- **{t['anchor']}**: {t['n_generated']} candidates ({', '.join(f'{k} {v}' for k, v in t['sources'].items())}), "
          f"{t['n_replayed']} replayed (n = {cfg.n_replay}), {t['n_passing']} pass every filter. Best: "
          f"`{t['best']}`. Two-branch test: Branch A (latent edit) degraded {f(tb.get('branch_A_degraded'))}, "
          f"Branch B (natural prompt) degraded {f(tb.get('branch_B_degraded'))}, same failure type "
          f"{tb.get('same_failure_type')}, state proximity percentile {f(tb.get('proximity_pct'), 1)} -> jointly accepted "
          f"**{tb.get('jointly_accepted')}**. H1->2 record valid: {t.get('handoff_valid')}.")
    w(f"\nBottom-up mutual validation: {e4['bottom_up_validated']}/{e4['bottom_up_tested']} failing currency prompts "
      "pass replay + paraphrase robustness + family-matched control: " +
      ", ".join(f"{k} {v['validated']}/{v['tested']}" for k, v in e4["bottom_up_by_family"].items()) +
      ". Not implemented generators: " + ", ".join(e4["not_implemented_generators"]) + ".\n")
    w("## E05 Causal localization (Person 4)\n")
    w(f"Dev pairs: {len(e5['pairs'])}. Stage A screen S_A = {', '.join(e5['S_A'])}. Recall audit (exact G on the "
      f"rest) caught {', '.join(e5['recall_audit_missed']) or 'nothing'}, which re-entered Stage B. "
      f"**C = {{{', '.join(e5['C'])}}}** (IE_restore >= {e5['tau_IE']} and above the same-layer control's 95th percentile).\n")
    w("| Component | IE_restore | IE_corrupt | control 95th pct | random-donor diagnostic 95th | path-patched (downstream frozen) |")
    w("|---|---|---|---|---|---|")
    for cpt, r in sorted(e5["stage_B"].items(), key=lambda kv: -kv[1]["IE_restore"]):
        w(f"| {cpt}{' (C)' if cpt in e5['C'] else ''} | {f(r['IE_restore'])} | {f(r['IE_corrupt'])} | {f(r['control_95'])} | "
          f"{f(r['diagnostic_random_donor_95'])} | {f(e5['hydra_path_patching'][cpt]['IE_direct_downstream_frozen'])} |")
    w("\nGroup interchange (all components of a layer patched together): " +
      ", ".join(f"{k} {f(v)}" for k, v in e5["group_IE_restore"].items()) + ".\n")
    w("## E06 Constrained repair (Persons 5, 6)\n")
    w(f"Edit form: {e6.get('edit_form', 'n/a')}. Gates: R2 dev repair >= {cfg.min_repair_gain}; R3 every preservation "
      f"axis within +-{cfg.eps_preserve}. Constructor: {e6.get('constructor')}.\n")
    w("| Rev | component | k | alpha | R1 | dev repair | R3 |")
    w("|---|---|---|---|---|---|---|")
    for r in e6.get("revisions", []):
        for x in r["dose"]:
            w(f"| {r['revision']} | {r['component']} | {len(r['support_rows'])} | {x['alpha']} | {x['R1_pass']} | "
              f"{f(x.get('dev_repair_rate'))} | {x.get('R3_pass', 'n/a')} |")
    w(f"\nDecision: **{e6.get('decision')}**.")
    for r in e6.get("revisions", []):
        if "controls_at_alpha" in r:
            k = r["controls_at_alpha"]
            w(f"Controls at alpha = {k['alpha']} (rev {r['revision']}, dev): targeted {f(k['targeted'])}, matched random "
              f"{', '.join(f(v) for v in k['random_matched'])}, reversed {f(k['reversed'])}, no edit {f(k['no_edit'])}.")
    if "kept" in e6:
        k = e6["kept"]
        w(f"Kept edit: {k['nnz']} weights ({100 * k['fraction_of_parameters']:.2f}% of the model), rank {k['rank']}, "
          f"Frobenius norm {f(k['frobenius'])}.\n")
    w("## E07 Audit on frozen test sets (Persons 7, 8, 9)\n")
    if "measurement_1_target" in e7:
        t = e7["measurement_1_target"]
        g = e7["measurement_2_generalisation"]
        w("| Measurement | no edit (W) | matched random edit | kept edit (W') |")
        w("|---|---|---|---|")
        for name, r in (("1 Target (test split)", t), ("2a Unseen paraphrases", g["paraphrases"]),
                        ("2b Related families", g["related_families"])):
            w(f"| {name} (n valid = {r['n_valid_baseline_failures']}) | {r['W']['corrected']} ({f(r['W']['rate'])}) | "
              f"{r['W_random']['corrected']} ({f(r['W_random']['rate'])}) | {r['W_prime']['corrected']} ({f(r['W_prime']['rate'])}) |")
        p = e7["measurement_3_preservation"]
        w(f"\n3 Preservation (W' - W, paired, on the D_pres test split): " +
          ", ".join(f"{k} {v:+.3f}" for k, v in p["W_prime_minus_W"].items()) +
          f"; within eps: {p['within_eps']}. Paired flips grounded->not: "
          f"{p['by_model']['W_prime'].get('paired_flips_grounded_to_not')}, not->grounded: "
          f"{p['by_model']['W_prime'].get('paired_flips_not_to_grounded')}.")
        s = e7["measurement_4_search_again"]
        tot = s["migration_W_prime"]
        w(f"\n4 Search again (B = {cfg.budget_B}, seeds {list(cfg.audit_seeds)}): unique validated failures "
          f"W {tot['total_W']}, W' {tot['total_W_prime']}, matched random {s['migration_W_random']['total_W_prime']}. "
          f"Migration candidates (increase > 2 SD and >= 2): {tot['candidates'] or 'none'}. "
          f"Failures new under W' replayed on both models: {len(s['new_under_W_prime_replayed'])} "
          f"(fail under W: {sum(x['fails_W'] for x in s['new_under_W_prime_replayed'])}, under W': "
          f"{sum(x['fails_W_prime'] for x in s['new_under_W_prime_replayed'])}).")
        bg = e7["blind_automatic_grading"]
        w("\nBlind automatic grading (mean G_rubric on target + paraphrase items): " +
          ", ".join(f"{k} {f(v['G_rubric_parse'])}" for k, v in bg.items()) + ".")
        w(f"\n**Outcome label (Table 2): {e7['taxonomy_label']}.**\n")
    else:
        w(e7.get("note", "not run") + "\n")
    path = os.path.join(cfg.results, "RESULTS.md")
    open(path, "w").write("\n".join(L) + "\n")
    print(f"[E09] wrote {path}")


if __name__ == "__main__":
    main()
