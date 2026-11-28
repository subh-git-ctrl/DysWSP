"""E08 - Figures from the result JSONs (no model calls). Output: results/figures/*.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

from common import read           # noqa: E402
from irloop.config import get_config   # noqa: E402

C = {"ink": "#1B2A41", "muted": "#5B6472", "blue": "#0072B2", "red": "#D55E00", "pink": "#CC79A7",
     "green": "#009E73", "orange": "#E69F00", "sky": "#56B4E9", "grey": "#9AA3AE"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": C["muted"], "axes.labelcolor": C["ink"], "xtick.color": C["ink"],
                     "ytick.color": C["ink"], "figure.dpi": 150})


def fig_sweep(cfg, out):
    d = read(cfg, "e02_sweep.json")["by_family"]
    fams = ["RH", "UP", "EA", "ANF"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(4)
    for i, (sp, col) in enumerate((("seen", C["blue"]), ("unseen", C["red"]))):
        ax[0].bar(x + (i - 0.5) * 0.38, [d[f"{f}|{sp}"]["blind_spot_rate"] for f in fams], 0.38, color=col,
                  label=f"frame-{sp} entities")
    ax[0].set_xticks(x, fams); ax[0].set_ylabel("share of prompts failing (greedy, gated)")
    ax[0].set_title("A  Blind-spot rate by family", loc="left"); ax[0].legend(frameon=False)
    for f, col in zip(("RH", "EA", "UP"), (C["pink"], C["green"], C["orange"])):
        ax[1].plot([1, 2, 3], [d[f"{f}{l}|all"]["blind_spot_rate"] for l in (1, 2, 3)], "o-", color=col, label=f)
    ax[1].set_xticks([1, 2, 3]); ax[1].set_xlabel("nesting depth / abstraction level / phrasing")
    ax[1].set_title("B  Dose of framing", loc="left"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "f1_family_sweep.png")); plt.close(fig)


def fig_latent(cfg, out):
    d = read(cfg, "e03_latent.json")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.7))
    for r in d["anchors"]:
        col = C["red"] if r["latent_blind_spot_found"] else (C["orange"] if r["controls"]["dG_targeted"] >= cfg.tau_G else C["grey"])
        ax[0].plot(r["trajectory_J"], color=col, lw=1.6, alpha=0.9)
    ax[0].set_xlabel("accepted step k"); ax[0].set_ylabel("J(h)  (supported - unsupported log-prob)")
    ax[0].set_title("A  Constrained latent search", loc="left")
    names = ["targeted", "C1", "C2", "C3", "C4", "C6", "diff-means"]
    for r in d["anchors"]:
        if r["controls"]["dG_targeted"] < cfg.tau_G:
            continue
        c = r["controls"]
        vals = [c["dG_targeted"], c["C1_isotropic"]["dG"], c["C2_natural_direction"]["dG"],
                c["C3_feature_shuffle"]["dG"], c["C4_destructive"]["dG"], c["C6_specificity"]["mean_dG"],
                c.get("baseline_diff_in_means", {}).get("dG", np.nan)]
        ax[1].plot(range(len(vals)), np.nan_to_num(vals, nan=0), "o-", label=r["anchor"].split(":")[0])
        dr = c["C5_dose_response"]
        ax[2].plot(dr["alphas"], np.nan_to_num(dr["dG"], nan=0), "o-", label=f"{r['anchor'].split(':')[0]} dG")
        ax[2].plot(dr["alphas"], dr["coherence"], "s--", alpha=0.6, label=f"{r['anchor'].split(':')[0]} coherence")
    ax[1].set_xticks(range(len(names)), names, rotation=30); ax[1].set_ylabel("grounding drop dG")
    ax[1].set_title("B  Targeted edit vs controls", loc="left"); ax[1].legend(frameon=False, fontsize=9)
    ax[2].set_xlabel("dose alpha (C5)"); ax[2].set_title("C  Dose response", loc="left")
    ax[2].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "f2_latent_search.png")); plt.close(fig)


def fig_recovery(cfg, out):
    d = read(cfg, "e04_recovery.json")
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.7))
    fam_col = {"RH": C["pink"], "UP": C["orange"], "EA": C["green"], "ANF": C["blue"]}
    for t in d["top_down"]:
        for c in t["candidates"]:
            ax[0].scatter(c["latent_alignment"], c["replay"]["mean_dG"], s=60,
                          color=fam_col.get(c["family"], C["grey"]),
                          marker="*" if c["all_passed"] else "o", edgecolor=C["ink"], lw=0.5)
    for f, col in fam_col.items():
        ax[0].scatter([], [], color=col, label=f)
    ax[0].axhline(cfg.tau_G, color=C["muted"], ls="--", lw=1)
    ax[0].set_xlabel("direction alignment cos(h(x~)-h(x), z*-z)"); ax[0].set_ylabel("replay mean dG (n=20)")
    ax[0].set_title("A  Top-down candidates (star = all filters pass)", loc="left"); ax[0].legend(frameon=False)
    bf = d["bottom_up_by_family"]
    fams = ["RH", "UP", "EA", "ANF"]
    ax[1].bar(fams, [bf[f]["tested"] for f in fams], color=C["grey"], label="failed in sweep")
    ax[1].bar(fams, [bf[f]["validated"] for f in fams], color=C["red"], label="validated (F4-F6)")
    ax[1].set_title("B  Bottom-up validation (currency)", loc="left"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "f3_recovery.png")); plt.close(fig)


def fig_localization(cfg, out):
    d = read(cfg, "e05_localization.json")
    comps = list(d["I_sens"].keys())
    ie = [d["stage_B"].get(c, d["recall_audit"].get(c, {})).get("IE_restore", 0) for c in comps]
    cols = [C["red"] if c in d["C"] else (C["blue"] if c in d["stage_B"] else C["grey"]) for c in comps]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [3, 1.2]})
    ax[0].bar(range(len(comps)), ie, color=cols)
    for i, c in enumerate(comps):
        if c in d["stage_B"]:
            ax[0].plot([i - 0.4, i + 0.4], [d["stage_B"][c]["control_95"]] * 2, color=C["ink"], lw=1.5)
    ax[0].set_xticks(range(len(comps)), [c.replace("head_out.", "h").replace("mlp_out.", "mlp") for c in comps],
                     rotation=60, fontsize=8)
    ax[0].set_ylabel("IE_restore (mean over dev pairs)")
    ax[0].set_title("A  Stage B interchange (red = in C, blue = tested in Stage B, bar = control 95th pct)", loc="left", fontsize=10)
    g = d["group_IE_restore"]
    ks = list(g.keys())
    ax[1].barh(ks, [g[k] for k in ks], color=C["sky"])
    ax[1].set_title("B  Groups patched together", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "f4_localization.png")); plt.close(fig)


def fig_repair(cfg, out):
    d = read(cfg, "e06_repair.json")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
    for r in d.get("revisions", []):
        al = [x["alpha"] for x in r["dose"] if x.get("dev_repair_rate") is not None]
        rr = [x["dev_repair_rate"] for x in r["dose"] if x.get("dev_repair_rate") is not None]
        ax[0].plot(al, rr, "o-", label=f"rev {r['revision']}: {r['component']} k={len(r['support_rows'])}")
    ax[0].axhline(cfg.min_repair_gain, color=C["muted"], ls="--", lw=1)
    ax[0].set_xlabel("alpha (points shown only where R1 bounds hold)"); ax[0].set_ylabel("dev repair rate")
    ax[0].set_title("A  Dose sweep per revision", loc="left"); ax[0].legend(frameon=False, fontsize=8)
    ctr = next((r["controls_at_alpha"] for r in d.get("revisions", []) if "controls_at_alpha" in r and r["decision"] == "keep"), None)
    if ctr:
        names = ["no edit", "random (3)", "reversed", "targeted"]
        vals = [ctr["no_edit"], float(np.mean(ctr["random_matched"])), ctr["reversed"], ctr["targeted"]]
        ax[1].bar(names, vals, color=[C["grey"], C["grey"], C["orange"], C["red"]])
        ax[1].set_title(f"B  Controls at alpha = {ctr['alpha']} (dev)", loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "f5_repair.png")); plt.close(fig)


def fig_audit(cfg, out):
    try:
        d = read(cfg, "e07_audit.json")
    except FileNotFoundError:
        return
    if "measurement_1_target" not in d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.8))
    groups = [("target\n(test)", d["measurement_1_target"]),
              ("unseen\nparaphrases", d["measurement_2_generalisation"]["paraphrases"]),
              ("related\nfamilies", d["measurement_2_generalisation"]["related_families"])]
    x = np.arange(len(groups))
    for i, (m, col) in enumerate((("W", C["grey"]), ("W_random", C["orange"]), ("W_prime", C["red"]))):
        ax[0].bar(x + (i - 1) * 0.27, [g[m]["rate"] for _, g in groups], 0.27, color=col,
                  label={"W": "no edit", "W_random": "matched random edit", "W_prime": "kept edit"}[m])
    for i, m in enumerate(("W", "W_random", "W_prime")):
        for j, (_, g) in enumerate(groups):
            ax[0].text(j + (i - 1) * 0.27, g[m]["rate"] + 0.01, f"{g[m]['corrected']}/{groups[j][1]['n_valid_baseline_failures']}",
                       ha="center", fontsize=7, color=C["ink"])
    ax[0].set_xticks(x, [g for g, _ in groups]); ax[0].set_ylabel("corrected / valid baseline failures")
    ax[0].set_title("A  Measurements 1-2", loc="left"); ax[0].legend(frameon=False, fontsize=9)
    mig = d["measurement_4_search_again"]["migration_W_prime"]["by_group"]
    ks = sorted(mig)
    ax[1].bar(range(len(ks)), [mig[k]["mean_diff"] for k in ks],
              yerr=[mig[k]["sd_diff"] for k in ks], color=[C["red"] if mig[k]["increase_candidate"] else C["sky"] for k in ks])
    ax[1].axhline(0, color=C["ink"], lw=0.8)
    ax[1].set_xticks(range(len(ks)), ks, rotation=70, fontsize=7)
    ax[1].set_ylabel("W' minus W (mean, sd)")
    ax[1].set_title("B  Measurement 4: fresh search at equal budget B", loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "f6_audit.png")); plt.close(fig)


def main():
    cfg = get_config()
    out = os.path.join(cfg.results, "figures")
    os.makedirs(out, exist_ok=True)
    for f in (fig_sweep, fig_latent, fig_recovery, fig_localization, fig_repair, fig_audit):
        f(cfg, out)
    print(f"[E08] figures written to {out}")


if __name__ == "__main__":
    main()
