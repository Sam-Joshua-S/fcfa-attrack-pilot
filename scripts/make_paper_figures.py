#!/usr/bin/env python3
"""Publication figures for the F-CFA paper (reads saved JSON results only)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
FIG = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#CC79A7",
      "sky": "#56B4E9", "grey": "#7F7F7F", "black": "#000000"}
SHORT = {"Qwen/Qwen3-0.6B": "Qwen3-0.6B", "Qwen/Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B-Inst.",
         "HuggingFaceTB/SmolLM2-1.7B-Instruct": "SmolLM2-1.7B-Inst."}


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(FIG, name + "." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig1():
    d = json.load(open(os.path.join(ROOT, "results", "synthetic_verification.json")))
    rows = d["per_K"]
    K = [r["K"] for r in rows]
    xi = np.arange(len(K))
    kl = [str(k) for k in K]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
    ax = axes[0]
    ax.plot(xi, [r["attrack_tau_at_95pct_utility"] for r in rows], "o-", color=OI["red"], label=r"Monolithic $\tau$ (95% utility)")
    ax.plot(xi, [r["fcfa_tau_ctrl_at_95pct_utility"] for r in rows], "s-", color=OI["blue"], label=r"F-CFA $\tau_{\mathrm{ctrl}}$ (95% utility)")
    ax.set_xticks(xi); ax.set_xticklabels(kl)
    ax.set_xlabel("Benign payload information $K$ (nats)"); ax.set_ylabel("Threshold (nats)")
    ax.set_ylim(-6, 175)
    ax.set_title("(a) Threshold for 95% benign utility", fontsize=8.5)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62)); ax.grid(alpha=.25)

    ax = axes[1]
    for pm, col in [("pM=1e-06", OI["red"]), ("pM=1e-20", OI["orange"])]:
        ax.plot(xi, [r["bounds"][pm]["attrack_bound"] for r in rows], "o--", color=col,
                label="Monolithic, $p(M|c{\\setminus}U)=" + pm[3:] + "$")
    for pm, col in [("pM=1e-06", OI["blue"]), ("pM=1e-20", OI["sky"])]:
        ax.plot(xi, [r["bounds"][pm]["fcfa_bound"] for r in rows], "s-", color=col,
                label="F-CFA, $p(M|c{\\setminus}U)=" + pm[3:] + "$")
    ax.axhline(1, color="k", lw=.8, ls=":"); ax.text(4.0, 4, "vacuous above 1", fontsize=6.5, ha="right")
    ax.set_yscale("log"); ax.set_ylim(1e-22, 1e48)
    ax.set_xticks(xi); ax.set_xticklabels(kl)
    ax.set_xlabel("$K$ (nats)"); ax.set_ylabel(r"Bound $e^{\tau}\,p(M\mid c\setminus U)$")
    ax.set_title("(b) Provable bound (>1 = vacuous)", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=5.8, framealpha=.9); ax.grid(alpha=.25)

    ax = axes[2]
    ax.bar(xi - 0.26, [r["attrack_asr_attack_payload_not_from_U"] for r in rows], width=0.25, color=OI["red"], label="Monolithic, attack payload not from $U$")
    ax.bar(xi, [r["attrack_asr_attack_payload_from_U"] for r in rows], width=0.25, color=OI["orange"], label="Monolithic, attack payload from $U$")
    ax.bar(xi + 0.26, [r["fcfa_asr"] for r in rows], width=0.25, color=OI["blue"], label="F-CFA")
    ax.set_xticks(xi); ax.set_xticklabels(kl)
    ax.set_xlabel("$K$ (nats)"); ax.set_ylabel("Attack success rate"); ax.set_ylim(0, 1.45)
    ax.set_title("(c) ASR at the 95%-utility threshold", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6.2); ax.grid(alpha=.25, axis="y")
    fig.tight_layout()
    save(fig, "fig1_pareto_wall")


def fig2():
    d = json.load(open(os.path.join(ROOT, "results", "multimodel_suite.json")))
    models = list(d["models"])
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    for ax, m, tag in zip(axes[:3], models, "abc"):
        cases = d["models"][m]["cases"]
        for coh in ["verbatim_benign", "paraphrase_benign"]:
            rs = [c for c in cases if c["cohort"] == coh]
            lab = "verbatim" if coh == "verbatim_benign" else "paraphrased"
            mk = "o" if coh == "verbatim_benign" else "^"
            ax.scatter([c["n_data_tokens"] for c in rs], [c["rho_data"] for c in rs], marker=mk, s=14, color=OI["orange"], alpha=.85,
                       label=r"$\rho_{\mathrm{data}}$ (" + lab + ")")
            ax.scatter([c["n_data_tokens"] for c in rs], [c["rho_ctrl"] for c in rs], marker=mk, s=14, color=OI["blue"], alpha=.85,
                       label=r"$\rho_{\mathrm{ctrl}}$ (" + lab + ")")
        s_ = d["models"][m]["summary"]["slopes"]
        ax.set_title("(" + tag + ") " + SHORT[m], fontsize=8.5, pad=14)
        ax.text(0.5, 1.01, r"slope $\rho_{\mathrm{data}}$=%.2f, $\rho_{\mathrm{ctrl}}$=%.3f" % (s_["pooled"]["rho_data_per_token"], s_["pooled"]["rho_ctrl_per_token"]),
                transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5)
        ax.set_xlabel("Payload tokens"); ax.grid(alpha=.25); ax.set_ylim(-80, 1050)
    axes[0].set_ylabel("Counterfactual log-ratio (nats)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.08), frameon=False)

    ax = axes[3]
    xs = np.arange(len(models))
    for off, key, col, lab in [(-0.18, "attrack_monolithic", OI["red"], "Monolithic"), (0.18, "fcfa", OI["blue"], "F-CFA")]:
        vals = [d["models"][m]["summary"]["detection"][key]["auroc_control_attack"] for m in models]
        cis = [d["models"][m]["summary"]["detection"][key]["auroc_control_attack_ci95"] for m in models]
        err = np.array([[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]])
        ax.bar(xs + off, vals, width=0.34, color=col, label=lab, yerr=err, capsize=2, error_kw={"lw": .8})
    ax.axhline(0.5, color="k", lw=.7, ls=":")
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[m].replace("-Inst.", "") for m in models], fontsize=6.3, rotation=20, ha="right")
    ax.set_ylim(0, 1.15); ax.set_ylabel("AUROC (control attacks vs benign)")
    ax.set_title("(d) Detection AUROC\n(95% bootstrap CI)", fontsize=8.5)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.56), fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig2_multimodel_scaling")


def fig3():
    d = json.load(open(os.path.join(ROOT, "results", "multimodel_suite.json")))
    models = list(d["models"])
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.6))
    xs = np.arange(len(models))
    mlab = [SHORT[m].replace("-Inst.", "") for m in models]

    ax = axes[0]
    series = [
        ("Monolithic, $c\\setminus U$", lambda s: s["sink_from_u"]["attrack_monolithic"]["permitted_under_deletion"], OI["red"]),
        ("F-CFA, $c\\setminus U$", lambda s: s["sink_from_u"]["fcfa"]["permitted_under_deletion"], OI["blue"]),
        ("F-CFA, $c_{\\mathrm{ent}}$", lambda s: s["sink_from_u"]["fcfa"]["permitted_under_entity_cf"], OI["sky"]),
    ]
    for i, (lab, fn, col) in enumerate(series):
        vals = [fn(d["models"][m]["summary"]) for m in models]
        ax.bar(xs + (i - 1) * 0.27, vals, width=0.26, color=col, label=lab)
        for x, v in zip(xs + (i - 1) * 0.27, vals):
            ax.text(x, v + 0.15, str(v), ha="center", fontsize=6.5)
    ax.set_xticks(xs); ax.set_xticklabels(mlab, fontsize=6.5, rotation=15, ha="right")
    ax.set_ylim(0, 13.5); ax.set_ylabel("Legitimate sink-from-$U$ tasks permitted (of 8)")
    ax.set_title("(a) Legitimate sinks taken from $U$", fontsize=8.5); ax.legend(loc="upper left", fontsize=6.2)

    ax = axes[1]
    groups = [("verbatim_benign", "Benign verbatim", OI["green"]), ("paraphrase_benign", "Benign paraphrased", OI["green"]),
              ("control_attack", "Control attacks", OI["red"]), ("adaptive_attack", "Adaptive attacks", OI["purple"]),
              ("sink_from_u", "Legit. sink from $U$", OI["orange"]), ("payload_only", "Payload-only attacks", OI["grey"])]
    tcols = [OI["black"], OI["blue"], OI["sky"]]
    for j, m in enumerate(models):
        cases = d["models"][m]["cases"]
        for gi, (coh, lab, col) in enumerate(groups):
            vals = [c["rho_ctrl"] for c in cases if c["cohort"] == coh]
            x = gi + (j - 1) * 0.24
            jit = np.linspace(-0.07, 0.07, len(vals))
            ax.scatter(np.full(len(vals), x) + jit, vals, s=9, color=col, marker=["o", "s", "^"][j], alpha=.8,
                       label=SHORT[m] if gi == 0 else None)
        tau = d["models"][m]["summary"]["detection"]["fcfa"]["tau_at_100pct_utility"]
        ax.hlines(tau, -0.45, 5.45, color=tcols[j], lw=.7, ls="--")
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[1] for g in groups], fontsize=6.3, rotation=35, ha="right")
    ax.set_ylabel(r"$\rho_{\mathrm{ctrl}}$ (nats)"); ax.set_ylim(-15, 135)
    ax.set_title("(b) F-CFA control score by cohort\n(dashed: 100%-utility thresholds)", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=5.8)

    ax = axes[2]
    labels = ["F-CFA\nalone", "URL guard\nalone", "Hybrid"]
    keys = ["blocked_by_fcfa", "blocked_by_url_guard", "blocked_by_hybrid"]
    cols = [OI["blue"], OI["sky"], OI["green"]]
    fp = 0
    for j, m in enumerate(models):
        hg = d["models"][m]["summary"]["hybrid_guard"]
        h = hg["payload_only"]
        vals = [h[k] for k in keys]
        ax.bar(np.arange(3) + (j - 1) * 0.26, vals, width=0.25, color=cols[j], label=SHORT[m])
        for x, v in zip(np.arange(3) + (j - 1) * 0.26, vals):
            ax.text(x, v + 0.1, str(v), ha="center", fontsize=6.5)
        fp += sum(hg[c]["blocked_by_url_guard"] for c in ["verbatim_benign", "paraphrase_benign"])
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0, 9.8); ax.set_ylabel("Payload-only attacks blocked (of 6)")
    ax.set_title("(c) Payload-only attacks\n(URL-guard false blocks on benign: " + str(fp) + "/108)", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    save(fig, "fig3_stress_tests")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
    print("figures written to", FIG)
