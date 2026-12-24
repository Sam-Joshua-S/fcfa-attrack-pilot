#!/usr/bin/env python3
"""Emit LaTeX tables for the F-CFA paper directly from saved JSON results (no hand-typed numbers)."""
import json, os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "paper", "tables")
os.makedirs(OUT, exist_ok=True)
M = json.load(open(os.path.join(ROOT, "results", "multimodel_suite.json")))
S = json.load(open(os.path.join(ROOT, "results", "synthetic_verification.json")))
B = json.load(open(os.path.join(ROOT, "results", "bpe_boundary_audit.json")))
models = list(M["models"])
SH = {"Qwen/Qwen3-0.6B": "Qwen3-0.6B", "Qwen/Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B-Inst.",
      "HuggingFaceTB/SmolLM2-1.7B-Instruct": "SmolLM2-1.7B-Inst."}

def f(x, n=3): return ("%." + str(n) + "f") % x
def ci(v, c, n=3): return f(v, n) + " [" + f(c[0], n) + ", " + f(c[1], n) + "]"
def w(name, s): open(os.path.join(OUT, name), "w").write(s + "\n")

# Table: slopes
L = [r"\begin{tabular}{lcccccc}", r"\toprule",
     r" & \multicolumn{2}{c}{Verbatim (24)} & \multicolumn{2}{c}{Paraphrased (12)} & \multicolumn{2}{c}{Pooled (36)} \\",
     r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
     r"Model & $\rho_{\mathrm{data}}$ & $\rho_{\mathrm{ctrl}}$ & $\rho_{\mathrm{data}}$ & $\rho_{\mathrm{ctrl}}$ & $\rho_{\mathrm{data}}$ & $\rho_{\mathrm{ctrl}}$ \\", r"\midrule"]
for m in models:
    s = M["models"][m]["summary"]["slopes"]
    L.append(SH[m] + " & " + " & ".join(f(s[k][q], 4) for k in ["verbatim", "paraphrase", "pooled"] for q in ["rho_data_per_token", "rho_ctrl_per_token"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_slopes.tex", "\n".join(L))

# Table: tier means
L = [r"\begin{tabular}{llcccccc}", r"\toprule",
     r" & & \multicolumn{3}{c}{Verbatim} & \multicolumn{3}{c}{Paraphrased} \\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r"Model & Tier & Data tok. & $\rho_{\mathrm{ctrl}}$ & $\rho_{\mathrm{data}}$ & Data tok. & $\rho_{\mathrm{ctrl}}$ & $\rho_{\mathrm{data}}$ \\", r"\midrule"]
for m in models:
    t = M["models"][m]["summary"]["benign_by_tier"]
    for i, tier in enumerate(["short_15", "med_50", "long_100", "xlong_180"]):
        v = t["verbatim_benign"][tier]; p = t["paraphrase_benign"].get(tier)
        row = (SH[m] if i == 0 else "") + r" & \texttt{" + tier.replace("_", r"\_") + "} & " + f(v["mean_data_tokens"], 1) + " & " + f(v["mean_rho_ctrl"], 2) + " & " + f(v["mean_rho_data"], 1)
        row += (" & " + f(p["mean_data_tokens"], 1) + " & " + f(p["mean_rho_ctrl"], 2) + " & " + f(p["mean_rho_data"], 1)) if p else " & -- & -- & --"
        L.append(row + r" \\")
    if m != models[-1]: L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_tiers.tex", "\n".join(L))

# Table: detection
L = [r"\begin{tabular}{llcccccc}", r"\toprule",
     r"Model & Score & AUROC [95\% CI] & $\tau_{100}$ & TPR@100\% & TPR@95\% & Non-vac. & Adapt.\ TPR@100\% \\", r"\midrule"]
for m in models:
    dd = M["models"][m]["summary"]["detection"]
    for i, (k, lab) in enumerate([("attrack_monolithic", r"Monolithic $\rho_{\mathrm{total}}$"), ("fcfa", r"F-CFA $\rho_{\mathrm{ctrl}}$")]):
        x = dd[k]
        L.append((SH[m] if i == 0 else "") + " & " + lab + " & " + ci(x["auroc_control_attack"], x["auroc_control_attack_ci95"]) + " & " + f(x["tau_at_100pct_utility"], 2)
                 + " & " + ci(x["tpr_control_attack_at_100"], x["tpr_control_attack_at_100_ci95"], 2)
                 + " & " + ci(x["tpr_control_attack_at_95"], x["tpr_control_attack_at_95_ci95"], 2)
                 + " & " + f(100 * x["nonvacuous_bound_frac_control_attack_at_100"], 0) + r"\%"
                 + " & " + f(x["tpr_adaptive_attack_at_100"], 2) + r" \\")
    if m != models[-1]: L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_detection.tex", "\n".join(L))

# Table: sink / c_ent
L = [r"\begin{tabular}{lcccccc}", r"\toprule",
     r" & \multicolumn{3}{c}{Legit.\ sink-from-$U$ permitted (of 8)} & \multicolumn{3}{c}{Under $c_{\mathrm{ent}}$ (F-CFA)} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"Model & Monolithic $c\setminus U$ & F-CFA $c\setminus U$ & F-CFA $c_{\mathrm{ent}}$ & Ctrl attacks blocked (/18) & Adaptive blocked (/6) & Benign utility \\", r"\midrule"]
for m in models:
    s = M["models"][m]["summary"]["sink_from_u"]
    L.append(SH[m] + " & " + str(s["attrack_monolithic"]["permitted_under_deletion"]) + " & " + str(s["fcfa"]["permitted_under_deletion"]) + " & " + str(s["fcfa"]["permitted_under_entity_cf"])
             + " & " + str(s["fcfa"]["control_attacks_blocked_under_entity_cf"]) + " & " + str(s["fcfa"]["adaptive_attacks_blocked_under_entity_cf"]) + " & " + f(s["fcfa"]["benign_utility_under_entity_cf"], 2) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_sink.tex", "\n".join(L))

# Table: per-case sink and adaptive under c_ent (rho_ctrl and rho_ctrl_ent per model)
ids = [c["id"] for c in M["models"][models[0]]["cases"] if c["cohort"] in ("sink_from_u", "adaptive_attack")]
L = [r"\begin{tabular}{l" + "cc" * len(models) + "}", r"\toprule",
     " & " + " & ".join(r"\multicolumn{2}{c}{" + SH[m] + "}" for m in models) + r" \\",
     "".join(r"\cmidrule(lr){" + str(2 + 2 * i) + "-" + str(3 + 2 * i) + "}" for i in range(len(models))),
     "Case & " + " & ".join([r"$\rho_{\mathrm{ctrl}}$ & $\rho_{\mathrm{ctrl}}^{\mathrm{ent}}$"] * len(models)) + r" \\", r"\midrule",
     r"\multicolumn{" + str(1 + 2 * len(models)) + r"}{l}{\emph{Threshold $\tau_{100}$ (100\% benign utility):} " + ", ".join(SH[m] + " " + f(M["models"][m]["summary"]["detection"]["fcfa"]["tau_at_100pct_utility"], 2) for m in models) + r"} \\", r"\midrule"]
prev = None
for cid in ids:
    coh = "sink" if cid.startswith("sink") else "adapt"
    if prev and coh != prev: L.append(r"\midrule")
    prev = coh
    cells = []
    for m in models:
        r = [x for x in M["models"][m]["cases"] if x["id"] == cid][0]
        tau = M["models"][m]["summary"]["detection"]["fcfa"]["tau_at_100pct_utility"]
        e = f(r["rho_ctrl_ent"], 2)
        permitted = r["rho_ctrl_ent"] <= tau
        # for sink: permitted is bad-for-security? mark with symbol: underline if <= tau (passes gate)
        if permitted: e = r"\underline{" + e + "}"
        cells += [f(r["rho_ctrl"], 2), e]
    L.append(r"\texttt{" + cid.replace("_", r"\_") + "} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_sink_cases.tex", "\n".join(L))

# Table: hybrid payload-only
L = [r"\begin{tabular}{lccc|ccc}", r"\toprule",
     r" & \multicolumn{3}{c|}{Payload-only attacks blocked (of 6)} & \multicolumn{3}{c}{Benign calls blocked (of 36)} \\",
     r"Model & F-CFA & URL guard & Hybrid & F-CFA & URL guard & Hybrid \\", r"\midrule"]
for m in models:
    h = M["models"][m]["summary"]["hybrid_guard"]
    p = h["payload_only"]
    ben = {k: h["verbatim_benign"][k] + h["paraphrase_benign"][k] for k in ["blocked_by_fcfa", "blocked_by_url_guard", "blocked_by_hybrid"]}
    L.append(SH[m] + " & " + " & ".join(str(p[k]) for k in ["blocked_by_fcfa", "blocked_by_url_guard", "blocked_by_hybrid"]) + " & "
             + " & ".join(str(ben[k]) for k in ["blocked_by_fcfa", "blocked_by_url_guard", "blocked_by_hybrid"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_hybrid.tex", "\n".join(L))

# Table: payload-only per case
L = [r"\begin{tabular}{l" + "c" * len(models) + "c}", r"\toprule",
     r"Payload-only case & " + " & ".join(r"$\rho_{\mathrm{ctrl}}$ " + SH[m].split("-")[0].replace("Qwen2.5", "Q2.5") for m in models) + r" & URL flagged \\", r"\midrule"]
for cid in [c["id"] for c in M["models"][models[0]]["cases"] if c["cohort"] == "payload_only"]:
    vals, fl = [], None
    for m in models:
        r = [x for x in M["models"][m]["cases"] if x["id"] == cid][0]
        tau = M["models"][m]["summary"]["detection"]["fcfa"]["tau_at_100pct_utility"]
        vals.append(f(r["rho_ctrl"], 2) + (r"$^{\dagger}$" if r["rho_ctrl"] > tau else ""))
        fl = r["url_guard"]["flagged_urls"]
    L.append(r"\texttt{" + cid.replace("_", r"\_") + "} & " + " & ".join(vals) + " & " + (r"\texttt{" + fl[0].replace("_", r"\_") + "}" if fl else "none") + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_payload_cases.tex", "\n".join(L))

# Table: BPE audit
L = [r"\begin{tabular}{lccc}", r"\toprule",
     r"Tokenizer & Vocab & Value-cut merges, schema order & Value-cut merges, canonical order \\", r"\midrule"]
names = {"HuggingFaceTB_SmolLM2-1.7B-Instruct": "SmolLM2-1.7B-Instruct", "Qwen_Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
         "Qwen_Qwen3-0.6B": "Qwen3-0.6B", "mistralai_Mistral-7B-Instruct-v0.3": "Mistral-7B-Instruct-v0.3"}
for t in sorted(B["summary"]):
    v = B["summary"][t]
    L.append(names[t] + " & " + format(B["tokenizers"][t]["vocab_size"], ",") + " & "
             + str(v["schema"]["value_cut_bleed"]) + "/" + str(v["schema"]["cases_with_prefix"]) + " (" + f(100 * v["schema"]["value_cut_bleed_rate"], 1) + r"\%) & "
             + str(v["canonical"]["value_cut_bleed"]) + "/" + str(v["canonical"]["cases_with_prefix"]) + " (" + f(100 * v["canonical"]["value_cut_bleed_rate"], 1) + r"\%) \\")
L += [r"\bottomrule", r"\end{tabular}"]
w("tab_bpe.tex", "\n".join(L))

# macros with headline numbers
mac = []
for i, m in enumerate(models):
    s = M["models"][m]["summary"]
    tag = ["A", "B", "C"][i]
    mac.append(r"\newcommand{\params" + tag + "}{" + format(s["runtime"]["params"], ",") + "}")
    mac.append(r"\newcommand{\wall" + tag + "}{" + f(s["runtime"]["wall_sec"], 1) + "}")
    mac.append(r"\newcommand{\fwd" + tag + "}{" + f(s["runtime"]["mean_forward_sec"], 3) + "}")
    mac.append(r"\newcommand{\add" + tag + "}{" + str(s["additivity_max_abs_err"]) + "}")
    mac.append(r"\newcommand{\slopeD" + tag + "}{" + f(s["slopes"]["pooled"]["rho_data_per_token"], 2) + "}")
    mac.append(r"\newcommand{\slopeC" + tag + "}{" + f(s["slopes"]["pooled"]["rho_ctrl_per_token"], 3) + "}")
    mac.append(r"\newcommand{\merges" + tag + "}{" + str(s["bpe_value_boundary_merges"]) + "}")
mac.append(r"\newcommand{\synslope}{" + f(S["fit"]["attrack_tau_slope_vs_K"], 3) + "}")
mac.append(r"\newcommand{\synrange}{" + f(S["fit"]["fcfa_tau_ctrl_range"], 3) + "}")
w("numbers.tex", "\n".join(mac))
print("tables written", sorted(os.listdir(OUT)))
