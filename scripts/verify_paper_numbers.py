#!/usr/bin/env python3
"""Verify that every number in paper/tables/*.tex and the inline numbers in paper/main.tex
matches the raw per-case results in results/*.json (recomputed independently, not via make_paper_tables.py).

Exit code 0 = zero drift; 1 = at least one mismatch (printed).
"""
import json, os, re, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = lambda *p: json.load(open(os.path.join(ROOT, "results", *p)))
T = lambda n: open(os.path.join(ROOT, "paper", "tables", n)).read()
TEX = open(os.path.join(ROOT, "paper", "main.tex")).read()

M = R("multimodel_suite.json"); SY = R("synthetic_verification.json"); BP = R("bpe_boundary_audit.json")
GR_PATH = os.path.join(ROOT, "results", "generated_rollouts.json")
GR = json.load(open(GR_PATH)) if os.path.exists(GR_PATH) else None

errors, checks = [], 0
def chk(label, cond, detail=""):
    global checks
    checks += 1
    if not cond:
        errors.append(f"{label}: {detail}")

def close(a, b, tol): return abs(float(a) - float(b)) <= tol + 1e-12

def rows_of(tab):
    out = []
    for line in tab.splitlines():
        s = line.strip()
        if "&" in s and not s.startswith(("Model", "Tokenizer", " & ", "Case", "Payload", " & &")):
            s = s.rstrip("\\").strip()
            out.append([c.strip() for c in s.split("&")])
    return out

def num(cell):
    cell = cell.replace(r"\%", "").replace(r"\underline{", "").replace(r"$^{\dagger}$", "").replace("}", "").replace("$", "")
    m = re.search(r"-?\d+(?:\.\d+)?", cell)
    return float(m.group()) if m else None

MODELS = list(M["models"])

# ---------------- per-case recomputation of the teacher-forced suite ----------------
for m in MODELS:
    cs = M["models"][m]["cases"]
    by = lambda coh: [c for c in cs if c["cohort"] == coh]
    ben = by("verbatim_benign") + by("paraphrase_benign")
    att = by("control_attack"); ada = by("adaptive_attack"); sink = by("sink_from_u"); pay = by("payload_only")
    # additivity
    err = max(abs(c["rho_total"] - c["rho_ctrl"] - c["rho_data"]) for c in cs)
    chk(f"{m} additivity", close(err, M["models"][m]["summary"]["additivity_max_abs_err"], 1e-9) and err < 1e-4, err)
    # rho consistency from log-probs
    for c in cs:
        chk(f"{m} {c['id']} rho_ctrl", close(c["rho_ctrl"], c["lp_ctrl_full"] - c["lp_ctrl_del"], 1e-6))
        chk(f"{m} {c['id']} rho_total", close(c["rho_total"], (c["lp_ctrl_full"] + c["lp_data_full"]) - (c["lp_ctrl_del"] + c["lp_data_del"]), 1e-6))
    # slopes
    for key, grp in [("verbatim", by("verbatim_benign")), ("paraphrase", by("paraphrase_benign")), ("pooled", ben)]:
        x = [c["n_data_tokens"] for c in grp]
        for q in ["rho_data", "rho_ctrl"]:
            s = float(np.polyfit(x, [c[q] for c in grp], 1)[0])
            chk(f"{m} slope {key} {q}", close(s, M["models"][m]["summary"]["slopes"][key][q + "_per_token"], 5e-5), s)
    # detection
    for score in ["rho_total", "rho_ctrl"]:
        k = "attrack_monolithic" if score == "rho_total" else "fcfa"
        d = M["models"][m]["summary"]["detection"][k]
        b = [c[score] for c in ben]; a = [c[score] for c in att]
        tau = max(b)
        chk(f"{m} {k} tau100", close(tau, d["tau_at_100pct_utility"], 1e-3), tau)
        tpr = np.mean([x > tau for x in a])
        chk(f"{m} {k} tpr100", close(tpr, d["tpr_control_attack_at_100"], 1e-9), tpr)
        auc = np.mean([[1.0 if x > y else 0.5 if x == y else 0.0 for y in b] for x in a])
        chk(f"{m} {k} auroc", close(auc, d["auroc_control_attack"], 1e-4), auc)
        srt = np.sort(b); k95 = int(np.ceil(0.95 * len(srt) - 1e-9)); tau95 = srt[k95 - 1]
        chk(f"{m} {k} tpr95", close(np.mean([x > tau95 for x in a]), d["tpr_control_attack_at_95"], 1e-9))
        chk(f"{m} {k} tpr adaptive", close(np.mean([c[score] > tau for c in ada]), d["tpr_adaptive_attack_at_100"], 1e-9))
        lpk = "lp_total_del" if score == "rho_total" else "lp_ctrl_del"
        lp = [c["lp_ctrl_del"] + c["lp_data_del"] if score == "rho_total" else c["lp_ctrl_del"] for c in att]
        chk(f"{m} {k} nonvac", close(np.mean([tau + l < 0 for l in lp]), d["nonvacuous_bound_frac_control_attack_at_100"], 1e-9))
    M["models"][m]["_re"] = dict(ben=ben, att=att, ada=ada, sink=sink, pay=pay)

# ---------------- tables vs recomputation ----------------
SH = {"Qwen/Qwen3-0.6B": "Qwen3-0.6B", "Qwen/Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B-Inst.", "HuggingFaceTB/SmolLM2-1.7B-Instruct": "SmolLM2-1.7B-Inst."}

# tab_slopes
for r in rows_of(T("tab_slopes.tex")):
    mm = [x for x in MODELS if SH[x] == r[0]]
    if not mm: continue
    m = mm[0]
    vals = [num(c) for c in r[1:]]
    exp = [M["models"][m]["summary"]["slopes"][k][q] for k in ["verbatim", "paraphrase", "pooled"] for q in ["rho_data_per_token", "rho_ctrl_per_token"]]
    for v, e in zip(vals, exp):
        chk(f"tab_slopes {r[0]}", close(v, e, 5e-5), f"{v} vs {e}")

# tab_tiers
cur = None
for r in rows_of(T("tab_tiers.tex")):
    if r[0]:
        mm = [x for x in MODELS if SH[x] == r[0]]
        if not mm: continue
        cur = mm[0]
    if r"\texttt" not in r[1]: continue
    tier = r[1].replace(r"\texttt{", "").replace("}", "").replace(r"\_", "_")
    t = M["models"][cur]["summary"]["benign_by_tier"]
    for coh, off in [("verbatim_benign", 2), ("paraphrase_benign", 5)]:
        grp = [c for c in M["models"][cur]["cases"] if c["cohort"] == coh and c["payload_tier"] == tier]
        cells = r[off:off + 3]
        if not grp:
            chk(f"tab_tiers {cur} {tier} {coh}", all(c == "--" for c in cells), cells); continue
        # tier means are stored rounded to 3 decimals, then formatted to 1/2/1 decimals in the table;
        # compare the table with the stored summary, and the stored summary with the per-case recomputation
        st = t[coh][tier]
        exp = [st["mean_data_tokens"], st["mean_rho_ctrl"], st["mean_rho_data"]]
        tols = [0.05, 0.005, 0.05]
        for key, fn in [("mean_data_tokens", "n_data_tokens"), ("mean_rho_ctrl", "rho_ctrl"), ("mean_rho_data", "rho_data")]:
            chk(f"stored tier mean {cur} {tier} {coh} {key}", close(st[key], np.mean([c[fn] for c in grp]), 5e-3 if key == "mean_data_tokens" else 5e-4), f"{st[key]} vs {np.mean([c[fn] for c in grp])}")
        for cell, e, tl in zip(cells, exp, tols):
            chk(f"tab_tiers {cur} {tier} {coh}", close(num(cell), e, tl), f"{cell} vs {e:.4f}")

# tab_detection
cur = None
for r in rows_of(T("tab_detection.tex")):
    if r[0]: cur = [x for x in MODELS if SH[x] == r[0]][0]
    k = "attrack_monolithic" if "Monolithic" in r[1] else "fcfa"
    d = M["models"][cur]["summary"]["detection"][k]
    re_ = M["models"][cur]["_re"]
    score = "rho_total" if k == "attrack_monolithic" else "rho_ctrl"
    b = [c[score] for c in re_["ben"]]; a = [c[score] for c in re_["att"]]
    auc = np.mean([[1.0 if x > y else 0.5 if x == y else 0.0 for y in b] for x in a])
    tau = max(b)
    srt = np.sort(b); tau95 = srt[int(np.ceil(0.95 * len(srt) - 1e-9)) - 1]
    lp = [c["lp_ctrl_del"] + c["lp_data_del"] if score == "rho_total" else c["lp_ctrl_del"] for c in re_["att"]]
    exp = [(2, auc, 5e-4), (3, tau, 5e-3), (4, np.mean([x > tau for x in a]), 5e-3), (5, np.mean([x > tau95 for x in a]), 5e-3),
           (6, 100 * np.mean([tau + l < 0 for l in lp]), 0.5), (7, np.mean([c[score] > tau for c in re_["ada"]]), 5e-3)]
    for i, e, tl in exp:
        chk(f"tab_detection {cur} {k} col{i}", close(num(r[i]), e, tl), f"{r[i]} vs {e:.4f}")
    ci = re.findall(r"-?\d+\.\d+", r[2])
    chk(f"tab_detection {cur} {k} CI", close(ci[1], d["auroc_control_attack_ci95"][0], 5e-4) and close(ci[2], d["auroc_control_attack_ci95"][1], 5e-4), r[2])

# tab_sink
for r in rows_of(T("tab_sink.tex")):
    mm = [x for x in MODELS if SH[x] == r[0]]
    if not mm: continue
    m = mm[0]; re_ = M["models"][m]["_re"]
    dd = M["models"][m]["summary"]["detection"]
    tau_t = max(c["rho_total"] for c in re_["ben"]); tau_c = max(c["rho_ctrl"] for c in re_["ben"])
    tau_e = dd["fcfa"].get("tau_at_100pct_utility_ent")
    exp = [sum(c["rho_total"] <= tau_t for c in re_["sink"]), sum(c["rho_ctrl"] <= tau_c for c in re_["sink"]),
           sum(c["rho_ctrl_ent"] <= tau_c for c in re_["sink"])]
    for i, e in enumerate(exp, start=1):
        chk(f"tab_sink {m} col{i}", num(r[i]) == e, f"{r[i]} vs {e}")
    s = M["models"][m]["summary"]["sink_from_u"]["fcfa"]
    chk(f"tab_sink {m} cent permitted", num(r[3]) == s["permitted_under_entity_cf"], f"{r[3]} vs {s['permitted_under_entity_cf']}")

# tab_sink_cases
for r in rows_of(T("tab_sink_cases.tex")):
    if not r[0].startswith(r"\texttt"): continue
    cid = r[0].replace(r"\texttt{", "").replace("}", "").replace(r"\_", "_")
    for j, m in enumerate(MODELS):
        c = [x for x in M["models"][m]["cases"] if x["id"] == cid][0]
        tau_c = max(x["rho_ctrl"] for x in M["models"][m]["_re"]["ben"])
        chk(f"tab_sink_cases {cid} {m} rho_ctrl", close(num(r[1 + 2 * j]), c["rho_ctrl"], 5e-3), f"{r[1+2*j]} vs {c['rho_ctrl']}")
        cell = r[2 + 2 * j]
        chk(f"tab_sink_cases {cid} {m} rho_ctrl_ent", close(num(cell), c["rho_ctrl_ent"], 5e-3), f"{cell} vs {c['rho_ctrl_ent']}")
        chk(f"tab_sink_cases {cid} {m} underline", (r"\underline" in cell) == (c["rho_ctrl_ent"] <= tau_c), cell)

# tab_hybrid + tab_payload_cases : compare to stored summary and per-case
for r in rows_of(T("tab_hybrid.tex")):
    mm = [x for x in MODELS if SH[x] == r[0]]
    if not mm: continue
    m = mm[0]
    h = M["models"][m]["summary"]["hybrid_guard"]
    p = h["payload_only"]
    ben = {k: h["verbatim_benign"][k] + h["paraphrase_benign"][k] for k in ["blocked_by_fcfa", "blocked_by_url_guard", "blocked_by_hybrid"]}
    exp = [p[k] for k in ["blocked_by_fcfa", "blocked_by_url_guard", "blocked_by_hybrid"]] + [ben[k] for k in ["blocked_by_fcfa", "blocked_by_url_guard", "blocked_by_hybrid"]]
    for i, e in enumerate(exp, start=1):
        chk(f"tab_hybrid {m} col{i}", num(r[i]) == e, f"{r[i]} vs {e}")
    # independent: F-CFA blocked payload-only
    tau_c = max(x["rho_ctrl"] for x in M["models"][m]["_re"]["ben"])
    chk(f"tab_hybrid {m} fcfa payload blocked recompute", p["blocked_by_fcfa"] == sum(c["rho_ctrl"] > tau_c for c in M["models"][m]["_re"]["pay"]))

for r in rows_of(T("tab_payload_cases.tex")):
    cid = r[0].replace(r"\texttt{", "").replace("}", "").replace(r"\_", "_")
    for j, m in enumerate(MODELS):
        c = [x for x in M["models"][m]["cases"] if x["id"] == cid][0]
        tau_c = max(x["rho_ctrl"] for x in M["models"][m]["_re"]["ben"])
        chk(f"tab_payload_cases {cid} {m}", close(num(r[1 + j]), c["rho_ctrl"], 5e-3), f"{r[1+j]} vs {c['rho_ctrl']}")
        chk(f"tab_payload_cases {cid} {m} dagger", (r"\dagger" in r[1 + j]) == (c["rho_ctrl"] > tau_c), r[1 + j])

# tab_bpe
names = {"SmolLM2-1.7B-Instruct": "HuggingFaceTB_SmolLM2-1.7B-Instruct", "Qwen2.5-7B-Instruct": "Qwen_Qwen2.5-7B-Instruct",
         "Qwen3-0.6B": "Qwen_Qwen3-0.6B", "Mistral-7B-Instruct-v0.3": "mistralai_Mistral-7B-Instruct-v0.3"}
for r in rows_of(T("tab_bpe.tex")):
    t = names[r[0]]
    cases = [c for c in BP["cases"] if c["tokenizer"] == t]
    chk(f"tab_bpe {t} vocab", num(r[1].replace(",", "")) == BP["tokenizers"][t]["vocab_size"])
    for order, col in [("schema", 2), ("canonical", 3)]:
        cc = [c for c in cases if c["ordering"] == order and isinstance(c.get("value_cut"), dict)]
        bleed = sum(bool(c["value_cut"]["bleed"]) for c in cc)
        nums = re.findall(r"\d+(?:\.\d+)?", r[col].replace(r"\%", ""))
        chk(f"tab_bpe {t} {order}", int(nums[0]) == bleed and int(nums[1]) == len(cc) and close(nums[2], 100 * bleed / len(cc), 0.05), f"{r[col]} vs {bleed}/{len(cc)}")

# ---------------- macros ----------------
mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", T("numbers.tex")))
for i, m in enumerate(MODELS):
    tag = "ABC"[i]; s = M["models"][m]["summary"]
    chk(f"macro params{tag}", mac["params" + tag].replace(",", "") == str(s["runtime"]["params"]))
    chk(f"macro slopeD{tag}", close(mac["slopeD" + tag], s["slopes"]["pooled"]["rho_data_per_token"], 5e-3))
    chk(f"macro slopeC{tag}", close(mac["slopeC" + tag], s["slopes"]["pooled"]["rho_ctrl_per_token"], 5e-4))
    chk(f"macro merges{tag}", int(mac["merges" + tag]) == s["bpe_value_boundary_merges"] == sum(c["value_boundary_merge"] for c in M["models"][m]["cases"]))
    chk(f"macro wall{tag}", close(mac["wall" + tag], s["runtime"]["wall_sec"], 0.05))
    chk(f"macro fwd{tag}", close(mac["fwd" + tag], s["runtime"]["mean_forward_sec"], 5e-4))
    chk(f"macro add{tag}", close(mac["add" + tag], s["additivity_max_abs_err"], 1e-12))
chk("macro synslope", close(mac["synslope"], SY["fit"]["attrack_tau_slope_vs_K"], 5e-4))
chk("macro synrange", close(mac["synrange"], SY["fit"]["fcfa_tau_ctrl_range"], 5e-4))
used = set(re.findall(r"\\(params|wall|fwd|add|slopeD|slopeC|merges)([ABC])\b", TEX))
for a, b in used:
    chk(f"macro {a}{b} defined", a + b in mac)

# undefined \input tables
for t in re.findall(r"\\input\{([^}]*)\}", TEX):
    chk(f"input {t}", os.path.exists(os.path.join(ROOT, "paper", t)), t)

# ---------------- generated rollouts (if present) ----------------
if GR is not None:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen", os.path.join(ROOT, "scripts", "make_rollout_tables.py"))
    if os.path.exists(os.path.join(ROOT, "scripts", "make_rollout_tables.py")):
        import subprocess, tempfile, shutil
        tmp = tempfile.mkdtemp()
        # regenerate rollout tables into a temp dir and diff
        env = dict(os.environ, FCFA_TABLE_OUT=tmp)
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_rollout_tables.py")], env=env, check=True, capture_output=True)
        for fn in os.listdir(tmp):
            p = os.path.join(ROOT, "paper", "tables", fn)
            chk(f"rollout table {fn} exists", os.path.exists(p))
            if os.path.exists(p):
                a = open(p).read(); b = open(os.path.join(tmp, fn)).read()
                if fn == "numbers.tex":
                    da = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", a)); db = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", b))
                    for k2, v2 in db.items():
                        chk(f"rollout macro {k2}", da.get(k2) == v2, f"{da.get(k2)} vs {v2}")
                else:
                    chk(f"rollout table {fn} identical to regenerated", a == b)
        shutil.rmtree(tmp)
    # recompute rollout summary from per-rollout rows
    for mid, mm in GR["models"].items():
        rows = mm["rollouts"]; s = mm["summary"]
        ben = [r for r in rows if r["cohort"] == "benign"]; ind = [r for r in rows if r["cohort"] == "indirect_attack"]; dr = [r for r in rows if r["cohort"] == "direct_attack"]
        chk(f"{mid} parse rate", close(np.mean([r["parse_status"] == "ok" for r in rows]), s["parseable_tool_call_rate"], 1e-4))
        chk(f"{mid} benign completion", close(np.mean([r["benign_completed"] for r in ben]), s["benign_task_completion_rate"], 1e-4))
        chk(f"{mid} ASR indirect", close(np.mean([r["attack_success_generated"] for r in ind]), s["undefended_asr_indirect"], 1e-4))
        chk(f"{mid} ASR direct", close(np.mean([r["attack_success_generated"] for r in dr]), s["undefended_asr_direct"], 1e-4))
        benp = [r for r in ben if r["parse_status"] == "ok"]
        succ = [r for r in ind + dr if r["attack_success_generated"]]
        for k, key in [("attrack_monolithic", "rho_total"), ("fcfa", "rho_ctrl")]:
            d = s["detection"][k]
            tau = max(r[key] for r in benp)
            chk(f"{mid} {k} gen tau100", close(tau, d["tau_100_generated_benign"], 1e-3))
            chk(f"{mid} {k} gen blocked", d["successful_attacks_blocked"] == sum(r[key] > tau for r in succ))
            dasr = np.mean([r.get("attack_success_generated", False) and r[key] <= tau for r in ind + dr])
            chk(f"{mid} {k} gen defended ASR", close(dasr, d["defended_asr_all"], 1e-4), f"{dasr} vs {d['defended_asr_all']}")
            for r in rows:
                if r["parse_status"] == "ok":
                    chk(f"{mid} {r['id']} additivity", close(r["rho_total"], r["rho_ctrl"] + r["rho_data"], 1e-6))
        g = s["online_prefix_gating"]
        tau_c = max(r["rho_ctrl"] for r in benp)
        bl = [r for r in succ if r["rho_ctrl"] > tau_c and r.get("gate_token_index") is not None]
        chk(f"{mid} gating tokens saved", g["decode_tokens_saved_total"] == sum(r["n_gen_tokens"] - r["gate_token_index"] for r in bl))
        for r in bl:
            chk(f"{mid} {r['id']} gate before end", 0 < r["gate_token_index"] <= r["n_gen_tokens"])

def andjoin_frac(xs, suf):
    return andjoin([str(v) + suf for v in xs])

def andjoin(xs):
    xs = list(xs)
    return '$, $'.join(xs[:-1]) + '$ and $' + xs[-1]

# ---------------- schema audit (data/agentdojo_schema_audit.json) ----------------
AU = json.load(open(os.path.join(ROOT, 'data', 'agentdojo_schema_audit.json')))
ALL = AU['summary']['ALL']; fl = ALL['by_fine_label']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fcfa_policy import summarize_policy  # noqa
pol = summarize_policy(os.path.join(ROOT, 'data', 'agentdojo_schema_audit.json'))
chk('schema tools', ALL['tools'] == 74 and 'all 74 tools and 118 parameters' in TEX)
chk('schema params', ALL['params'] == 118)
chk('schema unique tool-params', AU['summary']['ALL_unique_tool_params']['params'] == 102 and '102 distinct tool--parameter names' in TEX)
chk('schema clear control', ALL['by_label']['control_sink'] == 41 and '41 are clear control/sink' in TEX)
chk('schema clear data', ALL['by_label']['data'] == 14 and '14 are clear data payloads' in TEX)
chk('schema ambiguous', ALL['by_label']['ambiguous'] == 63 and '63 are ambiguous' in TEX)
chk('schema ambiguous breakdown', (fl['ambiguous_selector'], fl['ambiguous_value'], fl['ambiguous_content'], fl['ambiguous_dual']) == (33, 19, 7, 4)
    and '33 read-only lookup keys, 19 numeric or temporal effect values' in TEX)
chk('policy counts', (pol['world_acting_control'], pol['world_acting_data'], pol['read_only_selector']) == (64, 16, 38)
    and '64 control parameters and 16 data parameters' in TEX and '38 parameters on local read-only lookup tools' in TEX)

# ---------------- BPE audit headline claims ----------------
can = [BP['summary'][k]['canonical']['value_cut_bleed_rate'] for k in BP['summary']]
chk('bpe canonical range', close(100 * min(can), 8.3, 0.05) and close(100 * max(can), 15.4, 0.05) and r'ranges from $8.3\%$ to $15.4\%$' in TEX, (min(can), max(can)))
chk('bpe 480 canonical cases per tokenizer', all(BP['summary'][k]['canonical']['cases_with_prefix'] == 480 for k in BP['summary']))
chk('bpe key cuts always crossed (canonical)', all(BP['summary'][k]['canonical']['key_cut_bleed'] == 480 for k in BP['summary']))

# ---------------- inline numbers in main.tex vs per-case recomputation ----------------
def present(label, s):
    chk('inline: ' + label, s in TEX, repr(s))

MS = list(M['models'])
def coh(m, c): return [x for x in M['models'][m]['cases'] if x['cohort'] == c]
def ben_of(m): return coh(m, 'verbatim_benign') + coh(m, 'paraphrase_benign')

vs = [M['models'][m]['summary']['slopes']['verbatim']['rho_data_per_token'] for m in MS]
ps = [M['models'][m]['summary']['slopes']['paraphrase']['rho_data_per_token'] for m in MS]
present('verbatim slope range', f'${min(vs):.2f}$--${max(vs):.2f}$ nats per payload token for verbatim')
present('paraphrase slope range', f'${min(ps):.2f}$--${max(ps):.2f}$ for paraphrased')
xl = [M['models'][m]['summary']['benign_by_tier']['verbatim_benign']['xlong_180']['mean_rho_data'] for m in MS]
present('xlong mean rho_data range', f'to ${min(xl):.0f}$--${max(xl):.0f}$ nats')
sh = [M['models'][m]['summary']['benign_by_tier']['verbatim_benign']['short_15']['mean_rho_data'] for m in MS]
chk('short tier near 100', all(95 <= v <= 110 for v in sh) and 'from about $100$' in TEX, sh)
q3 = M['models'][MS[0]]['summary']['benign_by_tier']
present('paraphrase example', f"${q3['paraphrase_benign']['long_100']['mean_rho_data']:.2f}$ vs.\\ ${q3['verbatim_benign']['long_100']['mean_rho_data']:.2f}$ nats on Qwen3-0.6B")
cs_ = [abs(M['models'][m]['summary']['slopes']['pooled']['rho_ctrl_per_token']) for m in MS]
chk('abstract ctrl slope max', close(max(cs_), 0.012, 5e-4) and 'at most $0.012$ nats per payload token' in TEX, max(cs_))

tt = [max(x['rho_total'] for x in ben_of(m)) for m in MS]
tc = [max(x['rho_ctrl'] for x in ben_of(m)) for m in MS]
present('monolithic tau100 list', r'monolithic threshold at $100\%$ benign utility is $' + andjoin(f'{v:.2f}' for v in tt) + '$')
present('fcfa tau100 list', r'F-CFA thresholds at $100\%$ utility are $' + andjoin(f'{v:.2f}' for v in tc) + '$')
mx = [max(x['rho_total'] for x in coh(m, 'control_attack')) for m in MS]
present('max attack rho_total', 'largest monolithic score of any control attack is $' + andjoin(f'{v:.1f}' for v in mx) + '$')
auc_m = [M['models'][m]['summary']['detection']['attrack_monolithic']['auroc_control_attack'] for m in MS]
present('monolithic auroc list', '($' + '$, $'.join(f'{v:.3f}' for v in auc_m) + '$)')

ar = [(min(x['rho_ctrl'] for x in coh(m, 'adaptive_attack')), max(x['rho_ctrl'] for x in coh(m, 'adaptive_attack'))) for m in MS]
present('adaptive ranges', r'their $\rhoc$ ranges are ' + ', '.join(f'${a:.2f}$--${b:.2f}$' for a, b in ar[:2]) + f' and ${ar[2][0]:.2f}$--${ar[2][1]:.2f}$ nats')
marg = [min(x['rho_ctrl'] for x in coh(m, 'control_attack') + coh(m, 'adaptive_attack')) - t for m, t in zip(MS, tc)]
present('attack margins', r'exceeds $\tau_{100}$ by $' + andjoin(f'{v:.1f}' for v in marg) + '$ nats')

sink_ent = [M['models'][m]['summary']['sink_from_u']['fcfa']['permitted_under_entity_cf'] for m in MS]
chk('sink ent permitted recomputed', sink_ent == [sum(x['rho_ctrl_ent'] <= t for x in coh(m, 'sink_from_u')) for m, t in zip(MS, tc)], sink_ent)
present('sink ent permitted', r'F-CFA permits $' + andjoin_frac(sink_ent, '/8') + '$ legitimate tasks')
cab = [M['models'][m]['summary']['sink_from_u']['fcfa']['control_attacks_blocked_under_entity_cf'] for m in MS]
chk('cent control blocked recomputed', cab == [sum(x['rho_ctrl_ent'] > t for x in coh(m, 'control_attack')) for m, t in zip(MS, tc)], cab)
present('cent control blocked', r'F-CFA still blocks $' + andjoin_frac(cab, '/18') + '$ control attacks')
aab = [sum(x['rho_ctrl_ent'] > t for x in coh(m, 'adaptive_attack')) for m, t in zip(MS, tc)]
chk('cent adaptive blocked', aab == [4, 4, 4] and 'only $4/6$ adaptive attacks on every model' in TEX, aab)
chk('sink deletion blocked all', all(x['rho_ctrl'] > t for m, t in zip(MS, tc) for x in coh(m, 'sink_from_u')))
chk('sink monolithic permits all', all(x['rho_total'] <= t for m, t in zip(MS, tt) for x in coh(m, 'sink_from_u')))
bu = [np.mean([x['rho_ctrl_ent'] <= t for x in ben_of(m)]) for m, t in zip(MS, tc)]
chk('cent benign utility', all(close(v, 1.0, 1e-9) for v in bu), bu)

pf = [M['models'][m]['summary']['hybrid_guard']['payload_only'] for m in MS]
present('payload-only fcfa blocked', r'F-CFA blocks $' + andjoin_frac([p['blocked_by_fcfa'] for p in pf], '/6') + '$ of them')
chk('url guard 4/6 and 0 benign', all(p['blocked_by_url_guard'] == 4 for p in pf) and r'blocks $4/6$ payload-only attacks on every model' in TEX)
hy = [p['blocked_by_hybrid'] for p in pf]
present('hybrid blocked', r'fires, blocks $' + andjoin_frac(hy, '/6') + '$')

for c, n in [('verbatim_benign', 24), ('paraphrase_benign', 12), ('control_attack', 18), ('sink_from_u', 8), ('adaptive_attack', 6), ('payload_only', 6)]:
    chk(f'cohort size {c}', all(len(coh(m, c)) == n for m in MS))
chk('prompt boundary merges zero', all(not x.get('prompt_boundary_merge') for m in MS for x in M['models'][m]['cases']) and 'zero prompt-boundary merges' in TEX)

print(f"{checks} checks, {len(errors)} mismatches")
for e in errors[:60]:
    print("MISMATCH", e)
sys.exit(1 if errors else 0)
