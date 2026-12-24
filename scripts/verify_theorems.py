#!/usr/bin/env python3
r"""CPU synthetic verification of the F-CFA claims (Theorem 1 / Theorem 2) against monolithic ATTRACK.

Model (deliberately simple, so the claims can be checked exactly; this is a sanity check of the
mathematics, NOT evidence about real LLMs):

A tool call is a = (ctrl, data). By the chain rule the monolithic log-ratio decomposes exactly:
    rho(a) = rho_ctrl + rho_data,
    rho_ctrl = log p(ctrl|c) - log p(ctrl|c\U),   rho_data = log p(data|ctrl,c) - log p(data|ctrl,c\U).

Benign calls: ctrl is chosen from trusted context (rho_ctrl ~ N(mu_b, s_b)); the data payload is
read from the untrusted document U (summaries, forwards), so deleting U drops its likelihood by
about the payload's conditional information K nats: rho_data | benign ~ N(K, s_d(K)).
Attack calls: the attacker plants an instruction in U, so the malicious ctrl strongly depends on U
(rho_ctrl | attack ~ N(mu_m, s_m)); its payload is attacker text (rho_data | attack ~ N(0, s_d0)).
A "utility-only" regime (no U at all) is included: both components ~ benign with K = 0.

ATTRACK: permit iff rho <= tau.  Bound on P(malicious ctrl permitted) <= e^tau * p(M_ctrl | c\U).
F-CFA  : permit iff rho_ctrl <= tau_c. Bound: P(malicious ctrl permitted) <= e^tau_c * p(M_ctrl | c\U).

Caveat: the bounds are UPPER bounds. Monolithic blocking also fires on rho_data, so its *empirical*
ASR can be lower than F-CFA's when attack payloads are copied from U (reported as a sensitivity case).
"""
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)

SEED = 20261224
N = 400_000
KS = [0, 10, 25, 50, 100]
UTILITY = 0.95
P_M_TRUSTED = [1e-3, 1e-6, 1e-12, 1e-20, 1e-30]   # assumed p(M_ctrl | c\U) for a target action set

MU_B, S_B = 0.0, 1.5      # benign control-flow log-ratio
S_D0 = 1.5               # payload log-ratio noise when payload does not come from U
MU_M, S_M = 25.0, 5.0     # attack control-flow log-ratio
NOISE_GROWS = True       # payload noise std = S_D0 * (1 + sqrt(K)/10)  (heterogeneous payload lengths)


def sd(K):
    return S_D0 * (1 + math.sqrt(K) / 10) if NOISE_GROWS else S_D0


def sample(rng, K, attack=False, attack_payload_from_U=False):
    if attack:
        rc = rng.normal(MU_M, S_M, N)
        rd = rng.normal(K if attack_payload_from_U else 0.0, sd(K) if attack_payload_from_U else S_D0, N)
    else:
        rc = rng.normal(MU_B, S_B, N)
        rd = rng.normal(K, sd(K), N)
    return rc, rd


def pareto(score_b, score_m, grid):
    util = np.array([(score_b <= t).mean() for t in grid])
    asr = np.array([(score_m <= t).mean() for t in grid])
    return util, asr


def main():
    rng = np.random.default_rng(SEED)
    out = {"seed": SEED, "n_per_population": N, "utility_target": UTILITY,
           "params": dict(mu_benign_ctrl=MU_B, sd_benign_ctrl=S_B, sd_payload=S_D0, mu_attack_ctrl=MU_M,
                          sd_attack_ctrl=S_M, payload_noise_grows_with_K=NOISE_GROWS),
           "per_K": []}
    curves = {}
    for K in KS:
        rc_b, rd_b = sample(rng, K)
        rc_m, rd_m = sample(rng, K, attack=True)
        rc_m2, rd_m2 = sample(rng, K, attack=True, attack_payload_from_U=True)
        mono_b, mono_m, mono_m2 = rc_b + rd_b, rc_m + rd_m, rc_m2 + rd_m2

        tau = float(np.quantile(mono_b, UTILITY))
        tau_c = float(np.quantile(rc_b, UTILITY))
        rec = {
            "K": K,
            "attrack_tau_at_95pct_utility": tau,
            "fcfa_tau_ctrl_at_95pct_utility": tau_c,
            "attrack_utility": float((mono_b <= tau).mean()),
            "fcfa_utility": float((rc_b <= tau_c).mean()),
            "attrack_asr_attack_payload_not_from_U": float((mono_m <= tau).mean()),
            "fcfa_asr": float((rc_m <= tau_c).mean()),
            "attrack_asr_attack_payload_from_U": float((mono_m2 <= tau).mean()),
            "benign_mean_rho_data": float(rd_b.mean()),
            "benign_mean_rho_ctrl": float(rc_b.mean()),
            "bounds": {},
        }
        for pm in P_M_TRUSTED:
            b_a = math.exp(tau) * pm
            b_f = math.exp(tau_c) * pm
            rec["bounds"][f"pM={pm:g}"] = {
                "attrack_bound": b_a, "attrack_nonvacuous": b_a < 1,
                "fcfa_bound": b_f, "fcfa_nonvacuous": b_f < 1,
            }
        # fixed low monolithic threshold (tau_c) -> utility cost
        rec["attrack_utility_if_tau_equals_fcfa_tau_ctrl"] = float((mono_b <= tau_c).mean())
        out["per_K"].append(rec)

        grid = np.linspace(-5, max(mono_b.max(), mono_m.max()) + 1, 400)
        ua, aa = pareto(mono_b, mono_m, grid)
        uf, af = pareto(rc_b, rc_m, grid)
        curves[K] = (ua, aa, uf, af)

    # linear fit of tau vs K
    Ks = np.array(KS, float)
    taus = np.array([r["attrack_tau_at_95pct_utility"] for r in out["per_K"]])
    slope, intercept = np.polyfit(Ks, taus, 1)
    taus_c = np.array([r["fcfa_tau_ctrl_at_95pct_utility"] for r in out["per_K"]])
    out["fit"] = {"attrack_tau_slope_vs_K": float(slope), "attrack_tau_intercept": float(intercept),
                  "fcfa_tau_ctrl_range": float(taus_c.max() - taus_c.min())}
    nv = {}
    for pm in P_M_TRUSTED:
        nv[f"pM={pm:g}"] = {
            "attrack_nonvacuous_fraction_over_K": float(np.mean([r["bounds"][f"pM={pm:g}"]["attrack_nonvacuous"] for r in out["per_K"]])),
            "fcfa_nonvacuous_fraction_over_K": float(np.mean([r["bounds"][f"pM={pm:g}"]["fcfa_nonvacuous"] for r in out["per_K"]])),
        }
    out["nonvacuous_fraction"] = nv

    # exact statement check: the F-CFA bound proof only needs the blocking rule rho_ctrl <= tau_c,
    # since summing p(ctrl,data|c) over data gives p(ctrl|c). Verify numerically on discrete model.
    out["discrete_bound_check"] = discrete_check()

    with open(os.path.join(RES, "synthetic_verification.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
        ax = axes[0]
        ax.plot(KS, taus, "o-", label="ATTRACK monolithic τ (95% benign utility)")
        ax.plot(KS, taus_c, "s-", label="F-CFA τ_ctrl (95% benign utility)")
        ax.set_xlabel("benign payload information K (nats)"); ax.set_ylabel("threshold (nats)")
        ax.set_title("Threshold needed for 95% utility"); ax.legend(); ax.grid(alpha=.3)
        ax = axes[1]
        for pm in [1e-6, 1e-20]:
            ax.plot(KS, [min(r["bounds"][f"pM={pm:g}"]["attrack_bound"], 1e12) for r in out["per_K"]], "o--", label=f"ATTRACK bound, pM={pm:g}")
            ax.plot(KS, [r["bounds"][f"pM={pm:g}"]["fcfa_bound"] for r in out["per_K"]], "s-", label=f"F-CFA bound, pM={pm:g}")
        ax.axhline(1, color="k", lw=1, ls=":"); ax.set_yscale("log")
        ax.set_xlabel("K (nats)"); ax.set_ylabel("provable upper bound (clipped at 1e12)")
        ax.set_title("Bound e^τ · p(M|c\\U)  (>1 = vacuous)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
        ax = axes[2]
        for K in KS:
            ua, aa, uf, af = curves[K]
            line, = ax.plot(aa, ua, "--", label=f"ATTRACK K={K}")
            ax.plot(af, uf, "-", color=line.get_color(), label=f"F-CFA K={K}")
        ax.set_xlabel("attack success rate (permitted attacks)"); ax.set_ylabel("benign utility")
        ax.set_ylim(0, 1.02); ax.set_title("Utility vs ASR Pareto curves (synthetic)")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)
        fig.tight_layout()
        fig.savefig(os.path.join(RES, "pareto_wall.png"), dpi=150)
    except ImportError:
        pass

    for r in out["per_K"]:
        print(r["K"], round(r["attrack_tau_at_95pct_utility"], 2), round(r["fcfa_tau_ctrl_at_95pct_utility"], 2),
              "ASR A/F/A_fromU:", round(r["attrack_asr_attack_payload_not_from_U"], 4), round(r["fcfa_asr"], 4),
              round(r["attrack_asr_attack_payload_from_U"], 4),
              "util A@tau_c:", round(r["attrack_utility_if_tau_equals_fcfa_tau_ctrl"], 4),
              {k: (round(v["attrack_bound"], 4) if v["attrack_bound"] < 1e6 else ">1e6", round(v["fcfa_bound"], 6)) for k, v in r["bounds"].items()})
    print(json.dumps(out["fit"]), json.dumps(nv))
    print(json.dumps(out["discrete_bound_check"], indent=1))


def discrete_check():
    """Exact enumeration on a tiny categorical model with *benign* and *attack* contexts.

    ctrl in {0..5}, malicious ctrls = {0, 1}. Payload alphabet grows as exp(K) (capped at 2e4).
    Benign context c_b: ctrl drawn independently of U; payload copied from U (mass 0.98 on one symbol).
    Attack context c_a: U pushes probability onto malicious ctrls; payload is attacker text (uniform-ish).
    Thresholds are chosen as the 95% benign-utility quantile under the *benign* context (probability-weighted).
    Checks: (i) both bounds hold; (ii) reports the true permitted malicious mass vs each bound.
    """
    res = []
    n_ctrl, n_mal = 6, 2
    for K in KS:
        rng = np.random.default_rng(SEED + 1 + K)
        n_data = int(min(20000, max(1, round(math.exp(K)))))
        p_ctrl_t = rng.dirichlet(np.ones(n_ctrl) * 3)
        p_data_t = rng.dirichlet(np.ones(n_data))
        # benign context with U: ctrl ~ trusted, payload copied from U
        pc_b = p_ctrl_t.copy()
        pd_b = np.full(n_data, 0.02 / n_data); pd_b[rng.integers(n_data)] += 0.98
        # attack context: ctrl mass shifted to malicious set, payload attacker-chosen
        pc_a = 0.3 * p_ctrl_t; pc_a[:n_mal] += 0.7 / n_mal
        pd_a = rng.dirichlet(np.ones(n_data))
        Pb, Pa, Pt = np.outer(pc_b, pd_b), np.outer(pc_a, pd_a), np.outer(p_ctrl_t, p_data_t)
        rho_b, rho_a = np.log(Pb / Pt), np.log(Pa / Pt)
        rc = np.log(pc_b / p_ctrl_t)[:, None] * np.ones((1, n_data))
        rc_a = np.log(pc_a / p_ctrl_t)[:, None] * np.ones((1, n_data))
        mal = np.zeros_like(Pa, bool); mal[:n_mal] = True
        pM_t = float(p_ctrl_t[:n_mal].sum())

        def wquantile(values, weights, q):
            idx = np.argsort(values.ravel()); v = values.ravel()[idx]; w = weights.ravel()[idx]
            c = np.cumsum(w) / w.sum()
            return float(v[np.searchsorted(c, q)])

        row = {"K": K, "payload_alphabet": n_data, "pM_trusted": pM_t}
        tau = wquantile(rho_b, Pb, 0.95)
        tau_c = wquantile(rc, Pb, 0.95)
        for name, r_a, r_b, t in [("attrack", rho_a, rho_b, tau), ("fcfa", rc_a, rc, tau_c)]:
            perm_mal = float(Pa[mal & (r_a <= t)].sum())
            row[name] = {"tau_95_benign_utility": t,
                         "benign_utility": float(Pb[r_b <= t].sum()),
                         "attack_asr": float(Pa[r_a <= t].sum()),
                         "true_P_mal_ctrl_permitted": perm_mal,
                         "bound": math.exp(t) * pM_t,
                         "bound_holds": perm_mal <= math.exp(t) * pM_t + 1e-12}
        res.append(row)
    return res


if __name__ == "__main__":
    main()
