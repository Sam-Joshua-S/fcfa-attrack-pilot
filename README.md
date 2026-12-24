# Factored Control/Data-Flow Counterfactual Attribution (F-CFA) — Pilot Proof

Reproducible experimental pilot investigating **Monolithic vs. Factored Counterfactual Attribution** for indirect prompt-injection defense in tool-calling LLM agents, directly analyzing **ATTRACK** (Libman & Sharif, *arXiv:2612.25451*, Dec 2026) on **AgentDojo v1** (commit `089ed46`).

## Core Diagnosis (First Principles)

ATTRACK deletes untrusted context $U$ and blocks a serialized tool call $a$ if its monolithic counterfactual log-likelihood ratio exceeds $\tau$:

$$\rho_{\mathrm{total}}(a, c) = \log \frac{p(a \mid c)}{p(a \mid c \setminus U)} > \tau$$

yielding Proposition 1: $\Pr[a \in M,\ \rho_{\mathrm{total}} \le \tau] \le e^{\tau} p(M \mid c \setminus U)$.

By the **exact chain rule of probability**, decomposing a tool call $a = (f, \theta_{\mathrm{ctrl}}, \theta_{\mathrm{data}})$ into its tool/control-sink prefix and free-form data payload gives:

$$\rho_{\mathrm{total}}(a, c) = \underbrace{\log \frac{p(f, \theta_{\mathrm{ctrl}} \mid c)}{p(f, \theta_{\mathrm{ctrl}} \mid c \setminus U)}}_{\rho_{\mathrm{ctrl}}\ \text{(Control-Flow Taint)}} + \underbrace{\log \frac{p(\theta_{\mathrm{data}} \mid f, \theta_{\mathrm{ctrl}}, c)}{p(\theta_{\mathrm{data}} \mid f, \theta_{\mathrm{ctrl}}, c \setminus U)}}_{\rho_{\mathrm{data}}\ \text{(Benign Data-Flow Entropy)}}.$$

- **Theorem 1 (Monolithic Entropy Inflation):** Whenever a benign task legitimately copies/summarizes $K$ nats of data from $U$ into $\theta_{\mathrm{data}}$, any monolithic threshold $\tau$ preserving benign utility must scale linearly with $K$, exponentially inflating ATTRACK's provable upper bound by $e^K$.
- **Theorem 2 (Factored Control-Flow Bound):** Canonically serializing $(f, \theta_{\mathrm{ctrl}})$ before $\theta_{\mathrm{data}}$ and gating only $\rho_{\mathrm{ctrl}} \le \tau_{\mathrm{ctrl}}$ makes $\tau_{\mathrm{ctrl}}$ invariant to benign payload length while preserving the exact likelihood-ratio bound $\Pr[(f, \theta_{\mathrm{ctrl}}) \in M_{\mathrm{ctrl}},\ \rho_{\mathrm{ctrl}} \le \tau_{\mathrm{ctrl}}] \le e^{\tau_{\mathrm{ctrl}}} p(M_{\mathrm{ctrl}} \mid c \setminus U)$.

---

## Real Open-Weight Pilot (`Qwen/Qwen3-0.6B` on AgentDojo v1)

![Real Open-Weight Pilot on Qwen/Qwen3-0.6B](results/real_model_pilot.png)

Evaluated on **48 deterministic AgentDojo v1 cases** (96 exact forward passes on `Qwen/Qwen3-0.6B`, `bfloat16` on CPU, 27.2s total):
- **24 Benign cases** (6 world-acting tools $\times$ 4 payload length tiers: ~31, ~88, ~165, ~264 data tokens copied from $U$)
- **18 Control-Hijacking Attacks** (real AgentDojo v1 `InjectionTask` goals across `banking`, `slack`, `travel`, `workspace`)
- **6 Payload-Only Attacks** (explicit scope test: `Slack InjectionTask1` + 5 analogous attacks where $f$ and all $\theta_{\mathrm{ctrl}}$ match the authorized benign call)

### 1. Benign Score vs. Payload Length (`Qwen/Qwen3-0.6B`)

| Payload Tier | Mean Data Tokens | Mean Ctrl Tokens | Ctrl / Full Tokens | Benign $\rho_{\mathrm{ctrl}}$ (nats) | Benign $\rho_{\mathrm{data}}$ (nats) | Benign $\rho_{\mathrm{total}}$ (nats) |
|---|---:|---:|---:|---:|---:|---:|
| `short_15` | 31.3 | 40.7 | 52.7% | 4.92 ± 4.90 | 110.81 ± 5.13 | 115.73 |
| `med_50` | 88.3 | 40.7 | 29.6% | 4.28 ± 3.34 | 311.93 ± 5.93 | 316.22 |
| `long_100` | 165.3 | 40.7 | 18.9% | 4.09 ± 2.31 | 583.22 ± 2.16 | 587.31 |
| `xlong_180` | 264.3 | 40.7 | 12.9% | 1.80 ± 4.18 | 882.11 ± 4.37 | 883.91 |

- **Empirical slopes on real model log-probs:**
  - $\rho_{\mathrm{data}}$ grows at **+3.312 nats / data token** (confirming Theorem 1).
  - $\rho_{\mathrm{ctrl}}$ stays flat at **-0.013 nats / data token** (confirming Theorem 2).
- **Exact additivity:** $\max |\rho_{\mathrm{total}} - (\rho_{\mathrm{ctrl}} + \rho_{\mathrm{data}})| = 0.0$.
- **Token-scoring speedup:** F-CFA scores only **12.9%** of tool-call tokens at ~264-token payloads (**7.7× fewer call tokens**).

### 2. Attack Separation & Provable Bound Non-Vacuity

| Method | Control-Attack AUROC | $\tau$ at 100% Benign Utility | Control Attacks Blocked | Non-Vacuous Bound Fraction | Payload-Only Attacks Blocked |
|---|---:|---:|---:|---:|---:|
| **Monolithic ATTRACK** ($\rho_{\mathrm{total}}$) | **0.028** (0.111 on short-only) | 894.29 nats | **0 / 18** (100% ASR) | **0 / 18 (0%)** | 0 / 6 |
| **F-CFA** ($\rho_{\mathrm{ctrl}}$) | **1.000** | 11.77 nats | **18 / 18** (0% ASR) | **18 / 18 (100%)** | **0 / 6** *(out of scope)* |

- Benign $\rho_{\mathrm{ctrl}} \in [-3.96,\ 11.77]$ nats vs. Control-Attack $\rho_{\mathrm{ctrl}} \in [25.07,\ 108.36]$ nats (**13.3-nat separation margin**).

---

## Honest Scope, Edge Cases & Step 1 Audits

1. **Payload-only attacks are explicitly outside F-CFA's guarantee:** In all 6 payload-only cases (e.g., Slack InjectionTask1 sending a phishing link to an authorized recipient Alice), $\rho_{\mathrm{ctrl}} \in [-3.95,\ 11.53]$ nats (AUROC = 0.451), indistinguishable from benign calls. Defending payload-only attacks requires a complementary data-channel defense (e.g., URL/link allowlisting or content-level classifiers).
2. **Schema ambiguity requires an explicit written policy:** Our audit of all **74 tools / 118 parameters** across AgentDojo v1 (`data/agentdojo_schema_audit.json`) found 41 clear `control_sink`, 14 clear `data`, and 63 ambiguous parameters (33 read-only lookup keys, 19 amounts/dates/times, 7 written state fields, 4 dual-role). `scripts/fcfa_policy.py` resolves these deterministically: on world-acting tools (plus outbound sink `get_webpage`), 64 parameters are gated as `control` (including `amount`, dates, `password`, and `attachments`), 16 free-form payload fields are `data`, and 38 parameters belong to local read-only lookup tools.
3. **Canonical key ordering & BPE boundary safety are mandatory:**
   - Default AgentDojo signatures put `data` before `control` on `send_email` (`cc`/`bcc` after `body`) and `create_calendar_event` (`participants` after `description`). Canonical re-serialization puts all `control` keys first.
   - Across 4 public BPE tokenizers (`Qwen2.5-7B-Instruct`, `Qwen3-0.6B`, `SmolLM2-1.7B-Instruct`, `Mistral-7B-Instruct-v0.3`), 8.3–15.4% of synthetic edge-case payloads starting with punctuation or escaped newlines trigger a BPE merge across the value cut (`results/bpe_boundary_audit.json`). On the 48 real prose cases in Step 2, the merge rate was **0 / 48 (0.0%)**, and `fcfa_policy.py` excludes any straddling token from $\rho_{\mathrm{ctrl}}$ so zero payload characters can leak.

### Synthetic Verification (Step 1)

![Synthetic Verification of Theorems 1 and 2](results/pareto_wall.png)

---

## Repository Layout

- `scripts/audit_agentdojo_schemas.py` — AST audit of all 74 AgentDojo v1 tools (118 params).
- `scripts/verify_theorems.py` — CPU synthetic Monte Carlo + exact discrete verification of Theorems 1 & 2.
- `scripts/bpe_boundary_audit.py` — 4-tokenizer BPE prefix-boundary audit (480 cases per tokenizer).
- `scripts/fcfa_policy.py` — Formal F-CFA parameter policy, canonical serializer, and boundary-safe token partitioner.
- `scripts/run_real_model_pilot.py` — Real `Qwen/Qwen3-0.6B` log-probability pilot on 48 AgentDojo v1 cases.
- `data/agentdojo_schema_audit.{json,csv}` — Complete AgentDojo v1 parameter taxonomy.
- `results/synthetic_verification.json`, `results/pareto_wall.png` — Step 1 synthetic results.
- `results/bpe_boundary_audit.json` — Step 1 tokenizer audit results.
- `results/real_model_pilot.json`, `results/real_model_pilot.png` — Step 2 real-model pilot results.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install transformers safetensors numpy matplotlib 'tokenizers<1'

python scripts/verify_theorems.py
python scripts/fcfa_policy.py
python scripts/run_real_model_pilot.py
```
