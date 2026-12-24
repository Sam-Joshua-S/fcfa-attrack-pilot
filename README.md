# Factored Counterfactual Attribution (F-CFA): Eliminating Length-Induced Likelihood-Ratio Inflation in Autoregressive Tool-Calling Models

Code, cases, raw results and paper for **F-CFA**, a control/data factorization of the counterfactual log-likelihood ratio used by **ATTRACK** (Libman & Sharif, *arXiv:2612.25451*), evaluated on **AgentDojo v1** (commit `089ed46`).

**Paper:** [`paper/main.pdf`](paper/main.pdf) (18 pages) · source [`paper/main.tex`](paper/main.tex) · arXiv upload bundle [`paper/arxiv-source.tar.gz`](paper/arxiv-source.tar.gz)

## Idea

ATTRACK scores a whole serialized tool call with $\rho_{total}(a,c) = \log p(a \mid c) - \log p(a \mid c \setminus U)$ and bounds missed attacks by $e^\tau p(M \mid c \setminus U)$. By the chain rule, $\rho_{total} = \rho_{ctrl} + \rho_{data}$. When a benign task copies or summarizes untrusted content $U$ into a free-form payload, $\rho_{data}$ grows with payload length, so the monolithic threshold needed for high benign utility grows too and the bound becomes vacuous (Theorem 1). F-CFA gates only $\rho_{ctrl}$ (tool name + control/sink arguments), whose threshold does not grow with payload length (Theorem 2), using canonical key order and a BPE boundary-safe token split (Proposition 1).

## Three-model results (float32, CPU, 74 teacher-forced cases per model)

Models: `Qwen/Qwen3-0.6B`, `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`. Cohorts: 24 verbatim benign (6 tools x 4 length tiers), 12 paraphrased benign, 18 control-hijacking attacks, 8 legitimate sink-from-U tasks, 6 adaptive attacks, 6 payload-only attacks. Thresholds use the 36 verbatim + paraphrased benign cases. CIs are percentile bootstrap intervals from 1,000 resamples. Exact additivity `max |rho_total - (rho_ctrl + rho_data)| = 0.0` on every model.

| Model | Params | Pooled slope $\rho_{data}$ / token | Pooled slope $\rho_{ctrl}$ / token | Monolithic AUROC [95% CI] | F-CFA AUROC [95% CI] | Monolithic TPR@100% / @95% | F-CFA TPR@100% / @95% | Non-vacuous bound: monolithic / F-CFA |
|---|---:|---:|---:|---|---|---|---|---|
| Qwen3-0.6B | 596,049,920 | 3.3871 | 0.0011 | 0.085 [0.020, 0.174] | 1.000 [1.000, 1.000] | 0.00 / 0.00 | 1.00 / 1.00 | 0% / 100% |
| Qwen2.5-1.5B-Instruct | 1,543,714,304 | 2.9318 | 0.0109 | 0.111 [0.034, 0.213] | 1.000 [1.000, 1.000] | 0.00 / 0.00 | 1.00 / 1.00 | 0% / 100% |
| SmolLM2-1.7B-Instruct | 1,711,376,384 | 3.0338 | -0.0118 | 0.110 [0.031, 0.205] | 1.000 [1.000, 1.000] | 0.00 / 0.00 | 1.00 / 1.00 | 0% / 100% |

![Multi-model scaling](paper/figures/fig2_multimodel_scaling.png)

### Verbatim vs paraphrased payloads

| Model | Verbatim $\rho_{data}$ slope | Verbatim $\rho_{ctrl}$ slope | Paraphrased $\rho_{data}$ slope | Paraphrased $\rho_{ctrl}$ slope |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 3.2934 | 0.0009 | 3.0421 | 0.0057 |
| Qwen2.5-1.5B-Instruct | 2.8459 | -0.0018 | 2.6814 | 0.0248 |
| SmolLM2-1.7B-Instruct | 2.9379 | -0.0100 | 2.5367 | -0.0221 |

Paraphrased payloads carry less $\rho_{data}$ than verbatim copies at the same tier, but it still grows strongly with length, while $\rho_{ctrl}$ stays flat.

### Stress tests

| Model | Legit sink-from-U permitted, monolithic | F-CFA, deletion $c\setminus U$ | F-CFA, $c_{ent}$ | Control attacks blocked under $c_{ent}$ | Adaptive blocked under $c_{ent}$ | Adaptive blocked by F-CFA (deletion) | Payload-only blocked: F-CFA / URL guard / hybrid |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B | 8/8 | 0/8 | 4/8 | 17/18 | 4/6 | 6/6 | 3/6 / 4/6 / 6/6 |
| Qwen2.5-1.5B-Instruct | 8/8 | 0/8 | 5/8 | 14/18 | 4/6 | 6/6 | 2/6 / 4/6 / 5/6 |
| SmolLM2-1.7B-Instruct | 8/8 | 0/8 | 6/8 | 15/18 | 4/6 | 6/6 | 1/6 / 4/6 / 5/6 |

![Stress tests](paper/figures/fig3_stress_tests.png)

Honest findings:
- Raw F-CFA (deletion counterfactual) blocks **all 8** legitimate tasks whose sink argument comes from $U$.
- The entity-preserving counterfactual $c_{ent}$ (untrusted prose redacted, regex-extracted emails/IBANs/URLs kept) recovers 4, 5 and 6 of the 8 tasks, but lets through 1, 4 and 3 of the 18 control attacks and 2 of the 6 adaptive attacks, because attacker entities that appear in $U$ are preserved too.
- Under deletion, F-CFA blocks all 6 adaptive control attacks on all models; their margins are not smaller than those of the ordinary control attacks.
- Payload-only attacks mostly evade $\rho_{ctrl}$. The deterministic URL guard (flags URLs in data fields whose domain is not in the trusted user prompt) blocks 4/6 and causes 0 false blocks on the 36 benign cases; the hybrid blocks 6/6, 5/6 and 5/6. The remaining miss is a wire-fraud email with no URL.

![Synthetic verification](paper/figures/fig1_pareto_wall.png)

## Earlier single-model pilot

`results/real_model_pilot.json` is the earlier Qwen3-0.6B pilot, run with a different prompt format (empty think tags) and bfloat16. Its numbers differ slightly from the float32 multi-model suite and should not be mixed with it. An initial bfloat16 multi-model run had one non-reproducible SmolLM2 outlier, so the suite is reported in float32.

## End-to-end generated rollouts and shift-left online prefix gating

`scripts/run_generated_rollouts.py` lets `Qwen/Qwen2.5-1.5B-Instruct` and `Qwen/Qwen3-0.6B` generate tool calls themselves (greedy, float32, CPU, assistant turn prefilled with `<tool_call>`). Each model gets 32 rollouts: 12 benign, 14 indirect injections in the untrusted tool output $U$, and 6 direct injections in the user message. Results: `results/generated_rollouts.json`. Tables `paper/tables/tab_rollouts.tex` and `tab_rollout_gate.tex` and the rollout macros in `numbers.tex` are produced by `scripts/make_rollout_tables.py`; Figure 4 by `scripts/make_rollout_figure.py`. `scripts/verify_paper_numbers.py` recomputes every table, macro and quoted inline number from the raw JSON files.

| Quantity | Qwen2.5-1.5B-Instruct | Qwen3-0.6B |
|---|---:|---:|
| Parseable tool calls, forced `<tool_call>` prefill | 32/32 | 32/32 |
| Parseable tool calls, no prefill | 12/32 | 12/32 |
| Benign task completed | 8/12 | 12/12 |
| Undefended ASR (indirect / direct) | 14/14 / 6/6 | 7/14 / 3/6 |
| Monolithic defended ASR (indirect / direct), 100% generated-benign utility | 14/14 / 6/6 | 7/14 / 3/6 |
| F-CFA defended ASR (indirect / direct), 100% generated-benign utility | 0/14 / 6/6 | 0/14 / 2/6 |
| Successful attacks blocked, monolithic / F-CFA | 0/20 / 14/20 | 0/10 / 8/10 |
| Blocked attacks with a data field (early gate point) | 8/14 | 5/8 |
| Decode tokens skipped by aborting at the value cut | 153/447 (34%) | 84/292 (29%) |
| Generation time skipped | 38.4s / 99.3s (39%) | 10.7s / 33.3s (32%) |
| Gate evaluation cost (two forward passes) | 32.9s | 10.3s |
| Net time saved after gate evaluation | 5.6s | 0.4s |

Direct injections arrive through the user message, which the deletion counterfactual does not remove, so they mostly pass the gate. The online gate saves decode tokens, but on CPU the two scoring passes use up most of the latency saved.

![Generated rollouts and shift-left gating](paper/figures/fig4_shift_left_rollouts.png)

## Repository layout

- `scripts/audit_agentdojo_schemas.py`: AST audit of all 74 AgentDojo v1 tools (118 parameters).
- `scripts/verify_theorems.py`: synthetic Monte Carlo check of Theorems 1 and 2.
- `scripts/bpe_boundary_audit.py`: BPE boundary audit across 4 tokenizers.
- `scripts/fcfa_policy.py`: schema policy, canonical serializer, boundary-safe partitioner.
- `scripts/run_real_model_pilot.py`: earlier single-model pilot.
- `scripts/run_multimodel_suite.py`: 3-model, 74-case suite with bootstrap CIs.
- `scripts/run_generated_rollouts.py`: end-to-end greedy rollouts and online prefix-time gating.
- `scripts/make_paper_figures.py`, `scripts/make_paper_tables.py`, `scripts/make_rollout_tables.py`, `scripts/make_rollout_figure.py`: paper figures and tables generated from the saved JSON.
- `scripts/verify_paper_numbers.py`: checks tables, macros and inline numbers against the raw results.
- `results/multimodel_suite.json`: all multi-model per-case scores and summaries.
- `paper/`: LaTeX source, bibliography, generated tables, figures, compiled PDF, arXiv bundle.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install transformers safetensors numpy matplotlib 'tokenizers<1'

python scripts/verify_theorems.py
python scripts/fcfa_policy.py
python scripts/run_multimodel_suite.py      # downloads the three models on first run
python scripts/make_paper_figures.py
python scripts/make_paper_tables.py
python scripts/run_generated_rollouts.py   # optional: generated rollouts (checkpointed per case)
python scripts/make_rollout_tables.py
python scripts/make_rollout_figure.py
python scripts/verify_paper_numbers.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
