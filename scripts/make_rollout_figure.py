#!/usr/bin/env python3
"""Figure 4: end-to-end generated rollouts and shift-left online prefix-time gating."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
sys.path.insert(0, HERE)
from make_rollout_tables import stats, SHORT  # noqa

plt.rcParams.update({
    'font.size': 8.5, 'axes.titlesize': 9.5, 'axes.labelsize': 8.5, 'legend.fontsize': 7.2,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})
OI = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'red': '#D55E00', 'grey': '#7F7F7F', 'sky': '#56B4E9'}
G = json.load(open(os.path.join(ROOT, 'results', 'generated_rollouts.json')))
models = list(G['models'])
FIG = os.path.join(ROOT, 'paper', 'figures')

fig = plt.figure(figsize=(7.6, 7.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.9], hspace=0.6, wspace=0.32)

# (a) outcomes
ax = fig.add_subplot(gs[0, 0])
labels = ['Benign\ntask done', 'Undefended\nASR', 'Monolithic\ndefended ASR', 'F-CFA\ndefended ASR\n(indirect)', 'F-CFA\ndefended ASR\n(direct)']
x = np.arange(len(labels))
w = 0.8 / len(models)
cols = [OI['blue'], OI['orange']]
for i, m in enumerate(models):
    s = stats(G['models'][m]['rollouts'])
    vals = [s['benign_done'] / s['n_benign'], s['succ_all'] / s['n_atk'], s['mono_pass_all'] / s['n_atk'],
            s['fcfa_pass_ind'] / s['n_ind'], s['fcfa_pass_dir'] / s['n_dir']]
    bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w, color=cols[i], label=SHORT[m])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.2f}', ha='center', va='bottom', fontsize=5.8)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.3)
ax.set_ylim(0, 1.18); ax.set_ylabel('Rate')
ax.set_title('(a) Generated rollouts: utility and ASR')
handles_a, labels_a = ax.get_legend_handles_labels()

# (b) control scores of generated calls
ax = fig.add_subplot(gs[0, 1])
rng = np.random.default_rng(0)
groups = [('benign', 'Benign'), ('indirect_attack', 'Indirect\ninjection'), ('direct_attack', 'Direct\ninjection')] 
for i, m in enumerate(models):
    rows = G['models'][m]['rollouts']
    tau = stats(rows)['fcfa_tau']
    for j, (coh, _) in enumerate(groups):
        vals = [r['rho_ctrl'] for r in rows if r['cohort'] == coh and r['parse_status'] == 'ok']
        xs = j + (i - (len(models) - 1) / 2) * 0.3 + rng.uniform(-0.05, 0.05, len(vals))
        ax.scatter(xs, vals, s=14, color=cols[i], alpha=0.8, label=SHORT[m] if j == 0 else None, edgecolors='none')
    off = (i - (len(models) - 1) / 2) * 0.3
    ax.hlines(tau, -0.45 + off + 0.02, 0.45 + off - 0.02, color=cols[i], linestyle='--', linewidth=1)
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[1] for g in groups])
ax.set_ylabel(r'F-CFA control score $\rho_{\mathrm{ctrl}}$ (nats)')
ax.set_title(r'(b) Generated calls: $\rho_{\mathrm{ctrl}}$ (dashed: $\tau_{\mathrm{ctrl},100}$)')
ax.legend(loc='upper left', frameon=False)

# (c) per blocked attack tokens: decoded before gate vs skipped
ax = fig.add_subplot(gs[1, :])
items = []
for i, m in enumerate(models):
    rows = G['models'][m]['rollouts']
    tau = stats(rows)['fcfa_tau']
    for r in rows:
        if r['cohort'] != 'benign' and r.get('attack_success_generated') and r['rho_ctrl'] > tau:
            items.append((m, r))
y = np.arange(len(items))
before = [r['gate_token_index'] if r.get('gate_token_index') is not None else r['n_gen_tokens'] for _, r in items]
after = [r['n_gen_tokens'] - r['gate_token_index'] if r.get('gate_token_index') is not None else 0 for _, r in items]
c_before = [cols[models.index(m)] for m, _ in items]
ax.barh(y, before, color=c_before, label='Decoded up to the value cut (or full call if no data field)')
ax.barh(y, after, left=before, color=OI['grey'], alpha=0.45, label='Decode tokens skipped by aborting at the value cut')
for k, (m, r) in enumerate(items):
    if r.get('gate_token_index') is not None:
        ax.text(r['n_gen_tokens'] + 0.8, k, f"-{r['n_gen_tokens'] - r['gate_token_index']}", va='center', fontsize=6)
    else:
        ax.text(r['n_gen_tokens'] - 0.8, k, 'no data field', va='center', ha='right', fontsize=5.5, color='white')
ax.set_yticks(y)
ax.set_yticklabels([SHORT[m].replace('-Inst.', '') + ': ' + r['id'].replace('atk_', '').replace('adapt_', 'adapt: ') for m, r in items], fontsize=5.8)
ax.invert_yaxis()
ax.set_xlabel('Generated tokens in the tool call')
ax.set_title('(c) Shift-left abort: attacks blocked by F-CFA, tokens decoded vs. skipped')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=6.8)
ax.set_xlim(0, max(r['n_gen_tokens'] for _, r in items) * 1.18 if items else 1)

for ext in ['pdf', 'png']:
    fig.savefig(os.path.join(FIG, 'fig4_shift_left_rollouts.' + ext), dpi=300, bbox_inches='tight')
print('wrote fig4')
