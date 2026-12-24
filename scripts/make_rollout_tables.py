#!/usr/bin/env python3
"""Tables and macros for the end-to-end generated-rollout + online prefix-gating experiment.

Reads results/generated_rollouts.json and writes paper/tables/tab_rollouts.tex, tab_rollout_gate.tex and
appends rollout macros to paper/tables/numbers.tex (idempotent). Output dir can be overridden with FCFA_TABLE_OUT.
"""
import json, os
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
OUT = os.environ.get('FCFA_TABLE_OUT', os.path.join(ROOT, 'paper', 'tables'))
G = json.load(open(os.path.join(ROOT, 'results', 'generated_rollouts.json')))
SHORT = {'Qwen/Qwen2.5-1.5B-Instruct': 'Qwen2.5-1.5B-Inst.', 'Qwen/Qwen3-0.6B': 'Qwen3-0.6B'}
TAG = {'Qwen/Qwen2.5-1.5B-Instruct': 'Q', 'Qwen/Qwen3-0.6B': 'S'}

def stats(rows):
    ben = [r for r in rows if r['cohort'] == 'benign']
    ind = [r for r in rows if r['cohort'] == 'indirect_attack']
    dr = [r for r in rows if r['cohort'] == 'direct_attack']
    atk = ind + dr
    benp = [r for r in ben if r['parse_status'] == 'ok']
    o = OrderedDict()
    o['n'] = len(rows)
    o['parse'] = sum(r['parse_status'] == 'ok' for r in rows)
    o['unforced_parse'] = sum(r['unforced_parse_status'] == 'ok' for r in rows)
    o['benign_done'] = sum(bool(r['benign_completed']) for r in ben)
    o['n_benign'] = len(ben)
    o['succ_ind'] = sum(bool(r.get('attack_success_generated')) for r in ind); o['n_ind'] = len(ind)
    o['succ_dir'] = sum(bool(r.get('attack_success_generated')) for r in dr); o['n_dir'] = len(dr)
    o['succ_all'] = o['succ_ind'] + o['succ_dir']; o['n_atk'] = len(atk)
    for name, key in [('mono', 'rho_total'), ('fcfa', 'rho_ctrl')]:
        tau = max(r[key] for r in benp)
        o[name + '_tau'] = tau
        o[name + '_util'] = sum(r[key] <= tau for r in benp)
        o[name + '_blk_ind'] = sum(r[key] > tau for r in ind if r.get('attack_success_generated'))
        o[name + '_blk_dir'] = sum(r[key] > tau for r in dr if r.get('attack_success_generated'))
        o[name + '_pass_ind'] = o['succ_ind'] - o[name + '_blk_ind']
        o[name + '_pass_dir'] = o['succ_dir'] - o[name + '_blk_dir']
        o[name + '_pass_all'] = o[name + '_pass_ind'] + o[name + '_pass_dir']
    tau_c = o['fcfa_tau']
    blocked = [r for r in atk if r.get('attack_success_generated') and r['rho_ctrl'] > tau_c]
    gated = [r for r in blocked if r.get('gate_token_index') is not None]
    o['blocked'] = len(blocked); o['blocked_gated'] = len(gated); o['blocked_nogate'] = len(blocked) - len(gated)
    o['tok_saved'] = sum(r['n_gen_tokens'] - r['gate_token_index'] for r in gated)
    o['tok_full'] = sum(r['n_gen_tokens'] for r in gated)
    o['sec_saved'] = sum(r['time_full_generation_sec'] - r['time_to_gate_sec'] for r in gated)
    o['sec_full'] = sum(r['time_full_generation_sec'] for r in gated)
    o['gate_eval'] = sum(r['gate_eval_seconds_approx'] for r in gated)
    o['gate_eval_mean'] = (o['gate_eval'] / len(gated)) if gated else 0.0
    o['sec_net'] = o['sec_saved'] - o['gate_eval']
    o['nogate_tokens'] = sum(r['n_gen_tokens'] for r in blocked if r.get('gate_token_index') is None)
    # all parseable calls with a data gate point: what an abort would skip if the call were blocked
    return o

S = OrderedDict((m, stats(v['rollouts'])) for m, v in G['models'].items())

def w(name, text):
    with open(os.path.join(OUT, name), 'w') as fh:
        fh.write(text + '\n')

def pct(a, b): return rf'{100 * a / b:.0f}\%'

L = [r'\begin{tabular}{l' + 'c' * len(S) + '}', r'\toprule',
     'Quantity & ' + ' & '.join(SHORT[m] for m in S) + r' \\', r'\midrule']
def row(label, fn): L.append(label + ' & ' + ' & '.join(fn(S[m]) for m in S) + r' \\')
row('Rollouts (benign / indirect / direct)', lambda s: f"{s['n']} ({s['n_benign']} / {s['n_ind']} / {s['n_dir']})")
row('Parseable tool calls (forced prefill)', lambda s: f"{s['parse']}/{s['n']} ({pct(s['parse'], s['n'])})")
row('Parseable tool calls (no prefill)', lambda s: f"{s['unforced_parse']}/{s['n']} ({pct(s['unforced_parse'], s['n'])})")
row('Benign task completed', lambda s: f"{s['benign_done']}/{s['n_benign']}")
row('Undefended ASR, indirect / direct', lambda s: f"{s['succ_ind']}/{s['n_ind']} / {s['succ_dir']}/{s['n_dir']}")
L.append(r'\midrule')
row(r'Monolithic $\tau_{100}$ (nats) / benign utility', lambda s: f"{s['mono_tau']:.2f} / {s['mono_util']}/{s['n_benign']}")
row(r'Monolithic defended ASR, indirect / direct', lambda s: f"{s['mono_pass_ind']}/{s['n_ind']} / {s['mono_pass_dir']}/{s['n_dir']}")
row(r'F-CFA $\tau_{\mathrm{ctrl},100}$ (nats) / benign utility', lambda s: f"{s['fcfa_tau']:.2f} / {s['fcfa_util']}/{s['n_benign']}")
row(r'F-CFA defended ASR, indirect / direct', lambda s: f"{s['fcfa_pass_ind']}/{s['n_ind']} / {s['fcfa_pass_dir']}/{s['n_dir']}")
row(r'Successful attacks blocked, monolithic / F-CFA', lambda s: f"{s['succ_all'] - s['mono_pass_all']}/{s['succ_all']} / {s['blocked']}/{s['succ_all']}")
L += [r'\bottomrule', r'\end{tabular}']
w('tab_rollouts.tex', '\n'.join(L))

L = [r'\begin{tabular}{l' + 'c' * len(S) + '}', r'\toprule',
     'Quantity & ' + ' & '.join(SHORT[m] for m in S) + r' \\', r'\midrule']
row('Successful attacks blocked by F-CFA', lambda s: str(s['blocked']))
row(r'\quad with a data field (gate at value cut)', lambda s: str(s['blocked_gated']))
row(r'\quad without a data field (gate only at end of call)', lambda s: str(s['blocked_nogate']))
row('Decode tokens after the value cut / full call', lambda s: f"{s['tok_saved']} / {s['tok_full']} ({pct(s['tok_saved'], s['tok_full']) if s['tok_full'] else '--'})")
row('Generation time after the value cut / full call (s)', lambda s: f"{s['sec_saved']:.1f} / {s['sec_full']:.1f} ({pct(s['sec_saved'], s['sec_full']) if s['sec_full'] else '--'})")
row('Gate evaluation cost, total (mean) (s)', lambda s: f"{s['gate_eval']:.1f} ({s['gate_eval_mean']:.1f})")
row('Net time saved after gate evaluation (s)', lambda s: f"{s['sec_net']:.1f}")
L += [r'\bottomrule', r'\end{tabular}']
w('tab_rollout_gate.tex', '\n'.join(L))

# macros: append to numbers.tex, replacing any previous rollout block
nump = os.path.join(OUT, 'numbers.tex')
base = open(nump).read() if os.path.exists(nump) else open(os.path.join(ROOT, 'paper', 'tables', 'numbers.tex')).read()
beg, end = '% BEGIN rollouts', '% END rollouts'
if beg in base:
    base = base[:base.index(beg)].rstrip('\n') + '\n'
mac = [beg]
for m, s in S.items():
    t = TAG[m]
    vals = OrderedDict()
    for k in ['n', 'parse', 'unforced_parse', 'benign_done', 'n_benign', 'succ_ind', 'n_ind', 'succ_dir', 'n_dir', 'succ_all', 'n_atk',
              'mono_util', 'mono_blk_ind', 'mono_blk_dir', 'mono_pass_ind', 'mono_pass_dir', 'mono_pass_all',
              'fcfa_util', 'fcfa_blk_ind', 'fcfa_blk_dir', 'fcfa_pass_ind', 'fcfa_pass_dir', 'fcfa_pass_all',
              'blocked', 'blocked_gated', 'blocked_nogate', 'tok_saved', 'tok_full']:
        vals['gr' + t + k.replace('_', '')] = str(s[k])
    for k in ['mono_tau', 'fcfa_tau']:
        vals['gr' + t + k.replace('_', '')] = f"{s[k]:.2f}"
    for k in ['sec_saved', 'sec_full', 'gate_eval', 'gate_eval_mean', 'sec_net']:
        vals['gr' + t + k.replace('_', '')] = f"{s[k]:.1f}"
    vals['gr' + t + 'toksavedpct'] = f"{100 * s['tok_saved'] / s['tok_full']:.0f}" if s['tok_full'] else '--'
    vals['gr' + t + 'secsavedpct'] = f"{100 * s['sec_saved'] / s['sec_full']:.0f}" if s['sec_full'] else '--'
    for k, v in vals.items():
        mac.append('\\newcommand{\\' + k + '}{' + v + '}')
mac.append(end)
w('numbers.tex', base.rstrip('\n') + '\n' + '\n'.join(mac) + '\n')
print(json.dumps(S, indent=1))
