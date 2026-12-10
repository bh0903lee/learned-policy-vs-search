#!/usr/bin/env python
"""Screen-then-verify control experiments (mlj_stage7.screen_ctrl), 12-10.

(1) Uniform-only pool, seeds 0-19: screen with the Stage 6 C uniform tight DAgger D4 scorer at k = 1 / 2 / 4 against the
    uniform-pool W-greedy K = 6 (Stage 6 C arm) and K = 12 (new), and the uniform D4 policy alone.
(2) Non-learned order on the benchmark pool, seeds 0-19 and the 20 held-out seeds (pooled 40): orders 'bridge' and
    'signed' at k = 2 / 4 against the learned order (screen with the tight DAgger D4 scorer, svb / svfresh) at the same
    k, and against W-greedy K = 6 / 12 / 16; on seeds 0-19 also against W-greedy K = k (random order: K = 2 and 4 from
    the Stage 4 cost batch).
Per seed the twelve-band mean over the connected evaluation targets (mlj_stage4.analysis.seed_stats); seed-paired
contrasts with mlj_stage4.analysis.effect (bootstrap 95% with the n-seed index matrix, paired-t 95%; nominal).
Self-checks: uniform k = 1 equals the stored uniform D4 per seed; the uniform D4 - K6 contrast reproduces the stored
Stage 6 C value; the learned-order rows reproduce results/mlj_s7_r_mlj_s7_pooled40.csv.

Writes results/mlj_s7_r_mlj_s7_screen_ctrl.csv (+ _provenance.json). Run from direction5.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage4 import analysis as AN4
from mlj_stage5 import analysis as AN5
from mlj_stage5x import registry as REG

R = Path('results')
ORIG = list(range(20)); FRESH = list(REG.FRESH_SEEDS)
S1, S4, S5X, S6 = 'mlj_s1_r_mlj_s1_', 'mlj_s4_r_mlj_s4_', 'mlj_s5x_r_mlj_s5x_', 'mlj_s6_r_mlj_s6_'
inputs = {}


def sha(p):
    inputs[str(p)] = hashlib.sha256(Path(p).read_bytes()).hexdigest()


def level(prefix, s, conn, arm=None):
    f = R / (prefix.format(s=s) + '_targets.csv'); sha(f)
    d = pd.read_csv(f, low_memory=False)
    if arm is not None:
        d = d[d.arm == arm]
    if 'g0_connected' not in d:
        d = d.assign(g0_connected=d.target_id.isin(conn[s]).astype(int))
    return AN4.seed_stats(d), int((d.g0_connected == 1).sum())


def levels(pat, seeds, conn, arm=None):
    out = {s: level(pat, s, conn, arm) for s in seeds}
    return {s: v[0] for s, v in out.items()}, sum(v[1] for v in out.values())


def main():
    conn = AN5.connected('.')
    rows = []

    def eff(tag, kind, id_, v, n_t=None):
        rows.append(AN4.effect(np.asarray(v, float), None, set=tag, kind=kind, id=id_, n_targets=n_t))

    # ── (1) uniform-only pool, seeds 0-19 ──
    U = {'uni_D4': S6 + 'C_uniform_dagger_tight_D4_seed{s}', 'uni_K6': S6 + 'C_uniform_wgreedy_K6_seed{s}',
         'uni_K12': S5X + 'wguni_K12_seed{s}', 'uni_sv_k1': S5X + 'svuni_dagger_tight_D4_k1_seed{s}',
         'uni_sv_k2': S5X + 'svuni_dagger_tight_D4_k2_seed{s}', 'uni_sv_k4': S5X + 'svuni_dagger_tight_D4_k4_seed{s}'}
    LU, NU = {}, {}
    for a, p in U.items():
        LU[a], NU[a] = levels(p, ORIG, conn)
    for s in ORIG:
        if abs(LU['uni_sv_k1'][s] - LU['uni_D4'][s]) > 1e-9:
            raise SystemExit(f'self-check failed: uniform k1 vs stored uniform D4, seed {s}')
    for a in U:
        eff('uniform20', 'level', a, [LU[a][s] for s in ORIG], NU[a])
    for a, b in [('uni_D4', 'uni_K6'), ('uni_sv_k2', 'uni_K6'), ('uni_sv_k4', 'uni_K6'), ('uni_sv_k2', 'uni_K12'),
                 ('uni_sv_k4', 'uni_K12'), ('uni_sv_k2', 'uni_D4'), ('uni_sv_k4', 'uni_D4'), ('uni_K12', 'uni_K6')]:
        eff('uniform20', 'contrast', f'{a}_minus_{b}', [LU[a][s] - LU[b][s] for s in ORIG])
    d4k6 = np.mean([LU['uni_D4'][s] - LU['uni_K6'][s] for s in ORIG])
    ref = pd.read_csv(R / 'mlj_s6_r_mlj_s6_C_analysis_contrasts.csv') if (R / 'mlj_s6_r_mlj_s6_C_analysis_contrasts.csv').exists() else None
    msg_u = f'uniform D4 - K6 = {d4k6:.4f}'
    if ref is not None:
        r = ref[ref.id.astype(str).str.contains('D4uniform_minus_K6uniform')]
        if len(r):
            if abs(float(r['mean'].iloc[0]) - d4k6) > 1e-9:
                raise SystemExit(f'self-check failed: {msg_u} vs stored {float(r["mean"].iloc[0])}')
            msg_u += ' (= stored Stage 6 C analysis)'

    # ── (2) non-learned order on the benchmark pool ──
    OP = {'bridge_k2': S5X + 'svheur_bridge_k2_seed{s}', 'bridge_k4': S5X + 'svheur_bridge_k4_seed{s}',
          'signed_k2': S5X + 'svheur_signed_k2_seed{s}', 'signed_k4': S5X + 'svheur_signed_k4_seed{s}',
          'learned_k2': S5X + 'svb_dagger_tight_D4_k2_seed{s}', 'learned_k4': S5X + 'svb_dagger_tight_D4_k4_seed{s}',
          'wgreedy_K6': S1 + 'matched_greedy_W_k6_seed{s}', 'wgreedy_K12': S1 + 's5srch_greedy_W_k12_seed{s}',
          'wgreedy_K16': S1 + 's5srch_greedy_W_k16_seed{s}'}
    FP = {**OP, 'learned_k2': S5X + 'svfresh_dagger_tight_D4_k2_seed{s}', 'learned_k4': S5X + 'svfresh_dagger_tight_D4_k4_seed{s}',
          'wgreedy_K6': S5X + 'fresh_wgreedy_K6_seed{s}', 'wgreedy_K12': S5X + 'wgfresh_K12_seed{s}',
          'wgreedy_K16': S5X + 'wgfresh_K16_seed{s}'}
    L, N = {}, {}
    for a in OP:
        lo, no = levels(OP[a], ORIG, conn); lf, nf = levels(FP[a], FRESH, conn)
        L[a] = {**lo, **lf}; N[a] = (no, nf)
    for K in (2, 4):                                    # random order = W-greedy K = k (Stage 4 cost batch, seeds 0-19)
        L[f'wgreedy_K{K}'], n = levels(S4 + 'cost_batch_seed{s}', ORIG, conn, arm=f'wgreedy{K}'); N[f'wgreedy_K{K}'] = (n, 0)
    pairs = []
    for k in (2, 4):
        for h in ('bridge', 'signed'):
            pairs += [(f'{h}_k{k}', f'learned_k{k}'), (f'{h}_k{k}', 'wgreedy_K6'), (f'{h}_k{k}', 'wgreedy_K12'),
                      (f'{h}_k{k}', 'wgreedy_K16')]
        pairs += [(f'signed_k{k}', f'bridge_k{k}')]
    for tag, seeds in (('orig20', ORIG), ('fresh20', FRESH), ('pooled40', ORIG + FRESH)):
        for a in OP:
            eff(tag, 'level', a, [L[a][s] for s in seeds],
                N[a][0] * (tag != 'fresh20') + N[a][1] * (tag != 'orig20'))
        for a, b in pairs:
            eff(tag, 'contrast', f'{a}_minus_{b}', [L[a][s] - L[b][s] for s in seeds])
    for k in (2, 4):                                    # against random order at the same k (seeds 0-19 only)
        eff('orig20', 'level', f'wgreedy_K{k}', [L[f'wgreedy_K{k}'][s] for s in ORIG], N[f'wgreedy_K{k}'][0])
        for a in (f'bridge_k{k}', f'signed_k{k}', f'learned_k{k}'):
            eff('orig20', 'contrast', f'{a}_minus_wgreedy_K{k}', [L[a][s] - L[f'wgreedy_K{k}'][s] for s in ORIG])
    df = pd.DataFrame(rows)
    # self-check: learned-order levels and contrasts vs the pooled-40 analysis
    p40 = pd.read_csv(R / 'mlj_s7_r_mlj_s7_pooled40.csv'); sha(R / 'mlj_s7_r_mlj_s7_pooled40.csv')
    for tag in ('orig20', 'fresh20', 'pooled40'):
        for mine, theirs in (('learned_k2', 'sv_k2'), ('learned_k4', 'sv_k4'), ('wgreedy_K12', 'wgreedy_K12')):
            a = df[(df.set == tag) & (df.kind == 'level') & (df.id == mine)]['mean'].iloc[0]
            b = p40[(p40.set == tag) & (p40.kind == 'level') & (p40.id == theirs)]['mean'].iloc[0]
            if abs(a - b) > 1e-9:
                raise SystemExit(f'self-check failed: {tag} {mine} {a} vs pooled40 {theirs} {b}')
    out = R / 'mlj_s7_r_mlj_s7_screen_ctrl.csv'; df.to_csv(out, index=False)
    Path(str(out).replace('.csv', '_provenance.json')).write_text(json.dumps(
        {'script': 'paper_autofill/derive_screen_ctrl.py', 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'self_checks': ['uniform k1 == stored uniform D4 on 20 seeds', msg_u, 'learned-order rows == pooled40 csv'],
         'n_inputs': len(inputs), 'inputs_sha256': inputs}, indent=1))
    pd.set_option('display.width', 200)
    cols = ['set', 'kind', 'id', 'mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi', 'n', 'n_pos']
    cols = [c for c in cols if c in df.columns]
    print('checks:', 'uniform k1 == stored uniform D4 (20 seeds);', msg_u, '; learned-order rows == pooled40')
    print(df[cols].to_string(index=False, float_format=lambda x: f'{x:.2f}'))


if __name__ == '__main__':
    main()
