#!/usr/bin/env python
"""Pooled 40-seed estimates: the original seeds 0-19 together with the held-out seeds 81000-81021 (without 81005 and
81014) for every arm and contrast that exists, under one protocol, on both seed sets (review 16_분산보고_검토.md §1.2).

Arms     random, W-greedy K = 6 / 12 / 16 / 32, tight DAgger 1x and D4, S4 at D4, screen-then-verify with the
         tight DAgger D4 scorer at k = 1 / 2 / 4.
Per seed the twelve-band mean over the connected evaluation targets (mlj_stage4.analysis.seed_stats); band-wise rates
for the 'bandre' rows (mlj_stage5x.analysis.band_series). Contrasts are seed-paired; statistics are
mlj_stage4.analysis.effect unchanged: bootstrap 95% with the index matrix of n seeds (AN4.idx_for, default_rng(20261119)),
paired-t 95%, and the Bonferroni paired-t interval with the UNCHANGED family size m of the stored analysis
(tight DAgger D4 - W-greedy K6: bud_gap m = 10; tight DAgger D4 - 1x: bud_gain m = 10; every other row nominal).

Rows are written for three seed sets: pooled40, orig20 (seeds 0-19), fresh20 (held-out seeds).
Self-checks (the script stops on a failure):
  (a) orig20 reproduces the stored analyses (bud, steps, srch, svb_sym, screen_vs_search, bandre) to 1e-9;
  (b) fresh20 reproduces the stored fresh analysis and derive_svfresh.py to 1e-9;
  (c) prints the tight DAgger / S4 / value_PE / PPO D16 levels of the budget study (19 seeds) next to the saturation
      study (20 seeds).
Also records, per pooled contrast, the Welch p of the difference between the two seed sets (provenance only).

Writes   results/mlj_s7_r_mlj_s7_pooled40.csv (+ _provenance.json with input sha256)
Run from direction5:  python paper_autofill/derive_pooled40.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from mlj_stage4 import analysis as AN4
from mlj_stage5 import analysis as AN5
from mlj_stage5x import registry as REG

R = Path('results')
ORIG = list(range(20))
FRESH = list(REG.FRESH_SEEDS)
BANDS = list(AN4.BANDS)
inputs = {}

S1, S4, S5X = 'mlj_s1_r_mlj_s1_', 'mlj_s4_r_mlj_s4_', 'mlj_s5x_r_mlj_s5x_'
ORIG_PAT = {'random': S1 + 'b1_random_seed{s}', 'wgreedy_K6': S1 + 'matched_greedy_W_k6_seed{s}',
            'wgreedy_K12': S1 + 's5srch_greedy_W_k12_seed{s}', 'wgreedy_K16': S1 + 's5srch_greedy_W_k16_seed{s}',
            'wgreedy_K32': S1 + 's5srch_greedy_W_k32_seed{s}', 'dagger_tight_1x': S1 + 'a2eval_dagger_tight_seed{s}',
            'dagger_tight_D4': S4 + 'bud_dagger_tight_D4_seed{s}', 'S4_D4': S4 + 'bud_S4_D4_seed{s}',
            'sv_k1': S5X + 'svb_dagger_tight_D4_k1_seed{s}', 'sv_k2': S5X + 'svb_dagger_tight_D4_k2_seed{s}',
            'sv_k4': S5X + 'svb_dagger_tight_D4_k4_seed{s}'}
FRESH_PAT = {'random': S5X + 'fresh_random_seed{s}', 'wgreedy_K6': S5X + 'fresh_wgreedy_K6_seed{s}',
             'wgreedy_K12': S5X + 'wgfresh_K12_seed{s}', 'wgreedy_K16': S5X + 'wgfresh_K16_seed{s}',
             'wgreedy_K32': S5X + 'fresh_wgreedy_K32_seed{s}', 'dagger_tight_1x': S5X + 'fresh_dagger_tight_1x_seed{s}',
             'dagger_tight_D4': S5X + 'fresh_dagger_tight_D4_seed{s}', 'S4_D4': S5X + 'fresh_S4_D4_seed{s}',
             'sv_k1': S5X + 'svfresh_dagger_tight_D4_k1_seed{s}', 'sv_k2': S5X + 'svfresh_dagger_tight_D4_k2_seed{s}',
             'sv_k4': S5X + 'svfresh_dagger_tight_D4_k4_seed{s}'}
# (a, b, Bonferroni family size of the stored analysis or None)
PAIRS = [('dagger_tight_D4', 'wgreedy_K6', 10), ('dagger_tight_D4', 'dagger_tight_1x', 10),
         ('dagger_tight_D4', 'wgreedy_K12', None), ('dagger_tight_D4', 'wgreedy_K16', None),
         ('dagger_tight_D4', 'wgreedy_K32', None), ('dagger_tight_D4', 'random', None),
         ('dagger_tight_1x', 'wgreedy_K6', None), ('S4_D4', 'wgreedy_K6', None), ('dagger_tight_D4', 'S4_D4', None)]
for k in (1, 2, 4):
    for K in (6, 12, 16, 32):
        PAIRS.append((f'sv_k{k}', f'wgreedy_K{K}', None))
    PAIRS.append((f'sv_k{k}', 'dagger_tight_D4', None))
PAIRS += [('wgreedy_K16', 'wgreedy_K12', None), ('wgreedy_K32', 'wgreedy_K16', None), ('wgreedy_K6', 'random', None)]


def sha(p):
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest(); inputs[str(p)] = h; return h


def load(pat, seeds, conn):
    out = {}
    for s in seeds:
        f = R / (pat.format(s=s) + '_targets.csv'); sha(f)
        d = pd.read_csv(f, low_memory=False)
        if 'g0_connected' not in d:
            d = d.assign(g0_connected=d.target_id.isin(conn[s]).astype(int))
        out[s] = d
    return out


def per_seed(tabs):
    lv = {s: AN4.seed_stats(d) for s, d in tabs.items()}
    bd = {b: {s: 100.0 * float((d[d.g0_connected == 1][f'hit_{b}'] >= 0).mean()) for s, d in tabs.items()} for b in BANDS}
    nt = {s: int((d.g0_connected == 1).sum()) for s, d in tabs.items()}
    return lv, bd, nt


def rows_for(tag, seeds, L, B, NT):
    rows = []
    for arm in L:
        v = np.array([L[arm][s] for s in seeds])
        rows.append(AN4.effect(v, None, set=tag, kind='level', id=arm, n_targets=sum(NT[arm][s] for s in seeds)))
    for a, b, m in PAIRS:
        v = np.array([L[a][s] - L[b][s] for s in seeds])
        rows.append(AN4.effect(v, m, set=tag, kind='contrast', id=f'{a}_minus_{b}', a=a, b=b,
                               n_targets=sum(NT[a][s] for s in seeds)))
    for band in BANDS:
        v = np.array([B['dagger_tight_D4'][band][s] - B['wgreedy_K6'][band][s] for s in seeds])
        rows.append(AN4.effect(v, None, set=tag, kind='band', id=f'dagger_tight_D4_minus_wgreedy_K6_{band}', band=band))
    return rows


def close(x, y, what):
    if not (abs(float(x) - float(y)) <= 1e-9):
        raise SystemExit(f'self-check failed: {what}: {x} != {y}')


def check_orig(df):
    o = df[df.set == 'orig20'].set_index(['kind', 'id'])
    bud = pd.read_csv(R / (S4 + 'bud_analysis_contrasts.csv')).set_index('id'); sha(R / (S4 + 'bud_analysis_contrasts.csv'))
    r, g = o.loc[('contrast', 'dagger_tight_D4_minus_wgreedy_K6')], bud.loc['gap_wgreedy_minus_dagger_tight_D4']
    for x, y in (('mean', 'mean'), ('t_lo', 't_hi'), ('t_hi', 't_lo'), ('bonf_lo', 'bonf_hi'), ('bonf_hi', 'bonf_lo')):
        close(r[x], -g[y], f'D4-K6 {x} vs bud gap')
    for x, y in (('ci_lo', 'ci_hi'), ('ci_hi', 'ci_lo')):          # bootstrap of the negated vector: quantiles mirror
        if abs(r[x] + g[y]) > 1e-6:
            raise SystemExit(f'self-check failed: D4-K6 {x} vs bud gap {y}')
    r, g = o.loc[('contrast', 'dagger_tight_D4_minus_dagger_tight_1x')], bud.loc['gain_dagger_tight_D4_minus_1x']
    for x in ('mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi', 'bonf_lo', 'bonf_hi'):
        close(r[x], g[x], f'D4-1x {x} vs bud gain')
    srch = pd.read_csv(R / 'mlj_s5_r_mlj_s5_srch_analysis_contrasts.csv').set_index('id'); sha(R / 'mlj_s5_r_mlj_s5_srch_analysis_contrasts.csv')
    for K in (6, 12, 16, 32):
        for x in ('mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi'):
            close(o.loc[('contrast', f'dagger_tight_D4_minus_wgreedy_K{K}')][x], srch.loc[f'dagger_tight_D4_minus_wgreedy_K{K}'][x], f'srch K{K} {x}')
    sc = pd.read_csv(R / (S5X + 'screen_vs_search.csv')).set_index(['kind', 'id']); sha(R / (S5X + 'screen_vs_search.csv'))
    for k in (2, 4):
        for K in (6, 12, 16, 32):
            for x in ('mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi'):
                close(o.loc[('contrast', f'sv_k{k}_minus_wgreedy_K{K}')][x], sc.loc[('contrast', f'sv_D4_k{k}_minus_wgreedy_K{K}')][x], f'scr k{k} K{K} {x}')
        close(o.loc[('level', f'sv_k{k}')]['mean'], sc.loc[('level', f'sv_D4_k{k}')]['mean'], f'scr level k{k}')
    for K in (6, 12, 16, 32):
        close(o.loc[('level', f'wgreedy_K{K}')]['mean'], sc.loc[('level', f'wgreedy_K{K}')]['mean'], f'scr level K{K}')
    bl = pd.read_csv(R / (S4 + 'bud_analysis_levels.csv')).set_index('arm'); sha(R / (S4 + 'bud_analysis_levels.csv'))
    for a, b in (('dagger_tight_D4', 'dagger_tight_D4'), ('S4_D4', 'S4_D4')):
        for x in ('mean', 'ci_lo', 'ci_hi'):
            close(o.loc[('level', a)][x], bl.loc[b][x], f'level {a} {x}')
    st = pd.read_csv(R / 'mlj_s5_r_mlj_s5_bud_steps.csv').set_index(['kind', 'id']); sha(R / 'mlj_s5_r_mlj_s5_bud_steps.csv')
    for a, b in (('dagger_tight_1x', 'dagger_tight_1x'), ('wgreedy_K6', 'wgreedy_K6'), ('S4_D4', 'S4_D4')):
        close(o.loc[('level', a)]['mean'], st.loc[('level', b)]['mean'], f'steps level {a}')
    g = st.loc[('step', 'wgreedy_K6_minus_S4_D4')]
    close(o.loc[('contrast', 'S4_D4_minus_wgreedy_K6')]['mean'], -g['mean'], 'S4_D4-K6 vs steps')
    br = pd.read_csv(R / (S5X + 'bandre_analysis_contrasts.csv')).set_index('id'); sha(R / (S5X + 'bandre_analysis_contrasts.csv'))
    for b in BANDS:
        for x in ('mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi'):
            close(o.loc[('band', f'dagger_tight_D4_minus_wgreedy_K6_{b}')][x], br.loc[f'bandre_dagger_tight_D4_minus_wgreedy_K6_{b}'][x], f'bandre {b} {x}')
    ss = pd.read_csv(R / (S5X + 'svb_sym.csv')).set_index(['kind', 'id']); sha(R / (S5X + 'svb_sym.csv'))
    for k in (2, 4):
        close(o.loc[('contrast', f'sv_k{k}_minus_wgreedy_K6')]['ci_lo'], ss.loc[('contrast', f'sv_D4_k{k}_minus_wgreedy6')]['ci_lo'], f'svs k{k}')
    return 'orig20: bud gap/gain (incl. Bonferroni), srch K6/12/16/32, screen k2/k4 vs K6-32 and levels, bud/steps levels, S4_D4-K6, bandre 12 bands, svb_sym: all equal'


def check_fresh(df):
    f = df[df.set == 'fresh20'].set_index(['kind', 'id'])
    fc = pd.read_csv(R / (S5X + 'fresh_analysis_contrasts.csv')).set_index('id'); sha(R / (S5X + 'fresh_analysis_contrasts.csv'))
    m = {'fresh_D4_minus_wgreedy_K6': 'dagger_tight_D4_minus_wgreedy_K6', 'fresh_dagger_tight_D4_minus_wgreedy_K32': 'dagger_tight_D4_minus_wgreedy_K32',
         'fresh_dagger_tight_D4_minus_dagger_tight_1x': 'dagger_tight_D4_minus_dagger_tight_1x',
         'fresh_dagger_tight_D4_minus_random': 'dagger_tight_D4_minus_random', 'fresh_dagger_tight_1x_minus_wgreedy_K6': 'dagger_tight_1x_minus_wgreedy_K6',
         'fresh_S4_D4_minus_wgreedy_K6': 'S4_D4_minus_wgreedy_K6'}
    for old, new in m.items():
        for x in ('mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi'):
            close(f.loc[('contrast', new)][x], fc.loc[old][x], f'fresh {old} {x}')
    fl = pd.read_csv(R / (S5X + 'fresh_analysis_levels.csv')).set_index('arm'); sha(R / (S5X + 'fresh_analysis_levels.csv'))
    for a in ('random', 'wgreedy_K6', 'wgreedy_K32', 'dagger_tight_1x', 'dagger_tight_D4', 'S4_D4'):
        close(f.loc[('level', a)]['mean'], fl.loc[a]['mean'], f'fresh level {a}')
    sv = pd.read_csv(R / 'mlj_s7_r_mlj_s7_svfresh_analysis.csv'); sha(R / 'mlj_s7_r_mlj_s7_svfresh_analysis.csv')
    sv = sv[sv.seeds == 'fresh_81000+'].set_index(['kind', 'id'])
    for (kind, i), r in sv.iterrows():
        if (kind, i) in f.index:
            for x in ('mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi'):
                close(f.loc[(kind, i)][x], r[x], f'svfresh {i} {x}')
    return 'fresh20: fresh analysis (6 contrasts, 6 levels) and svfresh (fresh rows): all equal'


def d16_table():
    bl = pd.read_csv(R / (S4 + 'bud_analysis_levels.csv')).set_index('arm')
    sat = pd.read_csv(R / 'mlj_s5_r_mlj_s5_sat_analysis_levels.csv'); sha(R / 'mlj_s5_r_mlj_s5_sat_analysis_levels.csv')
    out = []
    for bud_arm, learner in (('S4_D16', 'S4'), ('value_fiedler_D16', 'value_fiedler'), ('ppo_D16', 'ppo'), ('dagger_tight_D16', 'dagger_tight')):
        b = bl.loc[bud_arm] if bud_arm in bl.index else None
        cand = sat[sat.arm.astype(str).str.contains(learner) & sat.arm.astype(str).str.contains('D16')]
        s = cand.iloc[0] if len(cand) else None
        out.append({'arm': bud_arm, 'budget_study_mean': None if b is None else float(b['mean']), 'budget_study_n': None if b is None else int(b['n']),
                    'saturation_arm': None if s is None else s['arm'], 'saturation_mean': None if s is None else float(s['mean']),
                    'saturation_n': None if s is None else int(s['n'])})
    return pd.DataFrame(out)


def main():
    conn = AN5.connected('.')
    L, B, NT = {}, {}, {}
    for arm in ORIG_PAT:
        lo, bo, no = per_seed(load(ORIG_PAT[arm], ORIG, conn))
        lf, bf, nf = per_seed(load(FRESH_PAT[arm], FRESH, conn))
        L[arm] = {**lo, **lf}; NT[arm] = {**no, **nf}
        B[arm] = {b: {**bo[b], **bf[b]} for b in BANDS}
    for s in FRESH:                                    # screen k = 1 equals the stored D4 evaluation of the same checkpoint
        close(L['sv_k1'][s], L['dagger_tight_D4'][s], f'fresh seed {s} sv k1 vs D4')
    rows = rows_for('orig20', ORIG, L, B, NT) + rows_for('fresh20', FRESH, L, B, NT) + rows_for('pooled40', ORIG + FRESH, L, B, NT)
    df = pd.DataFrame(rows)
    # heterogeneity between the two seed sets (Welch p), provenance only
    het = {}
    for a, b, _ in PAIRS:
        vo = np.array([L[a][s] - L[b][s] for s in ORIG]); vf = np.array([L[a][s] - L[b][s] for s in FRESH])
        het[f'{a}_minus_{b}'] = float(sps.ttest_ind(vo, vf, equal_var=False).pvalue)
    df['welch_p_sets'] = [het.get(i, np.nan) if (s == 'pooled40' and k == 'contrast') else np.nan for s, k, i in zip(df.set, df.kind, df.id)]
    msgs = [check_orig(df), check_fresh(df)]
    d16 = d16_table()
    out = R / 'mlj_s7_r_mlj_s7_pooled40.csv'; df.to_csv(out, index=False)
    Path(str(out).replace('.csv', '_provenance.json')).write_text(json.dumps(
        {'script': 'paper_autofill/derive_pooled40.py', 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'orig_seeds': ORIG, 'fresh_seeds': FRESH, 'self_checks': msgs, 'd16_19_vs_20': d16.to_dict('records'),
         'welch_p_sets': het, 'n_inputs': len(inputs), 'inputs_sha256': inputs}, indent=1))
    print('\n'.join(msgs))
    print('\nD16: budget study vs saturation study'); print(d16.to_string(index=False))
    p = df[df.set == 'pooled40']
    print('\npooled40 (bootstrap 95% | paired-t 95% | Bonferroni | n_pos/n | n_targets | Welch p orig vs fresh)')
    for _, r in p.iterrows():
        if r.kind == 'band':
            continue
        bon = '' if pd.isna(r.bonf_lo) else f' bonf[{r.bonf_lo:.2f},{r.bonf_hi:.2f}] m={int(r.family_m)}'
        print(f'{r.kind:8s} {r.id:42s} {r["mean"]:7.2f} [{r.ci_lo:.2f},{r.ci_hi:.2f}] t[{r.t_lo:.2f},{r.t_hi:.2f}]{bon} '
              f'{int(r.n_pos) if r.kind == "contrast" else ""}/{int(r.n)} T={int(r.n_targets) if not pd.isna(r.n_targets) else ""} '
              f'p={r.welch_p_sets:.2f}' if r.kind == 'contrast' else
              f'{r.kind:8s} {r.id:42s} {r["mean"]:7.2f} [{r.ci_lo:.2f},{r.ci_hi:.2f}] n={int(r.n)} T={int(r.n_targets)}')
    print(f'\n{out}: {len(df)} rows')


if __name__ == '__main__':
    main()
