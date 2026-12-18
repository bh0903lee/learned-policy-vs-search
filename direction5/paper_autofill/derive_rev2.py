#!/usr/bin/env python
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage4 import analysis as AN4
import exact_signs
from mlj_stage4 import families as FAM
from mlj_stage5 import analysis as AN5
from mlj_stage5x import registry as REG

R = Path('results')
ORIG = list(range(20)); FRESH = list(REG.FRESH_SEEDS)
S1, S3, S4, S5, S5X, S6 = ('mlj_s1_r_mlj_s1_', 'mlj_s3_r_mlj_s3_', 'mlj_s4_r_mlj_s4_', 'mlj_s5_r_mlj_s5_',
                          'mlj_s5x_r_mlj_s5x_', 'mlj_s6_r_mlj_s6_')
FLOOR = 5.0
inputs = {}
rows = []


def sha(p):
    inputs[str(p)] = hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(prefix):
    f = R / (prefix + '_targets.csv'); sha(f)
    return pd.read_csv(f, low_memory=False)


def eff(exp, kind, id_, v, m=None, **kw):
    rows.append(AN4.effect(np.asarray(v, float), m, exp=exp, kind=kind, id=id_, **kw))


def e1():
    seeds = list(range(60000, 60020))
    arms = {'D4': S5 + 'famb_{st}_dagger_tight_D4_seed{s}', 'sv_k1': S5X + 'famsv_{st}_k1_seed{s}',
            'sv_k2': S5X + 'famsv_{st}_k2_seed{s}', 'sv_k4': S5X + 'famsv_{st}_k4_seed{s}',
            'K6': S4 + 'fam_{st}_one_wgreedy_seed{s}', 'K12': S5X + 'famwg_{st}_K12_seed{s}',
            'K16': S5X + 'famwg_{st}_K16_seed{s}'}
    stored = pd.read_csv(R / (S5 + 'famb_analysis_cells.csv')); sha(R / (S5 + 'famb_analysis_cells.csv'))
    pairs = [('sv_k2', 'K6'), ('sv_k4', 'K6'), ('sv_k2', 'K12'), ('sv_k4', 'K12'), ('sv_k4', 'K16'), ('D4', 'K6'),
             ('sv_k2', 'D4'), ('sv_k4', 'D4'), ('K12', 'K6')]
    cells = []; per_seed = {p: {} for p in pairs}
    for st in ('own', 'deg'):
        data = {a: {s: read(p.format(st=st, s=s)) for s in seeds if (R / (p.format(st=st, s=s) + '_targets.csv')).exists()}
                for a, p in arms.items()}
        for fam in FAM.FAMILIES:
            L = {a: {s: AN4.seed_stats(AN4.fam_cell(d, fam)) for s, d in data[a].items()} for a in arms}
            ss = sorted(set.intersection(*[set(L[a]) for a in arms]))
            for s in ss:
                if abs(L['sv_k1'][s] - L['D4'][s]) > 1e-9:
                    raise SystemExit(f'self-check failed: famb {st} {fam} seed {s} k1 != D4')
            fl = int(np.mean([L['K6'][s] for s in ss]) < FLOOR)
            c1p = np.mean([L['K6'][s] - L['D4'][s] for s in ss])
            ref = stored[(stored.start == st) & (stored.family == fam)]
            if len(ref) and abs(float(ref.C1p_mean.iloc[0]) - c1p) > 1e-9:
                raise SystemExit(f'self-check failed: famb C1p {st} {fam}: {c1p} vs stored {float(ref.C1p_mean.iloc[0])}')
            cell = {'start': st, 'family': fam, 'n_seeds': len(ss), 'floor': fl,
                    **{f'level_{a}': float(np.mean([L[a][s] for s in ss])) for a in arms}}
            for a, b in pairs:
                v = [L[a][s] - L[b][s] for s in ss]
                e = AN4.effect(np.asarray(v), 14)
                cell.update({f'{a}-{b}': e['mean'], f'{a}-{b}_bonf_lo': e['bonf_lo'], f'{a}-{b}_bonf_hi': e['bonf_hi'],
                             f'{a}-{b}_ci_lo': e['ci_lo'], f'{a}-{b}_ci_hi': e['ci_hi']})
                eff('E1', 'cell_contrast', f'{st}/{fam}/{a}-{b}', v, 14, start=st, family=fam, floor=fl)
                for s in ss:
                    per_seed[(a, b)].setdefault((st, fam), {})[s] = L[a][s] - L[b][s]
            cells.append(cell)
    cdf = pd.DataFrame(cells)
    for a, b in pairs:
        key = f'{a}-{b}'
        groups = [(lab + sfx, sub[sub.start.isin(sts)]) for sfx, sts in (('', ('own', 'deg')), ('/own', ('own',)),
                                                                        ('/deg', ('deg',)))
                  for lab, sub in (('all', cdf), ('nonfloor', cdf[cdf.floor == 0]))]
        for lab, sub in groups:
            n_up = int((sub[f'{key}_bonf_lo'] > 0).sum()); n_dn = int((sub[f'{key}_bonf_hi'] < 0).sum())
            rows.append({'exp': 'E1', 'kind': 'cell_counts', 'id': f'{key}/{lab}', 'n_cells': len(sub),
                         'n_above': n_up, 'n_zero': len(sub) - n_up - n_dn, 'n_below': n_dn})
            cs = [(r.start, r.family) for r in sub.itertuples()]
            common = sorted(set.intersection(*[set(per_seed[(a, b)][c]) for c in cs])) if cs else []
            v = [np.mean([per_seed[(a, b)][c][s] for c in cs]) for s in common]
            eff('E1', 'family_mean', f'{key}/{lab}', v, None, n_cells=len(cs))
    return cdf


GRID = {'N200_k4': 20, 'N200_k8': 20, 'N200_k10': 20, 'N400_k6': 20, 'N800_k6': 10}


def e2():
    out = []
    arms = {'D4': S5 + 'gridb_{c}_dagger_tight_D4_seed{s}', 'sv_k1': S5X + 'gridsv_{c}_k1_seed{s}',
            'sv_k2': S5X + 'gridsv_{c}_k2_seed{s}', 'sv_k4': S5X + 'gridsv_{c}_k4_seed{s}',
            'K6': S3 + 'a7_{c}_wgreedy_seed{s}', 'K12': S5X + 'gridwg_{c}_K12_seed{s}',
            'K16': S5X + 'gridwg_{c}_K16_seed{s}', 'K32': S5 + 'gridb_{c}_wgreedy_K32_seed{s}'}
    pairs = [('sv_k2', 'K6'), ('sv_k4', 'K6'), ('sv_k2', 'K12'), ('sv_k4', 'K12'), ('sv_k4', 'K16'), ('sv_k4', 'K32'),
             ('D4', 'K6'), ('sv_k2', 'D4'), ('sv_k4', 'D4')]
    for c, ns in GRID.items():
        seeds = list(range(50000, 50000 + ns))
        L = {}
        for a, p in arms.items():
            L[a] = {}
            for s in seeds:
                pre = p.format(c=c, s=s)
                if (R / (pre + '_targets.csv')).exists():
                    L[a][s] = AN4.seed_stats(read(pre).assign(g0_connected=1))
        ss = sorted(set.intersection(*[set(L[a]) for a in arms]))
        for s in ss:
            if abs(L['sv_k1'][s] - L['D4'][s]) > 1e-9:
                raise SystemExit(f'self-check failed: gridb {c} seed {s} k1 != D4')
        cell = {'cell': c, 'n_seeds': len(ss), 'seeds': ' '.join(map(str, ss)),
                **{f'level_{a}': float(np.mean([L[a][s] for s in ss])) for a in arms}}
        for a, b in pairs:
            v = [L[a][s] - L[b][s] for s in ss]
            e = AN4.effect(np.asarray(v), 5)
            cell.update({f'{a}-{b}': e['mean'], f'{a}-{b}_bonf_lo': e['bonf_lo'], f'{a}-{b}_bonf_hi': e['bonf_hi'],
                         f'{a}-{b}_ci_lo': e['ci_lo'], f'{a}-{b}_ci_hi': e['ci_hi']})
            eff('E2', 'cell_contrast', f'{c}/{a}-{b}', v, 5, cell=c, n_seeds=len(ss))
        out.append(cell)
    return pd.DataFrame(out)


def e3(conn):
    def lev(pat):
        return {s: AN4.seed_stats(read(pat.format(s=s)).pipe(
            lambda d: d if 'g0_connected' in d else d.assign(g0_connected=d.target_id.isin(conn[s]).astype(int))))
            for s in ORIG}
    L = {'sv_k2': lev(S5X + 'svuni_dagger_tight_D4_k2_seed{s}'), 'sv_k4': lev(S5X + 'svuni_dagger_tight_D4_k4_seed{s}'),
         'K2': lev(S5X + 'wguni_K2_seed{s}'), 'K4': lev(S5X + 'wguni_K4_seed{s}'),
         'K6': lev(S6 + 'C_uniform_wgreedy_K6_seed{s}'), 'D4': lev(S6 + 'C_uniform_dagger_tight_D4_seed{s}')}
    for a in L:
        eff('E3', 'level', f'uniform/{a}', [L[a][s] for s in ORIG])
    for a, b in (('sv_k2', 'K2'), ('sv_k4', 'K4'), ('K2', 'D4'), ('K4', 'K2')):
        eff('E3', 'contrast', f'uniform/{a}-{b}', [L[a][s] - L[b][s] for s in ORIG])


def e4():
    for nm in ('dagger_tight_1x', 'dagger_tight_D4'):
        per = []
        for s in ORIG:
            f = R / f'{S5X}recall_{nm}_seed{s}_steps.csv'; sha(f)
            d = pd.read_csv(f).dropna(subset=['W_best']); d = d[d.connected == 1]
            per.append({c: d[c].mean() for c in d.columns if c.startswith(('hit_', 'reg_'))} | {'seed': s})
        P = pd.DataFrame(per)
        for k in (1, 2, 4, 6):
            for src in ('pol', 'seq', 'rand'):
                eff('E4', 'level', f'{nm}/hit_{src}_k{k}', 100 * P[f'hit_{src}_k{k}'])
                eff('E4', 'level', f'{nm}/reg_{src}_k{k}', P[f'reg_{src}_k{k}'])
            eff('E4', 'contrast', f'{nm}/hit_pol-seq_k{k}', 100 * (P[f'hit_pol_k{k}'] - P[f'hit_seq_k{k}']))


def e5(conn):
    OP = {'local_k2': S5X + 'svlocal_k2_seed{s}', 'local_k4': S5X + 'svlocal_k4_seed{s}',
          'learned_k2': S5X + 'svb_dagger_tight_D4_k2_seed{s}', 'learned_k4': S5X + 'svb_dagger_tight_D4_k4_seed{s}',
          'signed_k2': S5X + 'svheur_signed_k2_seed{s}', 'signed_k4': S5X + 'svheur_signed_k4_seed{s}',
          'wgreedy_K6': S1 + 'matched_greedy_W_k6_seed{s}', 'wgreedy_K12': S1 + 's5srch_greedy_W_k12_seed{s}',
          'wgreedy_K16': S1 + 's5srch_greedy_W_k16_seed{s}'}
    FP = {**OP, 'learned_k2': S5X + 'svfresh_dagger_tight_D4_k2_seed{s}', 'learned_k4': S5X + 'svfresh_dagger_tight_D4_k4_seed{s}',
          'wgreedy_K6': S5X + 'fresh_wgreedy_K6_seed{s}', 'wgreedy_K12': S5X + 'wgfresh_K12_seed{s}',
          'wgreedy_K16': S5X + 'wgfresh_K16_seed{s}'}

    def lev(pat, s, arm=None):
        d = read(pat.format(s=s))
        if arm is not None:
            d = d[d.arm == arm]
        if 'g0_connected' not in d:
            d = d.assign(g0_connected=d.target_id.isin(conn[s]).astype(int))
        return AN4.seed_stats(d)
    L = {a: {**{s: lev(OP[a], s) for s in ORIG}, **{s: lev(FP[a], s) for s in FRESH}} for a in OP}
    for K in (2, 4):
        L[f'wgreedy_K{K}'] = {s: lev(S4 + 'cost_batch_seed{s}', s, arm=f'wgreedy{K}') for s in ORIG}
    for tag, seeds in (('pooled40', ORIG + FRESH), ('orig20', ORIG)):
        for a in ('local_k2', 'local_k4'):
            eff('E5', 'level', f'{tag}/{a}', [L[a][s] for s in seeds])
        for k in (2, 4):
            for b in (f'learned_k{k}', f'signed_k{k}', 'wgreedy_K6', 'wgreedy_K12', 'wgreedy_K16'):
                eff('E5', 'contrast', f'{tag}/local_k{k}-{b}', [L[f'local_k{k}'][s] - L[b][s] for s in seeds])
    for k in (2, 4):
        eff('E5', 'contrast', f'orig20/local_k{k}-wgreedy_K{k}', [L[f'local_k{k}'][s] - L[f'wgreedy_K{k}'][s] for s in ORIG])


def e6():
    f = R / 'mlj_s7_r_mlj_s7_rev2_timing.csv'
    if not f.exists():
        return None
    sha(f); d = pd.read_csv(f)
    t = d.groupby('arm').agg(wall_s=('wall_s', 'mean'), cpu_s=('cpu_s', 'mean'), oracle_calls=('oracle_calls', 'mean'),
                             n=('wall_s', 'size')).reset_index()
    t['cpu_per_call_s'] = t.cpu_s / t.oracle_calls
    for r in t.itertuples():
        rows.append({'exp': 'E6', 'kind': 'timing', 'id': r.arm, 'mean': r.cpu_s, 'wall_s': r.wall_s,
                     'oracle_calls': r.oracle_calls, 'n': r.n, 'cpu_per_call_s': r.cpu_per_call_s})
    return t


def main():
    conn = AN5.connected('.')
    fam = e1(); grid = e2(); e3(conn); e4(); e5(conn); tim = e6()
    df = pd.DataFrame(rows)
    out = R / 'mlj_s7_r_mlj_s7_rev2.csv'; df.to_csv(out, index=False)
    fam.to_csv(R / 'mlj_s7_r_mlj_s7_rev2_famcells.csv', index=False)
    grid.to_csv(R / 'mlj_s7_r_mlj_s7_rev2_gridcells.csv', index=False)
    Path(str(out).replace('.csv', '_provenance.json')).write_text(json.dumps(
        {'script': 'paper_autofill/derive_rev2.py', 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'self_checks': ['famb k1 == stored famb D4 (every cell, seed)', 'family K6 - D4 == stored famb C1p cell means',
                         'gridb k1 == stored gridb D4 (every cell, seed)'],
         'n_inputs': len(inputs), 'inputs_sha256': inputs}, indent=1))
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 400)
    f2 = lambda x: f'{x:.2f}'
    print('== E1 family cells (levels, contrasts, Bonferroni m = 14)')
    cols = ['start', 'family', 'floor', 'level_K6', 'level_D4', 'level_sv_k2', 'level_sv_k4', 'level_K12', 'level_K16',
            'sv_k2-K6', 'sv_k2-K6_bonf_lo', 'sv_k2-K6_bonf_hi', 'sv_k4-K12', 'sv_k4-K12_bonf_lo', 'sv_k4-K12_bonf_hi']
    print(fam[cols].to_string(index=False, float_format=f2))
    print(df[df.kind.isin(['cell_counts'])][['exp', 'id', 'n_cells', 'n_above', 'n_zero', 'n_below']].to_string(index=False))
    sel = df[df.kind.isin(['family_mean', 'level', 'contrast'])]
    print(sel[['exp', 'kind', 'id', 'mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi', 'n', 'n_pos']].to_string(index=False, float_format=f2))
    print('== E2 grid cells (Bonferroni m = 5)')
    cols = ['cell', 'n_seeds', 'level_K6', 'level_D4', 'level_sv_k2', 'level_sv_k4', 'level_K12', 'level_K16', 'level_K32',
            'sv_k2-K6', 'sv_k2-K6_bonf_lo', 'sv_k2-K6_bonf_hi', 'sv_k2-K12', 'sv_k2-K12_bonf_lo', 'sv_k2-K12_bonf_hi',
            'sv_k4-K16', 'sv_k4-K16_bonf_lo', 'sv_k4-K16_bonf_hi', 'D4-K6']
    print(grid[cols].to_string(index=False, float_format=f2))
    if tim is not None:
        print('== E6 timing'); print(tim.to_string(index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
