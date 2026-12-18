#!/usr/bin/env python
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from mlj import protocol as P
from mlj_tretrain import analysis as A, cells as C

R = Path('results')
OUT = R / 'mlj_s5_r_mlj_s5_tretrain_protocolrule.csv'
BOBJ = [P.get_band(b) for b in A.BANDS]


def bundle_rates(prefix, kept, prefixes):
    t = A.read_traj(prefix)
    t = t[t.target_id.isin(kept)]
    if sorted(set(t.target_id)) != sorted(kept):
        raise SystemExit(f'{prefix}: trajectory lacks kept targets')
    Rm = t[[f'r_{k}' for k in P.KEYS]].to_numpy(np.float32)
    W = t['W'].to_numpy(float)
    steps = t.step.to_numpy(); tids = t.target_id.to_numpy()
    sat = {'p': np.array([[P.TB.sat_band(Rm[i], BOBJ[j]) for j in range(12)] for i in range(len(Rm))]),
           'w': np.array([[W[i] <= float(b[1:]) for b in A.BANDS] for i in range(len(Rm))])}
    out = {}
    for rule, S in sat.items():
        for Tp in prefixes:
            m = steps <= Tp
            h = pd.DataFrame(S[m]).groupby(tids[m]).any()
            if len(h) != len(kept):
                raise SystemExit('population size mismatch')
            out.setdefault(rule, {})[Tp] = 100.0 * h.to_numpy().mean(0)
    return out


def load(reg):
    prefixes = tuple(reg['prefixes']); pop = reg['population']
    seeds = sorted({e['seed'] for e in reg['entries']})
    rates = {'p': {}, 'w': {}}
    for e in reg['entries']:
        kept = pop[str(e['seed'])] if str(e['seed']) in pop else pop[e['seed']]
        br = bundle_rates(e['prefix'], kept, prefixes)
        for rule in br:
            for Tp in prefixes:
                rates[rule].setdefault(e['cell'], {}).setdefault(Tp, {})[e['seed']] = br[rule][Tp]
    return {rule: {c: {Tp: np.vstack([v[Tp][s] for s in seeds]) for Tp in v} for c, v in rr.items()}
            for rule, rr in rates.items()}, prefixes, seeds


def selfcheck(arms, con):
    oa = pd.read_csv(R / 'mlj_tr_r_mlj_tr_analysis_arms.csv'); oc = pd.read_csv(R / 'mlj_tr_r_mlj_tr_analysis_contrasts.csv')
    ma = oa.merge(arms, on=['cell', 'prefix'], suffixes=('_o', '_n'))
    mc = oc.merge(con, on=['family', 'prefix', 'A', 'B'], suffixes=('_o', '_n'))
    if len(ma) != len(oa) or len(mc) != len(oc):
        raise SystemExit('self-check: row sets differ')
    for df, cols in ((ma, ('mean12', 'boot_lo', 'boot_hi')), (mc, ('diff', 'boot_lo', 'boot_hi', 't_lo', 't_hi'))):
        for c in cols:
            if np.nanmax(np.abs(df[c + '_o'] - df[c + '_n'])) > 1e-9:
                raise SystemExit(f'self-check failed on {c}')
    print(f'self-check (W <= u rule) reproduces the stored analysis: {len(ma)} arm rows, {len(mc)} contrasts')


def rid(cell, Tp):
    return f"{cell.replace('@', '_')}_r{Tp}"


def main():
    spec = C.main_spec()
    reg = json.loads(Path(C.registry_path(spec, False)).read_text())
    rates, prefixes, seeds = load(reg)
    arms_w, con_w, _ = A.analyse(rates['w'], prefixes, seeds)
    selfcheck(arms_w, con_w)
    arms, con, _ = A.analyse(rates['p'], prefixes, seeds)
    rows = []
    for _, r in arms.iterrows():
        rows.append(dict(kind='level', id=rid(r['cell'], r['prefix']), mean=r['mean12'], ci_lo=r['boot_lo'],
                         ci_hi=r['boot_hi'], n=len(seeds)))
    fam = {'(a) L(T)-L(60)': 'a', '(b) W-greedy-L(T)': 'b', '(c) L(T)-random': 'c', '(ref) W-greedy-random': 'ref'}
    for _, r in con.iterrows():
        k = fam[r['family']]
        cell = r['B'] if k == 'b' else r['A']
        rows.append(dict(kind=k, id=rid(cell, r['prefix']), mean=r['diff'], ci_lo=r['boot_lo'], ci_hi=r['boot_hi'],
                         t_lo=r['t_lo'], t_hi=r['t_hi'], bonf_lo=r.get('bonf_boot_lo'), bonf_hi=r.get('bonf_boot_hi'),
                         n_pos=r['n_pos'], n=r['n_seeds']))
    top = max(prefixes); best = (0.0, '')
    for k, colcell in (('a', 'A'), ('b', 'B')):
        sub = con[con.family.map(fam) == k]
        for cell, g in sub.groupby(colcell):
            if cell == 'bc_tight@T240':
                continue
            v = g.set_index('prefix')['diff']
            for Tp in prefixes:
                if Tp != top and abs(v[Tp] - v[top]) > best[0]:
                    best = (abs(v[Tp] - v[top]), f'{k}/{rid(cell, Tp)}')
    rows.append(dict(kind='derived', id='maxread', mean=best[0], n=len(seeds)))
    print('maxread from', best[1])
    pd.DataFrame(rows).to_csv(OUT, index=False)
    m = con_w.merge(con, on=['family', 'prefix', 'A', 'B'], suffixes=('_w', '_p'))
    for _, r in m.iterrows():
        for c in ('diff', 'boot_lo', 'boot_hi', 't_lo', 't_hi', 'bonf_boot_lo', 'bonf_boot_hi'):
            a, b = r[c + '_w'], r[c + '_p']
            if not (pd.isna(a) and pd.isna(b)) and f'{a:.1f}' != f'{b:.1f}':
                print(f"  1-dp change {r['family']} read {r['prefix']} {r['A']} - {r['B']} {c}: {a:.4f} -> {b:.4f}")
        if r['n_pos_w'] != r['n_pos_p']:
            print(f"  n_pos change {r['family']} read {r['prefix']} {r['A']} - {r['B']}: {r['n_pos_w']} -> {r['n_pos_p']}")
    ma = arms_w.merge(arms, on=['cell', 'prefix'], suffixes=('_w', '_p'))
    for _, r in ma.iterrows():
        for c in ('mean12', 'boot_lo', 'boot_hi'):
            if f"{r[c + '_w']:.1f}" != f"{r[c + '_p']:.1f}":
                print(f"  1-dp change level {r['cell']} read {r['prefix']} {c}: {r[c + '_w']:.4f} -> {r[c + '_p']:.4f}")
    print(f'{OUT}: {len(rows)} rows')


if __name__ == '__main__':
    main()
