#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, '.')
R = Path('results')
TIE = 1e-9
OUT = R / 'mlj_s7_r_mlj_s7_exactsigns_s5.csv'


def counts(v):
    v = np.asarray(v, float)
    return int((v > TIE).sum()), int((np.abs(v) <= TIE).sum()), int((v < -TIE).sum())


def check(new, old, on, cols, tag):
    m = old.merge(new, on=on, suffixes=('_old', ''))
    assert len(m) == len(old) == len(new), (tag, len(m), len(old), len(new))
    for c in cols:
        if c + '_old' in m and c in m:
            a, b = m[c + '_old'].to_numpy(float), m[c].to_numpy(float)
            assert np.allclose(a, b, atol=1e-9, rtol=0, equal_nan=True), (tag, c, np.nanmax(np.abs(a - b)))
    return m


STD = ('mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi', 'bonf_lo', 'bonf_hi')


def rows_of(m, group, src, rid, field='np', npos='n_pos', n='n'):
    return [{'group': group, 'rid': rid(r), 'field': field, 'source': src, 'n': int(r[n]), 'n_pos': int(r[npos]),
             'n_tie': int(r['n_tie']), 'n_neg': int(r['n_neg']), 'stored_n_pos': int(r[npos + '_old'])}
            for _, r in m.iterrows()]


def p_s5(exp, fn_name, group, stem):
    from mlj_stage5 import common as C5
    C5.init('dense', 'one')
    import exact_signs
    from mlj_stage5 import analysis as AN5
    reg = json.loads((R / f'mlj_s5_r_mlj_s5_{exp}_registry.json').read_text())
    tables, _ = getattr(AN5, fn_name)(reg, '.')
    src = f'mlj_s5_r_mlj_s5_{stem}.csv'
    m = check(tables['contrasts'], pd.read_csv(R / src), ['id'], STD, group)
    return rows_of(m, group, src, lambda r: r['id'])


def p_sat():
    return p_s5('sat', 'an_sat', 'sat', 'sat_analysis_contrasts')


def p_c61():
    from mlj_stage5 import common as C5
    C5.init('dense', 'one')
    import exact_signs
    from mlj_stage5x import analysis as AX
    reg = json.loads((R / 'mlj_s5x_r_mlj_s5x_cost61_registry.json').read_text())
    tables, _ = AX.an_cost61(reg, '.')
    src = 'mlj_s5x_r_mlj_s5x_cost61_analysis_contrasts.csv'
    m = check(tables['contrasts'], pd.read_csv(R / src), ['id'], STD, 'c61')
    return rows_of(m, 'c61', src, lambda r: r['id'])


def _p_s6(exp):
    from mlj_stage5 import common as C5
    C5.init('dense', 'one')
    import exact_signs
    from mlj_stage6 import analysis as A6
    reg = json.loads((R / f'mlj_s6_r_mlj_s6_{exp}_registry.json').read_text())
    tables = {'A': A6.an_A, 'C': A6.an_C}[exp](reg, '.', A6.equivalence(exp, '.'))
    src = f'mlj_s6_r_mlj_s6_{exp}_analysis_contrasts.csv'
    m = check(tables['contrasts'], pd.read_csv(R / src), ['id'], STD, 's6' + exp)
    return rows_of(m, 's6' + exp.lower(), src, lambda r: r['id'])


def p_s6a():
    return _p_s6('A')


def p_s6c():
    return _p_s6('C')


def p_r10():
    from mlj_stage4 import common as C4
    C4.init('dense', 'one')
    import exact_signs
    from mlj_stage4 import reanalysis as RA
    st = RA.Store('results', 'results/g0bank_r_mlj', list(range(20)))
    out, _ = RA.r10(st)
    src = 'mlj_s4_r_mlj_s4_rean_r10_contrasts.csv'
    m = check(pd.DataFrame(out['r10_contrasts']), pd.read_csv(R / src), ['contrast', 'population'],
              ('mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi'), 'r10')
    return rows_of(m, 'r10', src, lambda r: f"{r['contrast']}/{r['population']}")


def p_realb():
    from mlj_stage5 import common as C5
    C5.init('dense', 'one')
    import exact_signs
    from mlj_stage5 import analysis as AN5
    seen = []
    orig = AN5.sign_flip_p

    def spy(x):
        seen.append(np.asarray(x, float).copy())
        return orig(x)
    AN5.sign_flip_p = spy
    reg = json.loads((R / 'mlj_s5_r_mlj_s5_realb_registry.json').read_text())
    tables, _ = AN5.an_realb(reg, '.')
    AN5.sign_flip_p = orig
    new = tables['pooled'].copy()
    assert len(seen) == len(new), (len(seen), len(new))
    for i, means in enumerate(seen):
        assert abs(means.mean() - new.loc[i, 'mean_of_network_means']) < 1e-12 and len(means) == new.loc[i, 'n_networks']
    c = [counts(x) for x in seen]
    new['n_positive'] = [a for a, _, _ in c]; new['n_tie'] = [b for _, b, _ in c]; new['n_neg'] = [d for _, _, d in c]
    src = 'mlj_s5_r_mlj_s5_realb_analysis_pooled.csv'
    m = check(new, pd.read_csv(R / src), ['learner', 'reference', 'start'],
              ('n_networks', 'mean_of_network_means', 'two_level_ci_lo', 'two_level_ci_hi', 'sign_flip_p'), 'realb')
    return rows_of(m, 'realb', src, lambda r: f"{r['learner']}/{r['reference']}/{r['start']}",
                   npos='n_positive', n='n_networks')


def p_c1():
    from mlj_stage2 import analysis as AS2
    from mlj_stage2 import common as C2
    C2.init_dense()
    orig = AS2.effect

    def effect(per_seed, *a, **k):
        out = orig(per_seed, *a, **k)
        out['n_pos'], out['n_tie'], out['n_neg'] = counts(per_seed)
        return out
    AS2.effect = effect
    reg_path = R / 'mlj_s2_r_mlj_s2_c1_registry.json'
    src = 'mlj_s2_r_mlj_s2_c1_analysis_contrasts.csv'
    old = pd.read_csv(R / src)
    K = int(json.loads((R / 'mlj_s2_r_mlj_s2_c1_analysis_manifest.json').read_text()).get('config', {}).get('K', 6)) \
        if (R / 'mlj_s2_r_mlj_s2_c1_analysis_manifest.json').exists() else 6
    _, mats, _, _ = AS2.load_registry(reg_path, AS2.c1_spec(K))
    con, _, _ = AS2.analyze_c1(mats)
    m = check(con, old, ['id'], ('estimate', 'boot95_low', 'boot95_high', 't95_low', 't95_high', 'boot_bonf_low',
                                 'boot_bonf_high', 't_bonf_low', 't_bonf_high'), 'c1')
    return rows_of(m, 'c1', src, lambda r: r['id'], n='n_seeds')


def p_sv():
    import derive_sv as DS
    lv = {}
    for s in range(20):
        for k in (1, 2):
            r, _, _ = DS.seed_rate(pd.read_csv(R / f'mlj_s4_r_mlj_s4_cost_sv_k{k}_seed{s}_targets.csv', low_memory=False))
            lv.setdefault(f'sv_k{k}', {})[s] = r
        b = pd.read_csv(R / f'mlj_s4_r_mlj_s4_cost_batch_seed{s}_targets.csv', low_memory=False)
        for arm, g in b.groupby('arm'):
            lv.setdefault(arm, {})[s] = DS.seed_rate(g)[0]
    rows = []
    for a, b in (('sv_k2', 'wgreedy6'), ('sv_k2', 'wgreedy1'), ('sv_k2', 'wgreedy2'), ('sv_k1', 'dagger_tight'),
                 ('sv_k2', 'dagger_tight'), ('sv_k1', 'wgreedy1')):
        ss = sorted(set(lv[a]) & set(lv[b]))
        v = [lv[a][s] - lv[b][s] for s in ss]
        e = DS.boot(v)
        e['n_pos'], e['n_tie'], e['n_neg'] = counts(v)
        rows.append(dict(kind='contrast', id=f'{a}_minus_{b}', **e))
    src = 'mlj_s5_r_mlj_s5_sv_contrasts.csv'
    old = pd.read_csv(R / src)
    m = check(pd.DataFrame(rows), old[old.kind == 'contrast'], ['kind', 'id'], ('mean', 'ci_lo', 'ci_hi'), 'sv')
    return rows_of(m, 'sv', src, lambda r: f"contrast/{r['id']}")


def p_tr():
    import derive_tretrain as DT
    A = DT.A
    orig = A.infer

    def infer(d, idx, level=0.95):
        out = orig(d, idx, level)
        out['n_pos'], out['n_tie'], out['n_neg'] = counts(d)
        return out
    A.infer = infer
    reg = json.loads(Path(DT.C.registry_path(DT.C.main_spec(), False)).read_text())
    rates, prefixes, seeds = DT.load(reg)
    _, con, _ = A.analyse(rates['p'], prefixes, seeds)
    fam = {'(a) L(T)-L(60)': 'a', '(b) W-greedy-L(T)': 'b', '(c) L(T)-random': 'c', '(ref) W-greedy-random': 'ref'}
    new = []
    for _, r in con.iterrows():
        k = fam[r['family']]
        cell = r['B'] if k == 'b' else r['A']
        new.append(dict(kind=k, id=DT.rid(cell, r['prefix']), mean=r['diff'], ci_lo=r['boot_lo'], ci_hi=r['boot_hi'],
                        t_lo=r['t_lo'], t_hi=r['t_hi'], bonf_lo=r.get('bonf_boot_lo'), bonf_hi=r.get('bonf_boot_hi'),
                        n_pos=r['n_pos'], n_tie=r['n_tie'], n_neg=r['n_neg'], n=r['n_seeds']))
    src = 'mlj_s5_r_mlj_s5_tretrain_protocolrule.csv'
    old = pd.read_csv(R / src)
    m = check(pd.DataFrame(new), old[old.kind.isin(list(fam.values()))], ['kind', 'id'], STD, 'tr')
    return rows_of(m, 'tr', src, lambda r: f"{r['kind']}/{r['id']}")


PARTS = {'sat': p_sat, 'c61': p_c61, 's6a': p_s6a, 's6c': p_s6c, 'r10': p_r10, 'realb': p_realb, 'c1': p_c1,
         'sv': p_sv, 'tr': p_tr}


def _run(name):
    rows = PARTS[name]()
    print(f'[{name}] {len(rows)} rows reproduced', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', default=list(PARTS), choices=list(PARTS))
    a = ap.parse_args()
    ctx = mp.get_context('spawn')
    rows = []
    with ctx.Pool(min(len(a.parts), 4), maxtasksperchild=1) as pool:
        for r in pool.map(_run, a.parts, chunksize=1):
            rows += r
    df = pd.DataFrame(rows)
    if set(a.parts) != set(PARTS) and OUT.exists():
        old = pd.read_csv(OUT)
        df = pd.concat([old[~old.group.isin({PARTS_GROUP[p] for p in a.parts})], df], ignore_index=True)
    df.to_csv(OUT, index=False)
    print(df[df.n_pos != df.stored_n_pos].to_string())
    print(f'{OUT}: {len(df)} rows, {int((df.n_tie > 0).sum())} with ties, {int((df.n_pos != df.stored_n_pos).sum())} changed')


PARTS_GROUP = {p: p for p in PARTS}

if __name__ == '__main__':
    main()
