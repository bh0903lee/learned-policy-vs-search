#!/usr/bin/env python
"""Paired contrasts of Stage 4 screen-then-verify (tight DAgger at the common budget, verify top k) against W-greedy.

Reads per-seed results (connected evaluation targets only, g0_connected == 1):
  results/mlj_s4_r_mlj_s4_cost_sv_k{1,2}_seed{s}_targets.csv
  results/mlj_s4_r_mlj_s4_cost_batch_seed{s}_targets.csv   (arms wgreedy1..8, dagger_tight)
Writes results/mlj_s5_r_mlj_s5_sv_contrasts.csv: kind=level (arm) and kind=contrast (a_minus_b), seed-paired,
bootstrap 10,000 resamples with default_rng(20261119) as in Stage 4. Call counts per target are taken from the files
(oracle_total). Run from direction5:  python paper_autofill/derive_sv.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ['u1.0', 'u0.8', 'u0.6', 'u0.5', 'u0.45', 'u0.4', 'u0.35', 'u0.3', 'u0.25', 'u0.2', 'u0.15', 'u0.1']
HIT = ['hit_' + b for b in BANDS]
R = Path('results')


def seed_rate(df):
    df = df[df['g0_connected'].astype(float) == 1]
    return 100 * (df[HIT].to_numpy() >= 0).mean(axis=0).mean(), df['oracle_total'].astype(float).mean(), len(df)


def boot(v):
    v = np.asarray(v, float)
    idx = np.random.default_rng(20261119).integers(0, len(v), (10000, len(v)))
    m = v[idx].mean(1)
    return dict(mean=v.mean(), ci_lo=np.quantile(m, .025), ci_hi=np.quantile(m, .975), n=len(v), n_pos=int((v > 0).sum()))


def main():
    lv, calls, ntar = {}, {}, {}
    for s in range(20):
        for k in (1, 2):
            f = R / f'mlj_s4_r_mlj_s4_cost_sv_k{k}_seed{s}_targets.csv'
            r, c, n = seed_rate(pd.read_csv(f, low_memory=False))
            lv.setdefault(f'sv_k{k}', {})[s] = r; calls.setdefault(f'sv_k{k}', []).append(c); ntar.setdefault(f'sv_k{k}', []).append(n)
        b = pd.read_csv(R / f'mlj_s4_r_mlj_s4_cost_batch_seed{s}_targets.csv', low_memory=False)
        for arm, g in b.groupby('arm'):
            r, c, n = seed_rate(g)
            lv.setdefault(arm, {})[s] = r; calls.setdefault(arm, []).append(c); ntar.setdefault(arm, []).append(n)
    rows = []
    for arm, v in lv.items():
        rows.append(dict(kind='level', id=arm, calls_mean=float(np.mean(calls[arm])), n_targets=int(sum(ntar[arm])),
                         **boot(list(v.values()))))
    for a, b in (('sv_k2', 'wgreedy6'), ('sv_k2', 'wgreedy1'), ('sv_k2', 'wgreedy2'), ('sv_k1', 'dagger_tight'),
                 ('sv_k2', 'dagger_tight'), ('sv_k1', 'wgreedy1')):
        ss = sorted(set(lv[a]) & set(lv[b]))
        rows.append(dict(kind='contrast', id=f'{a}_minus_{b}', **boot([lv[a][s] - lv[b][s] for s in ss])))
    out = R / 'mlj_s5_r_mlj_s5_sv_contrasts.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'{out}: {len(rows)} rows')


if __name__ == '__main__':
    main()
