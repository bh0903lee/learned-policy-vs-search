#!/usr/bin/env python
"""Screen-then-verify with the budget-scaled tight DAgger (Stage 5x svb) against W-greedy at the SAME number of measured
candidates per step: sv(k) - W-greedy(K = k), k in {1, 2, 4}, both charged 1 + kT oracle calls per target (the record
call of sv is the measurement of the applied candidate; W-greedy is charged 1 + KT under the same accounting).

The stored svb contrasts pair sv(k) with W-greedy(K = k - 1) (equal calls under the 1 + (K+1)T accounting); for k = 2 that
reference measures one candidate per step. This script gives the symmetric pairing used in the manuscript.

Reads (connected evaluation targets only, g0_connected == 1; seeds 0-19):
  results/mlj_s5x_r_mlj_s5x_svb_dagger_tight_{D4,U4}_k{1,2,4}_seed{s}_targets.csv
  results/mlj_s4_r_mlj_s4_cost_batch_seed{s}_targets.csv     (arms wgreedy1..8, dagger_tight)
  results/mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed{s}_targets.csv is NOT needed (sv k=1 is reported as a level).
Statistics: mlj_stage4.analysis.effect (seed-paired bootstrap 10,000, default_rng(20261119); paired-t 95%), unchanged.
Self-checks: the W-greedy levels equal the Stage 5 sat ladder levels; the sv levels equal the svb analysis levels.
Writes results/mlj_s5x_r_mlj_s5x_svb_sym.csv (kind level|contrast).  Run from direction5:
  python paper_autofill/derive_svb_sym.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage4 import analysis as AN4

R = Path('results')
SEEDS = range(20)


def rate(df):
    return AN4.seed_stats(df, connected_only=True)


def calls(df):
    df = df[df['g0_connected'].astype(float) == 1]
    return float(df['oracle_total'].astype(float).mean())


def main():
    lv, cl = {}, {}
    for s in SEEDS:
        for sc in ('D4', 'U4'):
            for k in (1, 2, 4):
                d = pd.read_csv(R / f'mlj_s5x_r_mlj_s5x_svb_dagger_tight_{sc}_k{k}_seed{s}_targets.csv', low_memory=False)
                lv.setdefault(f'sv_{sc}_k{k}', {})[s] = rate(d); cl.setdefault(f'sv_{sc}_k{k}', []).append(calls(d))
        b = pd.read_csv(R / f'mlj_s4_r_mlj_s4_cost_batch_seed{s}_targets.csv', low_memory=False)
        for arm, g in b.groupby('arm'):
            if arm.startswith('wgreedy'):
                lv.setdefault(arm, {})[s] = rate(g); cl.setdefault(arm, []).append(calls(g))
    # self-checks against the stored analyses
    sat = pd.read_csv(R / 'mlj_s5_r_mlj_s5_sat_analysis_levels.csv').set_index('arm')['mean']
    for K in (1, 2, 3, 4, 6, 8):
        mine = float(np.mean(list(lv[f'wgreedy{K}'].values())))
        if abs(mine - float(sat[f'wgreedy_K{K}'])) > 1e-9:
            raise SystemExit(f'W-greedy K{K}: {mine} != sat ladder {sat[f"wgreedy_K{K}"]}')
    svl = pd.read_csv(R / 'mlj_s5x_r_mlj_s5x_svb_analysis_levels.csv').set_index('arm')['mean']
    for sc in ('D4', 'U4'):
        for k in (1, 2, 4):
            mine = float(np.mean(list(lv[f'sv_{sc}_k{k}'].values())))
            if abs(mine - float(svl[f'sv_dagger_tight_{sc}_k{k}'])) > 1e-9:
                raise SystemExit(f'sv {sc} k{k}: {mine} != svb levels')
    rows = []
    for arm, v in lv.items():
        e = AN4.effect(np.array([v[s] for s in SEEDS]), None, kind='level', id=arm)
        k = int(arm[-1]) if arm.startswith('sv_') else int(arm.replace('wgreedy', ''))
        e.update(calls_mean=float(np.mean(cl[arm])), calls_1pkT=1 + k * 60)
        rows.append(e)
    pairs = [(f'sv_{sc}_k{k}', f'wgreedy{k}') for sc in ('D4', 'U4') for k in (1, 2, 4)]
    pairs += [(f'sv_{sc}_k{k}', 'wgreedy6') for sc in ('D4', 'U4') for k in (2, 4)]
    pairs += [(f'sv_{sc}_k{k}', 'wgreedy8') for sc in ('D4', 'U4') for k in (4,)]
    for a, b in pairs:
        v = np.array([lv[a][s] - lv[b][s] for s in SEEDS])
        rows.append(AN4.effect(v, None, kind='contrast', id=f'{a}_minus_{b}'))
    out = R / 'mlj_s5x_r_mlj_s5x_svb_sym.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'{out}: {len(rows)} rows')


if __name__ == '__main__':
    main()
