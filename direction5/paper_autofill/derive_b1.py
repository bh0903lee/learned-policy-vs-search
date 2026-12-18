#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from mlj_stage5 import bud_steps as B

OUT = Path('results/mlj_s7_r_mlj_s7_b1.csv')
TIE = 1e-9
ARMS = ['beam', 'greedy', 'value_fiedler', 'random', 'value_none', 'dagger', 'bc', 'scst', 'reinforce', 'ppo']
LEARNERS = ['value_fiedler', 'value_none', 'dagger', 'bc', 'scst', 'reinforce']


def signs(v):
    v = np.asarray(v, float)
    return dict(n_pos=int((v > TIE).sum()), n_tie=int((np.abs(v) <= TIE).sum()), n_neg=int((v < -TIE).sum()))


def main():
    conn = {s: B.connected(s) for s in range(20)}
    val = {a: B.series(B.S1 + f'b1_{a}_seed{{s}}', conn) for a in ARMS}
    for a, v in val.items():
        if sorted(v) != list(range(20)):
            raise SystemExit(f'{a}: seeds {sorted(v)}')
    if any(abs(val['ppo'][s] - val['reinforce'][s]) > TIE for s in range(20)):
        raise SystemExit('ppo and reinforce differ')
    rows = []
    for a in ARMS:
        b = B.boot(list(val[a].values())); b.pop('n_pos')
        rows.append(dict(kind='level', id=a, **b))
    for a in ARMS:
        if a == 'random':
            continue
        d = [val[a][s] - val['random'][s] for s in range(20)]
        b = B.boot(d); b.pop('n_pos')
        rows.append(dict(kind='vs_random', id=f'{a}_minus_random', **b, **signs(d)))
    d = [val['value_fiedler'][s] - val['value_none'][s] for s in range(20)]
    b = B.boot(d); b.pop('n_pos')
    rows.append(dict(kind='pair', id='value_fiedler_minus_value_none', **b, **signs(d)))
    ahead_all = np.ones(20, bool)
    means, npos = [], []
    for a in LEARNERS:
        d = np.array([val['greedy'][s] - val[a][s] for s in range(20)])
        b = B.boot(d); b.pop('n_pos')
        sg = signs(d)
        rows.append(dict(kind='vs_greedy', id=f'greedy_minus_{a}', **b, **sg, min_seed=d.min(), max_seed=d.max()))
        ahead_all &= d > TIE
        means.append(d.mean()); npos.append(sg['n_pos'])
    rows.append(dict(kind='summary', id='learners_vs_greedy', n=20, n_pos=int(ahead_all.sum()), n_pos_min=min(npos),
                     mean_lo=min(means), mean_hi=max(means)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df.to_string())


if __name__ == '__main__':
    main()
