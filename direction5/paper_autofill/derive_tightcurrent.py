#!/usr/bin/env python
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from mlj_stage5 import bud_steps as B

OUT = Path('results/mlj_s7_r_mlj_s7_tightcurrent.csv')
ARMS = {k: B.S1 + f'a2eval_{k}_seed{{s}}' for k in ('dagger_tight', 'dagger_current', 'bc_tight', 'bc_current')}
ARMS['wgreedy_K6'] = B.ARMS['wgreedy_K6']
ARMS['value_PE'] = B.S1 + 'b1_value_fiedler_seed{s}'


def boot(v, m=None):
    out = B.boot(v)
    out['n_pos'] = int((np.asarray(v, float) > 1e-9).sum())
    if m:
        x = np.asarray(v, float)
        bm = x[np.random.default_rng(20261119).integers(0, len(x), (10000, len(x)))].mean(1)
        a = 0.05 / m
        out['bonf_lo'], out['bonf_hi'] = np.quantile(bm, a / 2), np.quantile(bm, 1 - a / 2)
    return out


def main():
    conn = {s: B.connected(s) for s in range(20)}
    val = {k: B.series(p, conn) for k, p in ARMS.items()}
    for k, v in val.items():
        if len(v) != 20:
            raise SystemExit(f'missing seeds for {k}')
    rows = [dict(kind='level', id=k, **boot(list(v.values()))) for k, v in val.items()]
    rows.append(dict(kind='step', id='wgreedy_K6_minus_value_PE',
                     **boot([val['wgreedy_K6'][s] - val['value_PE'][s] for s in range(20)], 3)))
    for a in ('dagger', 'bc'):
        rows.append(dict(kind='step', id=f'{a}_tight_minus_{a}_current',
                         **boot([val[f'{a}_tight'][s] - val[f'{a}_current'][s] for s in range(20)], 3)))
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).round(2).to_string())


if __name__ == '__main__':
    main()
