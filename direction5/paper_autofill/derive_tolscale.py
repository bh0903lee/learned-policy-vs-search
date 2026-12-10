#!/usr/bin/env python
"""Base tolerances relative to the spread of the WS evaluation targets (Protocol B population).

Reads the stored Protocol B evaluation start-graph banks (results/g0bank_r_mlj/g0bank_r_mlj_seed{s}_eval_dense.json,
s = 0..19), keeps the targets whose start graph is connected (the 380 evaluation targets of Protocol B, the same
filter as mlj_stage5/bud_steps.py), and divides each base tolerance eps_j (stored in every bank entry; checked equal
across entries) by the sample standard deviation (ddof=1) and by the interquartile range (numpy default linear
quantiles) of the target values of metric j.

Writes results/mlj_s5_r_mlj_s5_tolscale.csv with one row per metric (metric = C, l, Q, lam, r) and one row
metric=range holding the smallest and largest ratio over the five metrics.
Columns: metric, eps, sd, iqr, eps_over_sd, eps_over_iqr, n (targets); range row: sd_min, sd_max, iqr_min, iqr_max, n.

Run from direction5:  python paper_autofill/derive_tolscale.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path('results')
OUT = R / 'mlj_s5_r_mlj_s5_tolscale.csv'
KEYS = ['clustering', 'avg_path_length', 'modularity', 'spectral_gap', 'assortativity']
SHORT = dict(zip(KEYS, ['C', 'l', 'Q', 'lam', 'r']))


def main():
    vals, eps = [], None
    for s in range(20):
        d = json.loads((R / 'g0bank_r_mlj' / f'g0bank_r_mlj_seed{s}_eval_dense.json').read_text())
        for e in d['entries']:
            if str(e['connected']) != 'True':
                continue
            t = {k: float(e['tol'][k]) for k in KEYS}
            if eps is None:
                eps = t
            elif t != eps:
                raise SystemExit(f'seed {s} target {e["target_id"]}: tolerance differs')
            vals.append([float(e['target'][k]) for k in KEYS])
    X = np.asarray(vals)
    if len(X) != 380:
        raise SystemExit(f'expected 380 connected evaluation targets, got {len(X)}')
    rows = []
    for j, k in enumerate(KEYS):
        sd = X[:, j].std(ddof=1)
        q1, q3 = np.quantile(X[:, j], [0.25, 0.75])
        rows.append(dict(metric=SHORT[k], eps=eps[k], sd=sd, iqr=q3 - q1, eps_over_sd=eps[k] / sd,
                         eps_over_iqr=eps[k] / (q3 - q1), n=len(X)))
    df = pd.DataFrame(rows)
    rows.append(dict(metric='range', sd_min=df.eps_over_sd.min(), sd_max=df.eps_over_sd.max(),
                     iqr_min=df.eps_over_iqr.min(), iqr_max=df.eps_over_iqr.max(), n=len(X)))
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; refusing to overwrite')
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == '__main__':
    main()
