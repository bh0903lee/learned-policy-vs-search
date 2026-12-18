#!/usr/bin/env python
import csv
from pathlib import Path

D5 = Path(__file__).resolve().parent.parent
SRC = D5 / 'results' / 'mlj_s5_r_mlj_s5_gridb_analysis_contrasts.csv'
OUT = D5 / 'results' / 'mlj_s7_r_mlj_s7_gridb_frozen.csv'
CELLS = ['N200_k4', 'N200_k8', 'N200_k10', 'N400_k6', 'N800_k6']

rows = {r['id']: r for r in csv.DictReader(open(SRC)) if r['pairs'] == 'all'}
out = []
for c in CELLS:
    a, b = rows[f'{c}_D4_minus_wgreedy_K6'], rows[f'{c}_D4_minus_frozen_bench_D4']
    assert a['n'] == b['n'], (c, a['n'], b['n'])
    out.append({'id': c, 'frozen_minus_wgreedy_K6': float(a['mean']) - float(b['mean']),
                'level_frozen': float(b['level_b']), 'level_wgreedy_K6': float(a['level_b']), 'n': int(a['n'])})
    assert abs(out[-1]['frozen_minus_wgreedy_K6'] - (out[-1]['level_frozen'] - out[-1]['level_wgreedy_K6'])) < 1e-9
fk = [r['frozen_minus_wgreedy_K6'] for r in out]
n200 = [abs(float(rows[f'{c}_D4_minus_frozen_bench_D4']['mean'])) for c in CELLS[:3]]
out.append({'id': 'summary', 'frozen_minus_wgreedy_K6': '', 'level_frozen': '', 'level_wgreedy_K6': '', 'n': '',
            'min': min(fk), 'max': max(fk), 'n_pos': sum(v > 0 for v in fk), 'n_neg': sum(v < 0 for v in fk),
            'n200_max_abs_D4_minus_frozen': max(n200)})
cols = ['id', 'frozen_minus_wgreedy_K6', 'level_frozen', 'level_wgreedy_K6', 'n', 'min', 'max', 'n_pos', 'n_neg',
        'n200_max_abs_D4_minus_frozen']
with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols, restval=''); w.writeheader(); w.writerows(out)
for r in out:
    print(r)
