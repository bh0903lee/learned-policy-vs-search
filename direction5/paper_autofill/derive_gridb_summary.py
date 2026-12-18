#!/usr/bin/env python
import csv
from pathlib import Path

D5 = Path(__file__).resolve().parent.parent
SRC = D5 / 'results' / 'mlj_s5_r_mlj_s5_gridb_analysis_contrasts.csv'
OUT = D5 / 'results' / 'mlj_s7_r_mlj_s7_gridb_summary.csv'
TYPES = ['wgreedy_K6', 'wgreedy_K32', 'dagger_tight_1x', 'random', 'teacher_wl1_K8', 'frozen_bench_D4']

rows = [r for r in csv.DictReader(open(SRC)) if r['pairs'] == 'all']
out = []
for t in TYPES:
    rs = [r for r in rows if r['id'].endswith('_D4_minus_' + t)]
    assert len(rs) == 5, (t, len(rs))
    ms = [(float(r['mean']), r['cell']) for r in rs]
    lo, hi = min(ms), max(ms)
    rec = {'id': 'D4_minus_' + t, 'n_cells': 5, 'min': lo[0], 'max': hi[0], 'cell_min': lo[1], 'cell_max': hi[1],
           'min_abs': min(abs(m) for m, _ in ms), 'max_abs': max(abs(m) for m, _ in ms),
           'nom_above': sum(float(r['ci_lo']) > 0 for r in rs), 'nom_below': sum(float(r['ci_hi']) < 0 for r in rs)}
    if all(r['bonf_lo'] not in ('', 'nan') for r in rs):
        rec['adj_above'] = sum(float(r['bonf_lo']) > 0 for r in rs)
        rec['adj_below'] = sum(float(r['bonf_hi']) < 0 for r in rs)
    else:
        rec['adj_above'] = rec['adj_below'] = ''
    out.append(rec)
cols = ['id', 'n_cells', 'min', 'max', 'cell_min', 'cell_max', 'min_abs', 'max_abs', 'nom_above', 'nom_below', 'adj_above', 'adj_below']
with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(out)
for r in out:
    print(r)
