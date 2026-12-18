#!/usr/bin/env python
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage4 import analysis as AN4
from mlj_stage4 import common as C
import exact_signs

R = Path('results')
rows = []
for exp, fn in (('gen', AN4.an_gen), ('bud', AN4.an_bud)):
    C.init('dense', 'one')
    reg = json.loads((R / f'mlj_s4_r_mlj_s4_{exp}_registry.json').read_text())
    tables, _ = fn(reg, '.')
    new = tables['contrasts']
    old = pd.read_csv(R / f'mlj_s4_r_mlj_s4_{exp}_analysis_contrasts.csv')
    m = old.merge(new, on='id', suffixes=('_old', ''))
    assert len(m) == len(old) == len(new), (exp, len(m), len(old), len(new))
    for c in ('mean', 'ci_lo', 'ci_hi', 'bonf_lo', 'bonf_hi'):
        if c + '_old' in m:
            a, b = m[c + '_old'].to_numpy(float), m[c].to_numpy(float)
            assert np.allclose(a, b, rtol=0, atol=1e-9, equal_nan=True), (exp, c)
    for _, r in m.iterrows():
        rows.append({'experiment': exp, 'id': r['id'], 'n': int(r['n']), 'n_pos': int(r['n_pos']),
                     'n_tie': int(r['n_tie']), 'n_neg': int(r['n_neg']), 'stored_n_pos': int(r['n_pos_old'])})
df = pd.DataFrame(rows)
df.to_csv(R / 'mlj_s7_r_mlj_s7_exactsigns_s4.csv', index=False)
print(df[df.n_pos != df.stored_n_pos].to_string())
