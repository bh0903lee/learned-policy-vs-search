#!/usr/bin/env python
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, '.')
from mlj_stage5 import bud_steps as B

OUT = Path('results/mlj_s5_r_mlj_s5_teacher_steps.csv')
TEACHER = B.S1 + 'b1_greedy_seed{s}'


def main():
    conn = {s: B.connected(s) for s in range(20)}
    t = B.series(TEACHER, conn)
    d4 = B.series(B.ARMS['dagger_tight_D4'], conn)
    w8 = B.series(B.ARMS['wgreedy_K8'], conn)
    if len(t) != 20 or len(d4) != 20 or len(w8) != 20:
        raise SystemExit('missing seeds')
    chk = B.boot([w8[s] - d4[s] for s in range(20)])
    st = pd.read_csv('results/mlj_s5_r_mlj_s5_bud_steps.csv')
    ref = st[(st.kind == 'step') & (st.id == 'wgreedy_K8_minus_dagger_tight_D4')].iloc[0]
    for c in ('mean', 'ci_lo', 'ci_hi'):
        if abs(float(chk[c]) - float(ref[c])) > 1e-9:
            raise SystemExit(f'self-check failed on {c}')
    rows = [dict(kind='level', id='wl1greedy_K8', **B.boot(list(t.values()))),
            dict(kind='step', id='wl1greedy_K8_minus_dagger_tight_D4', **B.boot([t[s] - d4[s] for s in range(20)]))]
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; refusing to overwrite')
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == '__main__':
    main()
