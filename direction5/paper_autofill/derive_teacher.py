#!/usr/bin/env python
"""Tight DAgger at D4 against its own teacher, weighted-L1 greedy at K=8 (Protocol B).

The tight imitation expert of Protocol B is weighted-L1 greedy at K=8 (Appendix A of the manuscript). Its evaluation
run under Protocol B is the common-settings greedy row (results/mlj_s1_r_mlj_s1_b1_greedy_seed{s}, label
greedy-wl1-K8). This script reuses, unchanged, the per-seed twelve-band mean, the connected-target filter and the
bootstrap of mlj_stage5/bud_steps.py (10,000 resamples, default_rng(20261119)) and adds:
  level  wl1greedy_K8                         (twelve-band mean of the teacher)
  step   wl1greedy_K8_minus_dagger_tight_D4   (seed-paired)
Self-check: the step wgreedy_K8_minus_dagger_tight_D4 recomputed here must equal the stored row of
results/mlj_s5_r_mlj_s5_bud_steps.csv to 1e-9.

Writes results/mlj_s5_r_mlj_s5_teacher_steps.csv (columns as bud_steps: kind, id, mean, ci_lo, ci_hi, n, n_pos).
Run from direction5:  python paper_autofill/derive_teacher.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, '.')
from mlj_stage5 import bud_steps as B   # noqa: E402  (read-only reuse)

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
