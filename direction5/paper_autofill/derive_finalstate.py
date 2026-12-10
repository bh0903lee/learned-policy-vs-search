#!/usr/bin/env python
"""Final-state satisfaction (secondary outcome) for random, W-greedy K=6 and tight DAgger D4 under Protocol B.

The paper's outcome is first-hitting satisfaction: a target counts at band u if any visited state of the episode
satisfies it. This script recomputes, from the stored per-step trajectories (*_traj.csv, per-metric tolerance-scaled
residuals r_*), the satisfaction of the FINAL state only (the state after the last step), with the protocol rule
`d4_tightband.sat_band` (via mlj.protocol), on the 380 connected evaluation targets (filter and bootstrap of
mlj_stage5/bud_steps.py, reused unchanged: 10,000 resamples, default_rng(20261119)).

Self-check first: first-hitting satisfaction recomputed from the same trajectories with the same rule must reproduce
the stored per-target first-hit flags (hit_u* >= 0 of *_targets.csv) exactly; otherwise the script stops.

Writes results/mlj_s5_r_mlj_s5_finalstate.csv: kind level (arm, final-state twelve-band mean),
kind step (seed-paired differences), kind fhgap (first-hitting minus final state, per arm).
Run from direction5:  python paper_autofill/derive_finalstate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from mlj import protocol as P            # noqa: E402
from mlj_stage5 import bud_steps as B    # noqa: E402  (read-only reuse)

OUT = Path('results/mlj_s5_r_mlj_s5_finalstate.csv')
ARMS = {'random': B.S1 + 'b1_random_seed{s}', 'wgreedy_K6': B.ARMS['wgreedy_K6'],
        'dagger_tight_D4': B.ARMS['dagger_tight_D4']}
BOBJ = [P.get_band(b) for b in B.BANDS]
RK = [f'r_{k}' for k in P.KEYS]


def seed_rates(prefix, kept):
    t = pd.read_csv(prefix + '_traj.csv', low_memory=False, usecols=['target_id', 'row_kind', 'step'] + RK)
    t = t[(t.row_kind == 'path') & t.target_id.astype(int).isin(kept)]
    Rm = t[RK].to_numpy(np.float32)
    S = np.array([[P.TB.sat_band(Rm[i], BOBJ[j]) for j in range(12)] for i in range(len(Rm))])
    tid = t.target_id.astype(int).to_numpy()
    fh = pd.DataFrame(S).groupby(tid).any().sort_index()
    last = t.groupby('target_id').step.transform('max').to_numpy() == t.step.to_numpy()
    fin = pd.DataFrame(S[last], index=tid[last]).sort_index()
    if len(fin) != len(kept) or fin.index.duplicated().any():
        raise SystemExit(f'{prefix}: final-state rows do not match the kept targets')
    tg = pd.read_csv(prefix + '_targets.csv', low_memory=False)
    tg = tg[tg.target_id.astype(int).isin(kept)].set_index(tg.target_id.astype(int)[tg.target_id.astype(int).isin(kept)])
    stored = (tg.sort_index()[B.HIT].to_numpy() >= 0)
    if not np.array_equal(stored, fh.to_numpy()):
        raise SystemExit(f'{prefix}: self-check failed (first-hitting does not reproduce stored hits)')
    return 100 * fh.to_numpy().mean(0).mean(), 100 * fin.to_numpy().mean(0).mean()


def main():
    conn = {s: B.connected(s) for s in range(20)}
    fh, fin = {}, {}
    for a, pat in ARMS.items():
        for s in range(20):
            f, g = seed_rates(pat.format(s=s), conn[s])
            fh.setdefault(a, {})[s] = f; fin.setdefault(a, {})[s] = g
    print('self-check passed: first-hitting from trajectories reproduces the stored hits for every arm and seed')
    rows = [dict(kind='level', id=a, **B.boot(list(fin[a].values()))) for a in ARMS]
    for a, b in (('wgreedy_K6', 'dagger_tight_D4'), ('wgreedy_K6', 'random'), ('dagger_tight_D4', 'random')):
        rows.append(dict(kind='step', id=f'{a}_minus_{b}', **B.boot([fin[a][s] - fin[b][s] for s in range(20)])))
    for a in ARMS:
        rows.append(dict(kind='fhgap', id=a, **B.boot([fh[a][s] - fin[a][s] for s in range(20)])))
    if OUT.exists():
        raise SystemExit(f'{OUT} exists; refusing to overwrite')
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == '__main__':
    main()
