"""Budget-curve levels and step contrasts of the Stage 4 `bud` arms (per-seed twelve-band mean, connected eval targets).

Writes results/mlj_s5_r_mlj_s5_bud_steps.csv with rows kind=level (arm) and kind=step (a - b, seed-paired). Reads only
per-seed *_targets.csv files and the eval banks; the bootstrap follows Stage 4 (10,000 resamples, default_rng(20261119)).
Run from direction5:  python -m mlj_stage5.bud_steps
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ['u1.0', 'u0.8', 'u0.6', 'u0.5', 'u0.45', 'u0.4', 'u0.35', 'u0.3', 'u0.25', 'u0.2', 'u0.15', 'u0.1']
HIT = ['hit_' + b for b in BANDS]
S4 = 'results/mlj_s4_r_mlj_s4_bud_{a}_seed{s}'
S1 = 'results/mlj_s1_r_mlj_s1_'
S2 = 'results/mlj_s2_r_mlj_s2_'
ARMS = {
    'S4_1x': S4.format(a='S4_U1', s='{s}'), 'S4_U4': S4.format(a='S4_U4', s='{s}'), 'S4_U16': S4.format(a='S4_U16', s='{s}'),
    'S4_D4': S4.format(a='S4_D4', s='{s}'), 'S4_D16': S4.format(a='S4_D16', s='{s}'),
    'value_PE_1x': S4.format(a='value_fiedler_U1', s='{s}'), 'value_PE_U4': S4.format(a='value_fiedler_U4', s='{s}'),
    'value_PE_U16': S4.format(a='value_fiedler_U16', s='{s}'), 'value_PE_D4': S4.format(a='value_fiedler_D4', s='{s}'),
    'value_PE_D16': S4.format(a='value_fiedler_D16', s='{s}'),
    'ppo_1x': S2 + 'a5final_seed{s}', 'ppo_U4': S4.format(a='ppo_U4', s='{s}'), 'ppo_U16': S4.format(a='ppo_U16', s='{s}'),
    'ppo_D4': S4.format(a='ppo_D4', s='{s}'), 'ppo_D16': S4.format(a='ppo_D16', s='{s}'),
    'dagger_tight_1x': S1 + 'a2eval_dagger_tight_seed{s}', 'dagger_tight_U4': S4.format(a='dagger_tight_U4', s='{s}'),
    'dagger_tight_D4': S4.format(a='dagger_tight_D4', s='{s}'),
    'bc_tight_1x': S1 + 'a2eval_bc_tight_seed{s}', 'bc_tight_U4': S4.format(a='bc_tight_U4', s='{s}'),
    'bc_tight_D4': S4.format(a='bc_tight_D4', s='{s}'),
    'wgreedy_K6': S1 + 'matched_greedy_W_k6_seed{s}', 'wgreedy_K8': S1 + 'matched_greedy_W_k8_seed{s}',
}
STEPS = [('S4_U4', 'S4_1x'), ('S4_U16', 'S4_U4'), ('S4_D4', 'S4_U4'), ('S4_D16', 'S4_D4'),
         ('value_PE_U4', 'value_PE_1x'), ('value_PE_U16', 'value_PE_U4'), ('value_PE_D4', 'value_PE_U4'),
         ('value_PE_D16', 'value_PE_D4'),
         ('ppo_U4', 'ppo_1x'), ('ppo_U16', 'ppo_U4'), ('ppo_D16', 'ppo_D4'),
         ('dagger_tight_U4', 'dagger_tight_1x'), ('dagger_tight_D4', 'dagger_tight_U4'),
         ('bc_tight_U4', 'bc_tight_1x'), ('bc_tight_D4', 'bc_tight_U4'),
         ('wgreedy_K8', 'dagger_tight_D4'), ('wgreedy_K8', 'S4_D16'), ('wgreedy_K8', 'value_PE_D16'),
         ('wgreedy_K8', 'wgreedy_K6'),
         ('wgreedy_K6', 'S4_D4'), ('wgreedy_K6', 'S4_U4'), ('wgreedy_K6', 'value_PE_D4'), ('wgreedy_K6', 'dagger_tight_U4')]


def connected(seed):
    d = json.loads(Path(f'results/g0bank_r_mlj/g0bank_r_mlj_seed{seed}_eval_dense.json').read_text())
    return {int(e['target_id']) for e in d['entries'] if str(e['connected']) == 'True'}


def series(pat, conn):
    out = {}
    for s in range(20):
        f = Path(pat.format(s=s) + '_targets.csv')
        if not f.exists():
            continue
        t = pd.read_csv(f, low_memory=False)
        t = t[t.target_id.astype(int).isin(conn[s])]
        out[s] = 100 * (t[HIT].to_numpy() >= 0).mean(axis=0).mean()
    return out


def boot(v):
    v = np.asarray(v, float)
    idx = np.random.default_rng(20261119).integers(0, len(v), (10000, len(v)))
    m = v[idx].mean(1)
    return dict(mean=v.mean(), ci_lo=np.quantile(m, .025), ci_hi=np.quantile(m, .975), n=len(v), n_pos=int((v > 0).sum()))


def main():
    conn = {s: connected(s) for s in range(20)}
    val = {k: series(p, conn) for k, p in ARMS.items()}
    rows = []
    for k, v in val.items():
        if not v:
            raise SystemExit(f'no data for {k}')
        rows.append(dict(kind='level', id=k, **boot(list(v.values()))))
    for a, b in STEPS:
        ss = sorted(set(val[a]) & set(val[b]))
        rows.append(dict(kind='step', id=f'{a}_minus_{b}', **boot([val[a][s] - val[b][s] for s in ss])))
    out = Path('results/mlj_s5_r_mlj_s5_bud_steps.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'{out}: {len(rows)} rows')


if __name__ == '__main__':
    main()
