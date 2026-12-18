from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from mlj_stage4 import analysis as AN4
import exact_signs
from mlj_stage5 import bud_steps as BS

R = Path('results')
S4P = 'results/mlj_s4_r_mlj_s4_bud_{a}_seed{s}'
REFILL = 'results/mlj_s5_r_mlj_s5_sat_{L}_D16_seed2'
D16 = {'S4': 'S4_D16', 'value_fiedler': 'value_fiedler_D16', 'ppo': 'ppo_D16'}
STEP_NAME = {'S4': 'S4', 'value_fiedler': 'value_PE', 'ppo': 'ppo'}
SEEDS = list(range(20))
OUT = {k: R / f'mlj_s7_r_mlj_s7_bud20_{k}.csv' for k in ('contrasts', 'levels', 'steps')}
SHA = {}


def sha(p):
    SHA[str(p)] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    return p


def close(a, b, what, tol=1e-9):
    if not (np.isnan(a) and np.isnan(b)) and abs(a - b) > tol:
        raise SystemExit(f'self-check failed: {what}: {a} vs {b}')


def main():
    msgs = []
    reg = json.loads(sha(R / 'mlj_s4_r_mlj_s4_bud_registry.json').read_text())
    arms = AN4.load_arms(reg, '.', keep=lambda e: e['kind'] == 'arm' and not e['conditional'])
    conn = {}
    for a in arms.values():
        for s, ids in AN4.connected_ids(a).items():
            conn.setdefault(s, ids)
    wg = AN4.control('wgreedy_K6', AN4.ONE_CONTROL['wgreedy'], SEEDS, '.', conn)
    full = {}
    for L, k in D16.items():
        a = AN4.Arm(k)
        for s, d in arms[k].t.items():
            a.add(s, d)
        f = sha(Path(REFILL.format(L=L) + '_targets.csv'))
        d2 = pd.read_csv(f, low_memory=False)
        if 'g0_connected' not in d2:
            d2 = d2.assign(g0_connected=d2.target_id.isin(conn[2]).astype(int))
        a.add(2, d2)
        full[L] = a
    c_old = pd.read_csv(sha(R / 'mlj_s4_r_mlj_s4_bud_analysis_contrasts.csv'))
    new_rows = []
    for L, k in D16.items():
        base = arms.get(f'{L}_U1') or AN4.control(f'{L}_1x_stored', AN4.ONE_CONTROL[L], SEEDS, '.', conn)
        s19 = [s for s in SEEDS if s in arms[k].t]
        chk = AN4.contrast(arms[k], base, s19, 10, f'gain_{k}_minus_1x', 'bud_gain', one_x=base.name) + \
            AN4.contrast(wg, arms[k], s19, 10, f'gap_wgreedy_minus_{k}', 'bud_gap')
        for r in chk:
            o = c_old[c_old.id == r['id']].iloc[0]
            for x in ('mean', 'ci_lo', 'ci_hi', 'bonf_lo', 'bonf_hi'):
                if x in r and pd.notna(o[x]):
                    close(float(r[x]), float(o[x]), f"{r['id']} {x}")
        new_rows += AN4.contrast(full[L], base, SEEDS, 10, f'gain_{k}_minus_1x', 'bud_gain', one_x=base.name) + \
            AN4.contrast(wg, full[L], SEEDS, 10, f'gap_wgreedy_minus_{k}', 'bud_gap')
    msgs.append('contrasts: 19-seed recomputation of the D16 rows equals the stored rows')
    new = pd.DataFrame(new_rows).set_index('id')
    c = c_old.copy()
    ex = pd.read_csv(sha(R / 'mlj_s7_r_mlj_s7_exactsigns_s4.csv'))
    ex = ex[ex.experiment == 'bud'].set_index('id')
    for i, r in c.iterrows():
        if r['id'] in ex.index:
            c.at[i, 'n_pos'] = ex.at[r['id'], 'n_pos']
    for i, r in c.iterrows():
        if r['id'] in new.index:
            for col in new.columns:
                if col in c.columns:
                    c.at[i, col] = new.at[r['id'], col]
    c.to_csv(OUT['contrasts'], index=False)
    l_old = pd.read_csv(sha(R / 'mlj_s4_r_mlj_s4_bud_analysis_levels.csv'))
    lv = AN4.levels({k: full[L] for L, k in D16.items()}, SEEDS).set_index('arm')
    sat = pd.read_csv(sha(R / 'mlj_s5_r_mlj_s5_sat_analysis_levels.csv')).set_index('arm')
    l = l_old.copy()
    for i, r in l.iterrows():
        if r['arm'] in lv.index:
            for col in lv.columns:
                if col in l.columns:
                    l.at[i, col] = lv.at[r['arm'], col]
            close(float(lv.at[r['arm'], 'mean']), float(sat.at[r['arm'], 'mean']), f"{r['arm']} vs saturation level")
    l.to_csv(OUT['levels'], index=False)
    msgs.append('levels: 20-seed D16 levels equal the saturation-study levels')
    s_old = pd.read_csv(sha(R / 'mlj_s5_r_mlj_s5_bud_steps.csv'))
    bconn = {s: BS.connected(s) for s in SEEDS}
    val = {k: BS.series(p, bconn) for k, p in BS.ARMS.items()}
    for L, k in D16.items():
        f = Path(REFILL.format(L=L) + '_targets.csv')
        t = pd.read_csv(f, low_memory=False)
        t = t[t.target_id.astype(int).isin(bconn[2])]
        val[f'{STEP_NAME[L]}_D16'][2] = 100 * (t[BS.HIT].to_numpy() >= 0).mean(axis=0).mean()
    rows = []
    for k, v in val.items():
        rows.append(dict(kind='level', id=k, **BS.boot([v[s] for s in sorted(v)])))
    EXTRA = [('ppo_D4', 'ppo_U4'), ('ppo_D16', 'ppo_U16'), ('value_PE_D16', 'value_PE_U16'), ('S4_D16', 'S4_U16')]
    for a, b in list(BS.STEPS) + EXTRA:
        ss = sorted(set(val[a]) & set(val[b]))
        rows.append(dict(kind='step', id=f'{a}_minus_{b}', **BS.boot([val[a][s] - val[b][s] for s in ss])))
    s_new = pd.DataFrame(rows)
    for _, r in s_new.iterrows():
        if 'D16' not in r['id'] and ((s_old.kind == r['kind']) & (s_old.id == r['id'])).any():
            o = s_old[(s_old.kind == r['kind']) & (s_old.id == r['id'])].iloc[0]
            for x in ('mean', 'ci_lo', 'ci_hi'):
                close(float(r[x]), float(o[x]), f"steps {r['id']} {x}")
    s_new.to_csv(OUT['steps'], index=False)
    msgs.append('steps: rows without a D16 arm unchanged')
    prov = {'inputs_sha256': SHA, 'self_checks': msgs, 'outputs': {k: str(v) for k, v in OUT.items()}}
    (R / 'mlj_s7_r_mlj_s7_bud20_provenance.json').write_text(json.dumps(prov, indent=1))
    print('\n'.join(msgs))
    show = c[c.id.str.contains('D16') & ~c.id.str.endswith('__rest')][['id', 'mean', 'ci_lo', 'ci_hi', 'bonf_lo', 'bonf_hi', 'n', 'n_pos']]
    print(show.to_string(index=False))
    print(s_new[s_new.id.str.contains('D16')].to_string(index=False))


if __name__ == '__main__':
    main()
