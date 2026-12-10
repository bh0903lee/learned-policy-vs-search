#!/usr/bin/env python
"""Screen-then-verify (scorer: tight DAgger at D4, verify the first k candidates) against the wider searches (post hoc).

Seed-paired contrasts of the twelve-band mean (connected evaluation targets, seeds 0-19):
  sv_D4_k{2,4}  -  W-greedy K in {6, 8, 12, 16, 32}, beam B4K6, beam B8K6, beam B4K12
and the levels of every arm with its inference oracle calls per target.  Two call counts are stored for the screen:
calls_as_run = 1 + k T (the stored runs reuse the measurement of the applied candidate as the record call), and
calls_1pKp1T = 1 + (k+1) T (a separate record call per step charged, the accounting the main text uses for W-greedy).

Sources: mlj_s5x svb targets (as paper_autofill/derive_svb_sym.py) and the W-greedy ladder / beams of the stored srch
analysis (mlj_stage5.analysis.ladder, imported, not copied).  Statistics: mlj_stage4.analysis.effect (seed-paired
bootstrap 10,000, default_rng(20261119); paired-t 95%).
Self-checks: screen levels equal results/mlj_s5x_r_mlj_s5x_svb_sym.csv; W-greedy K6 level equals the Stage 5 sat ladder;
the K12 / K16 / K32 levels equal tight DAgger D4 minus the stored srch contrasts.
Also records whether W-greedy at K=1 is the same rollout as random swapping (hits and W_min compared target by target).
Writes results/mlj_s5x_r_mlj_s5x_screen_vs_search.csv and a provenance json.  Run from direction5:
  python paper_autofill/derive_screen_vs_search.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from mlj_stage5 import common as C  # noqa: E402

C.init('dense', 'one')
from mlj_stage4 import analysis as AN4  # noqa: E402
from mlj_stage5 import analysis as A  # noqa: E402

R = Path('results')
OUT = R / 'mlj_s5x_r_mlj_s5x_screen_vs_search.csv'
T = 60
SEEDS = list(range(20))
REFS = ('wgreedy_K6', 'wgreedy_K8', 'wgreedy_K12', 'wgreedy_K16', 'wgreedy_K32', 'beam_B4K6', 'beam_B8K6', 'beam_B4K12')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    conn = A.connected('.')
    lad = A.ladder('.', conn, srch=A.srch_arms(A.read_reg(A.SRCH_REG, '.'), '.', conn))
    lv = {r: lad[r].series(SEEDS) for r in REFS}
    for k in (2, 4):
        v = []
        for s in SEEDS:
            d = pd.read_csv(R / f'mlj_s5x_r_mlj_s5x_svb_dagger_tight_D4_k{k}_seed{s}_targets.csv', low_memory=False)
            v.append(AN4.seed_stats(d, connected_only=True))
        lv[f'sv_D4_k{k}'] = np.array(v)

    # self-checks
    sym = pd.read_csv(R / 'mlj_s5x_r_mlj_s5x_svb_sym.csv').set_index('id')['mean']
    for k in (2, 4):
        assert abs(lv[f'sv_D4_k{k}'].mean() - float(sym[f'sv_D4_k{k}'])) < 1e-9, f'screen k{k} level'
    sat = pd.read_csv(R / 'mlj_s5_r_mlj_s5_sat_analysis_levels.csv').set_index('arm')['mean']
    assert abs(lv['wgreedy_K6'].mean() - float(sat['wgreedy_K6'])) < 1e-9, 'K6 level'
    sc = pd.read_csv(R / 'mlj_s5_r_mlj_s5_srch_analysis_contrasts.csv').set_index('id')['mean']
    d4 = float(pd.read_csv(R / 'mlj_s5_r_mlj_s5_kstar_budget.csv').set_index('arm').loc['dagger_tight_D4', 'level'])
    for K in (12, 16, 32):
        assert abs(lv[f'wgreedy_K{K}'].mean() - (d4 - float(sc[f'dagger_tight_D4_minus_wgreedy_K{K}']))) < 1e-9, f'K{K} level'

    calls = {f'wgreedy_K{K}': 1 + (K + 1) * T for K in (6, 8, 12, 16, 32)}
    calls.update({'sv_D4_k2': 1 + 3 * T, 'sv_D4_k4': 1 + 5 * T})
    rows = []
    for arm, v in lv.items():
        e = AN4.effect(np.asarray(v, float), None, kind='level', id=arm)
        e['calls_1pKp1T'] = calls.get(arm, np.nan)
        e['calls_as_run'] = {'sv_D4_k2': 1 + 2 * T, 'sv_D4_k4': 1 + 4 * T}.get(arm, calls.get(arm, np.nan))
        rows.append(e)
    for k in (2, 4):
        for r in REFS:
            e = AN4.effect(lv[f'sv_D4_k{k}'] - lv[r], None, kind='contrast', id=f'sv_D4_k{k}_minus_{r}')
            e['calls_1pKp1T'] = np.nan
            rows.append(e)
    for a, b in (('wgreedy_K16', 'wgreedy_K12'), ('wgreedy_K32', 'wgreedy_K16'), ('wgreedy_K16', 'beam_B4K6')):
        e = AN4.effect(lv[a] - lv[b], None, kind='contrast', id=f'{a}_minus_{b}')
        e['calls_1pKp1T'] = np.nan
        rows.append(e)

    # is W-greedy at K=1 the same rollout as random swapping?
    HIT = AN4.HIT
    n = same = 0
    for s in SEEDS:
        b = pd.read_csv(R / f'mlj_s4_r_mlj_s4_cost_batch_seed{s}_targets.csv', low_memory=False)
        g = b[b.arm == 'wgreedy1'].set_index('target_id')
        rd = pd.read_csv(R / f'mlj_s1_r_mlj_s1_b1_random_seed{s}_targets.csv', low_memory=False).set_index('target_id')
        ids = g.index.intersection(rd.index)
        ok = (g.loc[ids, HIT].to_numpy() == rd.loc[ids, HIT].to_numpy()).all(axis=1) & \
            np.isclose(g.loc[ids, 'W_min'].astype(float), rd.loc[ids, 'W_min'].astype(float))
        n += len(ids); same += int(ok.sum())
    rows.append({'kind': 'check', 'id': 'wgreedy_K1_equals_random', 'mean': float(same), 'n': n})

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    prov = {'script': 'paper_autofill/derive_screen_vs_search.py', 'script_sha256': sha(__file__),
            'analysis_py_sha256': sha('mlj_stage5/analysis.py'), 'output_sha256': sha(OUT),
            'registry': {A.SRCH_REG: sha(A.SRCH_REG)}, 'design': 'post hoc', 'call_accounting': '1 + (K+1) T, T = 60',
            'self_checks': ['screen levels = svb_sym', 'K6 level = sat ladder', 'K12/16/32 levels = D4 - srch contrasts'],
            'wgreedy_K1_equals_random': f'{same} of {n} targets identical (hits at 12 bands and W_min)'}
    OUT.with_suffix('.provenance.json').write_text(json.dumps(prov, indent=1))
    pd.set_option('display.width', 220)
    cols = [c for c in ('kind', 'id', 'mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi', 'n', 'n_pos', 'calls_1pKp1T') if c in df]
    print(df[cols].to_string(index=False))


if __name__ == '__main__':
    main()
