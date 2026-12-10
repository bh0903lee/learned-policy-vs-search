#!/usr/bin/env python
"""Screen-then-verify (tight DAgger at D4 ranks the pool, the first k valid candidates are measured) on the 20 fresh
seeds (Stage 7, inference only), side by side with the original seeds 0-19.

Per seed: twelve-band mean satisfaction over the connected evaluation targets (mlj_stage4.analysis.seed_stats, the
convention of the fresh analysis). Contrasts are seed-paired; statistics are mlj_stage4.analysis.effect, unchanged
(bootstrap 10,000 resamples, default_rng(20261119); paired-t 95%). No multiplicity adjustment (post hoc, nominal).

Reads
  fresh   results/mlj_s5x_r_mlj_s5x_svfresh_dagger_tight_D4_k{1,2,4}_seed{s}_targets.csv      (Stage 7)
          results/mlj_s5x_r_mlj_s5x_wgfresh_K{12,16}_seed{s}_targets.csv                      (Stage 7)
          results/mlj_s5x_r_mlj_s5x_fresh_{dagger_tight_D4,wgreedy_K6,wgreedy_K32}_seed{s}_targets.csv
  orig    Stage 5x svb registry (sv_dagger_tight_D4_k{1,2,4}); the W-greedy ladder and beams of mlj_stage5.analysis
          (K6 Stage 1, K12/16/32 and beams srch); Stage 4 tight DAgger D4.
Checks   every Stage 7 bundle validates; fresh k = 1 equals the stored fresh D4 level seed by seed; original levels
         equal the stored svb / sat analysis levels.
Writes   results/mlj_s7_r_mlj_s7_svfresh_analysis.csv (+ _provenance.json with input sha256).
Run from direction5:  python paper_autofill/derive_svfresh.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage4 import analysis as AN4
from mlj_stage5 import analysis as AN5
from mlj_stage5x import common as C
from mlj_stage5x import registry as REG

R = Path('results')
FRESH = list(REG.FRESH_SEEDS)
ORIG = list(range(20))
T = 60
inputs = {}


def sha(p):
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest(); inputs[str(p)] = h; return h


def read(p):
    sha(p); return pd.read_csv(p, low_memory=False)


def fresh_arms():
    pat = {'sv_k1': 'mlj_s5x_r_mlj_s5x_svfresh_dagger_tight_D4_k1_seed{s}', 'sv_k2': 'mlj_s5x_r_mlj_s5x_svfresh_dagger_tight_D4_k2_seed{s}',
           'sv_k4': 'mlj_s5x_r_mlj_s5x_svfresh_dagger_tight_D4_k4_seed{s}', 'wgreedy_K12': 'mlj_s5x_r_mlj_s5x_wgfresh_K12_seed{s}',
           'wgreedy_K16': 'mlj_s5x_r_mlj_s5x_wgfresh_K16_seed{s}', 'dagger_tight_D4': 'mlj_s5x_r_mlj_s5x_fresh_dagger_tight_D4_seed{s}',
           'wgreedy_K6': 'mlj_s5x_r_mlj_s5x_fresh_wgreedy_K6_seed{s}', 'wgreedy_K32': 'mlj_s5x_r_mlj_s5x_fresh_wgreedy_K32_seed{s}'}
    lv, calls = {}, {}
    for arm, p in pat.items():
        for s in FRESH:
            pre = R / p.format(s=s)
            if arm.startswith('sv_') or 'wgfresh' in p:
                C.validate_bundle(Path(str(pre) + '_bundle.json'), 'mlj_s5x_arm', links=False)
            d = read(str(pre) + '_targets.csv')
            lv.setdefault(arm, {})[s] = AN4.seed_stats(d)
            dc = d[d.g0_connected.astype(float) == 1]
            calls.setdefault(arm, []).append(float(dc.oracle_total.astype(float).mean()))
    for s in FRESH:
        if abs(lv['sv_k1'][s] - lv['dagger_tight_D4'][s]) > 1e-9:
            raise SystemExit(f'fresh seed {s}: sv k=1 {lv["sv_k1"][s]} != stored D4 {lv["dagger_tight_D4"][s]}')
    return lv, {k: float(np.mean(v)) for k, v in calls.items()}


def orig_arms():
    root = '.'
    conn = AN5.connected(root)
    srch = {}
    reg = AN5.read_reg(AN5.SRCH_REG, root)
    for e in reg['entries']:
        if e['kind'] == 'srch':
            d = AN4.read_targets(e['prefix'], root)
            srch.setdefault(e['arm'], AN4.Arm(e['arm'])).add(e['seed'], d.assign(g0_connected=d.target_id.isin(conn[e['seed']]).astype(int)))
    lad = AN5.ladder(root, conn, srch=srch)
    lv, calls = {}, {}
    for arm in ('wgreedy_K6', 'wgreedy_K8', 'wgreedy_K12', 'wgreedy_K16', 'wgreedy_K32', 'beam_B4K6', 'beam_B8K6', 'beam_B4K12'):
        a = lad[arm]
        lv[arm] = {s: AN4.seed_stats(a.t[s]) for s in ORIG}
        calls[arm] = float(pd.concat(a.t.values()).query('g0_connected == 1').oracle_total.astype(float).mean())
    for k in (1, 2, 4):
        lv[f'sv_k{k}'] = {}; cc = []
        for s in ORIG:
            d = read(R / f'mlj_s5x_r_mlj_s5x_svb_dagger_tight_D4_k{k}_seed{s}_targets.csv')
            lv[f'sv_k{k}'][s] = AN4.seed_stats(d); cc.append(float(d[d.g0_connected.astype(float) == 1].oracle_total.astype(float).mean()))
        calls[f'sv_k{k}'] = float(np.mean(cc))
    lv['dagger_tight_D4'] = {s: AN4.seed_stats(read(R / f'mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed{s}_targets.csv').assign(
        g0_connected=lambda d, s=s: d.target_id.isin(conn[s]).astype(int)) if True else None) for s in ORIG}
    # self-checks against stored analyses
    svl = pd.read_csv(R / 'mlj_s5x_r_mlj_s5x_svb_analysis_levels.csv').set_index('arm')['mean']
    for k in (1, 2, 4):
        if abs(np.mean(list(lv[f'sv_k{k}'].values())) - float(svl[f'sv_dagger_tight_D4_k{k}'])) > 1e-9:
            raise SystemExit(f'orig sv k{k} level differs from the svb analysis')
    sat = pd.read_csv(R / 'mlj_s5_r_mlj_s5_sat_analysis_levels.csv').set_index('arm')['mean']
    for a in ('wgreedy_K6', 'wgreedy_K8'):
        if a in sat.index and abs(np.mean(list(lv[a].values())) - float(sat[a])) > 1e-9:
            raise SystemExit(f'orig {a} level differs from the sat ladder')
    return lv, calls


PAIRS = [('sv_k2', 'wgreedy_K6'), ('sv_k4', 'wgreedy_K6'), ('sv_k2', 'wgreedy_K12'), ('sv_k4', 'wgreedy_K12'), ('sv_k4', 'wgreedy_K16'),
         ('sv_k2', 'wgreedy_K32'), ('sv_k4', 'wgreedy_K32'), ('sv_k1', 'dagger_tight_D4'), ('dagger_tight_D4', 'wgreedy_K6'),
         ('sv_k2', 'dagger_tight_D4'), ('sv_k4', 'beam_B4K6'), ('sv_k4', 'beam_B8K6')]
ACC = {'sv_k1': 1 + 1 * T, 'sv_k2': 1 + 2 * T, 'sv_k4': 1 + 4 * T, 'dagger_tight_D4': 1 + T}


def acc_calls(arm):
    """Oracle calls per target under the paper's main accounting: W-greedy 1 + (K + 1) T, screen-then-verify 1 + k T."""
    if arm in ACC:
        return ACC[arm]
    if arm.startswith('wgreedy_K'):
        return 1 + (int(arm.split('K')[1]) + 1) * T
    return np.nan


def table(lv, calls, seeds, tag):
    rows = []
    for arm, v in lv.items():
        e = AN4.effect(np.array([v[s] for s in seeds]), None, seeds=tag, kind='level', id=arm)
        e.update(calls_measured_mean=calls.get(arm, np.nan), calls_accounting=acc_calls(arm)); rows.append(e)
    for a, b in PAIRS:
        if a in lv and b in lv:
            rows.append(AN4.effect(np.array([lv[a][s] - lv[b][s] for s in seeds]), None, seeds=tag, kind='contrast', id=f'{a}_minus_{b}'))
    return rows


def main():
    C.init('dense', 'one')
    fl, fc = fresh_arms(); ol, oc = orig_arms()
    df = pd.DataFrame(table(ol, oc, ORIG, 'orig_0-19') + table(fl, fc, FRESH, 'fresh_81000+'))
    out = R / 'mlj_s7_r_mlj_s7_svfresh_analysis.csv'; df.to_csv(out, index=False)
    Path(str(out).replace('.csv', '_provenance.json')).write_text(json.dumps(
        {'script': 'paper_autofill/derive_svfresh.py', 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'n_inputs': len(inputs), 'inputs_sha256': inputs, 'fresh_seeds': FRESH, 'stage5x_source': C.source_digest()}, indent=1))
    pd.set_option('display.width', 200)
    show = df[['seeds', 'kind', 'id', 'mean', 'ci_lo', 'ci_hi', 't_lo', 't_hi', 'n', 'n_pos', 'calls_accounting', 'calls_measured_mean']]
    piv = {}
    for _, r in show.iterrows():
        cell = (f'{r["mean"]:.1f} [{r.ci_lo:.1f}, {r.ci_hi:.1f}]' + (f' {int(r.n_pos)}/{int(r.n)}' if r.kind == 'contrast' else ''))
        piv.setdefault((r.kind, r.id), {})[r.seeds] = cell
        if r.kind == 'level':
            piv[(r.kind, r.id)]['calls'] = f'{r.calls_accounting:.0f}' if np.isfinite(r.calls_accounting) else f'{r.calls_measured_mean:.0f} (measured)'
    print('| kind | id | orig seeds 0-19 | fresh seeds | calls/target |'); print('|---|---|---|---|---|')
    for (k, i), c in piv.items():
        print(f'| {k} | {i} | {c.get("orig_0-19", "—")} | {c.get("fresh_81000+", "—")} | {c.get("calls", "")} |')
    print(f'\n{out}: {len(df)} rows; intervals are bootstrap 95% (paired-t in the csv); contrast cells end with n positive / n')


if __name__ == '__main__':
    main()
