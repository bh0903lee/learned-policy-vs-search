"""Stratum x band table (plan "개정 1113" §D). Oracle-dependent only through the replay artifacts it validates.

Per stratum and band u in {1.0, 0.4} (original exp_d5_51 denominators: unreached = raw w_best > u):
  n, unreached, I_cert (sharper certificate), I_deg ("infeasible for its degree sequence": B2/B1 fires, I_cert
  excluded), R = unreached - I_cert - I_deg (undetermined by the deterministic tests),
  sample: n_dom = sampled targets in R, f = those with a replayed witness at u;
  census strata (WS unreached, real): F = f exactly, U = R - F (no CI);
  sampled strata (mix, uniform): MAIN estimate p_F = Hajek (inclusion-weighted; uniform tertile inclusion
  probabilities 0.156 / 0.144 / 0.143 are not equal), secondary the unweighted f / n_dom with a Wilson 95% CI
  (approximate: ignores the stratification); F_est = p_F * R, interval = Wilson interval scaled by R (approximate);
  U_est = R - F_est.
  certfire: control row (witness must be absent at every band where the certificate fires; checked by replay).
Band u = 0.1 (unreached undefined: the original ladder stopped at W_STOP 0.4): pool-wide I_cert / I_deg counts and
the composition F / I_cert / I_deg / U of the SAMPLED targets, i.e. of the sampling frame (u=0.4-unreached, not
certified at u=1.0; census for WS/real), NOT of the pool (columns prefixed 'sample_frame_').
U summaries use only targets in the undetermined set R at u=1.0 (unreached, not I_cert, not I_deg) without a witness.
Every output carries common.ORACLE_NOTE (legacy-oracle denominators, dense-oracle witness) and per-target g0_source.
Also: distance of U targets (best W found, band units), binding metric, witness path lengths (upper bounds on the
swap distance; uniform swap set), pilot diagnostics (calibration fallback, pilot uphill counts, best-W trajectory).
The B1/B2/certificate flags are RE-DERIVED here from the reproduced degree sequences (bounds.pool_table) and must
equal the shipped bounds_747.csv; replay artifacts are validated (fingerprints recomputed).

CLI (from direction5):
  python -m mlj_poolfeas.analysis [--root results] [--smoke] [--allow-missing]
     -> results/mlj_pf_r_mlj_pf_analysis_t747.json + _table.csv (smoke: r_mlj_pf_smoke names under --root)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_poolfeas import common as C
from mlj_poolfeas import bounds as BD
from mlj_poolfeas import registry as RG

P = C.P
KIND = 'pf_analysis'


def load_replays(ids, root, smoke, allow_missing=False):
    out, missing = {}, []
    for i in ids:
        p = C.job_path('replay', i, None, root, smoke)
        if not p.exists():
            missing.append(i); continue
        art = C.load_artifact(p, 'pf_witness_replay')
        if art['config']['idx'] != i:
            raise ValueError(f'{p.name}: idx mismatch')
        out[i] = art
    if missing and not allow_missing:
        raise FileNotFoundError(f'replay artifacts missing for {len(missing)} targets: {missing[:10]}')
    return out, missing


def table(b, reg, reps, sample):
    rows = []
    sel = reg[reg.selected == 1]
    for u in (1.0, 0.4):
        s = f'u{u}'; band = f'u{u}'
        for st in ('WS', 'mix', 'uniform', 'real', 'certfire'):
            g = b[b.stratum == st]
            ur = g[f'unreached_{s}'] == 1
            Ic = ur & (g[f'Icert_{s}'] == 1)
            Id = ur & (g[f'Icert_{s}'] == 0) & (g[f'Ideg_{s}'] == 1)
            R = g[ur & ~Ic & ~Id]
            dom = [i for i in R.idx if i in reps]
            f = [i for i in dom if reps[i]['payload']['bands'][band]['F']]
            row = {'band': u, 'stratum': st, 'n': len(g), 'unreached': int(ur.sum()), 'I_cert': int(Ic.sum()),
                   'I_deg': int(Id.sum()), 'undetermined_R': len(R), 'n_witness_runs_in_R': len(dom), 'F_in_sample': len(f)}
            if st in ('WS', 'real'):
                complete = len(dom) == len(R)
                row.update(design='census', F=len(f) if complete else float('nan'),
                           U=(len(R) - len(f)) if complete else float('nan'), p_F=len(f) / len(dom) if dom else float('nan'),
                           ci_lo=float('nan'), ci_hi=float('nan'), complete=int(complete))
            elif st in ('mix', 'uniform'):
                pu = len(f) / len(dom) if dom else float('nan')
                lo, hi = C.wilson(len(f), len(dom))
                ip = sel.set_index('idx').inclusion_probability
                w = np.array([1 / ip[i] for i in dom]); y = np.array([i in f for i in dom], float)
                hajek = float((w * y).sum() / w.sum()) if len(dom) else float('nan')
                row.update(design='stratified sample', p_F=hajek, p_F_estimator='Hajek (main)',
                           p_F_unweighted=pu, ci_lo=lo, ci_hi=hi,
                           ci_note='Wilson on unweighted counts; approximate (ignores stratification)',
                           F=hajek * len(R), F_lo=lo * len(R), F_hi=hi * len(R), U=(1 - hajek) * len(R),
                           U_lo=(1 - hi) * len(R), U_hi=(1 - lo) * len(R), complete=1)
            else:
                row.update(design='control (5 of 30)', F=len(f), U=float('nan'), p_F=float('nan'),
                           ci_lo=float('nan'), ci_hi=float('nan'), complete=1)
            rows.append(row)
    # u = 0.1 composition
    comp = []
    for st in ('WS', 'mix', 'uniform', 'real', 'certfire'):
        g = b[b.stratum == st]
        ids = [i for i in sel[sel.stratum == st].idx if i in reps]
        Ic = [i for i in ids if int(b.loc[b.idx == i, 'Icert_u0.1'].iloc[0])]
        Id = [i for i in ids if i not in Ic and int(b.loc[b.idx == i, 'Ideg_u0.1'].iloc[0])]
        F = [i for i in ids if reps[i]['payload']['bands']['u0.1']['F']]
        comp.append({'band': 0.1, 'stratum': st, 'pool_n': len(g), 'pool_I_cert': int(g['Icert_u0.1'].sum()),
                     'pool_I_deg_not_cert': int(((g['Icert_u0.1'] == 0) & (g['Ideg_u0.1'] == 1)).sum()),
                     'sample_frame_n_with_replay': len(ids), 'sample_frame_F': len(F), 'sample_frame_I_cert': len(Ic),
                     'sample_frame_I_deg': len(Id), 'sample_frame_U': len(ids) - len(F) - len(Ic) - len(Id),
                     'scope': 'composition of the sampled frame (u=0.4-unreached, not certified at u=1.0; '
                              'census for WS/real), not of the pool'})
    return pd.DataFrame(rows), pd.DataFrame(comp)


def describe(b, reps):
    rows = []
    for i, a in reps.items():
        p = a['payload']
        r = {'idx': i, 'stratum': p['stratum'], 'label': p['label'], 'g0_source': p.get('g0_source', ''),
             'in_R_u1.0': int(b.loc[b.idx == i, 'R_u1.0'].iloc[0]), 'W_best_witness': p['W_best'],
             'binding_best': p['binding_best'], 'w_best_ladder': float(b.loc[b.idx == i, 'w_best_ladder'].iloc[0]),
             'tightest_F': min((v['u'] for v in p['bands'].values() if v['F']), default=float('nan')),
             'n_fallback': sum(int(c['calibration_fallback'] or 0) for c in p['chains']),
             'pilot_uphill_min': min(c['pilot_uphill'] for c in p['chains']),
             'W0': p['chains'][0]['W0']}
        for band in ('u1.0', 'u0.4', 'u0.1'):
            r[f'F_{band}'] = p['bands'][band]['F']; r[f'path_{band}'] = p['bands'][band]['min_path_length']
        for c in p['chains']:
            for f, v in c['best_W_at_frac'].items():
                r[f'c{c["chain"]}_bestW_{f}'] = v
        rows.append(r)
    return pd.DataFrame(rows)


def run(root=C.RES, smoke=False, allow_missing=False, ids=None):
    C.init_oracle()
    shipped = pd.read_csv(C.BOUNDS_CSV)
    fresh, _ = BD.pool_table()
    cols = [c for c in shipped.columns if c.startswith(('cert_', 'b1_u', 'b2_u', 'unreached_'))]
    if not (fresh[cols].astype(int).values == shipped[cols].astype(int).values).all():
        raise ValueError('re-derived B1/B2/certificate flags differ from the shipped bounds table')
    doc = RG.load()
    reg = pd.DataFrame(doc['registry'])
    b = RG.frame_and_labels(fresh)
    b['R_u1.0'] = ((b['unreached_u1.0'] == 1) & (b['Icert_u1.0'] == 0) & (b['Ideg_u1.0'] == 0)).astype(int)
    ids = doc['sample'] if ids is None else ids
    reps, missing = load_replays(ids, root, smoke, allow_missing)
    tab, comp = table(b, reg, reps, doc['sample'])
    desc = describe(b, reps)
    tag = C.SMOKE_TAG if smoke else C.TAG
    pre = Path(root) / f'mlj_pf_{tag}_analysis_t747'
    tab.to_csv(str(pre) + '_table.csv', index=False); comp.to_csv(str(pre) + '_u01.csv', index=False)
    desc.to_csv(str(pre) + '_targets.csv', index=False)
    U = desc[(desc['F_u1.0'] == 0) & (desc['in_R_u1.0'] == 1)] if len(desc) else desc
    summary = {'n_replays': len(reps), 'missing': missing, 'oracle_note': C.ORACLE_NOTE,
               'U_scope': 'R at u=1.0 (unreached, not I_cert, not I_deg) without a replayed witness',
               'g0_source_counts': desc.g0_source.value_counts().to_dict() if len(desc) else {},
               'U_u1.0_W_best_quantiles': {st: {str(q): float(v) for q, v in g.W_best_witness.quantile([.25, .5, .75]).items()}
                                         for st, g in U.groupby('stratum')},
               'U_u1.0_binding': {f'{a}|{b}': int(v) for (a, b), v in U.groupby(['stratum', 'binding_best']).size().items()},
               'F_u0.1_path_quantiles': {str(q): float(v) for q, v in desc[desc['F_u0.1'] == 1]['path_u0.1'].quantile([.1, .5, .9]).items()} if len(desc) else {},
               'calibration_fallback_chains': int(desc.n_fallback.sum()) if len(desc) else 0}
    cfg = {'analysis_sha256': C.sha256_file(__file__), 'sample_sha256': C.sha256_file(C.SAMPLE_JSON), 'bounds_sha256': C.sha256_file(C.BOUNDS_CSV),
           'replays': {str(i): a['fingerprint'] for i, a in sorted(reps.items())}, 'allow_missing': allow_missing}
    payload = {'table': tab.to_dict(orient='records'), 'u01': comp.to_dict(orient='records'), 'summary': summary,
               'csv_sha256': {x: C.sha256_file(str(pre) + x) for x in ('_table.csv', '_u01.csv', '_targets.csv')}}
    C.write_artifact(str(pre) + '.json', KIND, cfg, payload, smoke=smoke)
    return tab, comp, desc


def pilot_summary(root=C.RES, smoke=False, ids=None):
    """Pilot (chain 0 of the 12 pilot targets): CPU per oracle call, calibration fallback / pilot uphill counts on far
    targets, and whether best W still falls in the last quarter of the budget (saturation). Plan rule R1 input."""
    C.init_oracle()
    doc = RG.load(); ids = doc['pilot'] if ids is None else ids
    rows = []
    for i in ids:
        art = C.load_artifact(C.job_path('w1', i, 0, root, smoke), 'pf_witness_run')
        rec, tm = art['payload']['record'], art['payload']['timing']
        tr = rec['trace']
        def bw(frac):
            kk = frac * (rec['budget'] - rec['pilot_calls'])
            pts = [x for x in tr if x['k'] <= kk]
            return pts[-1]['best_W'] if pts else float('nan')
        rows.append({'idx': i, 'W0': tr[0]['W'], 'W_best': rec['W'], 'oracle_calls': rec['oracle_calls'],
                     'stop': rec['stop_reason'], 'cpu_s': tm['cpu_s'], 'cpu_s_per_call': tm['cpu_s_per_call'],
                     'calibration_fallback': rec['calibration'].get('calibration_fallback'),
                     'pilot_uphill': rec['calibration'].get('pilot_uphill'),
                     'pilot_downhill': rec['calibration'].get('pilot_downhill'),
                     'uphill_acc_first5pct': rec['uphill_acc_rate_first5pct'],
                     'uphill_acc_last5pct': rec['uphill_acc_rate_last5pct'],
                     'bestW_75pct': bw(0.75), 'bestW_100pct': bw(1.0)})
    df = pd.DataFrame(rows)
    per_call = float(df.cpu_s.sum() / df.oracle_calls.sum()) if len(df) else float('nan')
    summ = {'n': len(df), 'cpu_s_per_call': per_call, 'fallback_frac': float(df.calibration_fallback.mean()),
            'late_gain_frac': float((df.bestW_100pct < df.bestW_75pct - 1e-9).mean()),
            'rule_R1_main_cpu_h': per_call * C.BUDGET * 3 * len(doc['sample']) / 3600}
    tag = C.SMOKE_TAG if smoke else C.TAG
    pre = Path(root) / f'mlj_pf_{tag}_pilotsum_t747'
    df.to_csv(str(pre) + '.csv', index=False)
    C.write_artifact(str(pre) + '.json', 'pf_pilotsum', {'ids': list(ids), 'analysis_sha256': C.sha256_file(__file__)},
                     {'rows': rows, 'summary': summ, 'csv_sha256': C.sha256_file(str(pre) + '.csv')}, smoke=smoke)
    return df, summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default=str(C.RES))
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--pilot', action='store_true', help='pilot summary only (R_pf_pilotsum)')
    a = ap.parse_args(argv)
    if a.pilot:
        df, summ = pilot_summary(a.root, a.smoke)
        print(df.to_string(index=False)); print(summ); return
    tab, comp, _ = run(a.root, a.smoke, a.allow_missing)
    pd.set_option('display.width', 250)
    print(tab.to_string(index=False)); print(comp.to_string(index=False))


if __name__ == '__main__':
    sys.exit(main())
