"""A7 feasibility and cell description (plan §4.7, §4.9 T-A7-1). Oracle 'dense-csrell'.

cert      per (cell, seed): weak and strong certificates for every eligible a7eval target x 12 bands
          (mlj.cert_recompute.cert_rows imported, default TOL profile). Kind mlj_s3_a7_cert.
witness   per (cell, seed in 50000-50009): 2 targets drawn uniformly WITHOUT replacement among the eligible a7eval
          targets with numpy default_rng(P._ss_int(seed, 951)) (salt 951, same draw positions in every cell);
          mlj_ops.witness_v2.search_run imported unmodified (3 SA runs x budget 2*10^4). Budget and calibration were
          fixed at N = 200: existence rates are compared ONLY within a cell against W-greedy; path lengths are upper
          bounds. Kind mlj_s3_a7_witness (+ _witness.json with every run record).
describe  per (cell, seed): degree heterogeneity (G0 degree variance, edge-perspective sigma_e^2, WS target degree
          variance), W0 and per-band 'G0 already satisfies' fractions, G0 binding metric, step-wise binding shares of
          random / W-greedy / DAgger-tight (traj r_* columns), reach radius R = median |dW| per W-greedy step x T and the
          share of (target, band) with W0 - u <= R, 60/m, training-data volume (BC demo states and expert calls;
          value states, label quantiles and saturation; tight-learner diagnostics; a7a2train eligible / drawn).
          Inputs are the validated arm bundles of the same (cell, seed). Kind mlj_s3_a7_describe.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from mlj.cert_recompute import cert_rows
from mlj_ops import witness_v2 as WV2               # NOTE: its import calls P.set_oracle('dense'); main() re-inits after
from mlj_stage3 import common as C
from mlj_stage3 import regimes as RG
from mlj_stage3 import registry as REG

P = C.P
ORACLE_MODE = 'dense-csrell'
SALT = REG.SALTS['witness_pick']
WITNESS_SEEDS = range(50000, 50010)
N_PICK = 2


def cmd_cert(a):
    ev, erec = RG.load_bank(a.cell, 'a7eval', a.seed, a.bank_root); ev = ev[:a.eval_targets]
    config = {'cell': a.cell, 'seed': a.seed, 'eval_bank': P.bank_digests(ev), 'eval_record': erec, 'profile': 'tol'}
    if C.preflight(a.out_prefix, 'mlj_s3_a7_cert', config):
        return
    prof = P.TolProfile()
    rows = [{'cell': a.cell, **r} for e in ev for r in cert_rows(a.seed, e['target_id'], e['target'], prof, 'bank')]
    C.write_artifacts(a.out_prefix, 'mlj_s3_a7_cert', config,
                      {'cert': pd.DataFrame(rows)}, extra_files=a.inputs, metadata={'eval_record': erec})


def pick(eligible_ids, seed, n=N_PICK):
    rng = np.random.default_rng(P._ss_int(seed, SALT))
    if len(eligible_ids) < n:
        return sorted(eligible_ids)
    return sorted(int(eligible_ids[j]) for j in rng.choice(len(eligible_ids), n, replace=False))


def cmd_witness(a):
    if not a.smoke and a.seed not in WITNESS_SEEDS:
        raise ValueError('witness seeds are 50000-50009')
    ev, erec = RG.load_bank(a.cell, 'a7eval', a.seed, a.bank_root)
    ids = [e['target_id'] for e in ev]
    chosen = pick(ids, a.seed, a.n_pick)
    config = {'cell': a.cell, 'seed': a.seed, 'budget': a.budget, 'runs': list(WV2.RUNS), 'picked': chosen,
              'salt': SALT, 'eval_bank': P.bank_digests(ev), 'eval_record': erec,
              'witness_v2_sha256': P.file_sha256(Path(WV2.__file__))}
    if C.preflight(a.out_prefix, 'mlj_s3_a7_witness', config):
        return
    N, k = RG.cell_of(a.cell)
    reg = [{'cell': a.cell, 'seed': a.seed, 'target_id': t, 'selected': int(t in chosen), 'population_n': len(ids),
            'inclusion_probability': min(1.0, a.n_pick / max(len(ids), 1))} for t in ids]
    runs, bands, recs = [], [], []
    by = {e['target_id']: e for e in ev}
    with RG.cell_context(N, k), P.ORACLE.phase('witness'):
        for t in chosen:
            for solver, restart in WV2.RUNS:
                rec = WV2.search_run(by[t], solver, restart, a.seed, a.budget)
                recs.append(rec)
                runs.append({k2: rec[k2] for k2 in ('solver', 'restart', 'target_id', 'oracle_calls', 'pilot_calls',
                                                    'proposals', 'accepted_main', 'stop_reason', 'W', 'T0', 'T_end')})
            for b in P.BANDS:
                hits = [r['first_hit'][b] for r in recs if r['target_id'] == t and r['first_hit'][b] is not None]
                bands.append({'cell': a.cell, 'seed': a.seed, 'target_id': t, 'band': b, 'witness_found': int(bool(hits)),
                              'path_length_min': min((h['path_length'] for h in hits), default=-1),
                              'note': 'path length is an upper bound; budget calibrated at N=200'})
    side = Path(a.out_prefix + '_witness.json')
    P.atomic_write_text(side, json.dumps(C.jsonable(recs)))
    C.write_artifacts(a.out_prefix, 'mlj_s3_a7_witness', config,
                      {'runs': pd.DataFrame(runs), 'bands': pd.DataFrame(bands), 'registry': pd.DataFrame(reg)},
                      extra_files=[side, *a.inputs], metadata={'eval_record': erec,
                                                                'comparison': 'within-cell vs W-greedy only'})


# ───────────────────────────── describe ─────────────────────────────
def binding_share(traj, T):
    """Share of path steps 1..T (all steps if T is None) on which each metric attains max |r| (ties -> first).
    Review M1: T-scale bundles hold the T_N path; the primary statistic is cut at the fixed edit budget T."""
    t = traj[(traj.row_kind == 'path') & (traj.step >= 1)]
    if T is not None:
        t = t[t.step <= T]
    if t.empty:
        return {}
    R = np.abs(t[[f'r_{k}' for k in P.KEYS]].to_numpy(float))
    idx = R.argmax(axis=1)
    return {f'bind_{k}': float((idx == i).mean()) for i, k in enumerate(P.KEYS)}


def reach_radius(traj, W0, T, cut=True):
    """R = median |dW| per (non-noop) W-greedy step x T over steps 1..T (cut) and the share of (target, band) pairs with
    W0 - u <= R (plan §4.7). With cut=False every stored step is used (T_N version)."""
    tr = traj[traj.row_kind == 'path'].sort_values(['target_id', 'step'])
    if cut:
        tr = tr[tr.step <= T]
    dW = tr.groupby('target_id').W.diff().abs()
    dW = dW[(tr.step >= 1) & (tr.noop == 0)].dropna()
    med = float(dW.median()) if len(dW) else float('nan')
    R = med * T
    pairs = [(w - float(b[1:])) <= R for w in W0 for b in P.BANDS]
    return {'dW_median_wgreedy': med, 'reach_radius_R': R,
            'frac_W0_minus_u_le_R': float(np.mean(pairs)) if pairs else float('nan')}


def arm_frames(bp):
    pre = str(bp)[:-len('_bundle.json')]
    return pd.read_csv(pre + '_traj.csv', low_memory=False), C.read_manifest(bp)[1]


ARM_SPLIT = {'value_fiedler': 'a7train', 'bc': 'a7train', 'bc_tight': 'a7a2train', 'dagger_tight': 'a7a2train'}


def present_arms(arms, cell, seed, bank_root, erec):
    """Arms whose bundle exists; a MISSING bundle is skipped (and recorded) only when the exhaustion rule removed it:
    its training split (a7train for value/BC, a7a2train for the tight arms) or a7eval has no eligible target
    (excluded_cell_seed). Any other missing bundle raises (pre-launch review M3)."""
    keep, excluded = {}, {}
    for arm, path in arms.items():
        if Path(path).exists():
            keep[arm] = path; continue
        reasons = []
        if erec['excluded_cell_seed']:
            reasons.append('a7eval: no eligible target')
        sp = ARM_SPLIT.get(arm)
        if sp:
            try:
                _, rec = RG.load_bank(cell, sp, seed, bank_root)
            except FileNotFoundError:
                rec = None
            if rec is not None and rec['excluded_cell_seed']:
                reasons.append(f'{sp}: no eligible target')
        if not reasons:
            raise FileNotFoundError(f'{path}: arm bundle missing although its populations are non-empty')
        excluded[arm] = '; '.join(reasons) + ' (exhaustion rule)'
    return keep, excluded


def cmd_describe(a):
    N, k = RG.cell_of(a.cell)
    ev, erec = RG.load_bank(a.cell, 'a7eval', a.seed, a.bank_root)
    arms = dict(x.split('=', 1) for x in a.arm_bundle)
    arms, excluded = present_arms(arms, a.cell, a.seed, a.bank_root, erec)
    config = {'cell': a.cell, 'seed': a.seed, 'arms': {x: Path(v).name for x, v in arms.items()},
              'excluded_arms': excluded, 'eval_bank': P.bank_digests(ev), 'T': a.T}
    if C.preflight(a.out_prefix, 'mlj_s3_a7_describe', config):
        return
    for v in arms.values():
        C.validate_any(v)
    m = N * k / 2
    row = {'cell': a.cell, 'N': N, 'kbar': k, 'seed': a.seed, 'n_eligible': len(ev), 'n_drawn': erec['n_drawn'],
           'rejected_ids': json.dumps(erec['rejected_ids']), 'exhausted': int(erec['exhausted']), 'T_over_m': a.T / m,
           'excluded_arms': json.dumps(excluded)}
    if not ev:                                     # a7eval exhausted to 0: nothing to describe (recorded)
        C.write_artifacts(a.out_prefix, 'mlj_s3_a7_describe', config,
                          {'describe': pd.DataFrame([row]), 'steps': pd.DataFrame([])},
                          extra_files=[Path(v) for v in arms.values()] + a.inputs, metadata={'eval_record': erec})
        return
    G0s = [P.graph_from_record(e['graph']) for e in ev]
    st = [RG.deg_stats(G) for G in G0s]
    row.update(g0_deg_var=float(np.mean([s['deg_var'] for s in st])), g0_sigma_e2=float(np.mean([s['sigma_e2'] for s in st])))
    slots = {s['target_id']: s for s in RG.slot_records(a.cell, 'a7eval', a.seed, a.bank_root)}
    row['ws_deg_var'] = float(np.mean([slots[e['target_id']].get('ws_deg_var', np.nan) for e in ev]))
    W0 = np.array([RG.w0(e) for e in ev])
    row.update(W0_median=float(np.median(W0)), W0_mean=float(W0.mean()))
    r0 = np.abs(np.array([e['res0_at_build'] for e in ev], float))
    for i, kk in enumerate(P.KEYS):
        row[f'g0_bind_{kk}'] = float((r0.argmax(axis=1) == i).mean())
    for b in P.BANDS:
        row[f'g0_sat_{b}'] = float((W0 <= float(b[1:])).mean())
    steps = []
    if 'wgreedy' in arms:
        tr, _ = arm_frames(arms['wgreedy'])
        row.update(reach_radius(tr, W0, a.T))
        if (tr.step > a.T).any():                    # T-scale bundle: T_N version as separate columns
            row.update({f'{k}_TN': v for k, v in reach_radius(tr, W0, int(tr.step.max()), cut=False).items()})
    for arm in ('random', 'wgreedy', 'dagger_tight'):
        if arm in arms:
            tr, _ = arm_frames(arms[arm])
            bs = binding_share(tr, a.T)
            row.update({f'{arm}_{x}': v for x, v in bs.items()})
            steps.append({'cell': a.cell, 'seed': a.seed, 'arm': arm, 'T': a.T, **bs})
            if (tr.step > a.T).any():
                bt = binding_share(tr, None)
                row.update({f'{arm}_{x}_TN': v for x, v in bt.items()})
                steps.append({'cell': a.cell, 'seed': a.seed, 'arm': arm, 'T': int(tr.step.max()), **bt})
    for arm in ('value_fiedler', 'bc'):
        if arm in arms:
            _, man = arm_frames(arms[arm])
            td = man['metadata'].get('training_data', {})
            row.update({f'{arm}_{x}': v for x, v in td.items() if isinstance(v, (int, float))})
    for arm in ('bc_tight', 'dagger_tight'):
        if arm in arms:
            _, man = arm_frames(arms[arm])
            row.update({f'{arm}_{x}': v for x, v in man['metadata'].get('diagnostics', {}).items()
                        if isinstance(v, (int, float, bool))})
    C.write_artifacts(a.out_prefix, 'mlj_s3_a7_describe', config,
                      {'describe': pd.DataFrame([row]), 'steps': pd.DataFrame(steps)},
                      extra_files=[Path(v) for v in arms.values()] + a.inputs, metadata={'eval_record': erec})


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('cert', 'witness', 'describe'):
        s = sub.add_parser(name)
        s.add_argument('--cell', required=True, choices=sorted({**RG.CELLS, **RG.E1_CELLS}))
        s.add_argument('--seed', type=int, required=True); s.add_argument('--out-prefix', required=True)
        s.add_argument('--bank-root', default=C.BANK_ROOT); s.add_argument('--seed-registry')
        s.add_argument('--eval-targets', type=int, default=20); s.add_argument('--smoke', action='store_true')
    sub.choices['witness'].add_argument('--budget', type=int, default=20000)
    sub.choices['witness'].add_argument('--n-pick', type=int, default=N_PICK)
    sub.choices['describe'].add_argument('--arm-bundle', action='append', default=[], help='arm=path')
    sub.choices['describe'].add_argument('--T', type=int, default=60)
    return ap


def main(argv=None):
    C.init_oracle(ORACLE_MODE)                 # AFTER the witness_v2 import (it installs plain dense at import time)
    P.setup_logging()
    a = build_parser().parse_args(argv)
    C.guard_smoke(a.seed, min(a.eval_targets, 3) if a.smoke else a.eval_targets, 0, a.smoke, a.out_prefix)
    if a.cmd == 'witness' and not a.smoke and (a.budget, a.n_pick) != (20000, N_PICK):
        raise ValueError('witness budget / sample size are fixed by the plan')
    a.inputs = A7_inputs(a)
    {'cert': cmd_cert, 'witness': cmd_witness, 'describe': cmd_describe}[a.cmd](a)
    C.require_s3_oracle(ORACLE_MODE)


def A7_inputs(a):
    from mlj_stage3 import a7_cells as A7
    return A7.common_inputs(a)


if __name__ == '__main__':
    main()
