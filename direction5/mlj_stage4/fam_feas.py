"""`fam` feasibility ledger (plan §2.5 'feasibility 장부'). Oracle dense-csrell. A cell = family x construction.

cert      per (construction, seed): weak and strong certificates of every eval target x 12 bands
          (``mlj.cert_recompute.cert_rows``, default tolerance profile; a function of the target vector only).
witness   per (construction in {own, deg}, family, seed in 60000-60009): 2 of the cell's eval targets drawn without
          replacement with ``default_rng(P._ss_int(seed, 953))`` (same draw positions in every cell);
          ``mlj_ops.witness_v2.search_run`` unmodified: 3 SA chains x 2*10^4 oracle calls per target (its own
          proposal uses both rewirings, so the installed generator is irrelevant). Existence rates are compared with
          W-greedy inside the cell only; path lengths are upper bounds. Noised cells have a path by construction and
          are not sampled.
describe  per (construction, seed), one row per cell: eligible / drawn slots, W(G0) summary, share of (target, band)
          pairs the start graph already satisfies, degree-sequence bound (``mlj_poolfeas.bounds.b2_lower_bound`` on
          the start graph's degree sequence vs the target path length; informative for `wsp` only), connectivity /
          repair / Stage-1-connected shares and sweep counts (`own`), edge overlap with the source (`deg`), share of
          reverse swaps inside the one-rewiring support (`n60`), source size statistics. Table `targets` has one row
          per eval target.

CLI (from direction5):
  python -m mlj_stage4.fam_feas witness --start own --family sbm --seed 60000 --seed-registry R \
      --out-prefix results/mlj_s4_r_mlj_s4_famwit_own_sbm_seed60000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj.cert_recompute import cert_rows
from mlj_ops import witness_v2 as WV2               # NOTE: its import calls P.set_oracle('dense'); main() inits after
from mlj_poolfeas import bounds as PFB
from mlj_stage4 import common as C
from mlj_stage4 import fam_bank as FB
from mlj_stage4 import families as FAM
from mlj_stage4 import registry as REG
from mlj_stage4 import starts as ST

P = C.P
ORACLE_MODE = 'dense-csrell'
SALT = REG.SALTS['witness_pick']
WITNESS_STARTS = ('own', 'deg')
N_PICK = 2
BUDGET = 20000


def pick(ids, seed, n=N_PICK):
    rng = np.random.default_rng(P._ss_int(seed, SALT))
    if len(ids) <= n:
        return sorted(ids)
    return sorted(int(ids[j]) for j in rng.choice(len(ids), n, replace=False))


def registry_input(a):
    if a.seed_registry:
        side = REG.load_registry(a.seed_registry)
        if a.seed not in side['groups']['fam'] and a.seed not in side['groups']['dev']:
            raise ValueError(f'seed {a.seed} is not a registered fam seed')
        return [Path(a.seed_registry)]
    if not C.relaxed(a.out_prefix):
        raise ValueError('--seed-registry required')
    return []


def cmd_cert(a):
    ev, erec = FB.load(a.start, 's4feval', a.seed, a.bank_root, a.suffix)
    flat = FB.flat(ev)
    config = {'cmd': 'cert', 'start': a.start, 'seed': a.seed, 'eval_bank': P.bank_digests(flat), 'profile': 'tol'}
    if C.preflight(a.out_prefix, 'mlj_s4_cert', config):
        return
    prof = P.TolProfile()
    rows = [{'start': a.start, 'family': e['target_cost']['family'], **r}
            for e in flat for r in cert_rows(a.seed, e['target_id'], e['target'], prof, 'bank')]
    C.write_artifacts(a.out_prefix, 'mlj_s4_cert', config, {'cert': pd.DataFrame(rows)}, extra_files=a.inputs,
                      metadata={'eval_summary': erec['summary'], 'n_fired': int(sum(r['investigate'] for r in rows))})


def cmd_witness(a):
    if not C.relaxed(a.out_prefix):
        if a.seed not in REG.WITNESS_SEEDS or a.start not in WITNESS_STARTS or (a.budget, a.n_pick) != (BUDGET, N_PICK):
            raise ValueError('witness sample: constructions own / deg, seeds 60000-60009, 2 targets, budget 2*10^4')
    ev, erec = FB.load(a.start, 's4feval', a.seed, a.bank_root, a.suffix)
    ents = ev.get(a.family, [])
    ids = [e['target_id'] for e in ents]
    chosen = pick(ids, a.seed, a.n_pick)
    config = {'cmd': 'witness', 'start': a.start, 'family': a.family, 'seed': a.seed, 'budget': a.budget,
              'runs': list(WV2.RUNS), 'picked': chosen, 'salt': SALT, 'eval_bank': P.bank_digests(ents),
              'witness_v2_sha256': P.file_sha256(Path(WV2.__file__))}
    if C.preflight(a.out_prefix, 'mlj_s4_witness', config):
        return
    reg = [{'start': a.start, 'family': a.family, 'seed': a.seed, 'target_id': t, 'selected': int(t in chosen),
            'population_n': len(ids), 'inclusion_probability': min(1.0, a.n_pick / max(len(ids), 1))} for t in ids]
    runs, bands, recs = [], [], []
    by = {e['target_id']: e for e in ents}
    tm = P.Timer()
    with P.ORACLE.phase('witness'):
        for t in chosen:
            for solver, restart in WV2.RUNS:
                rec = WV2.search_run(by[t], solver, restart, a.seed, a.budget)
                recs.append(rec)
                runs.append({'start': a.start, 'family': a.family,
                             **{k: rec[k] for k in ('solver', 'restart', 'target_id', 'oracle_calls', 'pilot_calls',
                                                    'proposals', 'accepted_main', 'stop_reason', 'W', 'T0', 'T_end')}})
            for b in P.BANDS:
                hits = [r['first_hit'][b] for r in recs if r['target_id'] == t and r['first_hit'][b] is not None]
                bands.append({'start': a.start, 'family': a.family, 'seed': a.seed, 'target_id': t, 'band': b,
                              'witness_found': int(bool(hits)),
                              'path_length_min': min((h['path_length'] for h in hits), default=-1),
                              'note': 'path length is an upper bound; budget calibrated at N=200 WS'})
    cost = tm.read()
    side = Path(a.out_prefix + '_witness.json')
    P.atomic_write_text(side, json.dumps(C.jsonable(recs)))
    C.write_artifacts(a.out_prefix, 'mlj_s4_witness', config,
                      {'runs': pd.DataFrame(runs), 'bands': pd.DataFrame(bands), 'registry': pd.DataFrame(reg)},
                      extra_files=[side, *a.inputs],
                      metadata={'comparison': 'within-cell vs W-greedy only', 'cost': cost,
                                'cpu_s_per_call': cost['cpu_s'] / max(cost['oracle_calls'], 1)})


def cmd_describe(a):
    ev, erec = FB.load(a.start, 's4feval', a.seed, a.bank_root, a.suffix)
    slots = {s['target_id']: s for s in FB.slots_of(a.start, 's4feval', a.seed, a.bank_root, a.suffix)}
    config = {'cmd': 'describe', 'start': a.start, 'seed': a.seed, 'eval_bank': P.bank_digests(FB.flat(ev)),
              'eval_sidecar': erec['sidecar_digest']}
    if C.preflight(a.out_prefix, 'mlj_s4_describe', config):
        return
    eps_l = float(P.base.TOL['avg_path_length'])
    trows, crows = [], []
    for fam, ents in ev.items():
        for e in ents:
            s = slots[e['target_id']]
            G = P.graph_from_record(e['graph'])
            lb = float(PFB.b2_lower_bound([d for _, d in G.degree()]))
            row = {'start': a.start, 'family': fam, 'seed': a.seed, 'target_id': e['target_id'], 'W0': C.w0(e),
                   'g0_connected': int(e['connected']),
                   'n_src': s['n_src'], 'm_src': s['m_src'], 'kbar_src': s['kbar_src'], 'deg_var_src': s['deg_var_src'],
                   'sigma_e2_src': s['sigma_e2_src'], 'g0_n': e['n_nodes'], 'g0_m': e['n_edges'],
                   'g0_source': s.get('g0_source'), 'n_sweeps': s.get('n_sweeps'), 'n_repair': s.get('n_repair'),
                   'stage1_connected': s.get('stage1_connected'), 'edge_overlap': s.get('edge_overlap'),
                   'n_swaps_applied': s.get('n_swaps_applied'), 'one_support_frac': s.get('one_support_frac'),
                   'b2_lower_bound': lb, 'target_ell': e['target']['avg_path_length'],
                   'build_cpu_s': s.get('build_cpu_s'), 'target_digest': s['target_digest'],
                   **{f'target_{k}': e['target'][k] for k in P.KEYS}}
            for b in P.BANDS:
                u = float(b[1:])
                row[f'presat_{b}'] = int(row['W0'] <= u)
                row[f'b2_fires_{b}'] = int(lb > e['target']['avg_path_length'] + u * eps_l)
            trows.append(row)
        t = pd.DataFrame([r for r in trows if r['family'] == fam])
        summ = erec['summary'][fam]
        c = {'start': a.start, 'family': fam, 'seed': a.seed, 'n_eligible': len(ents), 'n_drawn': summ['n_drawn'],
             'exhausted': int(summ['exhausted'])}
        if len(t):
            c.update(W0_median=float(t.W0.median()), W0_mean=float(t.W0.mean()), n_src_mean=float(t.n_src.mean()),
                     n_src_min=int(t.n_src.min()), kbar_src_mean=float(t.kbar_src.mean()),
                     repaired_frac=float((t.g0_source == 'repaired').mean()),
                     stage1_connected_frac=float(pd.to_numeric(t.stage1_connected, errors='coerce').mean()),
                     n_sweeps_mean=float(pd.to_numeric(t.n_sweeps, errors='coerce').mean()),
                     edge_overlap_mean=float(pd.to_numeric(t.edge_overlap, errors='coerce').mean()),
                     one_support_frac_mean=float(pd.to_numeric(t.one_support_frac, errors='coerce').mean()),
                     connected_frac=float(t.g0_connected.mean()),
                     **{f'presat_{b}': float(t[f'presat_{b}'].mean()) for b in P.BANDS},
                     **{f'b2_fires_{b}': float(t[f'b2_fires_{b}'].mean()) for b in P.BANDS})
        crows.append(c)
    C.write_artifacts(a.out_prefix, 'mlj_s4_describe', config,
                      {'describe': pd.DataFrame(crows), 'targets': pd.DataFrame(trows)}, extra_files=a.inputs,
                      metadata={'eval_summary': erec['summary'], 'stage_caps': ST.STAGE_CAPS})


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('cert', 'witness', 'describe'):
        s = sub.add_parser(name)
        s.add_argument('--start', required=True, choices=ST.STARTS); s.add_argument('--seed', type=int, required=True)
        s.add_argument('--out-prefix', required=True); s.add_argument('--bank-root', default=C.BANK_ROOT)
        s.add_argument('--suffix', default=''); s.add_argument('--seed-registry')
    w = sub.choices['witness']
    w.add_argument('--family', required=True, choices=FAM.FAMILIES)
    w.add_argument('--budget', type=int, default=BUDGET); w.add_argument('--n-pick', type=int, default=N_PICK)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(ORACLE_MODE, 'one')                  # AFTER the witness_v2 import (it installs plain dense at import)
    P.setup_logging()
    C.guard(a.seed, a.out_prefix)
    C.fixed(a.out_prefix, suffix=(a.suffix, ''))
    a.inputs = registry_input(a)
    {'cert': cmd_cert, 'witness': cmd_witness, 'describe': cmd_describe}[a.cmd](a)
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
