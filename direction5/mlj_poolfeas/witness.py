"""Witness chains (one job per target x chain) and replay in a separate process (plan "개정 1113" §C).

run     mlj_ops.witness_v2.search_run(entry, 'SA', restart=chain, seed=PF_SEED, budget) imported UNMODIFIED (same
        proposal law -- uniform ordered edge pair, random orientations, both rewirings of an edge pair; connectivity
        rejection; per-run calibration; decile restart-to-best; stop at W <= 0.1 or budget). The record (best graph,
        first hit per band with graph and swap path, trace, calibration) is stored in a sealed PF artifact
        results/mlj_pf_r_mlj_pf_w1_t<idx>_c<chain>.json. A RunAborted partial record is saved to ..._failure.json.
replay  run in its OWN process after the three chains: witness_v2.rescore on every chain record against the bank
        entry (path replay from G0 with legality + connectivity checks, graph hash, degree sequence, connectivity,
        oracle re-score, W <= u for each first hit, counter consistency). Labels per band: F iff some chain's replayed
        first hit exists. INTEGRITY (stop, write ..._failure.json, exit 1): F at a band where the sharper or weaker
        certificate fires, or where B1 / B2 fires on the entry's degree sequence (recomputed here from the stored G0,
        not read from a table). Output results/mlj_pf_r_mlj_pf_replay_t<idx>.json.

CLI (from direction5):
  python -m mlj_poolfeas.witness run --idx 12 --chain 0 [--budget 20000 --root DIR --smoke]
  python -m mlj_poolfeas.witness replay --idx 12 [--budget 20000 --root DIR --smoke]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from mlj_ops import witness_v2 as WV2          # installs the dense oracle at import; init_oracle() re-checks

from mlj_poolfeas import common as C
from mlj_poolfeas import bank as BK
from mlj_poolfeas import bounds as BD

P = C.P
KIND_RUN = 'pf_witness_run'
KIND_REPLAY = 'pf_witness_replay'


def run_config(idx, chain, budget, entry):
    return {'idx': int(idx), 'chain': int(chain), 'solver': 'SA', 'seed': C.PF_SEED, 'budget': int(budget),
            'entry_digest': entry['entry_digest'], 'g0_sha1': entry['g0_sha1'],
            'witness_v2_sha256': C.sha256_file(Path(WV2.__file__)), 'runs_def': [list(x) for x in WV2.RUNS]}


def run(idx, chain, budget=C.BUDGET, root=C.RES, smoke=False):
    if chain not in C.CHAINS:
        raise ValueError('chain must be 0, 1 or 2 (witness_v2.RUNS)')
    if not smoke and budget != C.BUDGET:
        raise ValueError('the per-chain budget is fixed by the plan (2*10^4); other budgets only with --smoke')
    entry, _ = BK.load_entry(idx, root, smoke)
    cfg = run_config(idx, chain, budget, entry)
    path = C.job_path('w1', idx, chain, root, smoke)
    if C.done_or_none(path, KIND_RUN, cfg) is not None:
        print(f'{path.name}: complete, skipped'); return path
    t0, c0 = time.time(), time.process_time()
    try:
        rec = WV2.search_run(entry, 'SA', chain, C.PF_SEED, budget)
    except WV2.RunAborted as ab:
        P.atomic_write_text(Path(str(path)[:-5] + '_failure.json'),
                            json.dumps(C.jsonable({'stage': 'search', 'record': ab.partial, 'config': cfg})))
        raise ab.cause
    timing = {'wall_s': round(time.time() - t0, 2), 'cpu_s': round(time.process_time() - c0, 2),
              'cpu_s_per_call': (time.process_time() - c0) / max(1, rec['oracle_calls'])}
    C.write_artifact(path, KIND_RUN, cfg, {'record': rec, 'timing': timing}, smoke=smoke)
    print(f"t{idx} c{chain}: W0={rec['trace'][0]['W']:.3f} W_best={rec['W']:.3f} calls={rec['oracle_calls']} "
          f"stop={rec['stop_reason']} fallback={rec['calibration'].get('calibration_fallback')} "
          f"cpu/call={timing['cpu_s_per_call']:.4f}s")
    return path


def deg_flags(entry):
    """B1 / B2 / certificate flags recomputed from the stored entry (degree sequence of G0, target)."""
    G = P.graph_from_record(entry['graph'])
    deg = [G.degree(u) for u in sorted(G.nodes())]
    rmin, rmax = BD.b1_range(deg); lb = BD.b2_lower_bound(deg)
    t = entry['target']; out = {}
    from mlj.cert_recompute import cert_rows
    for c in cert_rows(C.PF_SEED, entry['target_id'], t, P.TolProfile(), 'pf_entry'):
        u = c['u']
        out[c['band']] = {'cert_strong': int(c['fire_strong']), 'cert_weak': int(c['fire_weak']),
                          'b1': int(BD.b1_fires(t['assortativity'], rmin, rmax, u)),
                          'b2': int(BD.b2_fires(t['avg_path_length'], lb, u))}
    return out, {'r_min_lp': rmin, 'r_max_lp': rmax, 'ell_lb_b2': lb}


def replay(idx, budget=C.BUDGET, root=C.RES, smoke=False):
    entry, bart = BK.load_entry(idx, root, smoke)
    recs, srcs = [], {}
    for ch in C.CHAINS:
        p = C.job_path('w1', idx, ch, root, smoke)
        art = C.load_artifact(p, KIND_RUN, run_config(idx, ch, budget, entry))
        recs.append(art['payload']['record']); srcs[p.name] = art['fingerprint']
    cfg = {'idx': int(idx), 'budget': int(budget), 'entry_digest': entry['entry_digest'], 'chains': srcs}
    path = C.job_path('replay', idx, None, root, smoke)
    if C.done_or_none(path, KIND_REPLAY, cfg) is not None:
        print(f'{path.name}: complete, skipped'); return path
    t0 = time.time(); o0 = P.ORACLE.total
    for rec in recs:
        try:
            WV2.rescore(entry, rec, budget)
        except Exception as exc:
            P.atomic_write_text(Path(str(path)[:-5] + '_failure.json'), json.dumps(C.jsonable(
                {'stage': 'rescore', 'chain': rec['restart'], 'error': repr(exc), 'traceback': traceback.format_exc()})))
            raise
    flags, bvals = deg_flags(entry)
    bands = {}
    for b in C.BANDS:
        hits = [r for r in recs if r['first_hit'][b] is not None]
        F = bool(hits)
        fl = flags[b]
        if F and (fl['cert_strong'] or fl['cert_weak'] or fl['b1'] or fl['b2']):
            P.atomic_write_text(Path(str(path)[:-5] + '_failure.json'), json.dumps(C.jsonable(
                {'stage': 'integrity', 'band': b, 'flags': fl, 'chains_hit': [r['restart'] for r in hits]})))
            raise SystemExit(f't{idx} {b}: witness AND a fired certificate/necessary condition -> integrity failure')
        bands[b] = {'u': C.BAND_U[b], 'F': int(F), 'n_chains_hit': len(hits), **fl,
                    'min_path_length': min((r['first_hit'][b]['path_length'] for r in hits), default=-1),
                    'min_first_hit_call': min((r['first_hit'][b]['oracle_call'] for r in hits), default=-1)}
    best = min(recs, key=lambda r: r['W'])
    res = dict(zip(C.KEYS, best['residual']))
    chains = [{'chain': r['restart'], 'W_best': r['W'], 'W0': r['trace'][0]['W'], 'oracle_calls': r['oracle_calls'],
               'stop_reason': r['stop_reason'], 'calibration_fallback': r['calibration'].get('calibration_fallback'),
               'pilot_uphill': r['calibration'].get('pilot_uphill'), 'pilot_valid': r['calibration'].get('pilot_valid'),
               'pilot_downhill': r['calibration'].get('pilot_downhill'), 'T0': r['T0'], 'T_end': r['T_end'],
               'uphill_acc_first5pct': r['uphill_acc_rate_first5pct'], 'uphill_acc_last5pct': r['uphill_acc_rate_last5pct'],
               'best_W_at_frac': {str(f): _best_at(r, f) for f in (0.25, 0.5, 0.75, 0.95, 1.0)},
               'best_path_len': len(r['best_path'])} for r in recs]
    payload = {'idx': idx, 'stratum': bart['payload']['stratum'], 'label': bart['payload']['label'],
               'g0_source': bart['payload']['g0_source'], 'oracle_note': C.ORACLE_NOTE,
               'bands': bands, 'W_best': best['W'], 'binding_best': max(res, key=lambda k: abs(res[k])),
               'residual_best': res, 'chains': chains, 'bounds': bvals,
               'rescore_oracle_calls': P.ORACLE.total - o0, 'replay_wall_s': round(time.time() - t0, 2),
               'scope': 'F = a connected graph with the start graph degree sequence satisfies the band (replayed '
                        'uniform-swap path from the stored connected G0); not a claim about the ladder move set'}
    C.write_artifact(path, KIND_REPLAY, cfg, payload, smoke=smoke)
    tight = min((v['u'] for v in bands.values() if v['F']), default=float('nan'))
    print(f't{idx}: replay OK; tightest witnessed band {tight}; W_best {best["W"]:.3f}')
    return path


def _best_at(rec, frac):
    kk = frac * (rec['budget'] - rec['pilot_calls'])
    pts = [x for x in rec['trace'] if x['k'] <= kk]
    return pts[-1]['best_W'] if pts else float('nan')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['run', 'replay'])
    ap.add_argument('--idx', type=int, required=True)
    ap.add_argument('--chain', type=int)
    ap.add_argument('--budget', type=int, default=C.BUDGET)
    ap.add_argument('--root', default=str(C.RES))
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(argv)
    C.init_oracle()
    if a.action == 'run':
        run(a.idx, a.chain, a.budget, a.root, a.smoke)
    else:
        replay(a.idx, a.budget, a.root, a.smoke)


if __name__ == '__main__':
    sys.exit(main())
