"""Connected start graphs with the ORIGINAL degree sequence (review B-1; plan "개정 1113" §A).

For pool target idx: Stage 1 is re-run exactly as SwapEnv._start(0) does (degseq.stage1_graph: random.seed(0),
np.random.seed(0), Stage1DegreeSequence(make_spec(t))). Stages 2-6 (base.STAGE_CLASSES with base.STAGE_CFG, as in
SwapEnv._start) are then applied to a COPY of that Stage-1 graph, repeated (global RNG continuing, Stage 1 never re-run
or re-seeded) until the result is connected, at most MAX_ATTEMPTS times. Every stage is degree-preserving, so the G0
has the per-node degree sequence of the original exp_d5_51 instance; this is asserted against the shipped Stage-1
manifest (degseq_747.json) and against the Stage-1 graph of this process. (Same code path as SwapEnv._start; no claim
that the G0 edge law equals the original one.)
FALLBACK (code review MJ1): if none of the MAX_ATTEMPTS sweeps is connected, the Stage-1 graph itself is used as G0
(connected for all 747 targets, same per-node degree sequence) and recorded as g0_source = 'stage1_fallback'
(otherwise 'forward_sweep'). F is an existence claim over the degree sequence, so its definition does not depend on
which connected G0 is used; only search efficiency may differ (reported per target).

Entry: mlj.protocol.make_entry format (graph insertion order, sha1, degree sequence, post-build RNG states,
entry_digest), seed = PF_SEED (witness_v2.rescore requires rec.seed == entry.seed), split 'pf', target_id = pool idx,
warm_seed = 0, rng_design 'pf-seed0-v1' (P.validate_entry then skips the mixed-v1 derived-seed check). Stored as a
sealed PF artifact results/g0bank_r_mlj_pf/g0bank_r_mlj_pf_t<idx>.json with the attempt log and g0_source.

CLI (from direction5): python -m mlj_poolfeas.bank --idx 12 [--root DIR --smoke]
"""
from __future__ import annotations

import argparse
import random
import sys
import time

import networkx as nx
import numpy as np

from mlj_poolfeas import common as C
from mlj_poolfeas import degseq as DS

P = C.P
base = C.base
KIND = 'pf_bank'
_SKEY = None


def _stage_key(cls):
    from chdgn.stages import (Stage2Clustering, Stage3PathLength, Stage4Community, Stage5SpectralGap,
                              Stage6Assortativity)
    return {Stage2Clustering: 'stage2', Stage3PathLength: 'stage3', Stage4Community: 'stage4',
            Stage5SpectralGap: 'stage5', Stage6Assortativity: 'stage6'}.get(cls, '')


def forward_sweep(spec, G):
    """Stages 2-6 exactly as in base.SwapEnv._start (same classes, same STAGE_CFG lookup)."""
    for StageCls in base.STAGE_CLASSES:
        G = StageCls(spec, **base.STAGE_CFG.get(_stage_key(StageCls), {}), verbose=False).run(G)
    return G


FALLBACK_RULE = 'after max_attempts disconnected sweeps: G0 = connected Stage-1 graph (g0_source=stage1_fallback)'


def _sweep_connected(H):          # separate hook so the fallback path can be unit-tested
    return nx.is_connected(H)


def config_for(idx, ref_row):
    return {'idx': int(idx), 'seed': C.PF_SEED, 'warm_seed': C.WARM_SEED, 'max_attempts': C.MAX_ATTEMPTS,
            'fallback_rule': FALLBACK_RULE,
            'rng_design': C.RNG_DESIGN, 'stage1_degseq_sha1': ref_row['degseq_sha1'],
            'degseq_manifest_sha256': C.sha256_file(C.DEGSEQ_MANIFEST), 'stage_cfg': C.jsonable(base.STAGE_CFG),
            'N': base.N_NODES, 'kbar': base.AVG_DEG}


def build(idx, root=C.RES, smoke=False, max_attempts=C.MAX_ATTEMPTS):
    C.require_dense()
    pool = C.load_pool(); row = pool.iloc[idx]
    man = DS.load_manifest(); ref = man['rows'][idx]
    if ref['idx'] != idx:
        raise ValueError('manifest order')
    cfg = config_for(idx, ref)
    path = C.bank_path(idx, root, smoke)
    done = C.done_or_none(path, KIND, cfg)
    if done is not None:
        return done
    t = C.target_of(row)
    t0, c0 = time.time(), time.process_time()
    spec, G1 = DS.stage1_graph(t)
    ds1 = DS.degseq_of(G1)
    if DS.degseq_hash(ds1) != ref['degseq_sha1']:
        raise RuntimeError(f't{idx}: Stage-1 degree sequence differs from the shipped manifest (environment drift?)')
    log = []
    G = None
    for att in range(max_attempts):
        ta = time.time()
        H = forward_sweep(spec, G1.copy())
        conn = _sweep_connected(H)
        if DS.degseq_of(H) != ds1:
            raise RuntimeError(f't{idx} attempt {att}: forward sweep changed the degree sequence')
        log.append({'attempt': att, 'connected': bool(conn), 'wall_s': round(time.time() - ta, 2),
                    'n_components': nx.number_connected_components(H)})
        if conn:
            G = H; break
    g0_source = 'forward_sweep'
    if G is None:
        if not nx.is_connected(G1):
            raise RuntimeError(f't{idx}: Stage-1 graph disconnected; no fallback G0 (never observed in the 747 pool)')
        G = G1.copy(); g0_source = 'stage1_fallback'
    rec = P.graph_to_record(G)
    entry = P.make_entry(C.PF_SEED, C.SPLIT, idx, t, C.WARM_SEED, rec, P.py_state_to_json(random.getstate()),
                         P.np_state_to_json(np.random.get_state()), rng_design=C.RNG_DESIGN,
                         target_seed_derived=None)
    entry['build_wall_s'] = round(time.time() - t0, 2); entry['build_cpu_s'] = round(time.process_time() - c0, 2)
    P.validate_entry(entry, 'pf_bank')
    if DS.degseq_of(G) != ds1 or not nx.is_connected(G):
        raise RuntimeError(f't{idx}: G0 check failed')
    payload = {'entry': entry, 'attempts': log, 'n_attempts': len(log), 'connected': True, 'g0_source': g0_source,
               'source': row.source, 'stratum': C.STRATUM[row.source], 'label': str(row.label),
               'stage1_degseq_sha1': ref['degseq_sha1'], 'build_wall_s': round(time.time() - t0, 2),
               'build_cpu_s': round(time.process_time() - c0, 2)}
    C.write_artifact(path, KIND, cfg, payload, smoke=smoke)
    return C.load_artifact(path, KIND)


def load_entry(idx, root=C.RES, smoke=False):
    """Validated entry (always connected: forward sweep or Stage-1 fallback). Checks the degree sequence again."""
    C.require_dense()
    man = DS.load_manifest(); ref = man['rows'][idx]
    art = C.load_artifact(C.bank_path(idx, root, smoke), KIND, config_for(idx, ref))
    e = art['payload']['entry']
    if e is None or art['payload'].get('g0_source') not in ('forward_sweep', 'stage1_fallback'):
        raise ValueError(f't{idx}: bank artifact without a connected G0')
    P.validate_entry(e, 'pf_load')
    if e['seed'] != C.PF_SEED or e['target_id'] != idx or e['split'] != C.SPLIT or e['rng_design'] != C.RNG_DESIGN:
        raise ValueError(f't{idx}: entry attribution mismatch')
    pool = C.load_pool()
    if e['target'] != C.target_of(pool.iloc[idx]):
        raise ValueError(f't{idx}: entry target differs from the pool CSV')
    G = P.graph_from_record(e['graph'])
    if DS.degseq_hash(DS.degseq_of(G)) != ref['degseq_sha1'] or not nx.is_connected(G):
        raise ValueError(f't{idx}: stored G0 degree sequence / connectivity check failed')
    return e, art


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--idx', type=int, required=True)
    ap.add_argument('--root', default=str(C.RES))
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(argv)
    C.init_oracle()
    art = build(a.idx, a.root, a.smoke)
    p = art['payload']
    print(f"t{a.idx} {p['stratum']}/{p['label']}: g0_source={p['g0_source']} attempts={p['n_attempts']} "
          f"wall={p['build_wall_s']}s")


if __name__ == '__main__':
    sys.exit(main())
