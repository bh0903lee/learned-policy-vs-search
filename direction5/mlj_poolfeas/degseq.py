"""Generate the degree sequences of the pool targets."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time

import networkx as nx
import numpy as np

from mlj_poolfeas import common as C

base = C.base
from chdgn.stages.stage1_degree import Stage1DegreeSequence


def stage1_graph(target, warm_seed=C.WARM_SEED):
    spec = base.make_spec(target)
    random.seed(warm_seed); np.random.seed(warm_seed)
    return spec, Stage1DegreeSequence(spec, verbose=False).run()


def degseq_of(G):
    return [int(G.degree(u)) for u in sorted(G.nodes())]


def degseq_hash(ds):
    return hashlib.sha1(json.dumps(list(map(int, ds))).encode()).hexdigest()


def multiset_hash(ds):
    return degseq_hash(sorted(map(int, ds), reverse=True))


def branch_of(target):
    return 'ER' if not (target['clustering'] is not None and target['clustering'] > 0.12) else 'WS'


def compute_all(pool=None, rounded=False):
    pool = C.load_pool() if pool is None else pool
    rows = []
    for _, r in pool.iterrows():
        t = C.target_of(r)
        if rounded:
            t = {k: round(v, 5) for k, v in t.items()}
        _, G = stage1_graph(t)
        ds = degseq_of(G)
        rows.append({'idx': int(r.idx), 'source': r.source, 'label': str(r.label), 'branch': branch_of(t),
                     'n': G.number_of_nodes(), 'm': G.number_of_edges(), 'stage1_connected': bool(nx.is_connected(G)),
                     'degseq': ds, 'degseq_sha1': degseq_hash(ds), 'multiset_sha1': multiset_hash(ds)})
    return rows


def build(out=C.DEGSEQ_MANIFEST):
    t0 = time.time()
    rows = compute_all()
    rnd = compute_all(rounded=True)
    diff_round = [a['idx'] for a, b in zip(rows, rnd) if a['degseq_sha1'] != b['degseq_sha1']]
    man = {'what': 'Stage-1 per-node degree sequences of the 747 exp_d5_51 pool targets (seed 0, N=200, <k>=6)',
           'pool_csv_sha256': C.sha256_file(C.POOL_CSV), 'raw_csv_sha256': C.sha256_file(C.RAW_CSV),
           'stage1_sha256': C.sha256_file(C.D5.parent / 'src/chdgn/stages/stage1_degree.py'),
           'exp30_sha256': C.sha256_file(C.D5.parent / 'poc/exp30_ablation.py'),
           'env': C.env_versions(), 'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'secs': round(time.time() - t0, 1),
           'n_distinct_degseq': len({r['degseq_sha1'] for r in rows}),
           'n_distinct_multiset': len({r['multiset_sha1'] for r in rows}),
           'idx_differing_if_targets_rounded_5dp': diff_round,
           'rows': rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    P = C.P
    P.atomic_write_text(out, json.dumps(man))
    return man


def load_manifest(path=C.DEGSEQ_MANIFEST):
    man = json.loads(path.read_text())
    if man['pool_csv_sha256'] != C.sha256_file(C.POOL_CSV):
        raise ValueError('degree-sequence manifest belongs to another pool CSV')
    for r in man['rows']:
        if degseq_hash(r['degseq']) != r['degseq_sha1']:
            raise ValueError(f'manifest row {r["idx"]}: degree-sequence hash mismatch')
    return man


def verify(out, ref=C.DEGSEQ_MANIFEST, smoke=False):
    C.init_oracle()
    man = load_manifest(ref)
    rows = compute_all()
    mism = [a['idx'] for a, b in zip(rows, man['rows']) if a['degseq_sha1'] != b['degseq_sha1'] or a['idx'] != b['idx']]
    payload = {'n': len(rows), 'mismatch_idx': mism, 'passed': not mism, 'reference_sha256': C.sha256_file(ref),
               'env_here': C.env_versions(), 'env_reference': man['env'],
               'stage1_sha256_here': C.sha256_file(C.D5.parent / 'src/chdgn/stages/stage1_degree.py'),
               'stage1_sha256_reference': man['stage1_sha256']}
    C.write_artifact(out, 'pf_degcheck', {'reference_sha256': C.sha256_file(ref)}, payload, smoke=smoke)
    if mism:
        raise SystemExit(f'degree sequences differ from the reference at {len(mism)} targets: {mism[:20]}')
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['build', 'verify'])
    ap.add_argument('--out')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args(argv)
    if a.action == 'build':
        man = build()
        print(f"{len(man['rows'])} targets; distinct degree sequences {man['n_distinct_degseq']} "
              f"(multisets {man['n_distinct_multiset']}); rounding changes {len(man['idx_differing_if_targets_rounded_5dp'])}; "
              f"{man['secs']} s")
    else:
        p = verify(a.out, smoke=a.smoke)
        print(f"degcheck passed={p['passed']} n={p['n']}")


if __name__ == '__main__':
    sys.exit(main())
