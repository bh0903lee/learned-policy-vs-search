"""Degree-sequence conditions and certificates for the pool targets."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np

from mlj_poolfeas import common as C

P = C.P
EPS = C.TOL


def r_of_S(S, deg):
    deg = np.asarray(deg, float); m = deg.sum() / 2
    mu = (deg ** 2).sum() / (2 * m); s3 = (deg ** 3).sum() / (2 * m)
    den = s3 - mu ** 2
    return (S / m - mu ** 2) / den


def b1_range(deg):
    import scipy.sparse as sp
    from scipy.optimize import linprog
    deg = np.asarray(deg, int)
    if deg.min() == deg.max():
        return float('nan'), float('nan')
    N = len(deg); I, J = np.triu_indices(N, 1); w = (deg[I] * deg[J]).astype(float)
    nv = len(I)
    A = sp.csr_matrix((np.ones(2 * nv), (np.concatenate([I, J]), np.concatenate([np.arange(nv)] * 2))), shape=(N, nv))
    out = []
    for sgn in (1.0, -1.0):
        res = linprog(sgn * w, A_eq=A, b_eq=deg.astype(float), bounds=(0, 1), method='highs')
        if res.status != 0:
            raise RuntimeError(f'B1 LP failed: {res.message}')
        out.append(sgn * res.fun)
    Smin, Smax = out
    tol = 1e-6 * max(1.0, abs(Smax))
    return float(r_of_S(Smin - tol, deg)), float(r_of_S(Smax + tol, deg))


def b1_fires(r_star, rmin, rmax, u):
    if math.isnan(rmin):
        return False
    e = EPS['assortativity']
    return bool(r_star - u * e > rmax or r_star + u * e < rmin)


def b2_lower_bound(deg):
    deg = np.asarray(deg, int); N = len(deg)
    if N < 2:
        return 0.0
    if deg.min() < 1:
        return float('inf')
    vals = np.sort(np.maximum(deg - 1, 0))[::-1]
    total = 0.0
    for dv in sorted(set(deg.tolist())):
        cnt = int((deg == dv).sum())
        a = list(vals); a.remove(max(dv - 1, 0))
        cs = np.concatenate([[0], np.cumsum(a)])
        F = lambda x: int(cs[min(int(x), N - 1)])
        c, b, s = 1, int(dv), 0
        s += N - c
        while c < N:
            if b == 0:
                return float('inf')
            c = min(N, c + b)
            s += N - c
            b = F(b)
        total += cnt * s
    return total / (N * (N - 1))


def b2_fires(ell_star, lb, u):
    return bool(lb > ell_star + u * EPS['avg_path_length'])


def cert(t, u):
    from mlj.cert_recompute import cert_rows
    rows = {r['u']: r for r in cert_rows(C.PF_SEED, -1, t, P.TolProfile(), 'pool')}
    if u in rows:
        r = rows[u]; return bool(r['fire_strong']), bool(r['fire_weak'])
    raise KeyError(u)


def pool_table(degman=None):
    import pandas as pd
    from mlj_poolfeas import degseq as DS
    man = DS.load_manifest() if degman is None else degman
    pool = C.load_pool()
    cache = {}
    rows = []
    t0 = time.time()
    for (_, p), d in zip(pool.iterrows(), man['rows']):
        if int(p.idx) != d['idx']:
            raise ValueError('degree manifest order mismatch')
        h = d['multiset_sha1']
        if h not in cache:
            ts = time.time(); rmin, rmax = b1_range(d['degseq']); tl = time.time() - ts
            cache[h] = (rmin, rmax, b2_lower_bound(d['degseq']), tl)
        rmin, rmax, lb, tl = cache[h]
        t = C.target_of(p)
        row = {'idx': int(p.idx), 'source': p.source, 'stratum': C.STRATUM[p.source], 'label': str(p.label),
               'degseq_sha1': d['degseq_sha1'], 'multiset_sha1': h, 'branch': d['branch'],
               'dmin': min(d['degseq']), 'dmax': max(d['degseq']), 'stage1_connected': d['stage1_connected'],
               'r_star': t['assortativity'], 'ell_star': t['avg_path_length'], 'r_min_lp': rmin, 'r_max_lp': rmax,
               'ell_lb_b2': lb, 'w_best_ladder': float(p.w_best_ladder), 'binding_ladder': p.binding_ladder}
        for u in C.REPORT_BANDS:
            s = f'u{u}'
            fs, fw = cert(t, u)
            row[f'cert_strong_{s}'] = int(fs); row[f'cert_weak_{s}'] = int(fw)
            row[f'b1_{s}'] = int(b1_fires(t['assortativity'], rmin, rmax, u))
            row[f'b2_{s}'] = int(b2_fires(t['avg_path_length'], lb, u))
            row[f'unreached_{s}'] = int(float(p.w_best_ladder) > u) if u >= 0.4 else -1
        row['b1_slack_u1.0'] = (min(rmax - (t['assortativity'] - EPS['assortativity']),
                                    (t['assortativity'] + EPS['assortativity']) - rmin)
                                if not math.isnan(rmin) else float('nan'))
        row['b2_slack_u1.0'] = t['avg_path_length'] + EPS['avg_path_length'] - lb
        rows.append(row)
    df = pd.DataFrame(rows)
    meta = {'n_targets': len(df), 'n_distinct_multisets': len(cache), 'secs': round(time.time() - t0, 1),
            'lp_secs_median': float(np.median([v[3] for v in cache.values()]))}
    return df, meta


def summarize(df):
    out = []
    for u in C.REPORT_BANDS:
        s = f'u{u}'
        for st, g in list(df.groupby('stratum')) + [('all', df)]:
            row = {'band': u, 'stratum': st, 'n': len(g), 'cert_strong': int(g[f'cert_strong_{s}'].sum()),
                   'b1': int(g[f'b1_{s}'].sum()), 'b2': int(g[f'b2_{s}'].sum()),
                   'b2_not_cert': int(((g[f'b2_{s}'] == 1) & (g[f'cert_strong_{s}'] == 0)).sum())}
            if u >= 0.4:
                ur = g[f'unreached_{s}'] == 1
                row.update(unreached=int(ur.sum()), unreached_cert_strong=int((ur & (g[f'cert_strong_{s}'] == 1)).sum()),
                           unreached_b2=int((ur & (g[f'b2_{s}'] == 1)).sum()),
                           unreached_b2_not_cert=int((ur & (g[f'b2_{s}'] == 1) & (g[f'cert_strong_{s}'] == 0)).sum()),
                           reached_b2=int((~ur & (g[f'b2_{s}'] == 1)).sum()))
            out.append(row)
    import pandas as pd
    return pd.DataFrame(out)


def verify_atlas():
    import networkx as nx
    groups = {}
    for G in nx.graph_atlas_g():
        n = G.number_of_nodes()
        if n < 2 or G.number_of_edges() == 0:
            continue
        ds = tuple(sorted((d for _, d in G.degree()), reverse=True))
        g = groups.setdefault(ds, {'ell': [], 'r': []})
        if nx.is_connected(G):
            g['ell'].append(nx.average_shortest_path_length(G))
        if len(set(ds)) > 1 and min(ds) > 0:
            try:
                r = nx.degree_assortativity_coefficient(G)
                if np.isfinite(r):
                    g['r'].append(r)
            except Exception:
                pass
    viol_b2, viol_b1, tight_b2, n_b2, n_b1, worst_b2, worst_b1 = [], [], 0, 0, 0, 0.0, 0.0
    for ds, g in groups.items():
        if g['ell']:
            lb = b2_lower_bound(ds); n_b2 += 1
            mn = min(g['ell'])
            if lb > mn + 1e-12:
                viol_b2.append((ds, lb, mn))
            tight_b2 += int(abs(lb - mn) < 1e-12); worst_b2 = max(worst_b2, lb - mn)
        if g['r'] and min(ds) > 0 and len(set(ds)) > 1:
            rmin, rmax = b1_range(list(ds)); n_b1 += 1
            if min(g['r']) < rmin - 1e-9 or max(g['r']) > rmax + 1e-9:
                viol_b1.append((ds, rmin, rmax, min(g['r']), max(g['r'])))
            worst_b1 = max(worst_b1, rmin - min(g['r']), max(g['r']) - rmax)
    return {'atlas_degree_multisets_connected': n_b2, 'b2_violations': len(viol_b2), 'b2_tight': tight_b2,
            'b2_max_lb_minus_min_ell': worst_b2, 'b2_violation_examples': viol_b2[:5],
            'atlas_degree_multisets_b1': n_b1, 'b1_violations': len(viol_b1), 'b1_max_excess': worst_b1,
            'b1_violation_examples': viol_b1[:5]}


def random_graphs(n_graphs, seed=7, b1_every=10):
    import networkx as nx
    rng = np.random.default_rng(seed)
    v2 = v1 = n2 = n1 = 0; min_slack2 = min_slack1 = float('inf')
    for i in range(n_graphs):
        N = int(rng.integers(50, 201)); kind = i % 5; s = int(rng.integers(1 << 30))
        if kind == 0:
            G = nx.gnm_random_graph(N, int(N * rng.uniform(1.5, 5)), seed=s)
        elif kind == 1:
            G = nx.watts_strogatz_graph(N, int(rng.choice([4, 6, 8, 10])), float(rng.uniform(0, 1)), seed=s)
        elif kind == 2:
            G = nx.barabasi_albert_graph(N, int(rng.integers(1, 6)), seed=s)
        elif kind == 3:
            k = int(rng.integers(2, 6)); sizes = [N // k] * k; sizes[0] += N - sum(sizes)
            pin, pout = float(rng.uniform(0.05, 0.3)), float(rng.uniform(0.001, 0.02))
            G = nx.stochastic_block_model(sizes, [[pin if a == b else pout for b in range(k)] for a in range(k)], seed=s)
        else:
            seq = np.clip(np.round(rng.pareto(1.5, N) + 1).astype(int), 1, N // 3)
            if seq.sum() % 2: seq[0] += 1
            G = nx.Graph(nx.configuration_model(seq.tolist(), seed=s)); G.remove_edges_from(nx.selfloop_edges(G))
        if G.number_of_edges() == 0:
            continue
        if nx.is_connected(G):
            n2 += 1
            lb = b2_lower_bound([d for _, d in G.degree()]); ell = nx.average_shortest_path_length(G)
            v2 += int(lb > ell + 1e-12); min_slack2 = min(min_slack2, ell - lb)
        if i % b1_every == 0:
            d = [x for _, x in G.degree()]
            if len(set(d)) > 1:
                rmin, rmax = b1_range(d); r = nx.degree_assortativity_coefficient(G); n1 += 1
                v1 += int(r < rmin - 1e-9 or r > rmax + 1e-9); min_slack1 = min(min_slack1, r - rmin, rmax - r)
    return {'random_graphs': n_graphs, 'b2_checked_connected': n2, 'b2_violations': v2, 'b2_min_slack': min_slack2,
            'b1_checked': n1, 'b1_violations': v1, 'b1_min_slack': min_slack1}


def r_formula_check(n=200, seed=3):
    import networkx as nx
    rng = np.random.default_rng(seed); worst = 0.0
    for i in range(n):
        G = nx.gnm_random_graph(int(rng.integers(30, 120)), int(rng.integers(60, 400)), seed=int(rng.integers(1 << 30)))
        d = dict(G.degree()); deg = np.array([d[u] for u in G.nodes()])
        if G.number_of_edges() == 0 or len(set(deg)) == 1:
            continue
        S = sum(d[a] * d[b] for a, b in G.edges())
        nz = deg[deg > 0]
        worst = max(worst, abs(r_of_S(S, nz) - nx.degree_assortativity_coefficient(G)))
    return {'r_formula_max_abs_err': worst}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['pool', 'verify'])
    ap.add_argument('--n-random', type=int, default=10000)
    a = ap.parse_args(argv)
    C.init_oracle()
    C.LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    if a.action == 'pool':
        df, meta = pool_table()
        df.to_csv(C.BOUNDS_CSV, index=False)
        summ = summarize(df); summ.to_csv(C.LOCAL_OUT / 'bounds_summary.csv', index=False)
        meta.update(pf_source=C.source_digest(), code=P.code_version(), reused=C.reused_digests(),
                    inputs=C.input_digests(), degseq_manifest_sha256=C.sha256_file(C.DEGSEQ_MANIFEST),
                    bounds_csv_sha256=C.sha256_file(C.BOUNDS_CSV), env=C.env_versions())
        P.atomic_write_text(C.LOCAL_OUT / 'bounds_meta.json', json.dumps(meta, indent=1))
        print(summ.to_string(index=False)); print(meta)
    else:
        t0 = time.time()
        out = {'atlas': verify_atlas(), 'random': random_graphs(a.n_random), 'r_formula': r_formula_check(),
               'pf_source': C.source_digest(), 'env': C.env_versions()}
        out['secs'] = round(time.time() - t0, 1)
        out['passed'] = (out['atlas']['b2_violations'] == 0 and out['atlas']['b1_violations'] == 0
                         and out['random']['b2_violations'] == 0 and out['random']['b1_violations'] == 0
                         and out['r_formula']['r_formula_max_abs_err'] < 1e-9)
        P.atomic_write_text(C.LOCAL_OUT / 'bounds_verify.json', json.dumps(C.jsonable(out), indent=1))
        print(json.dumps(C.jsonable(out), indent=1))


if __name__ == '__main__':
    sys.exit(main())
