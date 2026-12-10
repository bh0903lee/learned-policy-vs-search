"""Degree-sequence necessary conditions (B1, B2) and the target-only certificate (plan "개정 1113" §B).

All statements are for the FIXED-DEGREE problem: the set of connected simple graphs whose per-node degree sequence
equals that of the start graph (labels are irrelevant for the five metrics, so only the degree multiset matters).

B1 (assortativity range; outer bound). With degrees fixed, r = (S/m - mu^2)/(s3 - mu^2), S = sum_{ij in E} d_i d_j,
   mu = sum d^2/(2m), s3 = sum d^3/(2m); the denominator is > 0 unless the sequence is regular (then r is undefined
   and B1 is not applied). r is increasing affine in S. Every simple realization is a 0/1 perfect b-matching of K_n
   with b = d, so max/min S over realizations lie inside the LP optimum over 0 <= x_ij <= 1, sum_j x_ij = d_i
   (HiGHS). Dropping connectivity only loosens the bound. Fires at band u iff r* - u eps_r > r_max^LP or
   r* + u eps_r < r_min^LP.
B2 (mean path length lower bound; Moore type). For a connected graph with degree sequence d (N vertices), vertex v,
   n_t = #vertices at distance t, c_t = #vertices within distance t (c_0 = 1). Each vertex at distance t >= 1 has at
   least one neighbour at distance t-1, so n_{t+1} <= sum_{w in L_t} (d_w - 1) <= F_v(n_t), where F_v(x) is the sum of
   the x largest values of (d_w - 1) over w != v (non-decreasing in x). With b_1 = d_v, b_{t+1} = F_v(b_t), induction
   gives n_t <= b_t, hence c_t <= chat_t := min(N, 1 + b_1 + ... + b_t). Since sum_u dist(v,u) = sum_{t>=0} (N - c_t)
   for a connected graph, sum_u dist(v,u) >= sum_{t>=0} (N - chat_t), and
       ell >= L_B2(d) := 1/(N(N-1)) * sum_v sum_{t>=0} (N - chat_t(v)).
   (If b_t reaches 0 while chat_t < N, no connected realization exists: L_B2 = +inf.) The benchmark's ell is the
   exact mean distance of the largest component; B2 is applied only to connected graphs, which is the PF population.
   Fires at band u iff L_B2 > ell* + u eps_ell (then no connected graph with this degree sequence satisfies the band).
CERT (target only; mlj.cert_recompute.cert_rows): weak [lam*-2(1-Q*)]_+/(eps_lam+2eps_Q) > u; strong (sharper)
   applicable iff Q* - u eps_Q > 0 and [lam*-(1-Q*)]_+/(eps_lam+eps_Q) > u. The manuscript's 59/596, 74/634 use strong.
B6 (Chung diameter bound) is NOT implemented (review D3/MINOR 4: only with the exact theorem statement checked).

CLI (from direction5):
  python -m mlj_poolfeas.bounds pool     # B1/B2/cert on the 747 reproduced degree sequences -> bounds_747.csv
  python -m mlj_poolfeas.bounds verify   # atlas (N<=7) exhaustive + random-graph soundness checks -> bounds_verify.json
"""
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


# ───────────────────────────── B1 ─────────────────────────────
def r_of_S(S, deg):
    deg = np.asarray(deg, float); m = deg.sum() / 2
    mu = (deg ** 2).sum() / (2 * m); s3 = (deg ** 3).sum() / (2 * m)
    den = s3 - mu ** 2
    return (S / m - mu ** 2) / den


def b1_range(deg):
    """(r_min^LP, r_max^LP) or (nan, nan) for a regular sequence (r undefined)."""
    import scipy.sparse as sp
    from scipy.optimize import linprog
    deg = np.asarray(deg, int)
    if deg.min() == deg.max():
        return float('nan'), float('nan')
    N = len(deg); I, J = np.triu_indices(N, 1); w = (deg[I] * deg[J]).astype(float)
    nv = len(I)
    A = sp.csr_matrix((np.ones(2 * nv), (np.concatenate([I, J]), np.concatenate([np.arange(nv)] * 2))), shape=(N, nv))
    out = []
    for sgn in (1.0, -1.0):          # minimise S, then maximise S
        res = linprog(sgn * w, A_eq=A, b_eq=deg.astype(float), bounds=(0, 1), method='highs')
        if res.status != 0:
            raise RuntimeError(f'B1 LP failed: {res.message}')
        out.append(sgn * res.fun)
    Smin, Smax = out
    # numerical slack: widen the outer bound by 1e-6 relative in S (about 0.02 in S at N=200, m=600; ~1e-5 in r).
    # This is not a proof of the HiGHS tolerance, but every pool margin is >= 0.235 in r, i.e. orders of magnitude
    # larger than any solver error (code review m8).
    tol = 1e-6 * max(1.0, abs(Smax))
    return float(r_of_S(Smin - tol, deg)), float(r_of_S(Smax + tol, deg))


def b1_fires(r_star, rmin, rmax, u):
    if math.isnan(rmin):
        return False
    e = EPS['assortativity']
    return bool(r_star - u * e > rmax or r_star + u * e < rmin)


# ───────────────────────────── B2 ─────────────────────────────
def b2_lower_bound(deg):
    deg = np.asarray(deg, int); N = len(deg)
    if N < 2:
        return 0.0
    if deg.min() < 1:
        return float('inf')                                 # a degree-0 vertex: no connected realization (lemma scope)
    vals = np.sort(np.maximum(deg - 1, 0))[::-1]          # multiset of (d_w - 1), descending
    total = 0.0
    for dv in sorted(set(deg.tolist())):
        cnt = int((deg == dv).sum())
        # remove one copy of (dv - 1): F_v uses w != v
        a = list(vals); a.remove(max(dv - 1, 0))
        cs = np.concatenate([[0], np.cumsum(a)])
        F = lambda x: int(cs[min(int(x), N - 1)])
        c, b, s = 1, int(dv), 0                             # c = chat_0 = 1
        s += N - c                                          # t = 0 term
        while c < N:
            if b == 0:
                return float('inf')                          # no connected realization
            c = min(N, c + b)
            s += N - c
            b = F(b)
        total += cnt * s
    return total / (N * (N - 1))


def b2_fires(ell_star, lb, u):
    return bool(lb > ell_star + u * EPS['avg_path_length'])


# ───────────────────────────── certificate ─────────────────────────────
def cert(t, u):
    from mlj.cert_recompute import cert_rows
    rows = {r['u']: r for r in cert_rows(C.PF_SEED, -1, t, P.TolProfile(), 'pool')}
    if u in rows:
        r = rows[u]; return bool(r['fire_strong']), bool(r['fire_weak'])
    # bands outside the grid are not used
    raise KeyError(u)


# ───────────────────────────── pool evaluation ─────────────────────────────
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
            row[f'unreached_{s}'] = int(float(p.w_best_ladder) > u) if u >= 0.4 else -1   # W_STOP 0.4: u<0.4 undefined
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


# ───────────────────────────── verification ─────────────────────────────
def verify_atlas():
    """All graphs on <= 7 vertices (networkx atlas, 1253 graphs up to isomorphism): for every degree multiset, the
    exact min ell over CONNECTED realizations and the exact r range over all realizations (non-regular)."""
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
    """ER / WS / BA / SBM / power-law configuration graphs, N in [50, 200]; B2 on every connected one, B1 on every
    b1_every-th (LP cost). Reports violations (must be 0) and the smallest slack."""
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
    """r_of_S(S, d) equals networkx's degree assortativity on random graphs (the affine relation B1 relies on)."""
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
