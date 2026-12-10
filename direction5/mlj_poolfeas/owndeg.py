"""Own-degree real-network check (exp_d5_48 mode b, 11 networks; review §1.4, plan "개정 1113").

Claim checked: in exp_d5_48 mode b the start graph has the network's OWN per-node degree sequence D (largest connected
component, relabelled 0..N-1) and the target is that network's row of real_networks/network_stats.csv. The network
itself (same relabelling) is then a connected simple graph with the same per-node degree sequence; if its residual
W = max_k |m_k(G) - t_k| / eps_k under the BENCHMARK dense oracle is <= u, it is a witness: the target is feasible
at band u ("feasible, source graph confirms", Glossary [3.3]).

Per network:
  (a) degree check: LCC graph degrees == exp_d5_48.load_real_degseq(label) node by node; the mode-b warm start
      (base.make_spec with DEGREE_SEQ = D, N = |D|, STAGE_CFG = exp_d5_48.STAGE_CAPS, SwapEnv._start(0): Stage 1 +
      Stages 2-6) returns a graph whose per-node degrees equal D (globals restored afterwards);
  (b) W of the network under the dense oracle with the same node labels, (i) adjacency order as loaded,
      (ii) sorted node / neighbour insertion order, (iii) N_PERM random insertion orders (CNM tie-breaks may depend on
      order; lambda_2 dense, ell exact, C and r order-free); per band u: satisfied in every order evaluated.
Output: journal_MLJ/poolfeas_local_1113/owndeg_check.csv (+ _meta.json).
SCOPE (code review MJ2): the seed-0 mode-b start graph is DISCONNECTED for several networks (column
modeb_start_connected). Stages 2-6 are unseeded, so this is NOT a function of the seed: three reproductions gave 5, 7 and 5
of 11 (always celegans_neural, copenhagen_calls, copenhagen_sms, jazz, netscience; plus celegans_metabolic and dolphins
once). Treat the start graphs as "not necessarily connected". Permitted manuscript
wording: "start graphs with the network's own degree sequence (not necessarily connected)"; greedy's 0% is "a failure
within T=60 swaps" (the swap distance from the start graph to a satisfying graph is unknown). Never "greedy could have
reached it" or "selection failure". The W check is under the dense oracle; greedy was scored with the legacy oracle. Context columns: own-degree greedy
satisfaction (exp_d5_48_wsB_summary.csv, 5 seeds) at u = 1.0 / 0.4 / 0.1.

CLI (from direction5): python -m mlj_poolfeas.owndeg [--n-perm 20]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd

from mlj_poolfeas import common as C

P = C.P
base = C.base
LABELS = ('adjnoun', 'as_19990829', 'celegans_metabolic', 'celegans_neural', 'copenhagen_calls', 'copenhagen_sms',
          'dolphins', 'football', 'jazz', 'netscience', 'polbooks')


WORDING = ("start graphs with the network's own degree sequence (not necessarily connected); the network itself is a "
           "connected graph with that degree sequence satisfying the band, so greedy's 0% is a failure within T=60 swaps; "
           "never 'greedy could have reached it' / 'selection failure'")


def network_graph(label):
    """Exactly the four steps of exp_d5_48.load_real_degseq, returning the graph."""
    import exp_d5_48_warmstart as W48
    G = nx.read_edgelist(W48.EDGELIST_DIR / f'{label}.edgelist', nodetype=int)
    G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    G = nx.convert_node_labels_to_integers(G)
    D = W48.load_real_degseq(label)
    if [G.degree(u) for u in range(len(D))] != D or sorted(G.nodes()) != list(range(len(D))):
        raise RuntimeError(f'{label}: graph degrees differ from load_real_degseq')
    return G, D


def modeb_start_degrees(label, D, seed=0):
    """Run the mode-b warm start (globals as in run_cell_b) and return per-node degrees of the start graph."""
    import exp_d5_48_warmstart as W48
    stats = pd.read_csv(W48.STATS_CSV).set_index('label')
    target = {k: float(stats.loc[label, k]) for k in C.KEYS}
    N = len(D); kbar = 2 * len(nx.havel_hakimi_graph(D).edges()) / N
    saved = (base.N_NODES, base.AVG_DEG, base.STAGE_CFG, base.DEGREE_SEQ)
    try:
        base.N_NODES = N; base.AVG_DEG = float(kbar); base.STAGE_CFG = dict(W48.STAGE_CAPS); base.DEGREE_SEQ = D
        env = base.SwapEnv(base.make_spec(target), forward_sweep=True)
        G0 = env._start(seed)
    finally:
        base.N_NODES, base.AVG_DEG, base.STAGE_CFG, base.DEGREE_SEQ = saved
    return [G0.degree(u) for u in range(N)], nx.is_connected(G0), target


def reorder(G, order, rng=None):
    H = nx.Graph(); H.add_nodes_from(order)
    for u in order:
        nb = sorted(G.adj[u]) if rng is None else list(rng.permutation(sorted(G.adj[u])))
        for v in nb:
            H.add_edge(u, int(v))
    return H


def residual(G, target):
    m = P.compute5(G)
    return {k: (m[k] - target[k]) / C.TOL[k] for k in C.KEYS}, m


def check(label, n_perm=20, seed=0):
    G, D = network_graph(label)
    d0, conn0, target = modeb_start_degrees(label, D)
    out = {'label': label, 'N': len(D), 'M': G.number_of_edges(), 'connected': nx.is_connected(G),
           'modeb_start_degrees_equal_D': d0 == D, 'modeb_start_connected': conn0}
    variants = [('as_loaded', G), ('sorted', reorder(G, sorted(G.nodes())))]
    rng = np.random.default_rng(seed)
    for i in range(n_perm):
        variants.append((f'perm{i}', reorder(G, [int(x) for x in rng.permutation(len(D))], rng)))
    Ws, Qs = [], []
    for name, H in variants:
        if {tuple(sorted(e)) for e in H.edges()} != {tuple(sorted(e)) for e in G.edges()}:
            raise RuntimeError('reorder changed the edge set')
        r, m = residual(H, target)
        W = max(abs(x) for x in r.values()); Ws.append(W); Qs.append(m['modularity'])
        if name == 'as_loaded':
            out.update({f'm_{k}': m[k] for k in C.KEYS}); out.update({f't_{k}': target[k] for k in C.KEYS})
            out.update({f'r_{k}': r[k] for k in C.KEYS}); out['W_as_loaded'] = W
            out['binding'] = max(r, key=lambda k: abs(r[k]))
    out.update(W_max_over_orders=max(Ws), W_min_over_orders=min(Ws), Q_min=min(Qs), Q_max=max(Qs),
               n_orders=len(Ws))
    for b in C.BANDS:
        u = C.BAND_U[b]
        out[f'witness_{b}'] = int(max(Ws) <= u)
    out['tightest_band_all_orders'] = min((C.BAND_U[b] for b in C.BANDS if max(Ws) <= C.BAND_U[b]), default=float('nan'))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--n-perm', type=int, default=20)
    a = ap.parse_args(argv)
    C.init_oracle()
    t0 = time.time()
    rows = [check(lab, a.n_perm) for lab in LABELS]
    df = pd.DataFrame(rows)
    sm = pd.read_csv(C.RES / 'exp_d5_48_wsB_summary.csv')
    for u in ('u1.0', 'u0.4', 'u0.1'):
        for meth in ('greedy', 'random'):
            g = sm[(sm.warm == 'own') & (sm.method == meth) & (sm.band == u)].set_index('label').sat_rate
            df[f'own_{meth}_sat_{u}'] = df.label.map(g)
    out = C.LOCAL_OUT / 'owndeg_check.csv'
    C.LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    meta = {'secs': round(time.time() - t0, 1), 'n_perm': a.n_perm, 'oracle_id': P.oracle_id(),
            'seed0_start_disconnected': sorted(df.loc[~df.modeb_start_connected.astype(bool), 'label'].tolist()),
            'wording': WORDING, 'oracle_note': 'W of the network under the dense oracle; exp_d5_48 greedy used the legacy oracle',
            'pf_source': C.source_digest(), 'owndeg_sha256': C.sha256_file(__file__), 'code': P.code_version(), 'env': C.env_versions(),
            'stats_csv_sha256': C.sha256_file(C.D5 / 'real_networks' / 'network_stats.csv'),
            'exp_d5_48_sha256': C.sha256_file(C.D5 / 'exp_d5_48_warmstart.py'), 'out_sha256': C.sha256_file(out)}
    P.atomic_write_text(C.LOCAL_OUT / 'owndeg_check_meta.json', json.dumps(meta, indent=1))
    df['start_graph_note'] = np.where(df.modeb_start_connected.astype(bool), 'seed-0 start connected',
                                      'seed-0 start DISCONNECTED (own degree sequence, not necessarily connected)')
    df.to_csv(out, index=False)
    meta['out_sha256'] = C.sha256_file(out)
    P.atomic_write_text(C.LOCAL_OUT / 'owndeg_check_meta.json', json.dumps(meta, indent=1))
    cols = ['label', 'N', 'modeb_start_degrees_equal_D', 'modeb_start_connected', 'W_as_loaded', 'W_max_over_orders', 'binding',
            'tightest_band_all_orders', 'own_greedy_sat_u1.0', 'own_greedy_sat_u0.4', 'own_greedy_sat_u0.1']
    print(df[cols].to_string(index=False)); print(meta)


if __name__ == '__main__':
    sys.exit(main())
