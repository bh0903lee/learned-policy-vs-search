"""Seven target families at <k> ~ 6 (plan §2.5, §3.2).

PROVENANCE (copied, not imported; see PROVENANCE.json):
  source  (an earlier, unpublished code base of the authors) pc_targets.py
  commit  95cb913a570b49947a2e0b61e394456f00a22d23
  sha256  0df51e9d4a7cc5eef6d069f75fd69c6f7cda74361c198164e18d442052c3336c
  lines   32-34 (N, KBAND, MIN_N, FAMILIES), 37-46 (_lcc, _seed), 49-85 (the seven generators, GEN),
          103-121 (sample_one: the source conditions and the 80-try loop)
CHANGES against the source:
  1. WS stratum: rewiring probability p ~ U(0.02, 0.5) (Paper A law, mlj/protocol.py sample_target_ss) instead of
     Paper C's U(0.02, 0.6), so the WS x `wsp` cell replicates the benchmark-cell population.
  2. The target vector is Paper A's ``e37.target_from(G)`` under the INSTALLED dense oracle (no rounding, no separate
     exact-lambda2 function).
  3. Every target has its own RNG stream: ``default_rng(P.derived_seed(split, seed, target_id, 'target'))`` (Paper C
     draws all targets of a seed from one stream, round-robin over families).
  4. N is an argument (default 200) instead of a module constant.
  5. Self-loops are removed from every generated graph (only relaxed_caveman produces them); the source conditions
     then require a simple graph. Found by the first pilot: a self-loop source broke the noised constructions.
Given the same numpy Generator state, the six non-WS generators return the same graph as the Paper C originals up
to the removed self-loops (tested locally against the source file when it is present).
Conditions on the SOURCE graph (no feasibility filter): generated with N nodes, connected LCC with >= MIN_N nodes
(the LCC, relabelled 0..n-1, IS the source), 2m/n in KBAND, finite metrics.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from mlj import protocol as P

N = 200
KBAND = (5.5, 6.5)
MIN_N = 150
TRIES = 80
WS_P = (0.02, 0.5)
FAMILIES = ('ws', 'holme_kim', 'sbm', 'soft_rgg', 'gaussian_part', 'relaxed_caveman', 'extended_ba')
INDEX = {f: i for i, f in enumerate(FAMILIES)}
CLASS = {'ws': 'ws', 'holme_kim': 'heavy_tail', 'extended_ba': 'heavy_tail', 'sbm': 'community',
         'gaussian_part': 'community', 'relaxed_caveman': 'community', 'soft_rgg': 'spatial'}


def _lcc(G):
    # CHANGE 5 (pilot finding): networkx's relaxed_caveman_graph can rewire an edge onto its own endpoint and
    # return SELF-LOOPS (Paper C keeps them). The task is defined on simple graphs (a self-loop can never be removed
    # by a double-edge swap, and it counts 2 in the degree), so self-loops are dropped from every source before the
    # component / mean-degree conditions are applied. The family's parameter law is unchanged.
    loops = list(nx.selfloop_edges(G))
    if loops:
        G.remove_edges_from(loops)
    if G.number_of_nodes() == 0:
        return G
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.convert_node_labels_to_integers(G)


def _seed(rng):
    return int(rng.integers(1 << 30))


def g_ws(rng, n=N):
    return _lcc(nx.watts_strogatz_graph(n, 6, float(rng.uniform(*WS_P)), seed=_seed(rng)))


def g_holme_kim(rng, n=N):
    return _lcc(nx.powerlaw_cluster_graph(n, 3, float(rng.uniform(0.0, 1.0)), seed=_seed(rng)))


def g_sbm(rng, n=N):
    b = int(rng.integers(2, 7)); sizes = [n // b] * b; sizes[0] += n - sum(sizes); s = n / b
    ratio = float(rng.uniform(1.5, 20.0)); pout = 6.0 / (ratio * (s - 1) + (n - s)); pin = min(1.0, ratio * pout)
    Pm = np.full((b, b), pout); np.fill_diagonal(Pm, pin)
    return _lcc(nx.stochastic_block_model(sizes, Pm, seed=_seed(rng)))


def g_soft_rgg(rng, n=N):
    r = float(np.sqrt(6.0 / (n * np.pi)) * rng.uniform(0.95, 1.25))
    return _lcc(nx.soft_random_geometric_graph(n, r, seed=_seed(rng)))


def g_gaussian_part(rng, n=N):
    s = int(rng.integers(20, 60)); v = float(rng.uniform(5, 20))
    pin = float(rng.uniform(0.05, 0.16)); pout = float(rng.uniform(0.004, 0.018))
    return _lcc(nx.gaussian_random_partition_graph(n, s, v, pin, pout, seed=_seed(rng)))


def g_relaxed_caveman(rng, n=N):
    return _lcc(nx.relaxed_caveman_graph(n // 7, 7, float(rng.uniform(0.1, 0.5)), seed=_seed(rng)))


def g_extended_ba(rng, n=N):
    return _lcc(nx.extended_barabasi_albert_graph(n, 3, float(rng.uniform(0.0, 0.15)), float(rng.uniform(0.0, 0.15)),
                                                  seed=_seed(rng)))


GEN = {'ws': g_ws, 'holme_kim': g_holme_kim, 'sbm': g_sbm, 'soft_rgg': g_soft_rgg,
       'gaussian_part': g_gaussian_part, 'relaxed_caveman': g_relaxed_caveman, 'extended_ba': g_extended_ba}


def source_ok(G, kband=KBAND, min_n=MIN_N):
    if G is None or G.number_of_nodes() < min_n or not nx.is_connected(G):
        return False
    if G.is_multigraph() or nx.number_of_selfloops(G):
        return False                                  # simple graphs only (see _lcc)
    kb = 2 * G.number_of_edges() / G.number_of_nodes()
    return kband[0] <= kb <= kband[1]


def target_of(G):
    """Paper A target vector under the installed oracle; None when a metric fails or is not finite."""
    try:
        t = P.e37.target_from(G)
    except Exception:
        return None
    t = {k: float(t[k]) for k in P.KEYS}
    return t if all(np.isfinite(v) for v in t.values()) else None


def sample_one(family, rng, n=N, kband=KBAND, min_n=MIN_N, tries=TRIES):
    """(source graph, target dict, tries used) or (None, None, tries) when no draw meets the source conditions."""
    for i in range(tries):
        try:
            G = GEN[family](rng, n)
        except Exception:
            continue
        if not source_ok(G, kband, min_n):
            continue
        t = target_of(G)
        if t is not None:
            return G, t, i + 1
    return None, None, tries


def sample_slot(split, seed, target_id, family, n=N):
    """The source graph and target of one slot from its own stream (independent of the start construction)."""
    if P.ORACLE_MODE != 'dense':
        raise RuntimeError('family targets are measured with the dense oracle')
    rng = np.random.default_rng(P.derived_seed(split, seed, target_id, 'target'))
    return sample_one(family, rng, n)


def source_stats(G):
    d = np.array([x for _, x in G.degree()], float)
    w = d / d.sum()
    me = float((w * d).sum())
    return {'n_src': int(G.number_of_nodes()), 'm_src': int(G.number_of_edges()), 'kbar_src': float(d.mean()),
            'deg_var_src': float(d.var()), 'deg_max_src': int(d.max()), 'sigma_e2_src': float((w * (d - me) ** 2).sum())}
