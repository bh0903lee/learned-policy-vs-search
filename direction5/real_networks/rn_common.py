"""rn_common.py — shared helpers for the real-network target pipeline (260714_real_networks.md §5).

Metric definitions mirror the repo standard (src/chdgn/metrics.py):
  clustering      = nx.average_clustering
  avg_path_length = nx.average_shortest_path_length (graph is preprocessed to its LCC)
  modularity      = greedy_modularity_communities (CNM), Q of that partition
  spectral_gap    = lambda_2 of the *normalized* Laplacian (eigsh)
  assortativity   = nx.degree_assortativity_coefficient
Tolerances follow poc/exp30_ablation.py TOL (the program-wide standard band unit).
"""
import numpy as np
import networkx as nx
from scipy.sparse.linalg import eigsh

KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
TOL = {"clustering": 0.05, "avg_path_length": 0.30, "modularity": 0.05,
       "spectral_gap": 0.03, "assortativity": 0.05}


def preprocess(G):
    """undirected, simple, self-loop-free, largest connected component, int labels."""
    G = nx.Graph(G)  # collapses direction/multi-edges
    G.remove_edges_from(nx.selfloop_edges(G))
    if G.number_of_nodes() == 0:
        return G
    lcc = max(nx.connected_components(G), key=len)
    G = G.subgraph(lcc).copy()
    return nx.convert_node_labels_to_integers(G)


def apl(G, exact_max=500, n_sources=96, seed=0):
    """average shortest path length; exact for small graphs, landmark-sampled above exact_max."""
    n = G.number_of_nodes()
    if n <= exact_max:
        return nx.average_shortest_path_length(G)
    rng = np.random.default_rng(seed)
    sources = rng.choice(n, size=min(n_sources, n), replace=False)
    tot, cnt = 0.0, 0
    for s in sources:
        dist = nx.single_source_shortest_path_length(G, int(s))
        tot += sum(dist.values())
        cnt += len(dist) - 1
    return tot / max(cnt, 1)


def lam2_norm(G):
    L = nx.normalized_laplacian_matrix(G).astype(float)
    vals = eigsh(L, k=2, sigma=-1e-9, which="LM", return_eigenvectors=False)
    return float(sorted(vals)[1])


def modularity_cnm(G):
    from networkx.algorithms.community import greedy_modularity_communities, modularity
    comms = list(greedy_modularity_communities(G))
    return modularity(G, comms), len(comms)


def compute_metrics(G, apl_exact_max=500, seed=0):
    m = {}
    m["clustering"] = nx.average_clustering(G)
    m["avg_path_length"] = apl(G, exact_max=apl_exact_max, seed=seed)
    q, ncomm = modularity_cnm(G)
    m["modularity"] = q
    m["n_communities"] = ncomm
    m["spectral_gap"] = lam2_norm(G)
    try:
        m["assortativity"] = nx.degree_assortativity_coefficient(G)
    except Exception:
        m["assortativity"] = float("nan")
    return m


def worst_scaled(metrics, targets):
    """max_k |m_k - t_k| / TOL_k  (band u_f satisfied iff <= f)."""
    return max(abs(metrics[k] - targets[k]) / TOL[k] for k in KEYS)
