"""
Graph feature extraction utilities for GNN agents.

No torch_geometric dependency — uses networkx + numpy only.
These features are consumed by the GNN models in stage2/3/4 agents.
"""

from __future__ import annotations

import numpy as np
import networkx as nx


def node_features(
    G: nx.Graph,
    include_spectral: bool = False,
    k_spectral: int = 8,
) -> np.ndarray:
    """
    Compute per-node feature matrix.

    Base features (6 dimensions):
        [degree_norm, local_clustering, betweenness_centrality_approx,
         triangle_count_norm, is_in_triangle, avg_neighbor_degree_norm]

    Optional spectral features (+k_spectral dimensions):
        Laplacian eigenvectors corresponding to the k_spectral smallest
        non-zero eigenvalues (positional encodings).

    Parameters
    ----------
    G : input graph
    include_spectral : whether to append Laplacian eigenvector features
    k_spectral : number of eigenvectors to include

    Returns
    -------
    np.ndarray of shape (N, 6) or (N, 6 + k_spectral)
    """
    nodes = list(G.nodes())
    N = len(nodes)
    if N == 0:
        cols = 6 + (k_spectral if include_spectral else 0)
        return np.zeros((0, cols), dtype=np.float32)

    node_idx = {n: i for i, n in enumerate(nodes)}

    # --- Degree normalization ---
    degrees = np.array([G.degree(n) for n in nodes], dtype=np.float32)
    max_deg = float(degrees.max()) if degrees.max() > 0 else 1.0
    degree_norm = degrees / max_deg

    # --- Local clustering ---
    clustering = nx.clustering(G)
    clust_arr = np.array([clustering.get(n, 0.0) for n in nodes], dtype=np.float32)

    # --- Approximate betweenness (sampled for speed) ---
    k_samples = min(N, max(10, N // 5))
    try:
        bc = nx.betweenness_centrality(G, k=k_samples, normalized=True)
    except Exception:
        bc = {n: 0.0 for n in nodes}
    bc_arr = np.array([bc.get(n, 0.0) for n in nodes], dtype=np.float32)

    # --- Triangle count per node (normalized) ---
    tri = nx.triangles(G)
    tri_arr = np.array([tri.get(n, 0) for n in nodes], dtype=np.float32)
    max_tri = float(tri_arr.max()) if tri_arr.max() > 0 else 1.0
    tri_norm = tri_arr / max_tri

    # --- Is in at least one triangle ---
    in_tri = (tri_arr > 0).astype(np.float32)

    # --- Average neighbor degree (normalized) ---
    avg_nbr_deg = np.zeros(N, dtype=np.float32)
    for i, n in enumerate(nodes):
        nbrs = list(G.neighbors(n))
        if nbrs:
            avg_nbr_deg[i] = float(np.mean([G.degree(nb) for nb in nbrs]))
    max_and = float(avg_nbr_deg.max()) if avg_nbr_deg.max() > 0 else 1.0
    avg_nbr_deg_norm = avg_nbr_deg / max_and

    # Stack base features: (N, 6)
    feat = np.stack(
        [degree_norm, clust_arr, bc_arr, tri_norm, in_tri, avg_nbr_deg_norm],
        axis=1,
    )

    if include_spectral:
        spec_feat = _laplacian_eigvec_features(G, nodes, node_idx, k_spectral)
        feat = np.concatenate([feat, spec_feat], axis=1)

    return feat.astype(np.float32)


def _laplacian_eigvec_features(
    G: nx.Graph,
    nodes: list,
    node_idx: dict,
    k: int,
) -> np.ndarray:
    """
    Compute Laplacian eigenvector positional encodings.

    Uses the k smallest non-trivial eigenvectors of the normalized Laplacian
    as node-level positional features (spectral PE).

    Returns np.ndarray of shape (N, k).
    """
    N = len(nodes)
    k_eff = min(k, N - 1)  # at most N-1 non-trivial eigenvectors

    if k_eff <= 0 or G.number_of_edges() == 0:
        return np.zeros((N, k), dtype=np.float32)

    try:
        # Build normalized Laplacian matrix (dense for small graphs)
        L = nx.normalized_laplacian_matrix(G, nodelist=nodes).toarray().astype(np.float64)
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        # Skip the first eigenvector (constant vector, eigenvalue ≈ 0)
        # Take next k_eff eigenvectors
        idx_start = 1
        idx_end = idx_start + k_eff
        spec = eigenvectors[:, idx_start:idx_end].astype(np.float32)

        # Pad to k columns if needed
        if spec.shape[1] < k:
            pad = np.zeros((N, k - spec.shape[1]), dtype=np.float32)
            spec = np.concatenate([spec, pad], axis=1)
        return spec

    except Exception:
        return np.zeros((N, k), dtype=np.float32)


def edge_candidates(
    G: nx.Graph,
    constraint: str,
    spec,
) -> list[tuple]:
    """
    Return candidate edges for swap, filtered by constraint type.

    For clustering:
        Non-triangle edges only (preserves existing triangles during scoring).

    For avg_path_length:
        Non-triangle edges paired with far-pair candidates for shortcut scoring.

    For modularity:
        Inter-community non-triangle edges (need community partition on spec or G).

    Parameters
    ----------
    G : current graph
    constraint : one of 'clustering', 'avg_path_length', 'modularity'
    spec : ConstraintSpec (used for community info if available)

    Returns
    -------
    list of edge tuples (u, v)
    """
    # Identify non-triangle edges
    nt_edges = []
    for u, v in G.edges():
        common = set(G.neighbors(u)) & set(G.neighbors(v))
        if len(common) == 0:
            nt_edges.append((u, v))

    if constraint == "clustering":
        return nt_edges

    elif constraint == "avg_path_length":
        # Return non-triangle edges; callers can pair them with far-apart nodes
        return nt_edges

    elif constraint == "modularity":
        # Return inter-community non-triangle edges
        # Try to detect communities on the fly
        try:
            from networkx.algorithms.community import greedy_modularity_communities
            communities = list(greedy_modularity_communities(G))
            node_to_comm = {}
            for cid, comm in enumerate(communities):
                for node in comm:
                    node_to_comm[node] = cid
        except Exception:
            node_to_comm = {n: 0 for n in G.nodes()}

        inter_edges = [
            (u, v) for u, v in nt_edges
            if node_to_comm.get(u, -1) != node_to_comm.get(v, -2)
        ]
        return inter_edges

    else:
        # Default: all non-triangle edges
        return nt_edges


def graph_to_tensors(
    G: nx.Graph,
    include_spectral: bool = False,
) -> dict:
    """
    Convert a NetworkX graph to a dict of numpy arrays.

    Returns
    -------
    dict with keys:
        'node_feat'  : np.ndarray (N, F) — node feature matrix
        'edge_index' : np.ndarray (2, E) — COO format edge index
        'edge_attr'  : np.ndarray (E, 1) — edge weights (all ones for unweighted)
    """
    nodes = list(G.nodes())
    N = len(nodes)
    node_idx = {n: i for i, n in enumerate(nodes)}

    # Node features
    node_feat = node_features(G, include_spectral=include_spectral)

    # Edge index in COO format (both directions for undirected)
    if G.number_of_edges() > 0:
        src, dst = [], []
        for u, v in G.edges():
            i, j = node_idx[u], node_idx[v]
            src.extend([i, j])
            dst.extend([j, i])
        edge_index = np.array([src, dst], dtype=np.int64)
        edge_attr = np.ones((edge_index.shape[1], 1), dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr = np.zeros((0, 1), dtype=np.float32)

    return {
        "node_feat": node_feat,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
    }
