from __future__ import annotations

import numpy as np
import networkx as nx


def node_features(
    G: nx.Graph,
    include_spectral: bool = False,
    k_spectral: int = 8,
) -> np.ndarray:
    nodes = list(G.nodes())
    N = len(nodes)
    if N == 0:
        cols = 6 + (k_spectral if include_spectral else 0)
        return np.zeros((0, cols), dtype=np.float32)

    node_idx = {n: i for i, n in enumerate(nodes)}

    degrees = np.array([G.degree(n) for n in nodes], dtype=np.float32)
    max_deg = float(degrees.max()) if degrees.max() > 0 else 1.0
    degree_norm = degrees / max_deg

    clustering = nx.clustering(G)
    clust_arr = np.array([clustering.get(n, 0.0) for n in nodes], dtype=np.float32)

    k_samples = min(N, max(10, N // 5))
    try:
        bc = nx.betweenness_centrality(G, k=k_samples, normalized=True)
    except Exception:
        bc = {n: 0.0 for n in nodes}
    bc_arr = np.array([bc.get(n, 0.0) for n in nodes], dtype=np.float32)

    tri = nx.triangles(G)
    tri_arr = np.array([tri.get(n, 0) for n in nodes], dtype=np.float32)
    max_tri = float(tri_arr.max()) if tri_arr.max() > 0 else 1.0
    tri_norm = tri_arr / max_tri

    in_tri = (tri_arr > 0).astype(np.float32)

    avg_nbr_deg = np.zeros(N, dtype=np.float32)
    for i, n in enumerate(nodes):
        nbrs = list(G.neighbors(n))
        if nbrs:
            avg_nbr_deg[i] = float(np.mean([G.degree(nb) for nb in nbrs]))
    max_and = float(avg_nbr_deg.max()) if avg_nbr_deg.max() > 0 else 1.0
    avg_nbr_deg_norm = avg_nbr_deg / max_and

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
    N = len(nodes)
    k_eff = min(k, N - 1)

    if k_eff <= 0 or G.number_of_edges() == 0:
        return np.zeros((N, k), dtype=np.float32)

    try:
        L = nx.normalized_laplacian_matrix(G, nodelist=nodes).toarray().astype(np.float64)
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        idx_start = 1
        idx_end = idx_start + k_eff
        spec = eigenvectors[:, idx_start:idx_end].astype(np.float32)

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
    nt_edges = []
    for u, v in G.edges():
        common = set(G.neighbors(u)) & set(G.neighbors(v))
        if len(common) == 0:
            nt_edges.append((u, v))

    if constraint == "clustering":
        return nt_edges

    elif constraint == "avg_path_length":
        return nt_edges

    elif constraint == "modularity":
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
        return nt_edges


def graph_to_tensors(
    G: nx.Graph,
    include_spectral: bool = False,
) -> dict:
    nodes = list(G.nodes())
    N = len(nodes)
    node_idx = {n: i for i, n in enumerate(nodes)}

    node_feat = node_features(G, include_spectral=include_spectral)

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
