from __future__ import annotations

import numpy as np
import networkx as nx
from scipy.sparse.linalg import eigsh


def mmd_rbf(X: np.ndarray, Y: np.ndarray, sigma: float = 1.0) -> float:
    X = np.atleast_2d(np.asarray(X, dtype=float))
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]

    def rbf(A: np.ndarray, B: np.ndarray) -> float:
        diff = A[:, None, :] - B[None, :, :]
        sq = np.sum(diff ** 2, axis=-1)
        return float(np.mean(np.exp(-sq / (2.0 * sigma ** 2))))

    xx = rbf(X, X)
    yy = rbf(Y, Y)
    xy = rbf(X, Y)
    return max(0.0, xx + yy - 2.0 * xy)


def mmd_tv(hist1: np.ndarray, hist2: np.ndarray) -> float:
    h1 = np.asarray(hist1, dtype=float)
    h2 = np.asarray(hist2, dtype=float)
    max_len = max(len(h1), len(h2))
    h1 = np.pad(h1, (0, max_len - len(h1)))
    h2 = np.pad(h2, (0, max_len - len(h2)))
    s1 = h1.sum()
    s2 = h2.sum()
    if s1 > 0:
        h1 = h1 / s1
    if s2 > 0:
        h2 = h2 / s2
    return float(0.5 * np.sum(np.abs(h1 - h2)))


def _degree_hist(G: nx.Graph) -> np.ndarray:
    if G.number_of_nodes() == 0:
        return np.array([1.0])
    degrees = [d for _, d in G.degree()]
    max_deg = max(degrees) if degrees else 0
    hist = np.zeros(max_deg + 1, dtype=float)
    for d in degrees:
        hist[d] += 1
    total = hist.sum()
    return hist / total if total > 0 else hist


def _clustering_hist(G: nx.Graph, n_bins: int = 20) -> np.ndarray:
    lcc = list(nx.clustering(G).values())
    if not lcc:
        return np.zeros(n_bins)
    hist, _ = np.histogram(lcc, bins=n_bins, range=(0.0, 1.0), density=False)
    hist = hist.astype(float)
    total = hist.sum()
    return hist / total if total > 0 else hist


def degree_mmd(graphs_ref: list[nx.Graph], graphs_gen: list[nx.Graph]) -> float:
    hists_ref = [_degree_hist(g) for g in graphs_ref]
    hists_gen = [_degree_hist(g) for g in graphs_gen]
    total = 0.0
    count = 0
    for h_r in hists_ref:
        for h_g in hists_gen:
            total += mmd_tv(h_r, h_g)
            count += 1
    return total / count if count > 0 else 0.0


def clustering_mmd(graphs_ref: list[nx.Graph], graphs_gen: list[nx.Graph]) -> float:
    hists_ref = [_clustering_hist(g) for g in graphs_ref]
    hists_gen = [_clustering_hist(g) for g in graphs_gen]
    total = 0.0
    count = 0
    for h_r in hists_ref:
        for h_g in hists_gen:
            total += mmd_tv(h_r, h_g)
            count += 1
    return total / count if count > 0 else 0.0


def _orbit4_vector(G: nx.Graph) -> np.ndarray:
    n = G.number_of_nodes()

    tri = int(sum(nx.triangles(G).values()) // 3)

    if n == 0 or G.number_of_edges() == 0:
        sq = 0
    else:
        A = nx.to_scipy_sparse_array(G, format="csr", dtype=float)
        d = np.array(A.sum(axis=1)).flatten()
        A2 = A @ A
        tr_A4 = float((A2.multiply(A2)).sum())
        tr_A2 = float(A2.diagonal().sum())
        sum_dk2 = float(np.sum(d * (d - 1)))
        sq = max(0, int((tr_A4 - sum_dk2 - 2.0 * tr_A2) / 8))

    star3 = sum(
        d * (d - 1) * (d - 2) // 6
        for _, d in G.degree()
        if d >= 3
    )

    deg = dict(G.degree())
    path3 = sum((deg[u] - 1) * (deg[v] - 1) for u, v in G.edges())

    return np.array([tri, sq, star3, path3], dtype=float)


def orbit4_mmd(graphs_ref: list[nx.Graph], graphs_gen: list[nx.Graph], sigma: float = 30.0) -> float:
    X = np.array([_orbit4_vector(g) for g in graphs_ref], dtype=float)
    Y = np.array([_orbit4_vector(g) for g in graphs_gen], dtype=float)
    return mmd_rbf(X, Y, sigma=sigma)


def _spectral_vector(G: nx.Graph, k: int = 10) -> np.ndarray:
    n = G.number_of_nodes()
    if n <= 2:
        return np.zeros(k)
    try:
        L = nx.normalized_laplacian_matrix(G).astype(float)
        k_actual = min(k, n - 1)
        vals = eigsh(L, k=k_actual, which="SM", return_eigenvectors=False, tol=1e-3)
        vals = np.sort(np.real(vals))
        result = np.zeros(k)
        result[:len(vals)] = vals
        return result
    except Exception:
        return np.zeros(k)


def spectral_mmd(
    graphs_ref: list[nx.Graph],
    graphs_gen: list[nx.Graph],
    k: int = 10,
    sigma: float = 1.0,
) -> float:
    X = np.array([_spectral_vector(g, k=k) for g in graphs_ref], dtype=float)
    Y = np.array([_spectral_vector(g, k=k) for g in graphs_gen], dtype=float)
    return mmd_rbf(X, Y, sigma=sigma)


def evaluate_mmd_suite(
    graphs_ref: list[nx.Graph],
    graphs_gen: list[nx.Graph],
) -> dict[str, float]:
    return {
        "degree_mmd": degree_mmd(graphs_ref, graphs_gen),
        "clustering_mmd": clustering_mmd(graphs_ref, graphs_gen),
        "orbit4_mmd": orbit4_mmd(graphs_ref, graphs_gen),
        "spectral_mmd": spectral_mmd(graphs_ref, graphs_gen),
    }
