"""
Maximum Mean Discrepancy (MMD) evaluation metrics for graph generation.

Follows the methodology from HiGen (ICLR 2024) and GRAN for comparing
distributions of graph statistics between reference and generated graph sets.
"""

from __future__ import annotations

import numpy as np
import networkx as nx
from scipy.sparse.linalg import eigsh


# ---------------------------------------------------------------------------
# Kernel helpers
# ---------------------------------------------------------------------------

def mmd_rbf(X: np.ndarray, Y: np.ndarray, sigma: float = 1.0) -> float:
    """
    MMD with RBF kernel between two sets of samples.

    Parameters
    ----------
    X : np.ndarray, shape (m,) or (m, d)
        First sample set.
    Y : np.ndarray, shape (n,) or (n, d)
        Second sample set.
    sigma : float
        RBF bandwidth (kernel scale).

    Returns
    -------
    float
        Unbiased MMD^2 estimate (clamped to >= 0).
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]

    def rbf(A: np.ndarray, B: np.ndarray) -> float:
        # pairwise squared distances
        diff = A[:, None, :] - B[None, :, :]  # (m, n, d)
        sq = np.sum(diff ** 2, axis=-1)       # (m, n)
        return float(np.mean(np.exp(-sq / (2.0 * sigma ** 2))))

    xx = rbf(X, X)
    yy = rbf(Y, Y)
    xy = rbf(X, Y)
    return max(0.0, xx + yy - 2.0 * xy)


def mmd_tv(hist1: np.ndarray, hist2: np.ndarray) -> float:
    """
    Total variation distance between two normalized histograms.

    Pads the shorter histogram with zeros before computing TV distance.
    TV = 0.5 * sum |p - q|.

    Parameters
    ----------
    hist1, hist2 : np.ndarray
        Normalized (sum-to-1 or un-normalized) 1-D histograms.

    Returns
    -------
    float
        Total variation distance in [0, 1].
    """
    h1 = np.asarray(hist1, dtype=float)
    h2 = np.asarray(hist2, dtype=float)
    max_len = max(len(h1), len(h2))
    h1 = np.pad(h1, (0, max_len - len(h1)))
    h2 = np.pad(h2, (0, max_len - len(h2)))
    # Normalize to proper distributions
    s1 = h1.sum()
    s2 = h2.sum()
    if s1 > 0:
        h1 = h1 / s1
    if s2 > 0:
        h2 = h2 / s2
    return float(0.5 * np.sum(np.abs(h1 - h2)))


# ---------------------------------------------------------------------------
# Per-graph histogram helpers
# ---------------------------------------------------------------------------

def _degree_hist(G: nx.Graph) -> np.ndarray:
    """Normalized degree histogram for a single graph."""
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
    """Normalized histogram of local clustering coefficients."""
    lcc = list(nx.clustering(G).values())
    if not lcc:
        return np.zeros(n_bins)
    hist, _ = np.histogram(lcc, bins=n_bins, range=(0.0, 1.0), density=False)
    hist = hist.astype(float)
    total = hist.sum()
    return hist / total if total > 0 else hist


# ---------------------------------------------------------------------------
# MMD metrics over graph sets
# ---------------------------------------------------------------------------

def degree_mmd(graphs_ref: list[nx.Graph], graphs_gen: list[nx.Graph]) -> float:
    """
    MMD of degree distributions over two sets of graphs.

    Uses TV distance averaged over all pairs of (ref, gen) histograms,
    following the GRAN/HiGen convention.

    Parameters
    ----------
    graphs_ref : list of nx.Graph
        Reference (real) graphs.
    graphs_gen : list of nx.Graph
        Generated graphs.

    Returns
    -------
    float
        Average TV distance between degree histograms.
    """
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
    """
    MMD of local clustering coefficient distributions over two sets of graphs.

    Uses TV distance averaged over all pairs, following GRAN/HiGen convention.

    Parameters
    ----------
    graphs_ref : list of nx.Graph
        Reference (real) graphs.
    graphs_gen : list of nx.Graph
        Generated graphs.

    Returns
    -------
    float
        Average TV distance between clustering coefficient histograms.
    """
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
    """
    Compute a 4-element orbit count vector for a graph:
      [triangle_count, 4-cycle_count, 3-star_count, path3_count]

    Returns
    -------
    np.ndarray, shape (4,)
    """
    n = G.number_of_nodes()

    # Triangle count: sum of triangles(G) / 3
    tri = int(sum(nx.triangles(G).values()) // 3)

    # 4-cycle (square) count via A^4 trace trick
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

    # 3-star count: C(d_i, 3) = d_i*(d_i-1)*(d_i-2)/6
    star3 = sum(
        d * (d - 1) * (d - 2) // 6
        for _, d in G.degree()
        if d >= 3
    )

    # path-of-length-3 count: for each node v, pairs of neighbours at distance 2
    # P3 = sum over edges (u,v): (d_u - 1)*(d_v - 1)
    deg = dict(G.degree())
    path3 = sum((deg[u] - 1) * (deg[v] - 1) for u, v in G.edges())

    return np.array([tri, sq, star3, path3], dtype=float)


def orbit4_mmd(graphs_ref: list[nx.Graph], graphs_gen: list[nx.Graph], sigma: float = 30.0) -> float:
    """
    MMD of 4-node orbit count vectors between two graph sets.

    Each graph is represented by a 4-vector:
      [triangle_count, square_count, 3-star_count, path3_count]

    MMD is computed with an RBF kernel over these vectors.

    Parameters
    ----------
    graphs_ref : list of nx.Graph
    graphs_gen : list of nx.Graph
    sigma : float
        RBF kernel bandwidth (default 30.0 for raw orbit counts).

    Returns
    -------
    float
        MMD^2 value.
    """
    X = np.array([_orbit4_vector(g) for g in graphs_ref], dtype=float)
    Y = np.array([_orbit4_vector(g) for g in graphs_gen], dtype=float)
    return mmd_rbf(X, Y, sigma=sigma)


def _spectral_vector(G: nx.Graph, k: int = 10) -> np.ndarray:
    """Top-k eigenvalues of the normalized Laplacian (sorted ascending), zero-padded."""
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
    """
    MMD of normalized Laplacian eigenvalue distributions between two graph sets.

    Each graph is represented by its top-k eigenvalues (sorted, zero-padded).
    MMD is computed with an RBF kernel.

    Parameters
    ----------
    graphs_ref : list of nx.Graph
    graphs_gen : list of nx.Graph
    k : int
        Number of eigenvalues to use (default 10).
    sigma : float
        RBF kernel bandwidth.

    Returns
    -------
    float
        MMD^2 value.
    """
    X = np.array([_spectral_vector(g, k=k) for g in graphs_ref], dtype=float)
    Y = np.array([_spectral_vector(g, k=k) for g in graphs_gen], dtype=float)
    return mmd_rbf(X, Y, sigma=sigma)


# ---------------------------------------------------------------------------
# Convenience suite
# ---------------------------------------------------------------------------

def evaluate_mmd_suite(
    graphs_ref: list[nx.Graph],
    graphs_gen: list[nx.Graph],
) -> dict[str, float]:
    """
    Compute a standard suite of MMD metrics between reference and generated graphs.

    Parameters
    ----------
    graphs_ref : list of nx.Graph
        Reference (real) graphs.
    graphs_gen : list of nx.Graph
        Generated graphs.

    Returns
    -------
    dict with keys:
        "degree_mmd"     - TV-based MMD of degree distributions
        "clustering_mmd" - TV-based MMD of clustering coefficient distributions
        "orbit4_mmd"     - RBF-MMD of 4-node orbit count vectors
        "spectral_mmd"   - RBF-MMD of normalized Laplacian eigenvalue vectors
    """
    return {
        "degree_mmd": degree_mmd(graphs_ref, graphs_gen),
        "clustering_mmd": clustering_mmd(graphs_ref, graphs_gen),
        "orbit4_mmd": orbit4_mmd(graphs_ref, graphs_gen),
        "spectral_mmd": spectral_mmd(graphs_ref, graphs_gen),
    }
