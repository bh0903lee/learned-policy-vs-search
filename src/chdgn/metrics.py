"""
Complex network metric computation module.

Computes all structural metrics needed for CHDGN constraint satisfaction.
All functions accept a networkx.Graph and return scalar or array values.
"""

from __future__ import annotations

import warnings
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh


# ---------------------------------------------------------------------------
# Individual metric functions
# ---------------------------------------------------------------------------

def degree_distribution(G: nx.Graph) -> np.ndarray:
    """Normalized degree histogram (index = degree, value = fraction of nodes)."""
    if G.number_of_nodes() == 0:
        return np.array([0.0])
    degrees = [d for _, d in G.degree()]
    max_deg = max(degrees) if degrees else 0
    hist = np.zeros(max_deg + 1)
    for d in degrees:
        hist[d] += 1
    hist /= G.number_of_nodes()
    return hist


def avg_degree(G: nx.Graph) -> float:
    n = G.number_of_nodes()
    return 2 * G.number_of_edges() / n if n > 0 else 0.0


def clustering_coefficient(G: nx.Graph) -> float:
    """Global average clustering coefficient."""
    return nx.average_clustering(G)


def avg_path_length(G: nx.Graph) -> float:
    """Average shortest path length of the largest connected component."""
    if G.number_of_nodes() <= 1:
        return 0.0
    lcc_nodes = max(nx.connected_components(G), key=len)
    G_lcc = G.subgraph(lcc_nodes)
    if G_lcc.number_of_nodes() <= 1:
        return 0.0
    try:
        return nx.average_shortest_path_length(G_lcc)
    except nx.NetworkXError:
        return float("inf")


def assortativity(G: nx.Graph) -> float:
    """Degree assortativity coefficient."""
    if G.number_of_edges() == 0:
        return 0.0
    try:
        return nx.degree_assortativity_coefficient(G)
    except Exception:
        return 0.0


def modularity(G: nx.Graph) -> float:
    """Modularity score using greedy community detection."""
    if G.number_of_edges() == 0:
        return 0.0
    try:
        from networkx.algorithms.community import greedy_modularity_communities
        communities = list(greedy_modularity_communities(G))
        return nx.algorithms.community.quality.modularity(G, communities)
    except Exception:
        return 0.0


def spectral_gap(G: nx.Graph) -> float:
    """Fiedler value: second-smallest eigenvalue of the normalized Laplacian."""
    n = G.number_of_nodes()
    if n <= 2 or G.number_of_edges() == 0:
        return 0.0
    try:
        L = nx.normalized_laplacian_matrix(G).astype(float)
        # k=2: get 2 smallest eigenvalues
        vals = eigsh(L, k=min(3, n - 1), which="SM", return_eigenvectors=False, tol=1e-4)
        vals = sorted(np.real(vals))
        return float(max(0.0, vals[1]))
    except Exception:
        return 0.0


def global_efficiency(G: nx.Graph) -> float:
    """Global efficiency (average inverse shortest path length)."""
    return nx.global_efficiency(G)


def transitivity(G: nx.Graph) -> float:
    """Global clustering coefficient (transitivity)."""
    return nx.transitivity(G)


def lcc_fraction(G: nx.Graph) -> float:
    """Fraction of nodes in the largest connected component."""
    if G.number_of_nodes() == 0:
        return 0.0
    lcc = max(nx.connected_components(G), key=len)
    return len(lcc) / G.number_of_nodes()


# ---------------------------------------------------------------------------
# Composite metric computation
# ---------------------------------------------------------------------------

METRIC_FUNCTIONS = {
    "clustering": clustering_coefficient,
    "avg_path_length": avg_path_length,
    "assortativity": assortativity,
    "modularity": modularity,
    "spectral_gap": spectral_gap,
    "global_efficiency": global_efficiency,
    "transitivity": transitivity,
    "lcc_fraction": lcc_fraction,
}

# Typical scale of each metric (used for normalization in violation scores)
METRIC_SCALES = {
    "clustering": 1.0,
    "avg_path_length": 10.0,
    "assortativity": 1.0,
    "modularity": 1.0,
    "spectral_gap": 1.0,
    "global_efficiency": 1.0,
    "transitivity": 1.0,
    "lcc_fraction": 1.0,
}


def compute_metrics(G: nx.Graph, which: list[str] | None = None) -> dict[str, Any]:
    """
    Compute a dictionary of complex network metrics for graph G.

    Parameters
    ----------
    G : nx.Graph
    which : list of metric names to compute, or None for all

    Returns
    -------
    dict with metric name -> value
    """
    if which is None:
        which = list(METRIC_FUNCTIONS.keys())

    result: dict[str, Any] = {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "avg_degree": avg_degree(G),
        "degree_dist": degree_distribution(G),
    }

    for name in which:
        fn = METRIC_FUNCTIONS.get(name)
        if fn is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result[name] = fn(G)

    return result


# ---------------------------------------------------------------------------
# Constraint violation scoring
# ---------------------------------------------------------------------------

def constraint_violation(
    metrics: dict[str, Any],
    targets: dict[str, float],
    tolerances: dict[str, float],
) -> dict[str, float]:
    """
    Compute violation amount per constraint.

    Returns
    -------
    dict: metric_name -> violation (0.0 means satisfied)
    """
    violations: dict[str, float] = {}
    for key, target in targets.items():
        if key == "degree_dist":
            emp = metrics.get("degree_dist", np.array([0.0]))
            tgt = np.asarray(target)
            max_len = max(len(emp), len(tgt))
            emp_pad = np.pad(emp, (0, max_len - len(emp)))
            tgt_pad = np.pad(tgt, (0, max_len - len(tgt)))
            diff = float(np.sum(np.abs(emp_pad - tgt_pad)))
            tol = tolerances.get(key, 0.1)
            violations[key] = max(0.0, diff - tol)
        else:
            val = metrics.get(key)
            if val is None or np.isnan(float(val)) or np.isinf(float(val)):
                violations[key] = float(abs(target)) + 1.0
            else:
                tol = tolerances.get(key, 0.05)
                violations[key] = max(0.0, abs(float(val) - float(target)) - tol)
    return violations


def total_violation(violations: dict[str, float], weights: dict[str, float] | None = None) -> float:
    """Weighted sum of all constraint violations."""
    if weights is None:
        return sum(violations.values())
    return sum(weights.get(k, 1.0) * v for k, v in violations.items())


def is_satisfied(violations: dict[str, float]) -> bool:
    """True if all constraints are satisfied (violation == 0)."""
    return all(v <= 1e-9 for v in violations.values())


# --- Subgraph count metrics (from GGG paper: Kunegis et al. 2023) ---
def triangle_count(G: nx.Graph) -> int:
    """Number of triangles (3-cycles)."""
    return int(sum(nx.triangles(G).values()) // 3)


def square_count(G: nx.Graph) -> int:
    """Approximate number of 4-cycles (squares). Uses A^2 diagonal trick."""
    # Fast: #squares = (tr(A^4) - sum(d_i*(d_i-1)) - 2*tr(A^2)) / 8
    # Use scipy sparse for efficiency
    if G.number_of_nodes() == 0:
        return 0
    A = nx.to_scipy_sparse_array(G, format='csr', dtype=float)
    d = np.array(A.sum(axis=1)).flatten()
    A2 = A @ A
    tr_A4 = float((A2.multiply(A2)).sum())
    tr_A2 = float(A2.diagonal().sum())
    sum_dk2 = float(np.sum(d * (d - 1)))
    return max(0, int((tr_A4 - sum_dk2 - 2*tr_A2) / 8))


def wedge_count(G: nx.Graph) -> int:
    """Number of wedges (2-stars/paths of length 2)."""
    return sum(d * (d - 1) // 2 for _, d in G.degree())


def ggg_subgraph_stats(G: nx.Graph) -> dict:
    """GGG-compatible subgraph count statistics: m, s, t, q."""
    return {
        "m": G.number_of_edges(),
        "s": wedge_count(G),
        "t": triangle_count(G),
        "q": square_count(G),
    }


def relative_error_ggg(G: nx.Graph, G_ref: nx.Graph) -> dict:
    """Relative error E^S = (S(G) - S(G0)) / S(G0) for GGG-style comparison."""
    stats_gen = ggg_subgraph_stats(G)
    stats_ref = ggg_subgraph_stats(G_ref)
    errors = {}
    for k in stats_ref:
        ref_val = stats_ref[k]
        gen_val = stats_gen[k]
        if ref_val != 0:
            errors[k] = (gen_val - ref_val) / ref_val
        else:
            errors[k] = 0.0 if gen_val == 0 else float('inf')
    errors["overall_rmse"] = float(np.sqrt(np.mean([e**2 for e in errors.values() if np.isfinite(e)])))
    return errors


# --- Distribution metrics ---
def local_clustering_distribution(G: nx.Graph, n_bins: int = 20) -> np.ndarray:
    """Normalized histogram of local clustering coefficients."""
    lcc = list(nx.clustering(G).values())
    hist, _ = np.histogram(lcc, bins=n_bins, range=(0, 1), density=False)
    total = hist.sum()
    return hist / total if total > 0 else hist.astype(float)


def spectral_distribution(G: nx.Graph, k: int = 10) -> np.ndarray:
    """Top-k eigenvalues of the normalized Laplacian (sorted ascending)."""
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


METRIC_FUNCTIONS["triangle_count"] = triangle_count
METRIC_FUNCTIONS["wedge_count"] = wedge_count


# ---------------------------------------------------------------------------
# Extended metrics for Phase 3+ (assortativity already in METRIC_FUNCTIONS)
# ---------------------------------------------------------------------------

def mean_betweenness_centrality(G: nx.Graph, normalized: bool = True, k_approx: int | None = None) -> float:
    """
    Mean node betweenness centrality.

    Parameters
    ----------
    k_approx : int or None
        If given, use k-sample approximation (O(k*N) vs exact O(VE)).
        For N > 500, recommend k_approx = min(200, N//5).
    """
    if G.number_of_nodes() <= 1:
        return 0.0
    try:
        if k_approx is not None:
            bc = nx.betweenness_centrality(G, k=k_approx, normalized=normalized)
        else:
            bc = nx.betweenness_centrality(G, normalized=normalized)
        return float(np.mean(list(bc.values())))
    except Exception:
        return 0.0


def degree_heterogeneity(G: nx.Graph) -> float:
    """κ = <k²>/<k> — epidemic threshold proxy (Pastor-Satorras & Vespignani 2001)."""
    degrees = np.array([d for _, d in G.degree()], dtype=float)
    if degrees.sum() == 0:
        return 0.0
    return float(np.mean(degrees ** 2) / np.mean(degrees))


def k_core_number(G: nx.Graph) -> int:
    """Maximum k such that G has a non-empty k-core subgraph."""
    if G.number_of_edges() == 0:
        return 0
    core = nx.core_number(G)
    return int(max(core.values())) if core else 0


def rich_club_coefficient_mean(G: nx.Graph) -> float:
    """Mean rich-club coefficient averaged over all degree levels."""
    if G.number_of_edges() == 0:
        return 0.0
    try:
        rc = nx.rich_club_coefficient(G, normalized=False)
        if not rc:
            return 0.0
        return float(np.mean(list(rc.values())))
    except Exception:
        return 0.0


def local_efficiency(G: nx.Graph) -> float:
    """Local efficiency = mean of global efficiency of each node's subgraph."""
    return nx.local_efficiency(G)


def network_diameter(G: nx.Graph) -> float:
    """Diameter (longest shortest path) of the largest connected component."""
    if G.number_of_nodes() <= 1:
        return 0.0
    lcc_nodes = max(nx.connected_components(G), key=len)
    G_lcc = G.subgraph(lcc_nodes)
    if G_lcc.number_of_nodes() <= 2:
        return float(G_lcc.number_of_nodes() - 1)
    try:
        return float(nx.diameter(G_lcc))
    except Exception:
        return float("inf")


METRIC_FUNCTIONS["mean_betweenness"] = mean_betweenness_centrality
METRIC_FUNCTIONS["degree_heterogeneity"] = degree_heterogeneity
METRIC_FUNCTIONS["k_core_number"] = k_core_number
METRIC_FUNCTIONS["rich_club_mean"] = rich_club_coefficient_mean
METRIC_FUNCTIONS["local_efficiency"] = local_efficiency
METRIC_FUNCTIONS["diameter"] = network_diameter
