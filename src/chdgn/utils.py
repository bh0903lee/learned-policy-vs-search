"""Utility functions: visualization, diversity metrics, baseline wrappers."""

from __future__ import annotations

import logging
from typing import Any

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Diversity metrics between generated networks
# ---------------------------------------------------------------------------

def graph_edit_distance_approx(G1: nx.Graph, G2: nx.Graph) -> float:
    """
    Approximate graph edit distance between two graphs of the same size.
    Uses symmetric edge difference (fast approximation).
    """
    if G1.number_of_nodes() != G2.number_of_nodes():
        return float("inf")
    edges1 = set(frozenset(e) for e in G1.edges())
    edges2 = set(frozenset(e) for e in G2.edges())
    return float(len(edges1.symmetric_difference(edges2)))


def edge_overlap(G1: nx.Graph, G2: nx.Graph) -> float:
    """Fraction of edges shared between G1 and G2 (Jaccard similarity)."""
    edges1 = set(frozenset(e) for e in G1.edges())
    edges2 = set(frozenset(e) for e in G2.edges())
    if not edges1 and not edges2:
        return 1.0
    intersection = len(edges1 & edges2)
    union = len(edges1 | edges2)
    return intersection / union if union > 0 else 0.0


def batch_diversity(graphs: list[nx.Graph]) -> dict[str, float]:
    """
    Compute pairwise diversity statistics for a batch of graphs.
    Returns mean/std of pairwise GED and edge overlap.
    """
    n = len(graphs)
    if n < 2:
        return {"mean_ged": 0.0, "std_ged": 0.0, "mean_overlap": 1.0}

    geds, overlaps = [], []
    for i in range(n):
        for j in range(i + 1, n):
            geds.append(graph_edit_distance_approx(graphs[i], graphs[j]))
            overlaps.append(edge_overlap(graphs[i], graphs[j]))

    return {
        "mean_ged": float(np.mean(geds)),
        "std_ged": float(np.std(geds)),
        "mean_overlap": float(np.mean(overlaps)),
        "std_overlap": float(np.std(overlaps)),
        "min_overlap": float(np.min(overlaps)),
    }


# ---------------------------------------------------------------------------
# Baseline network generators (for comparison)
# ---------------------------------------------------------------------------

def generate_er_baseline(n: int, m: int) -> nx.Graph:
    """Erdős-Rényi G(n, m) — baseline with no constraint satisfaction."""
    return nx.gnm_random_graph(n, m)


def generate_ba_baseline(n: int, m_ba: int) -> nx.Graph:
    """Barabási-Albert model — power-law degree, no explicit constraint control."""
    return nx.barabasi_albert_graph(n, m_ba)


def generate_ws_baseline(n: int, k: int, p: float) -> nx.Graph:
    """Watts-Strogatz small-world model."""
    return nx.watts_strogatz_graph(n, k, p)


def generate_lfr_baseline(
    n: int,
    tau1: float = 3.0,
    tau2: float = 1.5,
    mu: float = 0.3,
    avg_degree: int = 5,
    min_community: int = 10,
) -> nx.Graph | None:
    """LFR benchmark graph — closest classical baseline to multi-constraint generation."""
    try:
        G = nx.generators.community.LFR_benchmark_graph(
            n=n,
            tau1=tau1,
            tau2=tau2,
            mu=mu,
            average_degree=avg_degree,
            min_community=min_community,
            seed=None,
        )
        return nx.Graph(G)
    except Exception as e:
        logger.warning(f"LFR generation failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Visualization (optional, requires matplotlib)
# ---------------------------------------------------------------------------

def plot_metrics_radar(
    metrics_list: list[dict[str, Any]],
    labels: list[str],
    targets: dict[str, float] | None = None,
    metric_keys: list[str] | None = None,
    ax=None,
) -> None:
    """Radar chart comparing metrics of multiple networks."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        logger.warning("matplotlib not available; skipping plot.")
        return

    if metric_keys is None:
        metric_keys = ["clustering", "avg_path_length", "modularity", "spectral_gap"]

    n_metrics = len(metric_keys)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    if ax is None:
        fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(6, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(metrics_list)))
    for metrics, label, color in zip(metrics_list, labels, colors):
        values = [float(metrics.get(k, 0.0)) for k in metric_keys]
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=label, color=color)
        ax.fill(angles, values, alpha=0.1, color=color)

    if targets:
        tgt_values = [float(targets.get(k, 0.0)) for k in metric_keys]
        tgt_values += tgt_values[:1]
        ax.plot(angles, tgt_values, "k--", linewidth=2, label="Target")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_keys)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.set_title("Network Metric Comparison")


def plot_degree_distribution(G: nx.Graph, target_gamma: float | None = None, ax=None) -> None:
    """Log-log plot of degree distribution."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    degrees = sorted([d for _, d in G.degree()])
    deg_vals, counts = np.unique(degrees, return_counts=True)
    ax.scatter(deg_vals, counts / counts.sum(), s=20, alpha=0.7, label="Empirical")

    if target_gamma is not None:
        ks = np.arange(1, deg_vals.max() + 1, dtype=float)
        probs = ks ** (-target_gamma)
        probs /= probs.sum()
        ax.plot(ks, probs, "r--", label=f"Power-law γ={target_gamma:.1f}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Degree k")
    ax.set_ylabel("P(k)")
    ax.legend()
    ax.set_title("Degree Distribution")
