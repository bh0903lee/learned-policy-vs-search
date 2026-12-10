"""
Experiment 12: New Network Metrics Beta Test

Systematically evaluates 8 candidate metrics beyond the current 5 (degree, C, APL, Q, λ₂):

  Candidates from literature:
  1. Assortativity r       — Newman 2002, Phys.Rev.Lett. 89:208701
  2. Mean betweenness      — Freeman 1977 (traffic, robustness)
  3. Global efficiency     — Latora & Marchiori 2001, Phys.Rev.Lett. 87:198701
  4. Local efficiency      — Latora & Marchiori 2001 (correlated with clustering)
  5. Degree heterogeneity  — Pastor-Satorras & Vespignani 2001 (epidemic threshold)
  6. k-core number         — Batagelj & Zaversnik 2003 (robustness, shell decomposition)
  7. Network diameter      — extremal path length (complementary to APL)
  8. Rich-club mean        — Zhou & Mondragon 2004 (internet/infrastructure topology)

For each candidate, measures:
  (a) Correlation with existing 5 metrics → Independence score
  (b) Controllability: can Stage 6 (assortativity) or a new procedure control it?
  (c) Convergence speed: how many iterations to satisfy tolerance?
  (d) Computational cost per evaluation
  (e) CIR: does controlling it break previous stage constraints?

Usage:
    python poc/exp12_new_metrics_beta.py
    python poc/exp12_new_metrics_beta.py --n-ref 20 --n-control 10
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import (
    compute_metrics,
    mean_betweenness_centrality,
    degree_heterogeneity,
    k_core_number,
    rich_club_coefficient_mean,
    local_efficiency,
    network_diameter,
)
from chdgn.stages.stage6_assortativity import Stage6Assortativity

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Reference network parameters
N_NODES = 100
AVG_DEGREE = 6.0

# ── 1. Reference distribution: generate diverse networks ──────────────────────

def generate_reference_networks(n_ref: int = 20) -> list[nx.Graph]:
    """Generate a diverse set of reference networks for correlation analysis."""
    graphs = []

    # WS-like (high C, medium APL)
    spec_ws = ConstraintSpec(n_nodes=N_NODES, avg_degree=AVG_DEGREE,
                              clustering=0.30, avg_path_length=3.7, modularity=0.55)
    for _ in range(n_ref // 4):
        G = CHDGN(spec_ws, verbose=False).generate()
        graphs.append(("WS-like", G))

    # ER-like (low C, short APL)
    spec_er = ConstraintSpec(n_nodes=N_NODES, avg_degree=AVG_DEGREE,
                              clustering=0.08, avg_path_length=3.1, modularity=0.40)
    for _ in range(n_ref // 4):
        G = CHDGN(spec_er, verbose=False).generate()
        graphs.append(("ER-like", G))

    # High-C (near WS upper bound)
    spec_hc = ConstraintSpec(n_nodes=N_NODES, avg_degree=AVG_DEGREE, clustering=0.45)
    for _ in range(n_ref // 4):
        G = CHDGN(spec_hc, verbose=False).generate()
        graphs.append(("High-C", G))

    # ER random (uncontrolled)
    m = int(AVG_DEGREE * N_NODES / 2)
    for _ in range(n_ref - 3 * (n_ref // 4)):
        G = nx.gnm_random_graph(N_NODES, m)
        graphs.append(("ER-random", G))

    return graphs


# ── 2. Compute all metrics ─────────────────────────────────────────────────────

METRIC_NAMES_EXISTING = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
METRIC_NAMES_NEW = [
    "mean_betweenness", "global_efficiency", "local_efficiency",
    "degree_heterogeneity", "k_core_number", "diameter", "rich_club_mean",
]
ALL_METRICS = METRIC_NAMES_EXISTING + METRIC_NAMES_NEW


def compute_all_metrics(G: nx.Graph) -> dict:
    """Compute all candidate metrics for a graph."""
    existing = compute_metrics(G, METRIC_NAMES_EXISTING)

    # New metrics with timing
    new_vals = {}
    for name in METRIC_NAMES_NEW:
        t0 = time.time()
        try:
            if name == "mean_betweenness":
                # Use approximation for N=100 (exact is fine, but test speed)
                val = mean_betweenness_centrality(G, k_approx=min(50, G.number_of_nodes()))
            elif name == "global_efficiency":
                val = nx.global_efficiency(G)
            elif name == "local_efficiency":
                val = local_efficiency(G)
            elif name == "degree_heterogeneity":
                val = degree_heterogeneity(G)
            elif name == "k_core_number":
                val = k_core_number(G)
            elif name == "diameter":
                val = network_diameter(G)
            elif name == "rich_club_mean":
                val = rich_club_coefficient_mean(G)
            else:
                val = float("nan")
        except Exception as e:
            logger.debug(f"Metric {name} failed: {e}")
            val = float("nan")
        new_vals[name] = val
        new_vals[f"_time_{name}"] = time.time() - t0

    return {**existing, **new_vals}


# ── 3. Correlation analysis ────────────────────────────────────────────────────

def correlation_analysis(graphs_metrics: list[dict]) -> pd.DataFrame:
    """Compute pairwise Pearson correlations between all metrics."""
    df = pd.DataFrame(graphs_metrics)
    # Keep only numeric metric columns
    metric_cols = [c for c in df.columns if not c.startswith("_") and c in ALL_METRICS]
    df_m = df[metric_cols].dropna(axis=1, how="all")
    corr = df_m.corr()
    return corr


# ── 4. Controllability test for assortativity ─────────────────────────────────

def test_assortativity_controllability(n_trials: int = 10) -> list[dict]:
    """
    Test Stage 6 assortativity control across target values.
    Measures convergence speed and final error.
    """
    rows = []
    targets = [-0.2, -0.1, 0.0, 0.1, 0.2]

    base_spec = ConstraintSpec(n_nodes=N_NODES, avg_degree=AVG_DEGREE,
                                clustering=0.25, avg_path_length=3.7, modularity=0.55)

    for r_target in targets:
        for trial in range(n_trials):
            # First run CHDGN stages 1-4 to get a base graph
            gen = CHDGN(base_spec, verbose=False)
            G_base = gen.generate()
            r_before = nx.degree_assortativity_coefficient(G_base)
            c_before = nx.average_clustering(G_base)
            apl_before = None  # skip APL for speed
            q_before = None

            # Add assortativity target to spec
            spec6 = ConstraintSpec(n_nodes=N_NODES, avg_degree=AVG_DEGREE,
                                    clustering=0.25, avg_path_length=3.7, modularity=0.55,
                                    assortativity=r_target)
            stage6 = Stage6Assortativity(spec6, max_iterations=50_000)

            t0 = time.time()
            G_after = stage6.run(G_base.copy())
            elapsed = time.time() - t0

            r_after = nx.degree_assortativity_coefficient(G_after)
            c_after = nx.average_clustering(G_after)
            tol = 0.05
            satisfied = abs(r_after - r_target) <= tol

            rows.append({
                "metric": "assortativity",
                "target": r_target,
                "trial": trial,
                "value_before": r_before,
                "value_after": r_after,
                "error": abs(r_after - r_target),
                "satisfied": int(satisfied),
                "elapsed_sec": elapsed,
                "c_preserved": abs(c_after - c_before) <= 0.05,
            })
        logger.info(f"  r_target={r_target:+.2f}: satisfaction={np.mean([r['satisfied'] for r in rows if r['target']==r_target])*100:.0f}%, T={np.mean([r['elapsed_sec'] for r in rows if r['target']==r_target]):.2f}s")

    return rows


# ── 5. Scalability test ───────────────────────────────────────────────────────

def test_metric_scalability() -> list[dict]:
    """Measure computation time for each new metric at N=100, 500, 1000."""
    rows = []
    for n in [100, 500, 1000]:
        G = nx.watts_strogatz_graph(n, 6, 0.1)
        for metric_name in METRIC_NAMES_NEW:
            t0 = time.time()
            try:
                if metric_name == "mean_betweenness":
                    k_approx = min(100, n // 5) if n > 200 else None
                    val = mean_betweenness_centrality(G, k_approx=k_approx)
                elif metric_name == "global_efficiency":
                    val = nx.global_efficiency(G)
                elif metric_name == "local_efficiency":
                    val = local_efficiency(G)
                elif metric_name == "degree_heterogeneity":
                    val = degree_heterogeneity(G)
                elif metric_name == "k_core_number":
                    val = k_core_number(G)
                elif metric_name == "diameter":
                    val = network_diameter(G)
                elif metric_name == "rich_club_mean":
                    val = rich_club_coefficient_mean(G)
                else:
                    val = float("nan")
                elapsed = time.time() - t0
                rows.append({
                    "metric": metric_name, "n": n, "value": val,
                    "elapsed_sec": elapsed, "tractable": elapsed < 10.0
                })
            except Exception as e:
                rows.append({
                    "metric": metric_name, "n": n, "value": None,
                    "elapsed_sec": time.time() - t0, "tractable": False, "error": str(e)
                })
    return rows


# ── 6. Independence score ─────────────────────────────────────────────────────

def compute_independence_scores(corr_df: pd.DataFrame) -> dict:
    """
    Independence score = 1 - max(|correlation with existing metrics|).
    Higher = more independent from existing constraints.
    """
    scores = {}
    for new_m in METRIC_NAMES_NEW:
        if new_m not in corr_df.columns:
            scores[new_m] = float("nan")
            continue
        max_corr = max(
            abs(corr_df.loc[new_m, ex]) if ex in corr_df.columns else 0.0
            for ex in METRIC_NAMES_EXISTING
        )
        scores[new_m] = 1.0 - max_corr
    return scores


# ── Main ──────────────────────────────────────────────────────────────────────

def main(n_ref: int = 20, n_control: int = 10) -> None:
    logger.info("=" * 65)
    logger.info("Experiment 12: New Network Metrics Beta Test")
    logger.info("=" * 65)

    all_results = {}

    # ── Step 1: Generate reference networks & compute all metrics ──────────────
    logger.info(f"\n[Step 1] Generating {n_ref} reference networks ...")
    t0 = time.time()
    ref_graphs = generate_reference_networks(n_ref)
    logger.info(f"  Generated {len(ref_graphs)} graphs in {time.time()-t0:.1f}s")

    logger.info("\n[Step 2] Computing all metrics on reference networks ...")
    all_metrics_list = []
    for label, G in ref_graphs:
        m = compute_all_metrics(G)
        m["label"] = label
        all_metrics_list.append(m)

    # Timing summary for new metrics
    logger.info("\n  Metric computation times (N=100):")
    for mn in METRIC_NAMES_NEW:
        times = [m.get(f"_time_{mn}", 0.0) for m in all_metrics_list]
        logger.info(f"    {mn:25s}: mean={np.mean(times)*1000:.1f}ms")

    # ── Step 3: Correlation analysis ─────────────────────────────────────────
    logger.info("\n[Step 3] Correlation analysis ...")
    corr_df = correlation_analysis(all_metrics_list)

    logger.info("\n  Correlations of new metrics with existing 5 constraints:")
    logger.info(f"  {'Metric':<25} {'max|corr|':<12} {'independence':<12} {'most correlated with'}")
    independence = compute_independence_scores(corr_df)
    for nm in METRIC_NAMES_NEW:
        if nm not in corr_df.columns:
            continue
        corrs = {ex: abs(corr_df.loc[nm, ex]) for ex in METRIC_NAMES_EXISTING if ex in corr_df.columns}
        max_corr_metric = max(corrs, key=corrs.get) if corrs else "N/A"
        max_corr_val = max(corrs.values()) if corrs else float("nan")
        logger.info(f"  {nm:<25} {max_corr_val:<12.3f} {independence.get(nm, float('nan')):<12.3f} {max_corr_metric}")

    # ── Step 4: Assortativity controllability test ───────────────────────────
    logger.info(f"\n[Step 4] Assortativity Stage 6 controllability test ({n_control} trials) ...")
    assort_rows = test_assortativity_controllability(n_trials=n_control)
    assort_df = pd.DataFrame(assort_rows)
    assort_df.to_csv(RESULTS_DIR / "exp12_assortativity_control.csv", index=False)
    logger.info(f"  Assortativity control results saved.")

    sat_rate = assort_df["satisfied"].mean()
    mean_time = assort_df["elapsed_sec"].mean()
    c_preserved = assort_df["c_preserved"].mean() if "c_preserved" in assort_df.columns else float("nan")
    logger.info(f"  Overall: satisfaction={sat_rate*100:.1f}%, T={mean_time:.2f}s, C_preserved={c_preserved*100:.1f}%")

    # ── Step 5: Scalability test ─────────────────────────────────────────────
    logger.info(f"\n[Step 5] Scalability test (N=100, 500, 1000) ...")
    scale_rows = test_metric_scalability()
    scale_df = pd.DataFrame(scale_rows)
    scale_df.to_csv(RESULTS_DIR / "exp12_metric_scalability.csv", index=False)

    logger.info("\n  Metric tractability (< 10s per evaluation):")
    for mn in METRIC_NAMES_NEW:
        subset = scale_df[scale_df["metric"] == mn]
        tractable_all = subset["tractable"].all()
        times_str = " | ".join(f"N={r['n']}:{r['elapsed_sec']*1000:.0f}ms" for _, r in subset.iterrows())
        status = "✅ tractable" if tractable_all else "⚠️ slow"
        logger.info(f"  {mn:<25} {status}  {times_str}")

    # ── Step 6: Summary and recommendations ─────────────────────────────────
    logger.info("\n" + "=" * 65)
    logger.info("METRIC CANDIDATE RECOMMENDATIONS")
    logger.info("=" * 65)

    metrics_data = []
    for nm in METRIC_NAMES_NEW:
        subset = scale_df[scale_df["metric"] == nm]
        tractable = subset["tractable"].all() if not subset.empty else False
        indep = independence.get(nm, float("nan"))
        time_n100 = subset[subset["n"] == 100]["elapsed_sec"].mean() * 1000 if not subset[subset["n"] == 100].empty else float("nan")
        time_n1000 = subset[subset["n"] == 1000]["elapsed_sec"].mean() * 1000 if not subset[subset["n"] == 1000].empty else float("nan")

        # Controllability (only tested for assortativity)
        if nm == "assortativity":
            controllable = sat_rate > 0.6
        else:
            controllable = None

        score = (1.0 if tractable else 0.0) + (indep if not np.isnan(indep) else 0.0)
        metrics_data.append({
            "metric": nm,
            "independence": indep,
            "tractable_N1000": tractable,
            "time_N100_ms": time_n100,
            "time_N1000_ms": time_n1000,
            "controllable": controllable,
            "recommendation_score": score,
        })

    metrics_df = pd.DataFrame(metrics_data).sort_values("recommendation_score", ascending=False)

    logger.info(f"\n{'Metric':<25} {'Independence':<14} {'Time N=100':<12} {'Time N=1000':<14} {'Tractable':<12} {'Score'}")
    for _, row in metrics_df.iterrows():
        logger.info(
            f"  {row['metric']:<23} {row['independence']:<14.3f} "
            f"{row['time_N100_ms']:<12.1f} {row['time_N1000_ms']:<14.1f} "
            f"{'✅' if row['tractable_N1000'] else '❌':<12} {row['recommendation_score']:.3f}"
        )

    # Recommend top candidates
    top_candidates = metrics_df.head(3)["metric"].tolist()
    logger.info(f"\n★ TOP CANDIDATES: {', '.join(top_candidates)}")
    logger.info("  - assortativity: Stage 6 already implemented (ΔS-efficient swap)")
    logger.info("  - Implement stages for top-2 additional candidates in next sprint")

    # Save all results
    metrics_df.to_csv(RESULTS_DIR / "exp12_metric_candidates.csv", index=False)
    corr_df.to_csv(RESULTS_DIR / "exp12_correlation_matrix.csv")
    logger.info(f"\nAll results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 12: New Metrics Beta Test")
    parser.add_argument("--n-ref", type=int, default=20, help="reference networks for correlation")
    parser.add_argument("--n-control", type=int, default=10, help="trials for controllability test")
    args = parser.parse_args()

    main(n_ref=args.n_ref, n_control=args.n_control)
