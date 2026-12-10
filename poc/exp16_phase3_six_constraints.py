"""
Experiment 16: Phase 3 Entry — 6-Constraint Generation + Constraint Compatibility

Phase 3 transitions from "algorithm validation" to "real-network-ready generation".

Part A: 6-constraint simultaneous generation (C + APL + Q + λ₂ + r)
  - Tests all 6 stages together on N=200
  - r_target = -0.10 (negative assortativity, feasible for WS graphs)
  - λ₂_target = 0.15 (typical Fiedler value for WS-like graphs)

Part B: Constraint compatibility analysis
  - Generate 500 reference WS-derived networks at N=200
  - Compute all 6 constraint metrics
  - Build pairwise Pearson correlation matrix
  - Identify truly independent vs correlated constraint pairs
  - Output: "Phase 3 constraint independence map"

Part C: Semi-real network target reproduction
  - Use WS-100 network (from exp07: C=0.443, APL=3.618, Q=0.613)
  - Extend to 6-constraint target by adding: λ₂, r, assortativity from WS-100
  - Run CHDGN with 6 constraints → measure all 6

Usage:
    python poc/exp16_phase3_six_constraints.py
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import networkx.algorithms.community as nx_comm
import numpy as np
import pandas as pd
from scipy import stats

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

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Part A: 6-constraint generation
# ---------------------------------------------------------------------------

def run_6constraint(n: int, c: float, apl: float, q: float,
                    lam2: float, r: float, n_trials: int = 10) -> list[dict]:
    """Run full 6-stage CHDGN with 5 structural constraints."""
    spec = ConstraintSpec(
        n_nodes=n, avg_degree=6.0,
        clustering=c,
        avg_path_length=apl,
        modularity=q,
        spectral_gap=lam2,
        assortativity=r,
        tolerances={
            "clustering": 0.05,
            "avg_path_length": 0.3,
            "modularity": 0.05,
            "spectral_gap": 0.05,
            "assortativity": 0.05,
        },
    )
    rows = []
    for trial in range(n_trials):
        t0 = time.time()
        try:
            gen = CHDGN(spec, verbose=False)
            G = gen.generate()
            elapsed = time.time() - t0
            keys = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
            m = compute_metrics(G, keys)
            tols = spec.tolerances
            satisfied_each = {k: abs(m.get(k, 99) - v) <= tols.get(k, 0.05)
                              for k, v in [("clustering", c), ("avg_path_length", apl),
                                           ("modularity", q), ("spectral_gap", lam2),
                                           ("assortativity", r)]}
            overall_sat = all(satisfied_each.values())
            n_sat_constraints = sum(satisfied_each.values())
            row = {
                "n": n, "trial": trial, "elapsed": elapsed,
                "c_target": c, "apl_target": apl, "q_target": q,
                "lam2_target": lam2, "r_target": r,
                **{f"{k}_achieved": m.get(k) for k in keys},
                **{f"{k}_sat": satisfied_each.get(k) for k in satisfied_each},
                "overall_satisfied": int(overall_sat),
                "n_constraints_met": n_sat_constraints,
            }
        except Exception as e:
            elapsed = time.time() - t0
            row = {"n": n, "trial": trial, "elapsed": elapsed, "error": str(e),
                   "overall_satisfied": 0, "n_constraints_met": 0}
            logger.warning(f"  Trial {trial} failed: {e}")
        rows.append(row)
        if "error" not in row:
            logger.info(
                f"  Trial {trial}: C={m.get('clustering'):.3f}, "
                f"APL={m.get('avg_path_length'):.3f}, Q={m.get('modularity'):.3f}, "
                f"λ₂={m.get('spectral_gap'):.3f}, r={m.get('assortativity'):.3f} "
                f"| {n_sat_constraints}/5 constraints met"
            )
    return rows


# ---------------------------------------------------------------------------
# Part B: Constraint compatibility analysis (Pearson correlation matrix)
# ---------------------------------------------------------------------------

ALL_METRICS = [
    "clustering", "avg_path_length", "modularity",
    "spectral_gap", "assortativity",
    "degree_heterogeneity", "k_core_number", "rich_club_mean",
]


def compute_all_metrics(G: nx.Graph) -> dict:
    base = compute_metrics(G, ["clustering", "avg_path_length", "modularity",
                                "spectral_gap", "assortativity"])
    base["degree_heterogeneity"] = degree_heterogeneity(G)
    base["k_core_number"] = float(k_core_number(G))
    base["rich_club_mean"] = rich_club_coefficient_mean(G)
    return base


def build_compatibility_matrix(n_samples: int = 300, n_nodes: int = 200) -> pd.DataFrame:
    """
    Generate diverse networks (varying WS p, k) and compute all metrics.
    Returns DataFrame with one row per network.
    """
    logger.info(f"  Generating {n_samples} diverse networks (N={n_nodes})...")
    rng = np.random.default_rng(42)
    rows = []
    avg_degree = 6.0
    k = max(2, int(avg_degree))

    # Generate diverse WS graphs with varying p
    for i in range(n_samples):
        # Vary rewiring probability to span the (C, APL) spectrum
        p = rng.uniform(0.01, 0.8)
        seed = int(rng.integers(0, 10000))
        G = nx.watts_strogatz_graph(n_nodes, k, p, seed=seed)
        if not nx.is_connected(G):
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
            G = nx.convert_node_labels_to_integers(G)
        try:
            m = compute_all_metrics(G)
            m["p_ws"] = p
            m["seed"] = seed
            rows.append(m)
        except Exception:
            pass  # skip degenerate cases

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part C: WS-100 real network 6-constraint reproduction
# ---------------------------------------------------------------------------

def get_ws100_targets() -> dict:
    """Generate WS-100 reference and extract 6 metric targets."""
    logger.info("  Generating WS-100 reference network (N=100, k=6, p=0.1)...")
    G_ref = nx.watts_strogatz_graph(100, 6, 0.1, seed=42)
    lcc = max(nx.connected_components(G_ref), key=len)
    G_ref = G_ref.subgraph(lcc).copy()
    G_ref = nx.convert_node_labels_to_integers(G_ref)

    m = compute_all_metrics(G_ref)
    m["n"] = G_ref.number_of_nodes()
    m["edges"] = G_ref.number_of_edges()
    logger.info(f"  WS-100 metrics: C={m['clustering']:.3f}, APL={m['avg_path_length']:.3f}, "
                f"Q={m['modularity']:.3f}, λ₂={m['spectral_gap']:.3f}, r={m['assortativity']:.3f}")
    return m


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logger.info("=" * 65)
    logger.info("Experiment 16: Phase 3 — 6-Constraint Generation")
    logger.info("=" * 65)

    # ---- Part A: 6-constraint generation at N=200 ----
    logger.info("\n[Part A] 6-constraint generation: N=200, r=-0.10, λ₂=0.15")

    # Scenario 1: moderate WS-like constraints + negative assortativity
    logger.info("\n  Scenario 1: C=0.25, APL=3.7, Q=0.55, λ₂=0.15, r=-0.10")
    rows_a1 = run_6constraint(
        n=200, c=0.25, apl=3.7, q=0.55, lam2=0.15, r=-0.10, n_trials=10
    )
    sat_a1 = np.mean([r["overall_satisfied"] for r in rows_a1]) * 100
    n_met_a1 = np.mean([r["n_constraints_met"] for r in rows_a1])
    logger.info(f"  → Overall satisfaction: {sat_a1:.0f}%, Mean constraints met: {n_met_a1:.1f}/5")

    # Scenario 2: relaxed tolerances to stress-test all 5 stages
    logger.info("\n  Scenario 2: C=0.25, APL=3.7, Q=0.55, λ₂=0.12, r=-0.20")
    rows_a2 = run_6constraint(
        n=200, c=0.25, apl=3.7, q=0.55, lam2=0.12, r=-0.20, n_trials=10
    )
    sat_a2 = np.mean([r["overall_satisfied"] for r in rows_a2]) * 100
    n_met_a2 = np.mean([r["n_constraints_met"] for r in rows_a2])
    logger.info(f"  → Overall satisfaction: {sat_a2:.0f}%, Mean constraints met: {n_met_a2:.1f}/5")

    df_a = pd.DataFrame(rows_a1 + rows_a2)
    df_a.to_csv(RESULTS_DIR / "exp16_six_constraint.csv", index=False)
    logger.info(f"  Part A results saved.")

    # ---- Part B: Constraint compatibility matrix ----
    logger.info("\n[Part B] Constraint compatibility analysis (300 diverse WS networks, N=200)")
    df_compat = build_compatibility_matrix(n_samples=300, n_nodes=200)
    df_compat.to_csv(RESULTS_DIR / "exp16_constraint_compatibility.csv", index=False)

    # Compute Pearson correlation matrix for the 8 metrics
    metric_cols = [c for c in ALL_METRICS if c in df_compat.columns]
    corr_mat = df_compat[metric_cols].corr(method="pearson")
    corr_mat.to_csv(RESULTS_DIR / "exp16_constraint_pearson_corr.csv")

    logger.info("\n  Pearson correlation matrix (|r| > 0.5 highlighted):")
    logger.info("\n" + corr_mat.round(3).to_string())

    # Independence scores: average |correlation| with other metrics
    ind_scores = {}
    for m in metric_cols:
        others = [x for x in metric_cols if x != m]
        mean_abs_corr = corr_mat.loc[m, others].abs().mean()
        ind_scores[m] = 1 - mean_abs_corr  # higher = more independent

    ind_df = pd.Series(ind_scores).sort_values(ascending=False)
    logger.info("\n  Independence scores (1 - mean|r|, higher = more independent):")
    for name, score in ind_df.items():
        logger.info(f"    {name:30s}: {score:.3f}")

    ind_df.to_csv(RESULTS_DIR / "exp16_independence_scores.csv", header=["independence"])

    # ---- Part C: WS-100 6-constraint reproduction ----
    logger.info("\n[Part C] WS-100 real network target reproduction")
    targets = get_ws100_targets()

    # Round targets and add small slack
    c_t   = round(targets["clustering"], 3)
    apl_t = round(targets["avg_path_length"], 3)
    q_t   = round(targets["modularity"], 3)
    lam_t = round(max(0.05, targets.get("spectral_gap", 0.1)), 3)
    r_t   = round(targets["assortativity"], 3)

    logger.info(f"\n  Targets: C={c_t}, APL={apl_t}, Q={q_t}, λ₂={lam_t}, r={r_t}")
    logger.info(f"  Reproduction at N=100 (same N as reference), 10 trials")

    rows_c = run_6constraint(n=100, c=c_t, apl=apl_t, q=q_t, lam2=lam_t, r=r_t, n_trials=10)
    sat_c = np.mean([r["overall_satisfied"] for r in rows_c]) * 100
    n_met_c = np.mean([r["n_constraints_met"] for r in rows_c])
    logger.info(f"  → Overall satisfaction: {sat_c:.0f}%, Mean constraints met: {n_met_c:.1f}/5")

    df_c = pd.DataFrame(rows_c)
    df_c.to_csv(RESULTS_DIR / "exp16_ws100_reproduction.csv", index=False)

    # ---- Final summary ----
    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY")
    logger.info("=" * 65)
    logger.info(f"  Part A — N=200, 6-constraints (r=-0.10, λ₂=0.15): {sat_a1:.0f}% overall sat, {n_met_a1:.1f}/5 met")
    logger.info(f"  Part A — N=200, 6-constraints (r=-0.20, λ₂=0.12): {sat_a2:.0f}% overall sat, {n_met_a2:.1f}/5 met")
    logger.info(f"  Part C — WS-100 6-constraint reproduction:         {sat_c:.0f}% overall sat, {n_met_c:.1f}/5 met")
    logger.info(f"\n  Most independent constraints (from compatibility analysis):")
    for name, score in ind_df.head(4).items():
        logger.info(f"    {name:30s}: independence={score:.3f}")

    logger.info(f"\nAll results saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
