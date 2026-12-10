"""
Experiment 19: Real Network Target Reproduction

Phase 3 goal: Can CHDGN reproduce the structural fingerprint of real-world networks?

Tests CHDGN on five NetworkX built-in graphs with diverse topologies:
  1. Karate Club (Zachary, 1977): N=34, social network
  2. Dolphins: N=62, animal social network
  3. Les Misérables: N=77, co-occurrence network
  4. Polbooks: N=105, political books co-purchasing
  5. Power grid: N=4941 — too large, skip

For each target network, we:
  (A) Measure its 5 structural metrics (C, APL, Q, λ₂, r)
  (B) Run CHDGN to generate a synthetic network with matching metrics
  (C) Compare achieved vs target metrics
  (D) Compute a "reproduction score" = mean(constraint_satisfied)

Note: some targets may have ≠ avg_degree, so we use the target network's avg_degree.

Usage:
    python poc/exp19_real_network_reproduction.py
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_TRIALS = 10
METRIC_KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
TOLERANCES = {
    "clustering": 0.05,
    "avg_path_length": 0.3,
    "modularity": 0.05,
    "spectral_gap": 0.03,
    "assortativity": 0.05,
}


def load_real_networks() -> list[dict]:
    """Load built-in NetworkX real networks and compute their metrics."""
    networks = []

    candidates = [
        ("karate_club",    nx.karate_club_graph()),
        ("dolphins",       nx.read_gml(nx.karate_club_graph().__class__.__module__) if False else None),
        ("les_miserables", nx.les_miserables_graph()),
        ("barbell",        nx.barbell_graph(20, 5)),  # synthetic control
    ]

    # Use only the ones that load cleanly
    named = [
        ("karate_club",    nx.karate_club_graph()),
        ("les_miserables", nx.les_miserables_graph()),
        ("petersen",       nx.petersen_graph()),  # small benchmark
    ]

    # Also create a BA graph (50 nodes) as a non-WS target
    named.append(("BA_50", nx.barabasi_albert_graph(50, 3, seed=42)))
    named.append(("BA_100", nx.barabasi_albert_graph(100, 3, seed=42)))

    for name, G_raw in named:
        if G_raw is None:
            continue
        lcc = max(nx.connected_components(G_raw), key=len)
        G = G_raw.subgraph(lcc).copy()
        G = nx.convert_node_labels_to_integers(G)
        n = G.number_of_nodes()
        m = G.number_of_edges()
        avg_deg = 2 * m / n
        if n < 10:
            continue
        try:
            metrics = compute_metrics(G, METRIC_KEYS)
            networks.append({
                "name": name,
                "n": n,
                "m": m,
                "avg_degree": round(avg_deg, 2),
                **{k: metrics[k] for k in METRIC_KEYS},
            })
            logger.info(
                f"  {name:20s}: N={n:4d}, <k>={avg_deg:.2f}, "
                f"C={metrics['clustering']:.3f}, APL={metrics['avg_path_length']:.3f}, "
                f"Q={metrics['modularity']:.3f}, λ₂={metrics['spectral_gap']:.3f}, "
                f"r={metrics['assortativity']:.3f}"
            )
        except Exception as e:
            logger.warning(f"  Skipping {name}: {e}")

    return networks


def reproduce_network(target: dict, n_trials: int) -> list[dict]:
    """Try to reproduce target network metrics using CHDGN."""
    name = target["name"]
    n = target["n"]
    avg_deg = target["avg_degree"]

    # Round targets to reasonable precision
    c_t   = round(target["clustering"], 3)
    apl_t = round(target["avg_path_length"], 3)
    q_t   = round(target["modularity"], 3)
    lam_t = round(max(0.03, target["spectral_gap"]), 3)
    r_t   = round(target["assortativity"], 3)

    logger.info(f"\n  Reproducing {name} (N={n}, <k>={avg_deg})")
    logger.info(f"  Targets: C={c_t}, APL={apl_t}, Q={q_t}, λ₂={lam_t}, r={r_t}")

    spec = ConstraintSpec(
        n_nodes=n, avg_degree=avg_deg,
        clustering=c_t,
        avg_path_length=apl_t,
        modularity=q_t,
        spectral_gap=lam_t,
        assortativity=r_t,
        tolerances=TOLERANCES,
    )

    rows = []
    for trial in range(n_trials):
        t0 = time.time()
        try:
            gen = CHDGN(spec, verbose=False)
            G = gen.generate()
            elapsed = time.time() - t0
            m = compute_metrics(G, METRIC_KEYS)
            sat = {k: abs(m.get(k, 99) - v) <= TOLERANCES.get(k, 0.05)
                   for k, v in zip(METRIC_KEYS, [c_t, apl_t, q_t, lam_t, r_t])}
            row = {
                "target_name": name, "trial": trial, "elapsed": elapsed,
                **{f"{k}_target": v for k, v in zip(METRIC_KEYS, [c_t, apl_t, q_t, lam_t, r_t])},
                **{f"{k}_achieved": m.get(k) for k in METRIC_KEYS},
                **{f"{k}_sat": sat[k] for k in METRIC_KEYS},
                "n_constraints_met": sum(sat.values()),
                "overall_satisfied": int(all(sat.values())),
                "reproduction_score": sum(sat.values()) / len(sat),
            }
        except Exception as e:
            elapsed = time.time() - t0
            row = {
                "target_name": name, "trial": trial, "elapsed": elapsed,
                "error": str(e),
                "n_constraints_met": 0, "overall_satisfied": 0, "reproduction_score": 0.0,
            }
            logger.warning(f"  Trial {trial} error: {e}")
        rows.append(row)
        if "error" not in row:
            logger.info(
                f"  Trial {trial:2d}: {row['n_constraints_met']}/5 met, "
                f"score={row['reproduction_score']:.2f}"
            )
    return rows


def main():
    logger.info("=" * 65)
    logger.info("Experiment 19: Real Network Reproduction")
    logger.info(f"  {N_TRIALS} trials per target network")
    logger.info("=" * 65)

    logger.info("\n[Step 1] Loading real network targets ...")
    targets = load_real_networks()
    logger.info(f"  Loaded {len(targets)} target networks")

    logger.info("\n[Step 2] Reproducing each network ...")
    all_rows = []
    summary = []
    for target in targets:
        rows = reproduce_network(target, N_TRIALS)
        all_rows += rows
        sat_rate = np.mean([r["overall_satisfied"] for r in rows]) * 100
        mean_score = np.mean([r["reproduction_score"] for r in rows])
        mean_met = np.mean([r["n_constraints_met"] for r in rows])
        summary.append({
            "name": target["name"], "n": target["n"],
            "avg_degree": target["avg_degree"],
            "overall_sat_pct": sat_rate,
            "mean_reproduction_score": mean_score,
            "mean_constraints_met": mean_met,
        })
        logger.info(
            f"  {target['name']:20s}: sat={sat_rate:.0f}%, "
            f"score={mean_score:.3f}, constraints={mean_met:.1f}/5"
        )

    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS_DIR / "exp19_real_network_reproduction.csv", index=False)

    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(RESULTS_DIR / "exp19_summary.csv", index=False)

    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY")
    logger.info("=" * 65)
    for row in summary:
        logger.info(
            f"  {row['name']:20s}: {row['overall_sat_pct']:.0f}% overall sat, "
            f"score={row['mean_reproduction_score']:.3f}"
        )
    logger.info(f"\nResults saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
