"""
Experiment 20: Multi-Pass Iteration on Real Network Targets

Combines exp17 (multi-pass) with exp19 (real networks).
Tests whether n_passes=5 improves real network reproduction.

Compares single-pass vs n_passes=5 on:
  - karate_club (N=34): C=0.571, APL=2.408, Q=0.411, λ₂=0.247, r=-0.476
  - les_miserables (N=77): C=0.573, APL=2.641, Q=0.473, λ₂=0.114, r=-0.165
  - BA_50 (N=50): C=0.283, APL=2.269, Q=0.302, λ₂=0.359, r=-0.288
  - BA_100 (N=100): C=0.187, APL=2.515, Q=0.352, λ₂=0.335, r=-0.255

Usage:
    python poc/exp20_multipass_real_networks.py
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


TARGETS = [
    {"name": "karate_club",    "n": 34,  "avg_degree": 4.59,
     "clustering": 0.571, "avg_path_length": 2.408, "modularity": 0.411,
     "spectral_gap": 0.247, "assortativity": -0.476},
    {"name": "les_miserables", "n": 77,  "avg_degree": 6.60,
     "clustering": 0.573, "avg_path_length": 2.641, "modularity": 0.473,
     "spectral_gap": 0.114, "assortativity": -0.165},
    {"name": "BA_50",          "n": 50,  "avg_degree": 5.64,
     "clustering": 0.283, "avg_path_length": 2.269, "modularity": 0.302,
     "spectral_gap": 0.359, "assortativity": -0.288},
    {"name": "BA_100",         "n": 100, "avg_degree": 5.82,
     "clustering": 0.187, "avg_path_length": 2.515, "modularity": 0.352,
     "spectral_gap": 0.335, "assortativity": -0.255},
]


def run_reproduction(target: dict, n_passes: int, n_trials: int) -> list[dict]:
    name = target["name"]
    n = target["n"]
    avg_deg = target["avg_degree"]
    c_t   = round(target["clustering"], 3)
    apl_t = round(target["avg_path_length"], 3)
    q_t   = round(target["modularity"], 3)
    lam_t = round(max(0.03, target["spectral_gap"]), 3)
    r_t   = round(target["assortativity"], 3)

    spec = ConstraintSpec(
        n_nodes=n, avg_degree=avg_deg,
        clustering=c_t, avg_path_length=apl_t, modularity=q_t,
        spectral_gap=lam_t, assortativity=r_t,
        tolerances=TOLERANCES,
    )

    rows = []
    for trial in range(n_trials):
        t0 = time.time()
        try:
            gen = CHDGN(spec, n_passes=n_passes, verbose=False)
            G = gen.generate()
            elapsed = time.time() - t0
            m = compute_metrics(G, METRIC_KEYS)
            sat = {k: abs(m.get(k, 99) - v) <= TOLERANCES.get(k, 0.05)
                   for k, v in zip(METRIC_KEYS, [c_t, apl_t, q_t, lam_t, r_t])}
            row = {
                "target_name": name, "n_passes": n_passes, "trial": trial, "elapsed": elapsed,
                **{f"{k}_sat": sat[k] for k in METRIC_KEYS},
                "n_constraints_met": sum(sat.values()),
                "overall_satisfied": int(all(sat.values())),
                "reproduction_score": sum(sat.values()) / len(sat),
            }
        except Exception as e:
            row = {"target_name": name, "n_passes": n_passes, "trial": trial,
                   "error": str(e), "n_constraints_met": 0,
                   "overall_satisfied": 0, "reproduction_score": 0.0}
        rows.append(row)
    return rows


def main():
    logger.info("=" * 65)
    logger.info("Experiment 20: Multi-Pass Iteration on Real Networks")
    logger.info(f"  Comparing n_passes=1 vs n_passes=5 on {len(TARGETS)} networks")
    logger.info("=" * 65)

    all_rows = []
    summary = []

    for target in TARGETS:
        name = target["name"]
        logger.info(f"\n--- {name} (N={target['n']}) ---")

        for n_passes in [1, 5]:
            logger.info(f"  n_passes={n_passes}:")
            rows = run_reproduction(target, n_passes, N_TRIALS)
            all_rows += rows
            sat_rate = np.mean([r["overall_satisfied"] for r in rows]) * 100
            mean_score = np.mean([r["reproduction_score"] for r in rows])
            logger.info(
                f"    Overall: {sat_rate:.0f}%, score={mean_score:.3f}, "
                f"constraints={np.mean([r['n_constraints_met'] for r in rows]):.1f}/5"
            )
            summary.append({
                "name": name, "n": target["n"],
                "n_passes": n_passes,
                "overall_sat_pct": sat_rate,
                "mean_score": mean_score,
                "mean_constraints_met": np.mean([r["n_constraints_met"] for r in rows]),
            })

    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS_DIR / "exp20_multipass_real.csv", index=False)

    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(RESULTS_DIR / "exp20_summary.csv", index=False)

    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY: single-pass vs multi-pass on real networks")
    logger.info("=" * 65)
    for name in [t["name"] for t in TARGETS]:
        rows_1 = [r for r in summary if r["name"] == name and r["n_passes"] == 1]
        rows_5 = [r for r in summary if r["name"] == name and r["n_passes"] == 5]
        if rows_1 and rows_5:
            logger.info(
                f"  {name:20s}: 1-pass={rows_1[0]['overall_sat_pct']:.0f}% → "
                f"5-pass={rows_5[0]['overall_sat_pct']:.0f}% "
                f"(score: {rows_1[0]['mean_score']:.3f} → {rows_5[0]['mean_score']:.3f})"
            )

    logger.info(f"\nResults saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
