"""
Experiment 17: Multi-Pass Iteration for 6-Constraint Satisfaction

Core insight from exp16: Stage 4 (modularity rewiring) undoes Stage 2 (clustering).
Single-pass CHDGN achieves only 40% overall satisfaction for 5 constraints at N=200
because later stages break earlier constraints.

This experiment tests a multi-pass (iterative) strategy:
  - Pass 1: run all 6 stages as usual
  - After each pass: check which constraints are violated
  - Re-run violating stages in a targeted correction pass
  - Repeat up to MAX_PASSES outer iterations

Compares:
  (A) Single-pass (current CHDGN baseline)
  (B) Multi-pass with max 3 outer iterations
  (C) Multi-pass with max 5 outer iterations

Target: N=200, C=0.25, APL=3.7, Q=0.55, λ₂=0.15, r=-0.10
(Same as exp16 Scenario 1 for direct comparison)

Usage:
    python poc/exp17_multi_pass_iteration.py
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd

from chdgn import ConstraintSpec
from chdgn.stages.stage1_degree import Stage1DegreeSequence
from chdgn.stages.stage2_clustering import Stage2Clustering
from chdgn.stages.stage3_path import Stage3PathLength
from chdgn.stages.stage4_community import Stage4Community
from chdgn.stages.stage5_spectral import Stage5SpectralGap
from chdgn.stages.stage6_assortativity import Stage6Assortativity
from chdgn.metrics import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N = 200
SPEC = ConstraintSpec(
    n_nodes=N, avg_degree=6.0,
    clustering=0.25,
    avg_path_length=3.7,
    modularity=0.55,
    spectral_gap=0.15,
    assortativity=-0.10,
    tolerances={
        "clustering": 0.05,
        "avg_path_length": 0.3,
        "modularity": 0.05,
        "spectral_gap": 0.05,
        "assortativity": 0.05,
    },
)

CONSTRAINT_KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
TARGETS = {
    "clustering": 0.25, "avg_path_length": 3.7, "modularity": 0.55,
    "spectral_gap": 0.15, "assortativity": -0.10,
}
TOLERANCES = SPEC.tolerances


def check_constraints(G: nx.Graph) -> dict[str, bool]:
    m = compute_metrics(G, CONSTRAINT_KEYS)
    return {k: abs(m.get(k, 99) - TARGETS[k]) <= TOLERANCES.get(k, 0.05) for k in CONSTRAINT_KEYS}


def run_stage(stage_name: str, G: nx.Graph) -> nx.Graph:
    """Run a single named stage on G."""
    if stage_name == "clustering":
        return Stage2Clustering(SPEC, verbose=False).run(G)
    elif stage_name == "avg_path_length":
        return Stage3PathLength(SPEC, verbose=False).run(G)
    elif stage_name == "modularity":
        return Stage4Community(SPEC, verbose=False).run(G)
    elif stage_name == "spectral_gap":
        return Stage5SpectralGap(SPEC, verbose=False).run(G)
    elif stage_name == "assortativity":
        return Stage6Assortativity(SPEC, verbose=False).run(G)
    return G


def run_single_pass(trial: int) -> dict:
    """Run the standard 6-stage pipeline once."""
    t0 = time.time()
    stage1 = Stage1DegreeSequence(SPEC)
    G = stage1.run()
    for stage_name in CONSTRAINT_KEYS:
        G = run_stage(stage_name, G)
    elapsed = time.time() - t0
    m = compute_metrics(G, CONSTRAINT_KEYS)
    sat = check_constraints(G)
    return {
        "method": "single_pass", "trial": trial,
        "n_passes": 1, "elapsed": elapsed,
        **{f"{k}_achieved": m.get(k) for k in CONSTRAINT_KEYS},
        **{f"{k}_sat": sat[k] for k in CONSTRAINT_KEYS},
        "n_constraints_met": sum(sat.values()),
        "overall_satisfied": int(all(sat.values())),
    }


def run_multi_pass(trial: int, max_passes: int) -> dict:
    """Iterative correction: after each pass, re-run violated stages."""
    t0 = time.time()
    stage1 = Stage1DegreeSequence(SPEC)
    G = stage1.run()

    # Pass 1: full forward sweep
    for stage_name in CONSTRAINT_KEYS:
        G = run_stage(stage_name, G)

    total_passes = 1
    for outer in range(max_passes - 1):
        sat = check_constraints(G)
        violated = [k for k in CONSTRAINT_KEYS if not sat[k]]
        if not violated:
            break
        logger.info(f"    Trial {trial}, outer iter {outer+2}: re-running {violated}")
        # Re-run violated stages in the original order
        for stage_name in CONSTRAINT_KEYS:
            if stage_name in violated:
                G = run_stage(stage_name, G)
        total_passes += 1

    elapsed = time.time() - t0
    m = compute_metrics(G, CONSTRAINT_KEYS)
    sat = check_constraints(G)
    return {
        "method": f"multi_pass_{max_passes}", "trial": trial,
        "n_passes": total_passes, "elapsed": elapsed,
        **{f"{k}_achieved": m.get(k) for k in CONSTRAINT_KEYS},
        **{f"{k}_sat": sat[k] for k in CONSTRAINT_KEYS},
        "n_constraints_met": sum(sat.values()),
        "overall_satisfied": int(all(sat.values())),
    }


def main():
    N_TRIALS = 20
    logger.info("=" * 65)
    logger.info("Experiment 17: Multi-Pass Iteration")
    logger.info(f"  N={N}, 5 constraints, {N_TRIALS} trials per method")
    logger.info(f"  Targets: C=0.25, APL=3.7, Q=0.55, λ₂=0.15, r=-0.10")
    logger.info("=" * 65)

    rows = []

    logger.info("\n[A] Single-pass baseline (exp16 Scenario 1 replica)")
    for trial in range(N_TRIALS):
        row = run_single_pass(trial)
        rows.append(row)
        logger.info(
            f"  Trial {trial:2d}: {row['n_constraints_met']}/5 met, "
            f"overall={bool(row['overall_satisfied'])}"
        )
    sat_a = np.mean([r["overall_satisfied"] for r in rows if r["method"] == "single_pass"]) * 100
    logger.info(f"  → Single-pass overall satisfaction: {sat_a:.0f}%")

    logger.info("\n[B] Multi-pass (max 3 outer iterations)")
    for trial in range(N_TRIALS):
        row = run_multi_pass(trial, max_passes=3)
        rows.append(row)
        logger.info(
            f"  Trial {trial:2d}: {row['n_constraints_met']}/5 met, "
            f"passes={row['n_passes']}, overall={bool(row['overall_satisfied'])}"
        )
    sat_b = np.mean([r["overall_satisfied"] for r in rows if r["method"] == "multi_pass_3"]) * 100
    logger.info(f"  → Multi-pass (3) overall satisfaction: {sat_b:.0f}%")

    logger.info("\n[C] Multi-pass (max 5 outer iterations)")
    for trial in range(N_TRIALS):
        row = run_multi_pass(trial, max_passes=5)
        rows.append(row)
        logger.info(
            f"  Trial {trial:2d}: {row['n_constraints_met']}/5 met, "
            f"passes={row['n_passes']}, overall={bool(row['overall_satisfied'])}"
        )
    sat_c = np.mean([r["overall_satisfied"] for r in rows if r["method"] == "multi_pass_5"]) * 100
    logger.info(f"  → Multi-pass (5) overall satisfaction: {sat_c:.0f}%")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp17_multi_pass.csv", index=False)

    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY")
    logger.info("=" * 65)
    logger.info(f"  Single-pass:       {sat_a:.0f}% overall satisfaction")
    logger.info(f"  Multi-pass (3):    {sat_b:.0f}% overall satisfaction")
    logger.info(f"  Multi-pass (5):    {sat_c:.0f}% overall satisfaction")

    # Per-constraint breakdown
    logger.info("\n  Per-constraint satisfaction rates:")
    for method in ["single_pass", "multi_pass_3", "multi_pass_5"]:
        sub = df[df["method"] == method]
        rates = [f"{k.split('_')[0]}={sub[k+'_sat'].mean()*100:.0f}%" for k in CONSTRAINT_KEYS]
        logger.info(f"    {method:20s}: {', '.join(rates)}")

    # Mean elapsed time
    logger.info("\n  Mean elapsed time per trial:")
    for method in ["single_pass", "multi_pass_3", "multi_pass_5"]:
        sub = df[df["method"] == method]
        logger.info(f"    {method:20s}: {sub['elapsed'].mean():.1f}s")

    logger.info(f"\nResults saved to {RESULTS_DIR / 'exp17_multi_pass.csv'}")


if __name__ == "__main__":
    main()
