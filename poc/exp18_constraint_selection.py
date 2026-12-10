"""
Experiment 18: Optimal Constraint Set Selection

From exp16 independence analysis, the 8 candidate metrics form two clusters:
  - Correlated cluster: {clustering, modularity, spectral_gap, degree_heterogeneity}
    (all pairwise |r| > 0.95 → choosing >1 from this group is redundant/conflicting)
  - Independent metrics: rich_club_mean (0.846), assortativity (0.634), k_core_number (0.562)

Current CHDGN uses: C + APL + Q + λ₂ + r  (5 constraints, 3 from correlated cluster!)
This experiment tests whether replacing correlated constraints with independent ones
improves overall satisfaction.

Scenarios:
  (A) Current: {C=0.25, APL=3.7, Q=0.55, λ₂=0.15, r=-0.10}  ← exp16 baseline
  (B) Independent set: {C=0.25, APL=3.7, r=-0.10, k_core=4, rich_club=0.08}
  (C) Minimal correlated: {C=0.25, APL=3.7, r=-0.10}  (3 most independent constraints)
  (D) Extended independent: {C=0.25, APL=3.7, r=-0.10, k_core=4} (4 constraints)

Usage:
    python poc/exp18_constraint_selection.py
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
from chdgn.metrics import compute_metrics, k_core_number, rich_club_coefficient_mean

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N = 200
N_TRIALS = 15
TOL_C   = 0.05
TOL_APL = 0.3
TOL_Q   = 0.05
TOL_LAM = 0.05
TOL_R   = 0.05
TOL_KCORE = 0.5   # k_core_number is integer, allow ±0.5 (nearest integer)
TOL_RC  = 0.02    # rich_club_mean


def _measure(G: nx.Graph) -> dict:
    base = compute_metrics(G, ["clustering", "avg_path_length", "modularity",
                                "spectral_gap", "assortativity"])
    base["k_core_number"] = float(k_core_number(G))
    base["rich_club_mean"] = rich_club_coefficient_mean(G)
    return base


def run_scenario(label: str, spec: ConstraintSpec,
                 target_map: dict, tol_map: dict, n_trials: int) -> list[dict]:
    rows = []
    for trial in range(n_trials):
        t0 = time.time()
        try:
            gen = CHDGN(spec, verbose=False)
            G = gen.generate()
            elapsed = time.time() - t0
            m = _measure(G)
            sat = {k: abs(m.get(k, 99) - v) <= tol_map.get(k, 0.05)
                   for k, v in target_map.items()}
            row = {
                "scenario": label, "trial": trial, "elapsed": elapsed,
                **{f"{k}_achieved": m.get(k) for k in target_map},
                **{f"{k}_sat": sat[k] for k in target_map},
                "n_constraints": len(target_map),
                "n_met": sum(sat.values()),
                "overall_satisfied": int(all(sat.values())),
            }
        except Exception as e:
            elapsed = time.time() - t0
            row = {
                "scenario": label, "trial": trial, "elapsed": elapsed,
                "error": str(e), "n_constraints": len(target_map),
                "n_met": 0, "overall_satisfied": 0,
            }
            logger.warning(f"  Trial {trial} error: {e}")
        rows.append(row)
        if "error" not in row:
            logger.info(
                f"  Trial {trial:2d}: {row['n_met']}/{len(target_map)} met, "
                f"overall={bool(row['overall_satisfied'])}"
            )
    return rows


def main():
    logger.info("=" * 65)
    logger.info("Experiment 18: Constraint Set Selection")
    logger.info(f"  N={N}, {N_TRIALS} trials per scenario")
    logger.info("=" * 65)

    all_rows = []

    # ---- Scenario A: Current (3 from correlated cluster) ----
    logger.info("\n[Scenario A] Current: C + APL + Q + λ₂ + r  (exp16 baseline)")
    spec_a = ConstraintSpec(
        n_nodes=N, avg_degree=6.0,
        clustering=0.25, avg_path_length=3.7, modularity=0.55,
        spectral_gap=0.15, assortativity=-0.10,
        tolerances={"clustering": TOL_C, "avg_path_length": TOL_APL,
                    "modularity": TOL_Q, "spectral_gap": TOL_LAM, "assortativity": TOL_R},
    )
    targets_a = {"clustering": 0.25, "avg_path_length": 3.7, "modularity": 0.55,
                 "spectral_gap": 0.15, "assortativity": -0.10}
    tols_a    = {"clustering": TOL_C, "avg_path_length": TOL_APL,
                 "modularity": TOL_Q, "spectral_gap": TOL_LAM, "assortativity": TOL_R}
    rows_a = run_scenario("A_current", spec_a, targets_a, tols_a, N_TRIALS)
    all_rows += rows_a
    sat_a = np.mean([r["overall_satisfied"] for r in rows_a]) * 100
    logger.info(f"  → {sat_a:.0f}% overall satisfaction")

    # ---- Scenario B: 3-constraint (most independent) ----
    logger.info("\n[Scenario B] Minimal: C + APL + r  (3 most independent constraints)")
    spec_b = ConstraintSpec(
        n_nodes=N, avg_degree=6.0,
        clustering=0.25, avg_path_length=3.7, assortativity=-0.10,
        tolerances={"clustering": TOL_C, "avg_path_length": TOL_APL, "assortativity": TOL_R},
    )
    targets_b = {"clustering": 0.25, "avg_path_length": 3.7, "assortativity": -0.10}
    tols_b    = {"clustering": TOL_C, "avg_path_length": TOL_APL, "assortativity": TOL_R}
    rows_b = run_scenario("B_minimal", spec_b, targets_b, tols_b, N_TRIALS)
    all_rows += rows_b
    sat_b = np.mean([r["overall_satisfied"] for r in rows_b]) * 100
    logger.info(f"  → {sat_b:.0f}% overall satisfaction")

    # ---- Scenario C: 4-constraint (add k_core to minimal) ----
    logger.info("\n[Scenario C] 4-constraint: C + APL + r + (k_core post-check)")
    # Note: k_core is not a CHDGN native constraint, so we check it post-hoc
    # Use spec_b (3 native constraints) then measure k_core achievement
    logger.info("  (Using C+APL+r spec, measuring k_core post-generation)")
    rows_c = []
    kcore_target = 4  # typical for WS with avg_degree=6
    for trial in range(N_TRIALS):
        t0 = time.time()
        try:
            gen = CHDGN(spec_b, verbose=False)
            G = gen.generate()
            elapsed = time.time() - t0
            m = _measure(G)
            sat_base = {k: abs(m.get(k, 99) - v) <= tols_b.get(k, 0.05)
                        for k, v in targets_b.items()}
            kcore_sat = abs(m["k_core_number"] - kcore_target) <= TOL_KCORE
            all_sat = all(sat_base.values()) and kcore_sat
            row = {
                "scenario": "C_kcore", "trial": trial, "elapsed": elapsed,
                **{f"{k}_achieved": m.get(k) for k in list(targets_b.keys()) + ["k_core_number"]},
                **{f"{k}_sat": sat_base[k] for k in targets_b},
                "k_core_number_sat": kcore_sat,
                "n_constraints": 4,
                "n_met": sum(sat_base.values()) + int(kcore_sat),
                "overall_satisfied": int(all_sat),
            }
        except Exception as e:
            elapsed = time.time() - t0
            row = {"scenario": "C_kcore", "trial": trial, "elapsed": elapsed,
                   "error": str(e), "n_constraints": 4, "n_met": 0, "overall_satisfied": 0}
        rows_c.append(row)
        if "error" not in row:
            logger.info(f"  Trial {trial:2d}: {row['n_met']}/4 met (k_core={m.get('k_core_number'):.1f}→target={kcore_target})")
    all_rows += rows_c
    sat_c = np.mean([r["overall_satisfied"] for r in rows_c]) * 100
    logger.info(f"  → {sat_c:.0f}% overall satisfaction (including k_core)")

    # ---- Scenario D: 5-constraint with independent set ----
    logger.info("\n[Scenario D] 5-independent: C + APL + Q + r + k_core (post-hoc)")
    spec_d = ConstraintSpec(
        n_nodes=N, avg_degree=6.0,
        clustering=0.25, avg_path_length=3.7, modularity=0.55, assortativity=-0.10,
        tolerances={"clustering": TOL_C, "avg_path_length": TOL_APL,
                    "modularity": TOL_Q, "assortativity": TOL_R},
    )
    targets_d = {"clustering": 0.25, "avg_path_length": 3.7,
                 "modularity": 0.55, "assortativity": -0.10}
    tols_d    = {"clustering": TOL_C, "avg_path_length": TOL_APL,
                 "modularity": TOL_Q, "assortativity": TOL_R}
    rows_d = []
    for trial in range(N_TRIALS):
        t0 = time.time()
        try:
            gen = CHDGN(spec_d, verbose=False)
            G = gen.generate()
            elapsed = time.time() - t0
            m = _measure(G)
            sat_base = {k: abs(m.get(k, 99) - v) <= tols_d.get(k, 0.05)
                        for k, v in targets_d.items()}
            kcore_sat = abs(m["k_core_number"] - kcore_target) <= TOL_KCORE
            all_sat = all(sat_base.values()) and kcore_sat
            row = {
                "scenario": "D_independent", "trial": trial, "elapsed": elapsed,
                **{f"{k}_achieved": m.get(k) for k in list(targets_d.keys()) + ["k_core_number"]},
                **{f"{k}_sat": sat_base[k] for k in targets_d},
                "k_core_number_sat": kcore_sat,
                "n_constraints": 5,
                "n_met": sum(sat_base.values()) + int(kcore_sat),
                "overall_satisfied": int(all_sat),
            }
        except Exception as e:
            elapsed = time.time() - t0
            row = {"scenario": "D_independent", "trial": trial, "elapsed": elapsed,
                   "error": str(e), "n_constraints": 5, "n_met": 0, "overall_satisfied": 0}
        rows_d.append(row)
        if "error" not in row:
            logger.info(f"  Trial {trial:2d}: {row['n_met']}/5 met")
    all_rows += rows_d
    sat_d = np.mean([r["overall_satisfied"] for r in rows_d]) * 100
    logger.info(f"  → {sat_d:.0f}% overall satisfaction")

    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS_DIR / "exp18_constraint_selection.csv", index=False)

    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY")
    logger.info("=" * 65)
    logger.info(f"  Scenario A (C+APL+Q+λ₂+r, 5 correlated): {sat_a:.0f}%")
    logger.info(f"  Scenario B (C+APL+r, 3 independent):      {sat_b:.0f}%")
    logger.info(f"  Scenario C (C+APL+r+k_core, 4 mixed):     {sat_c:.0f}%")
    logger.info(f"  Scenario D (C+APL+Q+r+k_core, 5 mixed):   {sat_d:.0f}%")
    logger.info(f"\nResults saved to {RESULTS_DIR / 'exp18_constraint_selection.csv'}")


if __name__ == "__main__":
    main()
