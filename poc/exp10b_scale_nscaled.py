"""
Experiment 10b: Scale Test with N-Scaled Targets

Instead of fixed targets (APL=3.7, Q=0.55), we measure the WS initial graph
metrics for each N and set targets as:
  APL_target = WS_APL(N) * 0.85   (15% reduction from WS baseline)
  Q_target   = WS_Q(N)  - 0.10    (10% absolute reduction)
  C_target   = 0.25                (WS clustering ~0.25 regardless of N)

This tests whether CHDGN can achieve proportional improvements from WS init
at every scale, rather than hitting fixed targets designed for N=200.

Usage:
    python poc/exp10b_scale_nscaled.py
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

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics, constraint_violation

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_SIZES = [100, 200, 500, 1000, 2000]
AVG_DEGREE = 6.0
N_TRIALS = 3
WS_P = 0.253  # same p used in Stage 1 for C=0.25


def measure_ws_baseline(n: int, n_samples: int = 5) -> dict:
    """Measure WS initial graph metrics to set N-scaled targets."""
    k = max(2, int(AVG_DEGREE))
    apls, qs, cs = [], [], []
    for seed in range(n_samples):
        G = nx.watts_strogatz_graph(n, k, WS_P, seed=seed)
        lcc = max(nx.connected_components(G), key=len)
        G_lcc = G.subgraph(lcc)
        apls.append(nx.average_shortest_path_length(G_lcc))
        c = nx.average_clustering(G)
        cs.append(c)
        comms = nx_comm.louvain_communities(G, seed=42)
        qs.append(nx_comm.modularity(G, comms))
    return {
        "apl_mean": float(np.mean(apls)), "apl_std": float(np.std(apls)),
        "q_mean": float(np.mean(qs)), "q_std": float(np.std(qs)),
        "c_mean": float(np.mean(cs)), "c_std": float(np.std(cs)),
    }


def eval_chdgn(n: int, apl_target: float, q_target: float, n_trials: int) -> list[dict]:
    spec = ConstraintSpec(
        n_nodes=n, avg_degree=AVG_DEGREE,
        clustering=0.25, avg_path_length=apl_target, modularity=q_target,
    )
    tol = {"clustering": 0.05, "avg_path_length": 0.3, "modularity": 0.05}
    rows = []
    for trial in range(n_trials):
        t0 = time.time()
        try:
            gen = CHDGN(spec, verbose=False)
            G = gen.generate()
            elapsed = time.time() - t0
            metrics = compute_metrics(G, ["clustering", "avg_path_length", "modularity"])
            c_err  = abs(metrics["clustering"]    - 0.25)
            apl_err= abs(metrics["avg_path_length"] - apl_target)
            q_err  = abs(metrics["modularity"]    - q_target)
            sat = int(c_err <= tol["clustering"] and apl_err <= tol["avg_path_length"] and q_err <= tol["modularity"])
            cse = (c_err/tol["clustering"] + apl_err/tol["avg_path_length"] + q_err/tol["modularity"]) / 3
        except Exception as e:
            elapsed = time.time() - t0
            metrics = {}
            c_err = apl_err = q_err = cse = None
            sat = 0
            logger.warning(f"  CHDGN N={n} trial={trial} failed: {e}")
        rows.append({
            "n": n, "trial": trial, "method": "CHDGN",
            "apl_target": apl_target, "q_target": q_target,
            "elapsed_sec": elapsed,
            "clustering": metrics.get("clustering"),
            "avg_path_length": metrics.get("avg_path_length"),
            "modularity": metrics.get("modularity"),
            "c_err": c_err, "apl_err": apl_err, "q_err": q_err,
            "satisfied": sat, "overall_cse": cse,
        })
    return rows


def eval_ws(n: int, apl_target: float, q_target: float, n_trials: int) -> list[dict]:
    """WS baseline — just generate and measure, no optimization."""
    k = max(2, int(AVG_DEGREE))
    tol = {"clustering": 0.05, "avg_path_length": 0.3, "modularity": 0.05}
    rows = []
    for trial in range(n_trials):
        t0 = time.time()
        G = nx.watts_strogatz_graph(n, k, WS_P, seed=trial)
        elapsed = time.time() - t0
        lcc = max(nx.connected_components(G), key=len)
        G_lcc = G.subgraph(lcc)
        metrics = {
            "clustering": nx.average_clustering(G),
            "avg_path_length": nx.average_shortest_path_length(G_lcc),
            "modularity": nx_comm.modularity(G, nx_comm.louvain_communities(G, seed=42)),
        }
        c_err  = abs(metrics["clustering"]     - 0.25)
        apl_err= abs(metrics["avg_path_length"] - apl_target)
        q_err  = abs(metrics["modularity"]     - q_target)
        sat = int(c_err <= tol["clustering"] and apl_err <= tol["avg_path_length"] and q_err <= tol["modularity"])
        cse = (c_err/tol["clustering"] + apl_err/tol["avg_path_length"] + q_err/tol["modularity"]) / 3
        rows.append({
            "n": n, "trial": trial, "method": "WS",
            "apl_target": apl_target, "q_target": q_target,
            "elapsed_sec": elapsed, **metrics,
            "c_err": c_err, "apl_err": apl_err, "q_err": q_err,
            "satisfied": sat, "overall_cse": cse,
        })
    return rows


def main():
    logger.info("=" * 65)
    logger.info("Experiment 10b: Scale Test — N-Scaled Targets")
    logger.info(f"N: {N_SIZES}  |  APL_target = WS_APL × 0.85, Q_target = WS_Q - 0.10")
    logger.info("=" * 65)

    all_rows = []
    scaled_targets = {}

    # Step 1: measure WS baseline for each N to derive scaled targets
    logger.info("\n[Phase 1] Measuring WS baseline metrics per N ...")
    for n in N_SIZES:
        ws = measure_ws_baseline(n, n_samples=5)
        apl_target = round(ws["apl_mean"] * 0.85, 3)
        q_target   = round(max(0.35, ws["q_mean"] - 0.10), 3)
        scaled_targets[n] = {"apl": apl_target, "q": q_target}
        logger.info(
            f"  N={n:5d}: WS APL={ws['apl_mean']:.3f}→{apl_target:.3f}, "
            f"WS Q={ws['q_mean']:.3f}→{q_target:.3f}, "
            f"WS C={ws['c_mean']:.3f}"
        )

    # Step 2: run experiments
    for n in N_SIZES:
        apl_t = scaled_targets[n]["apl"]
        q_t   = scaled_targets[n]["q"]
        logger.info(f"\n--- N = {n} | APL_target={apl_t:.3f}, Q_target={q_t:.3f} ---")

        logger.info(f"  [CHDGN] N={n}, {N_TRIALS} trials ...")
        rows_c = eval_chdgn(n, apl_t, q_t, N_TRIALS)
        mean_t = np.mean([r["elapsed_sec"] for r in rows_c])
        std_t  = np.std( [r["elapsed_sec"] for r in rows_c])
        sat    = np.mean([r["satisfied"]   for r in rows_c]) * 100
        cse_vals = [r["overall_cse"] for r in rows_c if r["overall_cse"] is not None]
        cse_mean = np.mean(cse_vals) if cse_vals else float("nan")
        logger.info(f"    T_gen={mean_t:.2f}s±{std_t:.2f}s  satisfaction={sat:.0f}%  CSE={cse_mean:.3f}")
        all_rows.extend(rows_c)

        logger.info(f"  [WS] N={n}, {N_TRIALS} trials ...")
        rows_ws = eval_ws(n, apl_t, q_t, N_TRIALS)
        mean_t_ws = np.mean([r["elapsed_sec"] for r in rows_ws])
        sat_ws    = np.mean([r["satisfied"]   for r in rows_ws]) * 100
        cse_ws    = np.mean([r["overall_cse"] for r in rows_ws if r["overall_cse"] is not None])
        logger.info(f"    T_gen={mean_t_ws:.3f}s  satisfaction={sat_ws:.0f}%  CSE={cse_ws:.3f}")
        all_rows.extend(rows_ws)

    df = pd.DataFrame(all_rows)
    out = RESULTS_DIR / "exp10b_scale_nscaled.csv"
    df.to_csv(out, index=False)
    logger.info(f"\nResults saved to {out}")

    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY: Satisfaction rate (%)")
    logger.info("=" * 65)
    pivot_sat = df.groupby(["method", "n"])["satisfied"].mean() * 100
    logger.info("\n" + str(pivot_sat.unstack("n").to_string()))

    logger.info("\nSUMMARY: Mean T_gen (s)")
    pivot_t = df.groupby(["method", "n"])["elapsed_sec"].mean()
    logger.info("\n" + str(pivot_t.unstack("n").to_string()))

    logger.info("\nSUMMARY: Mean CSE (lower is better)")
    pivot_cse = df.groupby(["method", "n"])["overall_cse"].mean()
    logger.info("\n" + str(pivot_cse.unstack("n").to_string()))


if __name__ == "__main__":
    main()
