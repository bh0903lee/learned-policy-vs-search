"""
Experiment 10: Scale Test — N=100 to 2000 vs Baselines

Measures generation time and constraint satisfaction error across graph sizes.
Compares CHDGN vs ER, WS, LFR baselines.

Usage:
    python poc/exp10_scale.py
    python poc/exp10_scale.py --n-trials 3 --max-n 1000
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
from chdgn.metrics import compute_metrics, constraint_violation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Target constraints (WS-like scenario, consistent with exp02/06/08)
C_TARGET = 0.25
APL_TARGET = 3.7
Q_TARGET = 0.55
AVG_DEGREE = 6.0


def eval_chdgn(n: int, n_trials: int) -> list[dict]:
    rows = []
    spec = ConstraintSpec(
        n_nodes=n,
        avg_degree=AVG_DEGREE,
        clustering=C_TARGET,
        avg_path_length=APL_TARGET,
        modularity=Q_TARGET,
    )
    tol = {"clustering": 0.05, "avg_path_length": 0.3, "modularity": 0.05}

    for trial in range(n_trials):
        t0 = time.time()
        try:
            gen = CHDGN(spec, verbose=False)
            G = gen.generate()
            elapsed = time.time() - t0
            m = compute_metrics(G, ["clustering", "avg_path_length", "modularity"])
            c_err = abs(m["clustering"] - C_TARGET)
            apl_err = abs(m["avg_path_length"] - APL_TARGET)
            q_err = abs(m["modularity"] - Q_TARGET)
            satisfied = (c_err <= tol["clustering"]
                         and apl_err <= tol["avg_path_length"]
                         and q_err <= tol["modularity"])
            rows.append({
                "method": "CHDGN", "n": n, "trial": trial,
                "elapsed_sec": elapsed,
                "clustering": m["clustering"], "c_err": c_err,
                "avg_path_length": m["avg_path_length"], "apl_err": apl_err,
                "modularity": m["modularity"], "q_err": q_err,
                "satisfied": int(satisfied),
                "overall_cse": (c_err/tol["clustering"] + apl_err/tol["avg_path_length"] + q_err/tol["modularity"]) / 3,
            })
        except Exception as e:
            logger.warning(f"CHDGN N={n} trial={trial} failed: {e}")
            rows.append({
                "method": "CHDGN", "n": n, "trial": trial,
                "elapsed_sec": time.time() - t0,
                "clustering": None, "c_err": None,
                "avg_path_length": None, "apl_err": None,
                "modularity": None, "q_err": None,
                "satisfied": 0, "overall_cse": None,
            })
    return rows


def eval_er(n: int, n_trials: int) -> list[dict]:
    """Erdős-Rényi baseline (no constraint control)."""
    rows = []
    m_edges = int(round(AVG_DEGREE * n / 2))
    for trial in range(n_trials):
        t0 = time.time()
        G = nx.gnm_random_graph(n, m_edges)
        elapsed = time.time() - t0
        metrics = compute_metrics(G, ["clustering", "avg_path_length", "modularity"])
        c_err = abs(metrics["clustering"] - C_TARGET)
        apl_err = abs(metrics["avg_path_length"] - APL_TARGET)
        q_err = abs(metrics["modularity"] - Q_TARGET)
        rows.append({
            "method": "ER", "n": n, "trial": trial,
            "elapsed_sec": elapsed,
            "clustering": metrics["clustering"], "c_err": c_err,
            "avg_path_length": metrics["avg_path_length"], "apl_err": apl_err,
            "modularity": metrics["modularity"], "q_err": q_err,
            "satisfied": 0,
            "overall_cse": (c_err/0.05 + apl_err/0.3 + q_err/0.05) / 3,
        })
    return rows


def eval_ws(n: int, n_trials: int) -> list[dict]:
    """Watts-Strogatz baseline (high C + low APL, but no direct Q control)."""
    rows = []
    k = int(AVG_DEGREE)
    # Choose p to approximate APL_TARGET
    p = 0.1  # small-world regime
    for trial in range(n_trials):
        t0 = time.time()
        G = nx.watts_strogatz_graph(n, k, p)
        elapsed = time.time() - t0
        metrics = compute_metrics(G, ["clustering", "avg_path_length", "modularity"])
        c_err = abs(metrics["clustering"] - C_TARGET)
        apl_err = abs(metrics["avg_path_length"] - APL_TARGET)
        q_err = abs(metrics["modularity"] - Q_TARGET)
        satisfied = (c_err <= 0.05 and apl_err <= 0.3 and q_err <= 0.05)
        rows.append({
            "method": "WS", "n": n, "trial": trial,
            "elapsed_sec": elapsed,
            "clustering": metrics["clustering"], "c_err": c_err,
            "avg_path_length": metrics["avg_path_length"], "apl_err": apl_err,
            "modularity": metrics["modularity"], "q_err": q_err,
            "satisfied": int(satisfied),
            "overall_cse": (c_err/0.05 + apl_err/0.3 + q_err/0.05) / 3,
        })
    return rows


def eval_lfr(n: int, n_trials: int) -> list[dict]:
    """LFR benchmark (community structure, no C/APL control)."""
    rows = []
    # LFR parameters approximating our target
    tau1 = 2.5   # degree power-law exponent
    tau2 = 1.5   # community size power-law exponent
    mu = 0.3     # mixing parameter
    avg_deg = int(AVG_DEGREE)
    min_deg = max(2, avg_deg // 2)

    for trial in range(n_trials):
        t0 = time.time()
        try:
            G = nx.LFR_benchmark_graph(
                n, tau1, tau2, mu,
                average_degree=avg_deg,
                min_degree=min_deg,
                max_degree=max(avg_deg * 3, 20),
                min_community=max(10, n // 20),
                seed=trial,
            )
            elapsed = time.time() - t0
            G = nx.Graph(G)  # remove node attributes
            metrics = compute_metrics(G, ["clustering", "avg_path_length", "modularity"])
            c_err = abs(metrics["clustering"] - C_TARGET)
            apl_err = abs(metrics["avg_path_length"] - APL_TARGET)
            q_err = abs(metrics["modularity"] - Q_TARGET)
            satisfied = (c_err <= 0.05 and apl_err <= 0.3 and q_err <= 0.05)
            rows.append({
                "method": "LFR", "n": n, "trial": trial,
                "elapsed_sec": elapsed,
                "clustering": metrics["clustering"], "c_err": c_err,
                "avg_path_length": metrics["avg_path_length"], "apl_err": apl_err,
                "modularity": metrics["modularity"], "q_err": q_err,
                "satisfied": int(satisfied),
                "overall_cse": (c_err/0.05 + apl_err/0.3 + q_err/0.05) / 3,
            })
        except Exception as exc:
            logger.warning(f"LFR N={n} trial={trial} failed: {exc}")
            rows.append({
                "method": "LFR", "n": n, "trial": trial,
                "elapsed_sec": time.time() - t0,
                "clustering": None, "c_err": None,
                "avg_path_length": None, "apl_err": None,
                "modularity": None, "q_err": None,
                "satisfied": 0, "overall_cse": None,
            })
    return rows


def main(n_list: list[int], n_trials: int = 3) -> None:
    logger.info("=" * 65)
    logger.info("Experiment 10: Scale Test — CHDGN vs Baselines")
    logger.info(f"N: {n_list}  |  Constraints: C={C_TARGET}, APL={APL_TARGET}, Q={Q_TARGET}")
    logger.info("=" * 65)

    all_rows = []
    for n in n_list:
        logger.info(f"\n--- N = {n} ---")

        for method_fn, method_name in [
            (eval_chdgn, "CHDGN"),
            (eval_er, "ER"),
            (eval_ws, "WS"),
            (eval_lfr, "LFR"),
        ]:
            logger.info(f"  [{method_name}] N={n}, {n_trials} trials ...")
            rows = method_fn(n, n_trials)
            all_rows.extend(rows)
            elapsed_vals = [r["elapsed_sec"] for r in rows if r["elapsed_sec"] is not None]
            sat_vals = [r["satisfied"] for r in rows]
            cse_vals = [r["overall_cse"] for r in rows if r["overall_cse"] is not None]
            logger.info(
                f"    T_gen={np.mean(elapsed_vals):.2f}s±{np.std(elapsed_vals):.2f}s  "
                f"satisfaction={np.mean(sat_vals)*100:.0f}%  "
                f"CSE={np.mean(cse_vals):.3f}" if cse_vals else "    (failed)"
            )

    df = pd.DataFrame(all_rows)
    out_path = RESULTS_DIR / "exp10_scale.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"\nResults saved to {out_path}")

    # Print summary table
    logger.info("\n" + "=" * 65)
    logger.info("SUMMARY: Mean T_gen (s) per method")
    logger.info("=" * 65)
    pivot = df.groupby(["method", "n"])["elapsed_sec"].mean().unstack("n")
    logger.info(f"\n{pivot.to_string()}")

    logger.info("\nSUMMARY: Satisfaction rate (%)")
    pivot_sat = df.groupby(["method", "n"])["satisfied"].mean().mul(100).unstack("n")
    logger.info(f"\n{pivot_sat.to_string()}")

    logger.info("\nSUMMARY: Overall CSE (lower is better)")
    pivot_cse = df.groupby(["method", "n"])["overall_cse"].mean().unstack("n")
    logger.info(f"\n{pivot_cse.to_string()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exp 10: Scale Test")
    parser.add_argument("--n-trials", type=int, default=3, help="trials per N per method")
    parser.add_argument("--max-n", type=int, default=2000, help="maximum N to test")
    args = parser.parse_args()

    n_list = [n for n in [100, 200, 500, 1000, 2000, 5000] if n <= args.max_n]
    main(n_list, n_trials=args.n_trials)
