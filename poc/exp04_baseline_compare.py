"""
Experiment 04: Baseline Comparison
CHDGN vs. ER, BA, WS 그래프에서의 지표 달성 비교.
기존 방법들이 임의로 생성하면 얼마나 목표에서 멀어지는지 측정.
"""

import sys
import time
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics, constraint_violation

logging.basicConfig(level=logging.WARNING)

# Target constraints for comparison
# Scenario B (WS-like) targets: all achievable by CHDGN
TARGET_SPEC = {
    "n_nodes": 200,
    "avg_degree": 6.0,
    "clustering": 0.25,
    "avg_path_length": 3.7,
    "modularity": 0.55,
}

TOLERANCES = {
    "clustering": 0.05,
    "avg_path_length": 0.30,
    "modularity": 0.05,
}


def compute_cse(metrics: dict, targets: dict, tolerances: dict) -> dict:
    cse = {}
    for k, target in targets.items():
        val = metrics.get(k, float("nan"))
        if np.isnan(float(val)):
            cse[k] = 999.0
        else:
            cse[k] = abs(float(val) - target) / max(tolerances.get(k, 0.05), 1e-9)
    cse["overall"] = np.mean(list(cse.values()))
    return cse


def generate_er(n: int, avg_degree: float) -> nx.Graph:
    m = int(round(avg_degree * n / 2))
    return nx.gnm_random_graph(n, m)


def generate_ba(n: int, avg_degree: float) -> nx.Graph:
    m = max(1, int(avg_degree / 2))
    return nx.barabasi_albert_graph(n, m)


def generate_ws(n: int, avg_degree: float, p: float = 0.1) -> nx.Graph:
    k = max(2, int(avg_degree))
    if k % 2 != 0:
        k += 1
    return nx.watts_strogatz_graph(n, k, p)


def run_baseline(name: str, generator, n_trials: int, targets: dict, tolerances: dict) -> list:
    rows = []
    for trial in range(n_trials):
        t0 = time.time()
        G = generator()
        elapsed = time.time() - t0

        metrics = compute_metrics(G, list(targets.keys()))
        cse = compute_cse(metrics, targets, tolerances)

        row = {"method": name, "trial": trial, "elapsed_sec": elapsed}
        for k in targets:
            row[f"val_{k}"] = float(metrics.get(k, float("nan")))
            row[f"error_{k}"] = abs(float(metrics.get(k, float("nan"))) - targets[k])
            row[f"satisfied_{k}"] = row[f"error_{k}"] <= tolerances.get(k, 0.05)
            row[f"cse_{k}"] = cse.get(k, 999.0)
        row["overall_cse"] = cse["overall"]
        rows.append(row)
    return rows


def main(n_trials: int = 5):
    N = TARGET_SPEC["n_nodes"]
    K = TARGET_SPEC["avg_degree"]
    targets = {k: v for k, v in TARGET_SPEC.items() if k not in ("n_nodes", "avg_degree")}

    print(f"Baseline Comparison: N={N}, avg_degree={K}")
    print(f"Targets: {targets}")
    print()

    all_rows = []

    # CHDGN
    print("Running CHDGN...")
    spec = ConstraintSpec(n_nodes=N, avg_degree=K, **targets)
    chdgn_rows = []
    for trial in range(n_trials):
        gen = CHDGN(spec, verbose=False)
        t0 = time.time()
        G = gen.generate()
        elapsed = time.time() - t0
        metrics = compute_metrics(G, list(targets.keys()))
        cse = compute_cse(metrics, targets, TOLERANCES)
        row = {"method": "CHDGN", "trial": trial, "elapsed_sec": elapsed}
        for k in targets:
            row[f"val_{k}"] = float(metrics.get(k, float("nan")))
            row[f"error_{k}"] = abs(float(metrics.get(k, float("nan"))) - targets[k])
            row[f"satisfied_{k}"] = row[f"error_{k}"] <= TOLERANCES.get(k, 0.05)
            row[f"cse_{k}"] = cse.get(k, 999.0)
        row["overall_cse"] = cse["overall"]
        chdgn_rows.append(row)
        print(f"  trial {trial+1}: CSE={cse['overall']:.3f}, t={elapsed:.1f}s")
    all_rows.extend(chdgn_rows)

    # ER
    print("\nRunning ER (Erdos-Renyi)...")
    er_rows = run_baseline("ER", lambda: generate_er(N, K), n_trials, targets, TOLERANCES)
    for r in er_rows:
        print(f"  trial {r['trial']+1}: CSE={r['overall_cse']:.3f}")
    all_rows.extend(er_rows)

    # BA
    print("\nRunning BA (Barabasi-Albert)...")
    ba_rows = run_baseline("BA", lambda: generate_ba(N, K), n_trials, targets, TOLERANCES)
    for r in ba_rows:
        print(f"  trial {r['trial']+1}: CSE={r['overall_cse']:.3f}")
    all_rows.extend(ba_rows)

    # WS
    print("\nRunning WS (Watts-Strogatz, p=0.1)...")
    ws_rows = run_baseline("WS", lambda: generate_ws(N, K, 0.1), n_trials, targets, TOLERANCES)
    for r in ws_rows:
        print(f"  trial {r['trial']+1}: CSE={r['overall_cse']:.3f}")
    all_rows.extend(ws_rows)

    df = pd.DataFrame(all_rows)
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "exp04_baseline_compare.csv", index=False)

    # Summary
    print(f"\n{'='*60}")
    print(f"{'Method':>10} {'CSE(overall)':>14} {'clust_err':>12} {'apl_err':>12} {'modul_err':>12}")
    for method in ["CHDGN", "ER", "BA", "WS"]:
        sub = df[df["method"] == method]
        cse = sub["overall_cse"].mean()
        c_err = sub["error_clustering"].mean() if "error_clustering" in sub else float("nan")
        a_err = sub["error_avg_path_length"].mean() if "error_avg_path_length" in sub else float("nan")
        m_err = sub["error_modularity"].mean() if "error_modularity" in sub else float("nan")
        print(f"{method:>10} {cse:>14.4f} {c_err:>12.4f} {a_err:>12.4f} {m_err:>12.4f}")

    print(f"\n[exp04] Results saved to {out_dir}/exp04_baseline_compare.csv")
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=5)
    args = parser.parse_args()
    main(args.n_trials)
