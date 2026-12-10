"""
Experiment 03: Scalability Test
N = 100, 200, 500, 1000 노드에서 생성 시간 및 정확도 측정.
"""

import sys
import time
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics

logging.basicConfig(level=logging.WARNING)


def run_scale_trial(n_nodes: int, avg_degree: float = 6.0, timeout: float = 120.0) -> dict:
    spec = ConstraintSpec(
        n_nodes=n_nodes,
        avg_degree=avg_degree,
        clustering=0.25,        # WS-based: achievable
        avg_path_length=None if n_nodes > 500 else 3.7,  # skip APL for large N (expensive)
        modularity=0.55,        # within WS natural range
    )

    gen = CHDGN(spec, verbose=False)
    t0 = time.time()
    G = gen.generate()
    elapsed = time.time() - t0

    metrics = compute_metrics(G, ["clustering", "avg_path_length", "modularity", "spectral_gap"])

    row = {
        "n_nodes": n_nodes,
        "n_edges": G.number_of_edges(),
        "avg_degree": avg_degree,
        "elapsed_sec": elapsed,
        "within_timeout": elapsed < timeout,
    }
    for k, target in spec.scalar_targets.items():
        val = metrics.get(k, float("nan"))
        tol = spec.tolerances.get(k, 0.05)
        err = abs(float(val) - target)
        row[f"target_{k}"] = target
        row[f"val_{k}"] = float(val)
        row[f"error_{k}"] = err
        row[f"satisfied_{k}"] = err <= tol

    return row


def main(node_sizes=None, avg_degree: float = 6.0, n_trials: int = 3):
    if node_sizes is None:
        node_sizes = [100, 200, 500, 1000]

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)

    all_rows = []
    for N in node_sizes:
        print(f"\n{'='*50}")
        print(f"Scale test: N={N}, avg_degree={avg_degree}")
        for trial in range(n_trials):
            try:
                row = run_scale_trial(N, avg_degree)
                row["trial"] = trial
                all_rows.append(row)
                targets_str = {k: row.get(f"target_{k}", "?") for k in ["clustering", "avg_path_length", "modularity"]
                               if f"target_{k}" in row}
                vals_str = {k: f"{row.get(f'val_{k}', 0.0):.3f}" for k in ["clustering", "modularity"]}
                print(f"  trial {trial+1}/{n_trials}: N={N}, t={row['elapsed_sec']:.1f}s, "
                      f"clustering={row.get('val_clustering', 0.0):.3f}, "
                      f"modularity={row.get('val_modularity', 0.0):.3f}")
            except Exception as e:
                print(f"  trial {trial+1}: FAILED — {e}")
                all_rows.append({"n_nodes": N, "trial": trial, "elapsed_sec": float("nan"),
                                  "error": str(e)})

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "exp03_scale_test.csv", index=False)

    print(f"\n{'='*50}")
    print("Scale summary (mean over trials):")
    print(f"{'N':>8} {'time(s)':>10} {'clustering_err':>15} {'modularity_err':>15}")
    for N in node_sizes:
        sub = df[df["n_nodes"] == N]
        t_mean = sub["elapsed_sec"].mean()
        c_err = sub.get("error_clustering", pd.Series([float("nan")])).mean()
        m_err = sub.get("error_modularity", pd.Series([float("nan")])).mean()
        print(f"{N:>8} {t_mean:>10.1f} {c_err:>15.4f} {m_err:>15.4f}")

    print(f"\n[exp03] Results saved to {out_dir}/exp03_scale_test.csv")
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--node-sizes", type=int, nargs="+", default=[100, 200, 500, 1000])
    parser.add_argument("--avg-degree", type=float, default=6.0)
    parser.add_argument("--n-trials", type=int, default=3)
    args = parser.parse_args()
    main(args.node_sizes, args.avg_degree, args.n_trials)
