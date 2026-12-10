"""
Experiment 01: Single-Stage Validation
각 Stage(1~5)를 개별적으로 검증 — 목표 지표 달성률, 제약 상속 확인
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

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")


def run_experiment(name: str, spec: ConstraintSpec, n_trials: int = 5) -> pd.DataFrame:
    rows = []
    for trial in range(n_trials):
        gen = CHDGN(spec, verbose=False)
        t0 = time.time()
        G = gen.generate()
        elapsed = time.time() - t0

        metrics = compute_metrics(G)
        row = {
            "experiment": name,
            "trial": trial,
            "n_nodes": metrics["n_nodes"],
            "n_edges": metrics["n_edges"],
            "elapsed_sec": elapsed,
        }
        for k, target in spec.scalar_targets.items():
            val = metrics.get(k, float("nan"))
            tol = spec.tolerances.get(k, 0.05)
            err = abs(float(val) - float(target)) if not np.isnan(float(val)) else 999.0
            row[f"target_{k}"] = target
            row[f"val_{k}"] = val
            row[f"error_{k}"] = err
            row[f"tol_{k}"] = tol
            row[f"satisfied_{k}"] = err <= tol

        rows.append(row)
        status = "  ".join(
            f"{k}={metrics.get(k, 0.0):.3f}(t={v:.3f})" for k, v in spec.scalar_targets.items()
        )
        print(f"  [{name}] trial {trial+1}/{n_trials}: {status}  [{elapsed:.1f}s]")

    return pd.DataFrame(rows)


def main(n_nodes: int = 200, avg_degree: float = 6.0, n_trials: int = 5):
    N, K = n_nodes, avg_degree
    # Natural ER  stats: N=200, k=6 → C~0.04, APL~3.1, Q~0.39
    # Natural WS  stats: N=200, k=6, p=0.2 → C~0.32, APL~3.75, Q~0.63
    # WS (p=0.25): C~0.25, APL~3.6, Q~0.58  /  WS (p=0.37): C~0.15, APL~3.4, Q~0.50
    experiments = [
        # Stage 2: Clustering
        ("S2_Clust_0.08", ConstraintSpec(n_nodes=N, avg_degree=K, clustering=0.08)),
        ("S2_Clust_0.25", ConstraintSpec(n_nodes=N, avg_degree=K, clustering=0.25)),
        ("S2_Clust_0.30", ConstraintSpec(n_nodes=N, avg_degree=K, clustering=0.30)),
        # Stage 3: Path length
        ("S3_APL_3.1",    ConstraintSpec(n_nodes=N, avg_degree=K, avg_path_length=3.1)),
        ("S3_APL_3.8",    ConstraintSpec(n_nodes=N, avg_degree=K, clustering=0.30, avg_path_length=3.8)),
        # Stage 4: Modularity
        ("S4_Modul_0.40", ConstraintSpec(n_nodes=N, avg_degree=K, modularity=0.40)),
        ("S4_Modul_0.55", ConstraintSpec(n_nodes=N, avg_degree=K, clustering=0.25, modularity=0.55)),
        # Joint: 3 constraints (Scenario A: ER-like, Scenario B: WS-like)
        ("S_A_ER_Joint",  ConstraintSpec(n_nodes=N, avg_degree=K, clustering=0.08,
                                          avg_path_length=3.1, modularity=0.40)),
        ("S_B_WS_Joint",  ConstraintSpec(n_nodes=N, avg_degree=K, clustering=0.25,
                                          avg_path_length=3.7, modularity=0.55)),
        ("S_C_WS_Joint",  ConstraintSpec(n_nodes=N, avg_degree=K, clustering=0.30,
                                          avg_path_length=3.8, modularity=0.60)),
    ]

    all_dfs = []
    for name, spec in experiments:
        print(f"\n{'='*60}")
        print(f"Experiment: {name}")
        df = run_experiment(name, spec, n_trials)
        all_dfs.append(df)

        print(f"\n  Summary ({n_trials} trials):")
        for k in spec.scalar_targets:
            err_col = f"error_{k}"
            sat_col = f"satisfied_{k}"
            if err_col in df.columns:
                print(f"    {k:22s}: error={df[err_col].mean():.4f}±{df[err_col].std():.4f}, "
                      f"satisfied={df[sat_col].mean()*100:.0f}%")
        print(f"    {'time':22s}: {df['elapsed_sec'].mean():.1f}s±{df['elapsed_sec'].std():.1f}s")

    result_df = pd.concat(all_dfs, ignore_index=True)
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    result_df.to_csv(out_dir / "exp01_single_stage.csv", index=False)
    print(f"\n[exp01] Results saved to {out_dir}/exp01_single_stage.csv")
    return result_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-nodes", type=int, default=200)
    parser.add_argument("--avg-degree", type=float, default=6.0)
    parser.add_argument("--n-trials", type=int, default=5)
    args = parser.parse_args()
    main(args.n_nodes, args.avg_degree, args.n_trials)
