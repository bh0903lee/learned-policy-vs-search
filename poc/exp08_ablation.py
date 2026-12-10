"""
Experiment 08: Ablation Study
Validates each design decision in CHDGN.

Ablation variants:
  A) WS-vs-ER init: Smart initialization (WS for high-C, ER otherwise) vs always ER
  B) Constraint ordering: Stage3 before Stage2 (APL then C) vs correct order (C then APL)
  C) Constraint inheritance: Triangle protection OFF in Stage3 vs ON (default)
  D) Stage removal: Remove each stage individually to quantify its contribution

These ablations directly address questions raised by GGG (Kunegis 2023) and
HiGen (Karami ICLR 2024):
  - GGG uses no constraint hierarchy → our ordering matters
  - HiGen uses community structure → our Stage 4 matters
  - Constraint inheritance is our key claim → C demonstrates it
"""

import sys
import os
import copy
import time
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
os.chdir(Path(__file__).parent)

import networkx as nx
import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics

logging.basicConfig(level=logging.WARNING)


# ---------------------------------------------------------------------------
# Ablation variant: WS init vs ER init
# ---------------------------------------------------------------------------

def run_ws_vs_er_ablation(spec: ConstraintSpec, n_trials: int = 5) -> pd.DataFrame:
    """Ablation A: Smart WS init vs always ER init."""
    import chdgn.stages.stage1_degree as s1mod

    rows = []

    for init_mode in ["smart", "er_only"]:
        for trial in range(n_trials):
            _orig_run = s1mod.Stage1DegreeSequence.run

            if init_mode == "er_only":
                def _er_only_run(self):
                    n = self.spec.n_nodes
                    m = self.spec.n_edges if self.spec.n_edges else int(round(self.spec.avg_degree * n / 2))
                    return nx.gnm_random_graph(n, m)
                s1mod.Stage1DegreeSequence.run = _er_only_run

            try:
                gen = CHDGN(spec, verbose=False)
                t0 = time.time()
                G = gen.generate()
                elapsed = time.time() - t0
                metrics = compute_metrics(G, list(spec.scalar_targets.keys()))
                row = {"ablation": "A_init", "variant": init_mode, "trial": trial,
                       "elapsed_sec": elapsed}
                for k, tgt in spec.scalar_targets.items():
                    val = float(metrics.get(k, float("nan")))
                    tol = spec.tolerances.get(k, 0.05)
                    row[f"val_{k}"] = val
                    row[f"error_{k}"] = abs(val - tgt)
                    row[f"satisfied_{k}"] = abs(val - tgt) <= tol
                rows.append(row)
            finally:
                s1mod.Stage1DegreeSequence.run = _orig_run

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ablation variant: Constraint ordering (Stage 2 ↔ Stage 3 swapped)
# ---------------------------------------------------------------------------

def run_ordering_ablation(spec: ConstraintSpec, n_trials: int = 5) -> pd.DataFrame:
    """Ablation B: Stage3 before Stage2 (wrong order) vs correct order."""
    from chdgn.stages.stage2_clustering import Stage2Clustering
    from chdgn.stages.stage3_path import Stage3PathLength
    from chdgn.stages.stage4_community import Stage4Community
    from chdgn.stages.stage1_degree import Stage1DegreeSequence

    rows = []

    for order in ["correct", "swapped"]:
        for trial in range(n_trials):
            try:
                s1 = Stage1DegreeSequence(spec)
                G = s1.run()
                t0 = time.time()

                if order == "correct":
                    # S1 → S2(C) → S3(APL) → S4(Q)
                    if spec.clustering is not None:
                        G = Stage2Clustering(spec).run(G)
                    if spec.avg_path_length is not None:
                        G = Stage3PathLength(spec).run(G)
                    if spec.modularity is not None:
                        G = Stage4Community(spec).run(G)
                else:
                    # Swapped: S1 → S3(APL) → S2(C) → S4(Q)
                    if spec.avg_path_length is not None:
                        G = Stage3PathLength(spec).run(G)
                    if spec.clustering is not None:
                        G = Stage2Clustering(spec).run(G)
                    if spec.modularity is not None:
                        G = Stage4Community(spec).run(G)

                elapsed = time.time() - t0
                metrics = compute_metrics(G, list(spec.scalar_targets.keys()))
                row = {"ablation": "B_ordering", "variant": order, "trial": trial,
                       "elapsed_sec": elapsed}
                for k, tgt in spec.scalar_targets.items():
                    val = float(metrics.get(k, float("nan")))
                    tol = spec.tolerances.get(k, 0.05)
                    row[f"val_{k}"] = val
                    row[f"error_{k}"] = abs(val - tgt)
                    row[f"satisfied_{k}"] = abs(val - tgt) <= tol
                rows.append(row)
            except Exception as e:
                rows.append({"ablation": "B_ordering", "variant": order, "trial": trial,
                              "error": str(e)})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ablation variant: Constraint inheritance ON vs OFF
# ---------------------------------------------------------------------------

def run_inheritance_ablation(spec: ConstraintSpec, n_trials: int = 5) -> pd.DataFrame:
    """
    Ablation C: Stage3 with triangle-protection OFF vs ON (default).
    Triangle protection = constraint inheritance for clustering.
    When OFF, Stage3 can swap any edge (including triangle edges),
    potentially destroying clustering achieved in Stage2.
    """
    import chdgn.stages.stage3_path as s3mod

    rows = []

    for inheritance in ["on", "off"]:
        for trial in range(n_trials):
            # Patch _non_triangle_edges to return ALL edges when inheritance=off
            _orig_nt = s3mod._non_triangle_edges
            if inheritance == "off":
                s3mod._non_triangle_edges = lambda G: list(G.edges())

            try:
                gen = CHDGN(spec, verbose=False)
                t0 = time.time()
                G = gen.generate()
                elapsed = time.time() - t0
                metrics = compute_metrics(G, list(spec.scalar_targets.keys()))
                row = {"ablation": "C_inheritance", "variant": inheritance,
                       "trial": trial, "elapsed_sec": elapsed}
                for k, tgt in spec.scalar_targets.items():
                    val = float(metrics.get(k, float("nan")))
                    tol = spec.tolerances.get(k, 0.05)
                    row[f"val_{k}"] = val
                    row[f"error_{k}"] = abs(val - tgt)
                    row[f"satisfied_{k}"] = abs(val - tgt) <= tol
                rows.append(row)
            finally:
                s3mod._non_triangle_edges = _orig_nt

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ablation variant: Stage removal
# ---------------------------------------------------------------------------

def run_stage_removal_ablation(spec: ConstraintSpec, n_trials: int = 5) -> pd.DataFrame:
    """
    Ablation D: Remove each stage individually.
    Measures how much each stage contributes to constraint satisfaction.
    """
    from chdgn.stages.stage2_clustering import Stage2Clustering
    from chdgn.stages.stage3_path import Stage3PathLength
    from chdgn.stages.stage4_community import Stage4Community
    from chdgn.stages.stage1_degree import Stage1DegreeSequence

    rows = []
    variants = {
        "full": [2, 3, 4],
        "no_stage2": [3, 4],
        "no_stage3": [2, 4],
        "no_stage4": [2, 3],
        "no_stage2_3": [4],
        "stage1_only": [],
    }

    for variant, stages in variants.items():
        for trial in range(n_trials):
            try:
                s1 = Stage1DegreeSequence(spec)
                G = s1.run()
                t0 = time.time()

                if 2 in stages and spec.clustering is not None:
                    G = Stage2Clustering(spec).run(G)
                if 3 in stages and spec.avg_path_length is not None:
                    G = Stage3PathLength(spec).run(G)
                if 4 in stages and spec.modularity is not None:
                    G = Stage4Community(spec).run(G)

                elapsed = time.time() - t0
                metrics = compute_metrics(G, list(spec.scalar_targets.keys()))
                row = {"ablation": "D_stage_removal", "variant": variant,
                       "trial": trial, "elapsed_sec": elapsed}
                for k, tgt in spec.scalar_targets.items():
                    val = float(metrics.get(k, float("nan")))
                    tol = spec.tolerances.get(k, 0.05)
                    row[f"val_{k}"] = val
                    row[f"error_{k}"] = abs(val - tgt)
                    row[f"satisfied_{k}"] = abs(val - tgt) <= tol
                rows.append(row)
            except Exception as e:
                rows.append({"ablation": "D_stage_removal", "variant": variant,
                              "trial": trial, "error": str(e)})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Print summary for one ablation
# ---------------------------------------------------------------------------

def print_ablation_summary(df: pd.DataFrame, ablation_name: str, spec: ConstraintSpec):
    sat_cols = [c for c in df.columns if c.startswith("satisfied_")]
    print(f"\n  Ablation {ablation_name}:")
    print(f"  {'Variant':>20} {'C_err':>8} {'APL_err':>9} {'Q_err':>8} {'all_sat':>8} {'time':>7}")
    for variant in df["variant"].unique():
        sub = df[df["variant"] == variant]
        c_err = sub.get("error_clustering", pd.Series([float("nan")])).mean()
        a_err = sub.get("error_avg_path_length", pd.Series([float("nan")])).mean()
        q_err = sub.get("error_modularity", pd.Series([float("nan")])).mean()
        sat = sub[sat_cols].all(axis=1).mean() if sat_cols else float("nan")
        t = sub["elapsed_sec"].mean()
        print(f"  {variant:>20} {c_err:>8.4f} {a_err:>9.4f} {q_err:>8.4f} {sat:>8.2f} {t:>7.1f}s")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(n_trials: int = 5):
    N, K = 200, 6.0
    # Use Scenario B (WS-like) for ablation — all 3 constraints active
    spec = ConstraintSpec(
        n_nodes=N,
        avg_degree=K,
        clustering=0.25,
        avg_path_length=3.7,
        modularity=0.55,
    )
    print(f"Ablation study: N={N}, <k>={K}")
    print(f"Targets: {spec.scalar_targets}")

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    all_dfs = []

    print("\n" + "="*60)
    print("Ablation A: WS init vs ER init")
    df_a = run_ws_vs_er_ablation(spec, n_trials)
    print_ablation_summary(df_a, "A (init)", spec)
    all_dfs.append(df_a)

    print("\n" + "="*60)
    print("Ablation B: Constraint ordering (correct vs swapped)")
    df_b = run_ordering_ablation(spec, n_trials)
    print_ablation_summary(df_b, "B (ordering)", spec)
    all_dfs.append(df_b)

    print("\n" + "="*60)
    print("Ablation C: Constraint inheritance ON vs OFF")
    df_c = run_inheritance_ablation(spec, n_trials)
    print_ablation_summary(df_c, "C (inheritance)", spec)
    all_dfs.append(df_c)

    print("\n" + "="*60)
    print("Ablation D: Stage removal")
    df_d = run_stage_removal_ablation(spec, n_trials)
    print_ablation_summary(df_d, "D (stage removal)", spec)
    all_dfs.append(df_d)

    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all.to_csv(out_dir / "exp08_ablation.csv", index=False)
    print(f"\n[exp08] Saved to results/exp08_ablation.csv")
    return df_all


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=5)
    args = parser.parse_args()
    main(args.n_trials)
