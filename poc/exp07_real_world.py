"""
Experiment 07: Real-World Network Reproduction
Following GGG paper evaluation methodology (Kunegis et al. 2023).

Given a real-world network G_ref, extract its structural statistics as targets
and ask CHDGN to reproduce a synthetic G with the same statistics.

Evaluation:
  - GGG paper style: relative error E^S = (S(G) - S(G_ref)) / S(G_ref)
  - HiGen paper style: MMD for degree, clustering, spectral distributions
  - CSE for each constraint

Networks (all available in networkx built-ins or classic datasets):
  - Karate club (Zachary, 1977): 34 nodes, 78 edges
  - Florentine families: 15 nodes, 20 edges (smaller test)
  - Davis women's club: 18 nodes
  - Les Misérables co-occurrence: 77 nodes, 254 edges
  - Custom: Barabasi-Albert reference (100 nodes)
  - Custom: WS small-world reference (100 nodes)
"""

import sys
import os
import time
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
os.chdir(Path(__file__).parent)

import networkx as nx
import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import (
    compute_metrics, ggg_subgraph_stats, relative_error_ggg,
    local_clustering_distribution, spectral_distribution
)
from chdgn.eval.mmd import evaluate_mmd_suite

logging.basicConfig(level=logging.WARNING)


def load_real_networks() -> dict[str, nx.Graph]:
    """Load small real-world networks available in networkx."""
    networks = {}

    # Karate club (Zachary 1977) - 34 nodes, 78 edges
    G = nx.karate_club_graph()
    networks["karate"] = nx.Graph(G)

    # Les Misérables - 77 nodes
    try:
        G = nx.les_miserables_graph()
        networks["les_mis"] = nx.Graph(G)
    except Exception:
        pass

    # Florentine families - 15 nodes
    G = nx.florentine_families_graph()
    networks["florentine"] = nx.Graph(G)

    # Custom: Barabási-Albert (100 nodes, m=3)  — common benchmark
    G = nx.barabasi_albert_graph(100, 3, seed=42)
    networks["ba_100"] = nx.Graph(G)

    # Custom: Watts-Strogatz small-world (100 nodes)
    G = nx.watts_strogatz_graph(100, 6, 0.1, seed=42)
    networks["ws_100"] = nx.Graph(G)

    # Davis women's social club — bipartite, skip
    # Instead, use stochastic block model as community-structure reference
    sizes = [25, 25, 25, 25]
    p_in, p_out = 0.3, 0.05
    p_mat = [[p_in if i == j else p_out for j in range(4)] for i in range(4)]
    G = nx.stochastic_block_model(sizes, p_mat, seed=42)
    networks["sbm_4comm"] = nx.Graph(G)

    return networks


def extract_spec_from_network(G: nx.Graph, N_override: int | None = None) -> ConstraintSpec:
    """
    Extract ConstraintSpec targets from a real-world graph.
    Uses LCC for path length calculation.
    """
    G_lcc = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    n = G_lcc.number_of_nodes() if N_override is None else N_override
    metrics = compute_metrics(G_lcc, ["clustering", "avg_path_length", "modularity"])

    clustering_val = float(metrics.get("clustering", 0.1))
    apl_val = float(metrics.get("avg_path_length", 3.0))
    mod_val = float(metrics.get("modularity", 0.3))
    avg_deg = 2 * G_lcc.number_of_edges() / G_lcc.number_of_nodes()

    return ConstraintSpec(
        n_nodes=n,
        avg_degree=avg_deg,
        clustering=clustering_val,
        avg_path_length=apl_val,
        modularity=mod_val,
    )


def run_experiment(n_trials: int = 5):
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    networks = load_real_networks()
    print(f"Loaded {len(networks)} networks: {list(networks.keys())}")

    all_rows = []
    ref_stats_rows = []

    for net_name, G_ref in networks.items():
        G_lcc = G_ref.subgraph(max(nx.connected_components(G_ref), key=len)).copy()
        n_ref = G_lcc.number_of_nodes()
        m_ref = G_lcc.number_of_edges()
        avg_deg = 2 * m_ref / n_ref

        print(f"\n{'='*60}")
        print(f"Network: {net_name}  N={n_ref}, M={m_ref}, <k>={avg_deg:.2f}")

        # Get reference statistics
        ref_metrics = compute_metrics(G_lcc, ["clustering", "avg_path_length", "modularity"])
        c_ref = float(ref_metrics.get("clustering", 0.1))
        apl_ref = float(ref_metrics.get("avg_path_length", 3.0))
        q_ref = float(ref_metrics.get("modularity", 0.3))
        ref_subgraph = ggg_subgraph_stats(G_lcc)

        ref_row = {
            "network": net_name, "n": n_ref, "m": m_ref, "avg_deg": avg_deg,
            "clustering": c_ref, "avg_path_length": apl_ref, "modularity": q_ref,
            **{f"sg_{k}": v for k, v in ref_subgraph.items()}
        }
        ref_stats_rows.append(ref_row)
        print(f"  Ref stats: C={c_ref:.3f}, APL={apl_ref:.3f}, Q={q_ref:.3f}")

        # Skip very small graphs (florentine: 15 nodes — too small for CHDGN)
        if n_ref < 20:
            print(f"  Skipping (too small: {n_ref} nodes)")
            continue

        # Build ConstraintSpec
        spec = ConstraintSpec(
            n_nodes=n_ref,
            avg_degree=avg_deg,
            clustering=c_ref,
            avg_path_length=apl_ref if n_ref <= 500 else None,
            modularity=q_ref,
        )
        targets = spec.scalar_targets

        # Run CHDGN trials
        gen_graphs = []
        for trial in range(n_trials):
            gen = CHDGN(spec, verbose=False)
            t0 = time.time()
            try:
                G_gen = gen.generate()
                elapsed = time.time() - t0
                gen_graphs.append(G_gen)
                gen_metrics = compute_metrics(G_gen, list(targets.keys()))

                row = {
                    "network": net_name, "trial": trial, "elapsed_sec": elapsed,
                    "n": n_ref, "m": m_ref, "avg_deg": avg_deg,
                }
                all_sat = True
                for k, tgt in targets.items():
                    val = float(gen_metrics.get(k, float("nan")))
                    tol = spec.tolerances.get(k, 0.05)
                    err = abs(val - tgt)
                    row[f"target_{k}"] = tgt
                    row[f"val_{k}"] = val
                    row[f"error_{k}"] = err
                    row[f"satisfied_{k}"] = err <= tol
                    if err > tol:
                        all_sat = False

                # GGG-style relative error for subgraph stats
                relerr = relative_error_ggg(G_gen, G_lcc)
                for k, v in relerr.items():
                    row[f"ggg_relerr_{k}"] = v

                all_rows.append(row)

                sat_str = "✓" if all_sat else "✗"
                c_val = row.get("val_clustering", float("nan"))
                a_val = row.get("val_avg_path_length", float("nan"))
                q_val = row.get("val_modularity", float("nan"))
                print(f"  trial {trial+1}: {sat_str}  C={c_val:.3f}(t={c_ref:.3f})  "
                      f"APL={a_val:.3f}(t={apl_ref:.3f})  Q={q_val:.3f}(t={q_ref:.3f})  "
                      f"t={elapsed:.1f}s")
            except Exception as e:
                elapsed = time.time() - t0
                print(f"  trial {trial+1}: FAILED ({e})")
                all_rows.append({"network": net_name, "trial": trial,
                                  "elapsed_sec": elapsed, "error": str(e)})

        # MMD evaluation vs reference (compare distribution of generated graphs to ref)
        if gen_graphs:
            ref_ensemble = [G_lcc] * len(gen_graphs)  # use ref graph as "ensemble"
            try:
                mmd = evaluate_mmd_suite(ref_ensemble, gen_graphs)
                print(f"  MMD: degree={mmd['degree_mmd']:.4f} "
                      f"clust={mmd['clustering_mmd']:.4f} "
                      f"spectral={mmd['spectral_mmd']:.4f}")
                for r in all_rows:
                    if r.get("network") == net_name:
                        r.update({f"mmd_{k}": v for k, v in mmd.items()})
            except Exception as e:
                print(f"  MMD failed: {e}")

    df = pd.DataFrame(all_rows)
    df_ref = pd.DataFrame(ref_stats_rows)

    df.to_csv(out_dir / "exp07_real_world.csv", index=False)
    df_ref.to_csv(out_dir / "exp07_real_world_ref_stats.csv", index=False)

    # Summary
    print(f"\n{'='*60}")
    print("Summary per network (mean over trials):")
    print(f"{'Network':>12} {'N':>5} {'C_err':>8} {'APL_err':>9} {'Q_err':>8} {'sat':>6}")
    for net in df["network"].unique() if not df.empty else []:
        sub = df[df["network"] == net]
        c_err = sub.get("error_clustering", pd.Series([float("nan")])).mean()
        a_err = sub.get("error_avg_path_length", pd.Series([float("nan")])).mean()
        q_err = sub.get("error_modularity", pd.Series([float("nan")])).mean()
        sat_cols = [c for c in sub.columns if c.startswith("satisfied_")]
        sat = sub[sat_cols].all(axis=1).mean() if sat_cols else float("nan")
        n_val = sub["n"].iloc[0] if not sub.empty else 0
        print(f"{net:>12} {n_val:>5} {c_err:>8.4f} {a_err:>9.4f} {q_err:>8.4f} {sat:>6.2f}")

    print(f"\n[exp07] Saved to results/exp07_real_world.csv")
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=3)
    args = parser.parse_args()
    run_experiment(args.n_trials)
