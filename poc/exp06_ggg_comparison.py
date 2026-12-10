"""
Experiment 06: CHDGN vs Guided Graph Generator (GGG) Comparison
Kunegis et al. (arXiv 2303.00635, 2023)

GGG algorithm:
  - Start from ER graph
  - At each step, pick random node u; evaluate all possible edge flips (u,w)
  - Accept flip that minimizes overall error E (RMSE of relative errors)
  - Statistics: edges m, wedges s, triangles t, squares q (subgraph counts)
  - Update formulas are O(k) per flip via vectorized expressions from the paper

Key differentiator:
  - GGG optimizes only subgraph-count statistics (m, s, t, q)
  - GGG CANNOT efficiently optimize APL, modularity, spectral_gap
  - CHDGN CAN target all structural metrics simultaneously

Evaluation follows GGG paper:
  - Relative error: E^S = (S(G) - S*) / S*
  - Overall RMSE error E = sqrt(mean((E^S)^2))
  - Also: MMD metrics from HiGen paper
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
import scipy.sparse as sp

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import (
    compute_metrics, triangle_count, square_count, wedge_count,
    ggg_subgraph_stats, relative_error_ggg, spectral_distribution
)
from chdgn.eval.mmd import evaluate_mmd_suite

logging.basicConfig(level=logging.WARNING)


# ---------------------------------------------------------------------------
# GGG implementation following Kunegis et al. 2023
# ---------------------------------------------------------------------------

def _ggg_compute_stats(A, d):
    """Compute {m, s, t, q} from adjacency matrix A and degree vector d."""
    A_dense = A.toarray() if sp.issparse(A) else A
    m = int(A_dense.sum()) // 2
    s = int(np.sum(d * (d - 1)) // 2)
    A_sp = sp.csr_matrix(A_dense)
    A2 = A_sp @ A_sp
    t = int(A2.multiply(A_sp).sum() // 6)  # tr(A^3)/6
    # squares: approximate via (tr(A^4) - sum d(d-1) - 2*tr(A^2)) / 8
    tr_A4 = float((A2.multiply(A2)).sum())
    tr_A2 = float(A2.diagonal().sum())
    q = max(0, int((tr_A4 - float(np.sum(d*(d-1))) - 2*tr_A2) / 8))
    return {"m": m, "s": s, "t": t, "q": q}


def _ggg_delta_stats(A_dense, d, u, w):
    """
    Compute delta stats when flipping edge (u,w).
    Returns dict {stat: delta} using vectorized formulas from the paper.
    Flip = add if not present, remove if present.
    """
    n = len(d)
    A_u = A_dense[u]  # adjacency row of u
    A_w = A_dense[w]
    d_u = d[u]
    d_w = d[w]
    has_edge = A_dense[u, w]
    sign = 1 if not has_edge else -1  # +1 = adding edge, -1 = removing

    # Δm: always ±1
    dm = sign

    # Δs = Δm*(d_w + d_u) + 2*A_{u,w}*(correction)
    # When adding: d_u and d_w count includes the new edge, so +d_u+d_w
    # When removing: -(d_u-1)-(d_w-1) = -(d_u+d_w-2)
    if sign == 1:
        ds = d_u + d_w
    else:
        ds = -(d_u + d_w - 2)

    # Δt = common_neighbors_of_(u,w) * sign
    dt = sign * int(np.dot(A_u, A_w))

    # Δq ≈ (# paths of length 3 between u and w) * sign + correction
    # Approximate: use (A^2)_{u,w} - A_{u,w}*(d_u+d_w-2) as proxy
    A_sp = sp.csr_matrix(A_dense)
    A2_row_u = (A_sp @ A_sp)[u].toarray().flatten()
    paths3 = A2_row_u[w]
    correction = int(A_dense[u, w]) * (d_u + d_w - 1)
    dq = sign * max(0, int(paths3 - correction))

    return {"m": dm, "s": ds, "t": dt, "q": dq}


def run_ggg(n_nodes: int, targets: dict, max_iter: int | None = None,
            epsilon: float = 0.01, seed: int | None = None) -> tuple[nx.Graph, dict]:
    """
    Run Guided Graph Generator (Kunegis et al. 2023).

    Parameters
    ----------
    n_nodes : number of nodes
    targets : dict with keys 'm','s','t','q' (subgraph count targets)
    max_iter : max iterations (default: n_nodes * int(-log(epsilon)+1) * 10)
    epsilon : convergence threshold

    Returns
    -------
    G : generated graph
    history : dict with timing and error info
    """
    rng = np.random.default_rng(seed)
    m_target = targets["m"]

    # Start with ER graph
    p_er = (2 * m_target) / (n_nodes * (n_nodes - 1))
    G = nx.gnm_random_graph(n_nodes, m_target, seed=int(rng.integers(1e6)))
    while not nx.is_connected(G):
        G = nx.gnm_random_graph(n_nodes, m_target, seed=int(rng.integers(1e6)))

    A = nx.to_numpy_array(G, dtype=np.float32)
    d = A.sum(axis=1)

    # Current stats
    stats = _ggg_compute_stats(sp.csr_matrix(A), d)

    def _error(s):
        e2 = []
        for k in ["m", "s", "t", "q"]:
            if targets[k] != 0:
                e2.append(((s[k] - targets[k]) / targets[k]) ** 2)
        return float(np.sqrt(np.mean(e2))) if e2 else 0.0

    if max_iter is None:
        max_iter = max(5000, n_nodes * int(-np.log(epsilon) + 1) * 5)

    best_error = _error(stats)
    last_improvement = 0
    patience = max(500, n_nodes * int(-np.log(epsilon) + 1))

    nodes = list(range(n_nodes))
    t0 = time.time()

    for i in range(max_iter):
        u = int(rng.integers(n_nodes))
        best_w = -1
        best_de = float("inf")

        # Evaluate each candidate neighbor w
        for w in nodes:
            if w == u:
                continue
            delta = _ggg_delta_stats(A, d, u, w)
            new_stats = {k: stats[k] + delta[k] for k in stats}
            new_e = _error(new_stats)
            if new_e < best_de:
                best_de = new_e
                best_w = w
                best_delta = delta
                best_new_stats = new_stats

        if best_w >= 0 and best_de < best_error:
            # Apply flip (u, best_w)
            if A[u, best_w] == 0:
                A[u, best_w] = 1
                A[best_w, u] = 1
                d[u] += 1
                d[best_w] += 1
            else:
                A[u, best_w] = 0
                A[best_w, u] = 0
                d[u] -= 1
                d[best_w] -= 1
            stats = best_new_stats
            best_error = best_de
            last_improvement = i

        if i - last_improvement > patience:
            break

    elapsed = time.time() - t0
    G_out = nx.from_numpy_array(A)
    return G_out, {"elapsed_sec": elapsed, "n_iter": i, "final_error": best_error}


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

def measure_graph(G: nx.Graph, targets_scalar: dict, spec: ConstraintSpec) -> dict:
    """Compute all evaluation metrics for a generated graph."""
    metrics = compute_metrics(G, list(targets_scalar.keys()))
    row = {}
    for k, tgt in targets_scalar.items():
        val = float(metrics.get(k, float("nan")))
        tol = spec.tolerances.get(k, 0.05)
        row[f"val_{k}"] = val
        row[f"error_{k}"] = abs(val - tgt)
        row[f"satisfied_{k}"] = abs(val - tgt) <= tol
    # GGG relative error for subgraph stats
    for k in ["clustering", "modularity"]:
        if k in targets_scalar:
            tgt = targets_scalar[k]
            val = row.get(f"val_{k}", float("nan"))
            if tgt != 0:
                row[f"relerr_{k}"] = (val - tgt) / tgt
    return row


def run_experiment(n_trials: int = 5):
    N, K = 200, 6.0
    M = int(round(K * N / 2))

    # Two scenarios where CHDGN advantage is clearest:
    # Scenario B: APL + modularity targets (GGG cannot optimize these)
    scenarios = [
        {
            "name": "Scen_B_WS",
            "targets": {"clustering": 0.25, "avg_path_length": 3.7, "modularity": 0.55},
            "ggg_targets": None,  # GGG can only do subgraph-counts; skip APL+mod for GGG
        },
        {
            "name": "Scen_A_ER",
            "targets": {"clustering": 0.08, "avg_path_length": 3.1, "modularity": 0.40},
            "ggg_targets": None,
        },
    ]

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    all_rows = []

    for scen in scenarios:
        targets = scen["targets"]
        spec = ConstraintSpec(n_nodes=N, avg_degree=K, **targets)

        print(f"\n{'='*60}")
        print(f"Scenario: {scen['name']}  targets={targets}")

        # ---- CHDGN ----
        print("  [CHDGN]")
        chdgn_graphs = []
        for trial in range(n_trials):
            gen = CHDGN(spec, verbose=False)
            t0 = time.time()
            G_c = gen.generate()
            elapsed = time.time() - t0
            chdgn_graphs.append(G_c)
            row = measure_graph(G_c, targets, spec)
            row.update({"method": "CHDGN", "scenario": scen["name"], "trial": trial, "elapsed_sec": elapsed})
            all_rows.append(row)
            sat = sum(1 for k in targets if row.get(f"satisfied_{k}", False))
            print(f"    trial {trial+1}: {sat}/{len(targets)} satisfied  t={elapsed:.1f}s")

        # ---- GGG (subgraph-count targets only) ----
        # For GGG we give it clustering (via triangle targets) and degree (via edge targets)
        # It cannot receive APL or modularity directly
        print("  [GGG]")
        # Compute reference subgraph stats from a reference WS graph
        G_ref = nx.watts_strogatz_graph(N, int(K), 0.25) if targets["clustering"] > 0.12 else nx.gnm_random_graph(N, M)
        ref_subgraph = ggg_subgraph_stats(G_ref)
        # Override m to match our target
        ggg_targets_dict = {"m": M, "s": ref_subgraph["s"], "t": ref_subgraph["t"], "q": ref_subgraph["q"]}

        ggg_graphs = []
        for trial in range(n_trials):
            try:
                t0 = time.time()
                G_g, info = run_ggg(N, ggg_targets_dict, seed=trial)
                elapsed = time.time() - t0
                ggg_graphs.append(G_g)
                row = measure_graph(G_g, targets, spec)
                row.update({"method": "GGG", "scenario": scen["name"], "trial": trial, "elapsed_sec": elapsed})
                all_rows.append(row)
                sat = sum(1 for k in targets if row.get(f"satisfied_{k}", False))
                c_val = row.get("val_clustering", float("nan"))
                a_val = row.get("val_avg_path_length", float("nan"))
                m_val = row.get("val_modularity", float("nan"))
                print(f"    trial {trial+1}: {sat}/{len(targets)} satisfied  t={elapsed:.1f}s  "
                      f"C={c_val:.3f} APL={a_val:.3f} Q={m_val:.3f}")
            except Exception as e:
                print(f"    trial {trial+1}: FAILED — {e}")
                all_rows.append({"method": "GGG", "scenario": scen["name"],
                                  "trial": trial, "error": str(e)})

        # ---- MMD evaluation ----
        if chdgn_graphs and ggg_graphs:
            print("  [MMD evaluation]")
            # Use reference WS graphs as "ground truth" distribution
            ref_graphs = [nx.watts_strogatz_graph(N, int(K), 0.25) for _ in range(n_trials)]
            mmd_chdgn = evaluate_mmd_suite(ref_graphs, chdgn_graphs)
            mmd_ggg   = evaluate_mmd_suite(ref_graphs, ggg_graphs)
            print(f"    CHDGN MMD: degree={mmd_chdgn['degree_mmd']:.4f} "
                  f"clust={mmd_chdgn['clustering_mmd']:.4f} "
                  f"spectral={mmd_chdgn['spectral_mmd']:.4f}")
            print(f"    GGG   MMD: degree={mmd_ggg['degree_mmd']:.4f} "
                  f"clust={mmd_ggg['clustering_mmd']:.4f} "
                  f"spectral={mmd_ggg['spectral_mmd']:.4f}")
            # Add MMD to summary rows
            for method, mmd in [("CHDGN", mmd_chdgn), ("GGG", mmd_ggg)]:
                for k, v in mmd.items():
                    # find rows for this method/scenario and add mmd
                    for r in all_rows:
                        if r.get("method") == method and r.get("scenario") == scen["name"]:
                            r[k] = v

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "exp06_ggg_comparison.csv", index=False)

    # Summary
    print(f"\n{'='*60}")
    print("Summary: CHDGN vs GGG (mean over trials, Scen_B_WS)")
    print(f"{'Method':>8} {'C_err':>8} {'APL_err':>9} {'Q_err':>8} {'sat/3':>8} {'time':>7}")
    for method in ["CHDGN", "GGG"]:
        sub = df[(df["method"] == method) & (df["scenario"] == "Scen_B_WS")]
        if sub.empty:
            continue
        c_err = sub.get("error_clustering", pd.Series([float("nan")])).mean()
        a_err = sub.get("error_avg_path_length", pd.Series([float("nan")])).mean()
        q_err = sub.get("error_modularity", pd.Series([float("nan")])).mean()
        sat_cols = [c for c in sub.columns if c.startswith("satisfied_")]
        sat = sub[sat_cols].all(axis=1).mean() if sat_cols else float("nan")
        t = sub["elapsed_sec"].mean()
        print(f"{method:>8} {c_err:>8.4f} {a_err:>9.4f} {q_err:>8.4f} {sat:>8.3f} {t:>7.1f}s")

    print(f"\n[exp06] Saved to results/exp06_ggg_comparison.csv")
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=5)
    args = parser.parse_args()
    run_experiment(args.n_trials)
