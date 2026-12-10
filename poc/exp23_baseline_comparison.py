"""
Experiment 23: Formal Baseline Comparison for Paper

Purpose
-------
Provide the definitive multi-method comparison for the paper, evaluating:
  CHDGN (n_passes=5) vs GGG vs ER vs BA vs WS

on the SAME 6-constraint scenario (Scenario A from exp21) using rigorous metrics:
  - Per-constraint: achieved mean ± std, absolute error, RMSE
  - Overall RMSE across all 5 scalar constraints
  - Satisfaction rate with 95% binomial confidence intervals
  - Per-metric t-test (each baseline vs. CHDGN), p-values
  - MMD suite (degree / clustering / spectral distribution similarity)

Key design choices
------------------
  - CHDGN results reloaded from exp21 CSV (no re-run needed)
  - GGG: 10 trials (80s/trial × 10 ≈ 13 min); targets m=600, t≈250 (for C=0.25)
  - ER / BA / WS: 30 trials each (< 5s total)
  - N=200, avg_degree=6, Scenario A: C=0.25, APL=3.7, Q=0.55, λ₂=0.15, r=-0.10

Usage
-----
    python poc/exp23_baseline_comparison.py 2>&1 | tee poc/results/exp23_log.txt
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import (
    compute_metrics, constraint_violation,
    ggg_subgraph_stats,
)
from chdgn.eval.mmd import evaluate_mmd_suite

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Shared parameters ─────────────────────────────────────────────────────────
N        = 200
AVG_DEG  = 6.0
M        = int(round(AVG_DEG * N / 2))   # 600 edges

TARGETS = dict(
    clustering=0.25,
    avg_path_length=3.7,
    modularity=0.55,
    spectral_gap=0.15,
    assortativity=-0.10,
)
TOLERANCES = dict(
    clustering=0.05,
    avg_path_length=0.30,
    modularity=0.05,
    spectral_gap=0.03,
    assortativity=0.05,
)

CONSTRAINT_KEYS = list(TARGETS.keys())
SHORT = {"clustering":"C", "avg_path_length":"APL",
         "modularity":"Q", "spectral_gap":"λ₂", "assortativity":"r"}

N_CHDGN = 30   # reuse exp21 Scenario A n_passes=5
N_GGG   = 10
N_RAND  = 30   # ER / BA / WS


# ── Helper: evaluate one graph ────────────────────────────────────────────────
def eval_graph(G: nx.Graph) -> dict:
    m = compute_metrics(G, CONSTRAINT_KEYS)
    row = {}
    for k in CONSTRAINT_KEYS:
        v = m.get(k, float("nan"))
        row[k] = round(v, 5)
        row[f"err_{k}"] = round(abs(v - TARGETS[k]), 5)
        row[f"sat_{k}"] = int(abs(v - TARGETS[k]) <= TOLERANCES[k])
    row["overall_sat"] = int(all(row[f"sat_{k}"] for k in CONSTRAINT_KEYS))
    sq_errs = [(row[k] - TARGETS[k])**2 for k in CONSTRAINT_KEYS]
    row["rmse"] = round(float(np.sqrt(np.mean(sq_errs))), 5)
    return row


# ── GGG implementation (from exp06, unchanged) ────────────────────────────────
def _ggg_compute_stats(A_sp, d):
    t = int(A_sp.multiply(A_sp @ A_sp).sum() // 6)
    s = int(np.sum(d * (d - 1)) // 2)
    A = A_sp.toarray()
    A2 = A @ A
    q = int((np.sum(A2 * A2) - np.sum(A2 * A)) // 8)
    m = int(A_sp.sum() // 2)
    return {"m": m, "s": s, "t": t, "q": q}


def _ggg_delta_stats(A_dense, d, u, w):
    edge_exists = A_dense[u, w] != 0
    sign = -1 if edge_exists else 1
    nbrs_u = set(np.where(A_dense[u] != 0)[0])
    nbrs_w = set(np.where(A_dense[w] != 0)[0])
    common = nbrs_u & nbrs_w
    dt = sign * len(common)
    du_deg = d[u]; dw_deg = d[w]
    ds_u = sign * (du_deg - int(edge_exists))
    ds_w = sign * (dw_deg - int(edge_exists))
    ds = ds_u + ds_w
    dm = sign
    paths3 = 0
    for v in (nbrs_u | nbrs_w) - {u, w}:
        paths3 += int(A_dense[u, v] != 0) * int(A_dense[w, v] != 0)
    correction = len(common)
    dq = sign * max(0, int(paths3 - correction))
    return {"m": dm, "s": ds, "t": dt, "q": dq}


def run_ggg(n_nodes, targets, max_iter=None, epsilon=0.01, seed=None):
    rng = np.random.default_rng(seed)
    m_target = targets["m"]
    G = nx.gnm_random_graph(n_nodes, m_target, seed=int(rng.integers(1e6)))
    while not nx.is_connected(G):
        G = nx.gnm_random_graph(n_nodes, m_target, seed=int(rng.integers(1e6)))
    A = nx.to_numpy_array(G, dtype=np.float32)
    d = A.sum(axis=1)
    stats_cur = _ggg_compute_stats(sp.csr_matrix(A), d)

    def _error(s):
        e2 = [((s[k] - targets[k]) / targets[k])**2
              for k in ["m", "s", "t", "q"] if targets[k] != 0]
        return float(np.sqrt(np.mean(e2))) if e2 else 0.0

    if max_iter is None:
        max_iter = max(5000, n_nodes * int(-np.log(epsilon) + 1) * 5)

    best_error = _error(stats_cur)
    last_improvement = 0
    patience = max(500, n_nodes * int(-np.log(epsilon) + 1))
    nodes = list(range(n_nodes))

    for i in range(max_iter):
        u = int(rng.integers(n_nodes))
        best_w, best_de = -1, float("inf")
        for w in nodes:
            if w == u:
                continue
            delta = _ggg_delta_stats(A, d, u, w)
            new_stats = {k: stats_cur[k] + delta[k] for k in stats_cur}
            ne = _error(new_stats)
            if ne < best_de:
                best_de, best_w, best_delta, best_new_stats = ne, w, delta, new_stats
        if best_w >= 0 and best_de < best_error:
            if A[u, best_w] == 0:
                A[u, best_w] = A[best_w, u] = 1; d[u] += 1; d[best_w] += 1
            else:
                A[u, best_w] = A[best_w, u] = 0; d[u] -= 1; d[best_w] -= 1
            stats_cur = best_new_stats
            best_error = best_de
            last_improvement = i
        if i - last_improvement > patience and best_error < epsilon:
            break

    G_out = nx.from_numpy_array(A)
    return G_out


# ── Statistics helpers ─────────────────────────────────────────────────────────
def summarize(rows: list[dict], method: str) -> dict:
    df = pd.DataFrame(rows)
    summary = {"method": method, "n": len(df)}
    for k in CONSTRAINT_KEYS:
        vals = df[k].values
        tgt = TARGETS[k]
        errs = np.abs(vals - tgt)
        sq_errs = (vals - tgt)**2
        se = np.std(vals, ddof=1) / np.sqrt(len(vals))
        summary[f"{k}_mean"]  = round(float(np.mean(vals)), 4)
        summary[f"{k}_std"]   = round(float(np.std(vals, ddof=1)), 4)
        summary[f"{k}_mae"]   = round(float(np.mean(errs)), 4)
        summary[f"{k}_rmse"]  = round(float(np.sqrt(np.mean(sq_errs))), 4)
        summary[f"{k}_se"]    = round(float(se), 4)
        summary[f"{k}_ci95_lo"] = round(float(np.mean(vals) - 1.96*se), 4)
        summary[f"{k}_ci95_hi"] = round(float(np.mean(vals) + 1.96*se), 4)
        summary[f"{k}_sat"]   = round(float(df[f"sat_{k}"].mean()*100), 1)
    # Overall RMSE
    all_errs = np.concatenate([(df[k] - TARGETS[k]).values for k in CONSTRAINT_KEYS])
    summary["overall_rmse"] = round(float(np.sqrt(np.mean(all_errs**2))), 4)
    # Satisfaction rate + 95% CI
    n_sat = int(df["overall_sat"].sum())
    n_tot = len(df)
    sat_rate = n_sat / n_tot
    ci = stats.binom.interval(0.95, n_tot, sat_rate)
    summary["overall_sat"]    = round(sat_rate * 100, 1)
    summary["sat_ci95_lo"]    = round(ci[0] / n_tot * 100, 1)
    summary["sat_ci95_hi"]    = round(ci[1] / n_tot * 100, 1)
    return summary


def pairwise_ttest(df_chdgn: pd.DataFrame, df_other: pd.DataFrame) -> dict:
    """Per-constraint two-sample t-test: CHDGN vs other (on absolute error)."""
    result = {}
    for k in CONSTRAINT_KEYS:
        errs_c = np.abs(df_chdgn[k].values - TARGETS[k])
        errs_o = np.abs(df_other[k].values - TARGETS[k])
        t, p = stats.ttest_ind(errs_o, errs_c)   # H1: other has larger error
        result[k] = {"t": round(t, 3), "p": round(p, 4)}
    return result


def print_comparison_table(summaries: list[dict]):
    methods = [s["method"] for s in summaries]
    logger.info("")
    logger.info("=" * 90)
    logger.info("BASELINE COMPARISON: per-constraint absolute error (MAE) and satisfaction rate")
    logger.info("=" * 90)
    header = f"  {'Method':<12}  " + "  ".join(f"{SHORT[k]:>8}" for k in CONSTRAINT_KEYS) + "  Overall RMSE  Sat% (95% CI)"
    logger.info(header)
    logger.info("  " + "─" * (len(header) - 2))
    for s in summaries:
        errs = "  ".join(f"{s[f'{k}_mae']:>8.4f}" for k in CONSTRAINT_KEYS)
        sat_str = f"{s['overall_sat']:>5.1f}% [{s['sat_ci95_lo']:.1f},{s['sat_ci95_hi']:.1f}]"
        logger.info(f"  {s['method']:<12}  {errs}  {s['overall_rmse']:>11.4f}  {sat_str}")

    logger.info("")
    logger.info("Achieved mean ± std:")
    for k in CONSTRAINT_KEYS:
        logger.info(f"  {SHORT[k]:>4} (target={TARGETS[k]:+.3f}):")
        for s in summaries:
            logger.info(f"    {s['method']:<12}: {s[f'{k}_mean']:+.4f} ± {s[f'{k}_std']:.4f}  "
                        f"(sat={s[f'{k}_sat']:.0f}%)")

    logger.info("")
    logger.info("Overall satisfaction rate:")
    for s in summaries:
        logger.info(f"  {s['method']:<12}: {s['overall_sat']:>5.1f}%  "
                    f"95% CI [{s['sat_ci95_lo']:.1f}%, {s['sat_ci95_hi']:.1f}%]  "
                    f"RMSE={s['overall_rmse']:.4f}")


def print_pvalue_table(tests: dict):
    logger.info("")
    logger.info("=" * 70)
    logger.info("T-TEST: each baseline vs. CHDGN (absolute error, two-sample)")
    logger.info("H1: baseline has LARGER absolute error than CHDGN")
    logger.info("=" * 70)
    header = f"  {'vs.':<12}  " + "  ".join(f"{SHORT[k]:>10}" for k in CONSTRAINT_KEYS)
    logger.info(header)
    logger.info("  " + "─" * (len(header) - 2))
    for method, res in tests.items():
        row = f"  {method:<12}  "
        for k in CONSTRAINT_KEYS:
            t, p = res[k]["t"], res[k]["p"]
            sig = "*" if p < 0.05 else " "
            row += f"  p={p:.3f}{sig}"
        logger.info(row)
    logger.info("  (* = significant at p<0.05)")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 70)
    logger.info("Experiment 23: Formal Baseline Comparison for Paper")
    logger.info(f"  N={N}, avg_degree={AVG_DEG}")
    logger.info(f"  Targets: C={TARGETS['clustering']}, APL={TARGETS['avg_path_length']}, "
                f"Q={TARGETS['modularity']}, λ₂={TARGETS['spectral_gap']}, r={TARGETS['assortativity']}")
    logger.info(f"  CHDGN: {N_CHDGN} trials (from exp21)  |  GGG: {N_GGG} trials  |  Random: {N_RAND} trials")
    logger.info("=" * 70)

    all_rows = {}

    # ── (0) CHDGN: reload from exp21 CSV ─────────────────────────────────────
    logger.info("\n[Method 0] CHDGN (n_passes=5) — loading from exp21 ...")
    exp21 = pd.read_csv(RESULTS_DIR / "exp21_six_constraint_passes.csv")
    sub21 = exp21[(exp21["scenario"] == "A_r-0.10") & (exp21["n_passes"] == 5)].copy()

    # Map exp21 column names to our format
    col_map = {
        "clu_achieved": "clustering",
        "apl_achieved": "avg_path_length",
        "mod_achieved": "modularity",
        "spe_achieved": "spectral_gap",
        "ass_achieved": "assortativity",
    }
    chdgn_rows = []
    for _, row in sub21.iterrows():
        r = {}
        for old, new in col_map.items():
            r[new] = row[old]
        r = {**r, **eval({k: r[k] for k in CONSTRAINT_KEYS})}
        chdgn_rows.append(r)
    # Recompute sat/rmse fields from scratch
    chdgn_rows_full = []
    for r in chdgn_rows:
        full = dict(r)
        for k in CONSTRAINT_KEYS:
            full[f"err_{k}"]  = abs(r[k] - TARGETS[k])
            full[f"sat_{k}"]  = int(abs(r[k] - TARGETS[k]) <= TOLERANCES[k])
        full["overall_sat"] = int(all(full[f"sat_{k}"] for k in CONSTRAINT_KEYS))
        sq = [(r[k] - TARGETS[k])**2 for k in CONSTRAINT_KEYS]
        full["rmse"] = float(np.sqrt(np.mean(sq)))
        chdgn_rows_full.append(full)

    all_rows["CHDGN"] = chdgn_rows_full
    logger.info(f"  Loaded {len(chdgn_rows_full)} CHDGN trials.")

    # ── (1) GGG ───────────────────────────────────────────────────────────────
    logger.info(f"\n[Method 1] GGG ({N_GGG} trials) ...")
    # Compute GGG subgraph targets: m=600 edges, t≈250 (for C=0.25)
    # Estimate wedges s from a WS reference
    G_ref = nx.watts_strogatz_graph(N, int(AVG_DEG), 0.253, seed=0)
    ref_stats = ggg_subgraph_stats(G_ref)
    # Override triangle target to correspond to C=0.25
    t_target = int(0.25 * ref_stats["s"] / 3)
    ggg_targets = {"m": M, "s": ref_stats["s"], "t": t_target, "q": ref_stats["q"]}
    logger.info(f"  GGG targets: m={M}, s={ref_stats['s']}, t={t_target} (for C≈0.25), q={ref_stats['q']}")

    ggg_rows = []
    ggg_graphs = []
    for trial in range(N_GGG):
        t0 = time.time()
        G = run_ggg(N, ggg_targets, seed=trial)
        elapsed = time.time() - t0
        r = eval_graph(G)
        r["elapsed"] = round(elapsed, 2)
        ggg_rows.append(r)
        ggg_graphs.append(G)
        logger.info(
            f"  Trial {trial:2d}: {elapsed:5.1f}s  "
            f"C={r['clustering']:.3f}  APL={r['avg_path_length']:.3f}  "
            f"Q={r['modularity']:.3f}  λ₂={r['spectral_gap']:.3f}  r={r['assortativity']:.3f}  "
            f"sat={'✓' if r['overall_sat'] else '✗'}"
        )
    all_rows["GGG"] = ggg_rows
    logger.info(f"  GGG done. avg time={np.mean([r['elapsed'] for r in ggg_rows]):.1f}s")

    # ── (2) ER ────────────────────────────────────────────────────────────────
    logger.info(f"\n[Method 2] ER — Erdős-Rényi ({N_RAND} trials) ...")
    er_rows = []
    er_graphs = []
    for trial in range(N_RAND):
        G = nx.gnm_random_graph(N, M, seed=trial)
        while not nx.is_connected(G):
            G = nx.gnm_random_graph(N, M, seed=trial + 10000)
        r = eval_graph(G)
        er_rows.append(r)
        er_graphs.append(G)
    all_rows["ER"] = er_rows
    c_mean = np.mean([r["clustering"] for r in er_rows])
    logger.info(f"  ER done. avg C={c_mean:.3f}  (target=0.25)")

    # ── (3) BA ────────────────────────────────────────────────────────────────
    logger.info(f"\n[Method 3] BA — Barabási-Albert ({N_RAND} trials) ...")
    ba_rows = []
    ba_graphs = []
    m_ba = int(AVG_DEG / 2)  # m=3 → avg_degree≈6
    for trial in range(N_RAND):
        G = nx.barabasi_albert_graph(N, m_ba, seed=trial)
        r = eval_graph(G)
        ba_rows.append(r)
        ba_graphs.append(G)
    all_rows["BA"] = ba_rows
    logger.info(f"  BA done. avg C={np.mean([r['clustering'] for r in ba_rows]):.3f}")

    # ── (4) WS (Stage 1 only — initialization baseline) ──────────────────────
    logger.info(f"\n[Method 4] WS — Watts-Strogatz, p=0.253 ({N_RAND} trials) ...")
    ws_rows = []
    ws_graphs = []
    for trial in range(N_RAND):
        G = nx.watts_strogatz_graph(N, int(AVG_DEG), 0.253, seed=trial)
        r = eval_graph(G)
        ws_rows.append(r)
        ws_graphs.append(G)
    all_rows["WS"] = ws_rows
    logger.info(f"  WS done. avg C={np.mean([r['clustering'] for r in ws_rows]):.3f}")

    # ── Save raw CSV ──────────────────────────────────────────────────────────
    csv_rows = []
    for method, rows in all_rows.items():
        for i, r in enumerate(rows):
            csv_rows.append({"method": method, "trial": i, **r})
    df_all = pd.DataFrame(csv_rows)
    out_path = RESULTS_DIR / "exp23_baseline_comparison.csv"
    df_all.to_csv(out_path, index=False)
    logger.info(f"\nRaw results → {out_path}")

    # ── Summary statistics ────────────────────────────────────────────────────
    method_order = ["CHDGN", "GGG", "ER", "BA", "WS"]
    summaries = [summarize(all_rows[m], m) for m in method_order]

    print_comparison_table(summaries)

    # ── MMD comparison ────────────────────────────────────────────────────────
    logger.info("")
    logger.info("=" * 70)
    logger.info("MMD SUITE (vs. WS reference distribution)")
    logger.info("Lower MMD = more similar to WS reference distribution")
    logger.info("=" * 70)
    # Use a pool of WS graphs as "reference distribution" (what random WS looks like)
    ws_ref_pool = [nx.watts_strogatz_graph(N, int(AVG_DEG), 0.253, seed=100+i) for i in range(30)]
    mmd_methods = {"CHDGN": chdgn_rows_full, "GGG": ggg_rows, "ER": er_rows, "BA": ba_rows}
    for method, rows in mmd_methods.items():
        gen_graphs_for_mmd = []
        # Reconstruct from achieved metrics — approximate, for MMD we need actual graphs
        # Use the stored graphs instead
        if method == "GGG":
            gen_graphs_for_mmd = ggg_graphs
        elif method == "ER":
            gen_graphs_for_mmd = er_graphs[:N_GGG]  # limit to same N for fairness
        elif method == "BA":
            gen_graphs_for_mmd = ba_graphs[:N_GGG]

    # MMD for GGG vs. WS reference
    try:
        for method, graphs in [("GGG", ggg_graphs), ("ER", er_graphs[:10]),
                                ("BA", ba_graphs[:10]), ("WS", ws_graphs[:10])]:
            mmd = evaluate_mmd_suite(graphs, ws_ref_pool)
            logger.info(f"  {method:<6}: degree={mmd.get('degree',float('nan')):.4f}  "
                        f"clustering={mmd.get('clustering',float('nan')):.4f}  "
                        f"spectral={mmd.get('spectral',float('nan')):.4f}")
    except Exception as e:
        logger.warning(f"  MMD evaluation failed: {e}")

    # ── T-test ────────────────────────────────────────────────────────────────
    df_chdgn = pd.DataFrame(all_rows["CHDGN"])
    tests = {}
    for method in ["GGG", "ER", "BA", "WS"]:
        df_other = pd.DataFrame(all_rows[method])
        tests[method] = pairwise_ttest(df_chdgn, df_other)
    print_pvalue_table(tests)

    # ── Save summary CSV ──────────────────────────────────────────────────────
    summary_df = pd.DataFrame(summaries)
    summary_path = RESULTS_DIR / "exp23_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"\nSummary saved → {summary_path}")
    logger.info("Done.")


def eval(row_dict):
    """Re-evaluate sat/rmse fields for a given dict of constraint values."""
    r = dict(row_dict)
    for k in CONSTRAINT_KEYS:
        r[f"err_{k}"]  = abs(r[k] - TARGETS[k])
        r[f"sat_{k}"]  = int(abs(r[k] - TARGETS[k]) <= TOLERANCES[k])
    r["overall_sat"] = int(all(r[f"sat_{k}"] for k in CONSTRAINT_KEYS))
    sq = [(r[k] - TARGETS[k])**2 for k in CONSTRAINT_KEYS]
    r["rmse"] = float(np.sqrt(np.mean(sq)))
    return r


if __name__ == "__main__":
    main()
