"""
Experiment 31 (P2b): External baseline comparison (hang-safe rewrite of exp23).

Reviewers want CHDGN compared against EXTERNAL generators, not just our own
fixed schedule. exp23 already implemented GGG/ER/BA/WS but HANGS: the core metric
`spectral_gap` uses `eigsh(which="SM")`, whose Lanczos iteration fails to converge
on ER-like graphs and spins forever. This script fixes that WITHOUT touching the
shared core (so all other experiments stay byte-for-byte reproducible):

  (1) monkeypatch chdgn.metrics.spectral_gap -> a DENSE eigvalsh Fiedler value.
      At N=200 the full normalized-Laplacian spectrum is ~1 ms and exact, so this
      is both faster and hang-free (exp26d already uses dense eigh for its PE).
  (2) a per-graph SIGALRM timeout as a belt-and-suspenders guard.

Methods compared on the same scenario(s): CHDGN (n_passes=5), GGG, ER, BA, WS.
Reported: per-constraint MAE, overall satisfaction with 95% CI, and the MMD suite
vs a WS reference (degree / clustering / spectral distribution similarity).

Usage
-----
    python poc/exp31_external_baseline.py --smoke
    python poc/exp31_external_baseline.py --ggg 10 --rand 30 \
        2>&1 | tee poc/results/exp31_log.txt
"""

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

import chdgn.metrics as M


# ── (1) hang-safe dense Fiedler value, installed over the core function ────────
def _dense_spectral_gap(G: nx.Graph) -> float:
    n = G.number_of_nodes()
    if n <= 2 or G.number_of_edges() == 0:
        return 0.0
    try:
        L = nx.normalized_laplacian_matrix(G, nodelist=range(n)).toarray().astype(float)
        vals = np.linalg.eigvalsh(L)              # full spectrum, exact, no Lanczos
        vals.sort()
        return float(max(0.0, vals[1]))
    except Exception:
        return 0.0


M.spectral_gap = _dense_spectral_gap
M.METRIC_FUNCTIONS["spectral_gap"] = _dense_spectral_gap  # compute_metrics reads this dict

# import AFTER patching so exp23's helpers resolve the patched metric
import exp23_baseline_comparison as base   # noqa: E402
from chdgn import CHDGN, ConstraintSpec    # noqa: E402
from chdgn.metrics import compute_metrics  # noqa: E402
from chdgn.eval.mmd import evaluate_mmd_suite  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp31")
logging.getLogger("chdgn").setLevel(logging.WARNING)

RESULTS_DIR = Path(__file__).parent / "results"

N, AVG_DEG = base.N, base.AVG_DEG
M_EDGES = base.M
TARGETS, TOL = base.TARGETS, base.TOLERANCES
KEYS = base.CONSTRAINT_KEYS
SHORT = base.SHORT


# ── (2) per-graph timeout guard ───────────────────────────────────────────────
class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def eval_graph_safe(G, timeout=30):
    """exp23.eval_graph with a hard wall-clock guard (returns None on timeout)."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(timeout)
    try:
        return base.eval_graph(G)
    except _Timeout:
        logger.warning("  metric eval timed out on one graph; skipping.")
        return None
    finally:
        signal.alarm(0)


def chdgn_rows(n_trials, stage_cfg):
    rows = []
    spec = ConstraintSpec(n_nodes=N, avg_degree=AVG_DEG, tolerances=TOL, **TARGETS)
    for t in range(n_trials):
        import random
        random.seed(t); np.random.seed(t)
        G = CHDGN(spec, n_passes=5, verbose=False, stage_configs=stage_cfg).generate()
        r = eval_graph_safe(G)
        if r is not None:
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ggg", type=int, default=10, help="GGG trials")
    ap.add_argument("--rand", type=int, default=30, help="ER/BA/WS trials")
    ap.add_argument("--chdgn", type=int, default=30, help="CHDGN trials")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.ggg, args.rand, args.chdgn = 2, 4, 3

    stage_cfg = {"stage2": {"max_iterations": 30_000}, "stage5": {"max_iterations": 3_000}}

    logger.info("=" * 72)
    logger.info("Experiment 31 (P2b): external baseline comparison (hang-safe)")
    logger.info(f"  N={N}, avg_deg={AVG_DEG}, targets={TARGETS}")
    logger.info(f"  CHDGN={args.chdgn}  GGG={args.ggg}  ER/BA/WS={args.rand} trials")
    logger.info("=" * 72)

    all_rows = {}

    logger.info("\n[CHDGN] n_passes=5 (fresh runs, capped stages) ...")
    t0 = time.time()
    all_rows["CHDGN"] = chdgn_rows(args.chdgn, stage_cfg)
    logger.info(f"  {len(all_rows['CHDGN'])} ok in {time.time()-t0:.0f}s")

    logger.info(f"\n[GGG] {args.ggg} trials ...")
    G_ref = nx.watts_strogatz_graph(N, int(AVG_DEG), 0.253, seed=0)
    ref_stats = M.ggg_subgraph_stats(G_ref)
    t_target = int(0.25 * ref_stats["s"] / 3)
    ggg_targets = {"m": M_EDGES, "s": ref_stats["s"], "t": t_target, "q": ref_stats["q"]}
    ggg_rows, ggg_graphs = [], []
    for trial in range(args.ggg):
        t0 = time.time()
        G = base.run_ggg(N, ggg_targets, seed=trial)
        r = eval_graph_safe(G)
        if r is not None:
            r["elapsed"] = round(time.time() - t0, 2); ggg_rows.append(r); ggg_graphs.append(G)
        logger.info(f"  GGG trial {trial}: {time.time()-t0:.1f}s  "
                    f"sat={'OK' if r and r['overall_sat'] else 'x'}")
    all_rows["GGG"] = ggg_rows

    rand_graphs = {}
    for name, gen in [
        ("ER", lambda s: nx.gnm_random_graph(N, M_EDGES, seed=s)),
        ("BA", lambda s: nx.barabasi_albert_graph(N, int(AVG_DEG / 2), seed=s)),
        ("WS", lambda s: nx.watts_strogatz_graph(N, int(AVG_DEG), 0.253, seed=s)),
    ]:
        logger.info(f"\n[{name}] {args.rand} trials ...")
        rows, graphs = [], []
        for trial in range(args.rand):
            G = gen(trial)
            if name == "ER":
                # regenerate with a VARYING seed (fixed seed → infinite loop if it
                # is also disconnected); cap attempts and take the largest component
                attempts = 0
                while not nx.is_connected(G) and attempts < 50:
                    attempts += 1
                    G = nx.gnm_random_graph(N, M_EDGES, seed=trial + 1000 * attempts)
                if not nx.is_connected(G):
                    comp = max(nx.connected_components(G), key=len)
                    G = G.subgraph(comp).copy()
            r = eval_graph_safe(G)
            if r is not None:
                rows.append(r); graphs.append(G)
        all_rows[name] = rows; rand_graphs[name] = graphs

    # ── save raw + summary ────────────────────────────────────────────────────
    csv_rows = []
    for method, rows in all_rows.items():
        for i, r in enumerate(rows):
            csv_rows.append({"method": method, "trial": i, **r})
    pd.DataFrame(csv_rows).to_csv(RESULTS_DIR / "exp31_external_raw.csv", index=False)

    order = ["CHDGN", "GGG", "ER", "BA", "WS"]
    summaries = [base.summarize(all_rows[m], m) for m in order if all_rows.get(m)]
    pd.DataFrame(summaries).to_csv(RESULTS_DIR / "exp31_external_summary.csv", index=False)
    base.print_comparison_table(summaries)

    # ── MMD vs WS reference ───────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("MMD vs WS reference (lower = more WS-like)")
    logger.info("=" * 60)
    ws_ref = [nx.watts_strogatz_graph(N, int(AVG_DEG), 0.253, seed=100 + i) for i in range(20)]
    mmd_rows = []
    for method, graphs in [("GGG", ggg_graphs), ("ER", rand_graphs.get("ER", [])[:10]),
                           ("BA", rand_graphs.get("BA", [])[:10]),
                           ("WS", rand_graphs.get("WS", [])[:10])]:
        if not graphs:
            continue
        signal.signal(signal.SIGALRM, _alarm); signal.alarm(120)
        try:
            mmd = evaluate_mmd_suite(graphs, ws_ref)
        except _Timeout:
            logger.warning(f"  {method}: MMD timed out; skipping."); continue
        except Exception as e:
            logger.warning(f"  {method}: MMD failed: {e}"); continue
        finally:
            signal.alarm(0)
        logger.info(f"  {method:<5}: degree={mmd.get('degree_mmd',float('nan')):.4f}  "
                    f"clustering={mmd.get('clustering_mmd',float('nan')):.4f}  "
                    f"spectral={mmd.get('spectral_mmd',float('nan')):.4f}")
        mmd_rows.append({"method": method, **mmd})
    if mmd_rows:
        pd.DataFrame(mmd_rows).to_csv(RESULTS_DIR / "exp31_mmd.csv", index=False)

    logger.info("\nDone.")


if __name__ == "__main__":
    main()
