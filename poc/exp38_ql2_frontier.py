"""
Experiment 38 (260702_output §F/H): empirical (Q, lambda_2) attainable frontier vs
the Cheeger bound lambda_2 <= 1 - 2 Q(S).

Goal: replace the 5-point fig_cheeger with a dense scatter of hundreds of graphs in
the (Q(S), lambda_2) plane, overlaid with the balanced-bisection Cheeger ceiling
1 - 2 Q(S). Each graph contributes one point Q(S) = balanced-bisection modularity of
its Fiedler split, and lambda_2 = second eigenvalue of the normalized Laplacian; all
points must lie below the ceiling. We also mark whether a point comes from a
generator family (WS/SBM/ER/BA) or from a CHDGN output, and flag the high-Q/high-l2
"forbidden corner" targets that CHDGN fails.

Pure measurement (no training); cheap. Writes exp38_frontier.csv.

Reuses exp30_ablation (compute_metrics, balanced-bisection helpers replicated).

Usage
-----
    python poc/exp38_ql2_frontier.py --smoke
    python poc/exp38_ql2_frontier.py --n-per 120 > poc/results/exp38_log.txt 2>&1
"""
import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import networkx as nx
import numpy as np
import pandas as pd
import exp30_ablation as base

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp38")
logging.getLogger("chdgn").setLevel(logging.WARNING)
RESULTS_DIR = base.RESULTS_DIR
N, KBAR = 200, 6


def dense_lambda2(G):
    """Second-smallest eigenvalue of the normalized Laplacian, DENSE (accurate).
    exp31 documented that the iterative eigsh(which='SM') solver in metrics.py is
    unreliable on some graphs; a Cheeger-verification experiment must be exact."""
    G = nx.convert_node_labels_to_integers(G)
    if G.number_of_nodes() <= 2 or G.number_of_edges() == 0:
        return 0.0
    L = nx.normalized_laplacian_matrix(G).toarray().astype(np.float64)
    w = np.sort(np.linalg.eigvalsh(L))
    return float(max(0.0, w[1]))


def fiedler_split(G, n):
    """Return the sign-based Fiedler bipartition S (boolean array)."""
    pe = base.laplacian_pe(G, n, 1)           # first non-trivial eigenvector
    if pe.shape[1] == 0:
        return np.ones(n, dtype=bool)
    return pe[:, 0] >= 0


def balanced_bisection_Q_and_l2(G):
    """lambda_2 and the Newman modularity Q(S) of the Fiedler balanced bipartition."""
    n = G.number_of_nodes()
    G = nx.convert_node_labels_to_integers(G)
    m = G.number_of_edges()
    if m == 0 or not nx.is_connected(G):
        return None
    l2 = dense_lambda2(G)                     # exact (not the iterative solver)
    S = fiedler_split(G, n)
    idx = np.arange(n)
    Sset = set(idx[S].tolist())
    # cut(S), vol(S)
    cut = sum(1 for u, v in G.edges() if (u in Sset) ^ (v in Sset))
    volS = sum(dict(G.degree(Sset)).values())
    x = volS / (2 * m)
    # Newman Q for 2-block partition {S, T}
    eS = sum(1 for u, v in G.edges() if u in Sset and v in Sset)
    eT = sum(1 for u, v in G.edges() if u not in Sset and v not in Sset)
    volT = 2 * m - volS
    Q = (eS / m - (volS / (2 * m)) ** 2) + (eT / m - (volT / (2 * m)) ** 2)
    ceiling_balanced = 1 - 2 * Q            # exact only when x=1/2
    ceiling_general = (2 * x * (1 - x) - Q) / max(min(x, 1 - x), 1e-9)
    return dict(l2=l2, Q=Q, x=x, cut=cut, volS=volS,
                ceiling_balanced=ceiling_balanced, ceiling_general=ceiling_general,
                holds_general=bool(l2 <= ceiling_general + 1e-6))


def gen_graph(family, i, rng):
    s = int(rng.integers(1_000_000_000))
    if family == "WS":
        return nx.watts_strogatz_graph(N, KBAR, float(rng.uniform(0.02, 0.6)), seed=s)
    if family == "SBM":
        pin = float(rng.uniform(0.03, 0.07)); pout = float(rng.uniform(0.001, 0.02))
        return nx.stochastic_block_model([N // 2, N - N // 2],
                                         [[pin, pout], [pout, pin]], seed=s)
    if family == "SBM4":                    # 4 communities -> higher Q
        k = 4; sizes = [N // k] * k; sizes[-1] += N - sum(sizes)
        pin = float(rng.uniform(0.05, 0.12)); pout = float(rng.uniform(0.001, 0.01))
        P = [[pin if a == b else pout for b in range(k)] for a in range(k)]
        return nx.stochastic_block_model(sizes, P, seed=s)
    if family == "ER":
        return nx.gnm_random_graph(N, N * KBAR // 2, seed=s)
    if family == "BA":
        return nx.barabasi_albert_graph(N, 3, seed=s)
    raise ValueError(family)


def run(n_per, seed):
    rng = np.random.default_rng(seed)
    families = ["WS", "SBM", "SBM4", "ER", "BA"]
    rows = []
    t0 = time.time()
    for fam in families:
        got = 0
        for i in range(n_per * 3):
            if got >= n_per:
                break
            G = gen_graph(fam, i, rng)
            if not nx.is_connected(G):
                comps = max(nx.connected_components(G), key=len)
                if len(comps) < N * 0.9:
                    continue
                G = nx.convert_node_labels_to_integers(G.subgraph(comps).copy())
            r = balanced_bisection_Q_and_l2(G)
            if r is None:
                continue
            rows.append({"family": fam, **{k: round(v, 4) if isinstance(v, float) else v
                                           for k, v in r.items()}})
            got += 1
        logger.info(f"  {fam}: {got} points ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp38_frontier.csv", index=False)
    # summary
    viol = (~df["holds_general"]).sum()
    logger.info("\n" + "=" * 60)
    logger.info(f"exp38: {len(df)} points; general-cut bound violations={viol} "
                f"(expected 0)")
    logger.info(f"  lambda_2 range [{df['l2'].min():.3f},{df['l2'].max():.3f}]  "
                f"Q(S) range [{df['Q'].min():.3f},{df['Q'].max():.3f}]")
    logger.info(f"  saved exp38_frontier.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_per = 4
    run(a.n_per, a.seed)


if __name__ == "__main__":
    main()
