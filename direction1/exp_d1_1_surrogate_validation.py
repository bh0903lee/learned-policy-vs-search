"""
exp-d1-1 (direction1): validate the differentiable descriptor surrogates.

For random graphs from several families, compare each SOFT surrogate (on the 0/1
adjacency) to the EXACT metric (src/chdgn/metrics.py). Two checks:
  (1) correlation: does surrogate track the exact metric across graphs?
  (2) gradient direction: does a gradient step on the soft adjacency, followed by
      discretization, move the EXACT metric in the intended direction?
A surrogate is "usable" for guidance if correlation is high AND gradient direction
agrees. Honest: some (e.g. APL via resistance, Q via Fiedler-bipartition) may only
correlate monotonically -- we report the numbers.

Usage
-----
    python direction1/exp_d1_1_surrogate_validation.py --smoke
    python direction1/exp_d1_1_surrogate_validation.py --n 60 --aggregate
"""
import argparse, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "poc"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np
import networkx as nx
import pandas as pd
import torch
from scipy import stats
import exp30_ablation as base
import d1_surrogates as S

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING)
log = logging.getLogger("d1-1")
RESULTS = Path(__file__).parent / "results"; RESULTS.mkdir(exist_ok=True)
KEYS = base.KEYS
N = 200


def gen(family, i, rng):
    s = int(rng.integers(1_000_000_000))
    if family == "WS":
        return nx.watts_strogatz_graph(N, 6, float(rng.uniform(0.02, 0.6)), seed=s)
    if family == "SBM":
        pin = float(rng.uniform(0.04, 0.09)); pout = float(rng.uniform(0.002, 0.02))
        return nx.stochastic_block_model([N // 2, N - N // 2], [[pin, pout], [pout, pin]], seed=s)
    if family == "ER":
        return nx.gnm_random_graph(N, N * 3, seed=s)
    if family == "BA":
        return nx.barabasi_albert_graph(N, 3, seed=s)


def largest_cc(G):
    if nx.is_connected(G):
        return G
    return nx.convert_node_labels_to_integers(G.subgraph(max(nx.connected_components(G), key=len)).copy())


def correlation_check(n_graphs, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for fam in ["WS", "SBM", "ER", "BA"]:
        for i in range(n_graphs):
            G = largest_cc(gen(fam, i, rng)); nn = G.number_of_nodes()
            exact = base.compute_metrics(G, KEYS)
            A = S.to_soft_adj(G, nn)
            with torch.no_grad():
                soft = {k: float(S.SURROGATES[k](A).item()) for k in KEYS}
            rows.append({"family": fam, **{f"exact_{k}": exact[k] for k in KEYS},
                         **{f"soft_{k}": soft[k] for k in KEYS}})
    df = pd.DataFrame(rows)
    corr = {}
    for k in KEYS:
        r_p = stats.pearsonr(df[f"exact_{k}"], df[f"soft_{k}"])[0]
        r_s = stats.spearmanr(df[f"exact_{k}"], df[f"soft_{k}"])[0]
        corr[k] = (round(r_p, 3), round(r_s, 3))
    return df, corr


def _discretize(A1, m, nn):
    """Keep the top-m off-diagonal entries as edges (density-preserving)."""
    A1 = 0.5 * (A1 + A1.T); A1 = A1.clamp(0, 1)
    iu = torch.triu_indices(nn, nn, 1, device=A1.device)
    vals = A1[iu[0], iu[1]]
    idx = torch.topk(vals, m).indices
    Ab = torch.zeros_like(A1)
    Ab[iu[0][idx], iu[1][idx]] = 1.0
    return Ab + Ab.T


def gradient_check(seed, steps=25, lr=0.15):
    """For each descriptor, iteratively ascend the soft surrogate on the soft
    adjacency (so the edge set actually changes), discretize, and check the EXACT
    metric moved up (sign of intended direction)."""
    rng = np.random.default_rng(seed)
    G = largest_cc(gen("WS", 0, rng)); nn = G.number_of_nodes()
    base_metrics = base.compute_metrics(G, KEYS)
    m = G.number_of_edges()
    out = {}
    for k in KEYS:
        A = S.to_soft_adj(G, nn).clone().requires_grad_(True)
        opt = torch.optim.Adam([A], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            loss = -S.SURROGATES[k](A)              # maximize surrogate
            loss.backward()
            opt.step()
            with torch.no_grad():
                A.data = (0.5 * (A.data + A.data.T)).clamp(0, 1).fill_diagonal_(0.0)
        with torch.no_grad():
            Ab = _discretize(A.detach(), m, nn)
        Gd = largest_cc(nx.from_numpy_array(Ab.cpu().numpy()))
        new_metrics = base.compute_metrics(Gd, KEYS)
        out[k] = round(new_metrics[k] - base_metrics[k], 4)   # >0 => moved as intended
    return base_metrics, out


def aggregate(df, corr, grad):
    log.info("\n" + "=" * 66)
    log.info("exp-d1-1 surrogate validation")
    log.info("=" * 66)
    log.info(f"  {'descriptor':<16}{'pearson':>9}{'spearman':>10}{'grad+ step Δexact':>20}")
    ok = 0
    for k in KEYS:
        p, sp = corr[k]
        d = grad[k]
        good = (abs(sp) >= 0.7) and (d > 0)
        ok += good
        log.info(f"  {k:<16}{p:>9.3f}{sp:>10.3f}{d:>+20.4f}   {'OK' if good else 'check'}")
    log.info(f"  usable (|spearman|>=0.7 AND grad+ raised exact): {ok}/5")
    pd.DataFrame([{"descriptor": k, "pearson": corr[k][0], "spearman": corr[k][1],
                   "grad_step_delta": grad[k]} for k in KEYS]).to_csv(
        RESULTS / "exp_d1_1_summary.csv", index=False)
    df.to_csv(RESULTS / "exp_d1_1_raw.csv", index=False)
    log.info("  saved exp_d1_1_{summary,raw}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="graphs per family for correlation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n = 3
    log.info(f"device={S.DEV}  graphs/family={a.n}")
    df, corr = correlation_check(a.n, a.seed)
    _, grad = gradient_check(a.seed)
    aggregate(df, corr, grad)


if __name__ == "__main__":
    main()
