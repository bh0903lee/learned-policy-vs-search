"""
Experiment 43 (260702_output §C.4/H): representative-graph data + figure.

Generates one CHDGN graph per curated scenario (A: base, C: high clustering /
positive r, D: low clustering / high lambda_2) and, for a shared target (scenario A),
one graph each from WS / ER / BA, so the figure can show what the targets look like
as real structure and why the baselines fail. Each graph is drawn with a Fiedler
(spectral) layout so community splits are visible, annotated with its measured
(C, <l>, Q, lambda_2, r). Saves edgelists + a multipanel figure into paper/figs/.

Reuses exp30_ablation. New file only.

Usage
-----
    python poc/exp43_example_graphs.py --smoke
    python poc/exp43_example_graphs.py > poc/results/exp43_log.txt 2>&1
"""
import argparse, logging, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import exp30_ablation as base

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp43")
logging.getLogger("chdgn").setLevel(logging.WARNING)
RESULTS_DIR = base.RESULTS_DIR
OUT = Path(__file__).parent.parent / "paper" / "figs"
KEYS = base.KEYS
SC = base.SCENARIOS


def fiedler_layout(G):
    n = G.number_of_nodes()
    L = nx.normalized_laplacian_matrix(G, nodelist=range(n)).toarray().astype(float)
    w, v = np.linalg.eigh(L)
    x, y = v[:, 1], v[:, 2]                    # 2nd, 3rd eigenvectors
    return {i: (x[i], y[i]) for i in range(n)}


def measured(G):
    m = base.compute_metrics(G, KEYS)
    return m


def label(m):
    return (f"C={m['clustering']:.2f}  " r"$\langle\ell\rangle$=" f"{m['avg_path_length']:.2f}\n"
            f"Q={m['modularity']:.2f}  " r"$\lambda_2$=" f"{m['spectral_gap']:.3f}  "
            f"r={m['assortativity']:+.2f}")


def gen_chdgn(scen, seed):
    random.seed(seed); np.random.seed(seed)
    spec = base.make_spec(SC[scen])
    return base.CHDGN(spec, n_passes=5, verbose=False, stage_configs=base.STAGE_CFG).generate()


def gen_baseline(kind, seed):
    if kind == "WS":
        return nx.watts_strogatz_graph(base.N_NODES, 6, 0.1, seed=seed)
    if kind == "ER":
        return nx.gnm_random_graph(base.N_NODES, base.N_NODES * 3, seed=seed)
    if kind == "BA":
        return nx.barabasi_albert_graph(base.N_NODES, 3, seed=seed)


def draw(ax, G, title, color_by_fiedler=True):
    n = G.number_of_nodes()
    pos = fiedler_layout(G)
    if color_by_fiedler:
        L = nx.normalized_laplacian_matrix(G, nodelist=range(n)).toarray().astype(float)
        _, v = np.linalg.eigh(L)
        colors = ["#1f77b4" if v[i, 1] >= 0 else "#ff7f0e" for i in range(n)]
    else:
        colors = "#1f77b4"
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.12, width=0.4)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=12, node_color=colors, linewidths=0)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, -0.10, label(measured(G)), transform=ax.transAxes, ha="center",
            va="top", fontsize=7.5)


def run(smoke=False):
    seed = 7
    panels = []
    for scen in (["A"] if smoke else ["A", "C", "D"]):
        G = gen_chdgn(scen, seed)
        panels.append((f"CHDGN, scenario {scen}", G))
        nx.write_edgelist(G, RESULTS_DIR / f"exp43_chdgn_{scen}.edgelist", data=False)
    if not smoke:
        for kind in ["WS", "ER", "BA"]:
            G = gen_baseline(kind, seed)
            panels.append((f"{kind} (target A)", G))
            nx.write_edgelist(G, RESULTS_DIR / f"exp43_{kind}.edgelist", data=False)
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(panels):]:
        ax.axis("off")
    for ax, (title, G) in zip(axes, panels):
        draw(ax, G, title)
    fig.suptitle("Representative graphs (Fiedler layout; color = Fiedler side). "
                 "CHDGN hits the targets; baselines miss.", fontsize=10)
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(OUT / "fig_graphs.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_graphs.png", dpi=180, bbox_inches="tight")
    logger.info(f"wrote fig_graphs.pdf/.png with {len(panels)} panels; edgelists in results/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(smoke=a.smoke)


if __name__ == "__main__":
    main()
