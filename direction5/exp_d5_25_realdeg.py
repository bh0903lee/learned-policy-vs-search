import argparse, glob, logging, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import d5_io

log = logging.getLogger("d5_25")
EXP = "exp_d5_25"
KEYS = base.KEYS
BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.4", "u0.3", "u0.2"]
EDGEDIR = ROOT / "real_networks" / "edgelists"
DEFAULT_LABELS = ["dolphins", "polbooks", "adjnoun", "as_19990829", "football",
                  "celegans_neural", "netscience", "jazz", "copenhagen_calls"]


def _load_real(label):
    G = nx.read_edgelist(EDGEDIR / f"{label}.edgelist")
    G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.convert_node_labels_to_integers(G)


def _worst(G, target):
    m = base.compute_metrics(G)
    return float(max(abs(m[k] - target[k]) / base.TOL[k] for k in KEYS))


def _shuffle(G, n_swaps, rng):
    G = G.copy(); n = G.number_of_nodes()
    for _ in range(n_swaps):
        cands = base.sample_candidates(G, 1)
        if cands:
            base.apply_swap(G, cands[0])
    return G


def _traj(method, G0, target, T, K, rng):
    G = G0.copy(); cur = _worst(G, target); rec = [cur]
    for _ in range(T):
        cands = base.sample_candidates(G, K)
        if not cands:
            break
        if method == "greedy":
            bestc, bestw = None, cur
            for (a, b, c, d) in cands:
                base.apply_swap(G, (a, b, c, d)); w = _worst(G, target); base.apply_swap(G, (a, d, c, b))
                if w < bestw:
                    bestw, bestc = w, (a, b, c, d)
            if bestc is None:
                base.apply_swap(G, cands[rng.randrange(len(cands))]); cur = _worst(G, target)
            else:
                base.apply_swap(G, bestc); cur = bestw
        else:
            base.apply_swap(G, cands[rng.randrange(len(cands))]); cur = _worst(G, target)
        rec.append(cur)
    return rec


def run_label(label, seed, n_eval, T, K, shuffle_frac, greedy_k, tag):
    Gstar = _load_real(label)
    target = base.compute_metrics(Gstar)
    N, M = Gstar.number_of_nodes(), Gstar.number_of_edges()
    n_shuffle = int(shuffle_frac * M)
    rows, t0 = [], time.time()
    for method, kk in (("random", K), ("greedy", greedy_k)):
        best_per_warm = []
        for w in range(n_eval):
            rng = random.Random(seed * 997 + w * 31)
            G0 = _shuffle(Gstar, n_shuffle, rng)
            rec = _traj(method, G0, target, T, kk, rng)
            best_per_warm.append(min(rec))
        for b in BANDS:
            u = float(b[1:])
            sat = 100.0 * np.mean([bw <= u for bw in best_per_warm])
            rows.append(dict(exp=EXP, tag=tag, label=label, seed=seed, N=N, M=M, method=method,
                             shuffle_frac=shuffle_frac, band=b, sat_rate=round(sat, 1),
                             mean_bestE=round(float(np.mean(best_per_warm)), 3)))
        log.info(f"[{label} s{seed}] {method:7s} u0.4={next(r['sat_rate'] for r in rows if r['method']==method and r['band']=='u0.4')} "
                 f"u0.2={next(r['sat_rate'] for r in rows if r['method']==method and r['band']=='u0.2')} "
                 f"meanE={round(float(np.mean(best_per_warm)),2)} ({time.time()-t0:.0f}s, N={N})")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_{label}_sf{int(round(shuffle_frac*10))}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p}")
    return df


def aggregate(tag="realdeg"):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_*_seed*.csv")))
    if not files:
        print(f"[aggregate] no files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    gcols = ["label", "method", "shuffle_frac", "band"] if "shuffle_frac" in raw.columns else ["label", "method", "band"]
    summ = raw.groupby(gcols)["sat_rate"].mean().reset_index()
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    if "shuffle_frac" in raw.columns:
        gr = summ[summ.method == "greedy"]
        for b in ("u0.4", "u0.2"):
            piv = gr[gr.band == b].pivot(index="label", columns="shuffle_frac", values="sat_rate")
            print(f"\n=== GREEDY sat% at {b} by shuffle distance (own-degree warm-start) ===")
            print(piv.round(1).to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", type=str, default="all")
    ap.add_argument("--n-eval", type=int, default=8)
    ap.add_argument("--T", type=int, default=200)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--greedy-k", type=int, default=16)
    ap.add_argument("--shuffle-frac", type=float, default=2.0)
    ap.add_argument("--tag", type=str, default="realdeg")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: label=dolphins, n_eval=2, T=40, shuffle_frac=1.0")
        df = run_label("dolphins", 0, n_eval=2, T=40, K=6, shuffle_frac=1.0, greedy_k=8, tag="smoke")
        assert set(df["method"]) == {"random", "greedy"} and set(df["band"]) == set(BANDS), "smoke shape wrong"
        log.info("SMOKE OK"); return
    labels = DEFAULT_LABELS if a.label == "all" else [a.label]
    for lb in labels:
        run_label(lb, a.seed, a.n_eval, a.T, a.K, a.shuffle_frac, a.greedy_k, a.tag)


if __name__ == "__main__":
    main()
