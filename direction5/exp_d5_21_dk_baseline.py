"""
exp_d5_21 — dK-series null-model baseline (external SOTA point; skeleton v2 §8-#8, dashboard §5.6-#7).

Question: does a pure null model (no search, no learning) satisfy our 5-metric band targets?
For each target graph we (i) read its 5-metric target vector, (ii) regenerate a null model that fixes
degree information up to order d, and (iii) measure the worst-scaled residual → per-band satisfaction.

  dK-1 (config)  : nx.configuration_model — fixes the degree distribution only (= our warm-start's null).
  dK-2 (joint)   : nx.joint_degree_graph  — additionally fixes the degree-degree correlation (assortativity r).

Expected story: dK-2 pins r (and roughly C), but ⟨ℓ⟩/Q/λ₂ stay free → low satisfaction at tight bands,
i.e. a classical generator is not enough — the experimental point behind the dk-series positioning
(260713_외부SOTA.md §4). Cheap: one generate + one metric eval per graph (no per-candidate residuals).

Reuses base (make_spec/SwapEnv.residuals/compute_metrics) and UNI.BANDS; targets via e37/d5_targets.

Run   : PY exp_d5_21_dk_baseline.py --seed 0 --source ws
Smoke : PY exp_d5_21_dk_baseline.py --smoke
Agg   : PY exp_d5_21_dk_baseline.py --aggregate --tag dk
"""
import argparse, glob, logging, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d5_io
import exp_d5_13_unified_benchmark as UNI

log = logging.getLogger("d5_21")
EXP = "exp_d5_21"
METHODS = ["dk1_config", "dk2_joint"]


def _simple_lcc(G):
    G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
    if G.number_of_nodes() == 0 or not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy() if G.number_of_nodes() else G
    return G


def _build_nkk(G):
    """joint-degree matrix nkk[k][l] = #edges between degree-k and degree-l nodes (nx.joint_degree_graph format)."""
    deg = dict(G.degree())
    nkk = {}
    for u, v in G.edges():
        ku, kv = deg[u], deg[v]
        for a, b in ((ku, kv), (kv, ku)):
            nkk.setdefault(a, {}).setdefault(b, 0)
            nkk[a][b] += 1
    return nkk


def _gen_dk1(G, seed):
    seq = [d for _, d in G.degree()]
    H = nx.configuration_model(seq, seed=seed)
    return _simple_lcc(H)


def _gen_dk2(G, seed):
    nkk = _build_nkk(G)
    if not nx.is_valid_joint_degree(nkk):
        return None
    H = nx.joint_degree_graph(nkk, seed=seed)
    return _simple_lcc(H)


def _worst_resid(target, G):
    """worst-scaled residual of G vs target vector (same convention as the benchmark: SwapEnv.residuals)."""
    spec = base.make_spec({k: float(target[k]) for k in base.KEYS})
    env = base.SwapEnv(spec)
    res = env.residuals(G)
    return float(np.max(np.abs(res)))


def run(seed, source, n_targets, n_trials, N, kbar, tag):
    base.N_NODES = N
    base.AVG_DEG = float(kbar)
    if source == "ws":
        tgraphs = [nx.watts_strogatz_graph(N, kbar, p, seed=seed * 991 + i)
                   for i, p in enumerate(np.random.default_rng(seed).uniform(0.03, 0.3, n_targets))]
    else:
        import exp_d5_14_target_sampling as G14
        gens = {"soft_rgg": G14.g_soft_rgg, "sbm": G14.g_sbm, "holme_kim": G14.g_holme_kim}
        gfn = gens[source]
        tgraphs = [_simple_lcc(gfn(np.random.default_rng(seed * 991 + i))) for i in range(n_targets)]
    rows, t0 = [], time.time()
    for ti, Gt in enumerate(tgraphs):
        Gt = _simple_lcc(Gt)
        target = base.compute_metrics(Gt)   # dict incl. the 5 KEYS
        for method, gen in (("dk1_config", _gen_dk1), ("dk2_joint", _gen_dk2)):
            worsts = []
            for tr in range(n_trials):
                H = gen(Gt, seed * 131 + ti * 17 + tr)
                if H is None or H.number_of_nodes() < 3:
                    continue
                worsts.append(_worst_resid(target, H))
            if not worsts:
                continue
            for b in UNI.BANDS:
                u = float(b[1:])
                sat = 100.0 * np.mean([w <= u for w in worsts])
                rows.append(dict(exp=EXP, tag=tag, seed=seed, source=source, N=N, kbar=kbar,
                                 target_i=ti, method=method, band=b, sat_rate=round(sat, 1),
                                 mean_worst=round(float(np.mean(worsts)), 3)))
        if (ti + 1) % 5 == 0:
            log.info(f"[{source} s{seed}] {ti+1}/{len(tgraphs)} targets ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_{source}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag="dk"):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_*_seed*.csv")))
    if not files:
        print(f"[aggregate] no files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    summ = (raw.groupby(["source", "method", "band"])["sat_rate"].agg(["mean", "std", "count"])
            .reset_index().rename(columns={"mean": "sat_rate"}))
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    print(f"[aggregate] sources={raw['source'].nunique()} targets/seed*n={raw['target_i'].nunique()}")
    for b in ("u1.0", "u0.4"):
        piv = summ[summ.band == b].pivot(index="source", columns="method", values="sat_rate")
        print(f"\n=== dK band-satisfaction % at {b} (source × method) ===")
        print(piv.round(1).to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", type=str, default="ws", choices=["ws", "soft_rgg", "sbm", "holme_kim"])
    ap.add_argument("--n-targets", type=int, default=20)
    ap.add_argument("--n-trials", type=int, default=3)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--kbar", type=int, default=6)
    ap.add_argument("--tag", type=str, default="dk")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: source=ws, n_targets=3, n_trials=2, N=60, kbar=6")
        df = run(0, "ws", n_targets=3, n_trials=2, N=60, kbar=6, tag="smoke")
        assert set(df["method"]) <= set(METHODS) and set(df["band"]) == set(UNI.BANDS), "smoke shape wrong"
        log.info("SMOKE OK"); aggregate("smoke"); return
    run(a.seed, a.source, a.n_targets, a.n_trials, a.N, a.kbar, a.tag)


if __name__ == "__main__":
    main()
