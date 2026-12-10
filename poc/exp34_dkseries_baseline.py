"""
Experiment 34 (autonomous): dk-series (2K / 2.5K) classical baseline.

260618_plan.md P-A. The dk-series (Mahadevan 2006; Orsini et al. 2015) is the
standard classical multi-property network generator: 2K fixes the joint degree
distribution (degree distribution + assortativity r), 2.5K additionally targets
clustering C. Crucially it does NOT target the *global* descriptors we control
(APL, modularity Q, spectral gap lambda_2). This baseline quantifies that gap:
dk-series can hit {r} (2K) and {r,C} (2.5K) but should miss the joint 5-constraint
satisfaction, because Q / lambda_2 / APL are left uncontrolled.

Construction (pure networkx, degree-preserving):
  * degree sequence: Poisson(<k>=6)-like with variance (so assortativity is
    well-defined), made graphical -> Havel-Hakimi simple graph;
  * 2K  : greedy degree-preserving double-edge swaps driving r -> r* only;
  * 2.5K: greedy swaps driving the (r, C) residual -> 0 (r and C only).
Then score ALL FIVE descriptors with the exp30 metrics (same TOL), reporting
all-five satisfaction and per-constraint MAE like exp31. Multi-seed, mean +- CI.

Reuses exp30_ablation (SCENARIOS, TOL, KEYS, make_spec, compute_metrics); no
existing file is modified.

Usage
-----
    python poc/exp34_dkseries_baseline.py --smoke
    python poc/exp34_dkseries_baseline.py --seeds 0 1 2 3 4 --aggregate \
        > poc/results/exp34_log.txt 2>&1
"""

import argparse
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

import exp30_ablation as base

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp34")
logging.getLogger("chdgn").setLevel(logging.WARNING)

RESULTS_DIR = base.RESULTS_DIR
SCEN_KEYS = list(base.SCENARIOS.keys())
N = base.N_NODES
AVG_DEG = int(round(base.AVG_DEG))
KEYS = base.KEYS
TOL = base.TOL


def graphical_degseq(n, avg, seed):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        deg = rng.poisson(avg, size=n).astype(int)
        deg = np.clip(deg, 1, n - 1)
        if deg.sum() % 2 == 1:
            i = rng.integers(n); deg[i] = min(deg[i] + 1, n - 1)
        if nx.is_graphical(deg.tolist()):
            return deg.tolist()
    # fallback: near-regular
    deg = [avg] * n
    return deg


def start_graph(seed):
    deg = graphical_degseq(N, AVG_DEG, seed)
    G = nx.havel_hakimi_graph(deg)
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def controlled_residual(G, target, props):
    m = base.compute_metrics(G, props)
    return np.array([(m[k] - target[k]) / TOL[k] for k in props], float)


def dk_generate(target, seed, level, n_swaps):
    """level: '2K' targets {r}; '2.5K' targets {r, clustering}."""
    props = ["assortativity"] if level == "2K" else ["assortativity", "clustering"]
    random.seed(seed); np.random.seed(seed)
    G = start_graph(seed)
    cur = float(np.mean(np.abs(controlled_residual(G, target, props))))
    edges = list(G.edges())
    for _ in range(n_swaps):
        if len(edges) < 2:
            break
        (a, b), (c, d) = random.choice(edges), random.choice(edges)
        if len({a, b, c, d}) < 4 or G.has_edge(a, d) or G.has_edge(c, b):
            continue
        G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
        new = float(np.mean(np.abs(controlled_residual(G, target, props))))
        if new <= cur:                       # greedy accept
            cur = new; edges = list(G.edges())
        else:                                # revert
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    return G


def score(G, target):
    m = base.compute_metrics(G, KEYS)
    res = {k: (m[k] - target[k]) / TOL[k] for k in KEYS}
    sat = {k: int(abs(res[k]) <= 1.0) for k in KEYS}
    mae = {k: abs(m[k] - target[k]) for k in KEYS}
    return int(all(sat.values())), sat, mae, m


def run_seed(seed, n_trials, n_swaps):
    rows = []
    for level in ("2K", "2.5K"):
        for sk in SCEN_KEYS:
            target = base.SCENARIOS[sk]
            sats, maes = [], {k: [] for k in KEYS}
            for t in range(n_trials):
                G = dk_generate(target, seed * 1000 + t, level, n_swaps)
                ok, _, mae, _ = score(G, target)
                sats.append(ok)
                for k in KEYS:
                    maes[k].append(mae[k])
            rows.append({"seed": seed, "level": level, "scenario": sk,
                         "all5_sat": round(100 * np.mean(sats), 1),
                         **{f"mae_{k}": round(np.mean(maes[k]), 3) for k in KEYS}})
            logger.info(f"[seed {seed}] {level} {sk}: all5={100*np.mean(sats):.0f}%")
    out = RESULTS_DIR / f"exp34_raw_seed{seed}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.info(f"[seed {seed}] done -> {out.name}")


def _ci95(v):
    a = np.asarray(v, float); n = len(a)
    if n < 2:
        return float(a.mean()) if n else float("nan"), 0.0
    return float(a.mean()), float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n))


def aggregate():
    import glob
    files = sorted(glob.glob(str(RESULTS_DIR / "exp34_raw_seed*.csv")))
    if not files:
        logger.error("no exp34_raw_seed*.csv"); return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw.drop_duplicates(subset=["seed", "level", "scenario"], keep="last")
    raw.to_csv(RESULTS_DIR / "exp34_dkseries_raw.csv", index=False)
    summ = []
    for level in ("2K", "2.5K"):
        sub = raw[raw["level"] == level]
        # per-seed overall = mean over scenarios, then CI across seeds
        per_seed = sub.groupby("seed")["all5_sat"].mean()
        m, h = _ci95(per_seed.values)
        row = {"level": level, "all5_sat_mean": round(m, 1), "all5_sat_ci95": round(h, 1)}
        for k in KEYS:
            row[f"mae_{k}"] = round(sub[f"mae_{k}"].mean(), 3)
        summ.append(row)
    sdf = pd.DataFrame(summ)
    sdf.to_csv(RESULTS_DIR / "exp34_dkseries_summary.csv", index=False)
    logger.info("\n" + "=" * 70)
    logger.info("FINAL — dk-series baseline (all-5 satisfaction, mean +- 95% CI)")
    logger.info("=" * 70)
    for r in summ:
        logger.info(f"  {r['level']:<6} all5={r['all5_sat_mean']:.1f}±{r['all5_sat_ci95']:.1f}%"
                    f"   MAE[Q]={r['mae_modularity']}  MAE[lam2]={r['mae_spectral_gap']}"
                    f"  MAE[APL]={r['mae_avg_path_length']}  MAE[C]={r['mae_clustering']}"
                    f"  MAE[r]={r['mae_assortativity']}")
    logger.info("  (dk-series controls r [2K] and +C [2.5K] only; Q/lambda2/APL uncontrolled)")
    logger.info("  raw: exp34_dkseries_raw.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--swaps", type=int, default=4000)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.seeds = [0]; args.trials = 2; args.swaps = 800; args.aggregate = False
    for s in args.seeds:
        run_seed(s, args.trials, args.swaps)
    if args.aggregate:
        aggregate()
    if not args.seeds and not args.aggregate:
        ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
