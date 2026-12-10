"""
Experiment 36 (autonomous): generality to targets drawn from diverse graph
families (260618_plan.md Phase 3).

The five hand-picked scenarios could be cherry-picked. Here we draw target
descriptor vectors (C, APL, Q, lambda_2, r) by *measuring* graphs sampled from
several generative families (Watts-Strogatz at various rewire p, 2-community SBM
at various inter-block density, Barabasi-Albert), all at N=200, <k>~6. Each such
target is realizable by construction, so it probes whether our method can re-hit
arbitrary realizable descriptor vectors --- not just the curated scenarios.

For each target we run, under matched budgets:
  * FIXED : deterministic CHDGN n_passes=5 (exp30.eval_fixed);
  * RAND  : warm start + random degree-preserving swaps + early stop
            (exp30.eval_variant with Ablation(learned=False, frac_bridge=0)),
            i.e. exp35's best (94.9%) learning-free method.
and report all-five satisfaction by family and overall, multi-seed.

Reuses exp30_ablation; no existing file is modified.

Usage
-----
    python poc/exp36_realtarget_generality.py --smoke
    python poc/exp36_realtarget_generality.py --seeds 0 1 2 --aggregate \
        > poc/results/exp36_log.txt 2>&1
"""

import argparse
import glob
import logging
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
logger = logging.getLogger("exp36")
logging.getLogger("chdgn").setLevel(logging.WARNING)

RESULTS_DIR = base.RESULTS_DIR
N = base.N_NODES
KEYS = base.KEYS
TOL = base.TOL


def sample_reference(family, idx, seed):
    """Return a reference graph at N=200, <k>~6 from the given family."""
    rng = seed * 97 + idx
    if family == "WS":
        p = [0.05, 0.1, 0.2, 0.35][idx % 4]
        return nx.watts_strogatz_graph(N, 6, p, seed=rng)
    if family == "SBM":
        # 2 communities, vary inter-block edge prob; keep <k>~6
        pin = [0.055, 0.05, 0.045, 0.04][idx % 4]
        pout = [0.003, 0.006, 0.009, 0.012][idx % 4]
        sizes = [N // 2, N - N // 2]
        return nx.stochastic_block_model(sizes, [[pin, pout], [pout, pin]], seed=rng)
    if family == "BA":
        return nx.barabasi_albert_graph(N, 3, seed=rng)
    raise ValueError(family)


def target_from(G):
    m = base.compute_metrics(G, KEYS)
    return {"clustering": m["clustering"], "avg_path_length": m["avg_path_length"],
            "modularity": m["modularity"], "spectral_gap": m["spectral_gap"],
            "assortativity": m["assortativity"]}


def run_seed(seed, families, n_per_family, n_trials):
    rand = base.Ablation("rand_nobridge", learned=False, frac_bridge=0.0)
    rows = []
    for fam in families:
        for i in range(n_per_family):
            Gref = sample_reference(fam, i, seed)
            if not nx.is_connected(Gref):
                Gref = Gref.subgraph(max(nx.connected_components(Gref), key=len)).copy()
                Gref = nx.convert_node_labels_to_integers(Gref)
            tgt = target_from(Gref)
            spec = base.make_spec(tgt)
            eval_seed0 = 700_000 + seed * 1000 + i * 13
            df_fix = base.eval_fixed(spec, n_trials, seed0=eval_seed0)
            df_rnd = base.eval_variant(rand, None, spec, n_trials, seed0=eval_seed0)
            rows.append({"seed": seed, "family": fam, "idx": i,
                         **{f"t_{k}": round(tgt[k], 3) for k in KEYS},
                         "fixed_sat": round(df_fix["overall_sat"].mean() * 100, 1),
                         "rand_sat": round(df_rnd["overall_sat"].mean() * 100, 1)})
            logger.info(f"[seed {seed}] {fam}#{i} fixed={rows[-1]['fixed_sat']:.0f}% "
                        f"rand={rows[-1]['rand_sat']:.0f}%  "
                        f"(C{tgt['clustering']:.2f} APL{tgt['avg_path_length']:.2f} "
                        f"Q{tgt['modularity']:.2f} l2{tgt['spectral_gap']:.3f} r{tgt['assortativity']:.2f})")
    out = RESULTS_DIR / f"exp36_raw_seed{seed}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.info(f"[seed {seed}] done -> {out.name}")


def _ci95(v):
    a = np.asarray(v, float); n = len(a)
    if n < 2:
        return (float(a.mean()) if n else float("nan")), 0.0
    return float(a.mean()), float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n))


def aggregate():
    files = sorted(glob.glob(str(RESULTS_DIR / "exp36_raw_seed*.csv")))
    if not files:
        logger.error("no exp36_raw_seed*.csv"); return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw.drop_duplicates(subset=["seed", "family", "idx"], keep="last")
    raw.to_csv(RESULTS_DIR / "exp36_realtarget_raw.csv", index=False)
    summ = []
    for fam in sorted(raw["family"].unique()) + ["OVERALL"]:
        sub = raw if fam == "OVERALL" else raw[raw["family"] == fam]
        fm, fh = _ci95(sub["fixed_sat"].values)
        rm, rh = _ci95(sub["rand_sat"].values)
        summ.append({"family": fam, "n": len(sub),
                     "fixed_sat": round(fm, 1), "fixed_ci95": round(fh, 1),
                     "rand_sat": round(rm, 1), "rand_ci95": round(rh, 1)})
    pd.DataFrame(summ).to_csv(RESULTS_DIR / "exp36_realtarget_summary.csv", index=False)
    logger.info("\n" + "=" * 64)
    logger.info("FINAL — generality to measured targets (all-5 sat, mean ± 95% CI)")
    logger.info("=" * 64)
    logger.info(f"  {'family':<9}{'n':>4}{'fixed':>16}{'rand+earlystop':>18}")
    for r in summ:
        logger.info(f"  {r['family']:<9}{r['n']:>4}"
                    f"{r['fixed_sat']:>9.1f}±{r['fixed_ci95']:<4.1f}"
                    f"{r['rand_sat']:>11.1f}±{r['rand_ci95']:<4.1f}")
    logger.info("  raw: exp36_realtarget_raw.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--families", type=str, nargs="+", default=["WS", "SBM", "BA"])
    ap.add_argument("--per-family", type=int, default=4)
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.seeds = [0]; args.families = ["WS", "BA"]; args.per_family = 1; args.trials = 3
        args.aggregate = False
    for s in args.seeds:
        run_seed(s, args.families, args.per_family, args.trials)
    if args.aggregate:
        aggregate()
    if not args.seeds and not args.aggregate:
        ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
