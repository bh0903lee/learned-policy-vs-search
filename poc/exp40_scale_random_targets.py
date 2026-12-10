"""
Experiment 40 (260702_output §G/H): five-constraint satisfaction across scales
N in {100,200,500} x <k> in {4,6,8}, with random targets RE-SOLVED per scale.

Motivation: the main study fixes N=200, <k>=6. Absolute targets do not transfer
across scales (path length grows with N; feasible ranges shift with <k>). So for
each (N,<k>) cell we sample random FEASIBLE targets AT THAT SCALE (descriptors read
off WS graphs at that N,<k>) -- exactly the exp37 methodology, but per scale -- and
measure five-constraint satisfaction of:
  * fixed : deterministic CHDGN n_passes=5
  * rand  : warm start + random swaps + early stop (exp35's best learning-free method)
The learned policy is omitted here because it would require per-scale retraining;
the ablations (exp33/35/39) show the learned scorer adds no resolved value, so the
deterministic + random-polish pair is the honest object to scale-test.

Each (N,<k>) cell is one process writing exp40_raw_N{N}_k{k}.csv incrementally
(resume-safe). --aggregate builds the scale grid summary.

Reuses exp30_ablation (make_spec, eval_fixed, eval_variant, compute_metrics).

Usage
-----
    python poc/exp40_scale_random_targets.py --smoke
    python poc/exp40_scale_random_targets.py --N 200 --k 6 --targets 40
    python poc/exp40_scale_random_targets.py --aggregate
"""
import argparse, glob, logging, random, sys, time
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
logger = logging.getLogger("exp40")
logging.getLogger("chdgn").setLevel(logging.WARNING)
RESULTS_DIR = base.RESULTS_DIR
KEYS = base.KEYS
GRID_N = [100, 200, 500]
GRID_K = [4, 6, 8]


def target_from(G):
    m = base.compute_metrics(G, KEYS)
    return {k2: m[k2] for k2 in KEYS}


def sample_targets_scale(n_targets, N, kbar, seed):
    rng = np.random.default_rng(seed + N * 100 + kbar)
    out = []
    while len(out) < n_targets:
        p = float(rng.uniform(0.03, 0.5))
        G = nx.watts_strogatz_graph(N, kbar, p, seed=int(rng.integers(1_000_000_000)))
        if not nx.is_connected(G):
            G = nx.convert_node_labels_to_integers(
                G.subgraph(max(nx.connected_components(G), key=len)).copy())
        out.append(target_from(G))
    return out


def make_spec_scale(tgt, N, kbar):
    return base.ConstraintSpec(n_nodes=N, avg_degree=float(kbar),
                               tolerances=base.TOL, **tgt)


def run_cell(N, kbar, n_targets, n_trials, seed=0):
    out = RESULTS_DIR / f"exp40_raw_N{N}_k{kbar}.csv"
    rows, done = [], set()
    if out.exists():
        prev = pd.read_csv(out); rows = prev.to_dict("records")
        done = set(prev["target"].tolist())
        logger.info(f"[N{N} k{kbar}] resume {len(done)}/{n_targets}")
    rand = base.Ablation("rand_nobridge", learned=False, frac_bridge=0.0)
    targets = sample_targets_scale(n_targets, N, kbar, seed)
    eval_seed0 = 1_000_000 + N * 100 + kbar * 10
    for ti, tgt in enumerate(targets):
        if ti in done:
            continue
        spec = make_spec_scale(tgt, N, kbar)
        t0 = time.time()
        df_fix = base.eval_fixed(spec, n_trials, seed0=eval_seed0 + ti)
        df_rnd = base.eval_variant(rand, None, spec, n_trials, seed0=eval_seed0 + ti)
        rows.append({"N": N, "k": kbar, "target": ti,
                     **{f"t_{k2}": round(tgt[k2], 3) for k2 in KEYS},
                     "fixed_sat": round(df_fix["overall_sat"].mean() * 100, 1),
                     "rand_sat": round(df_rnd["overall_sat"].mean() * 100, 1),
                     "sec": round(time.time() - t0, 1)})
        if (ti + 1) % 5 == 0 or ti == len(targets) - 1:
            pd.DataFrame(rows).to_csv(out, index=False)
            sd = pd.DataFrame(rows)
            logger.info(f"[N{N} k{kbar}] {ti+1}/{n_targets} "
                        f"fixed={sd['fixed_sat'].mean():.1f} rand={sd['rand_sat'].mean():.1f}")
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.info(f"[N{N} k{kbar}] DONE -> {out.name}")


def _ci95(v):
    a = np.asarray(v, float); n = len(a)
    if n < 2: return (float(a.mean()) if n else float("nan")), 0.0
    return float(a.mean()), float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n))


def aggregate():
    files = sorted(glob.glob(str(RESULTS_DIR / "exp40_raw_N*_k*.csv")))
    if not files:
        logger.error("no exp40_raw_*.csv"); return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(RESULTS_DIR / "exp40_scale_raw.csv", index=False)
    summ = []
    for (N, k), g in raw.groupby(["N", "k"]):
        fm, fh = _ci95(g["fixed_sat"].values); rm, rh = _ci95(g["rand_sat"].values)
        summ.append({"N": N, "k": k, "n": len(g),
                     "fixed_sat": round(fm, 1), "fixed_ci95": round(fh, 1),
                     "rand_sat": round(rm, 1), "rand_ci95": round(rh, 1),
                     "sec_med": round(g["sec"].median(), 1)})
    sdf = pd.DataFrame(summ).sort_values(["N", "k"])
    sdf.to_csv(RESULTS_DIR / "exp40_scale_summary.csv", index=False)
    logger.info("\n" + "=" * 66)
    logger.info("FINAL exp40 -- scale grid (five-constraint satisfaction, mean+/-CI)")
    logger.info("=" * 66)
    logger.info(f"  {'N':>4}{'<k>':>5}{'n':>5}{'fixed':>14}{'rand+early':>16}{'sec':>7}")
    for _, r in sdf.iterrows():
        logger.info(f"  {int(r['N']):>4}{int(r['k']):>5}{int(r['n']):>5}"
                    f"{r['fixed_sat']:>8.1f}+/-{r['fixed_ci95']:<4.1f}"
                    f"{r['rand_sat']:>9.1f}+/-{r['rand_ci95']:<4.1f}{r['sec_med']:>7.1f}")
    logger.info("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--targets", type=int, default=34)      # ~34*9 ~= 300 total
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        run_cell(100, 6, 3, 1); aggregate(); return
    if a.N is not None and a.k is not None:
        run_cell(a.N, a.k, a.targets, a.trials)
    if a.aggregate:
        aggregate()
    if a.N is None and not a.aggregate:
        ap.error("pass --N and --k, or --aggregate, or --smoke")


if __name__ == "__main__":
    main()
