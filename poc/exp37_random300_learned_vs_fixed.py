"""
Experiment 37 (260702_output §D/H): learned vs fixed vs random+early-stop on 300
random feasible targets (not just the 5 curated scenarios).

Motivation: the headline learned-vs-fixed comparison and the +11.6 multi-seed
result were measured on 5 hand-picked scenarios. This experiment re-runs the same
head-to-head on 300 random FEASIBLE targets (descriptors read off random WS graphs,
so feasible by construction, matching the paper's coverage methodology), giving a
target-level paired distribution and far stronger statistics.

Methods (all on the SAME targets, paired):
  * fixed  : deterministic CHDGN n_passes=5 (base.eval_fixed)
  * learned: full policy (Fiedler PE + bridge + learned scorer), trained on A-E
             and evaluated on the random targets (state is target-agnostic residual)
  * rand   : warm start + random degree-preserving swaps + early stop
             (Ablation(learned=False, frac_bridge=0)) -- exp35's best learning-free method

Per seed we train one full policy (seed*1000) and evaluate all three methods on the
same 300 targets (targets are seed-specific so seeds are independent replicates).
Each seed writes exp37_raw_seed{seed}.csv incrementally (resume-safe); --aggregate
merges them into per-method mean +/- 95% CI and paired t-tests.

Reuses exp30_ablation + exp36 (no existing file modified).

Usage
-----
    python poc/exp37_random300_learned_vs_fixed.py --smoke
    python poc/exp37_random300_learned_vs_fixed.py --seeds 0 1 2 \
        --targets 300 --episodes 500 --aggregate > poc/results/exp37_log.txt 2>&1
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
logger = logging.getLogger("exp37")
logging.getLogger("chdgn").setLevel(logging.WARNING)
RESULTS_DIR = base.RESULTS_DIR
KEYS = base.KEYS


def target_from(G):
    m = base.compute_metrics(G, KEYS)
    return {"clustering": m["clustering"], "avg_path_length": m["avg_path_length"],
            "modularity": m["modularity"], "spectral_gap": m["spectral_gap"],
            "assortativity": m["assortativity"]}


def sample_targets(n_targets, seed, kbar=6, N=200):
    """n feasible targets by reading descriptors off random WS graphs (varied p). N/kbar parameterized (ICLR P0)."""
    rng = np.random.default_rng(seed + 1)
    out = []
    while len(out) < n_targets:
        p = float(rng.uniform(0.02, 0.5))
        G = nx.watts_strogatz_graph(N, kbar, p, seed=int(rng.integers(1_000_000_000)))
        if not nx.is_connected(G):
            G = nx.convert_node_labels_to_integers(
                G.subgraph(max(nx.connected_components(G), key=len)).copy())
        out.append(target_from(G))
    return out


def run_seed(seed, n_targets, n_episodes, n_train_seeds, n_trials):
    out = RESULTS_DIR / f"exp37_raw_seed{seed}.csv"
    done = set()
    rows = []
    if out.exists():                                   # resume
        prev = pd.read_csv(out)
        rows = prev.to_dict("records")
        done = set(prev["target"].tolist())
        logger.info(f"[seed {seed}] resume: {len(done)}/{n_targets} targets done")
    full = base.Ablation("full")
    rand = base.Ablation("rand_nobridge", learned=False, frac_bridge=0.0)
    if len(done) < n_targets:
        random.seed(seed); np.random.seed(seed)
        logger.info(f"[seed {seed}] training full policy ({n_episodes} ep) ...")
        import torch; torch.manual_seed(seed)
        policy = base.train(full, n_episodes=n_episodes, n_train_seeds=n_train_seeds,
                            seed0=seed * 1000)
    else:
        policy = None
    targets = sample_targets(n_targets, seed)
    eval_seed0 = 800_000 + seed * 1000
    for ti, tgt in enumerate(targets):
        if ti in done:
            continue
        spec = base.make_spec(tgt)
        df_fix = base.eval_fixed(spec, n_trials, seed0=eval_seed0 + ti)
        df_lrn = base.eval_variant(full, policy, spec, n_trials, seed0=eval_seed0 + ti)
        df_rnd = base.eval_variant(rand, None, spec, n_trials, seed0=eval_seed0 + ti)
        rows.append({"seed": seed, "target": ti,
                     **{f"t_{k}": round(tgt[k], 3) for k in KEYS},
                     "fixed_sat": round(df_fix["overall_sat"].mean() * 100, 1),
                     "learned_sat": round(df_lrn["overall_sat"].mean() * 100, 1),
                     "rand_sat": round(df_rnd["overall_sat"].mean() * 100, 1)})
        if (ti + 1) % 10 == 0 or ti == len(targets) - 1:
            pd.DataFrame(rows).to_csv(out, index=False)
            sd = pd.DataFrame(rows)
            logger.info(f"[seed {seed}] {ti+1}/{n_targets}  "
                        f"fixed={sd['fixed_sat'].mean():.1f} learned={sd['learned_sat'].mean():.1f} "
                        f"rand={sd['rand_sat'].mean():.1f}")
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.info(f"[seed {seed}] DONE -> {out.name}")


def _ci95(v):
    a = np.asarray(v, float); n = len(a)
    if n < 2: return (float(a.mean()) if n else float("nan")), 0.0
    return float(a.mean()), float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n))


def aggregate():
    files = sorted(glob.glob(str(RESULTS_DIR / "exp37_raw_seed*.csv")))
    if not files:
        logger.error("no exp37_raw_seed*.csv"); return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(RESULTS_DIR / "exp37_random300_raw.csv", index=False)
    summ = []
    for m in ["fixed_sat", "learned_sat", "rand_sat"]:
        mm, hh = _ci95(raw[m].values)
        summ.append({"method": m.replace("_sat", ""), "n": len(raw),
                     "mean_sat": round(mm, 1), "ci95": round(hh, 1)})
    sdf = pd.DataFrame(summ); sdf.to_csv(RESULTS_DIR / "exp37_random300_summary.csv", index=False)
    def paired(a, b):
        d = raw[a].values - raw[b].values
        dm, dh = _ci95(d)
        t, p = stats.ttest_rel(raw[a], raw[b]) if len(raw) > 1 else (np.nan, np.nan)
        return dm, dh, p
    logger.info("\n" + "=" * 64)
    logger.info(f"FINAL exp37 -- {len(raw)} random feasible targets")
    logger.info("=" * 64)
    for r in summ:
        logger.info(f"  {r['method']:<9} {r['mean_sat']:5.1f} +/- {r['ci95']:.1f}%  (n={r['n']})")
    for a, b in [("learned_sat", "fixed_sat"), ("rand_sat", "fixed_sat"), ("learned_sat", "rand_sat")]:
        dm, dh, p = paired(a, b)
        logger.info(f"  {a.replace('_sat','')} - {b.replace('_sat','')}: "
                    f"{dm:+.1f} +/- {dh:.1f}  paired p={p:.4f}")
    logger.info("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--targets", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--train-seeds", type=int, default=12)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.seeds = [0]; a.targets = 6; a.episodes = 12; a.train_seeds = 3; a.trials = 1
    for s in a.seeds:
        run_seed(s, a.targets, a.episodes, a.train_seeds, a.trials)
    if a.aggregate or a.smoke:
        aggregate()
    if not a.seeds and not a.aggregate:
        ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
