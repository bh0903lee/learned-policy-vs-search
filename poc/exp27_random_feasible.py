"""
Experiment 27: Random Feasible-Region Sampling (vs hand-picked scenarios)

Motivation
----------
exp21/24 used 5 hand-picked scenarios (A–E). A top-tier reviewer will call that
cherry-picking. This experiment replaces anecdotes with COVERAGE: sample many
target tuples at random from the feasible region and report satisfaction as a
function of where in the space the target lies.

Feasible-by-construction sampling
---------------------------------
A target read off a REAL graph is automatically feasible (some graph achieves
it), and real graphs automatically respect the C–Q–λ₂ coupling (Cheeger). So we
sample targets by generating diverse graphs at the fixed budget (N=200, <k>=6):
  - WS(200, 6, p) with p ~ U[0.05, 0.60]   → spreads C, APL, Q, λ₂
  - then a few assortativity-biased degree-preserving swaps (random direction)
    → spreads r
  - measure (C, APL, Q, λ₂, r) → one feasible target.

Then for each target we run CHDGN(n_passes=5) and record per-constraint and
overall (all-5) satisfaction. Aggregate + region breakdown (by C and by λ₂)
reveals CHDGN's coverage of the feasible region and where it drops off (expected:
high-C / high-λ₂ corner, per the Cheeger boundary and Stage-3 APL-decrease limit).

Usage
-----
    python poc/exp27_random_feasible.py 2>&1 | tee poc/results/exp27_log.txt
"""

import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
logging.getLogger("chdgn").setLevel(logging.WARNING)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_NODES = 200
AVG_DEG = 6.0
K_WS = 6
KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
TOL = {
    "clustering": 0.05, "avg_path_length": 0.30, "modularity": 0.05,
    "spectral_gap": 0.03, "assortativity": 0.05,
}
N_TARGETS = 150
N_TRIALS_PER_TARGET = 1


# ── Feasible target sampling ──────────────────────────────────────────────────
def _assort_biased_swaps(G, direction, n_swaps, rng):
    """Apply degree-preserving swaps that push assortativity in `direction` (+1/-1)."""
    nodes = list(G.nodes())
    edges = list(G.edges())
    done = 0
    for _ in range(n_swaps * 6):
        if done >= n_swaps:
            break
        (a, b), (c, d) = rng.choice(edges), rng.choice(edges)
        if len({a, b, c, d}) < 4:
            continue
        if G.has_edge(a, c) or G.has_edge(b, d):
            continue
        da, db, dc, dd = (G.degree(a), G.degree(b), G.degree(c), G.degree(d))
        # current vs proposed degree-similarity of the two edges
        cur = abs(da - db) + abs(dc - dd)
        new = abs(da - dc) + abs(db - dd)
        # assortative (+1) wants smaller |deg diff|; disassortative (-1) larger
        improve = (new < cur) if direction > 0 else (new > cur)
        if improve:
            G.remove_edge(a, b); G.remove_edge(c, d)
            G.add_edge(a, c); G.add_edge(b, d)
            edges = list(G.edges()); done += 1
    return G


def sample_feasible_target(seed):
    """Generate one feasible target tuple from a random diverse graph."""
    rng = np.random.default_rng(seed)
    random.seed(seed)
    p = float(rng.uniform(0.05, 0.60))
    G = nx.watts_strogatz_graph(N_NODES, K_WS, p, seed=seed)
    if not nx.is_connected(G):
        G = nx.watts_strogatz_graph(N_NODES, K_WS, max(0.1, p), seed=seed + 99991)
    # diversify assortativity
    direction = rng.choice([-1, 0, 1])
    if direction != 0:
        G = _assort_biased_swaps(G, direction, n_swaps=int(rng.integers(40, 160)), rng=rng)
    m = compute_metrics(G, KEYS)
    if any(np.isnan(m[k]) for k in KEYS):
        return None
    return {k: float(m[k]) for k in KEYS}


def make_spec(target):
    return ConstraintSpec(n_nodes=N_NODES, avg_degree=AVG_DEG, tolerances=TOL, **target)


def eval_target(target, trial_seed):
    random.seed(trial_seed); np.random.seed(trial_seed)
    t0 = time.time()
    G = CHDGN(make_spec(target), n_passes=5, verbose=False).generate()
    m = compute_metrics(G, KEYS)
    sat = {k: int(abs(m[k] - target[k]) <= TOL[k]) for k in KEYS}
    row = {
        "elapsed": round(time.time() - t0, 2),
        "overall_sat": int(all(sat.values())),
        "n_sat": sum(sat.values()),
    }
    for k in KEYS:
        row[f"t_{k[:3]}"] = round(target[k], 4)
        row[f"a_{k[:3]}"] = round(m[k], 4)
        row[f"sat_{k[:3]}"] = sat[k]
    return row


def main():
    logger.info("=" * 70)
    logger.info("Experiment 27: Random Feasible-Region Sampling")
    logger.info(f"  N={N_NODES}, <k>={AVG_DEG}, targets={N_TARGETS}, "
                f"trials/target={N_TRIALS_PER_TARGET}")
    logger.info("=" * 70)

    # 1) sample feasible targets
    logger.info("\n[1] Sampling feasible targets ...")
    targets = []
    s = 0
    while len(targets) < N_TARGETS:
        t = sample_feasible_target(seed=s)
        s += 1
        if t is not None:
            targets.append(t)
    tdf = pd.DataFrame(targets)
    logger.info("  Target coverage (min / mean / max):")
    for k in KEYS:
        logger.info(f"    {k:18s}: {tdf[k].min():.3f} / {tdf[k].mean():.3f} / {tdf[k].max():.3f}")

    # 2) evaluate CHDGN on each target
    logger.info(f"\n[2] Evaluating CHDGN(n_passes=5) on {N_TARGETS} random targets ...")
    rows = []
    t0 = time.time()
    for i, target in enumerate(targets):
        for j in range(N_TRIALS_PER_TARGET):
            r = eval_target(target, trial_seed=10_000 + i * 10 + j)
            r["target_id"] = i
            rows.append(r)
        if (i + 1) % 25 == 0:
            sofar = pd.DataFrame(rows)
            logger.info(f"  {i+1:3d}/{N_TARGETS}  running overall_sat="
                        f"{sofar['overall_sat'].mean()*100:.1f}%  "
                        f"({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp27_random_feasible.csv", index=False)
    logger.info(f"  Saved per-target results → exp27_random_feasible.csv")

    # 3) aggregate
    logger.info("\n" + "=" * 70)
    logger.info("RESULTS — coverage over the feasible region")
    logger.info("=" * 70)
    n = len(df)
    ov = df["overall_sat"].mean() * 100
    se = (df["overall_sat"].std(ddof=1) / np.sqrt(n)) * 100
    logger.info(f"  Overall all-5 satisfaction: {ov:.1f}% ± {1.96*se:.1f}  (N={n} target-trials)")
    logger.info(f"  Mean constraints satisfied: {df['n_sat'].mean():.2f} / 5")
    logger.info("  Per-constraint satisfaction:")
    for k in KEYS:
        logger.info(f"    {k:18s}: {df[f'sat_{k[:3]}'].mean()*100:5.1f}%")

    # 4) region breakdown: satisfaction vs clustering and vs spectral_gap
    logger.info("\n  Satisfaction by target CLUSTERING bin:")
    for lo, hi in [(0.0, 0.20), (0.20, 0.30), (0.30, 0.40), (0.40, 1.0)]:
        sub = df[(df["t_clu"] >= lo) & (df["t_clu"] < hi)]
        if len(sub):
            logger.info(f"    C∈[{lo:.2f},{hi:.2f}): {sub['overall_sat'].mean()*100:5.1f}%  (n={len(sub)})")
    logger.info("\n  Satisfaction by target SPECTRAL_GAP bin:")
    for lo, hi in [(0.0, 0.08), (0.08, 0.12), (0.12, 0.18), (0.18, 1.0)]:
        sub = df[(df["t_spe"] >= lo) & (df["t_spe"] < hi)]
        if len(sub):
            logger.info(f"    λ₂∈[{lo:.2f},{hi:.2f}): {sub['overall_sat'].mean()*100:5.1f}%  (n={len(sub)})")

    # 5) which constraint most often blocks a full solve?
    fails = df[df["overall_sat"] == 0]
    if len(fails):
        logger.info("\n  Among FAILED targets, which constraint was unmet (share):")
        for k in KEYS:
            logger.info(f"    {k:18s}: {(1-fails[f'sat_{k[:3]}']).mean()*100:5.1f}%")

    logger.info("\nDone.")


if __name__ == "__main__":
    main()
