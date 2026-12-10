"""
Experiment 42 (260702_output §E.2/H): per-descriptor difficulty surface.

The residual rho_k = (c_k - c_k*)/eps_k is linear and symmetric, but the difficulty
of hitting a target varies with its value (e.g. high clustering, or lambda_2 near
the Cheeger ceiling, is harder). This experiment sweeps each descriptor's target
c_k* over a grid, holding the other four at a feasible center (scenario A), runs the
deterministic pipeline (n_passes=5) a few times per grid point, and records the mean
achieved value and the mean absolute error |c_k - c_k*|. The resulting curves show
where each descriptor is easy vs hard to hit -- the empirical basis for a nonlinear,
feasibility-aware tolerance.

Reuses exp30_ablation. New file only.

Usage
-----
    python poc/exp42_difficulty_surface.py --smoke
    python poc/exp42_difficulty_surface.py --trials 5 > poc/results/exp42_log.txt 2>&1
"""
import argparse, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np
import pandas as pd
import exp30_ablation as base

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp42")
logging.getLogger("chdgn").setLevel(logging.WARNING)
RESULTS_DIR = base.RESULTS_DIR
KEYS = base.KEYS
TOL = base.TOL
CENTER = dict(clustering=0.25, avg_path_length=3.70, modularity=0.55,
              spectral_gap=0.15, assortativity=-0.10)         # scenario A
GRIDS = {
    "clustering":      np.linspace(0.15, 0.55, 9),
    "avg_path_length": np.linspace(3.2, 4.4, 7),
    "modularity":      np.linspace(0.45, 0.72, 8),
    "spectral_gap":    np.linspace(0.05, 0.30, 9),
    "assortativity":   np.linspace(-0.25, 0.25, 9),
}


def run(trials, seed0=42):
    rows = []
    t0 = time.time()
    for k, grid in GRIDS.items():
        for val in grid:
            tgt = dict(CENTER); tgt[k] = float(val)
            spec = base.make_spec(tgt)
            achieved, err, sat = [], [], []
            for t in range(trials):
                random.seed(seed0 + t); np.random.seed(seed0 + t)
                G = base.CHDGN(spec, n_passes=5, verbose=False,
                               stage_configs=base.STAGE_CFG).generate()
                m = base.compute_metrics(G, KEYS)
                achieved.append(m[k]); err.append(abs(m[k] - val))
                sat.append(int(abs(m[k] - val) <= TOL[k]))
            rows.append({"descriptor": k, "target": round(val, 3),
                         "achieved_mean": round(float(np.mean(achieved)), 4),
                         "achieved_std": round(float(np.std(achieved)), 4),
                         "abs_err_mean": round(float(np.mean(err)), 4),
                         "tol": TOL[k],
                         "err_over_tol": round(float(np.mean(err)) / TOL[k], 3),
                         "sat_rate": round(100 * float(np.mean(sat)), 1)})
        logger.info(f"  {k}: done ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp42_difficulty.csv", index=False)
    logger.info("\n" + "=" * 60)
    logger.info("exp42 difficulty surface (mean |err|/tol by descriptor, target):")
    for k in GRIDS:
        s = df[df.descriptor == k]
        hard = s.loc[s["err_over_tol"].idxmax()]
        logger.info(f"  {k:<16} hardest target={hard['target']} "
                    f"(|err|/tol={hard['err_over_tol']}, sat={hard['sat_rate']}%)")
    logger.info("  saved exp42_difficulty.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        for k in GRIDS:
            GRIDS[k] = GRIDS[k][:2]
        a.trials = 2
    run(a.trials)


if __name__ == "__main__":
    main()
