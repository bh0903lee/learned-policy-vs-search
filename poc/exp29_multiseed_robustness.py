"""
Experiment 29 (P1): Statistical robustness via multi-seed training/eval.

Motivation
----------
The headline numbers (learned +7.3 over fixed in exp26d; -2.5 held-out in exp28)
come from a SINGLE training run and SINGLE eval seed-bundle. The fixed baseline
alone swings ~±10% run-to-run (the same scenario gives 67/57/70% across runs), so
a single-run delta has no confidence interval and a reviewer will (rightly)
distrust it. This experiment repeats the WHOLE pipeline over several random seeds
and reports mean ± 95% CI plus a paired test, so the +7.3 claim gets error bars.

Method
------
For each seed s in SEEDS:
  1. Seed torch/np/random with s (controls policy weight init + training RNG).
  2. Train ONE exp26d policy (Fiedler PE + bridge candidates) on the 5-scenario
     mix, using a seed-specific block of training start-states.
  3. Evaluate LEARNED vs FIXED (n_passes=5) on each scenario over N_TRIALS
     held-out seeds (a seed-specific, disjoint eval block for both).

Then per scenario and overall we report:
  - learned mean ± 95% CI and fixed mean ± 95% CI across seeds,
  - the paired difference (learned-fixed) per seed, its mean ± CI, and a paired
    t-test p-value (H0: no difference).

The architecture/hyperparameters are imported unchanged from exp26d so this is a
pure robustness measurement of the SAME model, not a new model.

Usage
-----
    # smoke (fast sanity check; tiny):
    python poc/exp29_multiseed_robustness.py --smoke
    # full run (background):
    python poc/exp29_multiseed_robustness.py --seeds 0 1 2 \
        --episodes 500 --trials 30 \
        2>&1 | tee poc/results/exp29_log.txt
"""

import argparse
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))          # for exp26d import
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import torch
from scipy import stats

import exp26d_spectral_candidates as base   # reuse the exact model + train/eval

logger = logging.getLogger("exp29")
RESULTS_DIR = base.RESULTS_DIR


def _ci95(vals):
    """Mean and half-width of a 95% CI (t-based) for a small sample."""
    a = np.asarray(vals, dtype=float)
    n = len(a)
    m = float(a.mean())
    if n < 2:
        return m, 0.0
    se = a.std(ddof=1) / np.sqrt(n)
    h = float(stats.t.ppf(0.975, n - 1) * se)
    return m, h


def run(seeds, n_episodes, n_trials, scenarios, n_train_seeds):
    scen_items = [(k, base.SCENARIOS[k]) for k in scenarios]
    logger.info("=" * 72)
    logger.info("Experiment 29 (P1): multi-seed robustness of the exp26d swap policy")
    logger.info(f"  seeds={seeds}  episodes={n_episodes}  eval_trials={n_trials}")
    logger.info(f"  scenarios={[k for k, _ in scen_items]}  n_train_seeds={n_train_seeds}")
    logger.info("=" * 72)

    raw = []                          # one row per (seed, scenario)
    t_start = time.time()
    for si, seed in enumerate(seeds):
        logger.info(f"\n[seed {seed}]  ({si + 1}/{len(seeds)})  training policy ...")
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        # seed-specific training start-states (disjoint blocks across seeds)
        policy, _envs, _hist = base.train(
            n_episodes=n_episodes, n_train_seeds=n_train_seeds, seed0=seed * 1000,
        )
        # seed-specific, held-out eval block (disjoint from training seeds and
        # across seeds): 500000 + seed*1000 .. is far from training's seed*1000+11.
        eval_seed0 = 500_000 + seed * 1000
        for sk, params in scen_items:
            spec = base.make_spec(params)
            env = base.SwapEnv(spec)
            dl = base.eval_policy(policy, env, spec, n_trials=n_trials, seed0=eval_seed0)
            df = base.eval_fixed(spec, n_trials=n_trials, seed0=eval_seed0)
            lsat = float(dl["overall_sat"].mean() * 100)
            fsat = float(df["overall_sat"].mean() * 100)
            raw.append({"seed": seed, "scenario": sk,
                        "learned_sat": round(lsat, 2), "fixed_sat": round(fsat, 2),
                        "diff": round(lsat - fsat, 2),
                        "learned_nsat": round(float(dl["n_sat"].mean()), 3),
                        "fixed_nsat": round(float(df["n_sat"].mean()), 3)})
            logger.info(f"    [{sk}] learned={lsat:5.1f}%  fixed={fsat:5.1f}%  "
                        f"diff={lsat - fsat:+5.1f}")
        # per-seed overall (mean over scenarios)
        sd = pd.DataFrame([r for r in raw if r["seed"] == seed])
        logger.info(f"  seed {seed} overall: learned={sd['learned_sat'].mean():.1f}%  "
                    f"fixed={sd['fixed_sat'].mean():.1f}%  "
                    f"diff={sd['diff'].mean():+.1f}  "
                    f"(elapsed {time.time() - t_start:.0f}s)")

    raw_df = pd.DataFrame(raw)
    raw_df.to_csv(RESULTS_DIR / "exp29_multiseed_raw.csv", index=False)

    # ── per-scenario aggregate across seeds ───────────────────────────────────
    summ = []
    for sk, _ in scen_items:
        sub = raw_df[raw_df["scenario"] == sk]
        lm, lh = _ci95(sub["learned_sat"].values)
        fm, fh = _ci95(sub["fixed_sat"].values)
        dm, dh = _ci95(sub["diff"].values)
        summ.append({"scenario": sk,
                     "learned_mean": round(lm, 1), "learned_ci95": round(lh, 1),
                     "fixed_mean": round(fm, 1), "fixed_ci95": round(fh, 1),
                     "diff_mean": round(dm, 1), "diff_ci95": round(dh, 1)})
    # ── overall: per-seed scenario-mean, then aggregate across seeds ───────────
    per_seed = raw_df.groupby("seed").agg(
        learned=("learned_sat", "mean"), fixed=("fixed_sat", "mean")).reset_index()
    per_seed["diff"] = per_seed["learned"] - per_seed["fixed"]
    lm, lh = _ci95(per_seed["learned"].values)
    fm, fh = _ci95(per_seed["fixed"].values)
    dm, dh = _ci95(per_seed["diff"].values)
    if len(per_seed) >= 2:
        tstat, pval = stats.ttest_rel(per_seed["learned"], per_seed["fixed"])
    else:
        tstat, pval = float("nan"), float("nan")
    summ.append({"scenario": "OVERALL",
                 "learned_mean": round(lm, 1), "learned_ci95": round(lh, 1),
                 "fixed_mean": round(fm, 1), "fixed_ci95": round(fh, 1),
                 "diff_mean": round(dm, 1), "diff_ci95": round(dh, 1)})
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(RESULTS_DIR / "exp29_multiseed_summary.csv", index=False)
    per_seed.to_csv(RESULTS_DIR / "exp29_per_seed_overall.csv", index=False)

    # ── report ────────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 72)
    logger.info("FINAL — multi-seed (mean ± 95% CI across seeds)")
    logger.info("=" * 72)
    logger.info(f"  {'scen':<8} {'learned':>16} {'fixed':>16} {'diff':>14}")
    logger.info("  " + "─" * 56)
    for r in summ:
        logger.info(f"  {r['scenario']:<8} "
                    f"{r['learned_mean']:>6.1f}±{r['learned_ci95']:<4.1f}%    "
                    f"{r['fixed_mean']:>6.1f}±{r['fixed_ci95']:<4.1f}%   "
                    f"{r['diff_mean']:>+5.1f}±{r['diff_ci95']:<4.1f}")
    logger.info("  " + "─" * 56)
    logger.info(f"  Paired t-test (learned vs fixed, overall): "
                f"t={tstat:.3f}  p={pval:.4f}  (n_seeds={len(per_seed)})")
    sig = "significant" if (pval == pval and pval < 0.05) else "NOT significant"
    logger.info(f"  Overall difference is {sig} at alpha=0.05.")
    logger.info("\nDone.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--train-seeds", type=int, default=12)
    ap.add_argument("--scenarios", type=str, nargs="+",
                    default=list(base.SCENARIOS.keys()))
    ap.add_argument("--smoke", action="store_true",
                    help="tiny config to validate the pipeline end-to-end")
    args = ap.parse_args()

    if args.smoke:
        args.seeds = [0, 1]
        args.episodes = 12
        args.trials = 3
        args.train_seeds = 3
        args.scenarios = ["A", "D"]   # one easy + the hard high-λ₂ one

    run(args.seeds, args.episodes, args.trials, args.scenarios, args.train_seeds)


if __name__ == "__main__":
    main()
