"""
Experiment 33 (P1): Multi-seed component ablation of the exp26d swap policy.

exp30 ran the component ablation under a SINGLE seed and found a surprise: in that
one seed essentially all of the gain over the fixed n_passes=5 schedule came from
(a) the forward-sweep warm start and (b) the spectral-aware bridge candidates,
while the *learned GNN scorer* (random_policy ≈ full) and the *Fiedler PE*
(no_fiedler_pe even +1.3) appeared to add nothing. But all of full / no_pe /
random differed by ≤1.5%, i.e. within the baseline's ~±10% run-to-run noise — so
that single seed cannot decide it. This experiment repeats the WHOLE ablation over
several seeds so each component's contribution gets a confidence interval.

For each seed s:
  * re-seed torch/np/random to s,
  * (re)compute the fixed n_passes=5 baseline on a seed-specific HELD-OUT eval
    block (500000 + s*1000, disjoint from the training blocks s*1000.. — same
    scheme as exp29),
  * for each variant: train (from scratch, under s) and evaluate on the SAME
    seed-specific eval block, recording the mean all-five satisfaction over A–E.

Aggregation (the scientific output):
  * per variant: mean_sat mean ± 95% CI across seeds,
  * delta_vs_fixed (variant − fixed) paired across seeds: mean ± CI + paired
    t-test vs 0,
  * drop_vs_full (full − variant) paired across seeds: mean ± CI + paired t-test
    vs 0.  ← the headline: if the drop CI for no_fiedler_pe / random_policy
    straddles 0, those components do NOT have a measurable contribution and the
    paper must be reframed around bridge candidates + warm start + multi-pass.

Each seed writes its own raw file (exp33_raw_seed{seed}.csv) so seeds can be run
as independent background processes and a crash loses only one seed. `--aggregate`
merges every exp33_raw_seed*.csv into the summary tables.

Usage
-----
    # 0) smoke (validate every code path incl. aggregate), ~minutes:
    python poc/exp33_ablation_multiseed.py --smoke

    # 1) full 5x5 grid, one seed per background process (fast, crash-isolated):
    for s in 0 1 2 3 4; do
      OMP_NUM_THREADS=6 nohup python poc/exp33_ablation_multiseed.py \
        --seeds $s > poc/results/exp33_log_seed$s.txt 2>&1 &
    done
    # 2) when all seeds finished, aggregate:
    python poc/exp33_ablation_multiseed.py --aggregate \
        > poc/results/exp33_aggregate_log.txt 2>&1

    # (or everything in one sequential process:)
    python poc/exp33_ablation_multiseed.py --seeds 0 1 2 3 4 --aggregate \
        > poc/results/exp33_log.txt 2>&1
"""

import argparse
import glob
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))          # for exp30 import
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import torch
from scipy import stats

import exp30_ablation as base   # reuse the exact ablation machinery (CPU-forced)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp33")

RESULTS_DIR = base.RESULTS_DIR
RAW_GLOB = "exp33_raw_seed*.csv"
SCEN_KEYS = list(base.SCENARIOS.keys())


def _ci95(vals):
    """Mean and half-width of a 95% CI (t-based) for a small sample."""
    a = np.asarray(vals, dtype=float)
    n = len(a)
    m = float(a.mean()) if n else float("nan")
    if n < 2:
        return m, 0.0
    se = a.std(ddof=1) / np.sqrt(n)
    h = float(stats.t.ppf(0.975, n - 1) * se)
    return m, h


def _paired_t(a, b):
    """Paired t-test of a vs b; returns (t, p) or (nan, nan) if n<2."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2:
        return float("nan"), float("nan")
    t, p = stats.ttest_rel(a, b)
    return float(t), float(p)


def run_seed(seed, variants, n_episodes, n_trials, n_train_seeds):
    """Run the full ablation for ONE seed and write exp33_raw_seed{seed}.csv."""
    eval_seed0 = 500_000 + seed * 1000          # held-out block, disjoint per seed
    logger.info("=" * 72)
    logger.info(f"[seed {seed}]  variants={[v.name for v in variants]}  "
                f"episodes={n_episodes}  trials={n_trials}  eval_seed0={eval_seed0}")
    logger.info("=" * 72)
    t_seed = time.time()

    # fixed n_passes=5 baseline on this seed's held-out eval block (shared by all
    # variants within the seed); gives the fixed schedule its own per-seed value.
    logger.info(f"[seed {seed}] fixed baseline (n_passes=5) ...")
    fixed_sat = {}
    for sk in SCEN_KEYS:
        df = base.eval_fixed(base.make_spec(base.SCENARIOS[sk]), n_trials, seed0=eval_seed0)
        fixed_sat[sk] = float(df["overall_sat"].mean() * 100)
    fixed_mean = float(np.mean(list(fixed_sat.values())))
    logger.info(f"[seed {seed}] fixed per-scen={fixed_sat}  mean={fixed_mean:.1f}%")

    out_path = RESULTS_DIR / f"exp33_raw_seed{seed}.csv"
    rows = []
    for abl in variants:
        # re-seed before EACH variant so deltas are comparable within the seed
        # (matches exp30.run): training start-states use seed*1000, eval uses
        # the disjoint eval_seed0 block.
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        logger.info(f"\n[seed {seed}] ── variant {abl.name} "
                    f"(k_pe={abl.k_pe}, frac_bridge={abl.frac_bridge}, "
                    f"learned={abl.learned}, fwd_sweep={abl.forward_sweep}) ──")
        t0 = time.time()
        policy = None
        if abl.learned:
            policy = base.train(abl, n_episodes=n_episodes,
                                n_train_seeds=n_train_seeds, seed0=seed * 1000)
        per_scen = {}
        for sk in SCEN_KEYS:
            d = base.eval_variant(abl, policy, base.make_spec(base.SCENARIOS[sk]),
                                  n_trials, seed0=eval_seed0)
            per_scen[sk] = float(d["overall_sat"].mean() * 100)
        mean_sat = float(np.mean(list(per_scen.values())))
        row = {"seed": seed, "variant": abl.name,
               **{f"sat_{k}": round(per_scen[k], 1) for k in SCEN_KEYS},
               "mean_sat": round(mean_sat, 2),
               "fixed_mean": round(fixed_mean, 2),
               "delta_vs_fixed": round(mean_sat - fixed_mean, 2),
               "elapsed_s": round(time.time() - t0, 1)}
        rows.append(row)
        # incremental flush: rewrite this seed's file after every variant so a
        # crash mid-grid still leaves the completed variants on disk.
        pd.DataFrame(rows).to_csv(out_path, index=False)
        logger.info(f"[seed {seed}] {abl.name}: mean_sat={mean_sat:.1f}%  "
                    f"Δvs_fixed={mean_sat - fixed_mean:+.1f}  "
                    f"({time.time() - t0:.0f}s)  -> {out_path.name}")

    logger.info(f"\n[seed {seed}] DONE in {time.time() - t_seed:.0f}s "
                f"({(time.time() - t_seed) / 60:.1f} min)  -> {out_path}")
    return pd.DataFrame(rows)


def aggregate():
    """Merge every exp33_raw_seed*.csv into per-variant CI + paired-test tables."""
    files = sorted(glob.glob(str(RESULTS_DIR / RAW_GLOB)))
    if not files:
        logger.error(f"No raw files matching {RAW_GLOB} in {RESULTS_DIR}")
        return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw = raw.drop_duplicates(subset=["seed", "variant"], keep="last")
    raw.to_csv(RESULTS_DIR / "exp33_ablation_multiseed_raw.csv", index=False)
    seeds = sorted(raw["seed"].unique())
    variants = list(dict.fromkeys(raw["variant"]))   # preserve first-seen order
    logger.info(f"Aggregating {len(files)} file(s): seeds={seeds}  variants={variants}")

    # per-seed pivots
    sat = raw.pivot_table(index="seed", columns="variant", values="mean_sat")
    fixed_by_seed = raw.groupby("seed")["fixed_mean"].first()

    summ = []
    for v in variants:
        sub = raw[raw["variant"] == v]
        msat = sub["mean_sat"].values
        m, h = _ci95(msat)
        dm, dh = _ci95(sub["delta_vs_fixed"].values)
        # paired delta vs fixed (per-seed variant vs fixed)
        common = sorted(set(sat.index) & set(fixed_by_seed.index)
                        & set(sat.index[~sat[v].isna()]))
        _, dp = _paired_t(sat.loc[common, v].values, fixed_by_seed.loc[common].values)
        # paired drop vs full (full − variant), per seed
        if "full" in sat.columns:
            cf = sorted(set(common) & set(sat.index[~sat["full"].isna()]))
            drops = sat.loc[cf, "full"].values - sat.loc[cf, v].values
            drm, drh = _ci95(drops)
            _, drp = _paired_t(sat.loc[cf, "full"].values, sat.loc[cf, v].values)
        else:
            drm = drh = drp = float("nan")
        if v == "full":
            drm = drh = 0.0; drp = float("nan")
        summ.append({
            "variant": v, "n_seeds": int(sub["seed"].nunique()),
            "mean_sat": round(m, 1), "mean_sat_ci95": round(h, 1),
            "delta_vs_fixed": round(dm, 1), "delta_ci95": round(dh, 1),
            "delta_p": round(dp, 4) if dp == dp else dp,
            "drop_vs_full": round(drm, 1), "drop_ci95": round(drh, 1),
            "drop_p": round(drp, 4) if drp == drp else drp,
            "drop_overlaps_0": bool(abs(drm) <= drh) if drm == drm else None,
        })
    summ_df = pd.DataFrame(summ)
    summ_df.to_csv(RESULTS_DIR / "exp33_ablation_multiseed_summary.csv", index=False)

    # ── report ──────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 78)
    logger.info("FINAL — multi-seed ablation (mean ± 95% CI across seeds)")
    logger.info("=" * 78)
    logger.info(f"  {'variant':<15}{'mean_sat':>13}{'Δ vs fixed':>16}"
                f"{'drop vs full':>18}{'drop p':>9}")
    logger.info("  " + "─" * 70)
    for r in summ:
        dp = f"{r['delta_p']:.3f}" if isinstance(r['delta_p'], float) and r['delta_p'] == r['delta_p'] else " n/a"
        rp = f"{r['drop_p']:.3f}" if isinstance(r['drop_p'], float) and r['drop_p'] == r['drop_p'] else " n/a"
        logger.info(f"  {r['variant']:<15}"
                    f"{r['mean_sat']:>6.1f}±{r['mean_sat_ci95']:<4.1f}%"
                    f"{r['delta_vs_fixed']:>+8.1f}±{r['delta_ci95']:<4.1f}"
                    f"{r['drop_vs_full']:>+10.1f}±{r['drop_ci95']:<4.1f}{rp:>9}")
    logger.info("  " + "─" * 70)
    logger.info("  drop vs full = full − variant. If its 95% CI straddles 0 (drop_overlaps_0),")
    logger.info("  that component has NO measurable contribution at this sample size.")
    for r in summ:
        if r["variant"] == "full":
            continue
        verdict = ("CI straddles 0 → no measurable contribution"
                   if r["drop_overlaps_0"] else "CI excludes 0 → real contribution")
        logger.info(f"    {r['variant']:<15} drop={r['drop_vs_full']:+.1f}±{r['drop_ci95']:.1f}"
                    f"  ({verdict})")
    logger.info(f"\n  n_seeds={summ_df['n_seeds'].max()}  "
                f"fixed baseline mean≈{fixed_by_seed.mean():.1f}%  "
                f"raw: exp33_ablation_multiseed_raw.csv")
    logger.info("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[],
                    help="seeds to RUN in this process (each writes its own raw file)")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--train-seeds", type=int, default=12)
    ap.add_argument("--variants", type=str, nargs="+", default=None,
                    help="subset of variant names; default = all 5")
    ap.add_argument("--aggregate", action="store_true",
                    help="merge all exp33_raw_seed*.csv into the summary tables")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny config to validate the whole pipeline incl. aggregate")
    args = ap.parse_args()

    variants = base.VARIANTS
    if args.variants:
        variants = [v for v in base.VARIANTS if v.name in args.variants]

    if args.smoke:
        args.seeds = [0, 1]
        args.episodes = 12
        args.trials = 3
        args.train_seeds = 3
        variants = [base.Ablation("full"),
                    base.Ablation("no_fiedler_pe", k_pe=0),
                    base.Ablation("random_policy", learned=False)]
        args.aggregate = True

    for seed in args.seeds:
        run_seed(seed, variants, args.episodes, args.trials, args.train_seeds)

    if args.aggregate:
        aggregate()

    if not args.seeds and not args.aggregate:
        ap.error("nothing to do: pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
