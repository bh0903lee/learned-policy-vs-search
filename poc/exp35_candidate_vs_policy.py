"""
Experiment 35 (autonomous): Does the SPECTRAL BRIDGE CANDIDATE CONSTRUCTION carry
the gain, independent of learning?

exp33 (5-seed ablation) showed: only the forward-sweep warm start has a resolved
contribution; the learned scorer and Fiedler PE drops straddle 0, and
random_policy (random pick among bridge+random candidates) is the BEST variant
(94.7%). The open question this isolates: under RANDOM selection (no learning),
does removing the bridge candidates hurt? i.e. is the candidate *construction*
(a heuristic) the real lever?

We add exactly ONE new variant --- random selection + NO bridge candidates
(learned=False, frac_bridge=0) --- evaluated on the SAME held-out eval blocks as
exp33 (500000 + seed*1000), so it is directly paired with exp33's
  full / random_policy(=random+bridge) / no_bridge(=learned+nobridge).
Everything else is reused from exp33's raw CSV; no existing file is modified.

Reuses exp30_ablation machinery (CPU, reproducible). Eval-only -> cheap.

Usage
-----
    python poc/exp35_candidate_vs_policy.py --smoke
    python poc/exp35_candidate_vs_policy.py --seeds 0 1 2 3 4 --aggregate \
        > poc/results/exp35_log.txt 2>&1
"""

import argparse
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from scipy import stats

import exp30_ablation as base

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp35")
RESULTS_DIR = base.RESULTS_DIR
SCEN_KEYS = list(base.SCENARIOS.keys())
EXP33_RAW = RESULTS_DIR / "exp33_ablation_multiseed_raw.csv"


def _ci95(vals):
    a = np.asarray(vals, float); n = len(a)
    m = float(a.mean()) if n else float("nan")
    if n < 2:
        return m, 0.0
    return m, float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n))


def run_seed(seed, n_trials):
    """Evaluate random+no_bridge for one seed on exp33's held-out eval block."""
    eval_seed0 = 500_000 + seed * 1000
    abl = base.Ablation("rand_nobridge", learned=False, frac_bridge=0.0)
    random.seed(seed); np.random.seed(seed)
    per = {}
    for sk in SCEN_KEYS:
        d = base.eval_variant(abl, None, base.make_spec(base.SCENARIOS[sk]),
                              n_trials, seed0=eval_seed0)
        per[sk] = float(d["overall_sat"].mean() * 100)
    mean_sat = float(np.mean(list(per.values())))
    row = {"seed": seed, "variant": "rand_nobridge",
           **{f"sat_{k}": round(per[k], 1) for k in SCEN_KEYS},
           "mean_sat": round(mean_sat, 2)}
    out = RESULTS_DIR / f"exp35_raw_seed{seed}.csv"
    pd.DataFrame([row]).to_csv(out, index=False)
    logger.info(f"[seed {seed}] rand_nobridge mean_sat={mean_sat:.1f}%  -> {out.name}")
    return row


def aggregate():
    import glob
    files = sorted(glob.glob(str(RESULTS_DIR / "exp35_raw_seed*.csv")))
    if not files:
        logger.error("no exp35_raw_seed*.csv"); return
    new = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    new = new.drop_duplicates(subset=["seed"], keep="last")
    new.to_csv(RESULTS_DIR / "exp35_rand_nobridge_raw.csv", index=False)

    if not EXP33_RAW.exists():
        logger.error(f"missing {EXP33_RAW}; run exp33 --aggregate first"); return
    old = pd.read_csv(EXP33_RAW)
    # per-seed mean_sat pivots
    piv = old.pivot_table(index="seed", columns="variant", values="mean_sat")
    rn = new.set_index("seed")["mean_sat"]
    seeds = sorted(set(piv.index) & set(rn.index))

    # variants to report (reuse exp33 columns + the new one)
    cols = {"full": piv.get("full"), "random_policy": piv.get("random_policy"),
            "no_bridge": piv.get("no_bridge"), "rand_nobridge": rn}
    summ = []
    for name, ser in cols.items():
        v = ser.loc[seeds].values
        m, h = _ci95(v)
        summ.append({"variant": name, "mean_sat": round(m, 1), "ci95": round(h, 1)})
    sdf = pd.DataFrame(summ)
    sdf.to_csv(RESULTS_DIR / "exp35_candidate_policy_summary.csv", index=False)

    # KEY paired contrasts (all random selection):
    #  bridge effect under random = random_policy - rand_nobridge
    rp = piv.loc[seeds, "random_policy"].values
    rnv = rn.loc[seeds].values
    d_bridge = rp - rnv
    bm, bh = _ci95(d_bridge)
    _, bp = stats.ttest_rel(rp, rnv) if len(seeds) > 1 else (np.nan, np.nan)

    logger.info("\n" + "=" * 70)
    logger.info("FINAL — bridge-candidate effect under RANDOM selection (5 seeds)")
    logger.info("=" * 70)
    for r in summ:
        logger.info(f"  {r['variant']:<16}{r['mean_sat']:>6.1f}±{r['ci95']:<4.1f}%")
    logger.info("  " + "-" * 60)
    logger.info(f"  bridge effect (random_policy - rand_nobridge): "
                f"{bm:+.1f}±{bh:.1f}  paired p={bp:.4f}")
    verdict = ("EXCLUDES 0 -> spectral bridge construction is the real (learning-free) lever"
               if abs(bm) > bh else "straddles 0 -> bridge effect not resolved even vs no-bridge")
    logger.info(f"  => {verdict}")
    logger.info(f"  n_seeds={len(seeds)}  raw: exp35_rand_nobridge_raw.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.seeds = [0]; args.trials = 3; args.aggregate = False
    for s in args.seeds:
        run_seed(s, args.trials)
    if args.aggregate:
        aggregate()
    if not args.seeds and not args.aggregate:
        ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
