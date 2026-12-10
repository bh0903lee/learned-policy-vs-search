"""
Experiment 39 (260702_output §D/H): component ablation on 300 random feasible
targets (not the 5 curated scenarios).

exp33 ran the component ablation on scenarios A-E over 5 seeds. This repeats it on
300 random feasible WS-natural targets, to confirm on a large paired target set the
finding that only the deterministic warm start has a resolved contribution while the
learned scorer / Fiedler PE / bridge candidates do not.

Variants (each trained on A-E, evaluated on the SAME 300 random targets):
  full / no_fiedler_pe / no_bridge / random_policy / rand_nobridge

Each variant is one process writing exp39_raw_{variant}.csv incrementally
(resume-safe). --aggregate merges into per-variant mean +/- 95% CI and the paired
drop_vs_full over the 300 targets.

Reuses exp30_ablation + exp37's target sampler (no existing file modified).

Usage
-----
    python poc/exp39_random300_ablation.py --smoke
    python poc/exp39_random300_ablation.py --variant full --targets 300 --episodes 500
    python poc/exp39_random300_ablation.py --aggregate
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np
import pandas as pd
from scipy import stats
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37   # reuse sample_targets

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp39")
logging.getLogger("chdgn").setLevel(logging.WARNING)
RESULTS_DIR = base.RESULTS_DIR

VARIANTS = {
    "full":          base.Ablation("full"),
    "no_fiedler_pe": base.Ablation("no_fiedler_pe", k_pe=0),
    "no_bridge":     base.Ablation("no_bridge", frac_bridge=0.0),
    "random_policy": base.Ablation("random_policy", learned=False),
    "rand_nobridge": base.Ablation("rand_nobridge", learned=False, frac_bridge=0.0),
}


def run_variant(name, n_targets, n_episodes, n_train_seeds, n_trials, seed=0):
    abl = VARIANTS[name]
    out = RESULTS_DIR / f"exp39_raw_{name}.csv"
    rows, done = [], set()
    if out.exists():
        prev = pd.read_csv(out); rows = prev.to_dict("records")
        done = set(prev["target"].tolist())
        logger.info(f"[{name}] resume: {len(done)}/{n_targets} done")
    policy = None
    if abl.learned and len(done) < n_targets:
        random.seed(seed); np.random.seed(seed)
        import torch; torch.manual_seed(seed)
        logger.info(f"[{name}] training ({n_episodes} ep) ...")
        policy = base.train(abl, n_episodes=n_episodes, n_train_seeds=n_train_seeds,
                            seed0=seed * 1000)
    targets = e37.sample_targets(n_targets, seed)      # SAME targets as exp37 (seed 0)
    eval_seed0 = 900_000 + seed * 1000
    for ti, tgt in enumerate(targets):
        if ti in done:
            continue
        spec = base.make_spec(tgt)
        d = base.eval_variant(abl, policy, spec, n_trials, seed0=eval_seed0 + ti)
        rows.append({"variant": name, "target": ti,
                     "sat": round(d["overall_sat"].mean() * 100, 1)})
        if (ti + 1) % 20 == 0 or ti == len(targets) - 1:
            pd.DataFrame(rows).to_csv(out, index=False)
            logger.info(f"[{name}] {ti+1}/{n_targets} mean_sat="
                        f"{pd.DataFrame(rows)['sat'].mean():.1f}")
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.info(f"[{name}] DONE -> {out.name}")


def _ci95(v):
    a = np.asarray(v, float); n = len(a)
    if n < 2: return (float(a.mean()) if n else float("nan")), 0.0
    return float(a.mean()), float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n))


def aggregate():
    files = sorted(glob.glob(str(RESULTS_DIR / "exp39_raw_*.csv")))
    if not files:
        logger.error("no exp39_raw_*.csv"); return
    per = {Path(f).stem.replace("exp39_raw_", ""): pd.read_csv(f).set_index("target")["sat"]
           for f in files}
    allraw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    allraw.to_csv(RESULTS_DIR / "exp39_random300_ablation_raw.csv", index=False)
    full = per.get("full")
    summ = []
    for name, ser in per.items():
        m, h = _ci95(ser.values)
        if full is not None and name != "full":
            common = full.index.intersection(ser.index)
            drop = full.loc[common].values - ser.loc[common].values
            dm, dh = _ci95(drop)
            _, dp = stats.ttest_rel(full.loc[common], ser.loc[common]) if len(common) > 1 else (np.nan, np.nan)
        else:
            dm = dh = 0.0; dp = float("nan")
        summ.append({"variant": name, "n": len(ser), "mean_sat": round(m, 1),
                     "ci95": round(h, 1), "drop_vs_full": round(dm, 1),
                     "drop_ci95": round(dh, 1),
                     "drop_p": round(dp, 4) if dp == dp else dp,
                     "drop_overlaps_0": bool(abs(dm) <= dh) if dm == dm else None})
    sdf = pd.DataFrame(summ)
    sdf.to_csv(RESULTS_DIR / "exp39_random300_ablation_summary.csv", index=False)
    logger.info("\n" + "=" * 70)
    logger.info("FINAL exp39 -- 300 random-target ablation (mean +/- 95% CI)")
    logger.info("=" * 70)
    for r in summ:
        v = "" if r["variant"] == "full" else (
            "(CI straddles 0)" if r["drop_overlaps_0"] else "(CI excludes 0)")
        logger.info(f"  {r['variant']:<15}{r['mean_sat']:5.1f}+/-{r['ci95']:<4.1f}%  "
                    f"drop={r['drop_vs_full']:+5.1f}+/-{r['drop_ci95']:<4.1f} {v}")
    logger.info("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=str, default=None, choices=list(VARIANTS))
    ap.add_argument("--targets", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--train-seeds", type=int, default=12)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        for nm in ["full", "rand_nobridge"]:
            run_variant(nm, 6, 12, 3, 1)
        aggregate(); return
    if a.variant:
        run_variant(a.variant, a.targets, a.episodes, a.train_seeds, a.trials)
    if a.aggregate:
        aggregate()
    if not a.variant and not a.aggregate:
        ap.error("pass --variant, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
