"""
exp-d0-5 (direction0): does a broader / curriculum training-target distribution fix
the out-of-distribution collapse (exp37/41 showed A-E training and 40-random
retraining both fail)? Trains the same GCN policy on:
  scenarios  : the 5 curated scenarios A-E
  random_sm  : n_train random feasible targets
  random_lg  : 4x n_train random feasible targets
  curriculum : random targets ordered easy->hard (by target lambda_2)
and evaluates all on the SAME held-out random test targets, against fixed / random.

Usage
-----
    python direction0/exp_d0_5_distribution.py --smoke
    python direction0/exp_d0_5_distribution.py --seeds 0 1 2 --episodes 400 --aggregate
"""
import argparse, glob, logging, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd, torch
import d0_common as d0

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING)
log = logging.getLogger("d0-5"); R = d0.RESULTS_DIR
LABELS = ["fixed", "random", "scenarios", "random_sm", "random_lg", "curriculum"]


def scenario_targets():
    import exp30_ablation as base
    return [dict(base.SCENARIOS[k]) for k in base.SCENARIOS]


def run_seed(seed, n_train, n_test, episodes, n_trials):
    out = R / f"exp_d0_5_seed{seed}.csv"
    if out.exists() and len(pd.read_csv(out)) >= n_test:
        log.info(f"[seed {seed}] done"); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cfg = d0.D0Config(encoder="gcn")
    test_t = d0.sample_targets(n_test, seed=20_000 + seed)
    rnd_sm = d0.sample_targets(n_train, seed=10_000 + seed)
    rnd_lg = d0.sample_targets(4 * n_train, seed=11_000 + seed)
    curric = sorted(rnd_lg, key=lambda t: t["spectral_gap"])   # easy(low l2)->hard
    train_sets = {"scenarios": scenario_targets(), "random_sm": rnd_sm,
                  "random_lg": rnd_lg, "curriculum": curric}
    variants = [
        {"label": "fixed", "kind": "fixed", "cfg": cfg},
        {"label": "random", "kind": "random", "cfg": cfg},
    ]
    for name, tset in train_sets.items():
        log.info(f"[seed {seed}] training on {name} ({len(tset)} targets) ...")
        torch.manual_seed(seed)
        p = d0.train(cfg, tset, episodes, seed0=seed * 1000)
        variants.append({"label": name, "kind": "learned", "cfg": cfg, "policy": p})
    rows = d0.evaluate_variants(variants, test_t, seed0=1_350_000 + seed * 1000,
                               n_trials=n_trials, greedy_k=None)
    for r in rows:
        r["seed"] = seed
    pd.DataFrame(rows).to_csv(out, index=False); log.info(f"[seed {seed}] DONE")


def aggregate():
    files = sorted(glob.glob(str(R / "exp_d0_5_seed*.csv")))
    if not files:
        log.error("no results"); return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(R / "exp_d0_5_raw.csv", index=False)
    summ, _ = d0.summarize(raw.to_dict("records"), LABELS, baseline="random")
    pd.DataFrame(summ).to_csv(R / "exp_d0_5_summary.csv", index=False)
    d0.log_summary("exp-d0-5 train distribution", summ, baseline="random")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--train-targets", type=int, default=40)
    ap.add_argument("--test-targets", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        run_seed(0, 3, 3, 6, 1); aggregate(); return
    for s in a.seeds:
        run_seed(s, a.train_targets, a.test_targets, a.episodes, a.trials)
    if a.aggregate:
        aggregate()
    if not a.seeds and not a.aggregate:
        ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
