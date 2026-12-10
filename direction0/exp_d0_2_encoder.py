"""
exp-d0-2 (direction0): does a stronger / more global GNN encoder help the learned
scorer? Compares learned policies with encoder in {GCN, GIN, GAT} and PE in
{Fiedler, RWPE}, against fixed / random / greedy.

Usage
-----
    python direction0/exp_d0_2_encoder.py --smoke
    python direction0/exp_d0_2_encoder.py --seeds 0 1 2 --episodes 400 --aggregate
"""
import argparse, glob, logging, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd, torch
import d0_common as d0

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING)
log = logging.getLogger("d0-2"); R = d0.RESULTS_DIR
VARIANTS = {
    "gcn_fiedler": d0.D0Config(encoder="gcn", pe="fiedler"),
    "gin_fiedler": d0.D0Config(encoder="gin", pe="fiedler"),
    "gat_fiedler": d0.D0Config(encoder="gat", pe="fiedler"),
    "gin_rwpe":    d0.D0Config(encoder="gin", pe="rwpe"),
}
LABELS = ["fixed", "random", "greedy"] + list(VARIANTS)


def run_seed(seed, n_train, n_test, episodes, greedy_k, n_trials):
    out = R / f"exp_d0_2_seed{seed}.csv"
    if out.exists() and len(pd.read_csv(out)) >= n_test:
        log.info(f"[seed {seed}] done"); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train_t = d0.sample_targets(n_train, seed=10_000 + seed)
    test_t = d0.sample_targets(n_test, seed=20_000 + seed)
    variants = [
        {"label": "fixed", "kind": "fixed", "cfg": VARIANTS["gcn_fiedler"]},
        {"label": "random", "kind": "random", "cfg": VARIANTS["gcn_fiedler"]},
        {"label": "greedy", "kind": "greedy", "cfg": VARIANTS["gcn_fiedler"]},
    ]
    for name, cfg in VARIANTS.items():
        log.info(f"[seed {seed}] training {name} ...")
        torch.manual_seed(seed)
        p = d0.train(cfg, train_t, episodes, seed0=seed * 1000)
        variants.append({"label": name, "kind": "learned", "cfg": cfg, "policy": p})
    rows = d0.evaluate_variants(variants, test_t, seed0=1_320_000 + seed * 1000,
                               n_trials=n_trials, greedy_k=greedy_k)
    for r in rows:
        r["seed"] = seed
    pd.DataFrame(rows).to_csv(out, index=False); log.info(f"[seed {seed}] DONE")


def aggregate():
    files = sorted(glob.glob(str(R / "exp_d0_2_seed*.csv")))
    if not files:
        log.error("no results"); return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(R / "exp_d0_2_raw.csv", index=False)
    summ, _ = d0.summarize(raw.to_dict("records"), LABELS, baseline="random")
    pd.DataFrame(summ).to_csv(R / "exp_d0_2_summary.csv", index=False)
    d0.log_summary("exp-d0-2 encoder", summ, baseline="random")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--train-targets", type=int, default=40)
    ap.add_argument("--test-targets", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        run_seed(0, 3, 3, 6, 4, 1); aggregate(); return
    for s in a.seeds:
        run_seed(s, a.train_targets, a.test_targets, a.episodes, a.greedy_k, a.trials)
    if a.aggregate:
        aggregate()
    if not a.seeds and not a.aggregate:
        ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
