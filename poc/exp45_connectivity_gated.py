"""
Experiment 45 (correctness): connectivity-gated re-evaluation.

A reviewer noted that degree-preserving swaps can DISCONNECT the graph, and that
metrics.py then computes avg_path_length on the largest connected component and
spectral_gap = 0, with no connectivity check in the satisfaction criterion. A
diagnostic found ~2.5% of random/learned swap outputs disconnect, and some of those
were counted as "satisfied" (small target lambda_2 accepts lambda_2=0; LCC APL can
pass) -- a genuine mis-count. The deterministic fixed schedule stayed connected
(0%).

This experiment re-scores fixed / learned / random+early-stop on random feasible
targets with a CONNECTIVITY-GATED satisfaction criterion (a graph counts as
satisfied only if all five residuals are within tolerance AND the graph is
connected), and reports both the raw and gated satisfaction so the correction is
transparent. We do not modify metrics.py or exp30 (reproducibility); the gate is
applied locally in this file.

Usage
-----
    python poc/exp45_connectivity_gated.py --smoke
    python poc/exp45_connectivity_gated.py --seeds 0 1 2 --targets 100 \
        --episodes 500 --aggregate > poc/results/exp45_log.txt 2>&1
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy import stats
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp45")
logging.getLogger("chdgn").setLevel(logging.WARNING)
RESULTS_DIR = base.RESULTS_DIR


def eval_gated_swap(abl, policy, spec, n_trials, seed0):
    """Swap eval returning (raw_sat, gated_sat, disconnected) fractions."""
    env = base.SwapEnv(spec, forward_sweep=abl.forward_sweep)
    raw = gated = disc = 0
    for t in range(n_trials):
        G, res = env.reset(seed0 + t); G = G.copy(); n = G.number_of_nodes()
        for _ in range(base.T_SWAPS):
            cands, pe = base.candidates_for(G, n, abl)
            if not cands:
                break
            if abl.learned:
                with torch.no_grad():
                    X = torch.tensor(base.node_features_pe(G, n, abl.k_pe, sign_flip=False, pe=pe),
                                     device=base.DEVICE)
                    h = policy.encode(base.norm_adj(G, n), X)
                    sc = policy.score(h, torch.tensor(cands, device=base.DEVICE).long(),
                                      torch.tensor(res, device=base.DEVICE))
                    idx = int(sc.argmax().item())
            else:
                idx = random.randrange(len(cands))
            base.apply_swap(G, cands[idx]); res = env.residuals(G)
            if np.all(np.abs(res) <= 1.0):
                break
        ok = bool(np.all(np.abs(res) <= 1.0))
        conn = nx.is_connected(G)
        raw += ok; disc += (not conn); gated += (ok and conn)
    return raw / n_trials * 100, gated / n_trials * 100, disc / n_trials * 100


def eval_gated_fixed(spec, n_trials, seed0):
    raw = gated = disc = 0
    for t in range(n_trials):
        random.seed(seed0 + t); np.random.seed(seed0 + t)
        G = base.CHDGN(spec, n_passes=5, verbose=False, stage_configs=base.STAGE_CFG).generate()
        m = base.compute_metrics(G, base.KEYS)
        res = np.array([(m[k] - spec.scalar_targets[k]) / base.TOL[k] for k in base.KEYS])
        ok = bool(np.all(np.abs(res) <= 1.0)); conn = nx.is_connected(G)
        raw += ok; disc += (not conn); gated += (ok and conn)
    return raw / n_trials * 100, gated / n_trials * 100, disc / n_trials * 100


def run_seed(seed, n_targets, n_episodes, n_train_seeds, n_trials):
    out = RESULTS_DIR / f"exp45_raw_seed{seed}.csv"
    if out.exists() and len(pd.read_csv(out)) >= n_targets:
        logger.info(f"[seed {seed}] complete"); return
    full = base.Ablation("full"); rand = base.Ablation("r", learned=False, frac_bridge=0.0)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    logger.info(f"[seed {seed}] training full policy ...")
    policy = base.train(full, n_episodes=n_episodes, n_train_seeds=n_train_seeds, seed0=seed * 1000)
    targets = e37.sample_targets(n_targets, seed)
    s0 = 1_200_000 + seed * 1000
    rows = []
    for ti, tgt in enumerate(targets):
        spec = base.make_spec(tgt)
        fr, fg, fd = eval_gated_fixed(spec, n_trials, s0 + ti)
        lr, lg, ld = eval_gated_swap(full, policy, spec, n_trials, s0 + ti)
        rr, rg, rd = eval_gated_swap(rand, None, spec, n_trials, s0 + ti)
        rows.append({"seed": seed, "target": ti,
                     "fixed_raw": fr, "fixed_gated": fg, "fixed_disc": fd,
                     "learned_raw": lr, "learned_gated": lg, "learned_disc": ld,
                     "rand_raw": rr, "rand_gated": rg, "rand_disc": rd})
        if (ti + 1) % 20 == 0 or ti == len(targets) - 1:
            pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.info(f"[seed {seed}] DONE -> {out.name}")


def _ci(v):
    a = np.asarray(v, float); n = len(a)
    if n < 2: return (float(a.mean()) if n else float("nan")), 0.0
    return float(a.mean()), float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n))


def aggregate():
    files = sorted(glob.glob(str(RESULTS_DIR / "exp45_raw_seed*.csv")))
    if not files:
        logger.error("no exp45_raw_seed*.csv"); return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(RESULTS_DIR / "exp45_gated_raw.csv", index=False)
    rows = []
    for meth in ["fixed", "learned", "rand"]:
        rm, rh = _ci(raw[f"{meth}_raw"]); gm, gh = _ci(raw[f"{meth}_gated"])
        dm, _ = _ci(raw[f"{meth}_disc"])
        rows.append({"method": meth, "n": len(raw),
                     "raw_sat": round(rm, 1), "raw_ci": round(rh, 1),
                     "gated_sat": round(gm, 1), "gated_ci": round(gh, 1),
                     "correction": round(gm - rm, 1), "disconnected_pct": round(dm, 1)})
    sdf = pd.DataFrame(rows); sdf.to_csv(RESULTS_DIR / "exp45_gated_summary.csv", index=False)
    logger.info("\n" + "=" * 72)
    logger.info(f"FINAL exp45 -- connectivity-gated satisfaction ({len(raw)} targets)")
    logger.info("=" * 72)
    logger.info(f"  {'method':<9}{'raw':>14}{'gated':>14}{'correction':>12}{'disc%':>8}")
    for r in rows:
        logger.info(f"  {r['method']:<9}{r['raw_sat']:>7.1f}+/-{r['raw_ci']:<4.1f}"
                    f"{r['gated_sat']:>7.1f}+/-{r['gated_ci']:<4.1f}"
                    f"{r['correction']:>+11.1f}{r['disconnected_pct']:>8.1f}")
    # gated paired tests
    for a, b in [("learned_gated", "fixed_gated"), ("rand_gated", "fixed_gated"),
                 ("learned_gated", "rand_gated")]:
        d = raw[a].values - raw[b].values; m, h = _ci(d)
        _, p = stats.ttest_rel(raw[a], raw[b]) if len(raw) > 1 else (np.nan, np.nan)
        logger.info(f"  gated {a.split('_')[0]} - {b.split('_')[0]}: {m:+.1f}+/-{h:.1f} p={p:.4f}")
    logger.info("Done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[])
    ap.add_argument("--targets", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--train-seeds", type=int, default=12)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        run_seed(0, 6, 12, 3, 2); aggregate(); return
    for s in a.seeds:
        run_seed(s, a.targets, a.episodes, a.train_seeds, a.trials)
    if a.aggregate:
        aggregate()
    if not a.seeds and not a.aggregate:
        ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
