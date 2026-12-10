"""
exp-d1-2 (direction1): feasibility-guided generation prototype + Cheeger projection.

From the deterministic warm start, gradient-descend the differentiable surrogate
residual toward each target, discretize, and measure the EXACT five-constraint
satisfaction. Compare guidance-only vs guidance + Cheeger projection (which pulls
lambda_2 back under 1 - 2 Q(S)), especially in the high-lambda_2 region where the
deterministic pipeline struggles. Also report per-descriptor achieved error and
connectivity.

This tests the core Direction-1 claim: can differentiable feasibility guidance hit a
continuous descriptor vector, and does the Cheeger bound help as an active
projection?

Usage
-----
    python direction1/exp_d1_2_guidance.py --smoke
    python direction1/exp_d1_2_guidance.py --targets 60 --steps 150 --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "poc"))
import numpy as np, pandas as pd
import d1_generate as G
import d1_surrogates as S
sys.path.insert(0, str(Path(__file__).parent.parent / "poc"))
import exp37_random300_learned_vs_fixed as e37
import exp30_ablation as base

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING)
log = logging.getLogger("d1-2")
RESULTS = Path(__file__).parent / "results"; RESULTS.mkdir(exist_ok=True)
KEYS = base.KEYS


def run(n_targets, steps, lr, seed):
    targets = e37.sample_targets(n_targets, seed=seed)
    rows = []
    for ti, t in enumerate(targets):
        Gw = G._largest_cc(G.warm_start_graph(t, seed * 1000 + ti))  # shared warm start
        for proj in (False, True):
            Gd, res, conn = G.guided_swap_generate(t, seed * 1000 + ti, steps=steps,
                                                   cheeger_proj=proj, G0=Gw)
            rows.append({"target": ti, "proj": int(proj), "connected": int(conn),
                         "sat": int(G.satisfied(res, connected=conn)),
                         **{f"absres_{k}": round(abs(res[k]), 3) for k in KEYS},
                         "t_l2": round(t["spectral_gap"], 3)})
        if (ti + 1) % 10 == 0:
            log.info(f"  {ti+1}/{n_targets} done")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"exp_d1_2_raw_seed{seed}.csv", index=False)
    return df


def aggregate():
    files = sorted(glob.glob(str(RESULTS / "exp_d1_2_raw_seed*.csv")))
    if not files:
        log.error("no results"); return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(RESULTS / "exp_d1_2_raw.csv", index=False)
    log.info("\n" + "=" * 60)
    log.info(f"exp-d1-2 guidance ({len(df)//2} targets)")
    log.info("=" * 60)
    for proj in (0, 1):
        s = df[df.proj == proj]
        tag = "guidance+Cheeger" if proj else "guidance only"
        hi = s[s.t_l2 >= 0.18]
        log.info(f"  {tag:<18} sat={100*s['sat'].mean():5.1f}%  conn={100*s['connected'].mean():5.1f}%"
                 f"  (high-l2 sat={100*hi['sat'].mean() if len(hi) else 0:.1f}%)")
    # per-descriptor mean abs residual
    s0 = df[df.proj == 0]
    log.info("  mean |res| (guidance only): " +
             ", ".join(f"{k[:4]}={s0[f'absres_{k}'].mean():.2f}" for k in KEYS))
    pd.DataFrame([
        {"variant": ("guidance+Cheeger" if p else "guidance"),
         "sat": round(100 * df[df.proj == p]["sat"].mean(), 1),
         "connected": round(100 * df[df.proj == p]["connected"].mean(), 1)}
        for p in (0, 1)]).to_csv(RESULTS / "exp_d1_2_summary.csv", index=False)
    log.info("  saved exp_d1_2_{summary,raw}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, default=40)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.targets = 3; a.steps = 20
    log.info(f"device={S.DEV}")
    run(a.targets, a.steps, a.lr, a.seed)
    if a.aggregate or a.smoke:
        aggregate()


if __name__ == "__main__":
    main()
