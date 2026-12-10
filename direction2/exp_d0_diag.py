"""
exp-d0-diag (direction2, 260704 §A.3): WHY does random win? Quantify the residual
landscape so the negative result becomes a principled claim.

For random targets, from the deterministic warm start, at each swap step measure:
  (1) improving-move density rho = fraction of K candidate swaps that reduce the
      worst normalized residual max_k|rho_k| (if rho is high, random makes progress
      easily -> no need for a smart policy);
  (2) steps-to-satisfaction (how short the horizon is);
  (3) predictability: fit a cheap linear predictor of a swap's true Delta(max-res)
      from the same features a policy would see (4 endpoint degrees + soft deltas),
      report R^2. Low R^2 => a swap's effect is hard to PREDICT (so learning can't
      beat direct evaluation = greedy).
High rho + short horizon + low predictability  ==>  learning has no structural
headroom over random/greedy (supports the paper's negative-as-principle).

Reuses direction0/d0_common + base. Usage:
    python direction2/exp_d0_diag.py --smoke
    python direction2/exp_d0_diag.py --seeds 0 1 2 --targets 80 --aggregate
"""
import argparse, glob, logging, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent / "poc"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
import exp30_ablation as base
import d0_common as d0

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d0-diag")
R = Path(__file__).parent / "results"; R.mkdir(exist_ok=True)
KEYS = base.KEYS; TOL = base.TOL


def maxres(env, G):
    return float(np.max(np.abs(env.residuals(G))))


def diag_one(spec, seed, T, sample_cap=12):
    """Random-swap trajectory; collect rho, steps-to-sat, and (feature, Delta) pairs."""
    abl = base.Ablation("diag", k_pe=6, frac_bridge=0.5)
    env = base.SwapEnv(spec); G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    random.seed(seed)
    rhos, feats, deltas = [], [], []
    steps_to_sat = None
    cur = maxres(env, G)
    for t in range(T):
        cands, _ = base.candidates_for(G, n, abl)
        if not cands:
            break
        # measure improving density + collect (feature, delta) on a capped sample
        pool = cands if len(cands) <= sample_cap else random.sample(cands, sample_cap)
        impro11 = 0
        deg = dict(G.degree())
        for (a, b, c, d) in pool:
            base.apply_swap(G, (a, b, c, d)); e = maxres(env, G)
            base.apply_swap(G, (a, d, c, b))
            delta = e - cur                      # <0 = improving
            impro11 += (delta < -1e-9)
            # features a policy could see: 4 endpoint degrees + degree-product change
            feats.append([deg[a], deg[b], deg[c], deg[d],
                          deg[a]*deg[d]+deg[c]*deg[b]-deg[a]*deg[b]-deg[c]*deg[d]])
            deltas.append(delta)
        rhos.append(impro11 / len(pool))
        # take a random step (random policy)
        idx = random.randrange(len(cands)); base.apply_swap(G, cands[idx]); cur = maxres(env, G)
        if steps_to_sat is None and np.all(np.abs(env.residuals(G)) <= 1.0):
            steps_to_sat = t + 1
    return rhos, feats, deltas, steps_to_sat


def run_seed(seed, n_targets, T):
    out = R / f"exp_d0_diag_seed{seed}.csv"
    if out.exists() and len(pd.read_csv(out)) >= n_targets:
        log.info(f"[seed {seed}] done"); return
    targets = d0.sample_targets(n_targets, seed=30_000 + seed)
    rows = []; allF, allD = [], []
    for ti, t in enumerate(targets):
        rhos, feats, deltas, sts = diag_one(base.make_spec(t), 1_500_000 + seed*1000 + ti, T)
        allF += feats; allD += deltas
        rows.append({"seed": seed, "target": ti,
                     "rho_mean": round(float(np.mean(rhos)), 3) if rhos else np.nan,
                     "rho_first": round(rhos[0], 3) if rhos else np.nan,
                     "steps_to_sat": sts if sts is not None else -1})
        if (ti+1) % 20 == 0:
            pd.DataFrame(rows).to_csv(out, index=False); log.info(f"[seed {seed}] {ti+1}/{n_targets}")
    # predictability R^2 across all collected (feature, delta)
    r2 = np.nan
    if len(allF) > 50:
        X = np.asarray(allF); y = np.asarray(allD)
        r2 = round(float(LinearRegression().fit(X, y).score(X, y)), 3)
    for rrow in rows:
        rrow["deltapred_r2"] = r2
    pd.DataFrame(rows).to_csv(out, index=False); log.info(f"[seed {seed}] DONE  deltapred_R2={r2}")


def aggregate():
    fs = sorted(glob.glob(str(R / "exp_d0_diag_seed*.csv")))
    if not fs: log.error("no results"); return
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); df.to_csv(R / "exp_d0_diag_raw.csv", index=False)
    sat = df[df.steps_to_sat >= 0]
    log.info("\n" + "=" * 60)
    log.info(f"exp-d0-diag: residual-landscape diagnostics ({len(df)} targets)")
    log.info("=" * 60)
    log.info(f"  improving-move density rho: mean={df['rho_mean'].mean():.3f}  first-step={df['rho_first'].mean():.3f}")
    log.info(f"  steps-to-satisfaction: reached {100*len(sat)/len(df):.0f}% of targets, median={sat['steps_to_sat'].median():.0f} steps")
    log.info(f"  Delta(max-res) predictability from features: R^2={df['deltapred_r2'].dropna().mean():.3f}")
    log.info("  해석: rho 높음+horizon 짧음+R^2 낮음 => 학습이 random/greedy 이길 구조적 여지 없음.")
    pd.DataFrame([{"rho_mean": round(df['rho_mean'].mean(),3), "rho_first": round(df['rho_first'].mean(),3),
                   "sat_frac": round(len(sat)/len(df),3), "steps_median": float(sat['steps_to_sat'].median()) if len(sat) else np.nan,
                   "deltapred_r2": round(df['deltapred_r2'].dropna().mean(),3)}]).to_csv(R/"exp_d0_diag_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[]); ap.add_argument("--targets", type=int, default=80)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke: run_seed(0, 3, 15); aggregate(); return
    for s in a.seeds: run_seed(s, a.targets, a.T)
    if a.aggregate: aggregate()
    if not a.seeds and not a.aggregate: ap.error("pass --seeds, --aggregate, or --smoke")


if __name__ == "__main__":
    main()
