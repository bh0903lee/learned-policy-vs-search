"""
exp_d5_18 — P0 generalization: do the core findings hold across N and ⟨k⟩? (ICLR gap #1)

All prior results are at N=200, ⟨k⟩=6. Reviewers demand generalization. This measures the TWO core
quantities across a grid of (N, ⟨k⟩):
  (1) ΔR² = predictability of a swap's objective improvement from LOCAL features (the amortization-ceiling
      mechanism; exp_d0_diag). If ΔR² stays ≈0 across scales, the ceiling generalizes.
  (2) greedy vs random vs BC satisfaction across bands (the search-vs-learning gap). If greedy≫random≈BC
      persists, the reality-check generalizes.

Grid: (N,⟨k⟩) ∈ {(100,6),(200,6),(400,6),(200,4),(200,8)} — base + N-sweep + ⟨k⟩-sweep.
Uses parameterized make_spec(n_nodes,avg_degree) + d5_targets.sample_targets(N,kbar).

Usage: smoke: PY exp_d5_18_scale.py --smoke ; run: PY exp_d5_18_scale.py --seed 0 --tag scale
"""
import argparse, logging, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import d5_targets as dtg
import d0_common as d0
import d4_tightband as TB
import d5_io

log = logging.getLogger("d5_18")
EXP = "exp_d5_18"
BANDS = ["u1.0", "u0.6", "u0.4", "u0.3", "u0.2"]
GRID = [(100, 6), (200, 6), (400, 6), (200, 4), (200, 8)]   # (N, ⟨k⟩): base + N-sweep + ⟨k⟩-sweep
CAND = base.Ablation("sc", k_pe=0, frac_bridge=0.0)


def worst(res):
    return float(np.abs(np.asarray(res, np.float32)).max())


def delta_r2(spec, seed, T, n_probe):
    """ΔR²: fit local features -> swap-improvement Δ(worst-scaled), return R² (exp_d0_diag mechanism)."""
    env = base.SwapEnv(spec, forward_sweep=True)
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    rng = random.Random(seed * 13 + 1)
    feats, deltas = [], []
    cur = worst(res)
    for _t in range(T):
        cands = base.sample_candidates(G, n_probe)
        deg = dict(G.degree())
        for (a, b, c, d) in cands:
            base.apply_swap(G, (a, b, c, d)); e = worst(env.residuals(G))
            base.apply_swap(G, (a, d, c, b))            # revert
            feats.append([deg[a], deg[b], deg[c], deg[d],
                          deg[a] * deg[d] + deg[c] * deg[b] - deg[a] * deg[b] - deg[c] * deg[d]])
            deltas.append(e - cur)
        if not cands:
            break
        idx = rng.randrange(len(cands)); base.apply_swap(G, cands[idx]); cur = worst(env.residuals(G))
    if len(feats) < 30:
        return np.nan
    X = np.asarray(feats, float); y = np.asarray(deltas, float)
    if y.std() < 1e-9:
        return np.nan
    return round(float(LinearRegression().fit(X, y).score(X, y)), 4)


def traj_sat(method, spec, cfg, seed, greedy_k, bands):
    """random/greedy trajectory -> satisfaction per band (band-independent trajectory)."""
    tr = TB.run_traj(method, spec, cfg, seed, greedy_k=greedy_k)
    return {b: int(TB.sat_traj(tr, TB.get_band(b) if hasattr(TB, "get_band") else (np.full(5, float(b[1:]), np.float32), "worst"))) for b in bands}


def _band(b):
    return TB.BAND_DEFS[b] if b in TB.BAND_DEFS else (np.full(5, float(b[1:]), np.float32), "worst")


def run(seed, eval_targets, T, greedy_k, n_probe, tag, grid=None):
    grid = grid or GRID
    d5_io.save_manifest(EXP, tag, dict(seed=seed, eval_targets=eval_targets, T=T, greedy_k=greedy_k,
                                       grid=[list(g) for g in grid], bands=BANDS))
    cfg = d0.D0Config(encoder="gcn", pe="none")
    cfg.T = T
    rows = []
    t0 = time.time()
    for (N, kb) in grid:
        targets = dtg.sample_targets(eval_targets, 7000 + seed, source="ws", N=N, kbar=kb)
        r2s = []
        sat = {("random", b): 0 for b in BANDS}; sat.update({("greedy", b): 0 for b in BANDS})
        for ti, tp in enumerate(targets):
            spec = base.make_spec(tp, n_nodes=N, avg_degree=kb)
            r2 = delta_r2(spec, 7000 + seed + ti, min(T, 20), n_probe)
            if not np.isnan(r2):
                r2s.append(r2)
            for m in ("random", "greedy"):
                tr = TB.run_traj(m, spec, cfg, 7000 + seed + ti, greedy_k=greedy_k)
                for b in BANDS:
                    sat[(m, b)] += int(TB.sat_traj(tr, _band(b)))
        nT = len(targets)
        row = {**d5_io.meta_cols(EXP, tag, seed, N=N, kbar=kb, eval_targets=nT, T=T),
               "delta_r2": round(float(np.mean(r2s)), 4) if r2s else np.nan}
        for b in BANDS:
            row[f"random_{b}"] = round(100 * sat[("random", b)] / nT, 1)
            row[f"greedy_{b}"] = round(100 * sat[("greedy", b)] / nT, 1)
            row[f"gap_{b}"] = round(row[f"greedy_{b}"] - row[f"random_{b}"], 1)
        rows.append(row)
        log.info(f"[N={N} k={kb}] ΔR²={row['delta_r2']} greedy/random u0.4={row['greedy_u0.4']}/{row['random_u0.4']} "
                 f"({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag=""):
    import glob
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*.csv")))
    if not files:
        print("[aggregate] no files"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    agg = raw.groupby(["N", "kbar"]).agg(
        delta_r2=("delta_r2", "mean"),
        greedy_u04=("greedy_u0.4", "mean"), random_u04=("random_u0.4", "mean"),
        gap_u04=("gap_u0.4", "mean"), gap_u06=("gap_u0.6", "mean"), n_seeds=("seed", "nunique")).round(3)
    agg.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv")
    print("\n=== core findings across (N, ⟨k⟩): does ΔR²≈0 and greedy≫random persist? ===")
    print(agg.to_string())
    return agg


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-targets", type=int, default=15)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--n-probe", type=int, default=12)
    ap.add_argument("--tag", type=str, default="scale")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: grid=[(100,6),(200,4)], targets 2, T=15")
        df = run(0, 2, 15, 4, 6, "smoke", grid=[(100, 6), (200, 4)])
        assert "delta_r2" in df.columns and len(df) == 2
        aggregate("smoke"); log.info("SMOKE OK"); return
    run(a.seed, a.eval_targets, a.T, a.greedy_k, a.n_probe, a.tag)


if __name__ == "__main__":
    main()
