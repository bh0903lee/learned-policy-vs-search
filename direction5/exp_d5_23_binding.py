"""
exp_d5_23 — binding-metric decomposition (dashboard §5.6-#6c): CONFIRM the r-binding hypothesis for P0's
"ΔR² grows with N" nuance, mechanistically linking Lemma 2 to the empirical amortization ceiling.

Hypothesis (260713_이론_명제.md §3): along the optimization walk, the WORST-scaled (binding) metric is the one
that must move. If, at larger N, assortativity r binds more often, and since Δr is an EXACT local function of
the four endpoint degrees (Lemma 2), local features predict Δ(worst) better when r binds → ΔR² rises with N.

Per (N, seed) we measure, along a random walk from the ⟨k⟩=6 warm-start toward WS targets:
  (1) binding-metric distribution = fraction of steps where each of {C,⟨ℓ⟩,Q,λ2,r} is argmax|scaled residual|.
  (2) conditional local-feature R²: fit [d_a,d_b,d_c,d_d, (d_a−d_c)(d_d−d_b)] → Δ(worst), SPLIT by whether r
      is the binding metric (r2_when_r vs r2_when_other) and overall (r2_all).
Confirmation = r_binding_frac ↑ with N, and r2_when_r ≫ r2_when_other.

Reuses base (SwapEnv/sample_candidates/apply_swap/make_spec/KEYS) and e37 targets. Pure diagnostic (no learning).

Run   : PY exp_d5_23_binding.py --seed 0 --N 200 --kbar 6
Smoke : PY exp_d5_23_binding.py --smoke
Agg   : PY exp_d5_23_binding.py --aggregate --tag binding
★R8   : parallel runs cap OMP_NUM_THREADS.
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d5_io

log = logging.getLogger("d5_23")
EXP = "exp_d5_23"
KEYS = base.KEYS                        # [clustering, avg_path_length, modularity, spectral_gap, assortativity]
SHORT = ["C", "L", "Q", "lam2", "r"]
R_IDX = KEYS.index("assortativity")     # =4


def _worst_bind(res):
    a = np.abs(np.asarray(res, float)); j = int(np.argmax(a)); return a[j], j


def _r2(F, D):
    if len(D) < 20:
        return float("nan")
    F = np.asarray(F, float); D = np.asarray(D, float)
    X = np.column_stack([F, np.ones(len(F))])
    beta, *_ = np.linalg.lstsq(X, D, rcond=None)
    pred = X @ beta
    ss_res = float(((D - pred) ** 2).sum()); ss_tot = float(((D - D.mean()) ** 2).sum()) + 1e-12
    return 1.0 - ss_res / ss_tot


def run(seed, N, kbar, n_targets, T, n_probe, tag):
    base.N_NODES = N; base.AVG_DEG = float(kbar)
    targets = e37.sample_targets(n_targets, seed=7000 + seed, kbar=kbar, N=N)
    rng = random.Random(seed * 17 + 1)
    tally = np.zeros(5)
    feats, deltas, binds = [], [], []
    t0 = time.time()
    for ti, tgt in enumerate(targets):
        spec = base.make_spec(tgt)
        env = base.SwapEnv(spec, forward_sweep=True)
        G, res = env.reset(seed * 131 + ti); G = G.copy(); n = G.number_of_nodes()
        cur, jb = _worst_bind(res)
        for _t in range(T):
            tally[jb] += 1
            cands = base.sample_candidates(G, n_probe)
            if not cands:
                break
            deg = dict(G.degree())
            for (a, b, c, d) in cands:
                base.apply_swap(G, (a, b, c, d)); e, _ = _worst_bind(env.residuals(G))
                base.apply_swap(G, (a, d, c, b))                       # revert
                feats.append([deg[a], deg[b], deg[c], deg[d], (deg[a] - deg[c]) * (deg[d] - deg[b])])
                deltas.append(e - cur); binds.append(jb)
            idx = rng.randrange(len(cands)); base.apply_swap(G, cands[idx])
            res = env.residuals(G); cur, jb = _worst_bind(res)
    tally = tally / max(tally.sum(), 1)
    F = np.array(feats); D = np.array(deltas); B = np.array(binds)
    mr = B == R_IDX
    row = dict(exp=EXP, tag=tag, seed=seed, N=N, kbar=kbar, n_pairs=len(D),
               r_binding_frac=round(float(tally[R_IDX]), 4),
               r2_all=round(_r2(F, D), 4),
               r2_when_r=round(_r2(F[mr], D[mr]), 4),
               r2_when_other=round(_r2(F[~mr], D[~mr]), 4),
               n_r=int(mr.sum()), n_other=int((~mr).sum()))
    for k, s in enumerate(SHORT):
        row[f"bind_{s}"] = round(float(tally[k]), 4)
    df = pd.DataFrame([row])
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_N{N}_k{kbar}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"[N{N} s{seed}] r-bind={row['r_binding_frac']} r2_all={row['r2_all']} "
             f"r2|r={row['r2_when_r']} r2|other={row['r2_when_other']} ({time.time()-t0:.0f}s, {len(D)} pairs)")
    return df


def aggregate(tag="binding"):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_N*_seed*.csv")))
    if not files:
        print(f"[aggregate] no files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    cols = ["r_binding_frac", "r2_all", "r2_when_r", "r2_when_other"] + [f"bind_{s}" for s in SHORT]
    summ = raw.groupby("N")[cols].agg(["mean", "std", "count"])
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv")
    print("=== binding-metric by N (mean over seeds) ===")
    m = raw.groupby("N")[["r_binding_frac", "r2_all", "r2_when_r", "r2_when_other"] + [f"bind_{s}" for s in SHORT]].mean()
    print(m.round(3).to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=200); ap.add_argument("--kbar", type=int, default=6)
    ap.add_argument("--n-targets", type=int, default=15)
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--n-probe", type=int, default=20)
    ap.add_argument("--tag", type=str, default="binding")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: N=80, n_targets=3, T=12, n_probe=10")
        df = run(0, 80, 6, n_targets=3, T=12, n_probe=10, tag="smoke")
        assert "r_binding_frac" in df.columns and df["n_pairs"].iloc[0] > 0, "smoke shape wrong"
        log.info("SMOKE OK"); return
    run(a.seed, a.N, a.kbar, a.n_targets, a.T, a.n_probe, a.tag)


if __name__ == "__main__":
    main()
