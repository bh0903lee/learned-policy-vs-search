"""
exp_d5_24 — divergent-paradigm methods on the unified grid (dashboard §5.6 opt-a).

GFlowNet and surrogate-MPC do NOT fit the swap-trajectory roller of exp_d5_13 (different generators), so the
10-seed unified bench omitted them. This runs BOTH on the SAME held-out eval targets (e37 seed 7000+s) and the
same band definitions (TB.BAND_DEFS), giving an apples-to-apples "divergent paradigm" row for the paper —
reviewer-proofing the "no learning beats greedy" claim (both already lost in their dedicated runs).

Both methods are band-specific by design (band-scaled reward / band-aware planning), so we train/plan PER band
(their native protocol), unlike the train-once learned methods. Bands = [u0.6, u0.4, u0.3] (the informative
mid-tight region). random/greedy references recomputed here on the same targets.

Reuses: exp_d4_4_gflownet_tight (GFlowNet train/gfn_sat) + exp_d5_5_surrogate_mpc (calibrate/run_sur_traj) +
d4_tightband (bands/run_traj/sat_traj). No re-implementation.

Run   : PY exp_d5_24_divergent.py --seed 0 --methods gflownet,mpc
Smoke : PY exp_d5_24_divergent.py --smoke
Agg   : PY exp_d5_24_divergent.py --aggregate --tag div
★R8   : parallel runs cap OMP_NUM_THREADS.
"""
import argparse, glob, logging, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d0_common as d0
import d4_tightband as TB
import d5_io
import exp_d4_4_gflownet_tight as GFN      # GFlowNet: train(targets,episodes,T,band,seed), gfn_sat(pol,target,T,band,seed,K)
import exp_d5_5_surrogate_mpc as MPC        # MPC: calibrate(seeds,n,greedy_k), run_sur_traj(spec,cfg,seed,band,cal,depth,width,k_expand,greedy_k)

log = logging.getLogger("d5_24")
EXP = "exp_d5_24"
BANDS = ["u0.6", "u0.4", "u0.3"]


def run(seed, methods, n_eval, train_targets, gfn_episodes, gfn_T, mpc_depth, mpc_width, k_expand,
        greedy_k, calib_graphs, tag):
    cfg = d0.D0Config(encoder="gcn", pe="none", lookahead=False)
    ttargets = e37.sample_targets(train_targets, seed=1000 + seed)     # GFlowNet training targets
    etargets = e37.sample_targets(n_eval, seed=7000 + seed)            # ★same held-out targets as exp_d5_13/19
    especs = [base.make_spec(t) for t in etargets]
    nT = len(etargets)
    cal = None
    if "mpc" in methods:
        a, b, r2 = MPC.calibrate([seed], calib_graphs, greedy_k); cal = (a, b)
        log.info(f"[s{seed}] MPC calibration R² = {[round(float(x),2) for x in r2]}")
    rows, t0 = [], time.time()
    for bname in BANDS:
        band = TB.BAND_DEFS[bname]
        row = dict(exp=EXP, tag=tag, seed=seed, band=bname)
        # references on the same targets/band
        sd0 = 50_000 + seed * 1000
        row["random"] = round(100 * np.mean([TB.sat_traj(TB.run_traj("random", sp, cfg, sd0 + ti), band)
                                             for ti, sp in enumerate(especs)]), 1)
        row["greedy"] = round(100 * np.mean([TB.sat_traj(TB.run_traj("greedy", sp, cfg, sd0 + ti, greedy_k=greedy_k), band)
                                             for ti, sp in enumerate(especs)]), 1)
        if "gflownet" in methods:
            pol = GFN.train(ttargets, gfn_episodes, gfn_T, band, seed)                 # band-specific training
            row["gflownet"] = round(float(np.mean([GFN.gfn_sat(pol, t, gfn_T, band, sd0 + ti)
                                                   for ti, t in enumerate(etargets)])), 1)
        if "mpc" in methods:
            row["mpc"] = round(100 * np.mean([TB.sat_traj(
                MPC.run_sur_traj(sp, cfg, sd0 + ti, band, cal, mpc_depth, mpc_width, k_expand, greedy_k), band)
                for ti, sp in enumerate(especs)]), 1)
        rows.append(row)
        extra = " ".join(f"{m}={row.get(m)}" for m in ("gflownet", "mpc") if m in row)
        log.info(f"[s{seed}] {bname}: random={row['random']} greedy={row['greedy']} {extra} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag="div"):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*.csv")))
    if not files:
        print(f"[aggregate] no files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    cols = [c for c in ["random", "gflownet", "mpc", "greedy"] if c in raw.columns]
    m = raw.groupby("band", sort=False)[cols].agg(["mean", "std", "count"])
    m.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv")
    print(f"=== divergent methods (mean over {raw['seed'].nunique()} seeds), same held-out targets ===")
    print(raw.groupby("band", sort=False)[cols].mean().round(1).to_string())
    print("\n(vs greedy: negative = below greedy = loses)")
    return m


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", type=str, default="gflownet,mpc")
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--train-targets", type=int, default=12)
    ap.add_argument("--gfn-episodes", type=int, default=600)
    ap.add_argument("--gfn-T", type=int, default=50)
    ap.add_argument("--mpc-depth", type=int, default=3)
    ap.add_argument("--mpc-width", type=int, default=4)
    ap.add_argument("--k-expand", type=int, default=6)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--calib-graphs", type=int, default=60)
    ap.add_argument("--tag", type=str, default="div")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: methods=[gflownet,mpc], 1 band(u0.4), n_eval=3, gfn_episodes=30, calib=18")
        global BANDS
        BANDS = ["u0.4"]
        df = run(0, ["gflownet", "mpc"], n_eval=3, train_targets=4, gfn_episodes=30, gfn_T=20,
                 mpc_depth=2, mpc_width=3, k_expand=4, greedy_k=4, calib_graphs=18, tag="smoke")
        assert "gflownet" in df.columns and "mpc" in df.columns, "smoke: methods missing"
        log.info("SMOKE OK"); return
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    run(a.seed, methods, a.n_eval, a.train_targets, a.gfn_episodes, a.gfn_T, a.mpc_depth, a.mpc_width,
        a.k_expand, a.greedy_k, a.calib_graphs, a.tag)


if __name__ == "__main__":
    main()
