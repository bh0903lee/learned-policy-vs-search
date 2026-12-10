"""
exp_d5_11 — E2: LEARNED generator (residual-free amortized policy) for Paper B (path ④).

Paper B claim: a learned policy generates 5-metric hard-constraint graphs reaching the constraint in
FEWER rewiring steps than MCMC samplers (E1: mh/sa/random), and — crucially — at a per-step cost of ONE
GNN forward pass (residual-free amortized scorer, d5_6: ~15ms) instead of a metric evaluation (~109ms),
so it is cheap like a sampler yet (hopefully) directed like greedy.

This is the go–no-go experiment. E1 (exp_d5_10) measured the samplers; here we measure the learned policy
on the SAME reframed episode ("reach the worst-scaled band") and the SAME energy E(G)=max_k|res_k|, so the
T-to-satisfy numbers are directly comparable to exp_d5_10_e1_summary.csv.

Method (heavy reuse):
  - TRAIN: d4_tightband.train_band — potential-shaped REINFORCE/PPO with SOLVE_BONUS on band entry +
    STEP_COST penalty = exactly the DMGG-style "reach constraint, minimize T" episode. pe=fiedler (global
    spectral features — S4 showed these are what let a learned policy beat random). Train at the
    peak-headroom band (u0.3, where E1's greedy−mh gap ~+40pp).
  - EVAL: d4_tightband.run_traj(method="learned") — deterministic argmax rollout, residual-free policy
    decision each step. Returns the residual trajectory; first-hitting-time per band gives T-to-satisfy
    for ALL 12 bands from one rollout (band-independent trajectory).

Comparison vs E1: sat_rate and T_steps per band. Per-step method cost: learned = 1 GNN forward (~15ms) vs
mh = 1 metric-eval (~109ms) vs greedy = K metric-evals. So even matching mh's sat_rate is a wall-clock win;
beating mh's sat_rate at tight bands is the full Paper B result.

Reproducibility (실험가이드2): torch seed fixed inside train_band via cfg/seed [R1]; mean±sd±se over
seeds×targets [R2]; aggregate side-effect-free [R4]; log to file [R6]; d5_io CSV + manifest.

Usage:
  smoke : PY exp_d5_11_learned_generator.py --smoke
  run   : PY exp_d5_11_learned_generator.py --seed 0 --episodes 300 --train-band u0.3 --tag e2
  agg   : PY -c "import sys;sys.path.insert(0,'direction5');import exp_d5_11_learned_generator as m;m.aggregate('e2')"
"""
import argparse, glob, logging, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d5_targets as dtg                            # pluggable target sources
import d0_common as d0
TARGET_SOURCE = "ws"                                # set via --target-source
import d4_tightband as TB
import d5_io

log = logging.getLogger("d5_11")

EXP = "exp_d5_11"
BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]


def get_band(bname):
    if bname in TB.BAND_DEFS:
        return TB.BAND_DEFS[bname]
    return (np.full(5, float(bname[1:]), np.float32), "worst")


def fht_from_traj(traj, band):
    """First-hitting-time (steps, satisfied[0/1]) for a band, from a residual trajectory."""
    bd = get_band(band)
    for i, r in enumerate(traj):
        if TB.sat_band(r, bd):
            return i, 1
    return len(traj) - 1, 0


def make_cfg(rl, eval_T):
    """D0Config for the learned generator: fiedler PE (global features), residual-free scorer.
    eval_T = rollout budget at eval (larger than training T so tight bands are reachable)."""
    cfg = d0.D0Config(encoder="gcn", pe="fiedler", k_pe=6, emb=32, rl=rl, frac_bridge=0.5, gamma=0.97, lr=1e-3)
    cfg.T = eval_T
    return cfg


def run(seed, train_targets, eval_targets, episodes, train_band, rl, eval_T, tag):
    torch.manual_seed(seed)                       # [R1] fix net init
    np.random.seed(seed)
    d5_io.save_manifest(EXP, tag, dict(seed=seed, train_targets=train_targets, eval_targets=eval_targets,
                                       episodes=episodes, train_band=train_band, rl=rl, eval_T=eval_T,
                                       pe="fiedler", bands=BANDS))
    ttargets = dtg.sample_targets(train_targets, 1000 + seed, source=TARGET_SOURCE)   # train (seed 1000+s)
    etargets = dtg.sample_targets(eval_targets, 7000 + seed, source=TARGET_SOURCE)    # held-out (7000+s, == E1)
    cfg = make_cfg(rl, eval_T)
    bd = get_band(train_band)
    t0 = time.time()
    # TRAIN policy on the peak-headroom band (DMGG-style reach-constraint episode)
    train_cfg = make_cfg(rl, base.T_SWAPS)        # training uses the standard episode length
    policy = TB.train_band(train_cfg, ttargets, episodes, seed0=1000 + seed, band=bd)
    d5_io.save_checkpoint(policy, EXP, tag, seed, train_band,
                          meta=dict(episodes=episodes, rl=rl, train_band=train_band))
    log.info(f"[seed{seed}] trained ({episodes} eps, {time.time()-t0:.0f}s). evaluating T-to-satisfy...")
    # EVAL: deterministic argmax rollout, residual-free; one trajectory -> all bands via fht
    rows = []
    for ti, tp in enumerate(etargets):
        spec = base.make_spec(tp)
        traj = TB.run_traj("learned", spec, cfg, 7000 + seed + ti, policy=policy)   # residual trajectory
        for b in BANDS:
            st, sat = fht_from_traj(traj, b)
            rows.append({**d5_io.meta_cols(EXP, tag, seed, band=b, sampler="learned", target=ti,
                                           episodes=episodes, train_band=train_band, rl=rl, eval_T=eval_T,
                                           eval_targets=eval_targets),
                         "sat": sat, "t_steps": st, "n_forward_per_step": 1,
                         "start_energy": round(float(np.abs(traj[0]).max()), 3),
                         "final_energy": round(float(np.abs(traj[-1]).max()), 3)})
        log.info(f"[seed{seed} tgt{ti+1}/{eval_targets}] eval done ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s total)")
    return df


def eval_only(seed, src_tag, train_band, eval_T, eval_targets, tag):
    """Load a trained checkpoint (src_tag) and re-evaluate T-to-satisfy at a given eval_T — NO retraining.
    Used to remove the eval-rollout-budget confound (E1 samplers ran max_steps=400; give learned the same)."""
    ck = d5_io.load_checkpoint(EXP, src_tag, seed, train_band)
    if ck is None:
        log.error(f"[seed{seed}] no checkpoint {src_tag} band{train_band}")
        return None
    cfg = make_cfg("reinforce", eval_T)
    policy = d0.D0Policy(4 + cfg.k_pe, cfg).to(d0.DEV)
    policy.load_state_dict(ck["state_dict"]); policy.eval()
    etargets = dtg.sample_targets(eval_targets, 7000 + seed, source=TARGET_SOURCE)
    rows = []
    t0 = time.time()
    for ti, tp in enumerate(etargets):
        spec = base.make_spec(tp)
        traj = TB.run_traj("learned", spec, cfg, 7000 + seed + ti, policy=policy)
        for b in BANDS:
            st, sat = fht_from_traj(traj, b)
            rows.append({**d5_io.meta_cols(EXP, tag, seed, band=b, sampler="learned", target=ti,
                                           src_tag=src_tag, train_band=train_band, eval_T=eval_T,
                                           eval_targets=eval_targets),
                         "sat": sat, "t_steps": st, "n_forward_per_step": 1,
                         "start_energy": round(float(np.abs(traj[0]).max()), 3),
                         "final_energy": round(float(np.abs(traj[-1]).max()), 3)})
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"[seed{seed}] eval-only wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag="", compare_e1=True):
    """Side-effect-free [R4]. Writes _raw and _summary; if E1 summary exists, prints learned-vs-mh headroom."""
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*.csv")))
    if not files:
        print(f"[aggregate] no per-seed files for tag='{tag}'")
        return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for b, g in raw.groupby("band"):
        per_seed = g.groupby("seed")["sat"].mean() * 100
        S = per_seed.shape[0]
        sd = float(per_seed.std(ddof=1)) if S > 1 else 0.0
        sat_g = g[g["sat"] == 1]
        out.append({"band": b, "sampler": "learned", "n_seeds": S, "n_runs": len(g),
                    "sat_rate": round(float(per_seed.mean()), 1),
                    "sat_rate_sd": round(sd, 1), "sat_rate_se": round(sd / math.sqrt(S), 1) if S > 1 else 0.0,
                    "t_steps_median": round(float(sat_g["t_steps"].median()), 1) if len(sat_g) else np.nan,
                    "t_steps_mean": round(float(sat_g["t_steps"].mean()), 1) if len(sat_g) else np.nan})
    summ = pd.DataFrame(out)
    summ["band"] = pd.Categorical(summ["band"], categories=BANDS, ordered=True)
    summ = summ.sort_values("band").reset_index(drop=True)
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    print(f"[aggregate] wrote summary ({len(summ)} bands from {len(files)} seeds)")
    print(summ[["band", "sat_rate", "sat_rate_sd", "t_steps_median"]].to_string(index=False))
    # compare to E1 samplers (mh = strongest sampler; greedy = optimizer ceiling)
    e1p = d5_io.RES / "exp_d5_10_e1_summary.csv"
    if compare_e1 and e1p.exists():
        e1 = pd.read_csv(e1p)
        piv = e1.pivot(index="band", columns="sampler", values="sat_rate")
        cmp = summ.set_index("band")[["sat_rate"]].rename(columns={"sat_rate": "learned"})
        cmp = cmp.join(piv[["mh", "greedy"]])
        cmp["learned-mh"] = (cmp["learned"] - cmp["mh"]).round(1)
        cmp["learned-greedy"] = (cmp["learned"] - cmp["greedy"]).round(1)
        cmp = cmp.reindex(BANDS)
        print("\n=== learned vs E1 (sat_rate %) — go–no-go: learned-mh > 0 at mid/tight? ===")
        print(cmp.round(1).to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-targets", type=int, default=12)
    ap.add_argument("--eval-targets", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--train-band", type=str, default="u0.3")   # peak-headroom band from E1
    ap.add_argument("--rl", type=str, default="reinforce", choices=["reinforce", "ppo"])
    ap.add_argument("--eval-T", type=int, default=150)          # rollout budget at eval (reach tight bands)
    ap.add_argument("--tag", type=str, default="e2")
    ap.add_argument("--target-source", type=str, default="ws",
                    choices=["ws", "soft_rgg", "sbm", "holme_kim", "mix3", "mix6"])
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="load checkpoint (--src-tag) and re-eval, no retrain")
    ap.add_argument("--src-tag", type=str, default="e2")
    a = ap.parse_args()
    global TARGET_SOURCE
    TARGET_SOURCE = a.target_source
    if a.aggregate:
        aggregate(a.tag)
        return
    if a.eval_only:
        eval_only(a.seed, a.src_tag, a.train_band, a.eval_T, a.eval_targets, a.tag)
        return
    if a.smoke:
        log.info("SMOKE: episodes=5, targets=2, eval_T=40")
        df = run(0, train_targets=2, eval_targets=2, episodes=5, train_band="u0.3", rl="reinforce",
                 eval_T=40, tag="smoke")
        assert len(df) == 2 * len(BANDS), f"unexpected row count {len(df)}"
        assert set(df["sampler"]) == {"learned"}
        aggregate("smoke")
        log.info("SMOKE OK")
        return
    run(a.seed, a.train_targets, a.eval_targets, a.episodes, a.train_band, a.rl, a.eval_T, a.tag)


if __name__ == "__main__":
    main()
