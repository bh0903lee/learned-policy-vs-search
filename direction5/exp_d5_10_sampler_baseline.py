import argparse, glob, logging, math, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d5_targets as dtg
TARGET_SOURCE = "ws"
import d0_common as d0
import d5_io

log = logging.getLogger("d5_10")

EXP = "exp_d5_10"
BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]
SAMPLERS = ["random", "mh", "sa", "greedy"]
CAND = base.Ablation("e1", k_pe=0, frac_bridge=0.0)


def band_factor(b):
    return float(b[1:])


def energy(res):
    return float(np.abs(np.asarray(res, np.float32)).max())


def run_sampler(method, spec, seed, max_steps, greedy_k, mh_temp, sa_t0, sa_t1, min_factor, patience=80):
    random.seed(seed * 97 + 13)
    np.random.seed(seed * 97 + 13)
    env = base.SwapEnv(spec, forward_sweep=True)
    G, res = env.reset(seed)
    G = G.copy()
    n = G.number_of_nodes()
    E = energy(res)
    E_traj, ev_traj = [E], [0]
    n_acc = n_ev = 0
    best_E, stall = E, 0
    t0 = time.time()
    for step in range(max_steps):
        if E <= min_factor:
            break
        if method == "greedy" and stall >= patience:
            break
        if method == "greedy":
            cands, _ = base.candidates_for(G, n, CAND)
            if not cands:
                break
            k = min(greedy_k, len(cands))
            idx = d0.greedy_select(env, G, res, cands, None, greedy_k)
            n_ev += k
            base.apply_swap(G, cands[idx])
            res = env.residuals(G); n_ev += 1
            n_acc += 1
            E = energy(res)
        else:
            cs = base.sample_candidates(G, 1)
            if not cs:
                break
            a, b, c, d_ = cs[0]
            base.apply_swap(G, (a, b, c, d_))
            res2 = env.residuals(G); n_ev += 1
            E2 = energy(res2); dE = E2 - E
            if method == "random":
                accept = True
            elif method == "mh":
                accept = dE <= 0 or random.random() < math.exp(-dE / max(mh_temp, 1e-6))
            elif method == "sa":
                frac = step / max(max_steps, 1)
                temp = sa_t0 * (sa_t1 / sa_t0) ** frac
                accept = dE <= 0 or random.random() < math.exp(-dE / max(temp, 1e-6))
            else:
                raise ValueError(method)
            if accept:
                res, E = res2, E2
                n_acc += 1
            else:
                base.apply_swap(G, (a, d_, c, b))
        E_traj.append(E)
        ev_traj.append(n_ev)
        if E < best_E - 1e-6:
            best_E, stall = E, 0
        else:
            stall += 1
    return E_traj, ev_traj, n_acc, n_ev, time.time() - t0


def fht(E_traj, ev_traj, factor):
    for i, e in enumerate(E_traj):
        if e <= factor:
            return i, ev_traj[i], 1
    return len(E_traj) - 1, ev_traj[-1], 0


def run(seed, eval_targets, max_steps, greedy_k, mh_temp, sa_t0, sa_t1, tag, samplers=None):
    samplers = samplers or SAMPLERS
    d5_io.save_manifest(EXP, tag, dict(seed=seed, eval_targets=eval_targets, max_steps=max_steps,
                                       greedy_k=greedy_k, mh_temp=mh_temp, sa_t0=sa_t0, sa_t1=sa_t1,
                                       bands=BANDS, samplers=samplers))
    targets = dtg.sample_targets(eval_targets, 7000 + seed, source=TARGET_SOURCE)
    min_factor = band_factor(BANDS[-1])
    rows = []
    t0 = time.time()
    for ti, tp in enumerate(targets):
        spec = base.make_spec(tp)
        for m in samplers:
            Et, ev, n_acc, n_ev, wall = run_sampler(m, spec, seed, max_steps, greedy_k,
                                                     mh_temp, sa_t0, sa_t1, min_factor)
            for b in BANDS:
                st, ec, sat = fht(Et, ev, band_factor(b))
                rows.append({**d5_io.meta_cols(EXP, tag, seed, band=b, sampler=m, target=ti,
                                               max_steps=max_steps, greedy_k=greedy_k, mh_temp=mh_temp,
                                               sa_t0=sa_t0, sa_t1=sa_t1, eval_targets=eval_targets),
                             "sat": sat, "t_steps": st, "t_evals": ec, "n_accepted": n_acc,
                             "walltime_s": round(wall, 2), "start_energy": round(Et[0], 3),
                             "final_energy": round(Et[-1], 3)})
        log.info(f"[seed{seed} tgt{ti+1}/{eval_targets}] samplers done ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s total)")
    return df


def aggregate(tag=""):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*.csv")))
    if not files:
        print(f"[aggregate] no per-seed files for tag='{tag}'")
        return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for (b, m), g in raw.groupby(["band", "sampler"]):
        per_seed = g.groupby("seed")["sat"].mean() * 100
        S = per_seed.shape[0]
        sd = float(per_seed.std(ddof=1)) if S > 1 else 0.0
        sat_g = g[g["sat"] == 1]
        out.append({"band": b, "sampler": m, "n_seeds": S, "n_runs": len(g),
                    "sat_rate": round(float(per_seed.mean()), 1),
                    "sat_rate_sd": round(sd, 1), "sat_rate_se": round(sd / math.sqrt(S), 1) if S > 1 else 0.0,
                    "t_steps_median": round(float(sat_g["t_steps"].median()), 1) if len(sat_g) else np.nan,
                    "t_steps_mean": round(float(sat_g["t_steps"].mean()), 1) if len(sat_g) else np.nan,
                    "t_evals_median": round(float(sat_g["t_evals"].median()), 1) if len(sat_g) else np.nan,
                    "walltime_s_mean": round(float(g["walltime_s"].mean()), 2),
                    "n_accepted_mean": round(float(g["n_accepted"].mean()), 1)})
    summ = pd.DataFrame(out)
    summ["band"] = pd.Categorical(summ["band"], categories=BANDS, ordered=True)
    summ["sampler"] = pd.Categorical(summ["sampler"], categories=SAMPLERS, ordered=True)
    summ = summ.sort_values(["band", "sampler"]).reset_index(drop=True)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv"
    summ.to_csv(p, index=False)
    print(f"[aggregate] wrote {p} ({len(summ)} rows from {len(files)} seeds)")
    for m in SAMPLERS:
        sub = summ[summ["sampler"] == m]
        if len(sub):
            print(f"\n== {m} ==")
            print(sub[["band", "sat_rate", "sat_rate_sd", "t_steps_median", "t_evals_median",
                       "walltime_s_mean"]].to_string(index=False))
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-targets", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--mh-temp", type=float, default=0.1)
    ap.add_argument("--sa-t0", type=float, default=0.3)
    ap.add_argument("--sa-t1", type=float, default=0.01)
    ap.add_argument("--tag", type=str, default="e1")
    ap.add_argument("--target-source", type=str, default="ws",
                    choices=["ws", "soft_rgg", "sbm", "holme_kim", "mix3", "mix6"])
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global TARGET_SOURCE
    TARGET_SOURCE = a.target_source
    if a.aggregate:
        aggregate(a.tag)
        return
    if a.smoke:
        log.info("SMOKE: eval_targets=2, max_steps=30, seed=0")
        df = run(0, eval_targets=2, max_steps=30, greedy_k=a.greedy_k, mh_temp=a.mh_temp,
                 sa_t0=a.sa_t0, sa_t1=a.sa_t1, tag="smoke")
        assert len(df) == 2 * len(SAMPLERS) * len(BANDS), f"unexpected row count {len(df)}"
        assert set(df["sampler"]) == set(SAMPLERS), "missing sampler"
        aggregate("smoke")
        log.info("SMOKE OK")
        return
    run(a.seed, a.eval_targets, a.max_steps, a.greedy_k, a.mh_temp, a.sa_t0, a.sa_t1, a.tag)


if __name__ == "__main__":
    main()
