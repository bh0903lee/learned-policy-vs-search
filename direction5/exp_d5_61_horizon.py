import argparse, glob, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, d5_io
import exp_d5_13_unified_benchmark as UNI
import exp_d5_7_scst_policy as SCST
import exp_d4_1_dagger as DAG
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-61")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV = d0.DEV
EXP = "exp_d5_61"; BANDS = UNI.BANDS
METHODS = ["bc", "dagger", "scst", "random"]
TIGHT = ["u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2"]


def _cell_path(tag, seed, method):
    return R / f"{d5_io.run_id(EXP, tag)}_seed{seed}_{method}.csv"


def get_policy(method, seed, n_train, episodes, greedy_k, t_train, tag):
    cfg = d0.D0Config(encoder="gcn", pe="fiedler", lookahead=True); cfg.T = t_train
    in_dim = 4 + cfg.k_pe
    pol = d0.D0Policy(in_dim, cfg).to(DEV)
    ck = d5_io.load_checkpoint(EXP, tag, seed, method)
    if ck is not None:
        pol.load_state_dict(ck["state_dict"])
        return pol, cfg
    ttargets = e37.sample_targets(n_train, seed=1000 + seed)
    t0 = time.time()
    if method == "bc":
        pol = UNI.train_bc_offline(cfg, ttargets, episodes, 100 + seed, greedy_k, t_train)
    elif method == "dagger":
        pol = DAG.train_dagger(cfg, ttargets, episodes, seed0=100 + seed, greedy_k=greedy_k)
    elif method == "scst":
        pol = SCST.train_scst(cfg, ttargets, UNI.get_band(UNI.TRAIN_BAND), episodes, seed)
    else:
        raise ValueError(method)
    d5_io.save_checkpoint(pol, EXP, tag, seed, method, meta=dict(n_train=n_train, episodes=episodes,
                                                                greedy_k=greedy_k, t_train=t_train))
    return pol, cfg


def run_cell(seed, method, n_train, n_eval, episodes, greedy_k, t_train, t_short, t_long, tag):
    p = _cell_path(tag, seed, method)
    if p.exists() and p.stat().st_size > 0:
        log.info(f"[skip] {p.name} exists"); return
    d5_io.save_manifest(EXP, tag, dict(seed=seed, method=method, n_train=n_train, n_eval=n_eval,
                                       episodes=episodes, greedy_k=greedy_k, t_train=t_train,
                                       t_short=t_short, t_long=t_long, bands=BANDS))
    t0 = time.time()
    if method == "random":
        cfg = d0.D0Config(encoder="gcn", pe="none"); pol = None
    else:
        pol, cfg = get_policy(method, seed, n_train, episodes, greedy_k, t_train, tag)
    cfg.T = t_long
    etargets = e37.sample_targets(n_eval, seed=7000 + seed)
    especs = [base.make_spec(t) for t in etargets]
    trajs = []
    for ti, sp in enumerate(especs):
        m = "random" if method == "random" else "learned"
        trajs.append(TB.run_traj(m, sp, cfg, 7000 + seed + ti, policy=pol))
        if (ti + 1) % 5 == 0:
            log.info(f"[seed{seed}] {method}: eval rollout {ti+1}/{len(especs)} ({time.time()-t0:.0f}s)")
    rows = []
    for T_eval in (t_short, t_long):
        for b in BANDS:
            band = UNI.get_band(b)
            sat = 100.0 * np.mean([TB.sat_traj(tr[:T_eval + 1], band) for tr in trajs])
            rows.append({**d5_io.meta_cols(EXP, tag, seed, method=method, T=T_eval, band=b,
                                           episodes=episodes, greedy_k=greedy_k, t_train=t_train,
                                           n_eval=n_eval),
                         "sat_rate": round(sat, 1)})
    pd.DataFrame(rows).to_csv(p, index=False)
    su = {r["band"]: (r["sat_rate"]) for r in rows if r["T"] == t_long}
    log.info(f"[seed{seed}] {method}: wrote {p.name} ({time.time()-t0:.0f}s) "
             f"T{t_long}: u0.4={su.get('u0.4')} u0.3={su.get('u0.3')} u0.2={su.get('u0.2')}")


def aggregate(tag):
    from scipy import stats as st
    fs = sorted(glob.glob(str(R / f"{d5_io.run_id(EXP, tag)}_seed*_*.csv")))
    if not fs:
        print(f"[aggregate] no cell files for tag={tag}"); return
    raw = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    raw.to_csv(R / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    Ts = sorted(raw["T"].unique())
    t_short, t_long = int(Ts[0]), int(Ts[-1])
    g = raw.groupby(["method", "T", "band"])["sat_rate"]
    summ = g.agg(sat="mean", sd=lambda x: x.std(ddof=1), n_seeds="count").round(1).reset_index()
    summ.to_csv(R / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    piv = raw.pivot_table(index=["method", "band", "seed"], columns="T", values="sat_rate")
    diffs = []
    for (m, b), gg in piv.groupby(level=["method", "band"]):
        d = (gg[t_long] - gg[t_short]).dropna()
        pval = float(st.ttest_1samp(d, 0.0).pvalue) if len(d) > 1 and d.std(ddof=1) > 0 else (1.0 if len(d) else np.nan)
        diffs.append(dict(method=m, band=b, n_seed=len(d), delta=round(d.mean(), 1),
                          delta_se=round(d.std(ddof=1) / np.sqrt(max(len(d), 1)), 1) if len(d) > 1 else 0.0,
                          p=round(pval, 3)))
    dd = pd.DataFrame(diffs)
    dd.to_csv(R / f"{d5_io.run_id(EXP, tag)}_paired.csv", index=False)
    ns = raw["seed"].nunique()
    print(dd.to_string(index=False))
    print(f"[aggregate] {tag}: {len(fs)} cells, {ns} seeds")
    return dd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", type=str, default=None, choices=METHODS + [None])
    ap.add_argument("--n-train", type=int, default=12); ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=300); ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--t-train", type=int, default=60)
    ap.add_argument("--t-short", type=int, default=60); ap.add_argument("--t-long", type=int, default=340)
    ap.add_argument("--tag", type=str, default="x1")
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: methods=[bc,random], seed0, ep=8, targets 3/3, t_train=12, horizon 12→30")
        for m in ("bc", "random"):
            _cell_path("smoke", 0, m).unlink(missing_ok=True)
            run_cell(0, m, 3, 3, 8, 4, 12, 12, 30, "smoke")
        dd = aggregate("smoke")
        assert dd is not None and set(dd["method"]) == {"bc", "random"} and dd["band"].nunique() == len(BANDS)
        log.info("SMOKE OK"); return
    methods = [a.method] if a.method else [m for m in METHODS]
    for m in methods:
        run_cell(a.seed, m, a.n_train, a.n_eval, a.episodes, a.greedy_k, a.t_train, a.t_short, a.t_long, a.tag)


if __name__ == "__main__":
    main()
