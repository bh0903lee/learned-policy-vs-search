import argparse, glob, logging, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d5_io
import exp_d5_13_unified_benchmark as UNI

log = logging.getLogger("d5_20")
EXP = "exp_d5_20"
STATS_CSV = ROOT / "real_networks" / "network_stats.csv"

FEASIBLE_LABELS = ["dolphins", "polbooks", "adjnoun", "as_19990829", "football"]
CORE_METHODS = ["random", "greedy", "beam", "bc", "value_fiedler"]


def nearest_even(x):
    e = int(round(x / 2.0)) * 2
    return max(2, e)


def load_targets():
    df = pd.read_csv(STATS_CSV).set_index("label")
    return df


def run_label(label, seed, methods, n_eval, train_targets, episodes, greedy_k, T, tag, stats):
    row = stats.loc[label]
    N = int(row["N"]); k_real = float(row["avg_degree"]); kbar = nearest_even(k_real)
    base.N_NODES = N
    base.AVG_DEG = float(kbar)
    real_t = {k: float(row[k]) for k in base.KEYS}
    espec = base.make_spec(real_t)
    especs = [espec] * n_eval
    ttargets = e37.sample_targets(train_targets, seed=1000 + seed, kbar=kbar, N=N)
    d5_io.save_manifest(EXP, tag, dict(label=label, seed=seed, N=N, kbar=kbar, k_real=round(k_real, 2),
                                       methods=methods, n_eval=n_eval, train_targets=train_targets,
                                       episodes=episodes, greedy_k=greedy_k, T=T, target=real_t))
    rows, t0 = [], time.time()
    for method in methods:
        holder = [None]
        try:
            roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
            sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
        except Exception as e:
            log.error(f"[{label} s{seed}] {method} FAILED: {e}")
            continue
        for b in UNI.BANDS:
            rows.append(dict(exp=EXP, tag=tag, label=label, seed=seed, N=N, kbar=kbar, k_real=round(k_real, 2),
                             method=method, family=UNI.FAMILY[method], band=b, sat_rate=sat[b]))
        log.info(f"[{label} s{seed}] {method:14s} u0.4={sat['u0.4']} u0.3={sat['u0.3']} u0.2={sat['u0.2']} "
                 f"({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_{label}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag="realnet"):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_*_seed*.csv")))
    if not files:
        print(f"[aggregate] no per-cell files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for (label, method, b), g in raw.groupby(["label", "method", "band"]):
        per_seed = g.groupby("seed")["sat_rate"].mean()
        S = per_seed.shape[0]; sd = float(per_seed.std(ddof=1)) if S > 1 else 0.0
        out.append(dict(label=label, N=g.iloc[0]["N"], kbar=g.iloc[0]["kbar"], method=method,
                        family=g.iloc[0]["family"], band=b, n_seeds=S,
                        sat_rate=round(float(per_seed.mean()), 1), sat_rate_sd=round(sd, 1),
                        sat_rate_se=round(sd / math.sqrt(S), 1) if S > 1 else 0.0))
    summ = pd.DataFrame(out)
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    print(f"[aggregate] {raw['label'].nunique()} networks, {raw['method'].nunique()} methods, "
          f"{raw['seed'].nunique()} seeds")
    for b in ("u0.4", "u0.3"):
        piv = summ[summ.band == b].pivot(index="label", columns="method", values="sat_rate")
        print(f"\n=== sat_rate % at {b} (network × method) ===")
        print(piv.to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", type=str, default="all", help="real-network label or 'all' (feasible shortlist)")
    ap.add_argument("--methods", type=str, default=",".join(CORE_METHODS))
    ap.add_argument("--n-eval", type=int, default=10, help="independent WS warm-starts per real target")
    ap.add_argument("--train-targets", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--greedy-k", type=int, default=32)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--tag", type=str, default="realnet")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    stats = load_targets()
    if a.smoke:
        log.info("SMOKE: label=dolphins, methods=[random,greedy], n_eval=3, ep=8, T=15, K=4")
        df = run_label("dolphins", 0, ["random", "greedy"], n_eval=3, train_targets=3, episodes=8,
                       greedy_k=4, T=15, tag="smoke", stats=stats)
        assert df["method"].nunique() == 2 and set(df["band"]) == set(UNI.BANDS), "smoke shape wrong"
        log.info("SMOKE OK"); aggregate("smoke"); return
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    labels = FEASIBLE_LABELS if a.label == "all" else [a.label]
    for lb in labels:
        run_label(lb, a.seed, methods, a.n_eval, a.train_targets, a.episodes, a.greedy_k, a.T, a.tag, stats)


if __name__ == "__main__":
    main()
