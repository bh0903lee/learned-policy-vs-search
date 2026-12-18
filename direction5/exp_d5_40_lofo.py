import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import exp30_ablation as base
import d5_targets as d5t
import exp_d5_13_unified_benchmark as UNI
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-40")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
FAMILIES = ["soft_rgg", "sbm", "holme_kim"]
KEY_BANDS = ["u0.6", "u0.4", "u0.3", "u0.2"]


def _family_pool(fam, pool_n, steps, k, feasible=False):
    cache = "lofo_feas" if feasible else "lofo"
    p = d5t._feaspool_path(f"{cache}_{fam}")
    if p.exists():
        try:
            df = pd.read_csv(p)[base.KEYS]
        except (pd.errors.EmptyDataError, KeyError, ValueError) as e:
            log.warning(f"  [{fam}] unreadable pool cache, rebuilding ({p.name}: {type(e).__name__})")
        else:
            if len(df) >= pool_n: return df.to_dict("records")[:pool_n]
    if feasible:
        pool, tried = d5t.build_feasible_pool(fam, pool_n, seed=7, feas_factor=1.0, steps=steps, k=k)
    else:
        pool = d5t.sample_targets(pool_n, seed=77, source=fam)
    pd.DataFrame(pool).to_csv(p, index=False)
    return pool


def run(pool_n, seeds, methods, episodes, greedy_k, T, tag, steps=30, k=4, feasible=False):
    t0 = time.time()
    pools = {fam: _family_pool(fam, pool_n, steps, k, feasible) for fam in FAMILIES}
    rows = []
    for holdout in FAMILIES:
        train_fams = [f for f in FAMILIES if f != holdout]
        ttargets_all = [t for f in train_fams for t in pools[f]]
        etargets = pools[holdout]
        especs = [base.make_spec(t) for t in etargets]
        log.info(f"[fold holdout={holdout}] train={train_fams}({len(ttargets_all)}) eval={holdout}({len(etargets)})")
        for seed in range(seeds):
            for method in methods:
                holder = [None]
                try:
                    roller = UNI.build_roller(method, holder, ttargets_all, seed, episodes, greedy_k, T)
                    sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
                except Exception as e:
                    log.error(f"  [{holdout} s{seed}] {method} FAILED: {e}"); continue
                rows.append(dict(holdout=holdout, seed=seed, method=method,
                                 **{b: sat[b] for b in UNI.BANDS}))
                log.info(f"  [{holdout} s{seed}] {method:14s} " +
                         " ".join(f"{b}={sat[b]}" for b in KEY_BANDS) + f" ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = R / f"{d5_io.run_id('exp_d5_40', tag)}_raw.csv"; df.to_csv(p, index=False)
    _summarize(df, tag, seeds, time.time()-t0, feasible)
    return df


def _summarize(df, tag, seeds, secs, feasible=False):
    agg = df.groupby(["holdout", "method"])[UNI.BANDS].mean().round(1).reset_index()
    agg.to_csv(R / f"{d5_io.run_id('exp_d5_40', tag)}_summary.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-n", type=int, default=24); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--methods", type=str, default="random,greedy,value_fiedler")
    ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="r6")
    ap.add_argument("--feasible", action="store_true", help="use only targets that greedy search reaches")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    if a.smoke:
        log.info(f"SMOKE: pool_n=2, seeds=1, methods=random,greedy, episodes=8, T=12, feasible={a.feasible}")
        run(2, 1, ["random", "greedy"], 8, 4, 12, "smoke", steps=12, k=4, feasible=a.feasible); return
    log.info(f"R6 LOFO: pool_n={a.pool_n} seeds={a.seeds} methods={methods} episodes={a.episodes} T={a.T} feasible={a.feasible}")
    run(a.pool_n, a.seeds, methods, a.episodes, a.greedy_k, a.T, a.tag, feasible=a.feasible)


if __name__ == "__main__":
    main()
