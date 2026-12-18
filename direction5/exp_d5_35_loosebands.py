import argparse, logging, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
import exp_d5_13_unified_benchmark as UNI
import exp_d5_19_regime_bench as RB
import exp30_ablation as base, d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-35")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
LOOSE_BANDS = ["u2.0", "u1.5", "u1.2", "u1.0", "u0.8", "u0.6", "u0.4"]
METHODS = ["random", "greedy", "value_fiedler"]


def run(regime, seeds, methods, train_targets, eval_targets, episodes, greedy_k, T, tag):
    UNI.BANDS = LOOSE_BANDS
    N, kbar, source = RB.REGIMES[regime]
    rows = []
    for seed in range(seeds):
        base.N_NODES = N; base.AVG_DEG = float(kbar)
        ttargets = RB.sample_regime_targets(train_targets, 1000+seed, N, kbar, source)
        etargets = RB.sample_regime_targets(eval_targets, 7000+seed, N, kbar, source)
        especs = [base.make_spec(t) for t in etargets]; t0 = time.time()
        for method in methods:
            holder = [None]
            try:
                roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
                sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
            except Exception as e:
                log.error(f"[s{seed}] {method} FAILED: {e}"); continue
            for b in LOOSE_BANDS:
                rows.append(dict(exp="exp_d5_35", tag=tag, seed=seed, regime=regime, method=method, band=b, sat_rate=sat[b]))
        log.info(f"[s{seed}] done ({time.time()-t0:.0f}s)")
        pd.DataFrame(rows).to_csv(R/f"exp_d5_35_{tag}_raw.csv", index=False)
    df = pd.DataFrame(rows); piv = df.pivot_table(index="band", columns="method", values="sat_rate")
    piv = piv.reindex(LOOSE_BANDS)
    piv["value_minus_random"] = piv.get("value_fiedler", np.nan) - piv["random"]
    piv["greedy_minus_random"] = piv["greedy"] - piv["random"]
    piv.round(1).to_csv(R/f"exp_d5_35_{tag}_summary.csv")
    log.info("\n=== loose-band sweep (N200_k6, %d seeds) ===" % seeds)
    log.info(f"  {'band':<7}{'random':>8}{'greedy':>8}{'value':>8}{'v−rand':>9}")
    for b in LOOSE_BANDS:
        if b not in piv.index: continue
        r = piv.loc[b]
        log.info(f"  {b:<7}{r.get('random',np.nan):>8.1f}{r.get('greedy',np.nan):>8.1f}"
                 f"{r.get('value_fiedler',np.nan):>8.1f}{r.get('value_minus_random',np.nan):>+9.1f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", type=str, default="N200_k6"); ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--methods", type=str, default=",".join(METHODS))
    ap.add_argument("--train-targets", type=int, default=11); ap.add_argument("--eval-targets", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=300); ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="loose")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        global LOOSE_BANDS; LOOSE_BANDS = ["u2.0", "u1.0", "u0.4"]
        log.info("SMOKE"); run("N200_k6", 1, ["random", "greedy", "value_fiedler"], 3, 3, 40, 4, 15, "smoke"); return
    run(a.regime, a.seeds, a.methods.split(","), a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
