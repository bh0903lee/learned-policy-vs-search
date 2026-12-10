"""
exp_d5_19 — P0+ REGIME benchmark (ICLR generalization of the learning-vs-search gap).

Why: P0 (exp_d5_18) measured only greedy vs random across (N,⟨k⟩). But the paper's CLAIM is about
LEARNING vs search. This runs the CORE method subset {random, greedy, beam, bc, value_fiedler} across
regimes so we can show `random < learned < greedy · beam > greedy` generalizes across N, ⟨k⟩, and graph
family (not just the single N=200,⟨k⟩=6,WS setting).

Design (user-approved 2026-07-13, 대시보드 §5.6):
  - degree/N cross:  (100,6) (200,4) (200,6) (200,8) (400,6)
  - scale:           (800,6)
  - family:          (200,6,sbm) (200,6,soft_rgg)

Mechanism: monkeypatch base.N_NODES / base.AVG_DEG per regime → every downstream base.make_spec(t) call
(training AND eval, inside d5_13/TB/VAL/DAG/SCST) picks up the regime. Verified: make_spec reads the module
constants at call time and all trainers use base.make_spec with no explicit n_nodes (2026-07-13).

Reuses d5_13 (build_roller / eval_method / get_band / FAMILY / BANDS) verbatim — same apples-to-apples protocol.

Run   : PY exp_d5_19_regime_bench.py --seed 0 --regime N400_k6 [--methods random,greedy,beam,bc,value_fiedler]
Smoke : PY exp_d5_19_regime_bench.py --smoke
Agg   : PY exp_d5_19_regime_bench.py --aggregate --tag p0plus
★R8   : parallel runs MUST cap OMP_NUM_THREADS/MKL_NUM_THREADS (cores/parallel) or torch oversubscribes.
"""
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
import d5_targets
import exp_d5_13_unified_benchmark as UNI

log = logging.getLogger("d5_19")
EXP = "exp_d5_19"

# ── regime table: name -> (N, kbar, source) ──────────────────────────────────
REGIMES = {
    "N100_k6":  (100, 6, "ws"),
    "N200_k4":  (200, 4, "ws"),
    "N200_k6":  (200, 6, "ws"),
    "N200_k8":  (200, 8, "ws"),
    "N400_k6":  (400, 6, "ws"),
    "N800_k6":  (800, 6, "ws"),
    # ★full N×⟨k⟩ grid (사용자 요청 #1): ⟨k⟩=4,8 at N=100,400,800
    "N100_k4":  (100, 4, "ws"), "N100_k8":  (100, 8, "ws"),
    "N400_k4":  (400, 4, "ws"), "N400_k8":  (400, 8, "ws"),
    "N800_k4":  (800, 4, "ws"), "N800_k8":  (800, 8, "ws"),
    # ★large-N (사용자 요청 #2): ~1.3 orders 스케일, niche-vanishing 추세 확인
    "N1200_k6": (1200, 6, "ws"), "N1600_k6": (1600, 6, "ws"), "N2000_k6": (2000, 6, "ws"),
    # ★large-N × ⟨k⟩4,8 (2026-07-19): 대형N 압축이 차수-의존인지 검증
    "N1200_k4": (1200, 4, "ws"), "N1200_k8": (1200, 8, "ws"),
    "N1600_k4": (1600, 4, "ws"), "N1600_k8": (1600, 8, "ws"),
    "N2000_k4": (2000, 4, "ws"), "N2000_k8": (2000, 8, "ws"),
    "N200_sbm": (200, 6, "sbm"),        # raw single-generator (feasibility-confounded; use mix3feas below)
    "N200_rgg": (200, 6, "soft_rgg"),   # raw single-generator (feasibility-confounded)
    "N200_mix3feas": (200, 6, "mix3feas"),  # ★#3 lean family: feasibility-filtered mix3 pool(23종, train11/eval12) — clean family robustness
}
CORE_METHODS = ["random", "greedy", "beam", "bc", "value_fiedler"]


def sample_regime_targets(n, seed, N, kbar, source):
    """WS via exp37 (matches P0/unified); other families via d5_targets."""
    if source == "ws":
        return e37.sample_targets(n, seed=seed, kbar=kbar, N=N)
    return d5_targets.sample_targets(n, seed, source=source, N=N, kbar=kbar)


def run_cell(seed, regime, methods, train_targets, eval_targets, episodes, greedy_k, T, tag):
    N, kbar, source = REGIMES[regime]
    # ★ monkeypatch: propagates to ALL base.make_spec(t) calls (train + eval, incl. trainers) ★
    base.N_NODES = N
    base.AVG_DEG = float(kbar)
    d5_io.save_manifest(EXP, tag, dict(seed=seed, regime=regime, N=N, kbar=kbar, source=source,
                                       methods=methods, train_targets=train_targets, eval_targets=eval_targets,
                                       episodes=episodes, greedy_k=greedy_k, T=T, train_band=UNI.TRAIN_BAND))
    ttargets = sample_regime_targets(train_targets, 1000 + seed, N, kbar, source)
    etargets = sample_regime_targets(eval_targets, 7000 + seed, N, kbar, source)
    especs = [base.make_spec(t) for t in etargets]
    rows, t0 = [], time.time()
    for method in methods:
        holder = [None]
        try:
            roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
            sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
        except Exception as e:
            log.error(f"[{regime} s{seed}] {method} FAILED: {e}")
            continue
        for b in UNI.BANDS:
            rows.append(dict(exp=EXP, tag=tag, seed=seed, regime=regime, N=N, kbar=kbar, source=source,
                             method=method, family=UNI.FAMILY[method], band=b, sat_rate=sat[b]))
        log.info(f"[{regime} s{seed}] {method:14s} u0.4={sat['u0.4']} u0.3={sat['u0.3']} u0.2={sat['u0.2']} "
                 f"({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_{regime}_seed{seed}.csv"
    df.to_csv(p, index=False)
    log.info(f"wrote {p} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def aggregate(tag="p0plus"):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_*_seed*.csv")))
    if not files:
        print(f"[aggregate] no per-cell files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for (regime, method, b), g in raw.groupby(["regime", "method", "band"]):
        per_seed = g.groupby("seed")["sat_rate"].mean()
        S = per_seed.shape[0]; sd = float(per_seed.std(ddof=1)) if S > 1 else 0.0
        out.append(dict(regime=regime, N=g.iloc[0]["N"], kbar=g.iloc[0]["kbar"], source=g.iloc[0]["source"],
                        method=method, family=g.iloc[0]["family"], band=b, n_seeds=S,
                        sat_rate=round(float(per_seed.mean()), 1), sat_rate_sd=round(sd, 1),
                        sat_rate_se=round(sd / math.sqrt(S), 1) if S > 1 else 0.0))
    summ = pd.DataFrame(out)
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    print(f"[aggregate] wrote summary ({raw['regime'].nunique()} regimes, {raw['method'].nunique()} methods, "
          f"{raw['seed'].nunique()} seeds)")
    # peak-headroom band table: gap(learned/greedy/beam vs random) per regime at u0.3
    for b in ("u0.4", "u0.3"):
        piv = (summ[summ.band == b].pivot(index="regime", columns="method", values="sat_rate"))
        print(f"\n=== sat_rate % at {b} (regime × method) ===")
        print(piv.to_string())
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regime", type=str, default="N200_k6", choices=list(REGIMES) + ["all"])
    ap.add_argument("--methods", type=str, default=",".join(CORE_METHODS))
    ap.add_argument("--train-targets", type=int, default=12)
    ap.add_argument("--eval-targets", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--tag", type=str, default="p0plus")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: regime=N100_k6, methods=[random,greedy,beam,bc], ep=8, targets 3/3, T=15")
        df = run_cell(0, "N100_k6", ["random", "greedy", "beam", "bc"], train_targets=3, eval_targets=3,
                      episodes=8, greedy_k=4, T=15, tag="smoke")
        assert df["method"].nunique() >= 3 and set(df["band"]) == set(UNI.BANDS), "smoke shape wrong"
        log.info("SMOKE OK"); aggregate("smoke"); return
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    regimes = list(REGIMES) if a.regime == "all" else [a.regime]
    for rg in regimes:
        run_cell(a.seed, rg, methods, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
