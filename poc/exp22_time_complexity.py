"""
Experiment 22: Time Complexity Analysis — O(N^alpha) Formal Benchmark

Purpose
-------
Formally verify the empirical time complexity of CHDGN as a function of
network size N.  exp10 observed O(N^2.5) for 3-constraint generation.
This experiment adds Stages 5-6 (spectral gap + assortativity) to benchmark
the full 6-constraint pipeline, and reports per-stage breakdown.

Design
------
  N values  : 100, 200, 300, 500, 750, 1000  (6 data points)
  Trials    : 10 for N<=300, 5 for N=500, 3 for N=750, 2 for N=1000
  n_passes  : 1  (base complexity, no multi-pass overhead)
  Constraints: C=0.25, Q=0.55, λ2=0.15, r=-0.10
               APL: N-adaptive (0.97 × WS natural APL, always achievable)
  Tolerances: same as exp21 (C±0.05, APL±0.30, Q±0.05, λ2±0.03, r±0.05)

Outputs
-------
  CSV  : poc/results/exp22_time_complexity.csv
  Log  : per-N summary with scaling exponent fitted via log-log regression

Usage
-----
    python poc/exp22_time_complexity.py 2>&1 | tee poc/results/exp22_log.txt
"""

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Experimental design ────────────────────────────────────────────────────────
N_LIST = [100, 200, 300, 500, 750, 1000]
N_TRIALS = {100: 10, 200: 10, 300: 5, 500: 5, 750: 3, 1000: 2}
AVG_DEG  = 6.0
N_PASSES = 1

FIXED_TARGETS = dict(
    clustering=0.25,
    modularity=0.55,
    spectral_gap=0.15,
    assortativity=-0.10,
)
TOLERANCES = dict(
    clustering=0.05,
    avg_path_length=0.30,
    modularity=0.05,
    spectral_gap=0.03,
    assortativity=0.05,
)


def estimate_ws_apl(n: int, k: int = 6, p: float = 0.25, n_samples: int = 3) -> float:
    """Estimate natural APL of WS(n, k, p) via a few samples."""
    apls = []
    for _ in range(n_samples):
        G = nx.watts_strogatz_graph(n, k, p)
        if nx.is_connected(G):
            apls.append(nx.average_shortest_path_length(G))
    return float(np.mean(apls)) if apls else 4.0


def run_trial(n: int, apl_target: float, trial: int) -> dict:
    spec = ConstraintSpec(
        n_nodes=n,
        avg_degree=AVG_DEG,
        avg_path_length=apl_target,
        tolerances=TOLERANCES,
        **FIXED_TARGETS,
    )

    gen = CHDGN(spec, n_passes=N_PASSES, verbose=False)
    G   = gen.generate()
    rep = gen.last_report

    total_t = rep.total_elapsed_sec

    # Per-stage times from last_report
    stage_times = {}
    for sr in rep.stage_reports:
        name = sr.stage_name.split(":")[0].strip().lower().replace(" ", "_")
        stage_times[name] = sr.elapsed_sec

    row = {
        "n":            n,
        "trial":        trial,
        "apl_target":   round(apl_target, 3),
        "elapsed":      round(total_t, 3),
        "satisfied":    int(rep.satisfied),
        "t_stage1":     round(stage_times.get("stage_1", 0.0), 3),
        "t_stage2":     round(stage_times.get("stage_2", 0.0), 3),
        "t_stage3":     round(stage_times.get("stage_3", 0.0), 3),
        "t_stage4":     round(stage_times.get("stage_4", 0.0), 3),
        "t_stage5":     round(stage_times.get("stage_5", 0.0), 3),
        "t_stage6":     round(stage_times.get("stage_6", 0.0), 3),
    }
    return row


def fit_scaling(ns: list, times: list) -> tuple[float, float]:
    """log-log OLS: log(t) = alpha*log(N) + c.  Returns (alpha, R^2)."""
    log_n = np.log(ns)
    log_t = np.log(times)
    alpha, _ = np.polyfit(log_n, log_t, 1)
    pred    = alpha * log_n + _
    ss_res  = np.sum((log_t - pred) ** 2)
    ss_tot  = np.sum((log_t - np.mean(log_t)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(alpha), float(r2)


def main():
    logger.info("=" * 70)
    logger.info("Experiment 22: Time Complexity O(N^alpha) Benchmark")
    logger.info(f"  N values  : {N_LIST}")
    logger.info(f"  Trials    : {N_TRIALS}")
    logger.info(f"  n_passes  : {N_PASSES}")
    logger.info(f"  Constraints: C={FIXED_TARGETS['clustering']}, "
                f"Q={FIXED_TARGETS['modularity']}, "
                f"λ2={FIXED_TARGETS['spectral_gap']}, "
                f"r={FIXED_TARGETS['assortativity']}, "
                f"APL=N-adaptive(×0.97)")
    logger.info("=" * 70)

    all_rows = []
    mean_times = {}     # N → mean elapsed

    for n in N_LIST:
        n_trials = N_TRIALS[n]

        # Estimate WS natural APL for this N
        logger.info(f"\n[N={n}] Estimating WS natural APL ...")
        ws_apl = estimate_ws_apl(n)
        apl_target = round(ws_apl * 0.97, 3)
        logger.info(f"[N={n}] WS APL ≈ {ws_apl:.3f} → APL target = {apl_target}")
        logger.info(f"[N={n}] Running {n_trials} trials ...")

        rows = []
        for trial in range(n_trials):
            row = run_trial(n, apl_target, trial)
            rows.append(row)
            all_rows.append(row)
            logger.info(
                f"  Trial {trial:2d}: {row['elapsed']:7.2f}s  "
                f"sat={'✓' if row['satisfied'] else '✗'}  "
                f"[S1={row['t_stage1']:.1f}  S2={row['t_stage2']:.1f}  "
                f"S3={row['t_stage3']:.1f}  S4={row['t_stage4']:.1f}  "
                f"S5={row['t_stage5']:.1f}  S6={row['t_stage6']:.1f}]"
            )

        sub = pd.DataFrame(rows)
        mean_t    = sub["elapsed"].mean()
        mean_s1   = sub["t_stage1"].mean()
        mean_s2   = sub["t_stage2"].mean()
        mean_s3   = sub["t_stage3"].mean()
        mean_s4   = sub["t_stage4"].mean()
        mean_s5   = sub["t_stage5"].mean()
        mean_s6   = sub["t_stage6"].mean()
        sat_rate  = sub["satisfied"].mean() * 100

        mean_times[n] = mean_t
        logger.info(
            f"[N={n}] avg={mean_t:.2f}s  sat={sat_rate:.0f}%  "
            f"| S1={mean_s1:.1f} S2={mean_s2:.1f} S3={mean_s3:.1f} "
            f"S4={mean_s4:.1f} S5={mean_s5:.1f} S6={mean_s6:.1f}"
        )

    # ── Save CSV ───────────────────────────────────────────────────────────────
    df = pd.DataFrame(all_rows)
    out_path = RESULTS_DIR / "exp22_time_complexity.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"\nRaw results saved → {out_path}")

    # ── Scaling analysis ───────────────────────────────────────────────────────
    ns    = sorted(mean_times.keys())
    times = [mean_times[n] for n in ns]

    alpha, r2 = fit_scaling(ns, times)

    logger.info("")
    logger.info("=" * 70)
    logger.info("SCALING ANALYSIS (log-log OLS)")
    logger.info("=" * 70)
    logger.info(f"  Fitted exponent α = {alpha:.3f}  (R² = {r2:.4f})")
    logger.info(f"  Interpretation   : CHDGN time ∝ O(N^{alpha:.2f})")
    logger.info("")
    logger.info(f"  {'N':>6}  {'Mean Time':>10}  {'Ratio (vs N=100)':>18}  {'Predicted (N^α)':>16}")
    logger.info("  " + "─" * 56)
    t100 = mean_times.get(100, times[0])
    n100 = ns[0]
    for n, t in zip(ns, times):
        ratio     = t / t100
        predicted = (n / n100) ** alpha
        logger.info(f"  {n:>6}  {t:>10.2f}s  {ratio:>18.2f}×  {predicted:>16.2f}×")

    # ── Per-stage breakdown ────────────────────────────────────────────────────
    logger.info("")
    logger.info("PER-STAGE TIME BREAKDOWN (mean seconds)")
    logger.info(f"  {'N':>6}  {'S1':>7}  {'S2':>7}  {'S3':>7}  {'S4':>7}  {'S5':>7}  {'S6':>7}  {'Total':>8}")
    logger.info("  " + "─" * 66)
    for n in ns:
        sub = df[df["n"] == n]
        row_means = [
            sub["t_stage1"].mean(),
            sub["t_stage2"].mean(),
            sub["t_stage3"].mean(),
            sub["t_stage4"].mean(),
            sub["t_stage5"].mean(),
            sub["t_stage6"].mean(),
        ]
        total = sub["elapsed"].mean()
        stage_str = "  ".join(f"{v:7.2f}" for v in row_means)
        logger.info(f"  {n:>6}  {stage_str}  {total:8.2f}")

    logger.info("")
    logger.info(f"Empirical complexity: O(N^{alpha:.2f})  (exp10 3-constraint baseline: O(N^2.5))")
    logger.info("Done.")


if __name__ == "__main__":
    main()
