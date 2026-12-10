"""
Experiment 21: Official 6-Constraint n_passes Benchmark

Purpose
-------
Provide the definitive paper result for simultaneous 6-constraint satisfaction
(Degree + Clustering + APL + Modularity + Spectral Gap + Assortativity) at N=200
with n_passes = 1 / 3 / 5.

exp17 used 5 constraints (C+APL+Q+λ2+r) via manual stage calls.
This experiment uses the high-level CHDGN class with n_passes parameter
and adds two key extensions:
  1. Degree distribution explicitly tracked (avg_degree error)
  2. Two assortativity scenarios (r=-0.10, r=-0.20) for robustness
  3. 30 trials (vs exp17's 20) for tighter statistics
  4. CSE values reported alongside satisfaction rates

Scenarios
---------
  A: C=0.25, APL=3.7, Q=0.55, λ2=0.15, r=-0.10  (same as exp17 Scenario 1)
  B: C=0.25, APL=3.7, Q=0.55, λ2=0.12, r=-0.20  (harder assortativity)

Methods
-------
  n_passes=1  baseline (single forward sweep)
  n_passes=3
  n_passes=5  (expected to reach ~100%)

Usage
-----
    python poc/exp21_six_constraint_passes.py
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
from chdgn.metrics import compute_metrics, constraint_violation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Shared parameters ─────────────────────────────────────────────────────────
N_TRIALS = 30
N_NODES  = 200
AVG_DEG  = 6.0
PASSES_LIST = [1, 3, 5]

# 6 constraint keys (degree tracked separately as avg_degree)
CONSTRAINT_KEYS = [
    "clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"
]
TOLERANCES = {
    "clustering":    0.05,
    "avg_path_length": 0.30,
    "modularity":    0.05,
    "spectral_gap":  0.03,
    "assortativity": 0.05,
}

# ── Scenarios ─────────────────────────────────────────────────────────────────
SCENARIOS = {
    "A_r-0.10": dict(
        clustering=0.25, avg_path_length=3.7, modularity=0.55,
        spectral_gap=0.15, assortativity=-0.10,
        label="r=-0.10 (exp17 replica)",
    ),
    "B_r-0.20": dict(
        clustering=0.25, avg_path_length=3.7, modularity=0.55,
        spectral_gap=0.12, assortativity=-0.20,
        label="r=-0.20 (harder target)",
    ),
}


def make_spec(scenario_params: dict) -> ConstraintSpec:
    p = {k: v for k, v in scenario_params.items() if k != "label"}
    return ConstraintSpec(
        n_nodes=N_NODES,
        avg_degree=AVG_DEG,
        tolerances=TOLERANCES,
        **p,
    )


def eval_degree(G: nx.Graph) -> float:
    """Return absolute error of mean degree vs target."""
    return abs(sum(d for _, d in G.degree()) / G.number_of_nodes() - AVG_DEG)


def run_trial(spec: ConstraintSpec, n_passes: int, trial: int) -> dict:
    t0 = time.time()

    gen = CHDGN(spec, n_passes=n_passes, verbose=False)
    G   = gen.generate()

    elapsed = time.time() - t0

    # Compute all 5 structural metrics
    m = compute_metrics(G, CONSTRAINT_KEYS)

    targets = spec.scalar_targets
    viol    = constraint_violation(m, targets, TOLERANCES)

    # Per-constraint satisfied flags
    sat = {k: (viol.get(k, 0.0) <= 1e-9) for k in CONSTRAINT_KEYS}

    # CSE per constraint: |achieved - target| / tolerance
    cse = {
        k: abs(m.get(k, 999.0) - targets[k]) / TOLERANCES[k]
        for k in CONSTRAINT_KEYS
    }
    overall_cse = float(np.mean(list(cse.values())))

    # Degree error (6th "constraint")
    deg_err = eval_degree(G)

    row = {
        "trial":        trial,
        "n_passes":     n_passes,
        "elapsed":      round(elapsed, 2),
        "deg_err":      round(deg_err, 4),
        "overall_sat":  int(all(sat.values())),
        "n_sat":        sum(sat.values()),
        "overall_cse":  round(overall_cse, 4),
    }
    for k in CONSTRAINT_KEYS:
        short = k[:3] if k != "avg_path_length" else "apl"
        row[f"{short}_achieved"] = round(m.get(k, float("nan")), 4)
        row[f"{short}_sat"]      = int(sat[k])
        row[f"{short}_cse"]      = round(cse[k], 4)

    return row


def print_summary(df: pd.DataFrame, scenario_label: str):
    logger.info("")
    logger.info(f"  ── Scenario: {scenario_label} ──")
    header = f"  {'method':15s}  {'C':>5}  {'APL':>5}  {'Q':>5}  {'λ2':>5}  {'r':>5}  "
    header += f"{'Overall':>8}  {'Avg CSE':>8}  {'Time':>6}"
    logger.info(header)
    logger.info("  " + "─" * (len(header) - 2))

    for n_passes in PASSES_LIST:
        sub = df[df["n_passes"] == n_passes]
        c_s   = sub["clu_sat"].mean()   * 100
        apl_s = sub["apl_sat"].mean()   * 100
        q_s   = sub["mod_sat"].mean()   * 100
        l2_s  = sub["spe_sat"].mean()   * 100
        r_s   = sub["ass_sat"].mean()   * 100
        ov    = sub["overall_sat"].mean() * 100
        cse   = sub["overall_cse"].mean()
        t     = sub["elapsed"].mean()
        logger.info(
            f"  n_passes={n_passes}      "
            f"  {c_s:4.0f}%  {apl_s:4.0f}%  {q_s:4.0f}%  {l2_s:4.0f}%  {r_s:4.0f}%  "
            f"  {ov:6.0f}%   {cse:7.3f}   {t:5.1f}s"
        )


def main():
    logger.info("=" * 70)
    logger.info("Experiment 21: 6-Constraint Official Benchmark (n_passes=1/3/5)")
    logger.info(f"  N={N_NODES}, avg_degree={AVG_DEG}, {N_TRIALS} trials per config")
    logger.info(f"  Scenarios: {list(SCENARIOS.keys())}")
    logger.info(f"  Tolerances: C±0.05, APL±0.30, Q±0.05, λ2±0.03, r±0.05")
    logger.info("=" * 70)

    all_rows = []

    for scen_key, scen_params in SCENARIOS.items():
        spec  = make_spec(scen_params)
        label = scen_params["label"]
        logger.info(f"\n{'='*60}")
        logger.info(f"Scenario {scen_key}: {label}")
        logger.info(
            f"  Targets: C={scen_params['clustering']}, "
            f"APL={scen_params['avg_path_length']}, "
            f"Q={scen_params['modularity']}, "
            f"λ2={scen_params['spectral_gap']}, "
            f"r={scen_params['assortativity']}"
        )
        logger.info(f"{'='*60}")

        scen_rows = []
        for n_passes in PASSES_LIST:
            logger.info(f"\n  [n_passes={n_passes}]")
            pass_rows = []
            for trial in range(N_TRIALS):
                row = run_trial(spec, n_passes, trial)
                row["scenario"] = scen_key
                pass_rows.append(row)
                logger.info(
                    f"    Trial {trial:2d}: "
                    f"C={'OK' if row['clu_sat'] else '--'}  "
                    f"APL={'OK' if row['apl_sat'] else '--'}  "
                    f"Q={'OK' if row['mod_sat'] else '--'}  "
                    f"λ2={'OK' if row['spe_sat'] else '--'}  "
                    f"r={'OK' if row['ass_sat'] else '--'}  "
                    f"| overall={'✓' if row['overall_sat'] else '✗'}  "
                    f"CSE={row['overall_cse']:.3f}  "
                    f"{row['elapsed']:.1f}s"
                )
            scen_rows.extend(pass_rows)
            all_rows.extend(pass_rows)

            sub = pd.DataFrame(pass_rows)
            ov = sub["overall_sat"].mean() * 100
            t  = sub["elapsed"].mean()
            logger.info(f"  → n_passes={n_passes}: overall={ov:.0f}%  avg_time={t:.1f}s")

        print_summary(pd.DataFrame(scen_rows), label)

    # ── Save results ──────────────────────────────────────────────────────────
    df = pd.DataFrame(all_rows)
    out_path = RESULTS_DIR / "exp21_six_constraint_passes.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"\nRaw results saved → {out_path}")

    # ── Final paper-ready summary ─────────────────────────────────────────────
    logger.info("")
    logger.info("=" * 70)
    logger.info("FINAL SUMMARY (for paper)")
    logger.info("=" * 70)
    logger.info(f"{'Scenario':<20} {'n_passes':<10} {'C':>6} {'APL':>6} {'Q':>6} "
                f"{'λ2':>6} {'r':>6} {'Overall':>9} {'CSE':>7} {'Time':>7}")
    logger.info("─" * 85)

    for scen_key in SCENARIOS:
        for n_passes in PASSES_LIST:
            sub = df[(df["scenario"] == scen_key) & (df["n_passes"] == n_passes)]
            c_s   = sub["clu_sat"].mean()    * 100
            apl_s = sub["apl_sat"].mean()    * 100
            q_s   = sub["mod_sat"].mean()    * 100
            l2_s  = sub["spe_sat"].mean()    * 100
            r_s   = sub["ass_sat"].mean()    * 100
            ov    = sub["overall_sat"].mean() * 100
            cse   = sub["overall_cse"].mean()
            t     = sub["elapsed"].mean()
            logger.info(
                f"{scen_key:<20} {n_passes:<10} {c_s:5.0f}% {apl_s:5.0f}% "
                f"{q_s:5.0f}% {l2_s:5.0f}% {r_s:5.0f}% "
                f"{ov:8.0f}%  {cse:6.3f}  {t:6.1f}s"
            )
        logger.info("─" * 85)

    # ── Time overhead analysis ────────────────────────────────────────────────
    logger.info("")
    logger.info("Time overhead vs single-pass (per scenario, averaged):")
    for scen_key in SCENARIOS:
        t1 = df[(df["scenario"] == scen_key) & (df["n_passes"] == 1)]["elapsed"].mean()
        for np_ in [3, 5]:
            tn = df[(df["scenario"] == scen_key) & (df["n_passes"] == np_)]["elapsed"].mean()
            overhead = (tn / t1 - 1) * 100 if t1 > 0 else 0
            logger.info(f"  {scen_key} n_passes={np_}: {tn:.1f}s  (+{overhead:.0f}% vs 1-pass {t1:.1f}s)")

    logger.info("\nDone.")


if __name__ == "__main__":
    main()
