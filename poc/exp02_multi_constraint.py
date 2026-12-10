"""
Experiment 02: Multi-Constraint (5개 동시 만족)
5개 지표를 동시에 지정하고 CHDGN이 얼마나 잘 만족하는지 측정.
단계별 metrics 추이도 기록 (stage report 활용).
"""

import sys
import time
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics

logging.basicConfig(level=logging.WARNING)


def run_multi_experiment(spec: ConstraintSpec, n_trials: int = 5) -> dict:
    trial_rows = []
    stage_rows = []

    for trial in range(n_trials):
        gen = CHDGN(spec, verbose=False)
        t0 = time.time()
        G = gen.generate()
        elapsed = time.time() - t0

        report = gen.last_report
        metrics = compute_metrics(G)

        # Final row
        row = {"trial": trial, "elapsed_sec": elapsed}
        for k, target in spec.scalar_targets.items():
            val = metrics.get(k, float("nan"))
            tol = spec.tolerances.get(k, 0.05)
            err = abs(float(val) - float(target))
            row[f"target_{k}"] = target
            row[f"val_{k}"] = float(val)
            row[f"error_{k}"] = err
            row[f"satisfied_{k}"] = err <= tol
        trial_rows.append(row)

        # Per-stage rows
        if report:
            for sr in report.stage_reports:
                for k, v in sr.violations_after.items():
                    stage_rows.append({
                        "trial": trial,
                        "stage": sr.stage_name,
                        "metric": k,
                        "violation": v,
                        "elapsed_sec": sr.elapsed_sec,
                    })

        # Console summary
        satisfied = sum(1 for k in spec.scalar_targets
                        if abs(metrics.get(k, 999) - spec.scalar_targets[k]) <= spec.tolerances.get(k, 0.05))
        total = len(spec.scalar_targets)
        print(f"  trial {trial+1}/{n_trials}: {satisfied}/{total} satisfied  [{elapsed:.1f}s]")
        for k, target in spec.scalar_targets.items():
            val = metrics.get(k, float("nan"))
            tol = spec.tolerances.get(k, 0.05)
            status = "✓" if abs(float(val) - target) <= tol else "✗"
            print(f"    {status} {k:22s}: got={float(val):.4f}, target={target:.4f}±{tol}")

    return {
        "trials": pd.DataFrame(trial_rows),
        "stages": pd.DataFrame(stage_rows) if stage_rows else pd.DataFrame(),
    }


def main(n_nodes: int = 200, avg_degree: float = 6.0, n_trials: int = 5):
    # Natural ER stats for N=200, k=6: C~0.04, APL~3.1, Q~0.39
    # Natural WS stats for N=200, k=6, p=0.2: C~0.32, APL~3.75, Q~0.63

    # Natural ER: C~0.04, APL~3.1, Q~0.39
    # Natural WS (p=0.2): C~0.32, APL~3.75, Q~0.63

    # Scenario A: ER-like (low C, natural APL, natural Q) — all achievable from ER base
    spec_A = ConstraintSpec(
        n_nodes=n_nodes,
        avg_degree=avg_degree,
        clustering=0.08,     # slight increase from ER ~0.04
        avg_path_length=3.1, # ER natural ~3.1
        modularity=0.40,     # ER natural ~0.39
    )

    # Scenario B: WS-medium (C=0.25, all within WS p=0.25 natural range)
    spec_B = ConstraintSpec(
        n_nodes=n_nodes,
        avg_degree=avg_degree,
        clustering=0.25,     # WS(p=0.25): ~0.25
        avg_path_length=3.7, # WS(p=0.25): ~3.6
        modularity=0.55,     # WS(p=0.25): ~0.58
    )

    # Scenario C: WS-high (C=0.30, standard WS)
    spec_C = ConstraintSpec(
        n_nodes=n_nodes,
        avg_degree=avg_degree,
        clustering=0.30,     # WS(p=0.20): ~0.32
        avg_path_length=3.8, # WS(p=0.20): ~3.75
        modularity=0.60,     # WS(p=0.20): ~0.63
    )

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)

    scenarios = [("A_Moderate", spec_A), ("B_Tight", spec_B), ("C_PowerLaw", spec_C)]
    summary_rows = []

    for scenario_name, spec in scenarios:
        print(f"\n{'='*60}")
        print(f"Scenario {scenario_name}: N={n_nodes}, <k>={avg_degree}")
        print(f"  Targets: {spec.scalar_targets}")

        results = run_multi_experiment(spec, n_trials)
        trials_df = results["trials"]

        trials_df.to_csv(out_dir / f"exp02_{scenario_name}_trials.csv", index=False)
        if not results["stages"].empty:
            results["stages"].to_csv(out_dir / f"exp02_{scenario_name}_stages.csv", index=False)

        print(f"\n  === Scenario {scenario_name} Summary ===")
        row = {"scenario": scenario_name, "n_nodes": n_nodes, "avg_degree": avg_degree}
        all_sat = []
        for k in spec.scalar_targets:
            err_col = f"error_{k}"
            sat_col = f"satisfied_{k}"
            if err_col in trials_df.columns:
                mean_err = trials_df[err_col].mean()
                sat_rate = trials_df[sat_col].mean()
                all_sat.append(sat_rate)
                row[f"mean_error_{k}"] = mean_err
                row[f"sat_rate_{k}"] = sat_rate
                print(f"    {k:22s}: error={mean_err:.4f}, satisfied={sat_rate*100:.0f}%")
        row["overall_sat_rate"] = np.mean(all_sat) if all_sat else 0.0
        row["mean_time"] = trials_df["elapsed_sec"].mean()
        summary_rows.append(row)
        print(f"    {'overall':22s}: {row['overall_sat_rate']*100:.0f}%, time={row['mean_time']:.1f}s")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "exp02_multi_constraint_summary.csv", index=False)
    print(f"\n[exp02] Results saved to {out_dir}/")
    return summary_df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-nodes", type=int, default=200)
    parser.add_argument("--avg-degree", type=float, default=6.0)
    parser.add_argument("--n-trials", type=int, default=5)
    args = parser.parse_args()
    main(args.n_nodes, args.avg_degree, args.n_trials)
