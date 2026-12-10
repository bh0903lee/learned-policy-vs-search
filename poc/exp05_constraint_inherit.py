"""
Experiment 05: Constraint Inheritance Rate (CIR)
각 Stage 완료 후 이전 Stage에서 달성한 지표가 여전히 만족되는지 측정.
CIR_k = P(이전 지표들 모두 허용 오차 내) after Stage k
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


def run_inherit_trial(spec: ConstraintSpec) -> dict:
    gen = CHDGN(spec, verbose=False)
    t0 = time.time()
    gen.generate()
    elapsed = time.time() - t0

    report = gen.last_report
    row = {"elapsed_sec": elapsed}

    if report is None:
        return row

    for sr in report.stage_reports:
        stage_short = sr.stage_name.split(":")[0].strip().replace(" ", "_")
        for k, v in sr.violations_after.items():
            row[f"{stage_short}_viol_{k}"] = v
            tol = spec.tolerances.get(k, 0.05)
            row[f"{stage_short}_sat_{k}"] = v <= tol

        # Inheritance: check previous stages
        for k, preserved in sr.inheritance_check.items():
            row[f"{stage_short}_inherit_{k}"] = float(preserved)

    return row


def main(n_nodes: int = 200, avg_degree: float = 6.0, n_trials: int = 10):
    # Full 3-stage spec (achievable targets for CIR measurement)
    spec = ConstraintSpec(
        n_nodes=n_nodes,
        avg_degree=avg_degree,
        clustering=0.25,
        avg_path_length=3.7,
        modularity=0.55,
    )

    print(f"Constraint Inheritance Test: N={n_nodes}, {n_trials} trials")
    print(f"Targets: {spec.scalar_targets}")

    rows = []
    for trial in range(n_trials):
        row = run_inherit_trial(spec)
        row["trial"] = trial
        rows.append(row)
        print(f"  trial {trial+1}/{n_trials}: t={row['elapsed_sec']:.1f}s")

    df = pd.DataFrame(rows)
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "exp05_constraint_inherit.csv", index=False)

    # Print CIR summary
    print(f"\n{'='*50}")
    print("Constraint Inheritance Summary:")
    inherit_cols = [c for c in df.columns if "_inherit_" in c]
    if inherit_cols:
        for col in inherit_cols:
            cir = df[col].mean()
            print(f"  {col:45s}: CIR = {cir*100:.1f}%")
    else:
        print("  (No inheritance data in report — check StageReport.inheritance_check)")

    print(f"\n[exp05] Results saved to {out_dir}/exp05_constraint_inherit.csv")
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-nodes", type=int, default=200)
    parser.add_argument("--avg-degree", type=float, default=6.0)
    parser.add_argument("--n-trials", type=int, default=10)
    args = parser.parse_args()
    main(args.n_nodes, args.avg_degree, args.n_trials)
