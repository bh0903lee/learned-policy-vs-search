"""
Visualize POC experiment results.
Generates figures for each experiment.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


RESULTS_DIR = Path(__file__).parent / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

METRIC_LABELS = {
    "clustering": "Clustering",
    "avg_path_length": "Avg Path Length",
    "modularity": "Modularity",
    "spectral_gap": "Spectral Gap",
}


def plot_exp01_single_stage():
    csv = RESULTS_DIR / "exp01_single_stage.csv"
    if not csv.exists():
        print("[exp01] CSV not found, skipping plot.")
        return

    df = pd.read_csv(csv)
    experiments = df["experiment"].unique()

    error_cols = [c for c in df.columns if c.startswith("error_")]
    metrics = [c.replace("error_", "") for c in error_cols]
    sat_cols = [f"satisfied_{m}" for m in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Mean error per experiment
    means = []
    for exp in experiments:
        sub = df[df["experiment"] == exp]
        errs = [sub[c].mean() for c in error_cols if c in sub.columns]
        means.append(np.mean(errs) if errs else float("nan"))

    axes[0].barh(experiments, means, color="steelblue", alpha=0.8)
    axes[0].axvline(0.05, color="red", linestyle="--", label="Tolerance (0.05)")
    axes[0].set_xlabel("Mean Constraint Error")
    axes[0].set_title("Exp01: Mean Error per Experiment")
    axes[0].legend()

    # Satisfaction rate per experiment
    sat_rates = []
    for exp in experiments:
        sub = df[df["experiment"] == exp]
        sc = [s for s in sat_cols if s in sub.columns]
        rates = sub[sc].mean().mean() if sc else float("nan")
        sat_rates.append(rates * 100)

    axes[1].barh(experiments, sat_rates, color="forestgreen", alpha=0.8)
    axes[1].axvline(80, color="orange", linestyle="--", label="Target (80%)")
    axes[1].set_xlabel("Satisfaction Rate (%)")
    axes[1].set_title("Exp01: Satisfaction Rate per Experiment")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(FIG_DIR / "exp01_single_stage.png", dpi=120)
    plt.close(fig)
    print(f"[exp01] Figure saved: {FIG_DIR}/exp01_single_stage.png")


def plot_exp02_multi_constraint():
    summary_csv = RESULTS_DIR / "exp02_multi_constraint_summary.csv"
    if not summary_csv.exists():
        print("[exp02] Summary CSV not found, skipping plot.")
        return

    df = pd.read_csv(summary_csv)

    metric_cols = [c for c in df.columns if c.startswith("mean_error_")]
    metrics = [c.replace("mean_error_", "") for c in metric_cols]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(df))
    width = 0.8 / max(len(metrics), 1)
    for i, (col, label) in enumerate(zip(metric_cols, metrics)):
        axes[0].bar(x + i * width, df[col], width, label=METRIC_LABELS.get(label, label), alpha=0.8)
    axes[0].set_xticks(x + width * (len(metrics) - 1) / 2)
    axes[0].set_xticklabels(df["scenario"])
    axes[0].axhline(0.05, color="red", linestyle="--", label="Tolerance (0.05)")
    axes[0].set_ylabel("Mean Error")
    axes[0].set_title("Exp02: Constraint Error per Scenario")
    axes[0].legend(fontsize=8)

    axes[1].bar(df["scenario"], df["overall_sat_rate"] * 100, color="steelblue", alpha=0.8)
    axes[1].axhline(80, color="orange", linestyle="--", label="Target (80%)")
    axes[1].set_ylabel("Overall Satisfaction Rate (%)")
    axes[1].set_title("Exp02: Overall Satisfaction Rate")
    axes[1].legend()
    axes[1].set_ylim(0, 110)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "exp02_multi_constraint.png", dpi=120)
    plt.close(fig)
    print(f"[exp02] Figure saved: {FIG_DIR}/exp02_multi_constraint.png")


def plot_exp03_scale():
    csv = RESULTS_DIR / "exp03_scale_test.csv"
    if not csv.exists():
        print("[exp03] CSV not found, skipping plot.")
        return

    df = pd.read_csv(csv)
    grouped = df.groupby("n_nodes")["elapsed_sec"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(grouped["n_nodes"], grouped["mean"], yerr=grouped["std"],
                marker="o", linewidth=2, capsize=4, color="steelblue", label="CHDGN")
    ax.axhline(60, color="red", linestyle="--", label="60s target")
    ax.set_xlabel("Number of Nodes (N)")
    ax.set_ylabel("Generation Time (s)")
    ax.set_title("Exp03: Scalability — Generation Time vs. N")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "exp03_scale.png", dpi=120)
    plt.close(fig)
    print(f"[exp03] Figure saved: {FIG_DIR}/exp03_scale.png")


def plot_exp04_baseline():
    csv = RESULTS_DIR / "exp04_baseline_compare.csv"
    if not csv.exists():
        print("[exp04] CSV not found, skipping plot.")
        return

    df = pd.read_csv(csv)
    methods = df["method"].unique()
    metric_err_cols = [c for c in df.columns if c.startswith("error_")]
    metrics = [c.replace("error_", "") for c in metric_err_cols]

    mean_errors = {}
    for method in methods:
        sub = df[df["method"] == method]
        mean_errors[method] = {m: sub[f"error_{m}"].mean() for m in metrics if f"error_{m}" in sub.columns}

    x = np.arange(len(metrics))
    width = 0.8 / max(len(methods), 1)
    colors = {"CHDGN": "steelblue", "ER": "tomato", "BA": "darkorange", "WS": "forestgreen"}

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, method in enumerate(methods):
        vals = [mean_errors[method].get(m, float("nan")) for m in metrics]
        ax.bar(x + i * width, vals, width, label=method,
               color=colors.get(method, "gray"), alpha=0.8)

    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels([METRIC_LABELS.get(m, m) for m in metrics])
    ax.axhline(0.05, color="black", linestyle="--", linewidth=1.5, label="Tolerance (0.05)")
    ax.set_ylabel("Mean Constraint Error")
    ax.set_title("Exp04: CHDGN vs. Baselines (lower is better)")
    ax.legend()

    plt.tight_layout()
    fig.savefig(FIG_DIR / "exp04_baseline.png", dpi=120)
    plt.close(fig)
    print(f"[exp04] Figure saved: {FIG_DIR}/exp04_baseline.png")


def main():
    print("Generating figures...")
    plot_exp01_single_stage()
    plot_exp02_multi_constraint()
    plot_exp03_scale()
    plot_exp04_baseline()
    print(f"\nAll figures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
