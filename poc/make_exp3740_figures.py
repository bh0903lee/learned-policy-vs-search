"""
Figures for the exp37-40 follow-up study (260702). Reads the result CSVs and writes
publication-style PDFs+PNGs into paper/figs/ (new files; does not modify existing
paper figures or the paper itself).

Figures
  fig_frontier         : (Q(S), lambda_2) scatter of 600 graphs + Cheeger ceiling
                         1-2Q(S); the empirical attainable-frontier replacement for
                         the 5-point fig_cheeger.
  fig_random300        : learned vs fixed vs random+early-stop on 900 targets --
                         mean+/-CI bars + per-target paired-difference histogram.
  fig_ablation300      : 300-target ablation, mean+/-CI with drop-vs-full annotation.
  fig_scale_grid       : (N, <k>) five-constraint satisfaction heatmaps (fixed & rand).

Run:
    python poc/make_exp3740_figures.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).parent / "results"
OUT = Path(__file__).parent.parent / "paper" / "figs"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, GREEN, RED, GRAY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#7f7f7f"


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


def fig_frontier():
    d = pd.read_csv(R / "exp38_frontier.csv")
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    fams = {"WS": BLUE, "SBM": GREEN, "SBM4": "#9467bd", "ER": GRAY, "BA": ORANGE}
    for fam, c in fams.items():
        s = d[d["family"] == fam]
        ax.scatter(s["Q"], s["l2"], s=16, c=c, alpha=0.6, label=fam, edgecolors="none")
    qs = np.linspace(d["Q"].min(), d["Q"].max(), 100)
    ax.plot(qs, 1 - 2 * qs, "k--", lw=1.8, label=r"Cheeger ceiling $1-2Q(S)$")
    ax.fill_between(qs, 1 - 2 * qs, ax.get_ylim()[1], color=RED, alpha=0.07)
    ax.text(0.42, 0.28, "forbidden\n(high $Q$, high $\\lambda_2$)", color=RED,
            fontsize=9, ha="center")
    ax.set_xlabel(r"balanced-bisection modularity $Q(S)$")
    ax.set_ylabel(r"spectral gap $\lambda_2$")
    ax.set_title(r"Attainable $(Q,\lambda_2)$ region vs. the Cheeger bound (600 graphs)")
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.25)
    save(fig, "fig_frontier")


def fig_random300():
    d = pd.read_csv(R / "exp37_random300_raw.csv")
    meth = [("fixed_sat", "fixed", BLUE), ("learned_sat", "learned", ORANGE),
            ("rand_sat", "rand+early", GREEN)]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(9.2, 4.0),
                                 gridspec_kw={"width_ratios": [1, 1.25]})
    # bars mean +/- 95% CI
    for i, (col, lab, c) in enumerate(meth):
        v = d[col].values
        m = v.mean(); ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
        a0.bar(i, m, yerr=ci, color=c, alpha=0.85, capsize=5, width=0.6)
        a0.text(i, m + ci + 1, f"{m:.1f}", ha="center", fontsize=9)
    a0.set_xticks(range(3)); a0.set_xticklabels([m[1] for m in meth])
    a0.set_ylabel("all-five satisfaction (%)")
    a0.set_ylim(80, 96)
    a0.set_title("mean $\\pm$ 95% CI", fontsize=10)
    a0.grid(axis="y", alpha=0.25)
    # paired difference histograms vs fixed
    a1.hist(d["learned_sat"] - d["fixed_sat"], bins=np.arange(-105, 106, 15),
            color=ORANGE, alpha=0.55, label="learned $-$ fixed")
    a1.hist(d["rand_sat"] - d["fixed_sat"], bins=np.arange(-105, 106, 15),
            color=GREEN, alpha=0.45, label="rand $-$ fixed")
    a1.axvline(0, color="k", lw=1)
    a1.axvline((d["learned_sat"] - d["fixed_sat"]).mean(), color=ORANGE, ls="--", lw=2)
    a1.axvline((d["rand_sat"] - d["fixed_sat"]).mean(), color=GREEN, ls="--", lw=2)
    a1.set_xlabel("per-target satisfaction difference (pp)")
    a1.set_ylabel("targets")
    a1.set_title("paired difference vs. fixed", fontsize=10)
    a1.legend(fontsize=8)
    a1.grid(alpha=0.25)
    fig.suptitle("900 random targets:  learned$-$fixed$=-3.7$ (p=.003),  "
                 "rand$-$fixed$=+0.4$ (p=.66)", fontsize=11, y=1.02)
    fig.tight_layout()
    save(fig, "fig_random300")


def fig_ablation300():
    d = pd.read_csv(R / "exp39_random300_ablation_summary.csv")
    order = ["full", "no_fiedler_pe", "no_bridge", "random_policy", "rand_nobridge"]
    d = d.set_index("variant").loc[[v for v in order if v in d["variant"].values]
                                   if False else order].reset_index()
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    xs = np.arange(len(d))
    cols = [BLUE if v == "full" else (GREEN if "rand" in v or v == "random_policy"
            else GRAY) for v in d["variant"]]
    ax.bar(xs, d["mean_sat"], yerr=d["ci95"], color=cols, alpha=0.85, capsize=4, width=0.62)
    for i, r in d.iterrows():
        ax.text(i, r["mean_sat"] + r["ci95"] + 0.4, f"{r['mean_sat']:.1f}",
                ha="center", fontsize=8)
        if r["variant"] != "full":
            tag = "*" if not r["drop_overlaps_0"] else ""
            ax.text(i, 84.0, f"$\\Delta${r['drop_vs_full']:+.1f}{tag}", ha="center",
                    fontsize=8, color=(RED if not r["drop_overlaps_0"] else GRAY))
    ax.set_xticks(xs); ax.set_xticklabels(d["variant"], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("all-five satisfaction (%)")
    ax.set_ylim(83, 97)
    ax.set_title("300-target ablation (drop vs. full; * = 95% CI excludes 0)")
    ax.grid(axis="y", alpha=0.25)
    save(fig, "fig_ablation300")


def fig_scale_grid():
    d = pd.read_csv(R / "exp40_scale_summary.csv")
    Ns = sorted(d["N"].unique()); ks = sorted(d["k"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, col, title in [(axes[0], "fixed_sat", "fixed $n_{passes}{=}5$"),
                           (axes[1], "rand_sat", "rand + early-stop")]:
        M = np.zeros((len(ks), len(Ns)))
        for i, k in enumerate(ks):
            for j, N in enumerate(Ns):
                M[i, j] = d[(d.N == N) & (d.k == k)][col].values[0]
        im = ax.imshow(M, origin="lower", cmap="viridis", vmin=60, vmax=100, aspect="auto")
        ax.set_xticks(range(len(Ns))); ax.set_xticklabels(Ns)
        ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks)
        ax.set_xlabel("N"); ax.set_ylabel(r"$\langle k\rangle$")
        ax.set_title(title)
        for i in range(len(ks)):
            for j in range(len(Ns)):
                ax.text(j, i, f"{M[i,j]:.0f}", ha="center", va="center",
                        color="w" if M[i, j] < 85 else "k", fontsize=9)
    fig.colorbar(im, ax=axes, fraction=0.035, pad=0.04, label="all-five sat (%)")
    fig.suptitle(r"Five-constraint satisfaction across scale (targets re-solved per $N,\langle k\rangle$)")
    save(fig, "fig_scale_grid")


if __name__ == "__main__":
    print("Rendering exp37-40 follow-up figures ...")
    fig_frontier()
    fig_random300()
    fig_ablation300()
    fig_scale_grid()
    print("Done.")
