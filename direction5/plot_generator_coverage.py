"""
plot_generator_coverage.py — visualize 260712_타깃재실험.md §2.1 "생성기별 커버 영역".

The §2.1 table already gives per-generator z-scores (vs global mean) for the 5 metrics — i.e. which corner of
metric space each generator covers. Two views:
  (1) fig_generator_heatmap.png — generator × metric z-score heatmap (diverging, centered at 0):
      reads at a glance "rgg/soft_rgg = high C·L·Q·r / low λ2 corner", "extended_ba = low Q / high λ2 (opposite)",
      "relaxed_caveman = max Q", "holme_kim = min r", "ws = center (weak)".
  (2) fig_generator_pca.png — PCA 2D of the z-score rows: generators spread to different corners; WS in the middle.

Data are the published z-scores (no sampling). Run: python plot_generator_coverage.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({"pdf.fonttype":42, "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
                            "xtick.labelsize": 12, "ytick.labelsize": 12})
RES = Path(__file__).parent / "results"
METRICS = ["C", "⟨ℓ⟩", "Q", "λ2", "r"]
# 260712_타깃재실험.md §2.1 (z-score vs global mean)
Z = {
    "rgg":             [1.34, 1.99, 1.32, -1.20, 1.82],
    "soft_rgg":        [1.23, 1.33, 1.11, -1.17, 1.71],
    "relaxed_caveman": [0.47, -0.14, 0.82, -0.50, -0.30],
    "newman_watts":    [0.37, -0.44, -0.04, -0.13, -0.13],
    "ws":              [-0.35, -0.24, -0.09, -0.00, -0.59],
    "holme_kim":       [0.13, -0.67, -0.61, 0.44, -1.04],
    "sbm":             [-1.17, -0.50, -0.46, 0.23, -0.48],
    "gaussian_part":   [-1.09, -0.56, -0.49, 0.57, -0.33],
    "extended_ba":     [-0.93, -0.76, -1.55, 1.76, -0.65],
}


def heatmap():
    gens = list(Z); M = np.array([Z[g] for g in gens])
    fig, ax = plt.subplots(figsize=(6.0, 4.4))
    vmax = np.abs(M).max()
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(METRICS))); ax.set_xticklabels(METRICS)
    ax.set_yticks(range(len(gens))); ax.set_yticklabels(gens)
    for i in range(len(gens)):
        for j in range(len(METRICS)):
            ax.text(j, i, f"{M[i,j]:+.2f}", ha="center", va="center",
                    color="white" if abs(M[i, j]) > 0.7 else "black", fontsize=11.5)
    (lambda *a,**k: None)("Generator coverage of 5-metric space\n(z-score vs global mean; + = high region, − = low)")
    plt.colorbar(im, label="z-score", fraction=0.046, pad=0.04)
    ax.axhline(4.5, color="k", lw=0.6, ls=":")  # ws row separator-ish
    fig.tight_layout(); p = RES / "fig_generator_heatmap.png"; fig.savefig(p, dpi=300); plt.close(fig); return p


def pca():
    gens = list(Z); M = np.array([Z[g] for g in gens])
    U, S, Vt = np.linalg.svd(M - M.mean(0), full_matrices=False)
    sc = U[:, :2] * S[:2]; evr = (S ** 2 / (S ** 2).sum())[:2]
    fig, ax = plt.subplots(figsize=(7.4, 7.4))
    ax.axhline(0, color="gray", lw=0.6); ax.axvline(0, color="gray", lw=0.6)
    hi = {"rgg", "soft_rgg"}; opp = {"extended_ba"}; q = {"relaxed_caveman"}
    for i, g in enumerate(gens):
        c = "#d62728" if g in hi else ("#1f77b4" if g in opp else ("#2ca02c" if g in q else ("#999" if g == "ws" else "#555")))
        ax.scatter(sc[i, 0], sc[i, 1], s=110, color=c, edgecolor="k", zorder=3)
        ax.annotate(g, (sc[i, 0], sc[i, 1]), xytext=(5, 4), textcoords="offset points", fontsize=11)
    ax.set_xlabel(f"PC1 ({evr[0]*100:.0f}%)"); ax.set_ylabel(f"PC2 ({evr[1]*100:.0f}%)")
    (lambda *a,**k: None)("Generators occupy different corners of metric space\n(PCA of §2.1 z-scores; WS = center = weak coverage)")
    fig.tight_layout(); p = RES / "fig_generator_pca.png"; fig.savefig(p, dpi=300); plt.close(fig); return p


if __name__ == "__main__":
    print("wrote", heatmap()); print("wrote", pca())
