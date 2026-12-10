"""
exp_d5_15 — generator COVERAGE MAP + feasibility ATLAS of the 5-metric space (Paper A/B, user idea).

Idea (user): in our 5-metric space, different generators cover different regions (WS one area, soft-RGG another,
SBM another, Holme-Kim another), and some regions are structurally IMPOSSIBLE (Cheeger-like). Draw the map.

Reuses the exp_d5_14 cloud (results/exp_d5_14_div_raw.csv: ~1200 graphs, 10 generators, 5 metrics each) — no
new sampling. Produces:
  (1) PCA(5->2) scatter of the metric cloud, colored by generator = "which generator covers where".
  (2) interpretable metric-pair panels (Q-r, C-λ₂, C-Q, L-r).
  (3) feasibility atlas: grid the plane, mark cells with cloud support as FEASIBLE, empty cells (that
      independent-uniform LHS targets fall into) as INFEASIBLE (Cheeger wall). Report feasible-area fraction.
  (4) per-generator region summary CSV: centroid + spread + which metric each generator maximizes/minimizes.
Outputs: results/exp_d5_15_map_*.png (figure) + results/exp_d5_15_coverage_summary.csv.

Usage: PY exp_d5_15_coverage_map.py [--tag div]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import d5_io

METS = ["C", "L", "Q", "lam2", "r"]
EXP = "exp_d5_15"


def load_cloud(tag):
    raw = pd.read_csv(d5_io.RES / f"exp_d5_14_{tag}_raw.csv").dropna(subset=METS)
    return raw


def make_map(tag="div"):
    raw = load_cloud(tag)
    X = raw[METS].values.astype(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    gens = sorted(raw["generator"].unique())
    cmap = plt.get_cmap("tab10")
    gcolor = {g: cmap(i % 10) for i, g in enumerate(gens)}

    pca = PCA(n_components=2).fit(Z)
    P = pca.transform(Z)
    evr = pca.explained_variance_ratio_

    # infeasible atlas: independent-uniform LHS in metric space -> project -> which fall outside cloud support
    rng = np.random.default_rng(0)
    lo, hi = X.min(0), X.max(0)
    lhs = lo + rng.random((4000, 5)) * (hi - lo)
    Zl = (lhs - mu) / sd
    Pl = pca.transform(Zl)
    # feasible if a cloud point is within a small radius in full 5-D z-space
    from scipy.spatial import cKDTree
    tree = cKDTree(Z)
    dintra = np.median(tree.query(Z, k=2)[0][:, 1])
    dl, _ = tree.query(Zl, k=1)
    feas_mask = dl < 3 * dintra
    feas_frac = float(feas_mask.mean())

    # ── figure: 6 panels ──
    fig, ax = plt.subplots(2, 3, figsize=(18, 11))
    # panel 0: PCA colored by generator
    a = ax[0, 0]
    for g in gens:
        m = raw["generator"] == g
        a.scatter(P[m.values, 0], P[m.values, 1], s=10, alpha=0.5, color=gcolor[g], label=g)
    a.set_title(f"PCA(5→2) by generator  (PC1 {evr[0]*100:.0f}%, PC2 {evr[1]*100:.0f}%)")
    a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.legend(fontsize=7, ncol=2, markerscale=1.5)
    # panel 1: feasibility atlas in PCA plane
    a = ax[0, 1]
    a.scatter(Pl[~feas_mask, 0], Pl[~feas_mask, 1], s=4, color="lightgray", alpha=0.4, label=f"INFEASIBLE ({100*(1-feas_frac):.0f}%)")
    a.scatter(Pl[feas_mask, 0], Pl[feas_mask, 1], s=6, color="tab:green", alpha=0.6, label=f"feasible ({100*feas_frac:.0f}%)")
    a.set_title("Feasibility atlas (independent-uniform 5-metric targets)")
    a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.legend(fontsize=8)
    # panels 2-5: metric pairs colored by generator
    pairs = [("Q", "r"), ("C", "lam2"), ("C", "Q"), ("L", "r")]
    for idx, (mx, my) in enumerate(pairs):
        a = ax.flat[2 + idx]
        ix, iy = METS.index(mx), METS.index(my)
        for g in gens:
            m = (raw["generator"] == g).values
            a.scatter(X[m, ix], X[m, iy], s=9, alpha=0.5, color=gcolor[g])
        a.set_title(f"{mx} vs {my} (by generator)")
        a.set_xlabel(mx); a.set_ylabel(my)
    fig.suptitle("Generator coverage map & feasibility atlas of the 5-metric space (N=200, ⟨k⟩≈6)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    p_png = d5_io.RES / f"{EXP}_map_{tag}.png"
    fig.savefig(p_png, dpi=110); plt.close(fig)

    # ── per-generator region summary ──
    rows = []
    for g in gens:
        sub = raw[raw["generator"] == g][METS]
        row = {"generator": g, "n": len(sub)}
        for m in METS:
            row[f"{m}_mean"] = round(float(sub[m].mean()), 3)
        # which metrics this generator pushes to extremes vs global
        for m in METS:
            gz = (sub[m].mean() - raw[m].mean()) / (raw[m].std() + 1e-9)
            row[f"{m}_z"] = round(float(gz), 2)   # +z = this generator covers HIGH-m region, -z = LOW-m
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(d5_io.RES / f"{EXP}_coverage_summary.csv", index=False)

    print(f"[map] wrote {p_png.name} + coverage_summary.csv ({len(raw)} graphs, {len(gens)} generators)")
    print(f"[atlas] feasible area fraction = {100*feas_frac:.1f}%  (=> {100*(1-feas_frac):.0f}% of metric space INFEASIBLE at ⟨k⟩=6)")
    print("\n=== which region each generator covers (z vs global mean; +high/-low) ===")
    print(summ[["generator"] + [f"{m}_z" for m in METS]].to_string(index=False))
    return summ, feas_frac


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="div"); a = ap.parse_args()
    make_map(a.tag)


if __name__ == "__main__":
    main()
