"""
Experiment 44 (260702_output §C.2/H): visualize the random-target set.

No new run -- renders the 900 random feasible targets from exp37 (their 5-D
descriptor vectors and per-method satisfaction) as (a) a parallel-coordinates plot
colored by whether the fixed schedule satisfied the target, and (b) a (C, lambda_2)
coverage scatter colored by satisfaction, so a reader can see where in
descriptor-space the failures concentrate. New file; reads exp37 CSV only.

Usage
-----
    python poc/exp44_target_viz.py
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).parent / "results"
OUT = Path(__file__).parent.parent / "paper" / "figs"
d = pd.read_csv(R / "exp37_random300_raw.csv")
cols = ["t_clustering", "t_avg_path_length", "t_modularity", "t_spectral_gap", "t_assortativity"]
labs = [r"$C$", r"$\langle\ell\rangle$", r"$Q$", r"$\lambda_2$", r"$r$"]
GREEN, RED = "#2ca02c", "#d62728"

fig, (a0, a1) = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})

# --- parallel coordinates (min-max normalized per axis) ---
X = d[cols].values.astype(float)
mn, mx = X.min(0), X.max(0)
Xn = (X - mn) / np.maximum(mx - mn, 1e-9)
sat = d["fixed_sat"].values >= 50
order = np.argsort(sat)                      # draw failures on top
for i in order:
    a0.plot(range(5), Xn[i], color=(GREEN if sat[i] else RED),
            alpha=0.05 if sat[i] else 0.35, lw=0.6)
a0.set_xticks(range(5)); a0.set_xticklabels(labs)
for j in range(5):
    a0.axvline(j, color="k", lw=0.5, alpha=0.3)
    a0.text(j, -0.06, f"{mn[j]:.2f}", ha="center", va="top", fontsize=6.5, color="#555")
    a0.text(j, 1.04, f"{mx[j]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#555")
a0.set_ylim(-0.1, 1.12); a0.set_yticks([])
a0.set_title("900 targets (parallel coordinates)\nred = fixed schedule failed", fontsize=10)
from matplotlib.lines import Line2D
a0.legend([Line2D([0], [0], color=GREEN, lw=2), Line2D([0], [0], color=RED, lw=2)],
          ["satisfied", "failed"], fontsize=8, loc="upper right")

# --- (C, lambda_2) coverage scatter ---
sc = a1.scatter(d["t_clustering"], d["t_spectral_gap"], c=np.where(sat, 0, 1),
                cmap="RdYlGn_r", s=14, alpha=0.6, edgecolors="none")
a1.set_xlabel(r"target clustering $C$"); a1.set_ylabel(r"target spectral gap $\lambda_2$")
a1.set_title("Coverage in $(C,\\lambda_2)$\nfailures concentrate at high $\\lambda_2$", fontsize=10)
a1.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_targets.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_targets.png", dpi=200, bbox_inches="tight")
print("wrote fig_targets.pdf / .png")
