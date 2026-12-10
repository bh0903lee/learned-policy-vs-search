"""Regional analysis figure from exp37 raw (900 targets): where the learned scorer
collapses out-of-distribution, and where the swap polish recovers fixed-schedule
failures. New file; does not modify existing figures/paper."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

d = pd.read_csv(Path(__file__).parent / "results" / "exp37_random300_raw.csv")
OUT = Path(__file__).parent.parent / "paper" / "figs"
BLUE, ORANGE, GREEN, RED = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"

fig, (a0, a1) = plt.subplots(1, 2, figsize=(9.6, 4.1))

# left: learned - fixed by lambda2 bin (OOD collapse)
bins = [(0, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.5)]
labs = ["[0, .10)", "[.10, .15)", "[.15, .20)", "[.20, +)"]
diffs, ns = [], []
for lo, hi in bins:
    s = d[(d.t_spectral_gap >= lo) & (d.t_spectral_gap < hi)]
    diffs.append(s["learned_sat"].mean() - s["fixed_sat"].mean()); ns.append(len(s))
cols = [GREEN if x >= 0 else RED for x in diffs]
a0.bar(range(4), diffs, color=cols, alpha=0.85)
for i, (dv, n) in enumerate(zip(diffs, ns)):
    a0.text(i, dv + (0.4 if dv >= 0 else -1.4), f"{dv:+.1f}\n(n={n})", ha="center", fontsize=8)
a0.axhline(0, color="k", lw=1)
a0.set_xticks(range(4)); a0.set_xticklabels(labs)
a0.set_xlabel(r"target spectral gap $\lambda_2^*$")
a0.set_ylabel(r"learned $-$ fixed (pp)")
a0.set_title("Learned scorer collapses out-of-distribution\n(trained on A-E, "
             r"$\lambda_2 \approx 0.09$-$0.16$)", fontsize=10)
a0.grid(axis="y", alpha=0.25)

# right: recovery on fixed-fails targets
hard = d[d.fixed_sat < 50]; easy = d[d.fixed_sat >= 50]
groups = [f"fixed fails\n(sat<50%, n={len(hard)})", f"fixed ok\n(n={len(easy)})"]
x = np.arange(2); w = 0.26
for j, (col, lab, cc) in enumerate([("fixed_sat", "fixed", BLUE),
                                    ("learned_sat", "learned", ORANGE),
                                    ("rand_sat", "rand+early", GREEN)]):
    vals = [hard[col].mean(), easy[col].mean()]
    a1.bar(x + (j - 1) * w, vals, w, label=lab, color=cc, alpha=0.85)
    for xi, v in zip(x + (j - 1) * w, vals):
        a1.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=7)
a1.set_xticks(x); a1.set_xticklabels(groups)
a1.set_ylabel("all-five satisfaction (%)")
a1.set_title("Swap polish recovers where the\nfixed schedule fails completely", fontsize=10)
a1.legend(fontsize=8); a1.grid(axis="y", alpha=0.25); a1.set_ylim(0, 108)

fig.tight_layout()
fig.savefig(OUT / "fig_regional.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_regional.png", dpi=200, bbox_inches="tight")
print("wrote fig_regional.pdf / .png")
