"""exp45 raw-vs-connectivity-gated satisfaction figure. New file."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

d = pd.read_csv(Path(__file__).parent / "results" / "exp45_gated_summary.csv")
OUT = Path(__file__).parent.parent / "paper" / "figs"
order = ["fixed", "learned", "rand"]
d = d.set_index("method").loc[order].reset_index()
BLUE, ORANGE, GREEN = "#1f77b4", "#ff7f0e", "#2ca02c"
cols = [BLUE, ORANGE, GREEN]

fig, ax = plt.subplots(figsize=(6.4, 4.2))
x = np.arange(len(order)); w = 0.36
ax.bar(x - w / 2, d["raw_sat"], w, yerr=d["raw_ci"], capsize=4, color=cols, alpha=0.45,
       label="raw (no connectivity check)")
ax.bar(x + w / 2, d["gated_sat"], w, yerr=d["gated_ci"], capsize=4, color=cols, alpha=0.95,
       label="connectivity-gated")
for i, r in d.iterrows():
    ax.text(i - w / 2, r["raw_sat"] + r["raw_ci"] + 0.4, f"{r['raw_sat']:.1f}", ha="center", fontsize=8)
    ax.text(i + w / 2, r["gated_sat"] + r["gated_ci"] + 0.4, f"{r['gated_sat']:.1f}", ha="center", fontsize=8)
    ax.text(i, 78.5, f"disc {r['disconnected_pct']:.1f}%", ha="center", fontsize=8, color="#555")
ax.set_xticks(x); ax.set_xticklabels(order)
ax.set_ylabel("all-five satisfaction (%)")
ax.set_ylim(78, 96)
ax.set_title("Connectivity-gated satisfaction (300 targets)\n"
             "correction is ~uniform (-2 pp); learned < rand ~ fixed persists", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT / "fig_gated.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_gated.png", dpi=200, bbox_inches="tight")
print("wrote fig_gated.pdf / .png")
