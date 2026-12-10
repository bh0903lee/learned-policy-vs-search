"""
exp_d5_22 — paper summary figures (dashboard §5.6-#5). SEPARATE figures (not a combined panel), large fonts.

Outputs (results/):
  fig_ceiling_all.png   — ALL 10 methods: satisfaction vs band (unified 10-seed bench)
  fig_ceiling_key.png   — key 4 (random/greedy/beam/value): the clean "search > learning" story
  fig_niche.png         — learning niche (value - random) vs band: unimodal
  fig_generalization.png— greedy vs random @u0.4 across (N,<k>) regimes (P0/exp_d5_18)

Reads: results/exp_d5_13_uni_summary.csv, results/exp_d5_18_scale_summary.csv. Pure plotting.
Run: python exp_d5_22_summary.py
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15,
                            "xtick.labelsize": 12, "ytick.labelsize": 13, "legend.fontsize": 12})
HERE = Path(__file__).parent
RES = HERE / "results"
BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]


def _sat(uni, m):
    d = uni[uni.method == m].set_index("band")
    y = np.array([d.loc[b, "sat_rate"] if b in d.index else np.nan for b in BANDS])
    se = np.array([d.loc[b, "sat_rate_se"] if b in d.index else 0.0 for b in BANDS])
    n = int(uni[uni.method == m]["n_seeds"].max()) if len(d) else 0
    return y, se, n


def fig_ceiling_all(uni):
    x = np.arange(len(BANDS))
    order = ["beam", "greedy", "value_none", "value_fiedler", "dagger", "scst", "bc", "reinforce", "ppo", "random"]
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(11, 7))
    for i, m in enumerate(order):
        y, se, n = _sat(uni, m)
        lw = 2.6 if m in ("beam", "greedy", "random") else 1.6
        ls = "-" if m in ("beam", "greedy") else ("--" if m == "random" else "-.")
        ax.errorbar(x, y, yerr=se, marker="o", ms=5, lw=lw, ls=ls, color=cmap(i % 10),
                    capsize=2, label=f"{m} (n={n})")
    ax.set_xticks(x); ax.set_xticklabels(BANDS, rotation=90)
    ax.set_xlabel("tolerance band (loose → tight)"); ax.set_ylabel("satisfaction %")
    ax.set_title("Unified 10-seed benchmark: all 10 methods\n(beam > greedy ≫ every learner ≥ random)")
    ax.legend(ncol=2, fontsize=11, loc="upper right"); ax.grid(alpha=0.25)
    fig.tight_layout(); p = RES / "fig_ceiling_all.png"; fig.savefig(p, dpi=150); plt.close(fig); return p


def fig_ceiling_key(uni):
    x = np.arange(len(BANDS))
    S = {"random": ("#777", "o", "--", "random (floor)"), "value_fiedler": ("#2ca02c", "D", "-.", "value (best learner)"),
         "greedy": ("#1f77b4", "s", "-", "greedy (true-metric 1-step)"), "beam": ("#d62728", "^", "-", "beam (deeper search)")}
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for m, (c, mk, ls, lab) in S.items():
        y, se, n = _sat(uni, m)
        ax.errorbar(x, y, yerr=se, color=c, marker=mk, ls=ls, ms=6, lw=2.4, capsize=3, label=f"{lab}  (n={n})")
    ax.set_xticks(x); ax.set_xticklabels(BANDS, rotation=90)
    ax.set_xlabel("tolerance band (loose → tight)"); ax.set_ylabel("satisfaction %")
    ax.set_title("The ceiling: search beats learning")
    ax.legend(loc="upper right"); ax.grid(alpha=0.25)
    fig.tight_layout(); p = RES / "fig_ceiling_key.png"; fig.savefig(p, dpi=150); plt.close(fig); return p


def fig_niche(uni):
    x = np.arange(len(BANDS))
    yv, _, _ = _sat(uni, "value_fiedler"); yr, _, _ = _sat(uni, "random"); yg, _, _ = _sat(uni, "greedy")
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.axhline(0, color="k", lw=1.0)
    ax.plot(x, yv - yr, color="#2ca02c", marker="D", lw=2.6, ms=7, label="value − random  (learning benefit)")
    ax.plot(x, yg - yr, color="#1f77b4", marker="s", lw=1.8, ls=":", label="greedy − random  (search benefit)")
    ax.fill_between(x, 0, yv - yr, where=(yv - yr) > 0, color="#2ca02c", alpha=0.15)
    pk = int(np.nanargmax(yv - yr))
    ax.annotate(f"peak +{(yv-yr)[pk]:.0f}pp @ {BANDS[pk]}", (x[pk], (yv - yr)[pk]),
                xytext=(x[pk] + 1.2, (yv - yr)[pk] + 10), fontsize=14,
                arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.set_xticks(x); ax.set_xticklabels(BANDS, rotation=90)
    ax.set_xlabel("tolerance band (loose → tight)"); ax.set_ylabel("Δ satisfaction % vs random")
    ax.set_title("The learning niche is unimodal\n(mid-tight only; never beats search)")
    ax.legend(loc="upper right"); ax.grid(alpha=0.25)
    fig.tight_layout(); p = RES / "fig_niche.png"; fig.savefig(p, dpi=150); plt.close(fig); return p


def fig_generalization(scale):
    scale = scale.copy()
    scale["label"] = [f"N{int(n)}·k{int(k)}" for n, k in zip(scale.N, scale.kbar)]
    scale = scale.set_index("label").reindex(["N100·k6", "N200·k4", "N200·k6", "N200·k8", "N400·k6"]).reset_index()
    xr = np.arange(len(scale)); w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.bar(xr - w / 2, scale["greedy_u0.4"], w, color="#1f77b4", label="greedy")
    ax.bar(xr + w / 2, scale["random_u0.4"], w, color="#777", label="random")
    for i, (g, r) in enumerate(zip(scale["greedy_u0.4"], scale["random_u0.4"])):
        ax.annotate(f"+{g-r:.0f}pp", (xr[i], max(g, r) + 2), ha="center", fontsize=13, color="#d62728", weight="bold")
    ax.set_xticks(xr); ax.set_xticklabels(scale["label"], rotation=20)
    ax.set_ylabel("satisfaction % @ band u0.4"); ax.set_ylim(0, 100)
    ax.set_title("The gap generalizes across regimes\n(greedy ≫ random at every N, ⟨k⟩)")
    ax.legend(loc="upper right"); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); p = RES / "fig_generalization.png"; fig.savefig(p, dpi=150); plt.close(fig); return p


def fig_p0plus_generalization():
    """P0+ regime × method @u0.4 grouped bars (learners included) — upgrades fig_generalization to paper-grade."""
    p = RES / "exp_d5_19_p0plus_summary.csv"
    if not p.exists():
        print("skip p0plus (no summary yet)"); return None
    d = pd.read_csv(p); d = d[d.band == "u0.4"]
    order = ["N100_k6", "N200_k4", "N200_k6", "N200_k8", "N400_k6", "N800_k6", "N200_mix3feas"]
    regimes = [r for r in order if r in set(d.regime)]
    methods = ["random", "bc", "value_fiedler", "greedy"]
    colors = {"random": "#777", "bc": "#8c564b", "value_fiedler": "#2ca02c", "greedy": "#1f77b4"}
    piv = d.pivot(index="regime", columns="method", values="sat_rate").reindex(regimes)
    x = np.arange(len(regimes)); w = 0.2
    fig, ax = plt.subplots(figsize=(max(9, 1.5 * len(regimes)), 6.5))
    for i, m in enumerate(methods):
        if m in piv.columns:
            ax.bar(x + (i - 1.5) * w, piv[m], w, color=colors[m], label=m)
    ax.set_xticks(x); ax.set_xticklabels([r.replace("_", "·") for r in regimes], rotation=20)
    ax.set_ylabel("satisfaction % @ u0.4"); ax.set_ylim(0, 100)
    ax.axvline(4.5 if "N800_k6" in regimes else len(regimes) - 1.5, color="gray", ls=":", lw=1) if "N200_mix3feas" in regimes else None
    ax.set_title("P0+ generalization: random ≤ learners < greedy across regimes\n"
                 "(greedy dominates all; value>random on WS but NOT on mix3 family)")
    ax.legend(loc="upper right"); ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(); q = RES / "fig_p0plus_generalization.png"; fig.savefig(q, dpi=150); plt.close(fig); return q


def main():
    uni = pd.read_csv(RES / "exp_d5_13_uni_summary.csv")
    scale = pd.read_csv(RES / "exp_d5_18_scale_summary.csv")
    for f in (fig_ceiling_all(uni), fig_ceiling_key(uni), fig_niche(uni), fig_generalization(scale),
              fig_p0plus_generalization()):
        if f:
            print("wrote", f)


if __name__ == "__main__":
    main()
