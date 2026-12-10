"""Training-budget curves (MLJ Fig.): reads result CSVs only.

Inputs
  results/mlj_s5_r_mlj_s5_bud_steps.csv                    (kind=level rows: <learner>_{1x,U4,U16,D4,D16})
  results/mlj_s4_r_mlj_s4_cost_analysis_cost_frontier.csv  (beam reference)
Output
  paper_MLJ/fig_budget_curves.pdf / .png
Panel (a): D axis (more training targets); panel (b): U axis (same targets, more data/steps).
Both panels start from the shared 1x point. 'Uq' levels (if any) are skipped.
"""
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D5 = os.path.abspath(os.path.join(HERE, "..", ".."))
FRONTIER = os.path.join(D5, "results", "mlj_s4_r_mlj_s4_cost_analysis_cost_frontier.csv")
BUD = os.path.join(D5, "results", "mlj_s5_r_mlj_s5_bud_steps.csv")
OUT = os.path.join(D5, "paper_MLJ", "fig_budget_curves")

STYLE = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "legend.fontsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 0.9,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
         "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"}
# same colours/markers as fig_quality_cost.py (Okabe-Ito)
LEARNERS = [  # id prefix, label, colour, marker
    ("dagger_tight", "Tight DAgger", "#0072B2", "s"),
    ("bc_tight", "Tight BC", "#56B4E9", "D"),
    ("S4", "S4", "#D55E00", "^"),
    ("value_PE", "Value_PE", "#E69F00", "o"),
    ("ppo", "PPO", "#CC79A7", "v"),
]


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parse_level(tag):
    """'1x' -> ('', 1); 'D4' -> ('D', 4); 'U16' -> ('U', 16); 'Uq' etc. -> None."""
    if tag == "1x":
        return "", 1
    m = re.fullmatch(r"([DU])(\d+)", tag)
    return (m.group(1), int(m.group(2))) if m else None


def main():
    plt.rcParams.update(STYLE)
    lv = {r["id"]: r for r in read(BUD) if r["kind"] == "level"}
    fr = {r["arm"]: r for r in read(FRONTIER)}

    refs = []  # (label, mean, linestyle)
    for rid in sorted(k for k in lv if k.startswith("wgreedy_K")):
        refs.append((f"W-greedy K={rid.split('_K')[1]}", float(lv[rid]["mean"]), "--"))
    refs.append(("Beam", float(fr["beam"]["mean"]), ":"))

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55), sharey=True)
    nl = len(LEARNERS)
    for ax, axis, title in zip(axes, ["D", "U"],
                               ["(a) D: more training targets",
                                "(b) U: same targets, more data/steps"]):
        for i, (pre, lab, col, mk) in enumerate(LEARNERS):
            pts = []
            for rid, r in lv.items():
                if not rid.startswith(pre + "_"):
                    continue
                p = parse_level(rid[len(pre) + 1:])
                if p is None or p[0] not in ("", axis):
                    continue
                pts.append((p[1], float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"]), r["n"], rid))
            pts.sort()
            if len(pts) < 2:
                continue
            dx = 2 ** (0.07 * (i - (nl - 1) / 2))  # small horizontal dodge (log2 axis)
            xs = [p[0] * dx for p in pts]
            ys = [p[1] for p in pts]
            ax.errorbar(xs, ys, yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]],
                        color=col, marker=mk, ms=3.6, mfc=col, mec=col, lw=0.9,
                        elinewidth=0.6, capsize=1.5, label=lab, zorder=3)
            for p in pts:
                print(f"panel {axis}  {p[5]:18s} x={p[0]:>2d}  mean={p[1]:6.2f}  "
                      f"CI=[{p[2]:6.2f},{p[3]:6.2f}]  n={p[4]}")
        for rlab, y, ls in refs:
            ax.axhline(y, color="#444444", lw=0.6, ls=ls, zorder=1)
            if ax is axes[1]:
                ax.text(1.0, y, " " + rlab, transform=ax.get_yaxis_transform(),
                        ha="left", va="center", fontsize=6.5, color="#444444", clip_on=False)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16])
        ax.set_xticklabels(["1×", "4×", "16×"])
        ax.minorticks_off()
        ax.set_xlim(0.75, 21)
        ax.set_xlabel("Training-budget multiplier")
        ax.set_title(title, fontsize=8, loc="left", pad=3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.3, color="#dddddd", zorder=0)
    for rlab, y, ls in refs:
        print(f"reference {rlab:14s} mean={y:.2f}")
    axes[0].set_ylim(15, 85)
    axes[0].set_ylabel("Twelve-band mean satisfaction (%)")
    axes[0].legend(loc="lower right", frameon=False, ncol=2, handlelength=1.4,
                   labelspacing=0.25, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(OUT + ".pdf")
    fig.savefig(OUT + ".png", dpi=300)
    print("wrote", OUT + ".pdf/.png")


if __name__ == "__main__":
    main()
