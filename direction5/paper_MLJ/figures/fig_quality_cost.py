"""Quality vs inference cost (MLJ Fig.): reads result CSVs only.

Inputs
  results/mlj_s4_r_mlj_s4_cost_analysis_cost_frontier.csv  (W-greedy, beam, random, learners, calls_mean)
  results/mlj_s5_r_mlj_s5_bud_steps.csv                    (learner 1x and budget-scaled levels)
  results/mlj_s4_r_mlj_s4_cost_analysis_greedy_curve.csv   (W-greedy K=6,8 stopped at a call budget)
Output
  paper_MLJ/fig_quality_cost.pdf / .png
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
CURVE = os.path.join(D5, "results", "mlj_s4_r_mlj_s4_cost_analysis_greedy_curve.csv")
OUT = os.path.join(D5, "paper_MLJ", "fig_quality_cost")

# Okabe-Ito colour-blind-safe palette
C = {"wg": "#000000", "beam": "#999999", "random": "#999999",
     "dagger_tight": "#0072B2", "bc_tight": "#56B4E9", "value_PE": "#E69F00",
     "S4": "#D55E00", "ppo": "#CC79A7", "S0": "#009E73"}
STYLE = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "legend.fontsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 0.9,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4,
         "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"}


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def stat(r):
    return float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"])


def main():
    plt.rcParams.update(STYLE)
    fr = {r["arm"]: r for r in read(FRONTIER)}
    bud = {r["id"]: r for r in read(BUD) if r["kind"] == "level"}

    # call counts: from the frontier CSV; arms absent there take the call count of an arm
    # with the same inference protocol (value_PE ~ S4: 6 candidates/step; PPO ~ S0: oracle-free)
    calls = {a: float(fr[a]["calls_mean"]) for a in fr}
    calls["value_PE"] = calls["S4"]
    calls["ppo"] = calls["S0"]

    fig, ax = plt.subplots(figsize=(3.4, 3.75))

    # faint guides at the two shared call counts (learners are offset horizontally for legibility)
    for xg in sorted({calls["S0"], calls["S4"]}):
        ax.axvline(xg, color="#cccccc", lw=0.4, ls=":", zorder=0)

    # W-greedy K curve
    wg = sorted(((int(re.match(r"wgreedy(\d+)$", a).group(1)), a) for a in fr
                 if re.match(r"wgreedy\d+$", a)))
    xs = [calls[a] for _, a in wg]
    st = [stat(fr[a]) for _, a in wg]
    ys = [s[0] for s in st]
    ax.errorbar(xs, ys, yerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]],
                color=C["wg"], marker="o", ms=3.2, lw=0.9, elinewidth=0.6, capsize=1.5,
                label="$W$-greedy, $K$=1…8", zorder=3)
    for (k, _), x, y in zip(wg, xs, ys):
        # K=6 shares x with the 421-call learners: put its label below the point
        off, ha, va = ((1, -9), "center", "top") if x == calls["S4"] else ((-2, 4), "right", "bottom")
        ax.annotate(f"{k}", (x, y), xytext=off, textcoords="offset points",
                    fontsize=6.5, ha=ha, va=va)

    # truncated W-greedy: K=6 and K=8 stopped once they have used a given number of calls
    cur = read(CURVE)
    for k, ls in ((6, (0, (4, 2))), (8, (0, (1.5, 1.5)))):
        arm = f"wgreedy{k}"
        full = calls[arm]
        pts = sorted((float(r["budget"]), float(r["mean"])) for r in cur
                     if r["arm"] == arm and float(r["budget"]) < full)
        pts.append((full, float(fr[arm]["mean"])))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C["wg"], ls=ls, lw=0.8,
                marker=".", ms=2.5, label=f"$W$-greedy, $K$={k}, stopped at budget", zorder=3)
        for b, m in pts:
            print(f"{arm:13s} truncated budget={b:.0f} mean={m:.2f}")

    def point(arm_key, x, s, marker, color, label, filled=True, ms=4.2, dx=1.0):
        ax.errorbar([x * dx], [s[0]], yerr=[[s[0] - s[1]], [s[2] - s[0]]], fmt=marker,
                    ms=ms, color=color, mfc=color if filled else "white", mec=color,
                    mew=0.8, elinewidth=0.6, capsize=1.5, label=label, zorder=4)
        return x * dx, s[0]

    point("beam", calls["beam"], stat(fr["beam"]), "*", "#555555", "Beam", ms=6)
    point("random", calls["random"], stat(fr["random"]), "x", "#555555", "Random", ms=4, dx=1.04)

    # learners: 1x (open marker) -> budget-scaled endpoint (filled), same x (small offset)
    learners = [  # key, 1x source, endpoint id, marker, label, x-offset factor
        ("dagger_tight", "dagger_tight_1x", "dagger_tight_D4", "s", "Tight DAgger (→D4)", 0.95),
        ("bc_tight", "bc_tight_1x", "bc_tight_D4", "D", "Tight BC (→D4)", 1.13),
        ("ppo", "ppo_1x", "ppo_D16", "v", "Multi-epoch PPO (→D16)", 0.86),
        ("S0", None, None, "P", "S0", 1.13),
        ("S4", "S4_1x", "S4_D16", "^", "S4 (→D16)", 0.93),
        ("value_PE", "value_PE_1x", "value_PE_D16", "o", "value$_{\\mathrm{PE}}$ (→D16)", 1.07),
    ]
    for key, id1, idE, mk, lab, dx in learners:
        s1 = stat(bud[id1]) if id1 else stat(fr[key])
        x1, y1 = point(key, calls[key], s1, mk, C[key], lab, filled=False, dx=dx)
        print(f"{key:13s} 1x  calls={calls[key]:.0f} mean={s1[0]:.2f} "
              f"n={bud[id1]['n'] if id1 else fr[key]['n']}")
        if idE:
            sE = stat(bud[idE])
            xE, yE = point(key, calls[key], sE, mk, C[key], None, filled=True, dx=dx)
            ax.annotate("", xy=(xE, yE - 1.2), xytext=(x1, y1 + 1.2),
                        arrowprops=dict(arrowstyle="-|>", lw=0.6, color=C[key],
                                        mutation_scale=6, shrinkA=0, shrinkB=0), zorder=2)
            print(f"{key:13s} {idE.split('_')[-1]:3s} calls={calls[key]:.0f} "
                  f"mean={sE[0]:.2f} n={bud[idE]['n']}")
    for _, a in wg:
        print(f"{a:13s} calls={calls[a]:.0f} mean={float(fr[a]['mean']):.2f} n={fr[a]['n']}")
    print(f"beam          calls={calls['beam']:.0f} mean={float(fr['beam']['mean']):.2f} n={fr['beam']['n']}")

    ax.set_xscale("log")
    ax.set_xlim(42, 2000)
    ax.set_ylim(20, 85)
    ax.set_xticks([60, 100, 200, 400, 1000])
    ax.set_xticklabels(["60", "100", "200", "400", "1000"])
    ax.set_xlabel("Inference oracle calls per target")
    ax.set_ylabel("Twelve-band mean satisfaction (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", lw=0.3, color="#dddddd", zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=False, ncol=2,
              handlelength=1.3, borderaxespad=0.0, labelspacing=0.3, handletextpad=0.3,
              columnspacing=0.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", OUT + ".pdf/.png")


if __name__ == "__main__":
    main()
