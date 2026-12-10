"""Protocol A at the common training budget (MLJ main-text figure; four panels).

Inputs (result CSVs only; the same sources and statistics as the earlier single figures)
  results/exp_d5_13_uni_seed*.csv              unified benchmark, per-seed satisfaction by method and band (a, c)
  results/exp_d5_28_stats.csv                  seed-level paired differences with bootstrap 95% CIs (b)
  results/exp_d5_19_p0plus_N800_k6_seed*.csv   N = 800 paired difference, 20,000 bootstrap resamples, rng(0) (b)
  results/exp_d5_19_p0plus_summary.csv, exp_d5_19_largeN_summary.csv   value_PE - random by N (d)
Output
  paper_MLJ/fig_value_gain.pdf (+ figures/preview/fig_value_gain.png)
Panels: a satisfaction by band; b paired differences (forest); c value_PE - random by band; d the same by N.
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figstyle as S

BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]
BV = np.array([float(b[1:]) for b in BANDS])
XT = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1]


def band_axis(ax):
    ax.set_xlim(1.04, 0.06); ax.set_xticks(XT); ax.set_xticklabels([f"{x:.1f}" for x in XT])
    ax.set_xlabel("Band scale $u$")


def main():
    S.use()
    uni = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(S.RES, "exp_d5_13_uni_seed*.csv"))],
                    ignore_index=True)
    g = uni.groupby(["method", "band"])["sat_rate"].agg(["mean", "sem"])

    def series(m):
        t = g.loc[m].reindex(BANDS)
        return t["mean"].values, t["sem"].values

    fig = plt.figure(figsize=(S.W_FULL, 3.6))
    top, mid_hi, mid_lo, bot = 0.94, 0.605, 0.43, 0.115
    a = fig.add_axes([0.09, mid_hi, 0.355, top - mid_hi]); b = fig.add_axes([0.80, mid_hi, 0.185, top - mid_hi])
    c = fig.add_axes([0.09, bot, 0.355, mid_lo - bot]); d = fig.add_axes([0.62, bot, 0.36, mid_lo - bot])
    blue, green = S.METHOD["greedy"][0], S.METHOD["value_PE"][0]

    # ---------------- a: satisfaction by band (rows of the main table that share the random baseline)
    others = ["bc", "dagger", "scst", "ppo", "reinforce"]
    for m in others:
        a.plot(BV, series(m)[0], color=S.LINE, lw=0.7, zorder=2)
    a.plot(BV, series("random")[0], color=S.MUTED, lw=S.LW, ls=(0, (4, 2)), zorder=3)
    for m, col, mk in (("value_none", green, "v"), ("value_fiedler", green, "o")):
        a.plot(BV, series(m)[0], color=col, lw=S.LW, marker=mk, ms=2.6, mfc="white" if m == "value_none" else col,
               mew=0.7, zorder=4)
    a.plot(BV, series("greedy")[0], color=blue, lw=S.LW + 0.2, marker="o", ms=2.8, zorder=5)
    a.plot(BV, series("beam")[0], color=S.INK, lw=S.LW, marker="*", ms=4.2, zorder=5)
    band_axis(a); a.set_ylim(0, 100); a.set_ylabel("Satisfaction (%)")
    S.ygrid(a); S.panel(a, "a", "satisfaction by band")
    a.text(0.27, 82, "beam", color=S.INK, fontsize=S.FS_X, ha="center", va="bottom")
    a.text(0.33, 52, "greedy", color=blue, fontsize=S.FS_X, ha="center", va="top")
    h = [Line2D([], [], color=green, marker="o", ms=2.6, lw=S.LW, label="value$_{\\mathrm{PE}}$"),
         Line2D([], [], color=green, marker="v", ms=2.6, mfc="white", lw=S.LW, label="value"),
         Line2D([], [], color=S.MUTED, ls=(0, (4, 2)), lw=S.LW, label="random"),
         Line2D([], [], color=S.LINE, lw=0.7, label="BC, DAgger, SCST,\nREINFORCE (two forms)")]
    a.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=S.FS_X, handlelength=1.2,
             labelspacing=0.15, borderaxespad=0.05)

    # ---------------- b: forest of seed-level paired differences
    st = pd.read_csv(os.path.join(S.RES, "exp_d5_28_stats.csv"))
    st["comparison"] = st["comparison"].str.replace("−", "-")

    def row(src, band, comp):
        r = st[(st["source"] == src) & (st["band"] == band) & (st["comparison"] == comp)].iloc[0]
        return float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"])

    dn = pd.concat([pd.read_csv(x) for x in glob.glob(os.path.join(S.RES, "exp_d5_19_p0plus_N800_k6_seed*.csv"))],
                   ignore_index=True)
    pv = dn[dn["band"] == "u0.4"].pivot_table(index="seed", columns="method", values="sat_rate")
    diff = (pv["value_fiedler"] - pv["random"]).values
    bs = np.random.default_rng(0).choice(diff, (20000, diff.size), replace=True).mean(axis=1)
    n800 = (float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    rows = [  # label, stats, colour, marker, gap before
        ("value − random, $u$=0.6", row("d5_13", "u0.6", "value-random(niche)"), green, "v", 0),
        ("value − random, $u$=0.4", row("d5_13", "u0.4", "value-random(niche)"), green, "v", 0),
        ("value − random, $u$=0.3", row("d5_13", "u0.3", "value-random(niche)"), green, "v", 0),
        ("greedy − random, $u$=0.4", row("d5_13", "u0.4", "greedy-random"), blue, "o", 1),
        ("beam − greedy, $u$=0.4", row("d5_13", "u0.4", "beam-greedy"), S.INK, "*", 0),
        ("value$_{\\mathrm{PE}}$ − value, $u$=0.4", row("d5_13", "u0.4", "fiedlerPE 효과"), green, "o", 1),
        ("value$_{\\mathrm{PE}}$ − random, $N$=800", n800, green, "o", 0),
        ("value$_{\\mathrm{PE}}$ − random, mixed family", row("d5_19", "N200_mix3feas:u0.4", "value-random(niche)"),
         green, "o", 0),
    ]
    ys, y = [], 0.0
    for r in rows:
        y -= 0.55 * r[4]; ys.append(y); y -= 1.0
    b.axvline(0, **S.ZERO)
    for (lab, (m, lo, hi), col, mk, _), yy in zip(rows, ys):
        sig = lo > 0 or hi < 0
        b.errorbar([m], [yy], xerr=[[m - lo], [hi - m]], fmt="none", ecolor=col, elinewidth=S.LW, capsize=1.8, zorder=2)
        b.plot([m], [yy], marker=mk, color=col, ms=5.0 if mk == "*" else S.MS, mfc=col if sig else "white", mec=col,
               mew=0.8, zorder=3)
        b.annotate(f"{m:+.1f}".replace("-", "−"), (hi, yy), xytext=(3, 0), textcoords="offset points", va="center",
                   ha="left", fontsize=S.FS_X, color=S.INK)
        print(f"b  {lab:45s} {m:+.2f} [{lo:.2f}, {hi:.2f}]")
    b.set_yticks(ys); b.set_yticklabels([r[0] for r in rows], fontsize=S.FS_X)
    b.tick_params(axis="y", length=0)
    b.set_ylim(min(ys) - 0.7, max(ys) + 0.7)
    xmax = max(r[1][2] for r in rows)
    b.set_xlim(min(r[1][1] for r in rows) - 2.5, xmax + 30); b.set_xticks([0, 25, 50])
    b.set_xlabel("Paired difference (pp)")
    S.panel(b, "b", "paired differences", dx=-0.29 * S.W_FULL * 72)

    # ---------------- c: value_PE - random by band (shading: root-sum-square of the two marginal SEs)
    (yr, er), (yv, ev) = series("random"), series("value_fiedler")
    dd, de = yv - yr, np.sqrt(er ** 2 + ev ** 2)
    c.axhline(0, **S.ZERO)
    c.fill_between(BV, dd - de, dd + de, color=green, alpha=0.16, lw=0, zorder=2)
    c.plot(BV, dd, color=green, marker="o", ms=S.MS - 0.4, lw=S.LW, zorder=3)
    band_axis(c); c.set_ylabel("value$_{\\mathrm{PE}}$ − random (pp)")
    S.ygrid(c); S.panel(c, "c", "gain by band, $N$=200")

    # ---------------- d: value_PE - random by N at three bands
    fs = [os.path.join(S.RES, "exp_d5_19_p0plus_summary.csv"), os.path.join(S.RES, "exp_d5_19_largeN_summary.csv")]
    p0 = pd.concat([pd.read_csv(f) for f in fs if os.path.exists(f)], ignore_index=True)
    p0 = p0[(~p0["regime"].str.contains("mix3")) & (p0["kbar"] == 6)]
    sat = p0.pivot_table(index=["N", "band"], columns="method", values="sat_rate")
    se = p0.pivot_table(index=["N", "band"], columns="method", values="sat_rate_se")
    d.axhline(0, **S.ZERO)
    sty = {"u0.4": (green, "o", "-"), "u0.3": (S.MUTED, "s", (0, (4, 2))), "u0.2": (S.GREY, "^", (0, (1.2, 1.4)))}
    for bnd, (col, mk, ls) in sty.items():
        Ns = np.array(sorted({n for (n, bb) in sat.index if bb == bnd}))
        nv = np.array([sat.loc[(n, bnd), "value_fiedler"] - sat.loc[(n, bnd), "random"] for n in Ns])
        ne = np.array([np.sqrt(se.loc[(n, bnd), "value_fiedler"] ** 2 + se.loc[(n, bnd), "random"] ** 2) for n in Ns])
        d.fill_between(Ns, nv - ne, nv + ne, color=col, alpha=0.13, lw=0, zorder=2)
        d.plot(Ns, nv, color=col, marker=mk, ms=S.MS - 0.4, lw=S.LW, ls=ls, zorder=3, label=f"$u$={bnd[1:]}")
    d.set_xscale("log"); d.set_xticks([100, 200, 400, 800, 2000]); d.set_xticklabels([100, 200, 400, 800, 2000])
    d.xaxis.set_minor_locator(plt.NullLocator())
    d.set_xlabel("Graph size $N$ (log scale)"); d.set_ylabel("value$_{\\mathrm{PE}}$ − random (pp)")
    d.legend(loc="upper right", fontsize=S.FS_X)
    S.ygrid(d); S.panel(d, "d", "gain by graph size")
    S.save(fig, "fig_value_gain")


if __name__ == "__main__":
    main()
