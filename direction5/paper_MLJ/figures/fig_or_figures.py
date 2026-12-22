import ast
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import figstyle as S

BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]
BV = np.array([float(b[1:]) for b in BANDS])
XT = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1]
GAIN = "value$_{\\mathrm{PE}}$ − random (pp)"
BLUE, GREEN = S.BLUE, S.GREEN


def band_axis(ax, ticks=XT):
    ax.set_xlim(1.04, 0.06); ax.set_xticks(ticks); ax.set_xticklabels([f"{x:.1f}" for x in ticks])
    ax.set_xlabel("Band scale $u$")


def quadrant():
    src = open(os.path.join(S.D5, "exp_d5_44_pubfigs.py"), encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "fig_cost_quadrant")
    node = next(n for n in fn.body if isinstance(n, ast.Assign) and n.targets[0].id == "pts")
    pts = [(e.elts[0].value, e.elts[1].value, e.elts[2].value) for e in node.value.elts]
    sty = {"random": S.METHOD["random"][:2], "greedy": S.METHOD["greedy"][:2], "beam": S.METHOD["beam"][:2],
           "value": S.METHOD["value"][:2], "value$_{\\mathrm{PE}}$": S.METHOD["value_PE"][:2],
           "BC": (S.ORANGE, "D"), "DAgger": (S.VERM, "s"), "SCST": (S.MUTED, "P"), "PPO": (S.PURPLE, "v"),
           "REINFORCE": (S.PURPLE, "d"), "GFlowNet": (S.MUTED, "p")}
    name = {"PPO": "REINFORCE (PPO form)"}
    d = {n: (x, y) for n, x, y in pts}
    gx, gy = d["greedy"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.16)
    ax.fill_between([110, gx], gy, 95, color=GREEN, alpha=0.08, lw=0, zorder=0)
    ax.axvline(gx, **S.ZERO); ax.axhline(gy, **S.ZERO)
    for n, x, y in pts:
        c, m = sty[n]
        ax.plot([x], [y], marker=m, color=c, ms=6 if m == "*" else 4.2, mec=c, mew=0.9 if m == "x" else 0.4, lw=0, zorder=3)
    cluster = sorted((n for n in d if 170 <= d[n][0] <= 205), key=lambda n: -d[n][1])
    for i, n in enumerate(cluster):
        yl = 47 - 7.5 * i
        ax.annotate("", xy=(d[n][0] * 1.03, d[n][1]), xytext=(245, yl),
                    arrowprops=dict(arrowstyle="-", color=S.LINE, lw=0.5, shrinkA=1, shrinkB=2), zorder=2)
        ax.text(250, yl, name.get(n, n), fontsize=S.FS_X, va="center")
    ax.annotate("random", d["random"], xytext=(-12, 13), textcoords="offset points", fontsize=S.FS_X, ha="left",
                arrowprops=dict(arrowstyle="-", color=S.LINE, lw=0.5, shrinkA=0.5, shrinkB=3), zorder=2)
    for n, off, ha in (("greedy", (-4, 4), "right"),
                       ("value", (-5, -7), "right"), ("value$_{\\mathrm{PE}}$", (5, 2), "left")):
        ax.annotate(n, d[n], xytext=off, textcoords="offset points", fontsize=S.FS_X, ha=ha)
    ax.text(np.sqrt(110 * gx), 0.5 * (gy + 95), "lower cost, at least\ngreedy's satisfaction", ha="center", va="center",
            fontsize=S.FS_X, color=S.MUTED, linespacing=1.05)
    ax.annotate("beam\n(computed)", d["beam"], xytext=(-6, 0), textcoords="offset points", fontsize=S.FS_X,
                ha="right", va="center", linespacing=1.05)
    ax.set_xscale("log"); ax.set_xlim(110, 5200); ax.set_ylim(0, 95)
    ax.set_xticks([150, 300, 600, 1200, 2400, 4800]); ax.set_xticklabels([150, 300, 600, 1200, 2400, 4800])
    ax.minorticks_off()
    ax.set_xlabel("Per-step cost (ms, log scale)"); ax.set_ylabel("Satisfaction at $u$=0.4 (%)")
    S.save(fig, "fig_cost_quadrant")


def warmstart():
    band = "u0.4"
    raw = pd.read_csv(os.path.join(S.RES, "exp_d5_48_wsA_raw.csv")); raw = raw[raw["mode"] == "a"]
    piv = raw[raw.band == band].pivot_table(index=["family", "seed"], columns="method", values="sat_rate")
    piv["gain"] = piv["value_fiedler"] - piv["random"]; piv["gap"] = piv["greedy"] - piv["random"]
    piv = piv.join(raw.groupby(["family", "seed"])[["sigma_e2", "r_binding"]].first())
    g = piv.groupby("family")
    tab = pd.DataFrame({"sigma_e2": g.sigma_e2.mean(), "r_binding": g.r_binding.mean(), "gap": g.gap.mean(),
                        "gap_se": g.gap.sem(), "gain": g.gain.mean(), "gain_se": g.gain.sem()}).sort_values("sigma_e2")
    fig = plt.figure(figsize=(S.W_FULL, 2.7))
    a = fig.add_axes([0.10, 0.34, 0.30, 0.57]); b = fig.add_axes([0.745, 0.34, 0.24, 0.57])
    x = tab.sigma_e2.values
    a.axhline(0, **S.ZERO)
    a.errorbar(x, tab.gap, yerr=tab.gap_se, color=BLUE, marker="o", elinewidth=S.LW_THIN, label="greedy − random")
    a.errorbar(x, tab.gain, yerr=tab.gain_se, color=GREEN, marker="o", elinewidth=S.LW_THIN,
               label="value$_{\\mathrm{PE}}$ − random")
    a.set_xscale("log"); a.set_xlabel("Degree heterogeneity $\\sigma_e^2$ (log scale)")
    a.set_ylabel("Paired difference (pp), $u$=0.4")
    a2 = a.twinx(); a2.spines["right"].set_visible(True); a2.spines["right"].set_color(S.MUTED)
    a2.plot(x, tab.r_binding, color=S.MUTED, ls=(0, (1.2, 1.4)), marker="s", ms=S.MS - 0.6, label="$r$-binding fraction")
    a2.set_ylabel("$r$-binding fraction (%)", color=S.MUTED); a2.tick_params(axis="y", colors=S.MUTED)
    a2.set_ylim(0, max(70, tab.r_binding.max() * 1.15))
    h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    a.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=S.FS_X, columnspacing=1.0)
    S.panel(a, "a", "warm-start sweep")

    raw = pd.read_csv(os.path.join(S.RES, "exp_d5_48_wsB_raw.csv")); raw = raw[raw["mode"] == "b"]
    sub = raw[(raw.band == band) & (raw.method == "greedy")]
    ps = sub.groupby(["label", "warm", "seed"])["sat_rate"].mean().reset_index()
    nice = {"adjnoun": "word adjacency", "as_19990829": "AS (1999)", "celegans_metabolic": "C. elegans metabolic",
            "celegans_neural": "C. elegans neural", "copenhagen_calls": "Copenhagen calls",
            "copenhagen_sms": "Copenhagen sms", "polbooks": "political books"}
    ps["label"] = ps["label"].map(lambda s: nice.get(s, s))
    m = ps.pivot_table(index="label", columns="warm", values="sat_rate", aggfunc="mean")
    se = ps.pivot_table(index="label", columns="warm", values="sat_rate", aggfunc="sem")
    order = m.sort_values("own", ascending=False).index; m, se = m.loc[order], se.loc[order]
    yi = np.arange(len(order))[::-1]; w = 0.38
    ek = dict(elinewidth=S.LW_THIN, capsize=1.2, ecolor=S.INK)
    b.barh(yi + w / 2, m["own"], w, xerr=se["own"], color=BLUE, error_kw=ek, label="own-degree start graph")
    b.barh(yi - w / 2, m["ws"], w, xerr=se["ws"], color=S.LINE, error_kw=ek, label="WS start graph (benchmark)")
    b.set_yticks(yi); b.set_yticklabels(order, fontsize=S.FS_X); b.tick_params(axis="y", length=0)
    yz = yi[list(order).index("dolphins")]
    assert m.loc["dolphins"].max() == 0 and m.loc["C. elegans neural"].max() == 0
    b.text(100, yz + 0.5, "absent bars: 0%", ha="right", va="center", fontsize=S.FS_X, color=S.MUTED)
    b.set_xlim(0, 105); b.set_xlabel("Greedy satisfaction at $u$=0.4 (%)", x=0.18)
    b.legend(loc="upper center", bbox_to_anchor=(0.0, -0.27), ncol=1, fontsize=S.FS_X)
    S.panel(b, "b", "own-degree start graphs", dx=-0.275 * S.W_FULL * 72)
    S.save(fig, "fig_warmstart")


def heatmap():
    d = pd.concat([pd.read_csv(os.path.join(S.RES, f)) for f in ("exp_d5_19_p0plus_raw.csv", "exp_d5_19_largeN_raw.csv")],
                  ignore_index=True)
    piv = d.pivot_table(index=["regime", "seed", "band"], columns="method", values="sat_rate").reset_index()
    piv["gain"] = piv["value_fiedler"] - piv["random"]
    m = piv.groupby(["regime", "band"])["gain"].mean()
    rows = [("N100_k6", "$N$=100, $\\langle k\\rangle$=6"), ("N200_k4", "$N$=200, $\\langle k\\rangle$=4"), ("N200_k6", "$N$=200, $\\langle k\\rangle$=6"),
            ("N200_k8", "$N$=200, $\\langle k\\rangle$=8"), ("N400_k6", "$N$=400, $\\langle k\\rangle$=6"), ("N800_k6", "$N$=800, $\\langle k\\rangle$=6"),
            ("N800_k8", "$N$=800, $\\langle k\\rangle$=8"), ("N200_mix3feas", "mixed family")] + \
           [(f"N{n}_k{k}", f"$N$={n}, $\\langle k\\rangle$={k}$^\\dagger$") for n in (1200, 1600, 2000) for k in (4, 6, 8)]
    Z = np.array([[m.loc[(reg, b)] for b in BANDS] for reg, _ in rows])
    cmap = LinearSegmentedColormap.from_list("div", [S.BLUE, "#FFFFFF", S.VERM])
    norm = TwoSlopeNorm(vcenter=0.0, vmin=min(-2.0, Z.min()), vmax=max(2.0, Z.max()))
    fig = plt.figure(figsize=(S.W_FULL, 3.9))
    ax = fig.add_axes([0.172, 0.105, 0.716, 0.88]); cax = fig.add_axes([0.900, 0.25, 0.018, 0.59])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    im = ax.imshow(Z, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, 12, 1), minor=True); ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="#DDDDDD", lw=0.4); ax.tick_params(which="minor", length=0)
    ax.axhline(7.5, color=S.INK, lw=0.9)
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            ax.text(j, i, (f"{v:+.1f}" if abs(v) >= 0.05 else "0.0").replace("-", "−"), ha="center", va="center",
                    fontsize=7.5, color="white" if abs(norm(v) - 0.5) * 2 > 0.62 else S.INK)
    ax.set_xticks(range(12)); ax.set_xticklabels([f"{x:g}" if x < 1 else "1.0" for x in BV])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab for _, lab in rows])
    ax.tick_params(length=0)
    ax.set_xlabel("Band scale $u$")
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(GAIN); cb.outline.set_linewidth(0.6); cb.ax.tick_params(length=2)
    S.save(fig, "fig_regime_heatmap")


def metric_count():
    d = pd.read_csv(os.path.join(S.RES, "exp_d5_47_mc_summary.csv"))
    fig = plt.figure(figsize=(S.W_FULL, 2.6))
    w = 0.245
    a = fig.add_axes([0.075, 0.38, w, 0.53]); b = fig.add_axes([0.405, 0.38, w, 0.53]); c = fig.add_axes([0.74, 0.38, w, 0.53])
    sty = {1: (GREEN, "o", "$r$ included"), 0: (S.MUTED, "s", "$r$ excluded")}
    a.axhline(0, **S.ZERO)
    for hr in (1, 0):
        g = d[d.has_r == hr].groupby("band").niche.agg(["mean", "sem"]).reindex(BANDS)
        col, mk, lab = sty[hr]
        a.fill_between(BV, g["mean"] - g["sem"], g["mean"] + g["sem"], color=col, alpha=0.15, lw=0, zorder=2)
        a.plot(BV, g["mean"], marker=mk, ms=S.MS - 0.8, color=col, label=lab, zorder=3)
    band_axis(a, [1.0, 0.6, 0.2]); a.set_ylabel(GAIN)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=S.FS_X, columnspacing=0.8)
    S.panel(a, "a", "by band")

    d3 = d[d.band == "u0.3"]
    b.axhline(0, **S.ZERO)
    for hr in (1, 0):
        s = d3[d3.has_r == hr]; col, mk, lab = sty[hr]
        b.plot(s.gap, s.niche, marker=mk, ms=S.MS - 0.6, color=col, mec="white", mew=0.3, lw=0, zorder=3)
        b1, b0 = np.polyfit(s.gap, s.niche, 1); xs = np.array([s.gap.min(), s.gap.max()])
        b.plot(xs, b1 * xs + b0, color=col, lw=0.8, alpha=0.6, zorder=2)
        r = np.corrcoef(s.gap, s.niche)[0, 1]
        b.text(48, 15.3 if hr else 11.6, f"corr {r:+.2f}".replace("-", "−"), fontsize=S.FS_X, color=col,
               ha="right", va="center")
    b.set_xlim(-2, 76); b.set_xlabel("Greedy − random gap (pp)")
    S.panel(b, "b", "by gap, $u$=0.3")

    c.axhline(0, **S.ZERO)
    greens = ["#A8DDB5", "#66C2A4", "#2CA25F", "#157F3B", "#00441B"]
    for i, k in enumerate(range(1, 6)):
        g = d[(d.has_r == 1) & (d.k == k)].groupby("band").niche.mean().reindex(BANDS)
        c.plot(BV, g.values, marker=["o", "s", "^", "D", "v"][i], ms=S.MS - 1.0, color=greens[i], label=f"{k}", zorder=3 + i)
    band_axis(c, [1.0, 0.6, 0.2])
    c.legend(loc="upper center", bbox_to_anchor=(0.42, -0.30), ncol=5, fontsize=S.FS_X, columnspacing=0.5,
             handlelength=1.0, title="$n_{\\mathrm{metrics}}$ ($r$ included)", title_fontsize=S.FS_X)
    S.panel(c, "c", "by metric count")
    lo = min(ax.get_ylim()[0] for ax in (a, b, c)); hi = max(ax.get_ylim()[1] for ax in (a, b, c))
    for ax in (a, b, c):
        ax.set_ylim(lo, hi); S.ygrid(ax)
    S.save(fig, "fig_metric_count")


if __name__ == "__main__":
    S.use()
    quadrant(); warmstart(); heatmap(); metric_count()
