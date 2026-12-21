import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory, offset_copy
from scipy import stats

import figstyle as S

BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]
BV = np.array([float(b[1:]) for b in BANDS])
XT = [1.0, 0.8, 0.6, 0.4, 0.2]
GAP, PAD, DX = 0.75, 0.65, 0.20


def band_axis(ax, label=True):
    ax.set_xlim(1.04, 0.06); ax.set_xticks(XT); ax.set_xticklabels([f"{x:.1f}" for x in XT] if label else [])
    ax.set_xticks([0.1], minor=True)
    if label:
        ax.set_xlabel("Band scale $u$", labelpad=1.5)


def tint(x):
    x = np.asarray(x, float)
    m, n = x.mean(), len(x)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return (m, m - h, m + h)


def check_overlap(fig, texts):
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    bb = [(t.get_text(), t.get_window_extent(rr)) for t in texts]
    for i in range(len(bb)):
        for j in range(i + 1, len(bb)):
            assert not bb[i][1].overlaps(bb[j][1]), ("text overlap", bb[i][0], bb[j][0])


def main():
    S.use()
    uni = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(S.RES, "exp_d5_13_uni_seed*.csv"))],
                    ignore_index=True)
    g = uni.groupby(["method", "band"])["sat_rate"].agg(["mean", "sem"])

    def series(m):
        t = g.loc[m].reindex(BANDS)
        return t["mean"].values, t["sem"].values

    W, H = S.W_FULL, 0.55 * S.W_FULL
    fig = plt.figure(figsize=(W, H))
    Wp, Hp = W * 72, H * 72

    def axes(x0, x1, y0, y1):
        return fig.add_axes([x0 / Wp, y0 / Hp, (x1 - x0) / Wp, (y1 - y0) / Hp])

    XL0, XL1, XR0, XR1 = 37.0, 150.0, 189.0, Wp - 3.0
    Y0, Y1, YT = 29.0, 79.0, Hp - 27.0
    a = axes(XL0, XL1, 97.0, YT); b = axes(XR0, XR1, 123.0, YT)
    c = axes(XL0, XL1, Y0, Y1); d = axes(XR0, XR1, Y0, Y1)
    blue, green = S.METHOD["greedy"][0], S.METHOD["value_PE"][0]
    STY = {"beam": (S.INK, "*", 4.6, S.INK), "greedy": (blue, "o", 3.0, blue),
           "value_fiedler": (green, "o", 3.0, green), "value_none": (green, "v", 3.0, "white"),
           "random": (S.MUTED, "x", 3.0, S.MUTED)}

    others = ["bc", "dagger", "scst", "ppo", "reinforce"]
    for m in others:
        a.plot(BV, series(m)[0], color=S.LINE, lw=0.7, zorder=2)
    a.plot(BV, series("random")[0], color=S.MUTED, lw=S.LW, ls=(0, (4, 2)), marker="x", ms=2.6, mew=0.7, zorder=3)
    for m, col, mk in (("value_none", green, "v"), ("value_fiedler", green, "o")):
        a.plot(BV, series(m)[0], color=col, lw=S.LW, marker=mk, ms=2.6, mfc="white" if m == "value_none" else col,
               mew=0.7, zorder=4)
    a.plot(BV, series("greedy")[0], color=blue, lw=S.LW + 0.2, marker="o", ms=2.8, zorder=5)
    a.plot(BV, series("beam")[0], color=S.INK, lw=S.LW, marker="*", ms=4.2, zorder=5)
    band_axis(a, label=False); a.set_ylim(0, 100); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel("Satisfaction (%)")
    S.ygrid(a); S.panel(a, "a", "satisfaction by band", dx=-24.0, dy=3.5)

    st = pd.read_csv(os.path.join(S.RES, "exp_d5_28_stats.csv"))
    st["comparison"] = st["comparison"].str.replace("−", "-")

    def row(src, band, comp):
        r = st[(st["source"] == src) & (st["band"] == band) & (st["comparison"] == comp)]
        assert len(r) == 1, (src, band, comp)
        r = r.iloc[0]
        return float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"]), int(r["n"])

    def pair(df, band, m1, m2, stored):
        pv = df[df["band"] == band].pivot_table(index="seed", columns="method", values="sat_rate")[[m1, m2]].dropna()
        dm, lo, hi, n = stored
        assert len(pv) == n, (band, m1, m2, len(pv), n)
        assert abs((pv[m1] - pv[m2]).mean() - dm) < 1e-9, (band, m1, m2)
        return tint(pv[m1]), tint(pv[m2]), (lo > 0 or hi < 0), n

    def seeds(pattern):
        fs = sorted(glob.glob(os.path.join(S.RES, pattern)))
        assert fs, pattern
        return pd.concat([pd.read_csv(x) for x in fs], ignore_index=True)

    u13 = lambda band, m1, m2, comp: pair(uni, band, m1, m2, row("d5_13", band, comp))
    dn = seeds("exp_d5_19_p0plus_N800_k6_seed*.csv")
    pv = dn[dn["band"] == "u0.4"].pivot_table(index="seed", columns="method", values="sat_rate")
    diff = (pv["value_fiedler"] - pv["random"]).values
    bs = np.random.default_rng(0).choice(diff, (20000, diff.size), replace=True).mean(axis=1)
    n800 = (float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(diff.size))
    sm = pd.read_csv(os.path.join(S.RES, "exp_d5_19_p0plus_summary.csv"))
    for reg, df, n in (("N800_k6", dn, 10), ("N200_mix3feas", seeds("exp_d5_19_p0plus_N200_mix3feas_seed*.csv"), 4)):
        for m in ("value_fiedler", "random"):
            r = sm[(sm["regime"] == reg) & (sm["band"] == "u0.4") & (sm["method"] == m)]
            assert len(r) == 1 and int(r["n_seeds"].iloc[0]) == n, (reg, m)
            lv = df[(df["band"] == "u0.4") & (df["method"] == m)]["sat_rate"]
            assert len(lv) == n and abs(round(lv.mean(), 1) - float(r["sat_rate"].iloc[0])) < 1e-9, (reg, m)
    dmix = seeds("exp_d5_19_p0plus_N200_mix3feas_seed*.csv")
    VN, VF = "value_none", "value_fiedler"
    groups = [
        ("value", [("$u$ = 0.6", VN, "random", u13("u0.6", VN, "random", "value-random(niche)")),
                   ("$u$ = 0.4", VN, "random", u13("u0.4", VN, "random", "value-random(niche)")),
                   ("$u$ = 0.3", VN, "random", u13("u0.3", VN, "random", "value-random(niche)"))]),
        ("search", [("$u$ = 0.4", "greedy", "random", u13("u0.4", "greedy", "random", "greedy-random")),
                    ("$u$ = 0.4", "beam", "greedy", u13("u0.4", "beam", "greedy", "beam-greedy"))]),
        ("value$_{\\mathrm{PE}}$", [("$u$ = 0.4", VF, VN, u13("u0.4", VF, VN, "valuePE-value")),
                                    ("$N$ = 800", VF, "random", pair(dn, "u0.4", VF, "random", n800)),
                                    ("mixed", VF, "random", pair(dmix, "u0.4", VF, "random",
                                                                 row("d5_19", "N200_mix3feas:u0.4", "value-random(niche)")))]),
    ]
    x, xs, spans = PAD, [], []
    for gi, (_, items) in enumerate(groups):
        x += GAP if gi else 0.0
        x0 = x
        for _ in items:
            xs.append(x + 0.5); x += 1.0
        spans.append((x0, x))
    b.set_xlim(0.0, x + PAD); b.set_ylim(-6, 112); b.set_yticks([0, 25, 50, 75, 100])
    items = [it for _, gr in groups for it in gr]
    for xx, (lab, m1, m2, (l1, l2, sig, n)) in zip(xs, items):
        for (m, lo, hi), mth, dx in ((l1, m1, -DX), (l2, m2, DX)):
            col, mk, ms, mfc = STY[mth]
            b.errorbar([xx + dx], [m], yerr=[[m - lo], [hi - m]], fmt=mk, ms=ms + 0.6, color=col, mec=col, mfc=mfc,
                       mew=0.7, elinewidth=S.LW_THIN, capsize=0, zorder=3)
        if sig:
            b.plot([xx], [max(l1[2], l2[2])], marker="*", ms=5.2, color=S.INK, mfc="white", mec=S.INK, mew=0.6, lw=0,
                   zorder=4, clip_on=False, transform=offset_copy(b.transData, fig=fig, y=5.0, units="points"))
        print(f"b  {lab:12s} {m1:14s} {l1[0]:6.2f} [{l1[1]:6.2f},{l1[2]:6.2f}]  {m2:11s} {l2[0]:6.2f} [{l2[1]:6.2f},{l2[2]:6.2f}]"
              f"  diff {l1[0] - l2[0]:+6.2f}  n={n}  star={sig}")
    for (a0, a1), (b0, b1) in zip(spans[:-1], spans[1:]):
        b.axvline(0.5 * (a1 + b0), color=S.FAINT, lw=0.7, zorder=1)
    b.set_xticks(xs)
    b.set_xticklabels([it[0] for it in items], rotation=45, ha="right", rotation_mode="anchor")
    b.tick_params(axis="x", pad=1.5)
    b.set_ylabel("Satisfaction (%)", labelpad=2.0)
    tr = offset_copy(blended_transform_factory(b.transData, b.transAxes), fig=fig, y=3.5, units="points")
    heads = [b.text(0.5 * (x0 + x1), 1.0, head, transform=tr, ha="center", va="bottom", fontsize=S.FS)
             for (head, _), (x0, x1) in zip(groups, spans)]
    S.panel(b, "b", "raw levels of the paired contrasts", dx=-24.0, dy=3.5)

    (yr, er), (yv, ev) = series("random"), series("value_fiedler")
    dd, de = yv - yr, np.sqrt(er ** 2 + ev ** 2)
    c.axhline(0, **S.ZERO)
    c.fill_between(BV, dd - de, dd + de, color=green, alpha=0.16, lw=0, zorder=2)
    c.plot(BV, dd, color=green, marker="o", ms=S.MS - 0.8, lw=S.LW, zorder=3)
    band_axis(c); c.set_ylabel("value$_{\\mathrm{PE}}$ −\nrandom (pp)", labelpad=1.0, linespacing=1.05)
    S.ygrid(c); S.panel(c, "c", "gain by band, $N$=200", dx=-24.0, dy=3.5)

    fs = [os.path.join(S.RES, "exp_d5_19_p0plus_summary.csv"), os.path.join(S.RES, "exp_d5_19_largeN_summary.csv")]
    p0 = pd.concat([pd.read_csv(f) for f in fs if os.path.exists(f)], ignore_index=True)
    p0 = p0[(~p0["regime"].str.contains("mix3")) & (p0["kbar"] == 6)]
    sat = p0.pivot_table(index=["N", "band"], columns="method", values="sat_rate")
    se = p0.pivot_table(index=["N", "band"], columns="method", values="sat_rate_se")
    d.axhline(0, **S.ZERO)
    sty = {"u0.4": (green, "o", "-"), "u0.3": (S.MUTED, "s", (0, (4, 2))), "u0.2": (S.GREY, "^", (0, (1.2, 1.4)))}
    lim = [float((dd - de).min()), float((dd + de).max())]
    for bnd, (col, mk, ls) in sty.items():
        Ns = np.array(sorted({n for (n, bb) in sat.index if bb == bnd}))
        nv = np.array([sat.loc[(n, bnd), "value_fiedler"] - sat.loc[(n, bnd), "random"] for n in Ns])
        ne = np.array([np.sqrt(se.loc[(n, bnd), "value_fiedler"] ** 2 + se.loc[(n, bnd), "random"] ** 2) for n in Ns])
        d.fill_between(Ns, nv - ne, nv + ne, color=col, alpha=0.13, lw=0, zorder=2)
        d.plot(Ns, nv, color=col, marker=mk, ms=S.MS - 0.8, lw=S.LW, ls=ls, zorder=3, label=f"$u$ = {bnd[1:]}")
        lim = [min(lim[0], (nv - ne).min()), max(lim[1], (nv + ne).max())]
    d.set_xscale("log"); d.set_xticks([100, 200, 400, 800, 2000]); d.set_xticklabels([100, 200, 400, 800, 2000])
    d.xaxis.set_minor_locator(plt.NullLocator())
    d.set_xlabel("Graph size $N$ (log scale)", labelpad=1.5)
    assert -14 < lim[0] and lim[1] < 28, lim
    for ax in (c, d):
        ax.set_ylim(-14, 28); ax.set_yticks([-10, 0, 10, 20])
    dleg = d.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=S.FS_X, handlelength=1.9,
                    columnspacing=1.0, borderpad=0.0, borderaxespad=0.25)
    S.ygrid(d); S.panel(d, "d", "gain by graph size", dx=-24.0, dy=3.5)
    for ax in (a, b, c, d):
        ax.tick_params(axis="y", pad=2)

    h = [Line2D([], [], color=S.INK, marker="*", ms=4.6, lw=S.LW, label="beam"),
         Line2D([], [], color=blue, marker="o", ms=3.0, lw=S.LW + 0.2, label="greedy"),
         Line2D([], [], color=green, marker="o", ms=3.0, lw=S.LW, label="value$_{\\mathrm{PE}}$"),
         Line2D([], [], color=green, marker="v", ms=3.0, mfc="white", mew=0.7, lw=S.LW, label="value"),
         Line2D([], [], color=S.MUTED, marker="x", ms=3.0, mew=0.7, ls=(0, (4, 2)), lw=S.LW, label="random"),
         Line2D([], [], color=S.LINE, lw=0.7, label="others"),
         Line2D([], [], color=S.INK, marker="*", mfc="white", ms=5.6, lw=0, mew=0.6, label="nominal: difference ≠ 0")]
    leg = fig.legend(handles=h, loc="upper right", bbox_to_anchor=(XR1 / Wp, 1.0), ncol=len(h), fontsize=S.FS_X,
                     handlelength=1.25, handletextpad=0.25, columnspacing=0.75, borderpad=0.1, borderaxespad=0.0)
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    lb = leg.get_window_extent(rr)
    assert lb.x0 >= 0 and lb.x1 <= fig.bbox.x1, ("top legend wider than the figure", lb.width / fig.dpi)
    pl = {ax: [t for t in ax.texts if t.get_text() in "abcd"][0] for ax in (a, b, c, d)}
    for t in heads + [pl[a], pl[b]]:
        assert not lb.overlaps(t.get_window_extent(rr)), ("legend overlaps", t.get_text())
    check_overlap(fig, heads + [pl[b]])
    assert not dleg.get_window_extent(rr).overlaps(pl[d].get_window_extent(rr))
    low = min(t.get_window_extent(rr).y0 for t in b.get_xticklabels())
    assert low > dleg.get_window_extent(rr).y1 + 1, ("tick labels of b reach the legend of d", low, dleg.get_window_extent(rr).y1)
    print(f"figsize {W:.2f} x {H:.3f} in (H/W = {H / W:.2f}); top legend width {lb.width / fig.dpi:.2f} in")
    S.save(fig, "fig_value_gain")


if __name__ == "__main__":
    main()
