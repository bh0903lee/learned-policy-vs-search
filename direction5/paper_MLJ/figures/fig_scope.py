import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory, offset_copy
from scipy import stats

import figstyle as S

R = S.RES
CW, MW = S.METHOD["wgreedy"][0], S.METHOD["wgreedy"][1]
CD, MD = S.METHOD["dagger_tight"][0], S.METHOD["dagger_tight"][1]
FAM = {"ws": "WS", "holme_kim": "Holme–Kim", "sbm": "SBM", "soft_rgg": "soft-RGG",
       "gaussian_part": "Gauss. part.", "relaxed_caveman": "caveman", "extended_ba": "ext. BA"}
NET = {"dolphins": "dolphins", "as_19990829": "AS (1999)", "adjnoun": "word adj.",
       "copenhagen_calls": "Cph. calls", "copenhagen_sms": "Cph. sms"}
PROFILE = {"base": "default", "sigma": "$\\varepsilon\\propto\\sigma$", "equal": "equal $\\varepsilon$",
           "perm1": "perm. 1", "perm2": "perm. 2", "perm3": "perm. 3"}
GAP, PAD = 0.75, 0.65
DX = 0.19
FS_T = 8.0


def csv(name):
    return pd.read_csv(os.path.join(R, name))


def row(df, col, val):
    r = df[df[col] == val]
    assert len(r) == 1, (val, len(r))
    return r.iloc[0]


def lev(df, arm, lo="t_lo", hi="t_hi"):
    r = row(df, "arm" if "arm" in df else "id", arm)
    return (r["mean"], r[lo], r[hi])


def sig(lo, hi, adjusted=True):
    return ("adj" if adjusted else "nom") if (lo > 0 or hi < 0) else None


def tint(x):
    x = np.asarray(x, float)
    m, n = x.mean(), len(x)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return (m, m - h, m + h)


def seed_means(pattern, by):
    fs = sorted(f for f in glob.glob(os.path.join(R, pattern)) if "pilot" not in os.path.basename(f))
    assert fs, pattern
    d = pd.concat([pd.read_csv(f) for f in fs])
    assert d.groupby(by + ["seed"]).band.nunique().eq(12).all(), pattern
    return d.groupby(by + ["seed"]).sat_rate.mean()


def groups_a():
    p40 = csv("mlj_s7_r_mlj_s7_pooled40.csv"); p40 = p40[p40.set == "pooled40"]
    pl = p40[p40.kind == "level"]
    b = row(p40[p40.kind == "contrast"], "id", "dagger_tight_D4_minus_wgreedy_K6")
    fs = csv("mlj_s5_r_mlj_s5_finalstate.csv")
    fl = fs[fs.kind == "level"]; fd = row(fs[fs.kind == "step"], "id", "wgreedy_K6_minus_dagger_tight_D4")
    sa = row(csv("mlj_s6_r_mlj_s6_A_analysis_contrasts.csv"), "id", "A_D4sigma_minus_K6sigma")
    sc = row(csv("mlj_s6_r_mlj_s6_C_analysis_contrasts.csv"), "id", "C_D4uniform_minus_K6uniform")
    la, lc = csv("mlj_s6_r_mlj_s6_A_analysis_levels.csv"), csv("mlj_s6_r_mlj_s6_C_analysis_levels.csv")
    out = [("Benchmark cell", [
        ("40 seeds", lev(pl, "wgreedy_K6"), lev(pl, "dagger_tight_D4"), sig(b["bonf_lo"], b["bonf_hi"]), False),
        ("final state", lev(fl, "wgreedy_K6", "ci_lo", "ci_hi"), lev(fl, "dagger_tight_D4", "ci_lo", "ci_hi"),
         sig(-fd["ci_hi"], -fd["ci_lo"], False), False),
        ("$\\varepsilon\\propto\\sigma$ retr.", lev(la, "wgreedy_K6"), lev(la, "dagger_tight_D4"),
         sig(sa["t_lo"], sa["t_hi"], False), False),
        ("unif. pool retr.", lev(lc, "wgreedy_K6"), lev(lc, "dagger_tight_D4"), sig(sc["t_lo"], sc["t_hi"], False), False)])]
    rob = csv("mlj_s5x_r_mlj_s5x_rob_analysis_decisions.csv")
    rl = csv("mlj_s5x_r_mlj_s5x_rob_analysis_levels.csv"); rl["cell"] = rl["cell"].astype(str)
    for view, head, lab in (("profile", "Tolerance profile", lambda c: PROFILE[c]),
                            ("horizon", "Episode length", lambda c: f"$T$ = {c}"),
                            ("constr", "Constructed", lambda c: f"$L$ = {c}")):
        items = []
        for _, r in rob[rob.view == view].iterrows():
            c = str(r["cell"]); q = rl[(rl.view == view) & (rl.cell == c)]
            w, d = lev(q, "wgreedy_K6"), lev(q, "dagger_tight_D4")
            assert abs((d[0] - w[0]) - r["mean"]) < 1e-9, (view, c)
            items.append((lab(c), w, d, sig(r["bonf_lo"], r["bonf_hi"]), False))
        out.append((head, items))
    gb, gl = csv("mlj_s5_r_mlj_s5_gridb_analysis_contrasts.csv"), csv("mlj_s5_r_mlj_s5_gridb_analysis_levels.csv")
    items = []
    for c in ("N200_k4", "N200_k8", "N200_k10", "N400_k6", "N800_k6"):
        r = row(gb, "id", f"{c}_D4_minus_wgreedy_K6"); q = gl[gl.cell == c]
        n, k = c[1:].split("_k")
        items.append((f"{n}, {k}", lev(q, "wgreedy_K6"), lev(q, "dagger_tight_D4"), sig(r["bonf_lo"], r["bonf_hi"]), False))
    out.append(("Grid, retrained", items))
    return out


def groups_b():
    out = []
    cells = csv("mlj_s5_r_mlj_s5_famb_analysis_cells.csv")
    for st, head in (("own", "Families, own"), ("deg", "Families, deg.")):
        ws = seed_means(f"mlj_s4_r_mlj_s4_fam_{st}_one_wgreedy_seed*_bands_family.csv", ["family"])
        ds = seed_means(f"mlj_s5_r_mlj_s5_famb_{st}_dagger_tight_D4_seed*_bands_family.csv", ["family"])
        items = []
        for _, r in cells[cells.start == st].iterrows():
            w, d = ws[r["family"]], ds[r["family"]]
            assert len(w) == len(d) == r["n_seeds"] and (w.index == d.index).all()
            assert abs(w.mean() - r["wgreedy"]) < 1e-9 and abs(d.mean() - r["dagger_tight_D4"]) < 1e-9, r["family"]
            assert abs((w - d).mean() - r["C1p_mean"]) < 1e-9, r["family"]
            items.append((FAM[r["family"]], tint(w), tint(d), sig(-r["C1p_bonf_hi"], -r["C1p_bonf_lo"]), bool(r["floor"])))
        out.append((head, items))
    rb = csv("mlj_s5_r_mlj_s5_realb_analysis_decisions.csv")
    rb = rb[(rb.learner == "transfer_bench_D4") & (rb.reference == "wgreedy_K6")]
    rl = csv("mlj_s5_r_mlj_s5_realb_analysis_levels.csv")
    nf = rb[rb.floor == 0]
    for st, head in (("own", "Networks, own"), ("deg", "Networks, deg.")):
        items = []
        for _, r in nf[nf.start == st].iterrows():
            net = r["network"]
            w = seed_means(f"mlj_s5_r_mlj_s5_realb_{net}_{st}_wgreedy_K6_bands.csv", ["network"])[net]
            d = seed_means(f"mlj_s5_r_mlj_s5_realb_{net}_{st}_transfer_bench_D4_bands.csv", ["network"])[net]
            q = rl[(rl.network == net) & (rl.start == st)]
            assert len(w) == len(d) == r["n"] and (w.index == d.index).all()
            assert abs(w.mean() - row(q, "method", "wgreedy_K6")["mean"]) < 1e-9, net
            assert abs(d.mean() - row(q, "method", "transfer_bench_D4")["mean"]) < 1e-9, net
            assert abs((d - w).mean() - r["mean"]) < 1e-9, net
            items.append((NET[net], tint(w), tint(d), sig(r["bonf_lo"], r["bonf_hi"]), False))
        out.append((head, items))
    return out, int((rb.floor == 1).sum()), len(rb)


def layout(groups, extra=0.0):
    x, xs, spans = PAD, [], []
    for gi, (_, items) in enumerate(groups):
        if gi:
            x += GAP
        x0 = x
        for _ in items:
            xs.append(x + 0.5); x += 1.0
        spans.append((x0, x))
    return xs, spans, (0.0, x + PAD + extra)


def draw(axes, groups, xs, spans, xlim, star_dy=5.0, head_shift=None):
    axes = list(axes)
    fig = axes[0].figure
    items = [it for _, g in groups for it in g]
    for ax in axes:
        for x, (lab, w, d, star, floor) in zip(xs, items):
            for (m, lo, hi), col, mk, dx in ((w, CW, MW, -DX), (d, CD, MD, DX)):
                c = S.GREY if floor else col
                ax.errorbar([x + dx], [m], yerr=[[m - lo], [hi - m]], fmt=mk, ms=3.3, color=c, mec=c, mew=0.6,
                            elinewidth=S.LW_THIN, capsize=0, zorder=3, clip_on=True)
            if star:
                top = max(w[2], d[2])
                y0, y1 = ax.get_ylim()
                if y0 <= top <= y1:
                    c = S.GREY if floor else S.INK
                    ax.plot([x], [top], marker="*", ms=5.2, color=c, mfc=c if star == "adj" else "white", mec=c,
                            mew=0.6, lw=0, zorder=4, clip_on=False,
                            transform=offset_copy(ax.transData, fig=fig, y=star_dy, units="points"))
        for (a0, a1), (b0, b1) in zip(spans[:-1], spans[1:]):
            ax.axvline(0.5 * (a1 + b0), color=S.FAINT, lw=0.7, zorder=1)
        ax.set_xlim(*xlim)
    top, bot = axes[0], axes[-1]
    bot.set_xticks(xs)
    bot.set_xticklabels([it[0] for it in items], rotation=45, ha="right", rotation_mode="anchor", fontsize=FS_T)
    bot.tick_params(axis="x", pad=1.5)
    tr = offset_copy(blended_transform_factory(top.transData, top.transAxes), fig=fig, y=3.5, units="points")
    heads = []
    for (head, _), (x0, x1) in zip(groups, spans):
        xc = 0.5 * (x0 + x1) + (head_shift or {}).get(head, 0.0)
        heads.append(top.text(xc, 1.0, head, transform=tr, ha="center", va="bottom", fontsize=FS_T))
    return heads


def broken(fig, upper, lower):
    upper.spines["bottom"].set_visible(False); lower.spines["top"].set_visible(False)
    upper.tick_params(axis="x", bottom=False, labelbottom=False)
    kw = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=5, linestyle="none", color=S.INK, mec=S.INK, mew=0.8, clip_on=False)
    upper.plot([0, 1], [0, 0], transform=upper.transAxes, **kw)
    lower.plot([0, 1], [1, 1], transform=lower.transAxes, **kw)


def check_overlap(fig, texts):
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    bb = [(t.get_text(), t.get_window_extent(rr)) for t in texts]
    for i in range(len(bb)):
        for j in range(i + 1, len(bb)):
            assert not bb[i][1].overlaps(bb[j][1]), ("text overlap", bb[i][0], bb[j][0])


KEY_H = 12.0


def main():
    S.use()
    ga = groups_a()
    gb, nfloor, ncell = groups_b()
    W, H = S.W_FULL, 0.60 * S.W_FULL + KEY_H / 72.0
    fig = plt.figure(figsize=(W, H))
    pt = 1.0 / 72.0
    L, RGT = 33 * pt / W, 1.0 - 3 * pt / W
    Hp = H * 72
    b_bot, b_h = 40.0 + KEY_H, 46.0
    a_lo_bot, a_lo_h, a_gap, a_up_h = 136.0 + KEY_H, 10.0, 3.0, 47.0
    yb = lambda v: v / Hp
    axb = fig.add_axes([L, yb(b_bot), RGT - L, yb(b_h)])
    axl = fig.add_axes([L, yb(a_lo_bot), RGT - L, yb(a_lo_h)])
    axu = fig.add_axes([L, yb(a_lo_bot + a_lo_h + a_gap), RGT - L, yb(a_up_h)])
    up = (52.0, 98.0)
    lo_c = 25.25; lo_r = (up[1] - up[0]) * a_lo_h / a_up_h
    axu.set_ylim(*up); axl.set_ylim(lo_c - lo_r / 2, lo_c + lo_r / 2)
    xs, spans, xlim = layout(ga)
    heads = draw((axu, axl), ga, xs, spans, xlim)
    broken(fig, axu, axl)
    axu.set_yticks([60, 70, 80, 90]); axl.set_yticks([25])
    axb.set_ylim(-8, 122)
    xsb, spansb, xlimb = layout(gb, extra=3.1)
    heads += draw((axb,), gb, xsb, spansb, xlimb, head_shift={"Networks, deg.": 1.2})
    axb.set_yticks([0, 50, 100])
    note = axb.text(1.0, 0.5, f"{nfloor} cells\nbelow 5%\nnot drawn", transform=offset_copy(axb.transAxes, fig=fig, x=-3, units="points"),
                    ha="right", va="center", fontsize=FS_T, color=S.GREY, linespacing=1.1)
    for ax in (axu, axl, axb):
        ax.tick_params(axis="y", pad=2)
    ylab = fig.text(7.0 * pt / W, yb(0.5 * (b_bot + a_lo_bot + a_lo_h + a_gap + a_up_h)), "Twelve-band mean satisfaction (%)",
                    rotation=90, ha="center", va="center", fontsize=S.FS)
    ya = yb(a_lo_bot + a_lo_h + a_gap + a_up_h + 3.5); ybb = yb(b_bot + b_h + 3.5)
    pa = fig.text(16 * pt / W, ya, "a", fontsize=S.FS_PANEL, fontweight="bold", ha="left", va="bottom")
    pb = fig.text(16 * pt / W, ybb, "b", fontsize=S.FS_PANEL, fontweight="bold", ha="left", va="bottom")
    h = [Line2D([], [], color=CW, marker=MW, ms=3.6, lw=0, label="$W$-greedy, $K$ = 6"),
         Line2D([], [], color=CD, marker=MD, ms=3.6, lw=0, label="tight DAgger, D4"),
         (Line2D([], [], color=S.GREY, marker=MW, ms=3.6, lw=0), Line2D([], [], color=S.GREY, marker=MD, ms=3.6, lw=0)),
        ]
    from matplotlib.legend_handler import HandlerTuple
    leg = fig.legend(handles=h, labels=[h[0].get_label(), h[1].get_label(), "floor cell"],
                     loc="upper right", bbox_to_anchor=(RGT, 1.0), ncol=3, fontsize=S.FS_X, handlelength=1.1,
                     handletextpad=0.25, columnspacing=1.0, borderpad=0.1, borderaxespad=0.0,
                     handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    hk = [Line2D([], [], color=S.INK, marker="|", ms=7.0, lw=0, mew=0.7),
          Line2D([], [], color=S.INK, marker="*", ms=5.6, lw=0, mew=0.6),
          Line2D([], [], color=S.INK, marker="*", mfc="white", ms=5.6, lw=0, mew=0.6)]
    key = fig.legend(handles=hk, labels=["95% interval over seeds", "adjusted", "nominal: paired difference excludes zero"],
                     loc="lower left", bbox_to_anchor=(L, 1.0 / Hp), ncol=3, fontsize=S.FS_X, handlelength=1.1,
                     handletextpad=0.25, columnspacing=1.0, borderpad=0.1, borderaxespad=0.0)
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    lb = leg.get_window_extent(rr)
    kb = key.get_window_extent(rr)
    assert kb.x1 <= fig.bbox.x1 and kb.y1 < axb.get_tightbbox(rr).y0, "key overflows or touches panel b labels"
    for t in heads + [pa]:
        assert not lb.overlaps(t.get_window_extent(rr)), ("legend overlaps", t.get_text())
    na = sum(len(g) for _, g in ga)
    check_overlap(fig, heads[:len(ga)] + [pa]); check_overlap(fig, heads[len(ga):] + [pb])
    assert note.get_window_extent(rr).x0 > axb.transData.transform((xsb[-1] + DX, 0))[0] + 4, "note too close to the last pair"
    print(f"figsize {W:.2f} x {H:.2f} in; legend width {lb.width / fig.dpi:.2f} in; real-network floor cells: {nfloor} of {ncell}")
    for head, items in ga + gb:
        for lab, w, d, star, floor in items:
            print(f"{head[:22]:22s} {lab:34s} W {w[0]:6.2f} [{w[1]:6.2f},{w[2]:6.2f}]  D4 {d[0]:6.2f} [{d[1]:6.2f},{d[2]:6.2f}]"
                  f"  diff {d[0] - w[0]:+6.2f} star={star} floor={floor}")
    print("conditions:", na, "+", sum(len(g) for _, g in gb))
    S.save(fig, "fig_scope")


if __name__ == "__main__":
    main()
