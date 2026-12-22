import os

import matplotlib.pyplot as plt
import pandas as pd

import figstyle as S

B4 = os.path.join(S.RES, "mlj_s2_r_mlj_s2_b4_analysis_contrasts.csv")
DIAG = os.path.join(S.RES, "mlj_s5_r_mlj_s5_diag_analysis_ranking.csv")
CHANCE = os.path.join(S.RES, "mlj_s2_r_mlj_s2_b4_top1_chance.csv")
G = S.METHOD
ROWS = [
    ("Common settings", "BC", "b4", "bc", G["bc_tight"][0], "D", True),
    (None, "DAgger", "b4", "dagger", G["dagger_tight"][0], "p", True),
    (None, "SCST", "b4", "scst", G["ppo"][0], "<", True),
    (None, "REINFORCE", "b4", "reinforce", G["ppo"][0], ">", True),
    (None, "value", "b4", "value_none", G["value"][0], "v", True),
    (None, "value$_{\\mathrm{PE}}$", "b4", "value_fiedler", G["value_PE"][0], "h", True),
    ("Information ladder", "S0", "b4", "c1_S0", G["S0"][0], "P", True),
    (None, "S1", "b4", "c1_S1", G["S4"][0], "^", True),
    (None, "S2", "b4", "c1_S2", G["S4"][0], "^", True),
    (None, "S3$_{\\ell}$", "b4", "c1_S3_ell", G["S4"][0], "^", True),
    (None, "S3$_{Q}$", "b4", "c1_S3_Q", G["S4"][0], "^", True),
    (None, "S3$_{\\lambda}$", "b4", "c1_S3_lam", G["S4"][0], "^", True),
    (None, "S4", "b4", "c1_S4", G["S4"][0], "^", True),
    ("Tight DAgger", "1×", "diag", "dagger_tight_1x", G["dagger_tight"][0], "s", False),
    (None, "D4", "diag", "dagger_tight_D4", G["dagger_tight"][0], "s", True),
    (None, "D16", "diag", "dagger_tight_D16", G["dagger_tight"][0], "s", True),
]


def values():
    b4 = pd.read_csv(B4).set_index("id")
    dg = pd.read_csv(DIAG)
    dg = dg[dg.source == "all"]
    out = []
    for grp, lab, src, key, col, mk, fill in ROWS:
        v = {}
        for met in ("pair_acc", "top1"):
            if src == "b4":
                r = b4.loc[f"B4_{key}_{met}"]
                v[met] = (r["estimate"], r["boot95_low"], r["boot95_high"])
            else:
                r = dg[(dg.scorer == key) & (dg.metric == met)].iloc[0]
                v[met] = (100 * r["mean"], 100 * r["ci_lo"], 100 * r["ci_hi"])
        out.append((grp, lab, col, mk, fill, v))
    return out


def main():
    S.use()
    rows = values()
    ch = pd.read_csv(CHANCE).set_index("id").loc["B4_random_top1", "estimate"]
    GAP, PAD = 0.8, 0.7
    xs, spans, x = [], [], PAD
    for grp, *_ in rows:
        if grp:
            if xs:
                spans[-1][2] = x
                x += GAP
            spans.append([grp, x, None])
        xs.append(x + 0.5); x += 1.0
    spans[-1][2] = x
    xlim = (0.0, x + PAD)
    W = S.W_FULL
    left, right, tick_zone, ph, gap, top = 40.0, 3.0, 33.0, 52.0, 13.0, 13.0
    Hp = tick_zone + 2 * ph + gap + top
    H = Hp / 72.0
    fig = plt.figure(figsize=(W, H))
    fx = lambda v: v / (W * 72.0)
    fy = lambda v: v / Hp
    b = fig.add_axes([fx(left), fy(tick_zone), 1 - fx(left + right), fy(ph)])
    a = fig.add_axes([fx(left), fy(tick_zone + ph + gap), 1 - fx(left + right), fy(ph)], sharex=b)
    for ax, met, chance, ylim, yt, lab in ((a, "pair_acc", 50.0, (44, 90), [50, 60, 70, 80, 90], "random order"),
                                           (b, "top1", ch, (10, 54), [20, 30, 40, 50], "random choice,\nties counted")):
        ax.axhline(chance, **S.ZERO)
        for xx, (grp, lab_, col, mk, fill, v) in zip(xs, rows):
            m, lo, hi = v[met]
            ax.errorbar([xx], [m], yerr=[[m - lo], [hi - m]], fmt=mk, ms=S.MS, color=col, mfc=col if fill else "white",
                        mec=col, mew=0.9, elinewidth=S.LW_THIN, capsize=1.5, zorder=3)
            print(f"{met:8s} {lab_:22s} {m:6.1f} [{lo:6.1f}, {hi:6.1f}]")
        for (_, _, x1), (_, x0, _) in zip(spans[:-1], spans[1:]):
            ax.axvline(0.5 * (x1 + x0), color=S.FAINT, lw=0.7, zorder=1)
        ax.set_ylim(*ylim); ax.set_yticks(yt)
        ax.tick_params(axis="y", pad=2)
        from matplotlib.transforms import offset_copy
        ax.text(xlim[1], chance, lab, transform=offset_copy(ax.transData, fig=fig, x=-3, y=1.5, units="points"),
                fontsize=S.FS_X, color=S.MUTED, ha="right", va="bottom", linespacing=1.05)
    a.set_xlim(*xlim)
    a.tick_params(axis="x", labelbottom=False)
    b.set_xticks(xs)
    b.set_xticklabels([r[1] for r in rows], rotation=30, ha="right", rotation_mode="anchor")
    b.tick_params(axis="x", pad=1.5)
    a.set_ylabel("Pairwise\naccuracy (%)", labelpad=2, linespacing=1.05)
    b.set_ylabel("Top-1\nagreement (%)", labelpad=2, linespacing=1.05)
    fig.align_ylabels([a, b])
    from matplotlib.transforms import blended_transform_factory, offset_copy
    trh = offset_copy(blended_transform_factory(a.transData, a.transAxes), fig=fig, y=3.5, units="points")
    heads = [a.text(0.5 * (x0 + x1), 1.0, grp, transform=trh, ha="center", va="bottom", fontsize=S.FS)
             for grp, x0, x1 in spans]
    pa = fig.text(fx(1.5), fy(tick_zone + 2 * ph + gap + 3.5), "a", fontsize=S.FS_PANEL, fontweight="bold", ha="left", va="bottom")
    pb = fig.text(fx(1.5), fy(tick_zone + ph + 3.5), "b", fontsize=S.FS_PANEL, fontweight="bold", ha="left", va="bottom")
    fig.canvas.draw()
    rr = fig.canvas.get_renderer()
    tx = heads + [pa, pb, a.yaxis.label, b.yaxis.label]
    bb = [(t.get_text(), t.get_window_extent(rr)) for t in tx]
    for i in range(len(bb)):
        for j in range(i + 1, len(bb)):
            assert not bb[i][1].overlaps(bb[j][1]), ("text overlap", bb[i][0], bb[j][0])
    print(f"figsize {W:.2f} x {H:.2f} in (height/width {H / W:.3f})")
    S.save(fig, "fig_ranking")


if __name__ == "__main__":
    main()
