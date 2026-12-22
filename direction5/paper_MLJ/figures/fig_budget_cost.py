import csv
import os
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as S

FRONTIER = os.path.join(S.RES, "mlj_s4_r_mlj_s4_cost_analysis_cost_frontier.csv")
CURVE = os.path.join(S.RES, "mlj_s4_r_mlj_s4_cost_analysis_greedy_curve.csv")
BUD = os.path.join(S.RES, "mlj_s7_r_mlj_s7_bud20_steps.csv")
SAT = os.path.join(S.RES, "mlj_s5_r_mlj_s5_sat_analysis_levels.csv")
SCR = os.path.join(S.RES, "mlj_s5x_r_mlj_s5x_screen_vs_search.csv")
TCH = os.path.join(S.RES, "mlj_s5_r_mlj_s5_teacher_steps.csv")

LEARNERS = [("dagger_tight", "D4", 0.83), ("bc_tight", "D4", 0.95), ("ppo", "D16", 0.72),
            ("S4", "D16", 0.88), ("value_PE", "D16", 1.13)]
YLIM = (20, 90)
W_IN, H_IN = 372.0 / 72.0, 2.85
AX_W, GAP, AX_B, AX_H = (1.92, 1.36, 0.81), 0.10, 1.05, 1.62
LEG_X, LEG_Y0, LEG_DY = 0.05, 0.495, 0.150


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def stat(r):
    return float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"])


def ebar(ax, x, s, color, marker, filled=True, ms=S.MS, z=4, **kw):
    ax.errorbar([x], [s[0]], yerr=[[s[0] - s[1]], [s[2] - s[0]]], fmt=marker, ms=ms, color=color,
                mfc=color if filled else "white", mec=color, mew=0.8, elinewidth=S.LW_THIN, zorder=z, **kw)


def parse_level(tag):
    if tag == "1x":
        return "", 1
    m = re.fullmatch(r"([DU])(\d+)", tag)
    return (m.group(1), int(m.group(2))) if m else None


def below(ax, text, x, ylow, color, dx=0.0, gap=2.0):
    ax.annotate(text, (x, ylow), xytext=(dx, -gap), textcoords="offset points", fontsize=S.FS_X, color=color,
                ha="center", va="top")


def above(ax, text, x, y, color, dx=0.0, gap=2.0):
    ax.annotate(text, (x, y), xytext=(dx, gap), textcoords="offset points", fontsize=S.FS_X, color=color,
                ha="center", va="bottom")


def check(fig):
    import numpy as np
    from matplotlib.text import Text
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    boxes = [t.get_window_extent(r) for t in texts]
    for t in texts:
        t.set_visible(False)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].min(axis=2)
    for t in texts:
        t.set_visible(True)
    H = img.shape[0]
    n = 0
    for t, bb in zip(texts, boxes):
        x0, x1, y0, y1 = int(bb.x0), int(bb.x1) + 1, int(H - bb.y1), int(H - bb.y0) + 1
        if (img[max(y0, 0):y1, max(x0, 0):x1] < 200).any():
            n += 1; print("CHECK ink under text:", repr(t.get_text()))
        if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > img.shape[1] or bb.y1 > H:
            n += 1; print("CHECK outside canvas:", repr(t.get_text()))
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if boxes[i].overlaps(boxes[j]):
                n += 1; print("CHECK text/text:", repr(texts[i].get_text()), repr(texts[j].get_text()))
    print("CHECK problems:", n)


def main():
    S.use()
    fr = {r["arm"]: r for r in read(FRONTIER)}
    bud = {r["id"]: r for r in read(BUD) if r["kind"] == "level"}
    calls = {a: float(fr[a]["calls_mean"]) for a in fr}
    calls["value_PE"], calls["ppo"] = calls["S4"], calls["S0"]
    calls["dagger_tight"] = calls.get("dagger_tight", calls["S0"]); calls["bc_tight"] = calls.get("bc_tight", calls["S0"])

    fig = plt.figure(figsize=(W_IN, H_IN))
    x0 = 0.44
    a = fig.add_axes([x0 / W_IN, AX_B / H_IN, AX_W[0] / W_IN, AX_H / H_IN])
    b = fig.add_axes([(x0 + AX_W[0] + GAP) / W_IN, AX_B / H_IN, AX_W[1] / W_IN, AX_H / H_IN], sharey=a)
    c = fig.add_axes([(x0 + AX_W[0] + AX_W[1] + 2 * GAP) / W_IN, AX_B / H_IN, AX_W[2] / W_IN, AX_H / H_IN], sharey=a)
    for ax in (b, c):
        ax.tick_params(axis="y", labelleft=False)
    blue = S.METHOD["wgreedy"][0]

    wg = sorted((int(re.match(r"wgreedy(\d+)$", k).group(1)), k) for k in fr if re.match(r"wgreedy\d+$", k))
    sat0 = {r["arm"]: r for r in read(SAT)}
    for K in (12, 16, 32):
        fr[f"wgreedy{K}"] = sat0[f"wgreedy_K{K}"]; calls[f"wgreedy{K}"] = 1 + (K + 1) * 60
        wg.append((K, f"wgreedy{K}"))
    xs = [calls[k] for _, k in wg]; st = [stat(fr[k]) for _, k in wg]
    a.errorbar(xs, [s[0] for s in st], yerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]], color=blue,
               marker="o", ms=3.0, lw=S.LW, elinewidth=S.LW_THIN, zorder=3)
    for (k, _), x, s in zip(wg, xs, st):
        if k == 1:
            a.annotate("$K$=1", (x, s[0]), xytext=(5.5, 0), textcoords="offset points", fontsize=S.FS_X,
                       color=blue, ha="left", va="center")
        elif k == 6:
            above(a, "6", x, s[2], blue, dx=-1.0, gap=7.5)
        elif k == 16:
            above(a, "16", x, s[2], blue)
        else:
            below(a, f"{k}", x, s[1], blue, dx={8: 2.5, 4: -1.0, 32: 2.0}.get(k, 0.0), gap=3.5 if k == 4 else 2.0)
    cur = read(CURVE)
    for k, ls in ((6, (0, (4, 2))), (8, (0, (1.2, 1.4)))):
        arm = f"wgreedy{k}"
        pts = sorted((float(r["budget"]), float(r["mean"])) for r in cur
                     if r["arm"] == arm and float(r["budget"]) < calls[arm])
        pts.append((calls[arm], float(fr[arm]["mean"])))
        a.plot([p[0] for p in pts], [p[1] for p in pts], color=blue, ls=ls, lw=0.8, zorder=2)
    scr0 = {r["id"]: r for r in read(SCR) if r["kind"] == "level"}
    vcol = S.METHOD["dagger_tight"][0]
    for k, side in ((2, -1), (4, 1)):
        xk = 1 + (k + 1) * 60
        sk = stat(scr0[f"sv_D4_k{k}"])
        ebar(a, xk, sk, vcol, "*", filled=False, ms=6.5, z=5)
        a.annotate(f"$k$={k}", (xk, sk[0]), xytext=(5.5 * side, 0), textcoords="offset points",
                   fontsize=S.FS_X, ha="left" if side > 0 else "right", va="center", color=vcol)
    sb = stat(fr["beam"])
    ebar(a, calls["beam"], sb, S.INK, "*", ms=6)
    below(a, "beam", calls["beam"], sb[1], S.INK)
    col, mk, _ = S.METHOD["S0"]
    s0 = stat(fr["S0"]); sr = stat(fr["random"])
    ybase = min(s0[1], sr[1])
    ebar(a, calls["S0"], s0, col, mk, filled=False)
    below(a, "S0", calls["S0"], ybase, col, gap=3.5)
    xr = calls["random"] * 1.22
    ebar(a, xr, sr, S.GREY, "x", ms=3.8)
    a.annotate("random", (xr, ybase), xytext=(1.5, -3.5), textcoords="offset points", fontsize=S.FS_X,
               ha="left", va="top", color=S.MUTED)
    for key, top, dx in LEARNERS:
        col, mk, _ = S.METHOD[key]
        s1, sE = stat(bud[f"{key}_1x"]), stat(bud[f"{key}_{top}"])
        x = calls[key] * dx
        ebar(a, x, s1, col, mk, filled=False); ebar(a, x, sE, col, mk, filled=True)
        a.annotate("", xy=(x, sE[0] - 1.3), xytext=(x, s1[0] + 1.3),
                   arrowprops=dict(arrowstyle="-|>", lw=0.6, color=col, mutation_scale=5, shrinkA=0, shrinkB=0), zorder=2)
        print(f"a  {key:13s} calls={calls[key]:.0f}  1x={s1[0]:.2f}  {top}={sE[0]:.2f}")
    a.set_xscale("log"); a.set_xlim(38, 2700); a.set_ylim(*YLIM)
    a.set_xticks([61, 181, 421, 1021, 1981]); a.set_xticklabels(["61", "181", "421", "1021", "1981"])
    a.set_xticks([121, 241, 301, 541, 781], minor=True); a.tick_params(axis="x", which="minor", length=2.0)
    a.xaxis.set_minor_formatter(plt.NullFormatter())
    a.set_xlabel("Inference oracle calls per target")
    a.set_ylabel("Twelve-band mean satisfaction (%)")
    S.ygrid(a); S.panel(a, "a", "inference cost")

    sat = {r["arm"]: r for r in read(SAT)}
    scr = {r["id"]: r for r in read(SCR) if r["kind"] == "level"}
    klev = [(K, float(sat[f"wgreedy_K{K}"]["mean"])) for K in (1, 2, 3, 4, 6, 8, 12, 16, 32)]
    beam_y = float(fr["beam"]["mean"])
    expert_y = float(next(r for r in read(TCH) if r["id"] == "wl1greedy_K8")["mean"])
    extra = {"dagger_tight": ("dagger_tight", (8, 16)), "value_PE": ("value_fiedler", (32, 64)), "ppo": ("ppo", (32, 64))}
    nl = len(LEARNERS)
    for ax, axis, letter, title in ((b, "D", "b", "D axis"), (c, "U", "c", "U axis")):
        for i, (key, _, _) in enumerate(LEARNERS):
            col, mk, _ = S.METHOD[key]
            pts = []
            for rid, r in bud.items():
                if not rid.startswith(key + "_"):
                    continue
                p = parse_level(rid[len(key) + 1:])
                if p is None or p[0] not in ("", axis):
                    continue
                pts.append((p[1],) + stat(r))
            if axis == "D" and key in extra:
                sk, mults = extra[key]
                have = {p[0] for p in pts}
                pts += [(mlt,) + stat(sat[f"{sk}_D{mlt}"]) for mlt in mults if mlt not in have]
            pts.sort()
            dxf = 2 ** (0.11 * (i - (nl - 1) / 2))
            ax.plot([p[0] * dxf for p in pts], [p[1] for p in pts], color=col, lw=S.LW, zorder=3)
            for p in pts:
                ebar(ax, p[0] * dxf, p[1:], col, mk, filled=p[0] > 1)
            for p in pts:
                print(f"{letter}  {key:13s} x={p[0]:>2d} mean={p[1]:.2f} CI=[{p[2]:.2f},{p[3]:.2f}]")
        ax.set_xscale("log", base=2)
        if axis == "D":
            ax.set_xticks([1, 4, 16, 64]); ax.set_xticklabels(["1×", "4×", "16×", "64×"]); ax.set_xlim(0.5, 150)
        else:
            ax.set_xticks([1, 4, 16]); ax.set_xticklabels(["1×", "4×", "16×"]); ax.set_xlim(0.68, 23)
        ax.minorticks_off()
        ax.set_xlabel("Training targets (D)" if axis == "D" else "Budget on 12 targets (U)")
        ax.tick_params(axis="y", length=0)
        S.panel(ax, letter, title)
    colD = S.METHOD["dagger_tight"][0]
    xs4 = 4 * 2 ** (0.11 * (0 - (nl - 1) / 2))
    for k, dy in ((2, -1.0), (4, 1.0)):
        st = stat(scr[f"sv_D4_k{k}"])
        ebar(b, xs4, st, colD, "*", filled=False, ms=6.0, z=5)
        b.annotate(f"$k$={k}", (xs4, st[0]), xytext=(6, dy), textcoords="offset points", fontsize=S.FS_X,
                   color=colD, ha="left", va="center")
        print(f"b  screen k={k} mean={st[0]:.2f}")
    tr = c.get_yaxis_transform()
    pt = 1.0 / (AX_W[2] * 72.0)
    nudge = {12: -2.2, 16: 2.2}
    for K, y in klev:
        dy = nudge.get(K, 0.0)
        c.plot([1.0, 1.0 + 3 * pt], [y, y], transform=tr, color=S.MUTED, lw=0.8, clip_on=False,
               solid_capstyle="butt")
        c.annotate(f"{K}", (1.0, y), xycoords=tr, xytext=(5.5, dy), textcoords="offset points", ha="left",
                   va="center", fontsize=S.FS_X, color=S.MUTED, annotation_clip=False)
    c.text(1.0 + 23 * pt, 0.5, "$K$ of $W$-greedy at equal quality", transform=c.transAxes, rotation=90,
           ha="center", va="center", fontsize=S.FS_X, color=S.MUTED, clip_on=False)
    b.plot([105], [beam_y], marker="*", ms=6, color=S.INK, lw=0, zorder=4)
    b.annotate("beam", (105, beam_y), xytext=(-5.5, 0), textcoords="offset points", ha="right", va="center",
               fontsize=S.FS_X, color=S.INK)
    b.plot([0.64], [expert_y], marker="_", ms=7, mew=1.4, color=colD, lw=0, zorder=4)
    b.annotate("expert", (0.64, expert_y), xytext=(-3.5, 3.5), textcoords="offset points", ha="left", va="bottom",
               fontsize=S.FS_X, color=colD)
    h = [Line2D([], [], color=S.METHOD[k][0], marker=S.METHOD[k][1], ms=S.MS, lw=S.LW, label=S.METHOD[k][2])
         for k, _, _ in LEARNERS]
    h2 = [Line2D([], [], color=blue, marker="o", ms=3.0, lw=S.LW, label="$W$-greedy, $K$ = 1–32"),
          Line2D([], [], color=blue, ls=(0, (4, 2)), lw=0.8, label="$K$ = 6, stopped at a call limit"),
          Line2D([], [], color=blue, ls=(0, (1.2, 1.4)), lw=0.8, label="$K$ = 8, stopped at a call limit")]
    h3 = [Line2D([], [], color=S.METHOD["dagger_tight"][0], marker="*", mfc="white", ms=6.0, lw=0,
                 label="policy-screened search (post hoc)"),
          Line2D([], [], color=S.MUTED, marker="s", mfc="white", ms=S.MS, lw=0, label="open: baseline training budget (1×)"),
          Line2D([], [], color=S.MUTED, marker="s", ms=S.MS, lw=0, label="filled: more training")]
    kw = dict(loc="lower left", fontsize=S.FS_X, borderpad=0.0, borderaxespad=0.0, handletextpad=0.45)
    for row, (hh, hl, cs) in enumerate(((h, 1.7, 1.5), (h2, 1.9, 1.5), (h3, 0.9, 1.1))):
        lg = fig.legend(handles=hh, bbox_to_anchor=(LEG_X / W_IN, (LEG_Y0 - row * LEG_DY) / H_IN), ncol=len(hh),
                        columnspacing=cs, handlelength=hl, **kw)
        fig.canvas.draw()
        print(f"legend row {row}: {lg.get_window_extent().width / fig.dpi:.2f} in of {W_IN - LEG_X:.2f}")
    fig.text(LEG_X / W_IN, (LEG_Y0 - 3 * LEG_DY) / H_IN,
             "Bars: 95% seed-bootstrap intervals, 20 seeds  ·  points offset horizontally for visibility",
             fontsize=S.FS_X, color=S.INK, ha="left", va="bottom")
    if os.environ.get("FIG_CHECK"):
        check(fig)
    S.save(fig, "fig_budget_cost")


if __name__ == "__main__":
    main()
