"""Quality against inference cost and against training budget (MLJ main-text figure; three panels, one y axis).

Inputs (result CSVs only)
  results/mlj_s4_r_mlj_s4_cost_analysis_cost_frontier.csv  W-greedy K ladder, beam, random, learners, calls_mean
  results/mlj_s4_r_mlj_s4_cost_analysis_greedy_curve.csv   W-greedy K=6, 8 stopped at a call budget
  results/mlj_s7_r_mlj_s7_bud20_steps.csv                    kind=level rows: <learner>_{1x,U4,U16,D4,D16}
  results/mlj_s5_r_mlj_s5_sat_analysis_levels.csv          W-greedy K = 1..32 levels; saturation arms D8..D64
  results/mlj_s5x_r_mlj_s5x_screen_vs_search.csv           screened search (scorer tight DAgger D4, k = 2, 4)
  results/mlj_s5_r_mlj_s5_teacher_steps.csv                expert of tight DAgger (weighted-L1 greedy, K = 8)
Output
  paper_MLJ/fig_budget_cost.pdf (+ figures/preview/fig_budget_cost.png)
Panels: a quality vs inference oracle calls; b D axis (more training targets); c U axis (same targets, more data/steps).
"""
import csv
import os
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as S

FRONTIER = os.path.join(S.RES, "mlj_s4_r_mlj_s4_cost_analysis_cost_frontier.csv")
CURVE = os.path.join(S.RES, "mlj_s4_r_mlj_s4_cost_analysis_greedy_curve.csv")
BUD = os.path.join(S.RES, "mlj_s7_r_mlj_s7_bud20_steps.csv")
SAT = os.path.join(S.RES, "mlj_s5_r_mlj_s5_sat_analysis_levels.csv")          # W-greedy K ladder, saturation arms
SCR = os.path.join(S.RES, "mlj_s5x_r_mlj_s5x_screen_vs_search.csv")           # screened search levels (post hoc)
TCH = os.path.join(S.RES, "mlj_s5_r_mlj_s5_teacher_steps.csv")                # expert of tight DAgger

# learner key, largest arm of the budget table, x-offset factor in panel a
LEARNERS = [("dagger_tight", "D4", 0.94), ("bc_tight", "D4", 1.10), ("ppo", "D16", 0.84),
            ("S4", "D16", 0.89), ("value_PE", "D16", 1.13)]
YLIM = (20, 90)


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


def main():
    S.use()
    fr = {r["arm"]: r for r in read(FRONTIER)}
    bud = {r["id"]: r for r in read(BUD) if r["kind"] == "level"}
    calls = {a: float(fr[a]["calls_mean"]) for a in fr}
    calls["value_PE"], calls["ppo"] = calls["S4"], calls["S0"]      # same inference protocol
    calls["dagger_tight"] = calls.get("dagger_tight", calls["S0"]); calls["bc_tight"] = calls.get("bc_tight", calls["S0"])

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(S.W_FULL, 3.05), sharey=True,
                                  gridspec_kw=dict(width_ratios=[1.35, 1.35, 0.72], left=0.09, right=0.875,
                                                   top=0.94, bottom=0.335, wspace=0.10))
    blue = S.METHOD["wgreedy"][0]

    # ---------------- a: quality vs inference oracle calls
    wg = sorted((int(re.match(r"wgreedy(\d+)$", k).group(1)), k) for k in fr if re.match(r"wgreedy\d+$", k))
    xs = [calls[k] for _, k in wg]; st = [stat(fr[k]) for _, k in wg]
    a.errorbar(xs, [s[0] for s in st], yerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]], color=blue,
               marker="o", ms=3.0, lw=S.LW, elinewidth=S.LW_THIN, zorder=3)
    for (k, _), x, s in zip(wg, xs, st):
        if k == 8:
            off, ha, va = (-3, 3.5), "right", "bottom"
        elif k == 1:
            off, ha, va = (5, -1), "left", "top"
        elif x == calls["S4"]:
            off, ha, va = (0, -9), "center", "top"
        else:
            off, ha, va = (3.5, -4), "center", "top"
        a.annotate(f"$K$={k}" if k == 1 else f"{k}", (x, s[0]), xytext=off, textcoords="offset points",
                   fontsize=S.FS_X, color=blue, ha=ha, va=va)
    cur = read(CURVE)
    for k, ls in ((6, (0, (4, 2))), (8, (0, (1.2, 1.4)))):
        arm = f"wgreedy{k}"
        pts = sorted((float(r["budget"]), float(r["mean"])) for r in cur
                     if r["arm"] == arm and float(r["budget"]) < calls[arm])
        pts.append((calls[arm], float(fr[arm]["mean"])))
        a.plot([p[0] for p in pts], [p[1] for p in pts], color=blue, ls=ls, lw=0.8, zorder=2)
    ebar(a, calls["beam"], stat(fr["beam"]), S.INK, "*", ms=6)
    a.annotate("beam", (calls["beam"], stat(fr["beam"])[0]), xytext=(0, -9), textcoords="offset points",
               fontsize=S.FS_X, ha="center", va="top", color=S.INK)
    ebar(a, calls["random"] * 1.04, stat(fr["random"]), S.GREY, "x", ms=3.8)
    a.annotate("random", (calls["random"] * 1.04, stat(fr["random"])[1]), xytext=(-3, -2), textcoords="offset points",
               fontsize=S.FS_X, ha="left", va="top", color=S.MUTED)
    col, mk, _ = S.METHOD["S0"]
    ebar(a, calls["S0"] * 1.22, stat(fr["S0"]), col, mk, filled=False)
    a.annotate("S0", (calls["S0"] * 1.22, stat(fr["S0"])[2]), xytext=(0, 2), textcoords="offset points",
               fontsize=S.FS_X, ha="center", va="bottom", color=col)
    for key, top, dx in LEARNERS:
        col, mk, _ = S.METHOD[key]
        s1, sE = stat(bud[f"{key}_1x"]), stat(bud[f"{key}_{top}"])
        x = calls[key] * dx
        ebar(a, x, s1, col, mk, filled=False); ebar(a, x, sE, col, mk, filled=True)
        a.annotate("", xy=(x, sE[0] - 1.3), xytext=(x, s1[0] + 1.3),
                   arrowprops=dict(arrowstyle="-|>", lw=0.6, color=col, mutation_scale=5, shrinkA=0, shrinkB=0), zorder=2)
        print(f"a  {key:13s} calls={calls[key]:.0f}  1x={s1[0]:.2f}  {top}={sE[0]:.2f}")
    a.set_xscale("log"); a.set_xlim(42, 2100); a.set_ylim(*YLIM)
    a.set_xticks([60, 100, 200, 400, 1000]); a.set_xticklabels(["60", "100", "200", "400", "1000"])
    a.set_xlabel("Inference oracle calls per target")
    a.set_ylabel("Twelve-band mean satisfaction (%)")
    S.ygrid(a); S.panel(a, "a", "inference cost")

    # ---------------- b, c: training budget, read on the scale of the search (right axis: K of W-greedy)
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
            if axis == "D" and key in extra:       # arms of the saturation study (20 seeds)
                sk, mults = extra[key]
                have = {p[0] for p in pts}
                pts += [(mlt,) + stat(sat[f"{sk}_D{mlt}"]) for mlt in mults if mlt not in have]
            pts.sort()
            dxf = 2 ** (0.11 * (i - (nl - 1) / 2))
            ax.plot([p[0] * dxf for p in pts], [p[1] for p in pts], color=col, lw=S.LW, zorder=3)
            for p in pts:                      # open marker at the common training budget, as in panel a
                ebar(ax, p[0] * dxf, p[1:], col, mk, filled=p[0] > 1)
            for p in pts:
                print(f"{letter}  {key:13s} x={p[0]:>2d} mean={p[1]:.2f} CI=[{p[2]:.2f},{p[3]:.2f}]")
        ax.set_xscale("log", base=2)
        if axis == "D":
            ax.set_xticks([1, 4, 16, 64]); ax.set_xticklabels(["1×", "4×", "16×", "64×"]); ax.set_xlim(0.68, 150)
        else:
            ax.set_xticks([1, 4, 16]); ax.set_xticklabels(["1×", "4×", "16×"]); ax.set_xlim(0.68, 23)
        ax.minorticks_off()
        ax.set_xlabel("Training targets (D)" if axis == "D" else "Data and steps (U)")
        ax.tick_params(axis="y", length=0)
        S.panel(ax, letter, title)
    # screened search (post hoc): W-greedy measuring only the first k candidates of tight DAgger at D4
    colD = S.METHOD["dagger_tight"][0]
    xs4 = 4 * 2 ** (0.11 * (0 - (nl - 1) / 2))
    for k, lab in ((2, "screen, 2"), (4, "screen, 4")):
        st = stat(scr[f"sv_D4_k{k}"])
        ebar(b, xs4, st, colD, "*", filled=False, ms=6.0, z=5)
        b.annotate(lab, (xs4, st[0]), xytext=(5, 0), textcoords="offset points", fontsize=S.FS_X, color=colD,
                   ha="left", va="center")
        print(f"b  screen k={k} mean={st[0]:.2f}")
    # reference levels as short ticks on the right edge of panel c (no lines through the data):
    # W-greedy at K candidates per step (the search scale), beam, and the expert of tight DAgger
    tr = c.get_yaxis_transform()
    nudge = {12: -1.1, 16: 1.1}
    for K, y in klev:
        colK = blue if K == 6 else S.MUTED
        c.plot([1.0, 1.035], [y, y], transform=tr, color=colK, lw=0.8 if K == 6 else 0.6, clip_on=False)
        c.text(1.075, y + nudge.get(K, 0.0), f"{K}", transform=tr, ha="left", va="center",
               fontsize=S.FS_X, color=colK, fontweight="bold" if K == 6 else "normal", clip_on=False)
    c.text(1.36, 0.42, "candidates per step of an equal $W$-greedy", transform=c.transAxes, rotation=90,
           ha="center", va="center", fontsize=S.FS_X, color=S.MUTED, clip_on=False)
    # beam (right, free space above the curves) and the expert (left edge): marker + label, no lines
    b.plot([105], [beam_y], marker="*", ms=6, color=S.INK, lw=0, zorder=4)
    b.annotate("beam", (105, beam_y), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
               fontsize=S.FS_X, color=S.INK)
    b.plot([0.86], [expert_y], marker="_", ms=7, mew=1.4, color=colD, lw=0, zorder=4)
    b.annotate("expert", (0.86, expert_y), xytext=(-3, 5), textcoords="offset points", ha="left", va="bottom",
               fontsize=S.FS_X, color=colD)
    # ---------------- one legend for the three panels
    h = [Line2D([], [], color=S.METHOD[k][0], marker=S.METHOD[k][1], ms=S.MS, lw=S.LW, label=S.METHOD[k][2])
         for k, _, _ in LEARNERS]
    h2 = [Line2D([], [], color=blue, marker="o", ms=3.0, lw=S.LW, label="$W$-greedy, $K$ = 1, 2, 3, 4, 6, 8"),
          Line2D([], [], color=S.METHOD["dagger_tight"][0], marker="*", mfc="white", ms=6.0, lw=0, label="screened search (post hoc)"),
          Line2D([], [], color=S.MUTED, marker="s", mfc="white", ms=S.MS, lw=0, label="open: common training budget (1×)"),
          Line2D([], [], color=S.MUTED, marker="s", ms=S.MS, lw=0, label="filled: more training (a: largest arm)")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.075, 0.115), ncol=5, fontsize=S.FS_X,
               columnspacing=1.3, handlelength=1.6)
    fig.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.075, 0.0), ncol=2, fontsize=S.FS_X,
               columnspacing=2.0, handlelength=1.8)
    S.save(fig, "fig_budget_cost")


if __name__ == "__main__":
    main()
