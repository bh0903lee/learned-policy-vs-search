"""Example network figure for Online Resource 1 (fig_example_net.pdf) and its caption macros (auto/auto_netfig.tex).

Run from anywhere:  python fig_example_net.py

Data (read only, nothing is re-run):
- start graph G0: stored evaluation bank results/g0bank_r_mlj/g0bank_r_mlj_seed<S>_eval_dense.json
- W-greedy at K=6 (Protocol B): results/mlj_s1_r_mlj_s1_matched_greedy_W_k6_seed<S>_traj.csv
- tight DAgger at D4:           results/mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed<S>_traj.csv
The stored swaps (a,b,c,d) are applied to G0 step by step; the edge hash of every reconstructed state (noop steps
included) is checked against the stored g_sha1, so the drawn graphs are the graphs of the evaluation runs.

The 380 evaluation targets are the targets with a connected start graph (20 seeds x first 20 bank entries, minus the
disconnected ones), as in the Stage 4 analysis.
Selection rule (fixed before drawing): the first of the 380 evaluation targets, in order of seed and target index,
that both methods satisfy at the tightest band, u = 0.1.
"""
import hashlib
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D5 = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(D5, "results")
OUT = os.path.join(D5, "paper_MLJ", "fig_example_net")
MACROS = os.path.join(D5, "paper_MLJ", "auto", "auto_netfig.tex")

U_BAND = 0.1
SEEDS = range(20)

# ---------------- style shared with fig_overview.py
FAMILY = "DejaVu Sans"
for fam in ("Helvetica", "Arial", "Liberation Sans", "Nimbus Sans"):
    if any(f.name == fam for f in fm.fontManager.ttflist):
        FAMILY = fam
        break
else:
    for p in ("/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
              "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
              "/usr/share/fonts/opentype/urw-base35/NimbusSans-Italic.otf"):
        if os.path.exists(p):
            fm.fontManager.addfont(p)
            FAMILY = "Nimbus Sans"
plt.rcParams.update({
    "font.family": FAMILY, "font.size": 7.5, "axes.linewidth": 0.6,
    "mathtext.fontset": "custom", "mathtext.rm": FAMILY, "mathtext.it": FAMILY + ":italic",
    "mathtext.bf": FAMILY + ":bold", "mathtext.sf": FAMILY, "mathtext.fallback": "stixsans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
})
BLUE, BLUE_L = "#0072B2", "#EAF2F8"      # W-greedy (search)
VERM = "#D55E00"                         # tight DAgger (candidate-oracle-free learner)
ADD = "#CC79A7"                          # added edges (Okabe-Ito reddish purple; not a method colour)
INK, MUTED, LINE, FAINT = "#222222", "#555555", "#BDBDBD", "#E3E3E3"


# ---------------- data
def edge_sha1(G):
    es = sorted((int(u), int(v)) if u < v else (int(v), int(u)) for u, v in G.edges())
    h = hashlib.sha1(f"n={G.number_of_nodes()};".encode())
    h.update(json.dumps(es).encode())
    return h.hexdigest()


def bank(seed):
    return json.load(open(os.path.join(RES, "g0bank_r_mlj", f"g0bank_r_mlj_seed{seed}_eval_dense.json")))["entries"][:20]


def traj(kind, seed):
    f = {"greedy": f"mlj_s1_r_mlj_s1_matched_greedy_W_k6_seed{seed}_traj.csv",
         "dagger": f"mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed{seed}_traj.csv"}[kind]
    d = pd.read_csv(os.path.join(RES, f))
    return d[d.row_kind == "path"]


def scan():
    """Counts over the 380 evaluation targets and the selected target (first in seed, target-index order)."""
    n_eval = n_g = n_d = n_both = 0
    pick = None
    for s in SEEDS:
        tg, td = traj("greedy", s), traj("dagger", s)
        for e in sorted(bank(s), key=lambda x: x["target_id"]):
            if not e["connected"]:
                continue
            t = e["target_id"]
            n_eval += 1
            sg = bool((tg[tg.target_id == t].W <= U_BAND).any())
            sd = bool((td[td.target_id == t].W <= U_BAND).any())
            n_g += sg; n_d += sd; n_both += sg and sd
            if pick is None and sg and sd:
                pick = (s, e, tg[tg.target_id == t].sort_values("step"), td[td.target_id == t].sort_values("step"))
    assert pick is not None
    return pick, dict(n_eval=n_eval, n_g=n_g, n_d=n_d, n_both=n_both)


def rebuild(rec):
    G = nx.Graph()
    G.add_nodes_from(rec["nodes"])
    for u, nbrs in rec["adj"]:
        for v in nbrs:
            G.add_edge(u, v)
    return G


def replay(G0, rows):
    """Apply all stored swaps, checking the hash at every step; return the graph at the first step with W <= u."""
    G = G0.copy()
    first = int(rows[rows.W <= U_BAND].iloc[0].step)
    G_first, n_swaps, first_swap = None, 0, None
    for _, r in rows.iterrows():
        if r.step > 0 and not r.noop:
            a, b, c, d = int(r.a), int(r.b), int(r.c), int(r.d)
            G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
            if r.step <= first:
                n_swaps += 1
                if first_swap is None:
                    first_swap = (a, b, c, d)
        assert r.g_sha1 == edge_sha1(G), f"hash mismatch at step {r.step}"     # noop rows included
        if r.step == first:
            G_first = G.copy()
    assert sorted(d for _, d in G_first.degree()) == sorted(d for _, d in G0.degree())
    last = rows[rows.step == rows.step.max()].iloc[0]
    return G_first, dict(step=first, swaps=n_swaps, first_swap=first_swap, steps=rows.step.to_numpy(),
                         W=rows.W.to_numpy(float), T=int(last.step), W_T=float(last.W), calls_T=int(last.oracle_cum),
                         n_in=int((rows.W <= U_BAND).sum()))


def ekey(u, v):
    return (u, v) if u < v else (v, u)


# ---------------- drawing
def draw_net(ax, G0, pos, G=None, title="", swap=None, col=None):
    ax.set_axis_off(); ax.set_aspect("equal")
    E0 = {ekey(*e) for e in G0.edges()}
    if G is None:
        keep, cut, add = E0, set(), set()
    else:
        E1 = {ekey(*e) for e in G.edges()}
        keep, cut, add = E0 & E1, E0 - E1, E1 - E0
    seg = lambda u, v: ([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]])  # noqa: E731
    for (u, v) in keep:
        ax.plot(*seg(u, v), color=LINE if G is None else FAINT, lw=0.35 if G is None else 0.3, zorder=1)
    for (u, v) in cut:
        ax.plot(*seg(u, v), color=INK, lw=0.7, ls=(0, (2.2, 1.2)), zorder=2)
    for (u, v) in add:
        ax.plot(*seg(u, v), color=ADD, lw=0.8, zorder=3)
    xy = np.array([pos[n] for n in G0.nodes()])
    ax.scatter(xy[:, 0], xy[:, 1], s=1.6, color=INK, lw=0, zorder=4)
    if swap is not None:                       # the four nodes of the method's first swap
        q = np.array([pos[n] for n in swap])
        ax.scatter(q[:, 0], q[:, 1], s=16, facecolor="none", edgecolor=col, lw=0.9, zorder=5)
    ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08)
    ax.set_title(title, fontsize=8, loc="left", pad=2)
    return len(cut), len(add)


def draw_swap(ax):
    """Schematic of one double-edge swap: (a,b),(c,d) -> (a,d),(c,b); every degree is unchanged."""
    ax.set_axis_off(); ax.set_xlim(0, 3.55); ax.set_ylim(-0.25, 1.3)
    P = {"a": (0.15, 1.0), "b": (0.95, 1.0), "c": (0.15, 0.2), "d": (0.95, 0.2)}
    Q = {k: (x + 2.05, y) for k, (x, y) in P.items()}
    for (u, v) in (("a", "b"), ("c", "d")):
        ax.plot([P[u][0], P[v][0]], [P[u][1], P[v][1]], color=INK, lw=0.9, ls=(0, (2.2, 1.2)))
    for (u, v) in (("a", "d"), ("c", "b")):
        ax.plot([Q[u][0], Q[v][0]], [Q[u][1], Q[v][1]], color=ADD, lw=1.2)
    for D in (P, Q):
        for k, (x, y) in D.items():
            ax.scatter([x], [y], s=70, color="white", edgecolor=INK, lw=0.7, zorder=3)
            ax.text(x, y, f"${k}$", ha="center", va="center", fontsize=8, zorder=4)
    ax.annotate("", xy=(1.95, 0.6), xytext=(1.2, 0.6),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, mutation_scale=7))
    ax.text(1.575, 0.78, "swap", ha="center", fontsize=8)
    ax.text(1.575, -0.15, "every degree unchanged", ha="center", fontsize=8, color=MUTED)
    ax.set_title(r"$\bf{d}$  one double-edge swap", fontsize=8, loc="left", pad=2)


def main():
    (seed, e, tg, td), cnt = scan()
    G0 = rebuild(e["graph"])
    assert edge_sha1(G0) == e["g0_sha1"] and nx.is_connected(G0)
    Gg, ig = replay(G0, tg)
    Gd, idg = replay(G0, td)
    W0 = float(tg[tg.step == 0].iloc[0].W)
    n = G0.number_of_nodes()
    pos = nx.spring_layout(G0, seed=7, iterations=300)        # one force-directed layout shared by (a)-(c)
    xy = np.array(list(pos.values())); c = xy.mean(0); sc = np.abs(xy - c).max()
    pos = {v: tuple((np.array(p) - c) / sc) for v, p in pos.items()}

    fig = plt.figure(figsize=(5.1, 3.75))       # print width (figstyle.W_FULL), so font sizes are true
    gs = fig.add_gridspec(2, 3, height_ratios=[2.15, 1.15], hspace=0.42, wspace=0.10,
                          left=0.03, right=0.98, top=0.95, bottom=0.11)
    axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))
    draw_net(axa, G0, pos, None, r"$\bf{a}$  start graph $G_0$")
    cg, ag = draw_net(axb, G0, pos, Gg, r"$\bf{b}$  $W$-greedy, $K{=}6$", ig["first_swap"], BLUE)
    cd, ad = draw_net(axc, G0, pos, Gd, r"$\bf{c}$  tight DAgger, D4", idg["first_swap"], VERM)
    for ax, info in ((axb, ig), (axc, idg)):
        ax.text(0.0, -1.16, f"$W\\leq{U_BAND:g}$ first at step {info['step']}",
                ha="center", va="top", fontsize=8, color=MUTED)
    leg = [Line2D([0], [0], color=INK, lw=0.8, ls=(0, (2.2, 1.2)), label="removed edge"),
           Line2D([0], [0], color=ADD, lw=1.0, label="added edge"),
           Line2D([0], [0], marker="o", ls="none", mfc="none", mec=MUTED, ms=4, mew=0.8, label="first swap")]
    axa.legend(handles=leg, loc="upper left", bbox_to_anchor=(-0.02, 0.0), frameon=False, fontsize=8,
               handlelength=1.5, handletextpad=0.4, borderaxespad=0, ncol=2, columnspacing=0.7, labelspacing=0.3)

    draw_swap(fig.add_subplot(gs[1, 0]))

    # (e) W against step, log scale
    axe = fig.add_subplot(gs[1, 1:])
    _p = axe.get_position(); axe.set_position([_p.x0 + 0.04, _p.y0, _p.width - 0.04, _p.height])
    for info, col, lab in ((ig, BLUE, r"$W$-greedy, $K{=}6$"), (idg, VERM, "tight DAgger, D4")):
        axe.plot(info["steps"], info["W"], color=col, lw=0.9, label=lab, zorder=3)
        axe.scatter([info["step"]], [info["W"][info["steps"] == info["step"]][0]], s=16, color=col, zorder=4)
    axe.axhline(U_BAND, color=INK, lw=0.6, ls=":", zorder=2)
    axe.text(0.5, U_BAND * 0.86, f"$u={U_BAND:g}$", va="top", fontsize=8)
    axe.set_yscale("log"); axe.set_xlim(0, max(ig["T"], idg["T"])); axe.set_ylim(0.03, 2.0)
    axe.set_yticks([0.03, 0.1, 0.3, 1, 2]); axe.set_yticklabels(["0.03", "0.1", "0.3", "1", "2"])
    axe.minorticks_off()
    axe.set_xlabel("step", fontsize=8, labelpad=1); axe.set_ylabel("$W$", fontsize=8)
    axe.tick_params(width=0.8, length=2.5, labelsize=8, top=False, right=False)
    axe.legend(loc="upper right", frameon=False, fontsize=8)
    axe.set_title(r"$\bf{e}$  worst-scaled residual $W$ along each episode (dot: first $W\leq u$)",
                  fontsize=8, loc="left", pad=2)
    # panel letters in the shared style of figstyle.py (bold lowercase letter, plain title)
    import re
    import figstyle
    for ax in fig.axes:
        mt = re.match(r"\$\\bf\{(\w)\}\$\s+(.*)", ax.get_title(loc="left"))
        if mt:
            ax.set_title("", loc="left")
            figstyle.panel(ax, mt.group(1), mt.group(2), dy=2.0)
    fig.savefig(OUT + ".pdf")
    os.makedirs(os.path.join(HERE, "preview"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "preview", "fig_example_net.png"), dpi=300)   # preview only, not a submission file

    m = {
        "NetBand": f"{U_BAND:g}", "NetN": str(n), "NetM": str(G0.number_of_edges()), "NetWzero": f"{W0:.2f}",
        "NetNeval": str(cnt["n_eval"]), "NetNboth": str(cnt["n_both"]),
        "NetNsatG": str(cnt["n_g"]), "NetNsatD": str(cnt["n_d"]),
        "NetGStep": str(ig["step"]), "NetGSwaps": str(ig["swaps"]), "NetGCut": str(cg), "NetGAdd": str(ag),
        "NetGT": str(ig["T"]), "NetGWT": f"{ig['W_T']:.2f}", "NetGCallsT": str(ig["calls_T"]),
        "NetDStep": str(idg["step"]), "NetDSwaps": str(idg["swaps"]), "NetDCut": str(cd), "NetDAdd": str(ad),
        "NetDT": str(idg["T"]), "NetDWT": f"{idg['W_T']:.2f}", "NetDCallsT": str(idg["calls_T"]),
        "NetShared": str(len(({ekey(*x) for x in Gg.edges()} - {ekey(*x) for x in G0.edges()})
                             & ({ekey(*x) for x in Gd.edges()} - {ekey(*x) for x in G0.edges()}))),
    }
    assert ig["W_T"] > U_BAND and idg["W_T"] > U_BAND      # caption says both leave the band again
    with open(MACROS, "w") as fh:
        fh.write("% generated by paper_MLJ/figures/fig_example_net.py; do not edit\n")
        for k, v in m.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(json.dumps({**m, "seed": seed, "target": e["target_id"]}))


if __name__ == "__main__":
    main()
