"""Schematic overview figure (MLJ Fig. 1): problem (a), method (b, c) and findings (d).

Drawn at final print size: 5.1 in wide (text width 5.17 in); all lettering is 8 pt (panel letters 9.5 pt;
sub/superscripts are smaller), as the journal asks for 8-12 pt. No titles are drawn inside the figure.
Schematic only: no result file is read and no satisfaction level is drawn. The numbers shown are
design values and counts: K = 6, the pool of 32 candidates, inference oracle calls per target
(421 vs 61), the training-budget multipliers 1x, 4x, 16x (12, 48, 192 training targets, drawn as squares).
Panel (d) shows four findings as pictograms; marker heights are schematic and only the order
relative to the reference line follows the manuscript (Protocol B, benchmark cell, twelve-band mean;
Section "Training budget"):
  1x: all five learners below W-greedy (K = 6); 4x (D4): tight DAgger above;
  S4 (from D4) and value_PE (D16) reach W-greedy, both at 421 calls;
  uniform-only pool: tight DAgger at 4x below W-greedy on the same pool;
  stronger search (glossary: beam and W-greedy with K >= 12) ahead of the five learners of the
  training-budget study.
Palette: Okabe-Ito hues (colour-blind safe), deepened for text (>= 4.5:1 on white):
blue = search, vermillion = candidate-oracle-free learner, bluish green = candidate-oracle-augmented
learner, sky blue = bridge-biased candidates and added edges. In (c) and (d) marks also differ in shape
(triangle, circle, diamond, line style).
Output
  paper_MLJ/fig_overview.pdf; preview figures/preview/fig_overview.png (300 dpi)
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D5 = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(D5, "paper_MLJ", "fig_overview")

# ---------------- fonts: Helvetica > Arial > Liberation Sans > Nimbus Sans (Helvetica clone) > DejaVu Sans
FAMILY = "DejaVu Sans"
for fam in ("Helvetica", "Arial", "Liberation Sans", "Nimbus Sans"):
    if any(f.name == fam for f in fm.fontManager.ttflist):
        FAMILY = fam
        break
else:
    for p in ("/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
              "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
              "/usr/share/fonts/opentype/urw-base35/NimbusSans-Italic.otf",
              "/usr/share/fonts/opentype/urw-base35/NimbusSans-BoldItalic.otf"):
        if os.path.exists(p):
            fm.fontManager.addfont(p)
            FAMILY = "Nimbus Sans"

plt.rcParams.update({
    "font.family": FAMILY, "font.size": 8.0, "axes.linewidth": 0.6,
    "mathtext.fontset": "custom", "mathtext.rm": FAMILY, "mathtext.it": FAMILY + ":italic",
    "mathtext.bf": FAMILY + ":bold", "mathtext.sf": FAMILY, "mathtext.fallback": "stixsans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
})

# ---------------- palette (Okabe-Ito based); *_T = text variants with >= 4.5:1 contrast on white
BLUE, BLUE_T, BLUE_L = "#0072B2", "#005A8C", "#EAF2F8"          # search
VERM, VERM_T, VERM_L = "#D55E00", "#A34700", "#FBF0E7"          # candidate-oracle-free learner
GREEN, GREEN_T = "#009E73", "#00704F"       # candidate-oracle-augmented learner
SKY = "#56B4E9"                                                  # added edges, bridge-biased candidates
INK, MUTED, LINE, FAINT = "#222222", "#555555", "#BDBDBD", "#E3E3E3"
NEUTRAL_L = "#F5F5F5"

FS, FS_S, FS_X, FS_T, FS_L = 8.0, 8.0, 8.0, 8.0, 9.5
LW_BOX = 0.5

W_IN, H_IN = 5.1, 5.33
Y_BOT = 0.0
fig = plt.figure(figsize=(W_IN, H_IN - Y_BOT))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W_IN)
ax.set_ylim(Y_BOT, H_IN)
ax.axis("off")
REN = fig.canvas.get_renderer()


# ---------------- helpers (all coordinates in inches, origin bottom-left)
def txt(x, y, s, size=FS, color=INK, weight="normal", ha="left", va="center", z=6, **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z, **kw)


def width(t):
    return t.get_window_extent(REN).width / fig.dpi


def rich(x, y, parts, size=FS, z=6):
    """One line of mixed runs: parts = [(text, weight, colour)]; returns the end x."""
    for part in parts:
        s, w, col = part[:3]
        t = txt(x, y, s, size=size, color=col, weight=w, z=z)
        dx = width(t)
        x += dx
    return x


def box(x0, y0, x1, y1, fc="white", ec="none", lw=LW_BOX, r=0.035, z=1):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(x0, y0, x1, y1, color=INK, lw=0.7, ms=5, z=4):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color,
                                 lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def title(x, y, letter, s):
    txt(x, y, letter, size=FS_L, weight="bold")
    # panel titles are not drawn inside the figure (author decision 12-09); the caption carries them


def hrule(x0, x1, y):
    ax.plot([x0, x1], [y, y], color=LINE, lw=0.5, zorder=1)


def mini_graph(cx, cy, s, swap=False, z=5, node_r=0.021):
    """A small 7-node toy graph; with swap=True one double-edge swap is drawn (degrees unchanged)."""
    P = [(-1.0, 0.55), (-0.35, 0.95), (0.45, 0.85), (1.0, 0.25), (0.55, -0.6), (-0.25, -0.75), (-0.9, -0.35)]
    P = [(cx + px * s, cy + py * s) for px, py in P]
    E = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0), (0, 2), (6, 4), (0, 3)]
    rem, add = [(1, 2), (5, 6)], [(1, 6), (5, 2)]
    for u, v in E:
        if swap and (u, v) in rem:
            ax.plot([P[u][0], P[v][0]], [P[u][1], P[v][1]], color=MUTED, lw=0.55, ls=(0, (2, 1.3)), zorder=z)
        else:
            ax.plot([P[u][0], P[v][0]], [P[u][1], P[v][1]], color=LINE, lw=0.7, zorder=z)
    if swap:
        for u, v in add:
            ax.plot([P[u][0], P[v][0]], [P[u][1], P[v][1]], color=SKY, lw=1.4, zorder=z + 1,
                    solid_capstyle="round")
    for i, p in enumerate(P):
        hot = swap and i in (1, 2, 5, 6)
        ax.add_patch(Circle(p, node_r, fc=INK if hot else "#4D4D4D", ec="white", lw=0.4, zorder=z + 2))


def swap_glyph(cx, cy, s, ang, node_r=0.007, z=5):
    ca, sa = math.cos(ang), math.sin(ang)
    pts = [(cx + (px * ca - py * sa) * s / 2, cy + (px * sa + py * ca) * s / 2)
           for px, py in ((-1, 1), (1, 1), (-1, -1), (1, -1))]
    A, B, C, D = pts
    for p, q in ((A, B), (C, D)):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=LINE, lw=0.5, ls=(0, (1.4, 1.0)), zorder=z)
    for p, q in ((A, D), (C, B)):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=SKY, lw=0.9, zorder=z + 1, solid_capstyle="round")
    for p in pts:
        ax.add_patch(Circle(p, node_r, fc=INK, ec="none", zorder=z + 2))


def badge(x, y, n, r=0.068, z=8):
    """A numbered factor badge (filled circle, white digit) linking panel c factors to panel d findings."""
    ax.add_patch(Circle((x, y), r, fc="#5A5A5A", ec="none", zorder=z))
    txt(x, y - 0.004, str(n), size=FS, color="white", weight="bold", ha="center", z=z + 1)


def mark(x, y, kind, z=7):
    """Learner marks: vermillion triangle = candidate-oracle-free, green circle = candidate-oracle-augmented."""
    if kind == "free":
        ax.plot([x], [y], marker="^", ms=5.0, mfc=VERM, mec=VERM, mew=0.6, zorder=z)
    elif kind == "free_o":
        ax.plot([x], [y], marker="^", ms=5.0, mfc="white", mec=VERM, mew=0.8, zorder=z)
    elif kind == "aug":
        ax.plot([x], [y], marker="o", ms=4.6, mfc=GREEN, mec=GREEN, mew=0.6, zorder=z)



H = H_IN
DL = 0.145                      # line spacing of 8-pt text

# =====================================================================================
# (a) The task
# =====================================================================================
title(0.04, H - 0.10, "a", "")

yg = H - 0.66
ax.add_patch(Circle((0.10, H - 0.32), 0.023, fc="white", ec=INK, lw=0.6, zorder=5))
txt(0.16, H - 0.32, "start $G_0$", color=MUTED)
mini_graph(0.36, yg, 0.20)
arrow(0.66, yg, 1.30, yg, color=INK, lw=0.8)
txt(0.98, yg + 0.12, "swaps keep", ha="center")
txt(0.98, yg - 0.12, "every degree", ha="center")
ax.add_patch(Circle((1.20, H - 0.32), 0.023, fc=VERM, ec="none", zorder=5))
txt(1.26, H - 0.32, "$G_t$ in all bands", color=MUTED)
mini_graph(1.60, yg, 0.20, swap=True)
ax.plot([1.90, 2.02], [yg + 0.08, yg + 0.08], color=SKY, lw=1.4)
txt(2.05, yg + 0.08, "add", color=MUTED)
ax.plot([1.90, 2.02], [yg - 0.08, yg - 0.08], color=MUTED, lw=0.55, ls=(0, (2, 1.3)))
txt(2.05, yg - 0.08, "cut", color=MUTED)


# residual plot: signed residual in tolerance units, G0 (open) -> G_t (filled)
RX0, RX1 = 0.30, 1.04
zx = lambda z: RX0 + (z + 2.0) / 4.0 * (RX1 - RX0)  # noqa: E731
U = 0.80
rows = [("$C$", 1.7, 0.35, False), ("$r$", -1.8, -0.45, False), (r"$\langle\ell\rangle$", 1.9, 0.55, True),
        ("$Q$", 1.3, -0.30, True), (r"$\lambda_2$", -1.45, 0.50, True)]
ytop, dy = H - 1.08, 0.135
ybot = ytop - dy * (len(rows) - 1)
ax.add_patch(Rectangle((zx(-U), ybot - 0.08), zx(U) - zx(-U), ytop - ybot + 0.16, fc=BLUE_L, ec="none", zorder=2))
ax.plot([zx(0)] * 2, [ybot - 0.08, ytop + 0.08], color=BLUE, lw=0.4, ls=":", zorder=3)
for i, (lab, z0, z1, glob) in enumerate(rows):
    y = ytop - i * dy
    txt(0.14, y, lab, ha="center", color=BLUE_T if glob else MUTED)
    sgn = 1 if z1 > z0 else -1
    arrow(zx(z0) + sgn * 0.028, y, zx(z1) - sgn * 0.028, y, color="#9A9A9A", lw=0.5, ms=3.5)
    ax.add_patch(Circle((zx(z0), y), 0.023, fc="white", ec=INK, lw=0.6, zorder=5))
    ax.add_patch(Circle((zx(z1), y), 0.023, fc=VERM, ec="none", zorder=5))
yax = ybot - 0.12
ax.plot([RX0, RX1], [yax, yax], color=INK, lw=0.5, zorder=3)
for zt, lab in ((-U, "$-u$"), (0, "0"), (U, "$u$")):
    ax.plot([zx(zt)] * 2, [yax, yax - 0.025], color=INK, lw=0.5)
    txt(zx(zt), yax - 0.10, lab, ha="center")
txt(0.06, yax - 0.25, "error / tolerance", color=MUTED)
A_BOT = yax - 0.35

# why costly (light neutral note with an accent bar)
NX0, NX1 = 1.20, 2.30
ny1 = H - 0.96
box(NX0, A_BOT, NX1, ny1, fc=NEUTRAL_L, ec="none", z=1)
ax.plot([NX0, NX0], [A_BOT + 0.03, ny1 - 0.03], color=BLUE, lw=1.6, solid_capstyle="butt", zorder=2)
yy = ny1 - 0.11
txt(NX0 + 0.07, yy, "Why it is costly", weight="bold")
for parts in ([("• one swap moves", "normal", INK)], [("  ", "normal", INK), ("several metrics", "bold", INK)],
              [("• ", "normal", INK), (r"$\langle\ell\rangle$, $Q$, $\lambda_2$", "normal", BLUE_T), (" need", "normal", INK)],
              [("  the ", "normal", INK), ("whole graph", "bold", BLUE_T)],
              [("• one ", "normal", INK), ("oracle call", "bold", BLUE_T)],
              [("  recomputes all 5", "normal", INK)]):
    yy -= 0.137
    rich(NX0 + 0.07, yy, parts)

ax.plot([2.37, 2.37], [A_BOT, H - 0.04], color=FAINT, lw=0.5)

# =====================================================================================
# (b) One step, two ways; cost
# =====================================================================================
BX = 2.44
title(BX, H - 0.10, "b", "")

ys = H - 0.62
box(BX + 0.02, ys - 0.17, BX + 0.36, ys + 0.17, fc="white", ec=INK, lw=0.6, r=0.03, z=3)
mini_graph(BX + 0.19, ys, 0.11, node_r=0.013)
txt(BX + 0.19, ys + 0.29, "state", color=MUTED, ha="center")
arrow(BX + 0.38, ys, BX + 0.50, ys, color=INK, lw=0.6, ms=4)
CBX = BX + 0.52
box(CBX, ys - 0.22, CBX + 0.44, ys + 0.22, fc="white", ec=LINE, lw=LW_BOX, r=0.03, z=3)
for k in range(9):
    r_, c_ = divmod(k, 3)
    swap_glyph(CBX + 0.09 + c_ * 0.13, ys + 0.11 - r_ * 0.11, 0.065, 0.4 * ((k % 3) - 1))
txt(CBX + 0.27, ys + 0.34, "32 candidates", color=MUTED, ha="center")

LX0, LX1 = 3.60, W_IN - 0.04
yS1 = H - 0.20
yS0 = yS1 - 0.52
yL1 = yS0 - 0.08
yL0 = yL1 - 0.52
box(LX0, yS0, LX1, yS1, fc=BLUE_L, ec=BLUE, lw=LW_BOX, z=2)
box(LX0, yL0, LX1, yL1, fc=VERM_L, ec=VERM, lw=LW_BOX, z=2)
arrow(CBX + 0.46, ys + 0.06, LX0 - 0.01, ys + 0.10, color=BLUE, lw=0.7, ms=4.5)
arrow(CBX + 0.46, ys - 0.10, LX0 - 0.01, yL1 - 0.14, color=VERM, lw=0.7, ms=4.5)

# search lane
r1, r2, r3 = yS1 - 0.10, yS1 - 0.26, yS1 - 0.42
rich(LX0 + 0.06, r1, [("$W$-greedy", "bold", BLUE_T), (" search, $K=6$", "normal", BLUE_T)])
hts = [0.10, 0.07, 0.12, 0.04, 0.09, 0.11]
for k, h in enumerate(hts):
    ax.add_patch(Rectangle((LX0 + 0.08 + k * 0.055, r2 - 0.06), 0.036, h, fc=BLUE if h == min(hts) else "#A9CBE3",
                           ec="none", zorder=4))
txt(LX0 + 0.47, r2, "true $W$ of 6", color=BLUE_T)
rich(LX0 + 0.06, r3, [("6 calls", "bold", BLUE_T), (" → lowest $W$", "normal", BLUE_T)])

# learner lane
r1, r2, r3 = yL1 - 0.10, yL1 - 0.26, yL1 - 0.42
txt(LX0 + 0.06, r1, "Candidate-oracle-free", weight="bold", color=VERM_T)
for k in range(32):
    h = 0.12 * (1 - k / 36)
    ax.add_patch(Rectangle((LX0 + 0.08 + k * 0.0092, r2 - 0.06), 0.0060, h, fc=VERM if k == 0 else "#F0BFA0",
                           ec="none", zorder=4))
txt(LX0 + 0.47, r2, "32 scored by $f_\\theta$", color=VERM_T)
rich(LX0 + 0.06, r3, [("0 calls", "bold", VERM_T), (" → top score", "normal", VERM_T)])

# offline training of f_theta
FX1 = LX0 - 0.10
box(BX + 0.02, yL0, FX1, yL0 + 0.48, fc=NEUTRAL_L, ec="none", z=1)
rich(BX + 0.07, yL0 + 0.38, [("$f_\\theta$ trained first", "bold", INK)])
txt(BX + 0.07, yL0 + 0.24, "DAgger, BC, PPO")
_e = rich(BX + 0.07, yL0 + 0.10, [("budget: see ", "normal", MUTED), ("c", "bold", INK)])
badge(_e + 0.10, yL0 + 0.10, 2)
arrow(FX1 + 0.01, yL0 + 0.25, LX0 - 0.01, yL0 + 0.25, color=VERM, lw=0.7, ms=4.5)

# cost bars: inference oracle calls per target, to scale
yc = yL0 - 0.17
txt(BX + 0.02, yc, "Inference oracle calls per target", weight="bold")
CB0, CB1 = 3.20, 4.76
bs = (CB1 - CB0) / 421
txt(BX + 0.02, yc - 0.16, "$W$-greedy", color=BLUE_T)
ax.add_patch(Rectangle((CB0, yc - 0.20), 421 * bs, 0.08, fc=BLUE, ec="none", zorder=4))
txt(CB1 + 0.04, yc - 0.16, "421", color=BLUE_T, weight="bold")
txt(BX + 0.02, yc - 0.32, "this learner", color=VERM_T)
ax.add_patch(Rectangle((CB0, yc - 0.36), 61 * bs, 0.08, fc=VERM, ec="none", zorder=4))
txt(CB0 + 61 * bs + 0.04, yc - 0.32, "61", color=VERM_T, weight="bold")
txt(CB0 + 61 * bs + 0.26, yc - 0.32, "record calls only", color=MUTED)
rich(BX + 0.02, yc - 0.48, [("value$_{\\mathrm{PE}}$, S4", "bold", GREEN_T), (" also measure 6: ", "normal", GREEN_T),
                            ("421", "bold", GREEN_T)])
B_BOT = yc - 0.57

Y1 = min(A_BOT, B_BOT) - 0.04
hrule(0.04, W_IN - 0.04, Y1)

# =====================================================================================
# (c) The controlled comparison
# =====================================================================================
title(0.04, Y1 - 0.12, "c", "")
CT = Y1 - 0.27                  # top of the cards
CH = 1.36
CB = CT - CH
XM0, XM1 = 0.06, 1.40
XI0, XI1 = 1.45, 3.02
XB0, XB1 = 3.07, 4.06
XP0, XP1 = 4.11, W_IN - 0.04

box(XM0, CB, XM1, CT, fc="white", ec=BLUE, lw=LW_BOX, z=1)
rich(XM0 + 0.06, CT - 0.13, [("Matched", "bold", BLUE_T), (" (Protocol B)", "normal", MUTED)])
pills = ["underlying residual $W$", "candidate count", "candidate-generation rule",
         "connectivity rule", "oracle", "start graph"]
for k, s in enumerate(pills):
    y = CT - 0.34 - k * 0.172
    box(XM0 + 0.03, y - 0.07, XM1 - 0.03, y + 0.07, fc=BLUE_L, ec="none", r=0.06, z=2)
    txt((XM0 + XM1) / 2, y, s, ha="center")

for x0, x1 in ((XI0, XI1), (XB0, XB1), (XP0, XP1)):
    box(x0, CB, x1, CT, fc="white", ec=LINE, lw=LW_BOX, z=1)
_lab = txt((XI0 + XP1) / 2, CT + 0.13, "factors studied", color=MUTED, ha="center", z=7)
_hw = width(_lab) / 2 + 0.05
ax.plot([XI0, XI0, (XI0 + XP1) / 2 - _hw], [CT + 0.05, CT + 0.13, CT + 0.13], color=MUTED, lw=0.5, zorder=2)
ax.plot([(XI0 + XP1) / 2 + _hw, XP1, XP1], [CT + 0.13, CT + 0.13, CT + 0.05], color=MUTED, lw=0.5, zorder=2)

# card 1: information access (information ladder S0-S4)
x0 = XI0
badge(XI1 - 0.13, CT, 1)
txt(x0 + 0.06, CT - 0.13, "Information", weight="bold")
txt(x0 + 0.06, CT - 0.28, "metric channels opened", color=MUTED)
BW, BG = 0.19, 0.045
for k in range(5):
    col = VERM if k == 0 else (GREEN if k == 4 else "#C9C9C9")
    xb = x0 + 0.08 + k * (BW + BG)
    ax.add_patch(Rectangle((xb, CT - 0.58), BW, 0.03 + k * 0.035, fc=col, ec="none", zorder=3))
    txt(xb + BW / 2, CT - 0.665, f"S{k}", color=MUTED, ha="center")
txt(x0 + 0.08 + BW / 2, CT - 0.48, "none", color=VERM_T, ha="center", weight="bold")
txt(x0 + 0.08 + 5 * (BW + BG) - 0.02, CT - 0.48, "all 5", color=GREEN_T, weight="bold")
ax.plot([x0 + 0.06, XI1 - 0.06], [CT - 0.755] * 2, color=FAINT, lw=0.5)
txt(x0 + 0.06, CT - 0.85, "candidate-oracle-free:", color=VERM_T)
txt(x0 + 0.06, CT - 0.85 - 0.137, "tight DAgger, tight BC, PPO", color=VERM_T)
txt(x0 + 0.06, CT - 0.85 - 2 * 0.137 - 0.02, "candidate-oracle-augmented:", color=GREEN_T)
txt(x0 + 0.06, CT - 0.85 - 3 * 0.137 - 0.02, "value$_{\\mathrm{PE}}$, S4", color=GREEN_T)

# card 2: training budget (D axis: 12, 48, 192 training targets)
x0 = XB0
badge(XB1 - 0.13, CT, 2)
txt(x0 + 0.06, CT - 0.13, "Training budget", weight="bold")
txt(x0 + 0.06, CT - 0.28, "more targets (D)", color=MUTED)
ysq = CT - 0.80
for (m, n, cx, cols, s, col) in ((1, 12, 0.07, 3, 0.032, "#3A3A3A"), (4, 48, 0.23, 6, 0.032, "#6E6E6E"),
                                 (16, 192, 0.48, 16, 0.0265, "#A3A3A3")):
    for k in range(n):
        r_, c_ = divmod(k, cols)
        ax.add_patch(Rectangle((x0 + cx + c_ * s, ysq + r_ * s), s * 0.78, s * 0.78, fc=col, ec="none", zorder=3))
    txt(x0 + cx + cols * s / 2 - s * 0.11, ysq - 0.10, f"{m}×", weight="bold", ha="center")
txt(x0 + 0.06, CT - 1.10, "or more data and", color=MUTED)
txt(x0 + 0.06, CT - 1.10 - 0.137, "steps (U)", color=MUTED)

# card 3: candidate pool
x0 = XP0
badge(XP1 - 0.13, CT, 3)
txt(x0 + 0.06, CT - 0.13, "Candidate pool", weight="bold")
txt(x0 + 0.06, CT - 0.28, "same for both", color=MUTED)
DX = (XP1 - XP0 - 0.16) / 15
for (lab, yy, half) in (("benchmark", CT - 0.45, True), ("uniform-only", CT - 0.80, False)):
    for k in range(32):
        r_, c_ = divmod(k, 16)
        bb = half and k % 2 == 1
        if bb:
            ax.plot([x0 + 0.08 + c_ * DX], [yy - r_ * 0.055], marker="D", ms=2.4, mfc=SKY, mec="#1F6F9F",
                    mew=0.4, zorder=3)
        else:
            ax.add_patch(Circle((x0 + 0.08 + c_ * DX, yy - r_ * 0.055), 0.0165, fc="#BDBDBD", ec="none", zorder=3))
    txt(x0 + 0.06, yy - 0.17, lab, weight="bold", color=INK)
ax.plot([x0 + 0.10], [CT - 1.22], marker="D", ms=2.8, mfc=SKY, mec="#1F6F9F", mew=0.4, zorder=3)
txt(x0 + 0.16, CT - 1.22, "bridge-biased", color=MUTED)

Y2 = CB - 0.07
hrule(0.04, W_IN - 0.04, Y2)

# =====================================================================================
# (d) Findings: four pictograms against W-greedy at K = 6 (schematic heights)
# =====================================================================================
title(0.04, Y2 - 0.12, "d", "")
txt(W_IN - 0.05, Y2 - 0.12, "Protocol B, benchmark cell  ·  up = higher satisfaction (schematic)",
    color=MUTED, ha="right")

CG, CX0 = 0.05, 0.05
CW = (W_IN - 2 * CX0 - 3 * CG) / 4
CY1 = Y2 - 0.25
CY0 = CY1 - 1.05
TY1, TY2 = CY0 + 0.24, CY0 + 0.095       # two text lines at the card foot


def card(i, head1, head2, nb=None):
    x0 = CX0 + i * (CW + CG)
    box(x0, CY0, x0 + CW, CY1, fc="white", ec=LINE, lw=LW_BOX, z=1)
    if nb:
        badge(x0 + CW - 0.12, CY1, nb)
    txt(x0 + 0.05, CY1 - 0.12, head1, weight="bold")
    txt(x0 + 0.05, CY1 - 0.12 - DL, head2, weight="bold")
    return x0


def ref(x0, x1, y, lw=0.9, ls="-"):
    ax.plot([x0, x1], [y, y], color=BLUE, lw=lw, ls=ls, zorder=3)


PY = CY1 - 0.50                          # reference line of the pictograms

# 1. more training lifts tight DAgger above W-greedy at K = 6
x0 = card(0, "More training lifts", "tight DAgger", nb=2)
ref(x0 + 0.07, x0 + CW - 0.06, PY)
mark(x0 + 0.24, PY - 0.11, "free_o")
mark(x0 + 0.86, PY + 0.07, "free")
arrow(x0 + 0.30, PY - 0.09, x0 + 0.80, PY + 0.06, color=VERM, lw=0.6, ms=4)
rich(x0 + 0.05, TY1, [("1×: ", "normal", INK), ("all five", "bold", INK), (" below", "normal", INK)])
rich(x0 + 0.05, TY2, [("4×: ", "normal", INK), ("above", "bold", VERM_T), (" $W$-greedy", "normal", INK)])

# 2. reaching W-greedy saves no calls
x0 = card(1, "S4, value$_{\\mathrm{PE}}$ reach", "$W$-greedy", nb=1)
ref(x0 + 0.07, x0 + CW - 0.06, PY)
mark(x0 + 0.22, PY, "aug")
mark(x0 + 0.42, PY, "aug")
txt(x0 + CW - 0.06, PY - 0.13, "$W$-greedy $K=6$", color=BLUE_T, ha="right")
txt(x0 + 0.05, TY1, "at 4× and 16×, with")
rich(x0 + 0.05, TY2, [("421 calls: ", "normal", INK), ("none saved", "bold", GREEN_T)])

# 3. the lead depends on the candidate pool
x0 = card(2, "The lead depends", "on the pool", nb=3)
for k, (lab, dy_) in enumerate((("benchmark", 0.055), ("uniform-only", -0.055))):
    yr = PY + 0.085 - k * 0.21
    txt(x0 + 0.05, yr, lab, color=MUTED)
    ref(x0 + 0.78, x0 + CW - 0.07, yr)
    mark(x0 + 0.78 + (CW - 0.85) / 2, yr + dy_, "free")
txt(x0 + 0.05, TY1, "tight DAgger at 4×,")
rich(x0 + 0.05, TY2, [("same pool", "bold", VERM_T), (" for both", "normal", INK)])

# 4. beam and W-greedy with K >= 12 stay ahead of the five learners
x0 = card(3, "Stronger search", "stays ahead")
for y, ls, lab in ((PY + 0.095, (0, (1, 1.2)), "beam"), (PY - 0.025, (0, (3, 1.6)), "$K\\geq 12$")):
    ref(x0 + 0.07, x0 + 0.66, y, lw=0.8, ls=ls)
    txt(x0 + 0.70, y, lab, color=BLUE_T)
box(x0 + 0.07, PY - 0.25, x0 + 0.66, PY - 0.08, fc="#F1F1F1", ec="none", r=0.02, z=2)
for k, (kind, y) in enumerate((("free", PY - 0.13), ("free_o", PY - 0.20), ("aug", PY - 0.17), ("free", PY - 0.21),
                               ("aug", PY - 0.14))):
    mark(x0 + 0.14 + k * 0.115, y, kind)
txt(x0 + 0.70, PY - 0.165, "all five", color=MUTED)
txt(x0 + 0.05, TY1, "more calls; ahead of")
txt(x0 + 0.05, TY2, "the five learners")

# legend for marks
YLG = CY0 - 0.12
lx = 0.06
for kind, lab in (("free", "candidate-oracle-free (open: 1×)"), ("aug", "candidate-oracle-augmented")):
    mark(lx + 0.04, YLG, kind)
    lx = rich(lx + 0.11, YLG, [(lab, "normal", MUTED)]) + 0.14
ax.plot([lx, lx + 0.18], [YLG, YLG], color=BLUE, lw=0.9)
rich(lx + 0.22, YLG, [("$W$-greedy $K=6$", "normal", MUTED)])
print("bottom y =", round(YLG - 0.08, 3), "(set H_IN so that this is ~0)")

fig.savefig(OUT + ".pdf")
os.makedirs(os.path.join(HERE, "preview"), exist_ok=True)
fig.savefig(os.path.join(HERE, "preview", "fig_overview.png"), dpi=300)
print("wrote", OUT + ".pdf", "font:", FAMILY)
