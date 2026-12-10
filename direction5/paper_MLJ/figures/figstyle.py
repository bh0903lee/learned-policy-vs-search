"""Shared figure style of the MLJ manuscript and Online Resource 1.

One font (Helvetica clone, embedded TrueType/Type 42), one size scale, one colour-blind-safe palette
(Okabe-Ito) with a fixed method -> (colour, marker) map, and one panel-label style (bold lowercase
letter at the top left of the panel, as in fig_overview.py and fig_example_net.py).
Figures are drawn at their print width (text width of sn-jnl: 372 pt = 5.17 in), so font sizes are true.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D5 = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(D5, "results")
PAPER = os.path.join(D5, "paper_MLJ")

FAMILY = "DejaVu Sans"
for _fam in ("Helvetica", "Arial", "Liberation Sans", "Nimbus Sans"):
    if any(f.name == _fam for f in fm.fontManager.ttflist):
        FAMILY = _fam
        break
else:
    for _p in ("/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf",
               "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf",
               "/usr/share/fonts/opentype/urw-base35/NimbusSans-Italic.otf",
               "/usr/share/fonts/opentype/urw-base35/NimbusSans-BoldItalic.otf"):
        if os.path.exists(_p):
            fm.fontManager.addfont(_p)
            FAMILY = "Nimbus Sans"

W_FULL = 5.1                      # inches; text width is 5.17 in
FS, FS_S, FS_X, FS_PANEL = 8.0, 8.0, 8.0, 9.5   # lettering >= 8 pt at print size (journal rule: 8-12 pt)
LW, LW_THIN, MS = 1.2, 0.7, 3.8

RC = {
    "font.family": FAMILY, "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
    "xtick.labelsize": FS_S, "ytick.labelsize": FS_S, "legend.fontsize": FS_X,
    "axes.linewidth": 0.8, "lines.linewidth": LW, "lines.markersize": MS,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.top": False, "ytick.right": False, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": True, "axes.spines.right": True,   # closed box (author reference figures, 12-09)
    "mathtext.fontset": "custom", "mathtext.rm": FAMILY, "mathtext.it": FAMILY + ":italic",
    "mathtext.bf": FAMILY + ":bold", "mathtext.sf": FAMILY, "mathtext.fallback": "stixsans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": 0.4,
    "legend.labelspacing": 0.3, "legend.columnspacing": 1.0, "legend.borderaxespad": 0.2,
    "errorbar.capsize": 2.0,
}

# Okabe-Ito
BLUE, VERM, GREEN, ORANGE, SKY, PURPLE = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7"
GREEN_D = "#00573D"   # darker green: S4 (candidate-oracle-augmented, as value_PE)
INK, MUTED, GREY, LINE, FAINT = "#222222", "#555555", "#8A8A8A", "#BDBDBD", "#E3E3E3"

# fixed method -> (colour, marker, label); the same in every figure
METHOD = {
    "wgreedy": (BLUE, "o", "$W$-greedy"),
    "greedy": (BLUE, "o", "greedy"),
    "beam": (INK, "*", "beam"),
    "random": (GREY, "x", "random"),
    "dagger_tight": (VERM, "s", "tight DAgger"),
    "bc_tight": (ORANGE, "D", "tight BC"),
    "ppo": (PURPLE, "v", "multi-epoch PPO"),
    "S4": (GREEN_D, "^", "S4"),
    "value_PE": (GREEN, "h", "value$_{\\mathrm{PE}}$"),
    "value": (GREEN, "v", "value"),
    "S0": (MUTED, "P", "S0"),
}
ZERO = dict(color=GREY, lw=0.7, ls="-", zorder=1)   # zero / reference line


def use():
    plt.rcParams.update(RC)


def panel(ax, letter, title=None, dx=0.0, dy=4.0):
    """Bold lowercase panel letter above the top-left corner of the axes (titles are not drawn)."""
    from matplotlib.transforms import offset_copy
    fig = ax.figure
    tr = offset_copy(ax.transAxes, fig=fig, x=dx, y=dy, units="points")
    ax.text(0.0, 1.0, letter, transform=tr, fontsize=FS_PANEL, fontweight="bold", ha="left", va="bottom")
    # No title is drawn inside the figure (journal rule: no titles within illustrations; author decision
    # 12-09). `title` stays in the signature as documentation of the panel; the caption carries it.


def ygrid(ax):
    """No background grid in any figure (one look across main text and Online Resource 1, 12-09).
    Kept as a no-op so the figure scripts need no other change."""
    ax.grid(False)


def save(fig, name, preview=True):
    """Write paper_MLJ/<name>.pdf and a 300-dpi preview paper_MLJ/figures/preview/<name>.png."""
    out = os.path.join(PAPER, name + ".pdf")
    fig.savefig(out)
    if preview:
        d = os.path.join(HERE, "preview")
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, name + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", out)
    return out
