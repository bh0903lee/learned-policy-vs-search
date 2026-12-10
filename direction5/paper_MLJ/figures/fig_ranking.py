"""How well the trained scorers order candidates (MLJ main-text figure; replaces the collisions table in the main text).

a Held-out pairwise accuracy (%) on truly distinct candidate pairs; b top-1 agreement (%) across states; shared state
bank, 20 seeds per scorer, seed-level bootstrap 95% CIs. Reference lines: a random order (50%) and the expected top-1 agreement of a uniformly random choice among the
state's candidates (several candidates can share the smallest W; results/mlj_s2_r_mlj_s2_b4_top1_chance.csv).
Inputs (result CSVs only; the rows the macros read, see paper_MLJ/auto/auto_s4_keys.csv)
  results/mlj_s2_r_mlj_s2_b4_analysis_contrasts.csv   ids B4_<scorer>_{pair_acc,top1}: estimate, boot95_low/high (percent)
  results/mlj_s5_r_mlj_s5_diag_analysis_ranking.csv    tight DAgger 1x / D4 / D16, source=all, metric pair_acc/top1 (fraction)
Output: paper_MLJ/fig_ranking.pdf (+ figures/preview/fig_ranking.png)
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

import figstyle as S

B4 = os.path.join(S.RES, "mlj_s2_r_mlj_s2_b4_analysis_contrasts.csv")
DIAG = os.path.join(S.RES, "mlj_s5_r_mlj_s5_diag_analysis_ranking.csv")
CHANCE = os.path.join(S.RES, "mlj_s2_r_mlj_s2_b4_top1_chance.csv")   # paper_autofill/derive_top1_chance.py
G = S.METHOD
# (group, label, source, key, colour, marker, filled)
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
    ys, y = [], 0.0
    heads = []
    for grp, *_ in rows:
        if grp:
            y += 0.5 if ys else 0.0
            heads.append((y, grp)); y += 1
        ys.append(y); y += 1
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.W_FULL, 0.15 * y + 0.7), sharey=True,
                               gridspec_kw=dict(left=0.215, right=0.985, top=0.94, bottom=0.13, wspace=0.08))
    for ax, met, chance, xlim in ((a, "pair_acc", 50.0, (45, 90)), (b, "top1", ch, (0, 60))):
        ax.axvline(chance, **S.ZERO)
        for yy, (grp, lab, col, mk, fill, v) in zip(ys, rows):
            m, lo, hi = v[met]
            ax.errorbar([m], [yy], xerr=[[m - lo], [hi - m]], fmt=mk, ms=S.MS, color=col, mfc=col if fill else "white",
                        mec=col, mew=0.9, elinewidth=S.LW_THIN, capsize=1.5, zorder=3)
            print(f"{met:8s} {lab:22s} {m:6.1f} [{lo:6.1f}, {hi:6.1f}]")
        ax.set_xlim(*xlim)
        ax.tick_params(axis="y", length=0)
    a.set_xlabel("Pairwise accuracy (%)"); b.set_xlabel("Top-1 agreement (%)")
    a.set_yticks(ys); a.set_yticklabels([r[1] for r in rows]); a.set_ylim(y - 0.5, -0.7)
    from matplotlib.transforms import blended_transform_factory
    trh = blended_transform_factory(fig.transFigure, a.transData)
    for yh, lab in heads:
        a.text(0.01, yh, lab, transform=trh, ha="left", va="center", fontsize=S.FS, fontweight="bold")
    a.text(50.8, 0.0, "random order", fontsize=S.FS_X, color=S.MUTED, ha="left", va="center")
    b.text(ch + 1.0, 0.0, "random choice", fontsize=S.FS_X, color=S.MUTED, ha="left", va="center")
    a.set_xticks([50, 60, 70, 80, 90]); b.set_xticks([0, 20, 40, 60])
    S.panel(a, "a"); S.panel(b, "b")
    S.save(fig, "fig_ranking")


if __name__ == "__main__":
    main()
