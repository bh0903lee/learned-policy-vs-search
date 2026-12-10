"""Where the lead of tight DAgger at D4 over W-greedy at K=6 holds (MLJ main-text figure; replaces the scope table).

Difference tight DAgger at D4 minus W-greedy at K=6 (pp, twelve-band mean satisfaction) per condition, with its interval.
Filled marker: Bonferroni-adjusted interval; open marker: nominal 95% interval; grey: floor cell (W-greedy below 5%).
Inputs (result CSVs only; the same rows the macros of the former table read, see paper_MLJ/auto/auto_s4_keys.csv)
  results/mlj_s4_r_mlj_s4_bud_analysis_contrasts.csv     gap_wgreedy_minus_dagger_tight_D4 (sign flipped; adj. m=10)
  results/mlj_s5x_r_mlj_s5x_fresh_analysis_contrasts.csv fresh_D4_minus_wgreedy_K6 (paired-t)
  results/mlj_s5_r_mlj_s5_finalstate.csv                 wgreedy_K6_minus_dagger_tight_D4 (sign flipped; bootstrap)
  results/mlj_s6_r_mlj_s6_A_analysis_contrasts.csv       A_D4sigma_minus_K6sigma (paired-t)
  results/mlj_s6_r_mlj_s6_C_analysis_contrasts.csv       C_D4uniform_minus_K6uniform (paired-t)
  results/mlj_s5x_r_mlj_s5x_rob_analysis_decisions.csv   profile / horizon / constr (adj. m=6, 4, 3)
  results/mlj_s5_r_mlj_s5_famb_analysis_cells.csv        C1p = W-greedy - D4 per family cell (sign flipped; adj. m=14)
  results/mlj_s5_r_mlj_s5_realb_analysis_decisions.csv   transfer_bench_D4 vs wgreedy_K6 per network cell (adj. m=220)
Output: paper_MLJ/fig_scope.pdf (+ figures/preview/fig_scope.png)
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import figstyle as S

R = S.RES
COL = S.METHOD["dagger_tight"][0]
FAM = {"ws": "WS", "holme_kim": "Holme–Kim", "sbm": "SBM", "soft_rgg": "soft-RGG",
       "gaussian_part": "Gaussian partition", "relaxed_caveman": "relaxed caveman", "extended_ba": "extended BA"}
NET = {"dolphins": "dolphins", "as_19990829": "AS (1999)", "polbooks": "political books", "adjnoun": "word adjacency",
       "football": "football", "jazz": "jazz", "celegans_neural": "C. elegans neural", "copenhagen_calls": "Copenhagen calls",
       "netscience": "netscience", "celegans_metabolic": "C. elegans metabolic", "copenhagen_sms": "Copenhagen sms"}
START = {"own": "own-degree", "deg": "degree-only"}
PROFILE = {"base": "default", "sigma": "$\\varepsilon\\propto\\sigma$", "equal": "equal $\\varepsilon$",
           "perm1": "permuted 1", "perm2": "permuted 2", "perm3": "permuted 3"}


def csv(name):
    return pd.read_csv(os.path.join(R, name))


def row(df, col, val):
    r = df[df[col] == val]
    assert len(r) == 1, (val, len(r))
    return r.iloc[0]


def rows_a():
    """(header or None, label, mean, lo, hi, adjusted, floor)"""
    out = []
    p40 = csv("mlj_s7_r_mlj_s7_pooled40.csv")
    b = p40[(p40.set == "pooled40") & (p40.kind == "contrast") & (p40.id == "dagger_tight_D4_minus_wgreedy_K6")]
    assert len(b) == 1; b = b.iloc[0]          # 40 seeds (seeds 0-19 + held-out), Bonferroni m = 10 (paper_autofill/derive_pooled40.py)
    fs = csv("mlj_s5_r_mlj_s5_finalstate.csv"); fs = row(fs[fs.kind == "step"], "id", "wgreedy_K6_minus_dagger_tight_D4")
    sa = row(csv("mlj_s6_r_mlj_s6_A_analysis_contrasts.csv"), "id", "A_D4sigma_minus_K6sigma")
    sc = row(csv("mlj_s6_r_mlj_s6_C_analysis_contrasts.csv"), "id", "C_D4uniform_minus_K6uniform")
    out.append(("Benchmark cell", None))
    out.append(("benchmark, 40 seeds", (b["mean"], b["bonf_lo"], b["bonf_hi"], True, False)))
    out.append(("final-state outcome", (-fs["mean"], -fs["ci_hi"], -fs["ci_lo"], False, False)))
    out.append(("$\\varepsilon\\propto\\sigma$, retrained", (sa["mean"], sa["t_lo"], sa["t_hi"], False, False)))
    out.append(("uniform-only pool", (sc["mean"], sc["t_lo"], sc["t_hi"], False, False)))
    rob = csv("mlj_s5x_r_mlj_s5x_rob_analysis_decisions.csv")
    for view, head, lab in (("profile", "Tolerance profile", lambda c: PROFILE[c]),
                            ("horizon", "Episode length", lambda c: f"$T$ = {c}"),
                            ("constr", "Constructed targets", lambda c: f"$L$ = {c}")):
        out.append((head, None))
        for _, r in rob[rob.view == view].iterrows():
            out.append((lab(str(r["cell"])), (r["mean"], r["bonf_lo"], r["bonf_hi"], True, False)))
    return out


def rows_b():
    out = []
    cells = csv("mlj_s5_r_mlj_s5_famb_analysis_cells.csv")
    for st in ("own", "deg"):
        out.append((f"Families, {st}-start" if False else ("Families, own-degree" if st == "own" else "Families, degree-only"), None))
        for _, r in cells[cells.start == st].iterrows():
            out.append((FAM[r["family"]], (-r["C1p_mean"], -r["C1p_bonf_hi"], -r["C1p_bonf_lo"], True, bool(r["floor"]))))
    rb = csv("mlj_s5_r_mlj_s5_realb_analysis_decisions.csv")
    rb = rb[(rb.learner == "transfer_bench_D4") & (rb.reference == "wgreedy_K6")]
    nf = rb[rb.floor == 0]
    out.append(("Real networks", None))
    for _, r in nf.iterrows():
        out.append((f"{NET[r['network']]}, {r['start']}" + ("." if r['start'] == "deg" else ""),
                    (r["mean"], r["bonf_lo"], r["bonf_hi"], True, False)))
    return out, int((rb.floor == 1).sum()), len(rb)


def draw(ax, rows, xlim, xticks, xhead):
    y = 0
    ys, labels, heads = [], [], []
    for lab, v in rows:
        if v is None:
            y += 0.35 if y else 0
            heads.append((y, lab)); y += 1
            continue
        m, lo, hi, adj, floor = v
        c = S.GREY if floor else COL
        ax.plot([max(lo, xlim[0]), min(hi, xlim[1])], [y, y], color=c, lw=S.LW, zorder=3, solid_capstyle="butt")
        if lo < xlim[0]:
            ax.annotate("", xy=(xlim[0], y), xytext=(xlim[0] + 0.06 * (xlim[1] - xlim[0]), y),
                        arrowprops=dict(arrowstyle="-|>", lw=0.6, color=c, mutation_scale=5, shrinkA=0, shrinkB=0))
        ax.plot([m], [y], marker="o", ms=S.MS, color=c, mfc=c if adj else "white", mec=c, mew=0.8, zorder=4, lw=0)
        ys.append(y); labels.append(lab); y += 1
    ax.axvline(0, **S.ZERO)
    ax.set_yticks(ys); ax.set_yticklabels(labels)
    from matplotlib.transforms import blended_transform_factory
    trh = blended_transform_factory(ax.figure.transFigure, ax.transData)
    for yh, lab in heads:
        ax.text(xhead, yh, lab, transform=trh, ha="left", va="center", fontsize=S.FS,
                fontweight="bold", clip_on=False)
    ax.set_xlim(*xlim); ax.set_xticks(xticks)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Difference (pp)")
    return y


def main():
    S.use()
    ra = rows_a()
    rb, nfloor, ncell = rows_b()
    na = len(ra) + 0.35 * (sum(v is None for _, v in ra) - 1)
    nb = len(rb) + 0.35 * (sum(v is None for _, v in rb) - 1)
    n = max(na, nb)
    fig, (a, b) = plt.subplots(1, 2, figsize=(S.W_FULL, 0.15 * n + 0.75),
                               gridspec_kw=dict(left=0.255, right=0.985, top=0.955, bottom=0.135, wspace=1.25))
    draw(a, ra, (-17, 11), [-10, 0, 10], 0.01)
    draw(b, rb, (-105, 45), [-100, -50, 0, 40], b.get_position().x0 - 0.245)
    for ax in (a, b):
        ax.set_ylim(n - 0.6, -0.6)
    fig.text(0.005, 0.995, "a", fontsize=S.FS_PANEL, fontweight="bold", ha="left", va="top")
    fig.text(b.get_position().x0 - 0.255, 0.995, "b", fontsize=S.FS_PANEL, fontweight="bold", ha="left", va="top")
    h = [Line2D([], [], color=COL, marker="o", ms=S.MS, lw=S.LW, label="Bonferroni-adjusted interval"),
         Line2D([], [], color=COL, marker="o", mfc="white", ms=S.MS, lw=S.LW, label="nominal 95% interval"),
         Line2D([], [], color=S.GREY, marker="o", ms=S.MS, lw=S.LW, label="floor cell")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=S.FS_X)
    print(f"real-network floor cells: {nfloor} of {ncell}")
    for lab, v in ra + rb:
        if v:
            print(f"{lab:40s} {v[0]:+7.2f} [{v[1]:+7.2f}, {v[2]:+7.2f}] adj={v[3]} floor={v[4]}")
    S.save(fig, "fig_scope")


if __name__ == "__main__":
    main()
