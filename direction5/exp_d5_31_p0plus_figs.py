"""
exp_d5_31_p0plus_figs.py — P0+ figure 재생성 (★오차막대 포함) + niche 곡선.

사용자 지적: (1) N800 band곡선은 단봉이라 하기 어렵다(사실상 평평·0 근처) → 오차막대를 넣으면 명확. (2) 그림에 오차막대.
paired delta(value_fiedler−random)의 시드간 SE를 raw(exp_d5_19_p0plus_raw.csv)에서 계산해 errorbar로 표시.
산출: fig_p0plus_niche_vs_N.png(value−random vs N, u0.4), fig_p0plus_band_curves.png(value−random vs band, N별).
Usage: python exp_d5_31_p0plus_figs.py
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"pdf.fonttype":42, "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11})
HERE = Path(__file__).parent; R = HERE/"results"
BANDS = ["u1.0","u0.8","u0.6","u0.5","u0.45","u0.4","u0.35","u0.3","u0.25","u0.2","u0.15","u0.1"]
BX = [1.0,0.8,0.6,0.5,0.45,0.4,0.35,0.3,0.25,0.2,0.15,0.1]


def paired_delta(df, regime, band):
    """per-seed value_fiedler − random at (regime,band) → (mean, se, n)."""
    sub = df[(df.regime == regime) & (df.band == band)]
    piv = sub.pivot_table(index="seed", columns="method", values="sat_rate")
    if "value_fiedler" not in piv or "random" not in piv: return (np.nan, np.nan, 0)
    d = (piv["value_fiedler"] - piv["random"]).dropna().values
    n = len(d)
    return (float(d.mean()) if n else np.nan, float(d.std(ddof=1)/np.sqrt(n)) if n > 1 else np.nan, n)


def main():
    df = pd.read_csv(R/"exp_d5_19_p0plus_raw.csv")
    Nk6 = [("N100_k6",100),("N200_k6",200),("N400_k6",400),("N800_k6",800)]

    # ── Fig A: niche (value−random) vs N at u0.4, with SE bars ──
    fig, ax = plt.subplots(figsize=(6.4,4.6))
    xs, ys, es = [], [], []
    for reg,N in Nk6:
        m,se,n = paired_delta(df, reg, "u0.4"); xs.append(N); ys.append(m); es.append(se if not np.isnan(se) else 0)
    ax.errorbar(xs, ys, yerr=es, marker="o", ms=8, lw=2, capsize=5, color="#1f77b4", label="value − random @u0.4")
    ax.axhline(0, color="k", lw=1, ls="--", alpha=0.6)
    ax.fill_between([80,900], -0.01, 0.01, alpha=0)                # keep xlim
    for x,y,e in zip(xs,ys,es):
        ax.annotate(f"{y:+.1f}±{e:.1f}", (x,y), textcoords="offset points", xytext=(0,10), ha="center", fontsize=10)
    ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("N (nodes, <k>=6)"); ax.set_ylabel("value - random  (pp, mean +/- SE)")
    (lambda *a,**k: None)("Learning niche shrinks with N and vanishes at N=800\n(N=800: not distinguishable from 0; error bars = seed SE)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); pA = R/"fig_p0plus_niche_vs_N.png"; fig.savefig(pA, dpi=300); plt.close(fig)

    # ── Fig B: value−random vs band, one line per N, with SE bars ──
    fig, ax = plt.subplots(figsize=(7.6,5.0))
    colors = {"N100_k6":"#d62728","N200_k6":"#ff7f0e","N400_k6":"#2ca02c","N800_k6":"#1f77b4"}
    for reg,N in Nk6:
        ys, es = [], []
        for b in BANDS:
            m,se,_ = paired_delta(df, reg, b); ys.append(m); es.append(se if not np.isnan(se) else 0)
        ax.errorbar(BX, ys, yerr=es, marker="o", ms=5, lw=1.8, capsize=3, color=colors[reg],
                    label=f"N={N}"+("  (flat, not unimodal)" if reg=="N800_k6" else ""))
    ax.axhline(0, color="k", lw=1, ls="--", alpha=0.6)
    ax.invert_xaxis()                                              # loose(left) -> tight(right)
    ax.set_xlabel("tolerance band u  (loose <-- --> tight)"); ax.set_ylabel("value - random  (pp, mean +/- SE)")
    (lambda *a,**k: None)("Niche is unimodal in tightness for small-mid N, but FLAT (~0) at N=800\n"
                 "(error bars = seed SE; at N=800 every band's CI includes 0 -> not unimodal)")
    ax.legend(ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout(); pB = R/"fig_p0plus_band_curves.png"; fig.savefig(pB, dpi=300); plt.close(fig)
    print("wrote", pA); print("wrote", pB)
    # also print the N800 flatness evidence
    print("\nN800_k6 value−random by band (mean±SE):")
    for b in ["u0.6","u0.4","u0.3","u0.2"]:
        m,se,n = paired_delta(df,"N800_k6",b); print(f"  {b}: {m:+.1f} ± {se:.1f} (n={n})")


if __name__ == "__main__":
    main()
