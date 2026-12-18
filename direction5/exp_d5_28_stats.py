import sys
from pathlib import Path
import numpy as np, pandas as pd
try:
    from scipy import stats as st
except Exception:
    st = None
HERE = Path(__file__).parent; R = HERE/"results"
BANDS = ["u1.0","u0.8","u0.6","u0.5","u0.45","u0.4","u0.35","u0.3","u0.25","u0.2","u0.15","u0.1"]
RNG = np.random.default_rng(0)


def boot_ci(d, B=20000, alpha=0.05):
    d = np.asarray(d, float)
    if len(d) < 2: return (np.nan, np.nan)
    idx = RNG.integers(0, len(d), size=(B, len(d)))
    means = d[idx].mean(1)
    return (float(np.quantile(means, alpha/2)), float(np.quantile(means, 1-alpha/2)))


def paired(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); d = a - b; n = len(d)
    m = float(d.mean()); se = float(d.std(ddof=1)/np.sqrt(n)) if n > 1 else np.nan
    lo, hi = boot_ci(d)
    p = float(st.ttest_1samp(d, 0.0).pvalue) if (st is not None and n > 1) else np.nan
    sig = (not np.isnan(lo)) and (lo > 0 or hi < 0)
    return dict(n=n, mean=m, se=se, ci_lo=lo, ci_hi=hi, p=p, sig=sig)


def verdict(r):
    if np.isnan(r["ci_lo"]): return "n/a"
    if r["ci_lo"] > 0: return "significant (+)"
    if r["ci_hi"] < 0: return "significant (−)"
    return "CI includes 0"


def analyze_unified(rows):
    df = pd.read_csv(R/"exp_d5_13_uni_raw.csv")
    piv = df.pivot_table(index="seed", columns=["band","method"], values="sat_rate")
    print("\n" + "="*96); print("1) Unified benchmark: method x band mean±SE, paired differences"); print("="*96)
    for band in ["u0.6","u0.4","u0.3","u0.2"]:
        line = f"  [{band}] "
        for mth in ["random","greedy","beam","value_none","value_fiedler","bc"]:
            if (band,mth) in piv.columns:
                v = piv[(band,mth)].dropna(); line += f"{mth}={v.mean():.1f}±{v.std(ddof=1)/np.sqrt(len(v)):.1f}  "
        print(line)
    print("\n  ── paired differences (same seeds) ──")
    combos = [("value_none","random","value−random(niche)"), ("beam","greedy","beam−greedy"),
              ("greedy","random","greedy−random"), ("value_fiedler","value_none","valuePE−value")]
    for band in BANDS:
        for a,b,name in combos:
            if (band,a) not in piv.columns or (band,b) not in piv.columns: continue
            sub = piv[[(band,a),(band,b)]].dropna()
            if len(sub) < 2: continue
            r = paired(sub[(band,a)].values, sub[(band,b)].values); v = verdict(r)
            rows.append(dict(source="d5_13", band=band, comparison=name, **r, verdict=v))
            if band in ("u0.6","u0.4","u0.3") or name.startswith("valuePE"):
                if band in ("u0.6","u0.4","u0.3"):
                    print(f"  [{band}] {name:22s} n={r['n']:2d} Δ={r['mean']:+6.1f} SE={r['se']:4.1f} "
                          f"95%CI[{r['ci_lo']:+6.1f},{r['ci_hi']:+6.1f}] p={r['p']:.3f}  {v}")


def analyze_niche(rows):
    df = pd.read_csv(R/"exp_d5_19_p0plus_raw.csv")
    print("\n" + "="*96); print("2) Regime grid (4 seeds): value_fiedler−random"); print("="*96)
    for regime, key_bands in [("N800_k6", ["u0.6","u0.4","u0.3"]), ("N200_mix3feas", ["u0.4","u0.3"]),
                               ("N100_k6", ["u0.4","u0.3"]), ("N200_k6", ["u0.4","u0.3"])]:
        sub = df[df.regime == regime]
        piv = sub.pivot_table(index="seed", columns=["band","method"], values="sat_rate")
        for band in key_bands:
            if (band,"value_fiedler") not in piv.columns or (band,"random") not in piv.columns: continue
            s = piv[[(band,"value_fiedler"),(band,"random")]].dropna()
            if len(s) < 2: continue
            r = paired(s[(band,"value_fiedler")].values, s[(band,"random")].values); v = verdict(r)
            rows.append(dict(source="d5_19", band=f"{regime}:{band}", comparison="value−random(niche)", **r, verdict=v))
            print(f"  {regime:14s} [{band}] Δ(value−random)={r['mean']:+6.1f} SE={r['se']:4.1f} "
                  f"95%CI[{r['ci_lo']:+6.1f},{r['ci_hi']:+6.1f}] p={r['p']:.3f}  {v}")


def analyze_divergent(rows):
    df = pd.read_csv(R/"exp_d5_24_div_raw.csv")
    print("\n" + "="*96); print("3) GFlowNet and MPC (4 seeds): paired differences to random and greedy"); print("="*96)
    for band in sorted(df.band.unique(), key=lambda b: -float(b[1:])):
        sub = df[df.band == band].sort_values("seed")
        for a,b,name in [("gflownet","random","gflownet−random"), ("mpc","random","mpc−random"),
                         ("greedy","gflownet","greedy−gflownet"), ("greedy","mpc","greedy−mpc")]:
            r = paired(sub[a].values, sub[b].values); v = verdict(r)
            rows.append(dict(source="d5_24", band=band, comparison=name, **r, verdict=v))
        g = paired(sub["gflownet"].values, sub["random"].values); m = paired(sub["mpc"].values, sub["random"].values)
        print(f"  [{band}] gflownet−random Δ={g['mean']:+5.1f} CI[{g['ci_lo']:+.1f},{g['ci_hi']:+.1f}] {verdict(g)}"
              f"   |  mpc−random Δ={m['mean']:+5.1f} CI[{m['ci_lo']:+.1f},{m['ci_hi']:+.1f}] {verdict(m)}")


def main():
    if st is None: print("WARNING: scipy not found; p-values omitted")
    rows = []
    analyze_unified(rows); analyze_niche(rows); analyze_divergent(rows)
    df = pd.DataFrame(rows)
    df.to_csv(R/"exp_d5_28_stats.csv", index=False)
    print(f"\nwrote results/exp_d5_28_stats.csv ({len(df)} comparisons)")


if __name__ == "__main__":
    main()
