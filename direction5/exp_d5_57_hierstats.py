#!/usr/bin/env python
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT_CSV = os.path.join(RES, "exp_d5_57_hierstats.csv")


N_BOOT = 20_000
RNG_SEED = 57
ALPHA = 0.05


def paired_stats(diffs, rng):
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = d.mean()
    sd = d.std(ddof=1) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    if n > 1 and sd > 0:
        t_p = float(sps.ttest_1samp(d, 0.0).pvalue)
    elif n > 1 and sd == 0:
        t_p = 0.0 if mean != 0 else 1.0
    else:
        t_p = np.nan
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    obs = abs(mean)
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    flip_means = np.abs((signs * d).mean(axis=1))
    signflip_p = float((flip_means >= obs - 1e-12).mean())
    return mean, se, t_p, ci_lo, ci_hi, signflip_p, n


def has_target_level(df, candidate_cols=("target", "target_id", "tid")):
    return any(c in df.columns for c in candidate_cols)


def twoway_cluster_boot(df, value_col, target_col, seed_col, n_boot, rng):
    targets = df[target_col].unique()
    seeds = df[seed_col].unique()
    piv = df.pivot_table(index=target_col, columns=seed_col, values=value_col)
    arr = piv.reindex(index=targets, columns=seeds).to_numpy()
    means = np.empty(n_boot)
    for b in range(n_boot):
        ti = rng.integers(0, len(targets), size=len(targets))
        si = rng.integers(0, len(seeds), size=len(seeds))
        means[b] = np.nanmean(arr[np.ix_(ti, si)])
    return np.percentile(means, [2.5, 97.5])


def load():
    uni = pd.read_csv(os.path.join(RES, "exp_d5_13_uni_raw.csv"))
    lofo = pd.read_csv(os.path.join(RES, "exp_d5_40_r6_10s_raw.csv"))
    tol = pd.read_csv(os.path.join(RES, "exp_d5_38_t34_10s_raw.csv"))
    par = pd.read_csv(os.path.join(RES, "exp_d5_42_r4_10s.csv"))
    p0p = pd.read_csv(os.path.join(RES, "exp_d5_19_p0plus_raw.csv"))
    return uni, lofo, tol, par, p0p


def diffs_long(df, band, m_a, m_b, seed_col="seed", band_col="band",
               method_col="method", val_col="sat_rate", common_seeds=None):
    sub = df[df[band_col] == band]
    a = sub[sub[method_col] == m_a].set_index(seed_col)[val_col]
    b = sub[sub[method_col] == m_b].set_index(seed_col)[val_col]
    seeds = sorted(set(a.index) & set(b.index))
    if common_seeds is not None:
        seeds = sorted(set(seeds) & set(common_seeds))
    return (a.loc[seeds] - b.loc[seeds]).to_numpy(), seeds


def diffs_wide(df, band_col_name, m_a, m_b, filt):
    sub = df
    for k, v in filt.items():
        sub = sub[sub[k] == v]
    a = sub[sub["method"] == m_a].set_index("seed")[band_col_name]
    b = sub[sub["method"] == m_b].set_index("seed")[band_col_name]
    seeds = sorted(set(a.index) & set(b.index))
    return (a.loc[seeds] - b.loc[seeds]).to_numpy(), seeds


def build_rows():
    uni, lofo, tol, par, p0p = load()
    rng = np.random.default_rng(RNG_SEED)

    rows_spec = [
        ("unibench", "u0.6", "value−random", "d5_13",
         lambda: diffs_long(uni, "u0.6", "value_none", "random"),
         ("+11.7", "4.5", "[+3.8,+20.3]", "0.028")),
        ("unibench", "u0.4", "value−random", "d5_13",
         lambda: diffs_long(uni, "u0.4", "value_none", "random"),
         ("+11.5", "4.3", "[+4.0,+20.0]", "0.027")),
        ("unibench", "u0.3", "value−random", "d5_13",
         lambda: diffs_long(uni, "u0.3", "value_none", "random"),
         ("+10.0", "3.1", "[+4.7,+16.0]", "0.010")),
        ("unibench", "u0.4", "greedy−random", "d5_13",
         lambda: diffs_long(uni, "u0.4", "greedy", "random"),
         ("+46.5", "4.5", "[+38.2,+55.0]", "<0.001")),
        ("unibench", "u0.4", "valuePE−value", "d5_13",
         lambda: diffs_long(uni, "u0.4", "value_fiedler", "value_none"),
         ("+0.8", "4.6", "[-7.9,+8.8]", "0.860")),
        ("unibench", "u0.4", "beam−greedy (6 common seeds)", "d5_13",
         lambda: diffs_long(uni, "u0.4", "beam", "greedy",
                            common_seeds=set(uni.loc[uni.method == "beam", "seed"])),
         ("+10.8", "3.0", "[+5.0,+15.8]", "0.015")),
        ("regime", "u0.4", "value−random @N800 k6", "d5_19",
         lambda: diffs_long(p0p[p0p.regime == "N800_k6"], "u0.4",
                            "value_fiedler", "random"),
         ("-1.0", "2.9", "[-6.6,+4.6]", "0.735")),
        ("regime", "u0.4", "value−random @mixed(N200_mix3feas)", "d5_19",
         lambda: diffs_long(p0p[p0p.regime == "N200_mix3feas"], "u0.4",
                            "value_fiedler", "random"),
         ("-2.1", "4.0", "[-8.3,+4.2]", "0.638")),
    ]
    lofo_paper = {
        ("greedy−random", "u0.6"): ("+41.7", "3.7", "n/r", "<0.001"),
        ("greedy−random", "u0.4"): ("+38.7", "n/r", "n/r", "<0.001"),
        ("greedy−random", "u0.3"): ("+29.2", "n/r", "n/r", "<0.001"),
        ("greedy−random", "u0.2"): ("+19.2", "2.7", "n/r", "<0.001"),
        ("value−random", "u0.6"): ("-9.2", "2.6", "n/r", "0.007"),
        ("value−random", "u0.4"): ("-2.1", "n/r", "n/r", "n/r"),
        ("value−random", "u0.3"): ("-0.4", "n/r", "n/r", "n/r"),
        ("value−random", "u0.2"): ("-0.4", "n/r", "n/r", "n/r"),
    }
    for comp, m_a in (("greedy−random", "greedy"), ("value−random", "value_fiedler")):
        for band in ("u0.6", "u0.4", "u0.3", "u0.2"):
            rows_spec.append(
                ("lofo_sbm", band, comp, "d5_40",
                 (lambda b=band, m=m_a: diffs_wide(lofo, b, m, "random",
                                                   {"holdout": "sbm"})),
                 lofo_paper[(comp, band)]))
    tol_paper = {
        ("std", "u0.4"): ("+0.8", "5.3", "n/r", "0.88"),
        ("std", "u0.25"): ("+5.0", "4.3", "n/r", "n/r"),
        ("spec_tight", "u0.4"): ("+14.2", "5.1", "n/r", "0.02"),
        ("spec_tight", "u0.6"): ("+16.7", "8.3", "n/r", "n/r"),
        ("clus_tight", "u0.4"): ("+5.8", "3.1", "n/r", "0.09"),
        ("clus_tight", "u0.25"): ("+9.2", "3.6", "n/r", "n/r"),
        ("q_tight", "u0.4"): ("-0.8", "6.0", "n/r", "0.89"),
        ("q_tight", "u0.25"): ("+5.8", "3.5", "n/r", "n/r"),
        ("r_tight", "u0.4"): ("+0.8", "7.3", "n/r", "0.91"),
        ("r_tight", "u0.25"): ("+6.7", "5.2", "n/r", "n/r"),
    }
    for (prof, band), paper in tol_paper.items():
        rows_spec.append(
            ("tol_profile", band, f"value−random @{prof}", "d5_38",
             (lambda b=band, p=prof: diffs_wide(tol, b, "value_fiedler",
                                                "random", {"profile": p})),
             paper))
    def par_diff(m_a, k_a, m_b, k_b):
        a = par[(par.method == m_a) & (par.knob == k_a)].set_index("seed")["sat"]
        b = par[(par.method == m_b) & (par.knob == k_b)].set_index("seed")["sat"]
        seeds = sorted(set(a.index) & set(b.index))
        return (a.loc[seeds] - b.loc[seeds]).to_numpy(), seeds

    rows_spec.append(("pareto", "u0.4", "value(K=8)−random", "d5_42",
                      lambda: par_diff("value_fiedler", 8, "random", 0),
                      ("+0.0", "5.4", "n/r", "0.997")))
    rows_spec.append(("pareto", "u0.4", "value−greedy @K=8", "d5_42",
                      lambda: par_diff("value_fiedler", 8, "greedy", 8),
                      ("-46.6", "4.5", "n/r", "<1e-4")))

    out = []
    for group, band, comp, src, fn, paper in rows_spec:
        d, seeds = fn()
        mean, se, t_p, lo, hi, sf_p, n = paired_stats(d, rng)
        p_delta, p_se, p_ci, p_p = paper
        new_sig = (t_p < ALPHA) if np.isfinite(t_p) else None
        paper_sig = None
        if p_p != "n/r":
            paper_sig = True if p_p.startswith("<") else (float(p_p) < ALPHA)
        paper_delta_f = float(p_delta.replace("+", ""))
        sign_new = np.sign(round(mean, 1))
        sign_old = np.sign(paper_delta_f)
        out.append(dict(
            group=group, source=src, band=band, comparison=comp,
            n_seeds=n, unit="seed-aggregated (targets nested in seed)",
            delta=round(mean, 2), se=round(se, 2) if np.isfinite(se) else "",
            t_p=round(t_p, 4) if np.isfinite(t_p) else "",
            boot_ci_lo=round(lo, 2), boot_ci_hi=round(hi, 2),
            signflip_exact_p=round(sf_p, 4),
            twoway_cluster="n/a (per-target rows absent; targets nested per seed)",
            paper_delta=p_delta, paper_se=p_se, paper_ci=p_ci, paper_p=p_p,
            sign_changed=bool(sign_new != sign_old) if paper_delta_f != 0 else False,
            sig_changed=("unknown(paper p n/r)" if paper_sig is None
                         else bool(new_sig != paper_sig)),
        ))
    return pd.DataFrame(out)


def main():
    df = build_rows()
    df.to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV} ({len(df)} rows)")
    flips = df[(df.sign_changed) | (df.sig_changed == True)]
    print(f"sign/sig flips vs paper: {len(flips)}")
    if len(flips):
        print(flips[["group", "band", "comparison", "delta", "t_p",
                     "paper_delta", "paper_p"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
