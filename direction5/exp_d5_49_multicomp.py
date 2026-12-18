import glob, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

R = Path(__file__).parent / "results"
BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]


def _niche_matrix(learner="value_fiedler", ref="random"):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "exp_d5_13_uni_seed*.csv"))], ignore_index=True)
    piv = d.pivot_table(index=["seed", "band"], columns="method", values="sat_rate")
    seeds = sorted(d["seed"].unique())
    M = np.full((len(seeds), len(BANDS)), np.nan)
    for i, s in enumerate(seeds):
        for j, b in enumerate(BANDS):
            try:
                M[i, j] = piv.loc[(s, b), learner] - piv.loc[(s, b), ref]
            except KeyError:
                pass
    return M, seeds


def max_stat_permutation(M):
    n, nb = M.shape
    band_means = np.nanmean(M, axis=0)
    obs_max = np.nanmax(band_means)
    obs_band = int(np.nanargmax(band_means))
    null_max = []
    for signs in itertools.product([1, -1], repeat=n):
        s = np.array(signs)[:, None]
        null_max.append(np.nanmax(np.nanmean(M * s, axis=0)))
    null_max = np.array(null_max)
    p = float(np.mean(null_max >= obs_max))
    return obs_max, obs_band, p, band_means


def per_band_tests(M):
    n, nb = M.shape
    rows = []
    for j, b in enumerate(BANDS):
        x = M[:, j]; x = x[~np.isnan(x)]
        if len(x) < 2:
            rows.append(dict(band=b, mean=np.nan, p=np.nan, d=np.nan)); continue
        t, p = stats.ttest_1samp(x, 0.0)
        d = x.mean() / (x.std(ddof=1) + 1e-12)
        rows.append(dict(band=b, n=len(x), mean=round(x.mean(), 1), se=round(x.std(ddof=1)/np.sqrt(len(x)), 1),
                         p=round(float(p), 4), cohens_d=round(float(d), 2)))
    df = pd.DataFrame(rows)
    ps = df["p"].values
    m = np.sum(~np.isnan(ps))
    order = np.argsort([p if not np.isnan(p) else 2 for p in ps])
    holm = np.full(len(ps), np.nan); running = 0.0
    for rank, idx in enumerate(order):
        if np.isnan(ps[idx]): continue
        adj = min(1.0, (m - rank) * ps[idx]); running = max(running, adj); holm[idx] = round(running, 4)
    df["holm_p"] = holm
    bh = np.full(len(ps), np.nan)
    valid = [(i, ps[i]) for i in range(len(ps)) if not np.isnan(ps[i])]
    valid.sort(key=lambda x: x[1])
    prev = 1.0
    for rank in range(len(valid) - 1, -1, -1):
        i, p = valid[rank]
        adj = min(prev, p * m / (rank + 1)); prev = adj; bh[i] = round(adj, 4)
    df["bh_fdr"] = bh
    return df


def largeN_holm():
    f = R / "exp_d5_19_largeN_raw.csv"
    if not f.exists(): return None
    d = pd.read_csv(f)
    rows = []
    for reg in sorted(d["regime"].unique()):
        for b in ["u0.4", "u0.3"]:
            s = d[(d.regime == reg) & (d.band == b)].pivot_table(index="seed", columns="method", values="sat_rate")
            if "value_fiedler" not in s or "random" not in s: continue
            dv = (s["value_fiedler"] - s["random"]).dropna()
            if len(dv) < 2: continue
            t, p = stats.ttest_1samp(dv, 0.0)
            rows.append(dict(cell=f"{reg}/{b}", n=len(dv), niche=round(dv.mean(), 1),
                             p=round(float(p), 4), d=round(float(dv.mean()/(dv.std(ddof=1)+1e-12)), 2)))
    df = pd.DataFrame(rows)
    ps = df["p"].values; m = len(ps)
    order = np.argsort(ps); holm = np.full(m, np.nan); running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * ps[idx]); running = max(running, adj); holm[idx] = round(running, 4)
    df["holm_p"] = holm
    return df


def main():
    print("=" * 70)
    print("Multiple comparisons (max-stat permutation, Holm, BH-FDR)")
    print("=" * 70)
    allrows = []
    for learner, label in (("value_none", "value(=none)"), ("value_fiedler", "value_PE(=fiedler)")):
        M, seeds = _niche_matrix(learner=learner)
        obs, bi, p_perm, means = max_stat_permutation(M)
        print(f"\n[{label}] − random, {len(seeds)} seeds × {len(BANDS)} bands")
        print(f"  peak {means[bi]:+.1f}pp @ {BANDS[bi]} | max-stat permutation p = {p_perm:.4f}")
        df = per_band_tests(M)
        df.insert(0, "learner", label)
        df["perm_p_maxstat"] = round(p_perm, 4)
        surv_h = df[df["holm_p"] < 0.05]["band"].tolist()
        surv_b = df[df["bh_fdr"] < 0.05]["band"].tolist()
        print(f"  Holm<0.05: {surv_h or 'none'} | BH-FDR<0.05: {surv_b or 'none'}")
        allrows.append(df)
    Mn, seeds = _niche_matrix("value_none"); Mf, _ = _niche_matrix("value_fiedler")
    J = np.hstack([Mn, Mf])
    obs = np.nanmean(J, axis=0).max()
    null = [np.nanmax(np.nanmean(J * np.array(sg)[:, None], axis=0))
            for sg in itertools.product([1, -1], repeat=len(seeds))]
    p_joint = float(np.mean(np.array(null) >= obs))
    print(f"\nJoint max-stat (bands and variants): observed max={obs:+.1f}, p={p_joint:.4f}")
    df = pd.concat(allrows, ignore_index=True)
    df["perm_p_joint_band_and_variant"] = round(p_joint, 4)
    print("\nPer band:")
    print(df.to_string(index=False))
    df.to_csv(R / "exp_d5_49_multicomp_uni.csv", index=False)
    ln = largeN_holm()
    if ln is not None:
        print("\nLarge-N grid, Holm-adjusted:")
        print(ln.to_string(index=False))
        print(f"   Holm<0.05 cells: {ln[ln.holm_p < 0.05]['cell'].tolist() or 'none'}")
        ln.to_csv(R / "exp_d5_49_multicomp_largeN.csv", index=False)


if __name__ == "__main__":
    main()
