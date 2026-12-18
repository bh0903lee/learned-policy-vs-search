"""survey_analyze.py -- step 2: spread statistics of the five metrics across real networks and the position of the
benchmark's default tolerances relative to them. Purely descriptive; reads networks.csv, writes summary_tables.csv
and prints markdown tables (tables.md).

Run:  python -I survey_analyze.py
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D5 = HERE.parents[1]
KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
SYM = dict(zip(KEYS, ["C", "l", "Q", "lambda2", "r"]))
EPS = dict(zip(KEYS, [0.05, 0.30, 0.05, 0.03, 0.05]))
US = [1.0, 0.4, 0.1]

df = pd.read_csv(HERE / "networks.csv")
bundle = json.load(open(D5 / "results" / "mlj_s1_r_mlj_s1_calibration_seedall_bundle.json"))
SIGMA = dict(zip(KEYS, bundle["sigma"]))

subsets = {"a_all": df}
for dom, g in df.groupby("domain"):
    if len(g) >= 10:
        subsets[f"b_{dom}"] = g
c1 = df[(df.N >= 100) & (df.N <= 1000)]
subsets["c1_N100-1000"] = c1
subsets["c2_N100-1000_k4-10"] = c1[(c1.avg_degree >= 4) & (c1.avg_degree <= 10)]
subsets["d_one_per_dataset"] = df.sort_values("name").groupby("dataset").head(1)
subsets["e_paper17"] = df[df.in_paper == 1]

rows = []


def add(table, subset, metric, stat, value):
    rows.append(dict(table=table, subset=subset, metric=metric, stat=stat, value=value))


def spread(x):
    x = np.asarray(x, float)
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return dict(n=len(x), mean=x.mean(), median=q[2], sd=x.std(ddof=1), iqr=q[3] - q[1],
                mad=np.median(np.abs(x - q[2])), p5=q[0], p95=q[4], range_5_95=q[4] - q[0])


out = []
P = out.append
P(f"networks: {len(df)}; datasets: {df.dataset.nunique()}; sources: {df.source.value_counts().to_dict()}")
P(f"domains: {df.domain.value_counts().to_dict()}")
P(f"N: median {df.N.median():.0f}, IQR {df.N.quantile(.25):.0f}-{df.N.quantile(.75):.0f}, range {df.N.min()}-{df.N.max()};"
  f" <k>: median {df.avg_degree.median():.2f}, IQR {df.avg_degree.quantile(.25):.2f}-{df.avg_degree.quantile(.75):.2f},"
  f" range {df.avg_degree.min():.2f}-{df.avg_degree.max():.2f}")
P(f"sigma (bundle, ddof={bundle.get('ddof')}, n={bundle.get('n')}): " + ", ".join(f"{SIGMA[k]:.4f}" for k in KEYS))
P("eps/sigma: " + ", ".join(f"{EPS[k]/SIGMA[k]:.2f}" for k in KEYS))
for k in KEYS:
    add("benchmark_calibration", "WS_calibration_targets", SYM[k], "sigma", SIGMA[k])
    add("benchmark_calibration", "WS_calibration_targets", SYM[k], "eps", EPS[k])
    for u in US:
        add("benchmark_calibration", "WS_calibration_targets", SYM[k], f"u{u}_eps_over_sd", u * EPS[k] / SIGMA[k])

P("\n### T1 spread statistics\n")
P("| subset | n | metric | median | SD | IQR | MAD | p5 | p95 | 5-95 range |")
P("|---|---|---|---|---|---|---|---|---|---|")
S = {}
for name, g in subsets.items():
    for k in KEYS:
        s = spread(g[k]); S[name, k] = s
        for st, v in s.items():
            add("spread", name, SYM[k], st, v)
        P(f"| {name} | {s['n']} | {SYM[k]} | {s['median']:.3f} | {s['sd']:.3f} | {s['iqr']:.3f} | {s['mad']:.3f} | "
          f"{s['p5']:.3f} | {s['p95']:.3f} | {s['range_5_95']:.3f} |")

for u in US:
    for den in ("sd", "iqr", "mad", "range_5_95"):
        for name in subsets:
            for k in KEYS:
                add("eps_ratio", name, SYM[k], f"u{u}_eps_over_{den}", u * EPS[k] / S[name, k][den])
for den, lab in (("sd", "SD"), ("iqr", "IQR")):
    for u in US:
        P(f"\n### T2 u*eps / {lab}, u = {u}\n")
        P("| subset | n | C | l | Q | lambda2 | r | max/min |")
        P("|---|---|---|---|---|---|---|---|")
        for name in subsets:
            v = [u * EPS[k] / S[name, k][den] for k in KEYS]
            P(f"| {name} | {S[name, KEYS[0]]['n']} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {max(v)/min(v):.1f} |")
        if den == "sd":
            v = [u * EPS[k] / SIGMA[k] for k in KEYS]
            P(f"| benchmark WS calibration sigma | {bundle.get('n')} | " + " | ".join(f"{x:.3f}" for x in v)
              + f" | {max(v)/min(v):.1f} |")

P("\n### T2b eps / MAD and eps / (5-95 range), u = 1\n")
P("| subset | denominator | C | l | Q | lambda2 | r |")
P("|---|---|---|---|---|---|---|")
for name in ("a_all", "c1_N100-1000", "c2_N100-1000_k4-10"):
    for den in ("mad", "range_5_95"):
        P(f"| {name} | {den} | " + " | ".join(f"{EPS[k]/S[name, k][den]:.3f}" for k in KEYS) + " |")

P("\n### T3 dependence on N and <k> (all networks, and c1)\n")
P("| subset | metric | Spearman vs log N | Spearman vs <k> | R2 (y ~ logN + log<k>) | R2 (log y ~ logN + log<k>) | "
  "residual SD (linear fit) | eps / residual SD |")
P("|---|---|---|---|---|---|---|---|")


def ols_r2(y, X):
    X1 = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    res = y - X1 @ b
    return 1 - res.var() / y.var(), res.std(ddof=X1.shape[1]), b


for name in ("a_all", "c1_N100-1000", "c2_N100-1000_k4-10"):
    g = subsets[name]
    lN, lk = np.log(g.N.values), np.log(g.avg_degree.values)
    for k in KEYS:
        y = g[k].values
        rN = stats.spearmanr(y, lN); rk = stats.spearmanr(y, g.avg_degree.values)
        r2, rsd, b = ols_r2(y, np.column_stack([lN, lk]))
        if (y > 0).all():
            r2l = ols_r2(np.log(y), np.column_stack([lN, lk]))[0]
        else:
            r2l = float("nan")
        for st, v in (("spearman_logN", rN[0]), ("spearman_logN_p", rN[1]), ("spearman_k", rk[0]),
                      ("spearman_k_p", rk[1]), ("R2_lin", r2), ("R2_loglog", r2l), ("resid_sd", rsd),
                      ("coef_logN", b[1]), ("coef_logk", b[2]), ("eps_over_resid_sd", EPS[k] / rsd)):
            add("size_density_dependence", name, SYM[k], st, v)
        P(f"| {name} | {SYM[k]} | {rN[0]:+.2f} (p={rN[1]:.1e}) | {rk[0]:+.2f} (p={rk[1]:.1e}) | {r2:.2f} | {r2l:.2f} | "
          f"{rsd:.3f} | {EPS[k]/rsd:.2f} |")

P("\n### T4 l and lambda2 by size and density bins (all networks)\n")
P("| bin | n | median l | IQR l | eps_l/IQR | median lambda2 | IQR lambda2 | eps_lambda2/IQR |")
P("|---|---|---|---|---|---|---|---|")
bins = [("N 50-199", df[df.N < 200]), ("N 200-999", df[(df.N >= 200) & (df.N < 1000)]),
        ("N 1000-5000", df[df.N >= 1000]),
        ("<k> < 4", df[df.avg_degree < 4]), ("<k> 4-10", df[(df.avg_degree >= 4) & (df.avg_degree <= 10)]),
        ("<k> > 10", df[df.avg_degree > 10])]
for lab, g in bins:
    if len(g) < 5:
        continue
    a, b = spread(g.avg_path_length), spread(g.spectral_gap)
    for st in ("n", "median", "iqr", "sd"):
        add("bins", lab, "l", st, a[st]); add("bins", lab, "lambda2", st, b[st])
    P(f"| {lab} | {len(g)} | {a['median']:.2f} | {a['iqr']:.2f} | {0.30/a['iqr']:.2f} | {b['median']:.3f} | "
      f"{b['iqr']:.3f} | {0.03/b['iqr']:.2f} |")

P("\n### T5 eps relative to the median metric value (all networks) and to the benchmark regime\n")
P("| metric | eps | median (all) | eps/median | median (c2) | eps/median (c2) |")
P("|---|---|---|---|---|---|")
for k in KEYS:
    m1, m2 = S["a_all", k]["median"], S["c2_N100-1000_k4-10", k]["median"]
    add("eps_over_median", "a_all", SYM[k], "eps_over_abs_median", EPS[k] / abs(m1))
    add("eps_over_median", "c2_N100-1000_k4-10", SYM[k], "eps_over_abs_median", EPS[k] / abs(m2))
    P(f"| {SYM[k]} | {EPS[k]} | {m1:.3f} | {EPS[k]/abs(m1):.2f} | {m2:.3f} | {EPS[k]/abs(m2):.2f} |")

pd.DataFrame(rows).to_csv(HERE / "summary_tables.csv", index=False, float_format="%.6g")
(HERE / "tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
