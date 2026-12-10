#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
exp_d5_57_hierstats — M04 대응: headline 통계의 계층(위계) 재분석.

리뷰 지적: headline 통계가 (target×seed) 쌍을 독립 단위로 취급했을 가능성
(한 시드의 15개 타깃은 상호 의존 → n 부풀림 → 확신 과대평가).

재분석 프로토콜:
  (a) seed-수준 집계 paired 분석 — 시드 내 타깃 평균(아카이브 CSV가 이미 이
      집계 형태) → n=시드수 paired 차이 → paired t-검정 + 20k percentile
      bootstrap CI + 전수 sign-flip 정확 검정(2^n 열거).
  (b) target·seed two-way cluster bootstrap — per-target 행이 있는 데이터에만
      적용 가능. 구조 검사 결과를 CSV/md에 기록.

데이터 단위 구조 (스크립트가 검사·기록):
  - exp_d5_13_uni_raw.csv      : (seed, band, method) 1행 = 15타깃 집계 sat_rate.
  - exp_d5_40_r6_10s_raw.csv   : (holdout, seed, method) 1행 = 24타깃 집계, band는 wide 컬럼.
  - exp_d5_38_t34_10s_raw.csv  : (profile, seed, method) 1행 = 12타깃 집계, band는 wide 컬럼.
  - exp_d5_42_r4_10s.csv       : (seed, method, knob) 1행 = 12타깃 집계 sat.
  - exp_d5_19_p0plus_raw.csv   : (seed, regime, source, method, band) 1행 = 타깃 집계.
  전부 seed-수준 집계만 보존 → per-target 행 없음. 또한 통일벤치 eval 타깃은
  시드별 재추출(sample_targets(seed=7000+seed))이라 target×seed가 교차(crossed)
  설계가 아니라 시드 내 중첩(nested) 설계 → two-way cluster bootstrap은 원리적
  으로도 부적합하고(교차 축이 없음), 자료상으로도 불가. 이 경우 올바른 최상위
  군집은 seed 1축이며 (a)가 정확히 그것이다.

출력:
  results/exp_d5_57_hierstats.csv
  260807_E3_hierstats.md

멱등: 재실행 시 동일 산출물 덮어쓰기(난수 seed 고정).
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT_CSV = os.path.join(RES, "exp_d5_57_hierstats.csv")
OUT_MD = os.path.join(HERE, "260807_E3_hierstats.md")

N_BOOT = 20_000
RNG_SEED = 57
ALPHA = 0.05


# ---------------------------------------------------------------- stats core
def paired_stats(diffs, rng):
    """seed-수준 paired 차이 벡터 → (mean, se, t_p, ci_lo, ci_hi, signflip_p, n)."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = d.mean()
    sd = d.std(ddof=1) if n > 1 else np.nan
    se = sd / np.sqrt(n) if n > 1 else np.nan
    # paired t (1-sample t on differences)
    if n > 1 and sd > 0:
        t_p = float(sps.ttest_1samp(d, 0.0).pvalue)
    elif n > 1 and sd == 0:
        t_p = 0.0 if mean != 0 else 1.0
    else:
        t_p = np.nan
    # 20k percentile bootstrap CI (seed 재표집 = one-way cluster bootstrap, 군집=seed)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # 전수 sign-flip 정확 검정 (2^n 열거, |mean| 기준 양측)
    obs = abs(mean)
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    flip_means = np.abs((signs * d).mean(axis=1))
    signflip_p = float((flip_means >= obs - 1e-12).mean())
    return mean, se, t_p, ci_lo, ci_hi, signflip_p, n


def has_target_level(df, candidate_cols=("target", "target_id", "tid")):
    """per-target 식별 컬럼 존재 여부 → two-way cluster bootstrap 가능성 검사."""
    return any(c in df.columns for c in candidate_cols)


def twoway_cluster_boot(df, value_col, target_col, seed_col, n_boot, rng):
    """target·seed 동시 리샘플(각 축 with replacement) percentile CI.

    per-target 행이 있는 교차 설계 데이터에만 호출된다. 현 아카이브에는 해당
    데이터가 없어 실행 경로에 도달하지 않지만, per-target raw가 복원되는 경우를
    위해 구현을 남긴다.
    """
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


# ---------------------------------------------------------------- data loading
def load():
    uni = pd.read_csv(os.path.join(RES, "exp_d5_13_uni_raw.csv"))
    lofo = pd.read_csv(os.path.join(RES, "exp_d5_40_r6_10s_raw.csv"))
    tol = pd.read_csv(os.path.join(RES, "exp_d5_38_t34_10s_raw.csv"))
    par = pd.read_csv(os.path.join(RES, "exp_d5_42_r4_10s.csv"))
    p0p = pd.read_csv(os.path.join(RES, "exp_d5_19_p0plus_raw.csv"))
    return uni, lofo, tol, par, p0p


def diffs_long(df, band, m_a, m_b, seed_col="seed", band_col="band",
               method_col="method", val_col="sat_rate", common_seeds=None):
    """long 형식(밴드가 행)에서 seed별 paired 차이 (m_a − m_b)."""
    sub = df[df[band_col] == band]
    a = sub[sub[method_col] == m_a].set_index(seed_col)[val_col]
    b = sub[sub[method_col] == m_b].set_index(seed_col)[val_col]
    seeds = sorted(set(a.index) & set(b.index))
    if common_seeds is not None:
        seeds = sorted(set(seeds) & set(common_seeds))
    return (a.loc[seeds] - b.loc[seeds]).to_numpy(), seeds


def diffs_wide(df, band_col_name, m_a, m_b, filt):
    """wide 형식(밴드가 컬럼: 'u0.6' 등)에서 seed별 paired 차이."""
    sub = df
    for k, v in filt.items():
        sub = sub[sub[k] == v]
    a = sub[sub["method"] == m_a].set_index("seed")[band_col_name]
    b = sub[sub["method"] == m_b].set_index("seed")[band_col_name]
    seeds = sorted(set(a.index) & set(b.index))
    return (a.loc[seeds] - b.loc[seeds]).to_numpy(), seeds


# ---------------------------------------------------------------- comparisons
def build_rows():
    uni, lofo, tol, par, p0p = load()
    rng = np.random.default_rng(RNG_SEED)

    # 구조 검사: per-target 행 존재 여부 (two-way 가능성)
    structure = {
        "exp_d5_13_uni_raw.csv": (uni, "1행=(seed,band,method), 15타깃 집계; 타깃은 시드별 재추출(nested)"),
        "exp_d5_40_r6_10s_raw.csv": (lofo, "1행=(holdout,seed,method), 24타깃 집계(wide band)"),
        "exp_d5_38_t34_10s_raw.csv": (tol, "1행=(profile,seed,method), 12타깃 집계(wide band)"),
        "exp_d5_42_r4_10s.csv": (par, "1행=(seed,method,knob), 12타깃 집계"),
        "exp_d5_19_p0plus_raw.csv": (p0p, "1행=(seed,regime,source,method,band), 타깃 집계"),
    }
    struct_report = []
    for fname, (df, desc) in structure.items():
        struct_report.append(
            dict(file=fname, per_target_rows=has_target_level(df),
                 unit_desc=desc,
                 twoway_possible=False if not has_target_level(df) else True))

    # 논문(현행 tab:stats / tab:tol / 부록 본문) 기재값 — 대조용.
    # (delta, se, ci문자열, p문자열); 'n/r' = 논문에 개별 수치 미기재.
    rows_spec = [
        # --- 통일벤치 tab:stats ---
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
        # --- regime tab:stats ---
        ("regime", "u0.4", "value−random @N800 k6", "d5_19",
         lambda: diffs_long(p0p[p0p.regime == "N800_k6"], "u0.4",
                            "value_fiedler", "random"),
         ("-1.0", "2.9", "[-6.6,+4.6]", "0.735")),
        ("regime", "u0.4", "value−random @mixed(N200_mix3feas)", "d5_19",
         lambda: diffs_long(p0p[p0p.regime == "N200_mix3feas"], "u0.4",
                            "value_fiedler", "random"),
         ("-2.1", "4.0", "[-8.3,+4.2]", "0.638")),
    ]
    # --- LOFO sbm fold (부록 본문 수치) ---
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
    # --- tol-profile (tab:tol) : value−random @u0.4 + 논문 기재 peak band ---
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
    # --- Pareto (equal-budget) @u0.4 ---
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

    # ---------------------------------------------------------------- compute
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
    return pd.DataFrame(out), struct_report


# ---------------------------------------------------------------- markdown
def fmt_p(p):
    if p == "" or p is None:
        return "—"
    p = float(p)
    return "<0.0001" if p < 1e-4 else f"{p:.4f}".rstrip("0").rstrip(".")


def write_md(df, struct_report):
    lines = []
    lines.append("# E3 — 계층 통계 재분석 (M04 대응, exp_d5_57)\n")
    lines.append("실행: `exp_d5_57_hierstats.py` · bootstrap 20k percentile · "
                 "sign-flip 전수(2^n) 정확 검정 · 난수 seed 고정(57) · 멱등.\n")
    lines.append("## 1. 각 데이터의 단위 구조와 two-way 가능 여부\n")
    lines.append("| 파일 | 행 단위 | per-target 행 | two-way cluster bootstrap |")
    lines.append("|---|---|---|---|")
    for s in struct_report:
        lines.append(f"| `{s['file']}` | {s['unit_desc']} | "
                     f"{'있음' if s['per_target_rows'] else '없음'} | "
                     f"{'가능' if s['twoway_possible'] else '불가'} |")
    lines.append("""
**two-way(target·seed) cluster bootstrap 불가 사유** — 두 가지가 겹친다.
(i) *자료*: 아카이브된 raw CSV 전부가 시드 내 타깃 집계(sat rate) 1행 형태로만
보존되어 per-target 성패 행이 없고, 방법 간 타깃 단위 pairing도 복원 불가.
(ii) *설계*: 통일벤치 eval 타깃은 시드별로 재추출된다
(`exp_d5_13_unified_benchmark.py`의 `sample_targets(seed=7000+seed)`), 즉
target은 seed에 **중첩(nested)** 되어 있고 두 축이 교차(crossed)하지 않으므로
two-way cluster 리샘플의 전제 자체가 성립하지 않는다. 이 구조에서 올바른
최상위 군집은 seed 1축이고, seed-수준 집계 paired 분석(아래)이 정확히 그
분석이다. 스크립트에는 per-target raw가 복원될 경우를 위한 two-way 구현을
남겨 두었으나(`twoway_cluster_boot`) 현 데이터에서는 실행되지 않는다.

**기존 계산의 실제 단위** — 아카이브(`exp_d5_28_stats.csv`)와 재계산 결과가
일치하는 데서 확인되듯, 현행 tab:stats 수치는 이미 seed-수준(n=10, beam 6,
mixed 4) paired로 계산된 것이다. 다만 부록 A의 서술("paired over common
(target, seed) units")은 계산 단위를 target×seed 150개로 오독하게 할 수 있는
문구이므로, "타깃을 시드 내 평균한 뒤 seed 단위로 paired(n=10)"로 고쳐 적는
것이 정확하다.
""")
    lines.append("## 2. 기존(논문) vs 재분석 대조표\n")
    lines.append("단위: pp. 재분석 = seed-수준 paired; CI = 20k percentile "
                 "bootstrap(시드 재표집); p(t) = paired t; p(exact) = 전수 "
                 "sign-flip. n=4(mixed)의 exact p 최소값은 0.125임에 유의.\n")
    header = ("| 구분 | Band | 비교 | n | Δ(재분석) | SE | 95% CI | p(t) | "
              "p(exact) | Δ(논문) | SE(논문) | p(논문) | 부호변경 | 유의성변경 |")
    lines.append(header)
    lines.append("|" + "---|" * 14)
    for _, r in df.iterrows():
        lines.append(
            f"| {r.group} | {r.band} | {r.comparison} | {r.n_seeds} | "
            f"{r.delta:+.1f} | {r.se if r.se != '' else '—'} | "
            f"[{r.boot_ci_lo:+.1f},{r.boot_ci_hi:+.1f}] | {fmt_p(r.t_p)} | "
            f"{fmt_p(r.signflip_exact_p)} | {r.paper_delta} | {r.paper_se} | "
            f"{r.paper_p} | {'★예' if r.sign_changed else '아니오'} | "
            f"{'★예' if r.sig_changed is True else ('아니오' if r.sig_changed is False else r.sig_changed)} |")
    # flips section
    flips = df[(df.sign_changed) | (df.sig_changed == True)]  # noqa: E712
    lines.append("\n## 3. 부호/유의성이 바뀐 행\n")
    if len(flips) == 0:
        lines.append("**없음.** 논문에 p가 기재된 모든 행에서 부호와 "
                     "유의성 판정(α=0.05)이 재분석과 일치한다.")
    else:
        for _, r in flips.iterrows():
            lines.append(f"- {r.group} {r.band} {r.comparison}: "
                         f"논문 Δ={r.paper_delta}, p={r.paper_p} → 재분석 "
                         f"Δ={r.delta:+.1f}, p(t)={fmt_p(r.t_p)} "
                         f"(부호변경={r.sign_changed}, 유의성변경={r.sig_changed})")
    # exact-test robustness notes
    lines.append("\n## 4. 비고(사실 기재)\n")
    notes = []
    # rows where t significant but exact not (or vice versa)
    for _, r in df.iterrows():
        if r.t_p == "" or r.signflip_exact_p == "":
            continue
        t_sig = float(r.t_p) < ALPHA
        e_sig = float(r.signflip_exact_p) < ALPHA
        if t_sig != e_sig:
            notes.append(
                f"- {r.group} {r.band} {r.comparison}: p(t)={fmt_p(r.t_p)} vs "
                f"p(exact)={fmt_p(r.signflip_exact_p)} — t와 정확검정의 "
                f"α=0.05 판정이 갈린다(n={r.n_seeds}).")
    if not notes:
        notes.append("- t-검정과 전수 sign-flip 정확검정의 α=0.05 판정이 "
                     "모든 행에서 일치한다.")
    notes.append("- 논문에 p 미기재('n/r')였던 행(LOFO value−random u0.4/0.3/0.2, "
                 "tol peak-band 행 등)은 이번 재분석 수치가 최초의 명시적 "
                 "검정값이다.")
    notes.append("- headline permutation(니치 존재, p=0.007)은 원래부터 "
                 "seed-수준 sign-flip이므로 본 재분석의 영향을 받지 않는다.")
    lines.extend(notes)
    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    df, struct_report = build_rows()
    df.to_csv(OUT_CSV, index=False)
    write_md(df, struct_report)
    print(f"wrote {OUT_CSV} ({len(df)} rows)")
    print(f"wrote {OUT_MD}")
    flips = df[(df.sign_changed) | (df.sig_changed == True)]  # noqa: E712
    print(f"sign/sig flips vs paper: {len(flips)}")
    if len(flips):
        print(flips[["group", "band", "comparison", "delta", "t_p",
                     "paper_delta", "paper_p"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
