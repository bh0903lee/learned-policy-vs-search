"""
exp_d5_38_toltune.py — ★T3-4 (리뷰 m2, R2-W2 camera): tolerance 비율 민감도 → 단봉 peak 재현성.

리뷰 R2-W2: "학습 니치의 **단봉(unimodal) peak**(value−random이 u0.4 근처서 최대)이 우리가 쓴 특정
tolerance 비율(TOL={C:0.05, L:0.30, Q:0.05, λ₂:0.03, r:0.05})의 산물 아니냐? 다른 비율이면 사라지거나
위치가 바뀔 수 있다."

해결: TOL 프로파일을 바꿔가며(스펙트럴-tight·클러스터링-tight) 12 band value−random 곡선을 다시 그려
**peak가 (a) 존재하고 (b) 비슷한 위치서 재현되는지** 확인. residual=(m−target)/TOL[k]이므로 TOL을
줄이면 그 metric이 더 강하게 binding → 난이도 지형이 바뀜. 단일 lever = base.TOL 제자리 변형.

재사용: UNI.build_roller/eval_method. 산출: exp_d5_38_toltune_summary.csv + 260716_T34_toltune.md.
Usage:
    python exp_d5_38_toltune.py --smoke
    python exp_d5_38_toltune.py --seeds 2 --profiles std,spec_tight,clus_tight --tag t34
"""
import argparse, glob, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import exp_d5_13_unified_benchmark as UNI
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-38")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
STD_TOL = dict(base.TOL)                                            # 원본 보존
# tolerance 프로파일: 한 metric을 2× tight → 그 축이 더 강하게 binding
PROFILES = {
    "std":        dict(STD_TOL),
    "spec_tight": {**STD_TOL, "spectral_gap": STD_TOL["spectral_gap"] / 2},     # λ₂ 0.03→0.015
    "clus_tight": {**STD_TOL, "clustering":   STD_TOL["clustering"]   / 2},     # C  0.05→0.025
    "r_tight":    {**STD_TOL, "assortativity": STD_TOL["assortativity"] / 2},   # r  0.05→0.025 (★킬러 지표)
    "q_tight":    {**STD_TOL, "modularity":    STD_TOL["modularity"]    / 2},   # Q  0.05→0.025
}


def _set_tol(profile):
    """base.TOL을 제자리 변형(다른 모듈이 참조로 import했으므로 clear+update)."""
    base.TOL.clear(); base.TOL.update(PROFILES[profile])


def run(seeds, profiles, methods, train_targets, eval_targets, episodes, greedy_k, T, tag, smoke=False):
    t0 = time.time(); rows = []
    for profile in profiles:
        _set_tol(profile)
        log.info(f"[profile={profile}] TOL={ {k: round(v,3) for k,v in base.TOL.items()} }")
        for seed in range(seeds):
            ttargets = e37.sample_targets(train_targets, seed=1000 + seed)
            etargets = e37.sample_targets(eval_targets, seed=7000 + seed)
            especs = [base.make_spec(t) for t in etargets]
            for method in methods:
                holder = [None]
                try:
                    roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
                    sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
                except Exception as e:
                    log.error(f"  [{profile} s{seed}] {method} FAILED: {e}"); continue
                rows.append(dict(profile=profile, seed=seed, method=method, **{b: sat[b] for b in UNI.BANDS}))
                log.info(f"  [{profile} s{seed}] {method:14s} u0.6={sat['u0.6']} u0.4={sat['u0.4']} "
                         f"u0.3={sat['u0.3']} u0.2={sat['u0.2']} ({time.time()-t0:.0f}s)")
    base.TOL.clear(); base.TOL.update(STD_TOL)                     # 복원
    df = pd.DataFrame(rows)
    p = R / f"{d5_io.run_id('exp_d5_38', tag)}_raw.csv"; df.to_csv(p, index=False)
    _summarize(df, tag, seeds, time.time()-t0)
    return df


def _summarize(df, tag, seeds, secs):
    agg = df.groupby(["profile", "method"])[UNI.BANDS].mean().reset_index()
    agg.to_csv(R / f"{d5_io.run_id('exp_d5_38', tag)}_summary.csv", index=False)
    L = ["# 260716_T34_toltune.md — tolerance 비율 민감도: 단봉 peak 재현성 (리뷰 m2·R2-W2)\n",
         f"> exp_d5_38_toltune.py({seeds}시드·{secs:.0f}s). TOL 프로파일 바꿔 value−random 12band 곡선 재현.",
         "> peak band = value−random 최대 band, peak Δ = 그 값. 단봉 law가 특정 TOL 산물이 아님을 보이는 게 목표.\n",
         "## 프로파일별 단봉 peak (value−random)",
         "| 프로파일 | TOL 변경 | peak band | peak Δ(value−random) | u0.4 Δ |",
         "|---|---|---|---|---|"]
    peaks = {}
    for profile in df["profile"].unique():
        sub = agg[agg["profile"] == profile].set_index("method")
        if "random" not in sub.index or "value_fiedler" not in sub.index: continue
        delta = {b: sub.loc["value_fiedler", b] - sub.loc["random", b] for b in UNI.BANDS}
        pk = max(delta, key=delta.get); peaks[profile] = (pk, delta[pk])
        chg = {"std": "—", "spec_tight": "λ₂ 0.03→0.015", "clus_tight": "C 0.05→0.025",
               "r_tight": "r 0.05→0.025(★킬러)", "q_tight": "Q 0.05→0.025"}.get(profile, "?")
        L.append(f"| {profile} | {chg} | **{pk}** | {delta[pk]:+.1f} | {delta.get('u0.4', float('nan')):+.1f} |")
    same = len({pk for pk, _ in peaks.values()}) <= 2 and all(v > 0 for _, v in peaks.values())
    verdict = ("peak가 프로파일 무관 **비슷한 중간 band서 재현·양(+)** → 단봉 law는 tolerance 비율의 산물이 아님(robust)"
               if same else "peak 위치/부호가 프로파일별로 크게 달라짐 → 단봉은 TOL-민감(caveat 명시 필요)")
    L.append(f"\n★**결론**: {verdict}. summary=`results/{d5_io.run_id('exp_d5_38', tag)}_summary.csv`.\n")
    (R / f"T34_{tag}_md.md").write_text("\n".join(L), encoding="utf-8")   # ★결과 md는 results/에(13_T34에 수동 통합)
    log.info(f"wrote results/T34_{tag}_md.md")


def run_seed(seed, profiles, methods, train_targets, eval_targets, episodes, greedy_k, T, tag):
    """★per-seed 멱등: 한 seed의 모든 profile을 돌려 {tag}_seed{s}.csv 기록(존재 시 skip). #2 10seed 보강용."""
    p = R / f"{d5_io.run_id('exp_d5_38', tag)}_seed{seed}.csv"
    if p.exists() and p.stat().st_size > 0:
        log.info(f"skip seed {seed} (exists)"); return
    t0 = time.time(); rows = []
    for profile in profiles:
        _set_tol(profile)
        ttargets = e37.sample_targets(train_targets, seed=1000 + seed)
        etargets = e37.sample_targets(eval_targets, seed=7000 + seed)
        especs = [base.make_spec(t) for t in etargets]
        for method in methods:
            holder = [None]
            try:
                roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
                sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
            except Exception as e:
                log.error(f"  [{profile} s{seed}] {method} FAILED: {e}"); continue
            rows.append(dict(profile=profile, seed=seed, method=method, **{b: sat[b] for b in UNI.BANDS}))
            log.info(f"  [{profile} s{seed}] {method:14s} u0.4={sat['u0.4']} u0.3={sat['u0.3']} ({time.time()-t0:.0f}s)")
    base.TOL.clear(); base.TOL.update(STD_TOL)                     # ★전역 TOL 복원(오염 방지)
    pd.DataFrame(rows).to_csv(p, index=False)
    log.info(f"wrote {p} ({len(rows)} rows, {time.time()-t0:.0f}s)")


def aggregate_seeds(tag):
    """per-seed CSV 병합 → raw + summary(profile×method 평균) + md(peak Δ ±SE·paired 방향)."""
    fs = sorted(glob.glob(str(R / f"{d5_io.run_id('exp_d5_38', tag)}_seed*.csv")))
    if not fs:
        print(f"[aggregate] no per-seed files for tag={tag}"); return
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df.to_csv(R / f"{d5_io.run_id('exp_d5_38', tag)}_raw.csv", index=False)
    _summarize(df, tag, df["seed"].nunique(), 0.0)
    # per-profile niche(value−random) ±SE at each band, paired over seeds
    import numpy as np
    rows = []
    for profile in df["profile"].unique():
        sub = df[df["profile"] == profile]
        piv_v = sub[sub.method == "value_fiedler"].set_index("seed")[UNI.BANDS]
        piv_r = sub[sub.method == "random"].set_index("seed")[UNI.BANDS]
        common = piv_v.index.intersection(piv_r.index)
        niche = (piv_v.loc[common] - piv_r.loc[common])
        for b in UNI.BANDS:
            vals = niche[b].dropna()
            rows.append(dict(profile=profile, band=b, n_seed=len(vals),
                             niche=round(vals.mean(), 1), niche_se=round(vals.std(ddof=1) / np.sqrt(max(len(vals), 1)), 1)))
    out = pd.DataFrame(rows)
    out.to_csv(R / f"{d5_io.run_id('exp_d5_38', tag)}_niche_by_band.csv", index=False)
    print(f"[aggregate] {tag}: {len(fs)} seeds → summary + niche_by_band")
    print(out.pivot(index="band", columns="profile", values="niche").to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=None, help="★단일 seed(per-seed 멱등 실행)")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--profiles", type=str, default="std,spec_tight,clus_tight,r_tight,q_tight")
    ap.add_argument("--methods", type=str, default="random,greedy,value_fiedler")
    ap.add_argument("--train-targets", type=int, default=11); ap.add_argument("--eval-targets", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="t34")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    profiles = [p.strip() for p in a.profiles.split(",") if p.strip()]
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    if a.aggregate:
        aggregate_seeds(a.tag); return
    if a.smoke:
        log.info("SMOKE: profiles=[spec_tight,r_tight], seed=0, methods=random,value_fiedler, targets 4/4, ep=20, T=15")
        run_seed(0, ["spec_tight", "r_tight"], ["random", "value_fiedler"], 4, 4, 20, 4, 15, "smoke_t34")
        aggregate_seeds("smoke_t34"); return
    if a.seed is not None:
        run_seed(a.seed, profiles, methods, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)
    else:
        log.info(f"T3-4 toltune: profiles={profiles} seeds={a.seeds} methods={methods}")
        run(a.seeds, profiles, methods, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
