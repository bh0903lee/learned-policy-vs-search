"""
exp_d5_61_horizon.py — ★X1 (모의리뷰2 R1): "시간을 공평하게 줬는가" — 평가 horizon T=60→340 통제.

리뷰 R1: 값싼(residual-free) 정책은 greedy보다 한 수를 ~5.6배 빨리 두므로, 같은 벽시계 시간이면
T=60이 아니라 T≈340수를 둘 수 있다. "값싼 정책이 60수에서 바닥"만 보였고 "340수를 줘도 바닥인가"는
안 보였다 — 그걸 보여야 '싸고 좋은 방법은 없다'가 닫힌다.

설계 (통일벤치 exp_d5_13 규약 재사용, 대응책 260807 §X1):
  - 대상 = residual-free 정책 3종(BC·DAgger·SCST; value류는 추론시 후보별 진짜 잔차를 입력으로 쓰므로
    residual-free가 아님 → 제외) + random 대조.
  - 훈련은 통일벤치와 동일 산식·예산(u0.3, E=300, T=60, k_g=8, 타깃 1000+s)으로 seed당 1회만 하고
    checkpoint 저장(재시도·재실행 시 재훈련 없음). 평가만 cfg.T=340으로 롤아웃.
  - ★한 340-step 궤적이 두 horizon을 모두 채점: sat@T60 = 궤적 앞 61상태의 anytime 만족(run_traj는
    조기중단 없음 → prefix가 정확히 T=60 롤아웃과 동일), sat@T340 = 전체. 완전 paired 비교.
  - 12밴드 × 10시드 × held-out 20타깃(7000+s). 셀 = (seed, method) 멱등 CSV.

산출: results/exp_d5_61_{tag}_seed{S}_{method}.csv → --aggregate가 raw/summary CSV +
      paired(T340−T60) 검정 + 260807_X1_horizon.md.
Usage:
    python exp_d5_61_horizon.py --smoke
    python exp_d5_61_horizon.py --seed 0 --method bc --tag x1        # 본실험 셀(멱등)
    python exp_d5_61_horizon.py --aggregate --tag x1
"""
import argparse, glob, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, d5_io
import exp_d5_13_unified_benchmark as UNI
import exp_d5_7_scst_policy as SCST
import exp_d4_1_dagger as DAG
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-61")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV = d0.DEV
EXP = "exp_d5_61"; BANDS = UNI.BANDS
METHODS = ["bc", "dagger", "scst", "random"]
TIGHT = ["u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2"]     # 니치 창(판정용 평균 창)


def _cell_path(tag, seed, method):
    return R / f"{d5_io.run_id(EXP, tag)}_seed{seed}_{method}.csv"


def get_policy(method, seed, n_train, episodes, greedy_k, t_train, tag):
    """통일벤치 build_roller와 동일 산식으로 훈련(예산·시드 동일). checkpoint 있으면 재훈련 없이 로드."""
    cfg = d0.D0Config(encoder="gcn", pe="fiedler", lookahead=True); cfg.T = t_train
    in_dim = 4 + cfg.k_pe
    pol = d0.D0Policy(in_dim, cfg).to(DEV)
    ck = d5_io.load_checkpoint(EXP, tag, seed, method)
    if ck is not None:
        pol.load_state_dict(ck["state_dict"])
        log.info(f"[seed{seed}] {method}: checkpoint 재사용 (재훈련 없음)")
        return pol, cfg
    ttargets = e37.sample_targets(n_train, seed=1000 + seed)
    t0 = time.time()
    if method == "bc":
        pol = UNI.train_bc_offline(cfg, ttargets, episodes, 100 + seed, greedy_k, t_train)
    elif method == "dagger":
        pol = DAG.train_dagger(cfg, ttargets, episodes, seed0=100 + seed, greedy_k=greedy_k)
    elif method == "scst":
        pol = SCST.train_scst(cfg, ttargets, UNI.get_band(UNI.TRAIN_BAND), episodes, seed)
    else:
        raise ValueError(method)
    d5_io.save_checkpoint(pol, EXP, tag, seed, method, meta=dict(n_train=n_train, episodes=episodes,
                                                                greedy_k=greedy_k, t_train=t_train))
    log.info(f"[seed{seed}] {method}: trained ({time.time()-t0:.0f}s) + checkpoint 저장")
    return pol, cfg


def run_cell(seed, method, n_train, n_eval, episodes, greedy_k, t_train, t_short, t_long, tag):
    p = _cell_path(tag, seed, method)
    if p.exists() and p.stat().st_size > 0:
        log.info(f"[skip] {p.name} exists"); return
    d5_io.save_manifest(EXP, tag, dict(seed=seed, method=method, n_train=n_train, n_eval=n_eval,
                                       episodes=episodes, greedy_k=greedy_k, t_train=t_train,
                                       t_short=t_short, t_long=t_long, bands=BANDS))
    t0 = time.time()
    if method == "random":
        cfg = d0.D0Config(encoder="gcn", pe="none"); pol = None
    else:
        pol, cfg = get_policy(method, seed, n_train, episodes, greedy_k, t_train, tag)
    cfg.T = t_long                                                 # ★평가만 긴 horizon
    etargets = e37.sample_targets(n_eval, seed=7000 + seed)
    especs = [base.make_spec(t) for t in etargets]
    trajs = []
    for ti, sp in enumerate(especs):
        m = "random" if method == "random" else "learned"
        trajs.append(TB.run_traj(m, sp, cfg, 7000 + seed + ti, policy=pol))
        if (ti + 1) % 5 == 0:
            log.info(f"[seed{seed}] {method}: eval rollout {ti+1}/{len(especs)} ({time.time()-t0:.0f}s)")
    rows = []
    for T_eval in (t_short, t_long):
        for b in BANDS:
            band = UNI.get_band(b)
            sat = 100.0 * np.mean([TB.sat_traj(tr[:T_eval + 1], band) for tr in trajs])
            rows.append({**d5_io.meta_cols(EXP, tag, seed, method=method, T=T_eval, band=b,
                                           episodes=episodes, greedy_k=greedy_k, t_train=t_train,
                                           n_eval=n_eval),
                         "sat_rate": round(sat, 1)})
    pd.DataFrame(rows).to_csv(p, index=False)
    su = {r["band"]: (r["sat_rate"]) for r in rows if r["T"] == t_long}
    log.info(f"[seed{seed}] {method}: wrote {p.name} ({time.time()-t0:.0f}s) "
             f"T{t_long}: u0.4={su.get('u0.4')} u0.3={su.get('u0.3')} u0.2={su.get('u0.2')}")


def aggregate(tag):
    from scipy import stats as st
    fs = sorted(glob.glob(str(R / f"{d5_io.run_id(EXP, tag)}_seed*_*.csv")))
    if not fs:
        print(f"[aggregate] no cell files for tag={tag}"); return
    raw = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    raw.to_csv(R / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    Ts = sorted(raw["T"].unique())
    t_short, t_long = int(Ts[0]), int(Ts[-1])
    # summary: method × T × band (seed 평균 ± sd)
    g = raw.groupby(["method", "T", "band"])["sat_rate"]
    summ = g.agg(sat="mean", sd=lambda x: x.std(ddof=1), n_seeds="count").round(1).reset_index()
    summ.to_csv(R / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    # paired: T_long − T_short (같은 궤적의 prefix라 seed·target 완전 paired)
    piv = raw.pivot_table(index=["method", "band", "seed"], columns="T", values="sat_rate")
    diffs = []
    for (m, b), gg in piv.groupby(level=["method", "band"]):
        d = (gg[t_long] - gg[t_short]).dropna()
        pval = float(st.ttest_1samp(d, 0.0).pvalue) if len(d) > 1 and d.std(ddof=1) > 0 else (1.0 if len(d) else np.nan)
        diffs.append(dict(method=m, band=b, n_seed=len(d), delta=round(d.mean(), 1),
                          delta_se=round(d.std(ddof=1) / np.sqrt(max(len(d), 1)), 1) if len(d) > 1 else 0.0,
                          p=round(pval, 3)))
    dd = pd.DataFrame(diffs)
    dd.to_csv(R / f"{d5_io.run_id(EXP, tag)}_paired.csv", index=False)
    # md
    smoke = "smoke" in (tag or "")
    name = "260807_X1_horizon" + ("_smoke" if smoke else "")
    ns = raw["seed"].nunique()
    L = [f"# 260807_X1_horizon.md — 평가 horizon T={t_short}→{t_long} 통제 (모의리뷰2 X1·R1, tag={tag})\n",
         f"> exp_d5_61_horizon.py, {ns}seed × 12밴드 × held-out 타깃. residual-free 정책(BC·DAgger·SCST, "
         f"통일벤치와 동일 훈련 산식·예산으로 seed당 1회 훈련·checkpoint 재사용) + random 대조를 "
         f"cfg.T={t_long}으로 롤아웃, ★같은 궤적의 prefix로 T={t_short}을 채점(완전 paired). "
         f"주의: T={t_short} 수치는 통일벤치 표(tab:full-bench)와 같은 레시피의 재훈련 인스턴스라 소폭 다를 수 있음.\n",
         f"## 만족률 (시드평균, method × band, T={t_short} → T={t_long})\n",
         "| method | " + " | ".join(BANDS) + " |", "|---|" + "---|" * len(BANDS)]
    for m in [m for m in METHODS if m in summ["method"].unique()]:
        cells = []
        for b in BANDS:
            s0 = summ[(summ.method == m) & (summ["T"] == t_short) & (summ.band == b)]["sat"]
            s1 = summ[(summ.method == m) & (summ["T"] == t_long) & (summ.band == b)]["sat"]
            cells.append(f"{float(s0.iloc[0]):.0f}→{float(s1.iloc[0]):.0f}" if len(s0) and len(s1) else "·")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L += [f"\n## paired Δ = sat(T={t_long}) − sat(T={t_short}) (시드 paired, ±SE, t-test p)\n",
          "| method | " + " | ".join(BANDS) + " |", "|---|" + "---|" * len(BANDS)]
    for m in [m for m in METHODS if m in dd["method"].unique()]:
        cells = []
        for b in BANDS:
            r = dd[(dd.method == m) & (dd.band == b)]
            cells.append(f"{r['delta'].iloc[0]:+.1f}±{r['delta_se'].iloc[0]:.1f}(p{r['p'].iloc[0]:.2f})" if len(r) else "·")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    # 판정: 니치 창 평균 Δ
    verdicts = []
    for m in [m for m in METHODS if m in dd["method"].unique()]:
        sub = dd[(dd.method == m) & (dd.band.isin(TIGHT))]
        verdicts.append((m, float(sub["delta"].mean()) if len(sub) else np.nan))
    L += ["\n## 판정 (tight 창 " + "–".join([TIGHT[0], TIGHT[-1]]) + " 평균 Δ)\n",
          "| method | 평균 Δ(pp) |", "|---|---|"]
    for m, v in verdicts:
        L.append(f"| {m} | {v:+.1f} |")
    learned = [v for m, v in verdicts if m != "random"]
    rand_v = dict(verdicts).get("random", np.nan)
    if learned and all(np.isfinite(v) for v in learned):
        mx = max(learned)
        vd = ("★**horizon을 5.7배 줘도 값싼 정책은 바닥을 못 벗어남**(tight 창 평균 Δ 최대 "
              f"{mx:+.1f}pp; random Δ {rand_v:+.1f}pp와 동급) → '같은 벽시계 시간' 반론 봉쇄: 값싼 정책의 "
              "실패는 예산이 아니라 신호 부재." if mx < 10 else
              f"★**긴 horizon서 일부 회복**(최대 {mx:+.1f}pp) — cost-matched 비교를 본문에 정면 배치할 것. "
              f"random Δ {rand_v:+.1f}pp 대비 초과분이 학습 기여인지 확인.")
        L.append(f"\n{vd}\n")
    L.append(f"\nraw=`results/{d5_io.run_id(EXP, tag)}_raw.csv`, paired=`results/{d5_io.run_id(EXP, tag)}_paired.csv`, "
             f"summary=`results/{d5_io.run_id(EXP, tag)}_summary.csv`.\n")
    out = (R / f"{name}.md") if smoke else (Path(__file__).parent / f"{name}.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"[aggregate] {tag}: {len(fs)} cells, {ns} seeds → wrote {out.name}")
    return dd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", type=str, default=None, choices=METHODS + [None])
    ap.add_argument("--n-train", type=int, default=12); ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=300); ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--t-train", type=int, default=60)
    ap.add_argument("--t-short", type=int, default=60); ap.add_argument("--t-long", type=int, default=340)
    ap.add_argument("--tag", type=str, default="x1")
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: methods=[bc,random], seed0, ep=8, targets 3/3, t_train=12, horizon 12→30")
        for m in ("bc", "random"):
            _cell_path("smoke", 0, m).unlink(missing_ok=True)
            run_cell(0, m, 3, 3, 8, 4, 12, 12, 30, "smoke")
        dd = aggregate("smoke")
        assert dd is not None and set(dd["method"]) == {"bc", "random"} and dd["band"].nunique() == len(BANDS)
        log.info("SMOKE OK"); return
    methods = [a.method] if a.method else [m for m in METHODS]
    for m in methods:
        run_cell(a.seed, m, a.n_train, a.n_eval, a.episodes, a.greedy_k, a.t_train, a.t_short, a.t_long, a.tag)


if __name__ == "__main__":
    main()
