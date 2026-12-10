"""
exp_d5_30_router.py — ★T1-4 (리뷰 M4, R3-W2): horizon 라우터를 통일 프로토콜로 재평가.

R3-W2: 라우터 절감(82∼91%)은 구 프로토콜 수치이며 통일 프로토콜 재실행이 없음. 헤드라인은 한 프로토콜에서.

이 스크립트는 direction4/exp_d4_3의 라우터 로직(warm-start 특징 → P(random 실패) 로지스틱 → 실패예측시 greedy로
라우팅)을 **통일 프로토콜(표준 12 band × N seed × held-out 타깃)**에서 재평가한다. 재사용: exp_d4_3.features·
random_fails + d4_tightband.eval_band. 산출: exp_d5_30_router_summary.csv + 260716_M4_라우터.md.
비용 단위: random=1, greedy=greedy_k. 절감% = 1 − router_cost/greedy_cost (greedy 만족률 유지가 조건).
Usage:
    python exp_d5_30_router.py --smoke
    python exp_d5_30_router.py --seed 0 --train 80 --test 40 --greedy-k 8 --tag uni --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import d0_common as d0, exp30_ablation as base, exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
import exp_d4_3_horizon_router as RT                            # reuse features(), random_fails()
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-30")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True); CFG = d0.D0Config()
BANDS = ["u1.0","u0.8","u0.6","u0.5","u0.45","u0.4","u0.35","u0.3","u0.25","u0.2","u0.15","u0.1"]


def _get_band(bname):
    return TB.BAND_DEFS[bname] if bname in TB.BAND_DEFS else (np.full(5, float(bname[1:]), np.float32), "worst")


def _rollouts(targets, sd_base, greedy_k, T):
    """★band-독립: 각 타깃마다 random·greedy 궤적을 1회씩 롤아웃(전 band는 sat_traj로 채점) + warm-start 특징."""
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    specs = [base.make_spec(t) for t in targets]
    rnd = [TB.run_traj("random", sp, cfg, sd_base + i) for i, sp in enumerate(specs)]
    grd = [TB.run_traj("greedy", sp, cfg, sd_base + i, greedy_k=greedy_k) for i, sp in enumerate(specs)]
    feats = np.array([RT.features(t, sd_base + i) for i, t in enumerate(targets)])
    return rnd, grd, feats


def run(seed, n_train, n_test, greedy_k, tag, T=60):
    tr = e37.sample_targets(n_train, seed=2000+seed); te = e37.sample_targets(n_test, seed=9000+seed)
    # ★리팩터: random·greedy를 타깃당 1회만 롤아웃(과거: band마다 12× 재실행) → sat_traj로 전 band 채점(~12× 빠름·정확 동일)
    tr_rnd, tr_grd, Xtr = _rollouts(tr, 3000 + seed*100, greedy_k, T)
    te_rnd, te_grd, Xte = _rollouts(te, 60_000 + seed*1000, greedy_k, T)
    rows = []
    for bname in BANDS:
        band = _get_band(bname)
        # 라벨: random이 이 band 도달 실패? (train random 궤적 1개서 sat_traj로 판정 — band마다 재롤아웃 없음)
        ytr = np.array([0 if TB.sat_traj(tr_rnd[i], band) else 1 for i in range(len(tr))])
        clf = None if len(set(ytr.tolist())) < 2 else LogisticRegression(max_iter=1000).fit(Xtr, ytr)
        rnd = grd = rout = orac = 0; c_rnd = c_grd = c_rout = c_orac = 0.0; nT = len(te)
        for i in range(nT):
            sr = int(bool(TB.sat_traj(te_rnd[i], band))); sg = int(bool(TB.sat_traj(te_grd[i], band)))  # 단일 궤적 채점
            rnd += sr; grd += sg; c_rnd += 1; c_grd += greedy_k
            pf = 1 if clf is None else int(clf.predict(Xte[i:i+1])[0])
            if pf: rout += sg; c_rout += greedy_k
            else:  rout += sr; c_rout += 1
            if sr: orac += 1; c_orac += 1
            else:  orac += sg; c_orac += greedy_k
        rows.append(dict(exp="exp_d5_30", tag=tag, seed=seed, band=bname, greedy_k=greedy_k,
                         random_sat=round(100*rnd/nT, 1), greedy_sat=round(100*grd/nT, 1),
                         router_sat=round(100*rout/nT, 1), oracle_sat=round(100*orac/nT, 1),
                         random_cost=round(c_rnd/nT, 2), greedy_cost=round(c_grd/nT, 2),
                         router_cost=round(c_rout/nT, 2), oracle_cost=round(c_orac/nT, 2)))
        r = rows[-1]; save = 100*(1 - r["router_cost"]/r["greedy_cost"])
        log.info(f"[seed{seed}] {bname}: rand={r['random_sat']} greedy={r['greedy_sat']} router={r['router_sat']} "
                 f"(cost {r['router_cost']} vs {r['greedy_cost']}, save {save:.0f}%)")
        pd.DataFrame(rows).to_csv(R/f"exp_d5_30_{tag+'_' if tag else ''}seed{seed}.csv", index=False)


def aggregate(tag):
    fs = sorted(glob.glob(str(R/f"exp_d5_30_{tag+'_' if tag else ''}seed*.csv")))
    if not fs: log.error("no results"); return
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); df.to_csv(R/f"exp_d5_30_{tag}_raw.csv", index=False)
    agg = df.groupby("band", sort=False).mean(numeric_only=True).reindex(BANDS).dropna(how="all").reset_index()
    agg["save_pct"] = (100*(1 - agg["router_cost"]/agg["greedy_cost"])).round(0)
    agg["router_minus_greedy_sat"] = (agg["router_sat"] - agg["greedy_sat"]).round(1)
    agg.to_csv(R/f"exp_d5_30_{tag}_summary.csv", index=False)
    ns = int(df["seed"].nunique())
    # band-average savings among bands where router keeps ≥greedy−5pp satisfaction
    keep = agg[agg["router_minus_greedy_sat"] >= -5.0]
    avg_save = float(keep["save_pct"].mean()) if len(keep) else float("nan")
    L = ["# 260716_M4_라우터.md — horizon 라우터 통일 프로토콜 재평가 (리뷰 M4·R3-W2)\n",
         f"> exp_d5_30_router.py({ns}시드·통일 12band). 라우터=warm-start 특징→P(random실패) 로지스틱→실패예측시 greedy.",
         "> 비용: random=1, greedy=greedy_k. 절감%=1−router_cost/greedy_cost.\n",
         "| band | random | greedy | router | oracle | router−greedy(sat) | 절감% |",
         "|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        L.append(f"| {r['band']} | {r['random_sat']:.1f} | {r['greedy_sat']:.1f} | {r['router_sat']:.1f} | "
                 f"{r['oracle_sat']:.1f} | {r['router_minus_greedy_sat']:+.1f} | {r['save_pct']:.0f}% |")
    L.append(f"\n★**결론**: 통일 {ns}시드 프로토콜에서 라우터가 greedy 만족률을 유지(router−greedy ≥ −5pp)하는 band에서 "
             f"**평균 비용 절감 ~{avg_save:.0f}%**. 구 프로토콜의 82∼91%를 통일 프로토콜 수치로 대체(R3-W2). "
             f"summary=`results/exp_d5_30_{tag}_summary.csv`.\n")
    (Path(__file__).parent/"260716_M4_라우터.md").write_text("\n".join(L), encoding="utf-8")
    log.info("\n"+"="*80); log.info(f"exp-d5-30 router ({ns} seeds, unified 12band)"); log.info("="*80)
    for _, r in agg.iterrows():
        log.info(f"  {r['band']:<7} rand={r['random_sat']:>5.1f} greedy={r['greedy_sat']:>5.1f} "
                 f"router={r['router_sat']:>5.1f} save={r['save_pct']:>3.0f}% (r−g {r['router_minus_greedy_sat']:+.1f})")
    log.info(f"  → keep-band 평균 절감 ~{avg_save:.0f}%. wrote 260716_M4_라우터.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--train", type=int, default=80)
    ap.add_argument("--test", type=int, default=40); ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="uni")
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global BANDS
    if a.smoke:
        BANDS = ["u1.0", "u0.6", "u0.4"]; log.info(f"SMOKE device={d0.DEV}")
        run(0, 10, 8, 4, "smoke", T=20); aggregate("smoke"); return
    if a.aggregate and a.seed < 0:
        aggregate(a.tag); return
    log.info(f"device={d0.DEV} seed={a.seed} bands={len(BANDS)} T={a.T}")
    run(a.seed, a.train, a.test, a.greedy_k, a.tag, T=a.T)
    if a.aggregate: aggregate(a.tag)


if __name__ == "__main__":
    main()
