"""
exp_d5_47 — 지표 개수 축소(5→1) × 조성 amortizability 지도 (14_지표개수_amortizability계단_0720.md).

★목적: paper_v1의 "binding 지표 국소계산가능시만 니치"·"amortizable 경계" 주장을 31 subset 전수로 지도화.
    개수 k × killer(r) 유무에 따라 (니치=value−random)·(greedy 관계)·binding이 어떻게 변하나.

★masking 트릭: worst_scaled(res,band)=max_k|res_k|/factors_k. subset 밖 지표는 factors=1e9로 두면 max서 제외됨
    → greedy·value·beam 코드 수정 없이 subset-aware. (mask_band)
재사용: exp_d5_12(ABL: SUBSETS·random_traj·greedy_traj·sat_masked·subset_label), exp_d5_4(VAL: 값정책), d5_13(TRAIN_BAND/BANDS).

방법: random(subset-free 1궤적으로 전 subset 커버)·greedy(masked, ABL)·value_fiedler(masked value, VAL 마스크밴드)·(beam 옵션).
저장: subset별 CSV(멱등 재개) → aggregate. ★전체 31 subset × 12 band × 10 seed 전수(14_ md 1-3).

실행:
  smoke : PY exp_d5_47_metric_count.py --smoke
  run   : PY exp_d5_47_metric_count.py --seed 0 --subset-ids all --episodes 150 --tag mc   (or --subset-ids "0 1 2")
  agg   : PY exp_d5_47_metric_count.py --aggregate --tag mc
"""
import argparse, glob, logging, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import d0_common as d0
import d5_io
import d5_targets as dtg
import exp_d5_12_subset_ablation as ABL          # SUBSETS·random_traj·greedy_traj·sat_masked·subset_label·get_band·HARD
import exp_d5_4_value_policy as VAL               # 값정책(masked via masked band)

log = logging.getLogger("d5_47")
EXP = "exp_d5_47"
BANDS = ABL.BANDS
SUBSETS = ABL.SUBSETS                              # 31개
TRAIN_BAND = "u0.3"
TARGET_SOURCE = ABL.TARGET_SOURCE
METRIC_NAMES = ["C", "L", "Q", "lam2", "r"]        # 인덱스 0..4 = base.KEYS 순서


def mask_band(band, subset):
    """subset 밖 지표의 factor를 1e9로 → worst_scaled의 max에서 제외(subset-aware)."""
    factors, crit = band
    f = np.array(factors, np.float32).copy()
    for k in range(5):
        if k not in subset:
            f[k] = 1e9
    return (f, crit)


def run(seed, subset_ids, train_targets, eval_targets, episodes, greedy_k, T, tag, do_beam=False):
    cfg = d0.D0Config(encoder="gcn", pe="fiedler"); cfg.T = T
    ABL._CAND = cfg.cand_cfg()                     # ABL.random_traj가 쓰는 전역
    ttargets = dtg.sample_targets(train_targets, 1000 + seed, source=TARGET_SOURCE)
    etargets = dtg.sample_targets(eval_targets, 7000 + seed, source=TARGET_SOURCE)
    especs = [base.make_spec(t) for t in etargets]
    # random(subset-free) 1회 계산 → 전 subset 재사용
    rand_trajs = [ABL.random_traj(sp, 7000 + seed + ti, T) for ti, sp in enumerate(especs)]
    t0 = time.time()
    for sid in subset_ids:
        outp = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}_sub{sid}.csv"
        if outp.exists():                          # ★멱등 재개: 이미 완료된 subset 스킵
            log.info(f"[seed{seed} sub{sid}] 이미 완료 → 스킵"); continue
        S = SUBSETS[sid]
        # value_fiedler: masked train band으로 학습 → masked value 롤아웃
        mtb = mask_band(ABL.get_band(TRAIN_BAND), S)
        data = VAL.collect(mtb, ttargets, seed, cfg, depth=3, b=4, k_expand=6, rollouts=2, rollout_len=10, value_k=6)
        net = VAL.train_value(cfg, data, max(episodes * 4, 400), seed)
        value_trajs = [VAL.value_traj(net, sp, cfg, 7000 + seed + ti, mtb, value_k=6) for ti, sp in enumerate(especs)]
        greedy_trajs = [ABL.greedy_traj(sp, 7000 + seed + ti, T, S, greedy_k) for ti, sp in enumerate(especs)]
        rows = []
        for b in BANDS:
            factors = ABL.get_band(b)[0]
            r_sat = np.mean([ABL.sat_masked(tr, factors, S) for tr in rand_trajs])
            g_sat = np.mean([ABL.sat_masked(tr, factors, S) for tr in greedy_trajs])
            v_sat = np.mean([ABL.sat_masked(tr, factors, S) for tr in value_trajs])
            row = {**d5_io.meta_cols(EXP, tag, seed, band=b, subset_id=sid, subset=ABL.subset_label(S),
                                     k=len(S), has_r=int(4 in S), has_hard=int(bool(set(S) & ABL.HARD)),
                                     episodes=episodes, greedy_k=greedy_k, T=T, eval_targets=eval_targets),
                   "random": round(100 * r_sat, 1), "greedy": round(100 * g_sat, 1),
                   "value_fiedler": round(100 * v_sat, 1)}
            if do_beam:
                import exp_d5_1_beam as B
                mb = mask_band(ABL.get_band(b), S)
                bm = np.mean([B.beam_plan(sp, mb, T, 4, 6, 7000 + seed + ti) for ti, sp in enumerate(especs)])
                row["beam"] = round(100 * bm, 1)
            rows.append(row)
        pd.DataFrame(rows).to_csv(outp, index=False)
        log.info(f"[seed{seed} sub{sid+1}/{len(SUBSETS)} {ABL.subset_label(S)} k={len(S)} r={'in' if 4 in S else 'out'}] "
                 f"wrote ({time.time()-t0:.0f}s)")
    log.info(f"seed{seed} subset_ids {subset_ids[0]}..{subset_ids[-1]} DONE ({time.time()-t0:.0f}s)")


def aggregate(tag="mc"):
    files = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*_sub*.csv")))
    if not files:
        print("[aggregate] no per-subset files"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    # subset × band 평균(시드 평균) + niche
    g = raw.groupby(["subset_id", "subset", "k", "has_r", "band"], as_index=False).agg(
        random=("random", "mean"), greedy=("greedy", "mean"), value_fiedler=("value_fiedler", "mean"),
        n_seed=("seed", "nunique"))
    g["niche"] = g["value_fiedler"] - g["random"]
    g["gap"] = g["greedy"] - g["random"]
    for c in ("random", "greedy", "value_fiedler", "niche", "gap"):
        g[c] = g[c].round(1)
    g = g.sort_values(["k", "has_r", "subset_id", "band"]).reset_index(drop=True)
    g.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    done = raw.groupby("seed")["subset_id"].nunique()
    print(f"[aggregate] {raw['subset_id'].nunique()}/31 subsets, seeds={list(done.index)} "
          f"(subsets/seed={dict(done)}), {len(g)} subset×band rows")
    return g


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset-ids", type=str, default="all")
    ap.add_argument("--train-targets", type=int, default=12)
    ap.add_argument("--eval-targets", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--tag", type=str, default="mc")
    ap.add_argument("--beam", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: seed0, subsets [0(single C), 4(single r), 30(all5)], ep8, targets 2/2, T15")
        run(0, [0, 4, 30], train_targets=2, eval_targets=2, episodes=8, greedy_k=4, T=15, tag="smoke")
        g = aggregate("smoke")
        assert g is not None and len(g) > 0, "smoke produced no summary"
        log.info("SMOKE OK"); return
    ids = list(range(len(SUBSETS))) if a.subset_ids == "all" else [int(x) for x in a.subset_ids.split()]
    run(a.seed, ids, a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag, do_beam=a.beam)


if __name__ == "__main__":
    main()
