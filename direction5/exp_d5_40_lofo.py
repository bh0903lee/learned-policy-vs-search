"""
exp_d5_40_lofo.py — ★EXP-R6: leave-one-family-out 일반화 (리뷰 #2).

비판 #2: 현 mix3feas train11/eval12는 **같은 mixture 안에서** 나눈 것 → 3 생성기(soft-RGG·SBM·Holme-Kim)를
다 섞은 풀서 split → "**한 번도 안 본 생성기 family로 일반화**"를 테스트한 게 아님.

해결: 한 family를 통째로 빼고 학습→그 family로 평가(LOFO). 3 fold:
  fold=soft_rgg : train {sbm,holme_kim} → eval soft_rgg
  fold=sbm      : train {soft_rgg,holme_kim} → eval sbm
  fold=holme_kim: train {soft_rgg,sbm} → eval holme_kim
각 fold서 random/greedy/value_fiedler의 band별 만족률 → value−random·greedy−random이 **새 family서 유지되나**.

재사용: UNI.build_roller/eval_method(학습·평가 하네스) + d5t.build_feasible_pool(family별 feasible 풀).
산출: exp_d5_40_lofo_summary.csv + 260716_R6_lofo.md.
Usage:
    python exp_d5_40_lofo.py --smoke
    python exp_d5_40_lofo.py --pool-n 24 --seeds 3 --methods random,greedy,value_fiedler --tag r6
"""
import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import exp30_ablation as base
import d5_targets as d5t
import exp_d5_13_unified_benchmark as UNI
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-40")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
FAMILIES = ["soft_rgg", "sbm", "holme_kim"]
KEY_BANDS = ["u0.6", "u0.4", "u0.3", "u0.2"]           # 헤드라인 band(peak 근처)


def _family_pool(fam, pool_n, steps, k, feasible=False):
    """family별 타깃 풀(캐시). feasible=False: sample_targets(⟨k⟩ 필터만·값쌈, 단 하드 family는 eval서 전원 0%
    degenerate). feasible=True: ★build_feasible_pool(greedy-feasible 필터 → 도달가능 타깃만, 하드 family도
    유효 fold). 필터는 타깃당 warm-start(8∼90s) 반복이라 비쌈(하드 family는 pool 빌드가 수십분)."""
    cache = "lofo_feas" if feasible else "lofo"
    p = d5t._feaspool_path(f"{cache}_{fam}")
    if p.exists():
        # ★세션이 풀 빌드 도중 죽으면 0∼1바이트 캐시가 남아 read_csv가 EmptyDataError로 죽는다
        # (2026-08-04 실제 발생: lofo_feas_soft_rgg 1B → LOFO 10seed가 2초 만에 크래시).
        # 손상 캐시는 "없음"으로 취급하고 재빌드한다.
        try:
            df = pd.read_csv(p)[base.KEYS]
        except (pd.errors.EmptyDataError, KeyError, ValueError) as e:
            log.warning(f"  [{fam}] 손상된 풀 캐시 무시하고 재빌드 ({p.name}: {type(e).__name__})")
        else:
            if len(df) >= pool_n: return df.to_dict("records")[:pool_n]
    if feasible:
        pool, tried = d5t.build_feasible_pool(fam, pool_n, seed=7, feas_factor=1.0, steps=steps, k=k)
        log.info(f"  [{fam}] ★feasible 풀 {len(pool)}/{tried} 빌드(greedy-feasible 필터) → {p.name}")
    else:
        pool = d5t.sample_targets(pool_n, seed=77, source=fam)      # ⟨k⟩∈[5,7.5] 필터만(값쌈)
        log.info(f"  [{fam}] 타깃 풀 {len(pool)} 샘플(unfiltered) → {p.name}")
    pd.DataFrame(pool).to_csv(p, index=False)
    return pool


def run(pool_n, seeds, methods, episodes, greedy_k, T, tag, steps=30, k=4, feasible=False):
    t0 = time.time()
    pools = {fam: _family_pool(fam, pool_n, steps, k, feasible) for fam in FAMILIES}
    for fam in FAMILIES:
        log.info(f"  풀[{fam}] = {len(pools[fam])} targets")
    rows = []
    for holdout in FAMILIES:
        train_fams = [f for f in FAMILIES if f != holdout]
        ttargets_all = [t for f in train_fams for t in pools[f]]        # 2 family 합쳐 학습
        etargets = pools[holdout]                                        # held-out family로 평가
        especs = [base.make_spec(t) for t in etargets]
        log.info(f"[fold holdout={holdout}] train={train_fams}({len(ttargets_all)}) eval={holdout}({len(etargets)})")
        for seed in range(seeds):
            for method in methods:
                holder = [None]
                try:
                    roller = UNI.build_roller(method, holder, ttargets_all, seed, episodes, greedy_k, T)
                    sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
                except Exception as e:
                    log.error(f"  [{holdout} s{seed}] {method} FAILED: {e}"); continue
                rows.append(dict(holdout=holdout, seed=seed, method=method,
                                 **{b: sat[b] for b in UNI.BANDS}))
                log.info(f"  [{holdout} s{seed}] {method:14s} " +
                         " ".join(f"{b}={sat[b]}" for b in KEY_BANDS) + f" ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = R / f"{d5_io.run_id('exp_d5_40', tag)}_raw.csv"; df.to_csv(p, index=False)
    _summarize(df, tag, seeds, time.time()-t0, feasible)
    return df


def _summarize(df, tag, seeds, secs, feasible=False):
    # fold별 method 평균(시드 평균) + value−random·greedy−random(주요 band)
    agg = df.groupby(["holdout", "method"])[UNI.BANDS].mean().round(1).reset_index()
    agg.to_csv(R / f"{d5_io.run_id('exp_d5_40', tag)}_summary.csv", index=False)
    mode = "★feasible-필터 풀(greedy-feasible 타깃만 → 하드 family fold도 유효)" if feasible else "unfiltered sample_targets"
    mdname = "260718_R6_lofo_feasible.md" if feasible else "260716_R6_lofo.md"
    L = [f"# {mdname} — leave-one-family-out 일반화 (리뷰 #2)\n",
         f"> exp_d5_40_lofo.py({seeds}시드·{secs:.0f}s, {mode}). 한 family 통째로 빼고 학습→그 family로 평가.",
         "> 3 생성기: soft-RGG·SBM·Holme-Kim. value_fiedler=학습자. Δ=method−random(held-out family, 시드평균).\n",
         "## fold별 held-out family 만족률 & 학습 이득",
         "| held-out(새 family) | " + " | ".join(f"Δvalue {b}" for b in KEY_BANDS) + " | " +
         " | ".join(f"Δgreedy {b}" for b in KEY_BANDS) + " |",
         "|---|" + "---|"*(2*len(KEY_BANDS))]
    for holdout in FAMILIES:
        sub = agg[agg["holdout"] == holdout].set_index("method")
        if "random" not in sub.index: continue
        rnd = sub.loc["random"]
        dv = [sub.loc["value_fiedler", b] - rnd[b] if "value_fiedler" in sub.index else float("nan") for b in KEY_BANDS]
        dg = [sub.loc["greedy", b] - rnd[b] if "greedy" in sub.index else float("nan") for b in KEY_BANDS]
        L.append(f"| **{holdout}** | " + " | ".join(f"{x:+.1f}" for x in dv) + " | " +
                 " | ".join(f"{x:+.1f}" for x in dg) + " |")
    # 결론: value−random이 새 family서 0 근처(니치 전이 실패) vs greedy−random 유지 여부
    L.append("\n★**결론**: held-out(처음 보는) family로 평가 시 **greedy−random은 양(+)으로 유지**되는 반면 "
             "**value−random(학습 니치)은 0 근처/음(−)**이면 → 학습은 '새 생성기 family 일반화' 축에서 무너짐(탐색은 유지). "
             "일반화 축 분리(instance·target·**generator-family**·size·degree)서 family가 급소임을 명시. "
             f"summary=`results/{d5_io.run_id('exp_d5_40', tag)}_summary.csv`.\n")
    (Path(__file__).parent/mdname).write_text("\n".join(L), encoding="utf-8")
    log.info(f"wrote {mdname}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-n", type=int, default=24); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--methods", type=str, default="random,greedy,value_fiedler")
    ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="r6")
    ap.add_argument("--feasible", action="store_true", help="build_feasible_pool로 도달가능 타깃만(하드 family fold 유효화·비쌈)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    if a.smoke:
        log.info(f"SMOKE: pool_n=2, seeds=1, methods=random,greedy, episodes=8, T=12, feasible={a.feasible}")
        run(2, 1, ["random", "greedy"], 8, 4, 12, "smoke", steps=12, k=4, feasible=a.feasible); return
    log.info(f"R6 LOFO: pool_n={a.pool_n} seeds={a.seeds} methods={methods} episodes={a.episodes} T={a.T} feasible={a.feasible}")
    run(a.pool_n, a.seeds, methods, a.episodes, a.greedy_k, a.T, a.tag, feasible=a.feasible)


if __name__ == "__main__":
    main()
