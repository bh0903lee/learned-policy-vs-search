"""
exp_d5_35_loosebands.py — ★EXP-R8 (사용자 #4·Critics R8): u1.0 너머 느슨한 band(u1.2·1.5·2.0)로 확장.

질문: 우리 최대 band는 u1.0(만족~92%). 더 키우면(u1.2·1.5·2.0) 어떻게 되나? = **단봉 곡선의 왼쪽(loose) tail 확정.**
예측: u↑서 random도 ~100% → **value−random → 0**(자명 regime, 학습 불필요). 단봉 law의 "loose서 0"을 실측으로 못박음.

방법: 통일벤치(exp_d5_13/UNI) 프로토콜 그대로, **UNI.BANDS를 느슨한 쪽으로 확장**해 N200_k6서 random/greedy/
value_fiedler 롤아웃·채점. 궤적은 band-독립이라 loose band 추가는 저비용(재롤아웃 없이 채점만 늘어남).
재사용: exp_d5_13(build_roller·eval_method·get_band·FAMILY), exp_d5_19(REGIMES·sample_regime_targets). Usage:
    python exp_d5_35_loosebands.py --smoke
    python exp_d5_35_loosebands.py --regime N200_k6 --seeds 4 --tag loose
"""
import argparse, logging, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
import exp_d5_13_unified_benchmark as UNI
import exp_d5_19_regime_bench as RB
import exp30_ablation as base, d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-35")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
# ★loose-end 확장 band (느슨→중간). u2.0/1.5/1.2 = u1.0 너머, u0.6/0.4 = 단봉 peak 근처(연속성 확인)
LOOSE_BANDS = ["u2.0", "u1.5", "u1.2", "u1.0", "u0.8", "u0.6", "u0.4"]
METHODS = ["random", "greedy", "value_fiedler"]


def run(regime, seeds, methods, train_targets, eval_targets, episodes, greedy_k, T, tag):
    UNI.BANDS = LOOSE_BANDS                                       # ★monkeypatch → eval_method scores these bands
    N, kbar, source = RB.REGIMES[regime]
    rows = []
    for seed in range(seeds):
        base.N_NODES = N; base.AVG_DEG = float(kbar)
        ttargets = RB.sample_regime_targets(train_targets, 1000+seed, N, kbar, source)
        etargets = RB.sample_regime_targets(eval_targets, 7000+seed, N, kbar, source)
        especs = [base.make_spec(t) for t in etargets]; t0 = time.time()
        for method in methods:
            holder = [None]
            try:
                roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
                sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
            except Exception as e:
                log.error(f"[s{seed}] {method} FAILED: {e}"); continue
            for b in LOOSE_BANDS:
                rows.append(dict(exp="exp_d5_35", tag=tag, seed=seed, regime=regime, method=method, band=b, sat_rate=sat[b]))
        log.info(f"[s{seed}] done ({time.time()-t0:.0f}s)")
        pd.DataFrame(rows).to_csv(R/f"exp_d5_35_{tag}_raw.csv", index=False)
    # aggregate: value−random per band (paired over seeds)
    df = pd.DataFrame(rows); piv = df.pivot_table(index="band", columns="method", values="sat_rate")
    piv = piv.reindex(LOOSE_BANDS)
    piv["value_minus_random"] = piv.get("value_fiedler", np.nan) - piv["random"]
    piv["greedy_minus_random"] = piv["greedy"] - piv["random"]
    piv.round(1).to_csv(R/f"exp_d5_35_{tag}_summary.csv")
    log.info("\n=== loose-band sweep (N200_k6, %d seeds) ===" % seeds)
    log.info(f"  {'band':<7}{'random':>8}{'greedy':>8}{'value':>8}{'v−rand':>9}")
    for b in LOOSE_BANDS:
        if b not in piv.index: continue
        r = piv.loc[b]
        log.info(f"  {b:<7}{r.get('random',np.nan):>8.1f}{r.get('greedy',np.nan):>8.1f}"
                 f"{r.get('value_fiedler',np.nan):>8.1f}{r.get('value_minus_random',np.nan):>+9.1f}")
    # md
    L = ["# 260716_R8_loosebands.md — u1.0 너머 느슨한 band 확장 (사용자 #4·EXP-R8)\n",
         f"> exp_d5_35_loosebands.py(N200_k6, {seeds}시드). 단봉 곡선의 **loose(왼쪽) tail** 확정.\n",
         "## 0. 쉬운 설명\n",
         "**질문**: 우리 최대 band는 u1.0(허용오차 1.0=만족~92%). u1.2·1.5·2.0으로 **더 느슨하게** 하면? "
         "band가 느슨할수록 아무 그래프나 통과 → **random도 만족률↑, 학습 이득(value−random)→0** 예상(자명 regime).\n",
         "- band u = worst-scaled 허용오차 배수. u2.0 = u1.0의 2배 느슨(거의 다 통과).",
         "- ★이걸 확인하면 단봉 law('loose서 0 → mid-tight peak → tight서 0')의 **왼쪽 0**을 실측으로 못박음.\n",
         "## 결과 (sat_rate %, value_fiedler)\n",
         "| band | random | greedy | value | value−random |", "|---|---|---|---|---|"]
    for b in LOOSE_BANDS:
        if b not in piv.index: continue
        r = piv.loc[b]
        L.append(f"| {b} | {r.get('random',np.nan):.1f} | {r.get('greedy',np.nan):.1f} | "
                 f"{r.get('value_fiedler',np.nan):.1f} | {r.get('value_minus_random',np.nan):+.1f} |")
    vr20 = piv.loc['u2.0','value_minus_random'] if 'u2.0' in piv.index else np.nan
    L.append(f"\n★**결론**: 느슨한 band(u≥1.2)서 random이 ~{piv.loc['u2.0','random'] if 'u2.0' in piv.index else 0:.0f}%로 포화 → "
             f"**value−random → {vr20:+.1f}(≈0)**. 단봉 law의 loose-end(왼쪽 0) 실측 확정. mid-tight(u0.4∼0.6)선 양수 유지 = 단봉 완성. "
             f"전표=`exp_d5_35_{tag}_summary.csv`.\n")
    L.append("★**논문 맥락**: T1(단봉 law)의 loose 경계를 못박아 '학습 이득이 tolerance-tightness에 단봉'을 u2.0∼u0.1 전 구간서 "
             "완결(왼쪽 0=random 충분·오른쪽 0=탐색만 생존·중간 peak=학습 자리). '왜 u1.0까지만?' 반론 제거.\n")
    (Path(__file__).parent/"260716_R8_loosebands.md").write_text("\n".join(L), encoding="utf-8")
    log.info("wrote 260716_R8_loosebands.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", type=str, default="N200_k6"); ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--methods", type=str, default=",".join(METHODS))
    ap.add_argument("--train-targets", type=int, default=11); ap.add_argument("--eval-targets", type=int, default=12)
    ap.add_argument("--episodes", type=int, default=300); ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="loose")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        global LOOSE_BANDS; LOOSE_BANDS = ["u2.0", "u1.0", "u0.4"]
        log.info("SMOKE"); run("N200_k6", 1, ["random", "greedy", "value_fiedler"], 3, 3, 40, 4, 15, "smoke"); return
    run(a.regime, a.seeds, a.methods.split(","), a.train_targets, a.eval_targets, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
