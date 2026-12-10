"""
exp_d5_42_pareto.py — ★EXP-R4: 참-평가예산(oracle calls) 맞춘 Pareto (대체 vs 배분개선).

비판(R4): 라우팅/학습이 greedy를 **대체**하진 못해도, **고정된 참-지표 평가예산을 더 잘 배분**하면 유용할 수 있다.
⟹ x축=oracle calls(참 residual 평가 횟수), y축=만족률로 Pareto를 그려 **동일 예산서 어느 방법이 위에 있나** 본다.

방법(예산 노브):
  - random: 스텝당 0 oracle(무작위) — 하한.
  - greedy(greedy_k): 스텝당 greedy_k개 후보를 참-평가 → oracle = greedy_k × (도달스텝 or T).
  - beam(bw·ke): 스텝당 bw×ke 참-평가 → oracle = bw×ke × depth.
  - value_fiedler(value_k): 학습 value로 1-step argmin(스텝당 value_k 참-평가) — "학습 안내" 점.
핵심 질문: value(학습)가 greedy/beam Pareto **위**에 있으면 배분개선(학습 유용). 겹치거나 아래면 배분개선도 없음
(ΔR²0.009=참-지표 없이는 후보 변별 불가 → 예상: 배분개선 없음, 대체 불가와 정합).

재사용: d4_tightband.run_traj/sat_traj(궤적·band 채점), UNI.build_roller(value 학습). 산출: exp_d5_42_pareto.csv + 260718_R4_pareto.md.
Usage:
    python exp_d5_42_pareto.py --smoke
    python exp_d5_42_pareto.py --n-eval 12 --seeds 2 --band u0.4 --tag r4
"""
import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import exp30_ablation as base, d0_common as d0
import exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
import exp_d5_13_unified_benchmark as UNI
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-42")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)


def _steps_to_sat(traj, band):
    """궤적서 band 최초 도달 스텝(0-idx). 미도달이면 len(traj)-1(전 budget 소진)."""
    for i, r in enumerate(traj):
        if TB.sat_band(r, band): return i
    return len(traj) - 1


def _greedy_point(especs, band, greedy_k, T, seed):
    """greedy(greedy_k) 궤적 → (mean oracle, sat%). oracle=greedy_k×도달스텝(미도달=greedy_k×T)."""
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    sat = 0; orc = []
    for ti, sp in enumerate(especs):
        traj = TB.run_traj("greedy", sp, cfg, 7000 + seed + ti, greedy_k=greedy_k)
        s = TB.sat_traj(traj, band); sat += int(s)
        orc.append(greedy_k * _steps_to_sat(traj, band))
    return float(np.mean(orc)), round(100 * sat / len(especs), 1)


def _random_point(especs, band, T, seed):
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    sat = sum(TB.sat_traj(TB.run_traj("random", sp, cfg, 7000 + seed + ti), band) for ti, sp in enumerate(especs))
    return 0.0, round(100 * sat / len(especs), 1)                      # random = 0 oracle


def _value_point(especs, ttargets, band_name, value_k, T, seed):
    """value_fiedler(value_k) — 학습 후 1-step argmin(스텝당 value_k 참-평가). oracle=value_k×도달스텝."""
    holder = [None]
    roller = UNI.build_roller("value_fiedler", holder, ttargets, seed, 200, 8, T)   # 학습 포함
    band = TB.BAND_DEFS[band_name]; sat = 0; orc = []
    for ti, sp in enumerate(especs):
        traj = roller(sp, 7000 + seed + ti)
        sat += int(TB.sat_traj(traj, band)); orc.append(value_k * _steps_to_sat(traj, band))
    return float(np.mean(orc)), round(100 * sat / len(especs), 1)


def run(n_eval, seeds, band_name, greedy_ks, value_ks, T, tag, smoke=False):
    t0 = time.time(); band = TB.BAND_DEFS[band_name]; rows = []
    for seed in range(seeds):
        etargets = e37.sample_targets(n_eval, seed=7000 + seed)
        ttargets = e37.sample_targets(max(8, n_eval), seed=1000 + seed)
        especs = [base.make_spec(t) for t in etargets]
        # random 하한
        o, s = _random_point(especs, band, T, seed); rows.append(dict(seed=seed, method="random", knob=0, oracle=o, sat=s))
        log.info(f"[s{seed}] random oracle={o:.0f} sat={s} ({time.time()-t0:.0f}s)")
        # greedy Pareto
        for gk in greedy_ks:
            o, s = _greedy_point(especs, band, gk, T, seed)
            rows.append(dict(seed=seed, method="greedy", knob=gk, oracle=o, sat=s))
            log.info(f"[s{seed}] greedy_k={gk} oracle={o:.0f} sat={s} ({time.time()-t0:.0f}s)")
        # value_fiedler 점(들)
        for vk in value_ks:
            o, s = _value_point(especs, ttargets, band_name, vk, T, seed)
            rows.append(dict(seed=seed, method="value_fiedler", knob=vk, oracle=o, sat=s))
            log.info(f"[s{seed}] value_k={vk} oracle={o:.0f} sat={s} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows); df.to_csv(R / f"exp_d5_42_{tag}.csv", index=False)
    _write_md(df, band_name, seeds, tag, time.time()-t0)
    return df


def _write_md(df, band_name, seeds, tag, secs):
    agg = df.groupby(["method", "knob"]).agg(oracle=("oracle", "mean"), sat=("sat", "mean")).round(1).reset_index()
    L = [f"# 260718_R4_pareto.md — 참-평가예산(oracle) 맞춘 Pareto @{band_name} (EXP-R4)\n",
         f"> exp_d5_42_pareto.py({seeds}seed·{secs:.0f}s). x=oracle calls(참 residual 평가), y=만족률. 대체 vs 배분개선 검증.\n",
         "## Pareto 점 (method·knob → oracle·sat, 시드평균)",
         "| method | knob | 평균 oracle | 만족률% |", "|---|---|---|---|"]
    for _, r in agg.sort_values(["method", "oracle"]).iterrows():
        L.append(f"| {r['method']} | {int(r['knob'])} | {r['oracle']:.0f} | {r['sat']:.1f} |")
    # 배분개선 판정: value 점이 같은 oracle의 greedy보다 sat 높나
    gd = agg[agg["method"] == "greedy"].sort_values("oracle")
    vpts = agg[agg["method"] == "value_fiedler"]
    verdict_lines = []
    for _, v in vpts.iterrows():
        near = gd.iloc[(gd["oracle"] - v["oracle"]).abs().argsort()[:1]]
        if len(near):
            g = near.iloc[0]
            verdict_lines.append(f"value_k={int(v['knob'])}(oracle {v['oracle']:.0f}, sat {v['sat']:.1f}) vs greedy≈oracle {g['oracle']:.0f}(sat {g['sat']:.1f}) → "
                                 + ("**value 위(배분개선?)**" if v["sat"] > g["sat"] + 3 else "value ≤ greedy(배분개선 없음)"))
    L.append("\n## 배분개선 판정 (value vs 동일-oracle greedy)")
    L += [f"- {ln}" for ln in verdict_lines]
    L.append(f"\n★**결론**: value(학습 안내)가 동일 oracle예산의 greedy Pareto를 **넘지 못하면** → 학습은 greedy를 대체도 "
             "**배분개선도 못함**(ΔR²0.009=참-지표 없이 후보 변별 불가와 정합). 넘으면 → '대체는 못해도 배분은 개선'이라는 "
             f"새 positive. raw=`results/exp_d5_42_{tag}.csv`.\n")
    (Path(__file__).parent/"260718_R4_pareto.md").write_text("\n".join(L), encoding="utf-8")
    log.info("wrote 260718_R4_pareto.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=12); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--band", type=str, default="u0.4")
    ap.add_argument("--greedy-ks", type=str, default="2,4,8,16,32"); ap.add_argument("--value-ks", type=str, default="8")
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="r4")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    gks = [int(x) for x in a.greedy_ks.split(",") if x]; vks = [int(x) for x in a.value_ks.split(",") if x]
    if a.smoke:
        log.info("SMOKE: n_eval=3, seeds=1, band=u0.6, greedy_ks=2,8, value_ks=8, T=15")
        run(3, 1, "u0.6", [2, 8], [8], 15, "smoke", smoke=True); return
    log.info(f"R4 pareto: n_eval={a.n_eval} seeds={a.seeds} band={a.band} greedy_ks={gks} value_ks={vks}")
    run(a.n_eval, a.seeds, a.band, gks, vks, a.T, a.tag)


if __name__ == "__main__":
    main()
