"""
exp_d5_63_spectight.py — ★X4a (모의리뷰2 R1·R3): criterion 반례 셀(spec_tight u0.4 니치) 시드 10→20 재검.

리뷰: binding-locality criterion("binding 제약이 국소 계산 가능할 때만 학습 니치")의 반례가 우리 표에
있다 — tab:tol에서 λ₂(비국소!)를 조이면(spec_tight) u0.4 니치 +14.2±5.1(p=0.022, 10seed). 이 셀 하나만
시드 10..19를 추가해 20시드 paired로 재검: 사라지면 "12밴드×5프로파일 선택효과"로 종결, 재현되면
criterion을 가설로 강등하고 반례를 본문 정면 배치.

구현: exp_d5_38_toltune.run_seed를 tag=t34_10s 그대로 재사용(멱등: seed CSV 존재 시 스킵) —
  seeds 10..19 × profile spec_tight만 × methods random,greedy,value_fiedler, 기존 knob 동일
  (train 11·eval 12·episodes 200·greedy_k 8·T 60; 16_리뷰major_2to5_계획 §2.2 파라미터 통일).
  기존 0..9 seed 파일과 자연 병합 → 20시드 집계.

산출: --aggregate가 exp_d5_38.aggregate_seeds(t34_10s) 재실행(전 프로파일 niche_by_band 갱신; spec_tight만
  20시드) + spec_tight 20시드 paired 검정(u0.4 t·wilcoxon, 시드 전/후반 분해) → 260807_X4_spectight.md.
Usage:
    python exp_d5_63_spectight.py --smoke
    python exp_d5_63_spectight.py --seed 12          # 본실험 셀(멱등)
    python exp_d5_63_spectight.py --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import exp_d5_38_toltune as T34
import exp_d5_13_unified_benchmark as UNI
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-63")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
TAG = "t34_10s"                                                    # 기존 10seed run과 같은 tag → 자연 병합
METHODS = ["random", "greedy", "value_fiedler"]
KNOBS = dict(train_targets=11, eval_targets=12, episodes=200, greedy_k=8, T=60)   # t34_10s와 동일


def run_seed(seed, tag=TAG, knobs=KNOBS, methods=METHODS):
    """spec_tight 프로파일만 1 seed(멱등: exp_d5_38 run_seed가 seed CSV 존재 시 스킵)."""
    T34.run_seed(seed, ["spec_tight"], methods, knobs["train_targets"], knobs["eval_targets"],
                 knobs["episodes"], knobs["greedy_k"], knobs["T"], tag)


def _paired_stats(niche, band):
    from scipy import stats as st
    v = niche[band].dropna()
    if len(v) < 2 or v.std(ddof=1) == 0:
        return dict(n=len(v), mean=float(v.mean()) if len(v) else np.nan, se=0.0, p_t=1.0, p_w=1.0)
    t = st.ttest_1samp(v, 0.0)
    try:
        w = st.wilcoxon(v).pvalue
    except Exception:
        w = np.nan
    return dict(n=len(v), mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))),
                p_t=float(t.pvalue), p_w=float(w))


def aggregate(tag=TAG):
    fs = sorted(glob.glob(str(R / f"{d5_io.run_id('exp_d5_38', tag)}_seed*.csv")))
    if not fs:
        print(f"[aggregate] no seed files for tag={tag}"); return
    T34.aggregate_seeds(tag)                                       # 표준 산출물(raw/summary/niche_by_band) 갱신
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    sub = df[df["profile"] == "spec_tight"]
    pv = sub[sub.method == "value_fiedler"].set_index("seed")[UNI.BANDS]
    pr = sub[sub.method == "random"].set_index("seed")[UNI.BANDS]
    common = sorted(pv.index.intersection(pr.index))
    niche = pv.loc[common] - pr.loc[common]
    smoke = "smoke" in (tag or "")
    ns = len(common)
    rows = {b: _paired_stats(niche, b) for b in UNI.BANDS}
    old = niche.loc[[s for s in common if s < 10]] if not smoke else niche
    new = niche.loc[[s for s in common if s >= 10]]
    s4 = rows.get("u0.4", {})
    L = [f"# 260807_X4_spectight.md — spec_tight 니치 20시드 재검 (모의리뷰2 X4a, tag={tag})\n",
         f"> exp_d5_63_spectight.py: exp_d5_38_toltune.run_seed(tag={tag}) 재사용, seeds 10..19에 "
         f"spec_tight(λ₂ tol 0.03→0.015)만 추가 → 기존 0..9와 병합 {ns}시드 paired(value_fiedler−random). "
         f"knobs={KNOBS}. 문제의식: λ₂=비국소인데 니치 +14.2(p=0.022, 10seed) — criterion 반례인가.\n",
         "## spec_tight 니치(value−random) — 시드 paired, band별\n",
         "| band | n_seed | niche(pp) | SE | p(t) | p(wilcoxon) |", "|---|---|---|---|---|---|"]
    for b in UNI.BANDS:
        r = rows[b]
        star = " ★" if b == "u0.4" else ""
        L.append(f"| {b}{star} | {r['n']} | {r['mean']:+.1f} | {r['se']:.1f} | {r['p_t']:.3f} | {r['p_w']:.3f} |")
    if len(new):
        L += ["\n## 시드 전/후반 분해 (u0.4)\n",
              "| 시드군 | n | u0.4 니치 |", "|---|---|---|",
              f"| 0..9(구) | {len(old)} | {old['u0.4'].mean():+.1f}±{old['u0.4'].std(ddof=1)/max(np.sqrt(len(old)),1):.1f} |" if len(old) else "| 0..9(구) | 0 | — |",
              f"| 10..19(신) | {len(new)} | {new['u0.4'].mean():+.1f}±{new['u0.4'].std(ddof=1)/max(np.sqrt(len(new)),1):.1f} |"]
    if np.isfinite(s4.get("p_t", np.nan)):
        sig = s4["p_t"] < 0.05 and s4["mean"] > 0
        L += ["\n## 판정\n",
              (f"★**반례가 20시드서도 재현**(u0.4 {s4['mean']:+.1f}±{s4['se']:.1f}, p={s4['p_t']:.3f}) → "
               "binding-locality criterion을 '가설(hypothesis)'로 강등하고 spec_tight 반례를 본문 정면 배치. "
               "(밴드 선택효과 별도: 12밴드 중 u0.4 사전지정이므로 단일검정으로 판정)" if sig else
               f"★**반례 소멸**(u0.4 {s4['mean']:+.1f}±{s4['se']:.1f}, p={s4['p_t']:.3f}, 20시드) → "
               "10seed p=0.022는 12밴드×5프로파일 다중비교의 선택효과로 종결. criterion 서술 유지 + "
               "tab:tol 각주에 20시드 재검 결과 명시.")]
    L.append(f"\nraw=`results/{d5_io.run_id('exp_d5_38', tag)}_raw.csv`, "
             f"niche=`results/{d5_io.run_id('exp_d5_38', tag)}_niche_by_band.csv`.\n")
    name = "260807_X4_spectight" + ("_smoke" if smoke else "")
    out = (R / f"{name}.md") if smoke else (Path(__file__).parent / f"{name}.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"[aggregate] {tag}: {ns} paired seeds → wrote {out.name}; u0.4={s4}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", type=str, default="10-19", help="예: 10-19 또는 10,11,12")
    ap.add_argument("--tag", type=str, default=TAG)
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: tag=smoke_x4, seeds 0..1, spec_tight, 축소 knobs")
        for s in (0, 1):
            (R / f"{d5_io.run_id('exp_d5_38', 'smoke_x4')}_seed{s}.csv").unlink(missing_ok=True)
            T34.run_seed(s, ["spec_tight"], ["random", "value_fiedler"], 3, 3, 10, 4, 12, "smoke_x4")
        rows = aggregate("smoke_x4")
        assert rows is not None and np.isfinite(rows["u0.4"]["mean"])
        log.info("SMOKE OK"); return
    if a.seed is not None:
        run_seed(a.seed, a.tag); return
    seeds = (list(range(int(a.seeds.split("-")[0]), int(a.seeds.split("-")[1]) + 1))
             if "-" in a.seeds else [int(s) for s in a.seeds.split(",")])
    for s in seeds:
        run_seed(s, a.tag)


if __name__ == "__main__":
    main()
