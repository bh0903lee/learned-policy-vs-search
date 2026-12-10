"""
exp_d5_56_lofo_owndeg.py — ★M03: feasible-by-construction LOFO (자기-차수열 warm start).

리뷰 M03(순환/선택편향): 기존 LOFO(exp_d5_40)는 평가 타깃을 greedy probe로 feasibility-필터
(build_feasible_pool)해 뽑았다 → "greedy가 풀 수 있는 타깃"만 남겨 greedy에 유리한 선택 편향(순환) 지적.

해결(본 실험): held-out family 그래프의 **자기 차수열 D**로 warm-start한다. double-edge swap은 차수열을
정확히 보존하므로(Fosdick 2018; exp_d5_48 Stage1 havel-hakimi+swap = exact degrees), 그 그래프에서 읽은
5-metric 타깃은 **구성상 도달 가능**(원천 그래프 자체가 증인) → greedy 필터가 원천적으로 불필요.

설계:
  fold ∈ {soft_rgg, sbm, holme_kim}. fold별 풀 = held-out family에서 그래프 12개
  (연결·유한 metric만; ⟨k⟩ 필터 불필요 — 자기 차수열을 쓰므로), 타깃 벡터+차수열을
  results/exp_d5_56_pool_<fold>.csv에 고정(멱등).
  학습 = 나머지 두 family의 타깃 벡터로 value_fiedler(exp_d5_40 경로: UNI.build_roller, WS warm start,
  train band u0.3). 평가 = held-out 12타깃, warm start는 각 타깃의 자기 차수열
  (make_spec에 per-target degree_seq 주입 — exp_d5_48 mode-b의 DEGREE_SEQ 전역 대신 spec 단위 주입,
  타깃마다 N·D가 다르므로), random/greedy/value_fiedler 각 T=60, 12밴드 first-hitting.
  무결성: 평가 직전 eval seed(7000+seed+ti) 그대로 warm-start를 재구성해 차수열==원천 차수열을 assert.
  STAGE_CAPS(exp_d5_48)를 전 구간 균일 적용(heavy-tail 차수열 forward-sweep 폭주 방지, 일관 프로토콜).

멱등/샤딩(exp_d5_51 스타일): (fold,seed) 셀 CSV(exp_d5_56_<tag>_<fold>_seed{S}.csv) 존재 시 스킵;
--fold/--seed로 잡 단위 분해. --aggregate → raw/summary CSV + 260807_E2_lofo_owndeg.md
(fold별 greedy−random·value−random 밴드 표, seed-paired SE, exp_d5_40_r6_10s 대조 표).

Usage:
  smoke : PY exp_d5_56_lofo_owndeg.py --smoke
  cell  : OMP_NUM_THREADS=1 PY exp_d5_56_lofo_owndeg.py --fold sbm --seed 3 --tag owndeg
  all   : PY exp_d5_56_lofo_owndeg.py --fold all --seed -1 --seeds 10 --tag owndeg
  agg   : PY exp_d5_56_lofo_owndeg.py --aggregate --tag owndeg
★R8: 병렬 실행 시 OMP_NUM_THREADS=1·MKL_NUM_THREADS=1 필수.
"""
import argparse, glob, logging, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import d5_targets as d5t
import exp_d5_13_unified_benchmark as UNI
import d5_io

log = logging.getLogger("d5_56")
EXP = "exp_d5_56"
R = d5_io.RES
FAMILIES = ["soft_rgg", "sbm", "holme_kim"]
KEY_BANDS = ["u1.0", "u0.6", "u0.4", "u0.3", "u0.2"]     # 헤드라인 band(d5_40 대비 u1.0 추가: 도달성 헤드룸 확인)
KEYS = base.KEYS
# ★exp_d5_48과 동일한 forward-sweep 상한(heavy-tail 차수열이 stage4/6 max-iterations를 갈아먹는 것 방지).
# 학습(WS warm)·평가(own-deg warm) 전 구간 균일 적용 = 일관 프로토콜(d5_48 검증 관행).
STAGE_CAPS = {"stage2": {"max_iterations": 2000}, "stage3": {"max_iterations": 1500},
              "stage4": {"max_iterations": 600}, "stage5": {"max_iterations": 500},
              "stage6": {"max_iterations": 1500}}


def sigma_e2(seq):
    d = np.array(seq, float); w = d / d.sum(); mean = (w * d).sum()
    return float((w * (d - mean) ** 2).sum())


# ── fold별 풀: held-out family 그래프의 (타깃, 자기 차수열) — 멱등 CSV ─────────
def build_pool(fam, pool_n):
    """held-out family 그래프 pool_n개: 연결(_lcc 보장)·유한 metric만. ⟨k⟩/greedy-feasibility 필터 없음
    (자기 차수열 warm start → 구성상 도달 가능). 반환: [{'target':dict,'degseq':[int],...}]."""
    p = R / f"{EXP}_pool_{fam}.csv"
    if p.exists():
        try:
            df = pd.read_csv(p)
            assert len(df) >= pool_n and all(k in df.columns for k in KEYS + ["degseq"])
        except Exception as e:
            log.warning(f"  [{fam}] 손상/부족 풀 캐시 재빌드 ({p.name}: {type(e).__name__})")
        else:
            return _parse_pool(df, pool_n)
    gen = d5t._GEN[fam][0]
    rng = np.random.default_rng(5600 + FAMILIES.index(fam))
    rows, tried = [], 0
    while len(rows) < pool_n and tried < pool_n * 60:
        tried += 1
        try:
            G = gen(rng)
        except Exception:
            continue
        if G is None or G.number_of_nodes() < 30 or not nx.is_connected(G):
            continue
        t = d5t._target_from(G)                          # 유한 metric만(예: regular서 r 미정의 제외)
        if t is None:
            continue
        D = sorted((d for _, d in G.degree()), reverse=True)
        assert nx.is_graphical(D)                        # 실그래프 차수열 → 항상 참(안전망)
        rows.append(dict(fold=fam, idx=len(rows), N=len(D), kbar=round(2 * G.number_of_edges() / len(D), 3),
                         sigma_e2=round(sigma_e2(D), 3), **t, degseq="|".join(map(str, D))))
    if len(rows) < pool_n:
        raise RuntimeError(f"[{fam}] pool 부족: {len(rows)}/{pool_n} (tried {tried})")
    df = pd.DataFrame(rows); df.to_csv(p, index=False)
    log.info(f"  [{fam}] 풀 {len(df)}개 고정 → {p.name} (N {df.N.min()}–{df.N.max()}, "
             f"⟨k⟩ {df.kbar.min():.1f}–{df.kbar.max():.1f}, σe² {df.sigma_e2.min():.1f}–{df.sigma_e2.max():.1f})")
    return _parse_pool(df, pool_n)


def _parse_pool(df, pool_n):
    out = []
    for _, r in df.iloc[:pool_n].iterrows():
        out.append(dict(target={k: float(r[k]) for k in KEYS},
                        degseq=[int(x) for x in str(r["degseq"]).split("|")],
                        N=int(r["N"]), kbar=float(r["kbar"]), sigma_e2=float(r["sigma_e2"])))
    return out


# ── (fold, seed) 셀: 멱등 실행 ────────────────────────────────────────────────
def cell_path(tag, fold, seed):
    return R / f"{d5_io.run_id(EXP, tag)}_{fold}_seed{seed}.csv"


def make_espec(item):
    """자기-차수열 warm start spec: per-target degree_seq 주입(make_spec이 params서 pop),
    N·⟨k⟩도 타깃 원천 그래프 값으로 override(전역 N_NODES/AVG_DEG 비오염)."""
    D = item["degseq"]
    params = {**item["target"], "degree_seq": list(D)}
    return base.make_spec(params, n_nodes=len(D), avg_degree=float(np.mean(D)))


def assert_owndeg_warmstarts(especs, items, seed):
    """★feasible-by-construction의 전제 검증: 평가가 실제 쓰는 seed(7000+seed+ti, UNI.eval_method 관행)로
    warm-start를 재구성해, 전 stage(forward-sweep 포함) 통과 후에도 차수열이 원천 그래프와 정확히 일치함을 assert."""
    t0 = time.time()
    for ti, (sp, it) in enumerate(zip(especs, items)):
        env = base.SwapEnv(sp, forward_sweep=True)
        G0, _ = env.reset(7000 + seed + ti)
        ws = sorted((d for _, d in G0.degree()), reverse=True)
        src = sorted(it["degseq"], reverse=True)
        assert ws == src, (f"degree-seq mismatch @target{ti}: warm-start != source "
                           f"(N {len(ws)} vs {len(src)}, head {ws[:5]} vs {src[:5]})")
    log.info(f"  차수열 무결성 OK: {len(especs)} eval warm-starts == 원천 차수열 ({time.time()-t0:.0f}s)")


def run_cell(fold, seed, pools, methods, episodes, greedy_k, T, tag, n_eval=None, n_train_per_fam=None):
    out = cell_path(tag, fold, seed)
    if out.exists():
        log.info(f"[{fold} s{seed}] 이미 완료({out.name}) — 스킵"); return None
    base.STAGE_CFG = dict(STAGE_CAPS)                    # 균일 sweep 상한(학습·평가 공통)
    train_fams = [f for f in FAMILIES if f != fold]
    ttargets = [it["target"] for f in train_fams for it in pools[f][:n_train_per_fam]]
    items = pools[fold][:n_eval]
    especs = [make_espec(it) for it in items]
    d5_io.save_manifest(EXP, tag, dict(fold=fold, seed=seed, methods=methods, n_train=len(ttargets),
                                       n_eval=len(items), episodes=episodes, greedy_k=greedy_k, T=T,
                                       train_band=UNI.TRAIN_BAND, stage_caps=STAGE_CAPS,
                                       warmstart="own-degree (feasible-by-construction, M03)"))
    log.info(f"[fold={fold} s{seed}] train={train_fams}({len(ttargets)}) eval={fold}({len(items)}, own-deg warm)")
    assert_owndeg_warmstarts(especs, items, seed)
    rows, t0 = [], time.time()
    for method in methods:
        holder = [None]
        try:
            roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
            sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
        except Exception as e:
            log.error(f"  [{fold} s{seed}] {method} FAILED: {e}"); continue
        for b in UNI.BANDS:
            rows.append(dict(exp=EXP, tag=tag, fold=fold, seed=seed, method=method,
                             family_m=UNI.FAMILY[method], band=b, sat_rate=sat[b],
                             n_eval=len(items), n_train=len(ttargets), T=T, episodes=episodes,
                             greedy_k=greedy_k, git=d5_io.git_commit()))
        log.info(f"  [{fold} s{seed}] {method:14s} " +
                 " ".join(f"{b}={sat[b]}" for b in KEY_BANDS) + f" ({time.time()-t0:.0f}s)")
    if not rows:
        log.error(f"[{fold} s{seed}] 모든 method 실패 — CSV 미기록"); return None
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    log.info(f"wrote {out.name} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


# ── aggregate: raw/summary + md(paired SE, d5_40 대조) ────────────────────────
def _delta_str(g, method, band):
    """seed-paired Δ(method−random) 'x.x±y.y' (SE over seeds)."""
    piv = g[g.band == band].pivot_table(index="seed", columns="method", values="sat_rate")
    if method not in piv.columns or "random" not in piv.columns:
        return "—"
    d = (piv[method] - piv["random"]).dropna()
    if len(d) == 0:
        return "—"
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return f"{d.mean():+.1f}±{se:.1f}"


def _d40_delta(d40, holdout, method, band):
    sub = d40[d40["holdout"] == holdout].set_index("method")
    if method not in sub.index or "random" not in sub.index or band not in sub.columns:
        return "—"
    return f"{sub.loc[method, band] - sub.loc['random', band]:+.1f}"


def aggregate(tag):
    files = sorted(glob.glob(str(R / f"{d5_io.run_id(EXP, tag)}_*_seed*.csv")))
    files = [f for f in files if "_pool_" not in f]
    if not files:
        print(f"[aggregate] no cell files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(R / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for (fold, method, band), g in raw.groupby(["fold", "method", "band"]):
        per_seed = g.groupby("seed")["sat_rate"].mean()
        S = len(per_seed); sd = float(per_seed.std(ddof=1)) if S > 1 else 0.0
        out.append(dict(fold=fold, method=method, band=band, n_seeds=S,
                        sat_rate=round(float(per_seed.mean()), 1),
                        sat_rate_se=round(sd / math.sqrt(S), 1) if S > 1 else 0.0))
    summ = pd.DataFrame(out)
    summ["band"] = pd.Categorical(summ["band"], categories=UNI.BANDS, ordered=True)
    summ = summ.sort_values(["fold", "method", "band"]).reset_index(drop=True)
    summ.to_csv(R / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    n_seeds = raw.groupby("fold")["seed"].nunique().to_dict()
    print(f"[aggregate] {tag}: {len(files)} cells, folds×seeds={n_seeds}")

    mdname = f"260807_E2_lofo_owndeg{'_smoke' if tag == 'smoke' else ''}.md"
    L = [f"# {mdname} — feasible-by-construction LOFO (자기-차수열 warm start, M03)\n",
         f"> exp_d5_56_lofo_owndeg.py(tag={tag}, {len(files)} cells, seeds/fold={n_seeds}). "
         "held-out family 그래프의 **자기 차수열**로 warm-start → double-swap이 차수열 보존이므로 타깃은 "
         "구성상 도달 가능(greedy probe 필터 불필요 = M03 선택 편향/순환 제거). "
         "학습=나머지 두 family(value_fiedler, WS warm, u0.3), 평가=held-out 12타깃·T=60·12밴드 first-hitting. "
         "무결성: 전 셀서 eval warm-start 차수열==원천 차수열 assert 통과.\n",
         "## fold별 Δ(method−random), seed-paired mean±SE",
         "| held-out | " + " | ".join(f"Δgreedy {b}" for b in KEY_BANDS) + " | " +
         " | ".join(f"Δvalue {b}" for b in KEY_BANDS) + " |",
         "|---|" + "---|" * (2 * len(KEY_BANDS))]
    for fold in FAMILIES:
        g = raw[raw["fold"] == fold]
        if len(g) == 0:
            continue
        L.append(f"| **{fold}** | " + " | ".join(_delta_str(g, "greedy", b) for b in KEY_BANDS) + " | " +
                 " | ".join(_delta_str(g, "value_fiedler", b) for b in KEY_BANDS) + " |")
    # 절대 만족률(도달성 baseline: 자기-차수열이면 u1.0 근처서 높아야 정상)
    L += ["\n## 절대 만족률(시드평균, 주요 밴드)",
          "| held-out | method | " + " | ".join(KEY_BANDS) + " |", "|---|---|" + "---|" * len(KEY_BANDS)]
    for fold in FAMILIES:
        for m in ["random", "greedy", "value_fiedler"]:
            sub = summ[(summ["fold"] == fold) & (summ["method"] == m)].set_index("band")
            if len(sub) == 0:
                continue
            L.append(f"| {fold} | {m} | " +
                     " | ".join(f"{sub.loc[b, 'sat_rate']:.1f}±{sub.loc[b, 'sat_rate_se']:.1f}"
                                if b in sub.index else "—" for b in KEY_BANDS) + " |")
    # exp_d5_40(greedy-필터 풀) 대조: 10seed(r6_10s) 우선, fold 누락 시 3seed(r6, unfiltered)로 폴백
    d40s = {lab: pd.read_csv(R / f) for lab, f in
            [("d5_40 feas-필터 10s", "exp_d5_40_r6_10s_summary.csv"), ("d5_40 unfiltered 3s", "exp_d5_40_r6_summary.csv")]
            if (R / f).exists()}
    if d40s:
        L += ["\n## 대조: 기존 LOFO(exp_d5_40) vs 본 실험(자기-차수열)",
              "| held-out | 프로토콜 | " + " | ".join(f"Δgreedy {b}" for b in KEY_BANDS) + " | " +
              " | ".join(f"Δvalue {b}" for b in KEY_BANDS) + " |",
              "|---|---|" + "---|" * (2 * len(KEY_BANDS))]
        for fold in FAMILIES:
            for lab, d40 in d40s.items():
                if fold not in set(d40["holdout"]):
                    continue
                L.append(f"| {fold} | {lab} | " +
                         " | ".join(_d40_delta(d40, fold, "greedy", b) for b in KEY_BANDS) + " | " +
                         " | ".join(_d40_delta(d40, fold, "value_fiedler", b) for b in KEY_BANDS) + " |")
                break
            g = raw[raw["fold"] == fold]
            L.append(f"| {fold} | **d5_56 자기-차수열** | " +
                     " | ".join(_delta_str(g, "greedy", b) for b in KEY_BANDS) + " | " +
                     " | ".join(_delta_str(g, "value_fiedler", b) for b in KEY_BANDS) + " |")
    else:
        L.append("\n(대조 생략: exp_d5_40 summary 없음)")
    L.append("\n★**판정 기준**: 필터 없는(선택 편향 원천 차단) 프로토콜에서도 greedy−random>0·value−random≈0/음이 "
             "유지되면 M03 반박 확정(d5_40 결론은 필터의 산물이 아님). 부호가 뒤집히면 d5_40 해당 주장 재서술. "
             f"raw=`results/{d5_io.run_id(EXP, tag)}_raw.csv`, summary=`..._summary.csv`. "
             "주의: 학습 warm start는 WS(d5_40 동일), 평가 warm start만 자기-차수열 — 분포 이동은 세 method에 "
             "동일하게 적용되나 학습자에겐 train/eval warm-start 불일치가 추가됨(본문 서술 시 명시).\n")
    (ROOT / mdname).write_text("\n".join(L), encoding="utf-8")
    print(f"[aggregate] wrote {mdname}")
    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=str, default="all", choices=FAMILIES + ["all"])
    ap.add_argument("--seed", type=int, default=-1, help="-1 = 0..seeds-1 전부")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--pool-n", type=int, default=12)
    ap.add_argument("--methods", type=str, default="random,greedy,value_fiedler")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--tag", type=str, default="owndeg")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    pools = {fam: build_pool(fam, a.pool_n) for fam in FAMILIES}
    if a.smoke:
        log.info("SMOKE: fold=sbm seed=0, eval 2타깃, train 2/fam, T=15, episodes=8 (전 method 경로+assert+agg)")
        run_cell("sbm", 0, pools, ["random", "greedy", "value_fiedler"], episodes=8, greedy_k=4, T=15,
                 tag="smoke", n_eval=2, n_train_per_fam=2)
        aggregate("smoke"); log.info("SMOKE OK"); return
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    folds = FAMILIES if a.fold == "all" else [a.fold]
    seeds = list(range(a.seeds)) if a.seed < 0 else [a.seed]
    log.info(f"E2 own-deg LOFO: folds={folds} seeds={seeds} methods={methods} "
             f"pool_n={a.pool_n} episodes={a.episodes} T={a.T} tag={a.tag}")
    for fold in folds:
        for seed in seeds:
            run_cell(fold, seed, pools, methods, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
