"""
exp_d5_62_labelnoise.py — ★X3 (모의리뷰2 R1): "채점표 자체가 흔들리는 것 아닌가" — CNM Q 라벨 노이즈.

리뷰 R1: 학습 라벨(per-swap ΔW)에 들어가는 modularity Q는 CNM 휴리스틱 산출 — 같은 그래프를 두 번
재면 다른 Q가 나올 수 있다. 그러면 "모델이 R²≈0.4에서 멈춘 것"이 (a) 신호 부재인지 (b) 채점표 떨림의
원리적 천장인지 구분 불가. (b)라면 오히려 "사실상 천장까지 배웠다"로 주장이 강해진다.

분석 2부 (대응책 260807 §X3):
  ① 같은 그래프 반복 채점: WS 궤적 상태 50개(random 롤아웃 스냅샷)에 대해 노드 라벨 셔플(순열 재라벨,
     동형그래프 → tie-break·순회순서 변이 유도) 후 Q를 20회 재계산 → Q 노이즈 sd. 같은 방식으로
     per-swap ΔW 라벨(worst-scaled 개선, exp_d5_26 라벨 정의)을 스왑당 6회 재계산 →
     ★노이즈 천장 R²_max = 1 − E[Var_noise(ΔW)]/Var_signal(ΔW). CNM vs Louvain(seed 변이) 대조.
  ② 채점기 교체 재실행: exp_d5_26/32의 최소 그리드 1셀(state 300·k_cand 8·size small·pe none·MSE)을
     Q=CNM vs Q=Louvain 라벨로 각각 학습 → held-out R² 비교(결론이 Q 계산기 선택에 robust한지).
     구현 = chdgn.metrics.METRIC_FUNCTIONS["modularity"] 제자리 패치(호출 시점 dict 조회라 안전).

산출: results/exp_d5_62_{tag}_qnoise.csv / _labelnoise.csv / _r2cell.csv → --aggregate가
      260807_X3_labelnoise.md. 멱등: 부분 CSV 존재 시 해당 파트 스킵.
Usage:
    python exp_d5_62_labelnoise.py --smoke
    python exp_d5_62_labelnoise.py --tag x3            # 본실험(단일 잡)
    python exp_d5_62_labelnoise.py --aggregate --tag x3
"""
import argparse, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import exp_d5_26_scaling as base26
import exp_d5_1_beam as B
import chdgn.metrics as CM
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-62")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
EXP = "exp_d5_62"; KEYS = base.KEYS; TOL = base.TOL
_CNM = CM.METRIC_FUNCTIONS["modularity"]                          # 원본 보존


def _louvain_modularity(G):
    try:
        comms = nx.community.louvain_communities(G, seed=0)
        return nx.algorithms.community.quality.modularity(G, comms)
    except Exception:
        return 0.0


def set_q(impl):
    """chdgn.metrics의 Q 계산기 제자리 교체(compute_metrics는 호출 시 dict 조회 → 전 파이프라인 적용)."""
    CM.METRIC_FUNCTIONS["modularity"] = _CNM if impl == "cnm" else _louvain_modularity


def _shuffled(G, rng):
    """동형 재라벨(순열): CNM의 tie-break·순회순서 변이 유도. 지표는 그래프 불변량이므로
    결정론적 지표(C·⟨ℓ⟩·r)는 불변, 휴리스틱(Q)만 흔들린다."""
    n = G.number_of_nodes()
    perm = rng.permutation(n)
    return nx.relabel_nodes(G, {i: int(perm[i]) for i in range(n)}, copy=True)


def _worst_scaled_of(G, target, band):
    m = CM.compute_metrics(G, KEYS)
    res = np.array([(m[k] - target[k]) / TOL[k] for k in KEYS], np.float32)
    return B.worst_scaled(res, band)


def collect_states(n_graphs, n_targets, seed):
    """WS 궤적 상태: 타깃별 warm-start서 random 롤아웃 스냅샷 (exp_d5_26 state 분포의 random 모드)."""
    targets = e37.sample_targets(n_targets, seed=1000 + seed)
    per = max(1, n_graphs // len(targets))
    abl = d0.D0Config(encoder="gcn", pe="none").cand_cfg()
    rr = random.Random(1234 + seed)
    out = []                                                       # [(G, target)]
    for ti, t in enumerate(targets):
        env = base.SwapEnv(base.make_spec(t), forward_sweep=True)
        G, res = env.reset(2000 + seed * 100 + ti); G = G.copy(); n = G.number_of_nodes()
        for _ in range(per):
            if len(out) >= n_graphs: break
            out.append((G.copy(), t))
            cands, _ = base.candidates_for(G, n, abl)
            if not cands: break
            base.apply_swap(G, rr.choice(cands))
        if len(out) >= n_graphs: break
    return out


# ── 파트 ①a: Q 반복 채점 노이즈 ─────────────────────────────────────────────
def run_qnoise(states, reps, tag):
    p = R / f"{d5_io.run_id(EXP, tag)}_qnoise.csv"
    if p.exists():
        log.info(f"[skip] {p.name} exists"); return
    rows = []
    for gi, (G, _t) in enumerate(states):
        rng = np.random.default_rng(100 + gi)
        q_cnm = [float(_CNM(_shuffled(G, rng))) for _ in range(reps)]
        q_lou = []
        for rep in range(reps):
            Gs = _shuffled(G, rng)
            try:
                comms = nx.community.louvain_communities(Gs, seed=rep)
                q_lou.append(float(nx.algorithms.community.quality.modularity(Gs, comms)))
            except Exception:
                q_lou.append(0.0)
        rows.append(dict(graph=gi, q_cnm_mean=np.mean(q_cnm), q_cnm_sd=np.std(q_cnm, ddof=1),
                         q_cnm_range=np.max(q_cnm) - np.min(q_cnm),
                         q_lou_mean=np.mean(q_lou), q_lou_sd=np.std(q_lou, ddof=1),
                         q_lou_range=np.max(q_lou) - np.min(q_lou)))
        if (gi + 1) % 10 == 0: log.info(f"  [qnoise] {gi+1}/{len(states)}")
    pd.DataFrame(rows).round(6).to_csv(p, index=False)
    log.info(f"wrote {p.name}")


# ── 파트 ①b: per-swap ΔW 라벨 노이즈 천장 R² ─────────────────────────────────
def run_labelnoise(states, k_cand, reps, band_name, tag):
    p = R / f"{d5_io.run_id(EXP, tag)}_labelnoise.csv"
    if p.exists():
        log.info(f"[skip] {p.name} exists"); return
    band = base26.get_band(band_name)
    rows = []
    for gi, (G, t) in enumerate(states):
        rng = np.random.default_rng(200 + gi)
        random.seed(300 + gi)                                      # sample_candidates는 전역 random 사용
        cands = base.sample_candidates(G, k_cand)
        for si, sw in enumerate(cands):
            a, b, c, d = sw
            G2 = G.copy(); G2.remove_edge(a, b); G2.remove_edge(c, d); G2.add_edge(a, d); G2.add_edge(c, b)
            if not nx.is_connected(G2): continue
            for impl in ("cnm", "louvain"):
                set_q(impl)
                labs = []
                for rep in range(reps):                            # 독립 재라벨로 (W0,W1) 각각 재채점
                    w0 = _worst_scaled_of(_shuffled(G, rng), t, band)
                    w1 = _worst_scaled_of(_shuffled(G2, rng), t, band)
                    labs.append(w0 - w1)                           # exp_d5_26 라벨 정의(+개선)
                rows.append(dict(graph=gi, swap=si, impl=impl, lab_mean=np.mean(labs),
                                 lab_sd=np.std(labs, ddof=1), lab_range=np.max(labs) - np.min(labs)))
            set_q("cnm")
        log.info(f"  [labelnoise] graph {gi+1}/{len(states)}")
    pd.DataFrame(rows).round(6).to_csv(p, index=False)
    log.info(f"wrote {p.name}")


# ── 파트 ②: 최소 그리드 1셀 — Q=CNM vs Louvain 라벨로 R² 비교 ────────────────
def run_r2cell(n_targets, n_states, k_cand, band_name, size, n_data, epochs, seed, tag):
    p = R / f"{d5_io.run_id(EXP, tag)}_r2cell.csv"
    if p.exists():
        log.info(f"[skip] {p.name} exists"); return
    band = base26.get_band(band_name)
    targets = e37.sample_targets(n_targets, seed=1000 + seed)
    rows = []
    for impl in ("cnm", "louvain"):
        set_q(impl); t0 = time.time()
        log.info(f"[r2cell {impl}] collecting {n_states} states (k_cand={k_cand})…")
        states, pairs = base26.collect_pairs(targets, band, n_states, k_cand, seed)
        sub = pairs if n_data >= len(pairs) else [pairs[i] for i in
              np.random.default_rng(seed).choice(len(pairs), n_data, replace=False)]
        lin = base26._linear_r2(states, sub, "none")
        r = base26.train_eval_cell(states, sub, size, False, "none", epochs, seed)
        rows.append(dict(impl=impl, size=size, n_states=len(states), n_pairs=len(sub),
                         epochs=epochs, band=band_name, r2=round(r["r2"], 4),
                         linear_r2=round(lin, 4), n_params=r["n_params"], secs=round(time.time() - t0, 1)))
        log.info(f"[r2cell {impl}] R²={r['r2']:+.4f} linear={lin:+.4f} ({time.time()-t0:.0f}s)")
    set_q("cnm")
    pd.DataFrame(rows).to_csv(p, index=False)
    log.info(f"wrote {p.name}")


def aggregate(tag):
    pq = R / f"{d5_io.run_id(EXP, tag)}_qnoise.csv"
    pl = R / f"{d5_io.run_id(EXP, tag)}_labelnoise.csv"
    pr = R / f"{d5_io.run_id(EXP, tag)}_r2cell.csv"
    if not (pq.exists() and pl.exists()):
        print("[aggregate] qnoise/labelnoise CSV 없음"); return
    qn = pd.read_csv(pq); ln = pd.read_csv(pl)
    smoke = "smoke" in (tag or "")
    L = [f"# 260807_X3_labelnoise.md — CNM Q 라벨 노이즈와 R² 천장 (모의리뷰2 X3·R1, tag={tag})\n",
         f"> exp_d5_62_labelnoise.py. ① 동형 재라벨(노드 순열) 반복 채점으로 Q·ΔW 라벨 노이즈 실측, "
         f"② exp_d5_26/32 최소 그리드 1셀을 Q=CNM vs Louvain 라벨로 재학습해 R² 대조. "
         f"결정론 지표(C·⟨ℓ⟩·r)는 재라벨 불변이므로 노이즈는 사실상 전부 Q(휴리스틱)에서 나온다.\n",
         f"## ① Q 반복 채점 노이즈 ({len(qn)}그래프 × 반복채점)\n",
         "| 계산기 | Q sd(그래프 평균) | Q sd(최대) | Q range(평균) |", "|---|---|---|---|",
         f"| CNM(셔플) | {qn['q_cnm_sd'].mean():.4f} | {qn['q_cnm_sd'].max():.4f} | {qn['q_cnm_range'].mean():.4f} |",
         f"| Louvain(셔플+seed) | {qn['q_lou_sd'].mean():.4f} | {qn['q_lou_sd'].max():.4f} | {qn['q_lou_range'].mean():.4f} |",
         f"\n참고: Q 노이즈 sd를 TOL_Q={TOL['modularity']}로 나누면 잔차 단위 {qn['q_cnm_sd'].mean()/TOL['modularity']:.2f} "
         f"(CNM), {qn['q_lou_sd'].mean()/TOL['modularity']:.2f} (Louvain).\n"]
    L += ["## ① per-swap ΔW 라벨의 노이즈 천장 R²\n",
          "| 계산기 | E[Var_noise] | Var_signal | ★천장 R²_max = 1−노이즈/신호 |", "|---|---|---|---|"]
    ceil = {}
    for impl, g in ln.groupby("impl"):
        vn = float((g["lab_sd"] ** 2).mean()); vs = float(g["lab_mean"].var(ddof=1))
        ceil[impl] = 1 - vn / max(vs, 1e-12)
        L.append(f"| {impl} | {vn:.5f} | {vs:.5f} | **{ceil[impl]:.3f}** |")
    if pr.exists():
        rc = pd.read_csv(pr)
        L += ["\n## ② 최소 그리드 1셀 재학습 (동일 프로토콜, Q 계산기만 교체)\n",
              "| Q 라벨 | held-out R² | linear anchor R² | states/pairs |", "|---|---|---|---|"]
        for _, r in rc.iterrows():
            L.append(f"| {r['impl']} | {r['r2']:+.4f} | {r['linear_r2']:+.4f} | {r['n_states']}/{r['n_pairs']} |")
    c = ceil.get("cnm", np.nan)
    L += ["\n## 판정\n",
          (f"★노이즈 천장 R²_max(CNM)={c:.3f}. 관측 스케일링 상한 R²≈0.4와 비교: "
           + ("천장이 관측 R²에 근접 → **(b) 채점표 떨림이 원리적 천장** — '모델은 사실상 천장까지 배웠다'로 "
              "주장 강화(라벨 노이즈 명시)." if np.isfinite(c) and c < 0.6 else
              "천장이 관측 R²(≈0.4)보다 훨씬 높음 → **(a) 신호 부재가 병목** — 라벨 노이즈로는 낮은 R²를 "
              "설명할 수 없음(우리 스케일링 결론 유지, 채점표는 유효).")),
          "②의 CNM vs Louvain R²가 동급이면 결론이 Q 계산기 선택에 robust." if pr.exists() else "",
          f"\nraw=`results/{pq.name}`, `results/{pl.name}`" + (f", `results/{pr.name}`" if pr.exists() else "") + ".\n"]
    name = "260807_X3_labelnoise" + ("_smoke" if smoke else "")
    out = (R / f"{name}.md") if smoke else (Path(__file__).parent / f"{name}.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"[aggregate] wrote {out.name}; ceiling={ {k: round(v,3) for k,v in ceil.items()} }")
    return ceil


def run(n_graphs, n_targets, reps_q, k_cand, reps_lab, band_name, n_states, n_data, size, epochs, seed, tag):
    d5_io.save_manifest(EXP, tag, dict(n_graphs=n_graphs, n_targets=n_targets, reps_q=reps_q, k_cand=k_cand,
                                       reps_lab=reps_lab, band=band_name, n_states=n_states, n_data=n_data,
                                       size=size, epochs=epochs, seed=seed))
    t0 = time.time()
    states = collect_states(n_graphs, n_targets, seed)
    log.info(f"states={len(states)} ({time.time()-t0:.0f}s)")
    run_qnoise(states, reps_q, tag)
    run_labelnoise(states, k_cand, reps_lab, band_name, tag)
    run_r2cell(n_targets, n_states, k_cand, band_name, size, n_data, epochs, seed, tag)
    aggregate(tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-graphs", type=int, default=50); ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--reps-q", type=int, default=20); ap.add_argument("--k-cand", type=int, default=8)
    ap.add_argument("--reps-lab", type=int, default=6); ap.add_argument("--band", type=str, default="u0.4")
    ap.add_argument("--n-states", type=int, default=300); ap.add_argument("--n-data", type=int, default=2000)
    ap.add_argument("--size", type=str, default="small"); ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", type=str, default="x3")
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: 6그래프·2타깃·reps 4/3·r2cell(30states·tiny·ep5)")
        for sfx in ("qnoise", "labelnoise", "r2cell"):
            (R / f"{d5_io.run_id(EXP, 'smoke')}_{sfx}.csv").unlink(missing_ok=True)
        run(6, 2, 4, 4, 3, "u0.4", 30, 200, "tiny", 5, 0, "smoke")
        log.info("SMOKE OK"); return
    run(a.n_graphs, a.n_targets, a.reps_q, a.k_cand, a.reps_lab, a.band, a.n_states, a.n_data,
        a.size, a.epochs, a.seed, a.tag)


if __name__ == "__main__":
    main()
