"""
exp_d5_51_certpartition.py — ★A1: 도달불가 타깃의 certificate 3-way 분류 (계획=18_A1_certificate3분류_계획_0806.md).

논문 §6.3 "part of it certified"의 그 "part"를 정량화한다. 타깃 풀 전수를
  CERT-VIOLATING   : cert_margin > u                    (증명적 infeasible = Cheeger 하한)
  CERT-OK·REACHED  : cert 통과 ∧ solver 사다리 도달      (feasible)
  CERT-OK·UNREACHED: cert 통과 ∧ 전 solver 미도달        (★미스터리 클래스 — certificate가 설명 못 함)
로 분해한다. cert_margin=[λ₂*−2(1−Q*)]₊/(ε_λ+2ε_Q) (u=1 단위)와 단계별 best_W를 저장하므로
모든 band u의 분류가 사후 유도된다 (판정: VIOLATING⇔margin>u, REACHED⇔best_W≤u).

수학 불변식(무결성 체크): W(G) ≥ W_Qλ(G) ≥ cert_margin 이 모든 그래프서 성립 → 관측 best_W < cert_margin
이면 코드 버그. --aggregate가 위반 0을 확인한다.

Solver 사다리(A4-lite: 단계별 한계 회수 곡선): S1 greedy1 → S2 multi-start(4) → S3 beam(4,4) → S4 SA(150).
공유 warm-start(타깃당 env.reset 1회, exp_d5_39 관행). A2-lite: best-found 그래프의 지표별 |scaled residual|
저장 → CERT-OK·UNREACHED의 binding 지표 히스토그램.

Usage:
    python exp_d5_51_certpartition.py --smoke                      # 로직/멱등/집계 검증
    python exp_d5_51_certpartition.py --pool B --tag b --shard 0 --nshards 8   # 본실험(샤드 병렬)
    python exp_d5_51_certpartition.py --pool B --tag b --aggregate # 샤드 병합·분류표·md
풀 옵션(18_md §4): A=mix3:100+uniform:100+ws:50+real / B=mix3:300+uniform:300+ws:100+real
                   C=family별150×3+uniform:300+ws:100+real / D=C+N스윕(별도 커맨드)
"""
import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_targets as d5t
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-51")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
KEYS = base.KEYS
CERT_DEN = base.TOL["spectral_gap"] + 2*base.TOL["modularity"]   # ε_λ+2ε_Q = 0.13
U_REPORT = [1.0, 0.6, 0.4]                                        # 주 판정 u1.0 + 민감도
W_STOP = 0.4                                                      # 최빡빡 보고 band 도달 시 사다리 조기 종료


def cert_margin(t):
    """[λ₂*−2(1−Q*)]₊/(ε_λ+2ε_Q) — u=1 단위. band u서 VIOLATING ⇔ margin > u (Cor. cert-app)."""
    return max(t["spectral_gap"] - 2*(1 - t["modularity"]), 0.0) / CERT_DEN


def _track(env, G, best):
    """현 G의 scaled 잔차로 best(w, resvec) 갱신."""
    res = env.residuals(G); w = float(np.abs(res).max())
    return (w, np.abs(res).copy()) if w < best[0] else best


def _greedy_from(G0, res0, env, n, abl, steps, k, rseed, best):
    """exp_d5_39._greedy_from의 best_W-추적판(bool 대신 (w,resvec) 반환)."""
    import random as _r
    rng = _r.Random(rseed); G = G0.copy()
    for _ in range(steps):
        if best[0] <= W_STOP: return best
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands: break
        pool = cands if len(cands) <= k else rng.sample(cands, k)
        bsw, bsc = None, 1e9
        for sw in pool:
            a, b, c, d = sw
            G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
            sc = float(np.abs(env.residuals(G)).max())
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
            if sc < bsc: bsc, bsw = sc, sw
        base.apply_swap(G, bsw); best = _track(env, G, best)
    return best


def _beam_from(G0, res0, env, n, abl, bw, ke, steps, rseed, best):
    import random as _r
    rng = _r.Random(rseed); beam = [(G0.copy(), float(np.abs(res0).max()))]
    for _ in range(steps):
        if best[0] <= W_STOP: return best
        children = []
        for G, _sc in beam:
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: continue
            pool = cands if len(cands) <= ke else rng.sample(cands, ke)
            for sw in pool:
                a, b, c, d = sw
                G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
                res = env.residuals(G); sc = float(np.abs(res).max()); Gc = G.copy()
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
                if sc < best[0]: best = (sc, np.abs(res).copy())
                children.append((Gc, sc))
        if not children: break
        children.sort(key=lambda x: x[1]); beam = children[:bw]
    return best


def _sa_from(G0, res0, env, n, abl, steps, rseed, best, T0=0.5, T1=0.02):
    import random as _r, math
    rng = _r.Random(rseed); G = G0.copy(); cur = float(np.abs(res0).max())
    for i in range(steps):
        if best[0] <= W_STOP: return best
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands: break
        a, b, c, d = cands[rng.randrange(len(cands))]
        G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
        res = env.residuals(G); new = float(np.abs(res).max())
        T = T0 * (T1 / T0) ** (i / max(steps - 1, 1))
        if new <= cur or rng.random() < math.exp(-(new - cur) / max(T, 1e-6)):
            cur = new
            if new < best[0]: best = (new, np.abs(res).copy())
        else:
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    return best


def ladder(target, steps, k, n_starts, beam_bw, beam_ke, sa_steps):
    """공유 warm-start서 단조 사다리. 단계별 누적 best_W와 최종 잔차 벡터 반환."""
    spec = base.make_spec(target)
    env = base.SwapEnv(spec, forward_sweep=True)
    G0, res0 = env.reset(0); G0 = G0.copy(); n = G0.number_of_nodes()
    abl = base.Ablation("cert", k_pe=0, frac_bridge=0.0)
    best = (float(np.abs(res0).max()), np.abs(res0).copy())
    stage_w = {}
    best = _greedy_from(G0, res0, env, n, abl, steps, k, 0, best); stage_w["w_greedy1"] = best[0]
    for s in range(1, n_starts):
        best = _greedy_from(G0, res0, env, n, abl, steps, k, s, best)
    stage_w["w_ms"] = best[0]
    best = _beam_from(G0, res0, env, n, abl, beam_bw, beam_ke, steps, 100, best); stage_w["w_beam"] = best[0]
    best = _sa_from(G0, res0, env, n, abl, sa_steps, 200, best); stage_w["w_sa"] = best[0]
    return stage_w, best


def classify(margin, wbest, u):
    if margin > u: return "VIOLATING"
    return "REACHED" if wbest <= u else "OK_UNREACHED"


# ── 타깃 풀 (고정·멱등: pool CSV가 있으면 재사용) ─────────────────────────────
def _sample_gen_raw(sources, n, seed):
    """생성기 raw 타깃(feasibility 필터 없음, exp_d5_39.run 관행): 연결·⟨k⟩∈[5,7.5]·유한 metric만."""
    rng = np.random.default_rng(seed)
    gens = [g for s in sources for g in d5t._GEN[s]]
    out, tried = [], 0
    while len(out) < n and tried < n * 60:
        tried += 1
        try: G = gens[len(out) % len(gens)](rng)
        except Exception: continue
        if G is None or not nx.is_connected(G): continue
        kbar = 2 * G.number_of_edges() / G.number_of_nodes()
        if not (5.0 <= kbar <= 7.5): continue
        t = d5t._target_from(G)
        if t is not None: out.append(t)
    return out


def _sample_uniform(n, seed):
    """독립 균일 5-metric 타깃: 관측 cloud(exp_d5_14_div_raw)의 marginal [min,max] 박스 (exp_d5_15 관행,
    abstract '~98% infeasible'의 분포)."""
    raw = pd.read_csv(R/"exp_d5_14_div_raw.csv").dropna(subset=["C", "L", "Q", "lam2", "r"])
    X = raw[["C", "L", "Q", "lam2", "r"]].values.astype(float)
    lo, hi = X.min(0), X.max(0)
    rng = np.random.default_rng(seed)
    U = lo + rng.random((n, 5)) * (hi - lo)
    return [dict(zip(KEYS, row)) for row in U]


def _sample_certfire(n, seed):
    """cert-발화 조건부 오버샘플: uniform 박스에서 margin>1.0인 타깃만 기각샘플(발화율 ~0.3%라 uniform 풀에
    거의 안 잡힘). 전원 미도달이어야 함(W≥margin>1) — certificate의 실전 bite를 검증하는 양성 대조군."""
    raw = pd.read_csv(R/"exp_d5_14_div_raw.csv").dropna(subset=["C", "L", "Q", "lam2", "r"])
    X = raw[["C", "L", "Q", "lam2", "r"]].values.astype(float)
    lo, hi = X.min(0), X.max(0)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        row = lo + rng.random(5) * (hi - lo)
        t = dict(zip(KEYS, row))
        if cert_margin(t) > 1.0: out.append(t)
    return out


def _real_targets():
    d = pd.read_csv(Path(__file__).parent/"real_networks"/"network_stats.csv")
    out = []
    for _, r in d.iterrows():
        t = {k: float(r[k]) for k in KEYS}
        if all(np.isfinite(v) for v in t.values()): out.append((r["label"], t))
    return out


POOLS = {  # source → (n, builder). 18_md §4 옵션표와 1:1. certfire=cert-발화 조건부 양성 대조군.
    "A": [("mix3", 100), ("uniform", 100), ("ws", 50), ("real", None)],
    "B": [("mix3", 300), ("uniform", 300), ("certfire", 30), ("ws", 100), ("real", None)],
    "C": [("soft_rgg", 150), ("sbm", 150), ("holme_kim", 150), ("uniform", 300), ("certfire", 30), ("ws", 100), ("real", None)],
    "smoke": [("mix3", 4), ("uniform", 4), ("certfire", 2), ("ws", 4), ("real", 4)],
}


def build_pool(pool_opt, tag):
    """풀 정의를 CSV로 고정(같은 옵션·tag → 같은 풀). 반환: [(source, label, target_dict)]."""
    p = R / f"exp_d5_51_pool_{pool_opt}_{tag}.csv"
    if p.exists():
        df = pd.read_csv(p)
        return [(r["source"], r["label"], {k: float(r[k]) for k in KEYS}) for _, r in df.iterrows()]
    rows = []
    for src, n in POOLS[pool_opt]:
        if src == "real":
            items = _real_targets()
            if n: items = items[:n]
            rows += [dict(source="real", label=lab, **t) for lab, t in items]
        elif src == "uniform":
            rows += [dict(source="uniform", label=f"uniform{i}", **t) for i, t in enumerate(_sample_uniform(n, seed=510))]
        elif src == "certfire":
            rows += [dict(source="certfire", label=f"certfire{i}", **t) for i, t in enumerate(_sample_certfire(n, seed=530))]
        elif src == "ws":
            ts = d5t.sample_targets(n, seed=9100, source="ws")
            rows += [dict(source="ws", label=f"ws{i}", **t) for i, t in enumerate(ts)]
        else:  # mix3 / soft_rgg / sbm / holme_kim (raw, 필터 없음)
            ts = _sample_gen_raw([src], n, seed=520 + sum(map(ord, src)) % 100)
            rows += [dict(source=src, label=f"{src}{i}", **t) for i, t in enumerate(ts)]
    df = pd.DataFrame(rows); df.to_csv(p, index=False)
    log.info(f"pool {pool_opt}/{tag}: {len(df)} targets fixed -> {p.name} ({df.source.value_counts().to_dict()})")
    return [(r["source"], r["label"], {k: float(r[k]) for k in KEYS}) for _, r in df.iterrows()]


# ── 실행(샤드·멱등) ───────────────────────────────────────────────────────────
def shard_path(tag, shard):
    return R / f"exp_d5_51_{tag}_raw_shard{shard}.csv"


def run(pool_opt, tag, shard, nshards, steps, k, n_starts, beam_bw, beam_ke, sa_steps):
    items = build_pool(pool_opt, tag)
    mine = [(i, it) for i, it in enumerate(items) if i % nshards == shard]
    sp = shard_path(tag, shard)
    done = set()
    if sp.exists():
        done = set(pd.read_csv(sp)["label"].astype(str))
        log.info(f"shard{shard}: resume, {len(done)} already done")
    t0 = time.time()
    for j, (i, (src, lab, t)) in enumerate(mine):
        if str(lab) in done: continue
        m = cert_margin(t); ts = time.time()
        stage_w, best = ladder(t, steps, k, n_starts, beam_bw, beam_ke, sa_steps)
        row = dict(idx=i, source=src, label=lab, **{k_: round(t[k_], 5) for k_ in KEYS},
                   cert_margin=round(m, 4), **{k_: round(v, 4) for k_, v in stage_w.items()},
                   w_best=round(best[0], 4),
                   **{f"res_{k_}": round(float(best[1][ki]), 4) for ki, k_ in enumerate(KEYS)},
                   binding=KEYS[int(np.argmax(best[1]))],
                   **{f"cls_u{str(u).replace('.', '')}": classify(m, best[0], u) for u in U_REPORT},
                   secs=round(time.time() - ts, 1))
        hdr = not sp.exists()
        pd.DataFrame([row]).to_csv(sp, mode="a", header=hdr, index=False)
        log.info(f"  [{shard}:{j+1}/{len(mine)}] {src}/{lab} margin={m:.2f} w_best={best[0]:.2f} "
                 f"-> {row['cls_u10']} ({time.time()-t0:.0f}s)")
    log.info(f"shard{shard} done ({time.time()-t0:.0f}s)")


# ── 집계 ─────────────────────────────────────────────────────────────────────
def wilson(kk, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    ph = kk / n; d = 1 + z*z/n
    c = (ph + z*z/(2*n)) / d; h = z*np.sqrt(ph*(1-ph)/n + z*z/(4*n*n)) / d
    return (max(0.0, c-h), min(1.0, c+h))


def aggregate(pool_opt, tag):
    shards = sorted(R.glob(f"exp_d5_51_{tag}_raw_shard*.csv"))
    if not shards: log.error("no shard files"); return
    df = pd.concat([pd.read_csv(s) for s in shards]).sort_values("idx").reset_index(drop=True)
    df.to_csv(R / f"exp_d5_51_{tag}_raw.csv", index=False)
    # ★무결성: W ≥ cert_margin 불변식 (위반=버그)
    viol = df[df["w_best"] < df["cert_margin"] - 1e-6]
    log.info(f"integrity: best_W<cert_margin violations = {len(viol)} (expect 0)")
    L = [f"# 260806_A1_certpartition.md — certificate 3-way 분류 (A1, 리뷰 rigor)\n",
         f"> exp_d5_51_certpartition.py(pool {pool_opt}, {len(df)} targets). "
         f"cert_margin=[λ₂*−2(1−Q*)]₊/{CERT_DEN:.2f}, 사다리=greedy1→MS4→beam→SA. "
         f"무결성(W≥margin) 위반={len(viol)}.\n"]
    for u in U_REPORT:
        cl = f"cls_u{str(u).replace('.', '')}"
        L += [f"## band u={u}", "| source | n | VIOLATING | OK·REACHED | ★OK·UNREACHED | UNREACHED/infeasible |", "|---|---|---|---|---|---|"]
        for src, g in df.groupby("source"):
            n = len(g); cnt = {c: int((g[cl] == c).sum()) for c in ["VIOLATING", "REACHED", "OK_UNREACHED"]}
            inf = cnt["VIOLATING"] + cnt["OK_UNREACHED"]
            lo, hi = wilson(cnt["OK_UNREACHED"], n)
            frac = f"{100*cnt['OK_UNREACHED']/inf:.0f}%" if inf else "—"
            L.append(f"| {src} | {n} | {cnt['VIOLATING']} ({100*cnt['VIOLATING']/n:.0f}%) | "
                     f"{cnt['REACHED']} ({100*cnt['REACHED']/n:.0f}%) | "
                     f"{cnt['OK_UNREACHED']} ({100*cnt['OK_UNREACHED']/n:.0f}%, CI {100*lo:.0f}–{100*hi:.0f}%) | {frac} |")
        L.append("")
    # A4-lite: 단계별 한계 회수(u=1.0)
    L += ["## A4-lite: solver 단계별 도달(누적, u=1.0)", "| source | greedy1 | +MS | +beam | +SA |", "|---|---|---|---|---|"]
    for src, g in df.groupby("source"):
        L.append(f"| {src} | " + " | ".join(str(int((g[c] <= 1.0).sum())) for c in ["w_greedy1", "w_ms", "w_beam", "w_sa"]) + " |")
    # A2-lite: OK·UNREACHED binding 히스토그램(u=1.0)
    un = df[df["cls_u10"] == "OK_UNREACHED"]
    L += ["", "## A2-lite: CERT-OK·UNREACHED의 binding 지표 (best-found 잔차 argmax, u=1.0)",
          "| binding | count | 비율 |", "|---|---|---|"]
    for kk, v in un["binding"].value_counts().items():
        L.append(f"| {kk} | {v} | {100*v/max(len(un),1):.0f}% |")
    inf_all = int((df["cls_u10"] != "REACHED").sum())
    cv = int((df["cls_u10"] == "VIOLATING").sum()); cu = int((df["cls_u10"] == "OK_UNREACHED").sum())
    L += ["", f"★**핵심 수치(u=1.0)**: infeasible {inf_all}개 중 certificate-설명 {cv}"
          f"({100*cv/max(inf_all,1):.0f}%) vs ★CERT-OK·UNREACHED {cu}({100*cu/max(inf_all,1):.0f}%). "
          f"판정(18_md §1 매트릭스): OK·UNREACHED가 크면 'part'는 소수 — certificate=하한 명시로 §6.3 재서술; "
          f"≈0이면 '구조벽=certificate+solver-확인'으로 증거 격상. raw=`results/exp_d5_51_{tag}_raw.csv`.\n"]
    out = Path(__file__).parent / "260806_A1_certpartition.md"
    out.write_text("\n".join(L), encoding="utf-8")
    log.info(f"wrote {out.name}; classes(u1.0)={df['cls_u10'].value_counts().to_dict()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="B", choices=list(POOLS))
    ap.add_argument("--tag", default="a1")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--steps", type=int, default=30); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--beam-bw", type=int, default=4); ap.add_argument("--beam-ke", type=int, default=4)
    ap.add_argument("--sa-steps", type=int, default=150)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info("SMOKE: pool smoke(4×4소스), 축소 사다리(steps10·sa40)")
        run("smoke", "smoke", 0, 1, 10, 4, 2, 3, 3, 40)
        aggregate("smoke", "smoke"); return
    if a.aggregate:
        aggregate(a.pool, a.tag); return
    log.info(f"A1 certpartition: pool={a.pool} tag={a.tag} shard={a.shard}/{a.nshards} "
             f"ladder=(g{a.steps}k{a.k}×{a.n_starts}, beam{a.beam_bw}/{a.beam_ke}, sa{a.sa_steps})")
    run(a.pool, a.tag, a.shard, a.nshards, a.steps, a.k, a.n_starts, a.beam_bw, a.beam_ke, a.sa_steps)


if __name__ == "__main__":
    main()
