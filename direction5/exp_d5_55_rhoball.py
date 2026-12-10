"""
exp_d5_55_rhoball.py — ★M02: collision 통계를 marked ρ-ball **정확 동형** 기준으로 재측정.

리뷰 M02: 논문의 collision 96.7%(exp_d5_33)는 endpoint-degree 서명(반경0 차수쌍) 충돌인데, 정리는
marked ρ-ball의 정확 동형(exact isomorphism of the rooted, role-labeled ρ-neighborhood)을 요구한다.
⟹ ρ∈{1,2}에서 정확 동형 기준 collision 통계 4종을 같은 프레임("share of candidates whose local view
coincides with another candidate's", 비교는 같은 상태의 후보 집합 내부에서만)으로 재측정한다.

방법: WS 타깃 10 × seed 3 × greedy(K후보, 참 잔차 argmin) 궤적 T=15스텝. 각 스텝 상태에서 후보 K=32의
  (a) 참 개선 I(s)=W(G)−W(G∘s) (적용→residuals→되돌리기)
  (b) ρ-ball 서명: {a,b,c,d}로부터 거리≤ρ 유도 부분그래프 + role 라벨(a/b/c/d/none).
      swap ((a,b),(c,d))는 라벨링 (a,b,c,d)~(b,a,d,c)~(c,d,a,b)~(d,c,b,a) 4개가 같은 스왑이므로
      4-orbit 전부에 대한 WL해시의 min을 canonical 1차 서명으로 쓰고(동형-불변), 같은 해시 그룹 안에서
      nx.is_isomorphic(role node_match, orbit 4-라벨링 시도)로 **정확 동형 검증**해 동형류로 세분.
  (c) 공정 대조: endpoint-degree 서명(exp_d5_33과 동일 fingerprint)을 **같은 후보들에 대해 재계산**.
지표(파티션별 4종): collision rate / confusable-state rate(동형인데 |ΔI|>0.01 쌍 보유 상태 비율) /
  within-class improvement variance fraction(pooled within-SS ÷ 전체 SS) / local-Bayes top-1 regret
  (동형류 평균 I 최대 클래스에서 무작위 선택의 기대 I vs 진짜 최적 I).

Usage:
    OMP_NUM_THREADS=1 python exp_d5_55_rhoball.py --smoke                 # 전 파이프라인 검증
    OMP_NUM_THREADS=1 python exp_d5_55_rhoball.py --shard 0 --nshards 8   # 본실험(job=타깃×seed 단위 샤딩)
    OMP_NUM_THREADS=1 python exp_d5_55_rhoball.py --aggregate             # 병합 → raw/summary CSV + md
"""
import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_targets as d5t
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-55")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
PARTS = ["deg", "r1", "r2"]        # endpoint-degree(대조) / ρ=1 정확동형 / ρ=2 정확동형
CONF_DI = 0.01                     # confusable 판정 |ΔI| 임계 (scaled-W 단위)
D33_REF = dict(collision=0.967, confusable=0.707, varfrac=0.931, regret=0.2006)  # 13_R2_collision_0716.md(ws,u0.4)


# ── marked ρ-ball 서명 ────────────────────────────────────────────────────────
def _orbit(sw):
    """같은 스왑을 나타내는 4개 라벨링: 제거 {(a,b),(c,d)}·추가 {(a,d),(c,b)}가 전부 동일."""
    a, b, c, d = sw
    return [(a, b, c, d), (b, a, d, c), (c, d, a, b), (d, c, b, a)]


def _role_map(nodes, lab):
    """라벨링 lab=(a,b,c,d) 하의 role dict. 복수 역할(방어적)이면 정렬 결합."""
    rm = {v: "none" for v in nodes}
    acc = {}
    for name, v in zip("abcd", lab):
        acc.setdefault(v, []).append(name)
    for v, names in acc.items():
        if v in rm: rm[v] = "".join(sorted(names))
    return rm


class BallSig:
    """후보 1개의 ρ-ball: 유도 부분그래프 + orbit 4-라벨링 role dict들 + canonical WL 해시."""

    def __init__(self, G, sw, rho):
        dist = {}
        for s in set(sw):
            for v, dd in nx.single_source_shortest_path_length(G, s, cutoff=rho).items():
                if dd < dist.get(v, 1e9): dist[v] = dd
        nodes = set(dist)
        self.ball = nx.Graph(G.subgraph(nodes))            # copy: 원본 G의 attr 오염 방지
        self.roles = [_role_map(nodes, lab) for lab in _orbit(sw)]
        hs = []
        for rm in self.roles:                              # orbit-min 해시 = 동형-불변 canonical 서명
            nx.set_node_attributes(self.ball, rm, "role")
            hs.append(nx.weisfeiler_lehman_graph_hash(self.ball, node_attr="role", iterations=3))
        nx.set_node_attributes(self.ball, self.roles[0], "role")   # 기준 라벨링으로 복원
        self.hash = min(hs)


def _iso(x, y):
    """정확 동형: x의 기준 라벨링 vs y의 orbit 4-라벨링 중 하나라도 role-보존 동형이면 True."""
    nm = lambda p, q: p["role"] == q["role"]
    try:
        for rm in y.roles:
            nx.set_node_attributes(y.ball, rm, "role")
            if nx.is_isomorphic(x.ball, y.ball, node_match=nm): return True
        return False
    finally:
        nx.set_node_attributes(y.ball, y.roles[0], "role")


def iso_classes(sigs):
    """해시 1차 그룹핑 → 그룹 내 정확 동형 검증으로 세분. 반환: (후보별 class id, 해시그룹 수)."""
    from collections import defaultdict
    by_hash = defaultdict(list)
    for i, s in enumerate(sigs): by_hash[s.hash].append(i)
    cls = [-1] * len(sigs); nxt = 0
    for idxs in by_hash.values():
        reps = []                                          # [(class id, 대표 sig)]
        for i in idxs:
            for cid, rep in reps:
                if _iso(rep, sigs[i]): cls[i] = cid; break
            else:
                reps.append((nxt, sigs[i])); cls[i] = nxt; nxt += 1
    return cls, len(by_hash)


# ── 상태별 통계 4종 ───────────────────────────────────────────────────────────
def part_stats(I, classes):
    """파티션(후보별 class id) 하나에 대한 상태-국소 통계."""
    from collections import defaultdict
    g = defaultdict(list)
    for i, c in enumerate(classes): g[c].append(I[i])
    ncoll = sum(len(v) for v in g.values() if len(v) >= 2)
    conf = int(any(max(v) - min(v) > CONF_DI for v in g.values() if len(v) >= 2))
    withinSS = float(sum(((np.asarray(v) - np.mean(v)) ** 2).sum() for v in g.values()))
    regret = float(max(I) - max(np.mean(v) for v in g.values()))   # 최적-평균 클래스서 무작위 선택
    return dict(ncoll=ncoll, nclass=len(g), conf=conf, withinSS=round(withinSS, 6), regret=round(regret, 6))


_REVERT_CHECKED = False


def eval_state(env, G, W0, cands):
    """후보 전부의 참 개선 I + 3파티션 통계. greedy용 argmax I도 반환."""
    global _REVERT_CHECKED
    I, sig1, sig2, fps = [], [], [], []
    E0 = None
    if not _REVERT_CHECKED: E0 = {frozenset(e) for e in G.edges()}
    deg = dict(G.degree())
    for sw in cands:
        a, b, c, d = sw
        G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
        W1 = float(np.abs(env.residuals(G)).max())
        G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
        if E0 is not None:                                 # 되돌리기 무결성 assert (전 실행 1회)
            assert {frozenset(e) for e in G.edges()} == E0, "swap revert broke the graph"
            _REVERT_CHECKED = True; E0 = None
        I.append(W0 - W1)
        sig1.append(BallSig(G, sw, 1)); sig2.append(BallSig(G, sw, 2))
        fps.append(((deg[a], deg[b]) if deg[a] <= deg[b] else (deg[b], deg[a]),
                    (deg[c], deg[d]) if deg[c] <= deg[d] else (deg[d], deg[c])))   # exp_d5_33 fingerprint
    fpid = {f: i for i, f in enumerate(dict.fromkeys(fps))}
    cls_deg = [fpid[f] for f in fps]
    cls1, nh1 = iso_classes(sig1); cls2, nh2 = iso_classes(sig2)
    row = dict(n_cand=len(I), sum_I=round(float(np.sum(I)), 6), sum_sq_I=round(float(np.sum(np.square(I))), 6),
               best_I=round(float(np.max(I)), 6))
    for p, cl in [("deg", cls_deg), ("r1", cls1), ("r2", cls2)]:
        row.update({f"{p}_{k}": v for k, v in part_stats(I, cl).items()})
    row["r1_nsplit"] = row["r1_nclass"] - nh1              # 해시그룹이 정확동형으로 쪼개진 횟수(무결성 지표)
    row["r2_nsplit"] = row["r2_nclass"] - nh2
    return row, int(np.argmax(I))


# ── job(타깃×seed) = greedy 궤적 1개 ──────────────────────────────────────────
def rollout(target, seed, T, K):
    base.K_CANDIDATES = K
    spec = base.make_spec(target)
    env = base.SwapEnv(spec, forward_sweep=True)
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    abl = base.Ablation("rho", k_pe=0, frac_bridge=0.0)
    rows = []
    for t in range(T):
        W0 = float(np.abs(env.residuals(G)).max())
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands: break
        ts = time.time()
        row, ibest = eval_state(env, G, W0, cands)
        row.update(step=t, W=round(W0, 4), secs=round(time.time() - ts, 2))
        rows.append(row)
        base.apply_swap(G, cands[ibest])                   # greedy: 참 잔차 argmin(=I argmax)
    return rows


def shard_path(tag, shard):
    return R / f"exp_d5_55_{tag}_raw_shard{shard}.csv"


def run(tag, n_targets, n_seeds, T, K, shard, nshards, target_seed=9200):
    targets = d5t.sample_targets(n_targets, seed=target_seed, source="ws")
    jobs = [(ti, s) for ti in range(len(targets)) for s in range(n_seeds)]
    mine = [(j, jb) for j, jb in enumerate(jobs) if j % nshards == shard]
    sp = shard_path(tag, shard)
    done = set()
    if sp.exists():
        d = pd.read_csv(sp); done = set(zip(d["tidx"], d["seed"]))
        log.info(f"shard{shard}: resume, {len(done)} jobs done")
    t0 = time.time()
    for j, (ti, s) in mine:
        if (ti, s) in done: continue
        ts = time.time()
        rows = rollout(targets[ti], s, T, K)
        for r in rows: r.update(tidx=ti, seed=s)
        hdr = not sp.exists()
        pd.DataFrame(rows).to_csv(sp, mode="a", header=hdr, index=False)
        log.info(f"  [{shard}] t{ti}/s{s}: {len(rows)} states, "
                 f"coll deg={sum(r['deg_ncoll'] for r in rows)}/r1={sum(r['r1_ncoll'] for r in rows)}"
                 f"/r2={sum(r['r2_ncoll'] for r in rows)} of {sum(r['n_cand'] for r in rows)} "
                 f"({time.time()-ts:.0f}s, total {time.time()-t0:.0f}s)")
    log.info(f"shard{shard} done ({time.time()-t0:.0f}s)")


# ── 집계 ─────────────────────────────────────────────────────────────────────
PNAME = {"deg": "endpoint-degree(재계산)", "r1": "ρ=1 정확 동형", "r2": "ρ=2 정확 동형"}


def aggregate(tag):
    shards = sorted(R.glob(f"exp_d5_55_{tag}_raw_shard*.csv"))
    if not shards: log.error("no shard files"); return
    df = pd.concat([pd.read_csv(s) for s in shards]).sort_values(["tidx", "seed", "step"]).reset_index(drop=True)
    df.to_csv(R / f"exp_d5_55_{tag}_raw.csv", index=False)
    N = int(df["n_cand"].sum())
    totSS = float(df["sum_sq_I"].sum() - df["sum_I"].sum() ** 2 / N)   # 전체 I 분산×N (global)
    m2 = df["n_cand"] >= 2
    out = []
    for p in PARTS:
        out.append(dict(part=p,
                        collision_rate=df[f"{p}_ncoll"].sum() / N,
                        confusable_state_rate=df[f"{p}_conf"].mean(),
                        within_class_var_frac=df[f"{p}_withinSS"].sum() / max(totSS, 1e-12),
                        local_bayes_top1_regret=df.loc[m2, f"{p}_regret"].mean(),
                        n_states=len(df), n_cand=N))
    sm = pd.DataFrame(out).round(4); sm.to_csv(R / f"exp_d5_55_{tag}_summary.csv", index=False)
    spl = {p: int(df[f"{p}_nsplit"].sum()) for p in ("r1", "r2")}
    md = (Path(__file__).parent / "260807_E1_rhoball.md") if tag != "smoke" else (R / "260807_E1_rhoball_smoke.md")
    L = ["# 260807_E1_rhoball.md — collision 통계의 marked ρ-ball 정확 동형 재측정 (리뷰 M02)\n",
         f"> exp_d5_55_rhoball.py(tag {tag}): WS 타깃×seed greedy 궤적의 각 상태에서 후보 K개 전부의 참 개선 I와 "
         f"marked ρ-ball(거리≤ρ 유도 부분그래프, role=a/b/c/d/none, swap 대칭 orbit 4-라벨링 canonical)을 계산. "
         f"1차 WL해시(iter3) 그룹핑 후 그룹 내 `nx.is_isomorphic`(role match)으로 **정확 동형** 검증. "
         f"충돌 비교는 원 통계와 동일하게 **같은 상태의 후보 집합 내부에서만**. "
         f"상태 {len(df)}개 / 후보 {N}개. 해시그룹→동형류 세분(WL이 뭉친 걸 정확검증이 쪼갠 횟수): "
         f"ρ=1 {spl['r1']}, ρ=2 {spl['r2']}.\n",
         "## 결과 (원 96.7% = endpoint-degree 서명과의 대조 포함)\n",
         "| 서명 | collision rate | confusable-state rate | within-class var frac | local-Bayes top-1 regret |",
         "|---|---|---|---|---|",
         f"| (참고) 원 논문 exp_d5_33: endpoint-degree, u0.4 eval-pool 상태 | {D33_REF['collision']:.3f} | "
         f"{D33_REF['confusable']:.3f} | {D33_REF['varfrac']:.3f}* | {D33_REF['regret']:.4f}* |"]
    for _, r in sm.iterrows():
        L.append(f"| {PNAME[r['part']]} — 본 상태들 | {r['collision_rate']:.3f} | {r['confusable_state_rate']:.3f} | "
                 f"{r['within_class_var_frac']:.3f} | {r['local_bayes_top1_regret']:.4f} |")
    dg, r1, r2 = (sm[sm.part == p].iloc[0] for p in PARTS)
    L += ["",
          "\\* 원 논문의 var frac/regret은 KMeans 근사군집 기준이라 직접 비교 불가 — 공정 비교열은 위의 "
          "**endpoint-degree(재계산)** 행(같은 상태·같은 후보·같은 4지표 정의로 재계산).\n",
          "## 해석 (M02 답변용)\n",
          f"- 같은 상태·후보에서 endpoint-degree collision {dg['collision_rate']:.1%} vs 정확 동형 "
          f"ρ=1 {r1['collision_rate']:.1%}, ρ=2 {r2['collision_rate']:.1%}. "
          f"confusable-state는 deg {dg['confusable_state_rate']:.1%} vs ρ=1 {r1['confusable_state_rate']:.1%} / "
          f"ρ=2 {r2['confusable_state_rate']:.1%}.",
          f"- 정리가 요구하는 기준(정확 동형)에서도 collision·confusable이 0이 아니면, '국소 뷰가 일치하는데 "
          f"참 개선이 갈리는' 상황이 실측 분포에서 실제 발생함을 의미(ρ=2 confusable {r2['confusable_state_rate']:.1%}, "
          f"regret {r2['local_bayes_top1_regret']:.4f}). 논문에는 96.7%를 'degree-signature collision(완화 서명)'로 "
          f"명시하고, 정확 동형 수치를 정리와 직접 연결되는 통계로 병기할 것.",
          f"- 주의(프레임 차이): 원 exp_d5_33 상태는 band u0.4 eval-pool, 본 측정은 greedy 궤적 상태 — 그래서 "
          f"공정 비교는 반드시 재계산 deg 행과 하라. raw=`results/exp_d5_55_{tag}_raw.csv`, "
          f"summary=`results/exp_d5_55_{tag}_summary.csv`.\n"]
    md.write_text("\n".join(L), encoding="utf-8")
    log.info(f"wrote {md} ; summary:\n{sm[['part','collision_rate','confusable_state_rate','within_class_var_frac','local_bayes_top1_regret']]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--targets", type=int, default=10); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--T", type=int, default=15); ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--target-seed", type=int, default=9200)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info("SMOKE: targets2 seed1 T4 K8")
        run("smoke", 2, 1, 4, 8, 0, 1); aggregate("smoke"); return
    if a.aggregate:
        aggregate(a.tag); return
    log.info(f"rhoball: tag={a.tag} targets={a.targets} seeds={a.seeds} T={a.T} K={a.K} shard={a.shard}/{a.nshards}")
    run(a.tag, a.targets, a.seeds, a.T, a.K, a.shard, a.nshards, a.target_seed)


if __name__ == "__main__":
    main()
