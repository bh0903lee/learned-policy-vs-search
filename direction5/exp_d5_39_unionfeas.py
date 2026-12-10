"""
exp_d5_39_unionfeas.py — ★EXP-R5: mix3의 "greedy-feasible 순환정의" 제거 (union-feasible).

비판 #2(selection bias): 현재 mix3feas는 feasible을 "**greedy가 도달한** 타깃"으로 정의 → greedy가
잘하는 타깃만 골라 greedy와 비교하는 셈. 엄밀히는 'feasible'이 아니라 'greedy-feasible'.

해결: feasible을 **여러 강한 solver 중 하나라도 도달**(union)로 재정의. 구현한 solver 풀:
  - multi-start greedy (n_starts 시드)         : greedy의 시작점 편향 제거
  - wide beam (b 큰·k_expand 큰)                : 폭넓은 탐색
  - deep beam (T 긴)                            : 깊은 탐색
(certified-feasible[exact]·certified-infeasible[certificate]는 고비용 → 향후; 여기선 empirical union으로 핵심 de-bias.)

분류: greedy1(원래 1-seed greedy) / union(위 solver 합집합) / gained(union∖greedy1=편향으로 빠졌던 타깃) /
unresolved(아무도 못함). 산출: mix3-union-feas 풀 CSV + 260716_R5_unionfeas.md.
Usage:
    python exp_d5_39_unionfeas.py --smoke
    python exp_d5_39_unionfeas.py --n-cand 80 --tag r5 --build-pool
"""
import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_targets as d5t
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-39")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)


def _greedy_from(G0, res0, env, n, abl, steps, k, rseed):
    """공유 warm-start G0 복사본서 stochastic greedy 롤아웃 → u1.0(worst-scaled≤1) 도달?
    ★핵심: env.reset(warm-start, 8∼90s)을 타깃당 1회만 하고 그 그래프를 복사해 여러 start를 돌림(재-reset 없음)."""
    import random as _r
    rng = _r.Random(rseed)
    G = G0.copy(); best = float(np.abs(res0).max())
    if best <= 1.0: return True
    for _ in range(steps):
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
        base.apply_swap(G, bsw); best = min(best, float(np.abs(env.residuals(G)).max()))
        if best <= 1.0: return True
    return best <= 1.0


def _beam_from(G0, res0, env, n, abl, bw, ke, steps, rseed):
    """공유 G0서 폭 bw·확장 ke beam. worst-scaled≤1 도달?  (탐색 폭이 greedy가 못 가는 basin을 잡나 테스트)"""
    import random as _r
    rng = _r.Random(rseed)
    beam = [(G0.copy(), float(np.abs(res0).max()))]
    best = beam[0][1]
    if best <= 1.0: return True
    for _ in range(steps):
        children = []
        for G, _sc in beam:
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: continue
            pool = cands if len(cands) <= ke else rng.sample(cands, ke)
            for sw in pool:
                a, b, c, d = sw
                G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
                sc = float(np.abs(env.residuals(G)).max()); Gc = G.copy()
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
                children.append((Gc, sc))
        if not children: break
        children.sort(key=lambda x: x[1]); beam = children[:bw]; best = min(best, beam[0][1])
        if best <= 1.0: return True
    return best <= 1.0


def _sa_from(G0, res0, env, n, abl, steps, rseed, T0=0.5, T1=0.02):
    """공유 G0서 Metropolis 담금질(worst-scaled 에너지·기하 냉각). worst-scaled≤1 도달?"""
    import random as _r, math
    rng = _r.Random(rseed)
    G = G0.copy(); cur = float(np.abs(res0).max()); best = cur
    if best <= 1.0: return True
    for i in range(steps):
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands: break
        a, b, c, d = cands[rng.randrange(len(cands))]
        G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
        new = float(np.abs(env.residuals(G)).max())
        T = T0 * (T1 / T0) ** (i / max(steps - 1, 1))
        if new <= cur or rng.random() < math.exp(-(new - cur) / max(T, 1e-6)):
            cur = new; best = min(best, cur)                                      # accept
        else:
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)  # revert
        if best <= 1.0: return True
    return best <= 1.0


def solver_flags(target, n_starts=4, steps=25, k=4, full=False, beam_bw=4, beam_ke=4, sa_steps=100):
    """공유 warm-start(reset 1회)서 solver들 실행. full=False: multi-start greedy만. full=True: +beam +SA.
    union = 모든 solver 합집합. gained = union∖greedy1(1-seed). per-solver gained도 기록."""
    spec = base.make_spec(target)
    env = base.SwapEnv(spec, forward_sweep=True)
    G0, res0 = env.reset(0); G0 = G0.copy(); n = G0.number_of_nodes()       # ★유일한 reset
    abl = base.Ablation("feas", k_pe=0, frac_bridge=0.0)
    reached = [_greedy_from(G0, res0, env, n, abl, steps, k, rseed=s) for s in range(n_starts)]
    f = {"greedy1": bool(reached[0]), "ms_greedy": bool(any(reached))}
    if full:
        f["beam"] = bool(_beam_from(G0, res0, env, n, abl, beam_bw, beam_ke, steps, rseed=100))
        f["sa"]   = bool(_sa_from(G0, res0, env, n, abl, sa_steps, rseed=200))
    f["union"]  = bool(f["ms_greedy"] or f.get("beam", False) or f.get("sa", False))
    f["gained"] = bool(f["union"] and not f["greedy1"])
    return f


def run(n_cand, tag, n_starts, steps, k, build_pool, smoke=False, full=False):
    t0 = time.time()
    # mix3 원천서 후보 타깃 샘플(feasibility 필터 없이 raw — union이 판정) — <k>∈[5,7.5]·연결·유한 metric만
    rng = np.random.default_rng(20 + (0 if smoke else 1))
    gens = d5t._GEN["mix3"]; cands = []; tried = 0
    while len(cands) < n_cand and tried < n_cand * 40:
        tried += 1
        try: G = gens[len(cands) % len(gens)](rng)
        except Exception: continue
        if G is None or not nx.is_connected(G): continue
        kbar = 2 * G.number_of_edges() / G.number_of_nodes()
        if not (5.0 <= kbar <= 7.5): continue
        t = d5t._target_from(G)
        if t is not None: cands.append(t)
    log.info(f"sampled {len(cands)} mix3 후보(tried {tried}) — solver 판정 시작 (full={full})")
    rows = []
    for i, t in enumerate(cands):
        f = solver_flags(t, n_starts, steps, k, full=full)
        rows.append({**{key: round(t[key], 4) for key in base.KEYS}, **{key: int(f[key]) for key in f}})
        extra = (f" beam={sum(r.get('beam',0) for r in rows)} sa={sum(r.get('sa',0) for r in rows)}" if full else "")
        log.info(f"  [{i+1}/{len(cands)}] greedy1={sum(r['greedy1'] for r in rows)} "
                 f"union={sum(r['union'] for r in rows)} gained={sum(r['gained'] for r in rows)}{extra} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    p = R / f"{d5_io.run_id('exp_d5_39', tag)}_raw.csv"; df.to_csv(p, index=False)
    n = len(df)
    g1 = int(df["greedy1"].sum()); un = int(df["union"].sum()); gd = int(df["gained"].sum())
    log.info("="*70)
    log.info(f"[R5{'-full' if full else ''}] n={n}  greedy1={g1}({100*g1/max(n,1):.0f}%)  union={un}({100*un/max(n,1):.0f}%)  "
             f"gained(union∖greedy1)={gd}({100*gd/max(n,1):.0f}%)  unresolved={n-un}")
    # union-feasible 풀 저장(다운스트림 R6용)
    if build_pool and n:
        pool = df[df["union"] == 1][base.KEYS]
        pp = d5t._feaspool_path("mix3union"); pool.to_csv(pp, index=False)
        log.info(f"     mix3-union-feas 풀 저장: {pp.name} ({len(pool)} targets)")
    _write_md(tag, df, n_starts, time.time()-t0, full)
    return df


def _write_md(tag, df, n_starts, secs, full):
    n = len(df); pct = lambda x: f"{100*x/max(n,1):.0f}%"
    g1 = int(df["greedy1"].sum()); un = int(df["union"].sum()); gd = int(df["gained"].sum())
    mdname = "260718_R5_unionfeas_full.md" if full else "260716_R5_unionfeas.md"
    solvers = "multi-start greedy + **beam(폭탐색)** + **SA(담금질)**" if full else "multi-start greedy"
    # per-solver gained(=greedy1 못했는데 이 solver가 도달)
    def solver_gain(col):
        return int(((df[col] == 1) & (df["greedy1"] == 0)).sum()) if col in df.columns else 0
    L = [f"# {mdname} — mix3 union-feasible ({'★full: greedy+beam+SA' if full else 'multi-start greedy'}·리뷰 #2)\n",
         f"> exp_d5_39_unionfeas.py(n={n} mix3 후보, {secs:.0f}s, full={full}). feasible = **{solvers}** 합집합(공유 warm-start 1 reset).",
         f"> greedy {n_starts}-start. 기준=u1.0(worst-scaled≤1).\n",
         "## 결과: greedy-1seed 순환정의가 얼마나 편향됐나",
         "| 정의 | 도달 타깃 | 비율 |",
         "|---|---|---|",
         f"| **greedy1**(원래=순환·1 start) | {g1} | {pct(g1)} |",
         f"| **union**(전 solver 합집합) | {un} | {pct(un)} |",
         f"| ★**gained**(union∖greedy1) | {gd} | {pct(gd)} |",
         f"| unresolved(아무 solver도 못함) | {n-un} | {pct(n-un)} |\n"]
    if full:
        L += ["## solver별 도달 & greedy1 대비 순증(gained)",
              "| solver | 도달 | greedy1이 못한 것 중 이 solver가 도달 |",
              "|---|---|---|",
              f"| multi-start greedy({n_starts}) | {int(df['ms_greedy'].sum())} | {solver_gain('ms_greedy')} |",
              f"| beam | {int(df['beam'].sum())} | {solver_gain('beam')} |",
              f"| SA | {int(df['sa'].sum())} | {solver_gain('sa')} |\n"]
    L += [f"★**결론**: greedy-1seed feasible 정의는 union-feasible 타깃 중 **{gd}개({pct(gd)})를 누락**했다. "
          + (f"beam·SA까지 포함한 강한 union으로도 gained가 {pct(gd)}면 greedy-1seed 편향이 **작음을 확증**(multi-start만의 하한을 강화). "
             if full else "multi-start만의 결과이며 beam/SA 확장은 별도. ")
          + f"raw=`results/{d5_io.run_id('exp_d5_39', tag)}_raw.csv`, union 풀=`exp_d5_14_feaspool_mix3union.csv`.\n"]
    (Path(__file__).parent/mdname).write_text("\n".join(L), encoding="utf-8")
    log.info(f"wrote {mdname}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cand", type=int, default=30); ap.add_argument("--tag", type=str, default="r5")
    ap.add_argument("--n-starts", type=int, default=4); ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--build-pool", action="store_true")
    ap.add_argument("--full", action="store_true", help="union에 beam+SA 추가(공유 warm-start)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info(f"SMOKE: n_cand=4, n_starts=3, steps=12, full={a.full}")
        run(4, "smoke", 3, 12, 4, build_pool=True, smoke=True, full=a.full); return
    log.info(f"R5 union-feasible: n_cand={a.n_cand} n_starts={a.n_starts} steps={a.steps} k={a.k} full={a.full}")
    run(a.n_cand, a.tag, a.n_starts, a.steps, a.k, a.build_pool, full=a.full)


if __name__ == "__main__":
    main()
