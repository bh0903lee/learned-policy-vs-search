"""
exp_d5_64_bigsa.py — ★X2 (모의리뷰2 R1): "못 찾은 게 아니라 안 찾아본 것 아닌가" — solver 예산 민감도.

리뷰 R1: "타깃의 99%는 어떤 solver도 못 갔다"의 solver 예산이 짧다(greedy 30·SA 150걸음; 관행은
수만~수십만). + _greedy_feasible의 조기기각 상수 0.28/걸음의 근거 부재.

설계 (대응책 260807 §X2):
  A) 대예산 SA 재수색: exp_d5_51(pool B) 결과에서 CERT-OK·UNREACHED 표본 100개(uniform 60·mix3 40,
     결정론 층화)에 SA 총 10⁵ swap(재시작 4 × 25k, 기하 냉각 T0=0.5→0.01)을 투입 → 회수율.
     exp_d5_39/51._sa_from 확장: 같은 warm-start(reset seed 0)·같은 에너지(worst-scaled u1.0 잔차 max),
     차이 = ①대예산 ②후보샘플이 laplacian_pe 없는 직접 샘플(스텝비용 절감; 탐색공간 동일 degree-preserving
     swap) ③연결성 보존 가드(비연결 move 기각 — '찾았다' 판정의 건전성 보장; d5_51 사다리엔 없던 가드라
     보수적 방향 아님을 md에 명시). 타깃별 진행 append + 라벨 멱등 재개(d5_51 관행).
  B) 0.28 상수 근거: d5_targets._greedy_feasible과 동일 설정(greedy k=4, steps 30)의 실측 스텝당 개선
     ΔW 분포를 pool B 표본 40개에서 산출(--stepdist) → 조기기각 상수가 상위분위 개선율인지 검증.

산출: results/exp_d5_64_{tag}_raw_shard{i}.csv(+ _targets.csv, _stepdist.csv) → --aggregate가
      회수율(Wilson CI)·개선분포 → 260807_X2_bigsa.md.
Usage:
    python exp_d5_64_bigsa.py --smoke
    python exp_d5_64_bigsa.py --tag b2 --shard 0 --nshards 10      # 본실험(샤드 병렬)
    python exp_d5_64_bigsa.py --tag b2 --stepdist                  # B) 상수 근거(1잡)
    python exp_d5_64_bigsa.py --tag b2 --aggregate
"""
import argparse, logging, math, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-64")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
EXP = "exp_d5_64"; KEYS = base.KEYS
SRC_RAW = R / "exp_d5_51_b_raw.csv"                                # A1 certpartition pool B 정본
U_REPORT = [1.0, 0.6, 0.4]
W_STOP = 0.4


def _rand_swap(G, rng, tries=60):
    """degree-preserving 유효 swap 1개 직접 샘플(laplacian_pe 없는 경량판; 탐색공간은 sample_candidates와 동일)."""
    edges = list(G.edges())
    for _ in range(tries):
        a, b = edges[rng.integers(len(edges))]
        c, d = edges[rng.integers(len(edges))]
        if len({a, b, c, d}) < 4 or G.has_edge(a, d) or G.has_edge(c, b):
            continue
        return a, b, c, d
    return None


def big_sa(env, G0, res0, budget, restarts, seed, T0=0.5, T1=0.01):
    """warm-start G0서 재시작 restarts회 × budget/restarts 스텝 기하냉각 SA. 연결성 보존.
    반환: (w_best, res_best, first_step_u10, n_eval)."""
    best = (float(np.abs(res0).max()), np.abs(res0).copy())
    first10 = 0 if best[0] <= 1.0 else -1
    steps = max(budget // max(restarts, 1), 1)
    n_eval = 0; g_step = 0
    for r in range(restarts):
        rng = np.random.default_rng(seed * 1000 + r)
        G = G0.copy(); cur = float(np.abs(res0).max())
        for i in range(steps):
            g_step += 1
            if best[0] <= W_STOP:
                return best[0], best[1], first10, n_eval
            sw = _rand_swap(G, rng)
            if sw is None:
                break
            a, b, c, d = sw
            G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
            if not nx.is_connected(G):                             # 연결성 보존(건전성 가드)
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
                continue
            res = env.residuals(G); new = float(np.abs(res).max()); n_eval += 1
            T = T0 * (T1 / T0) ** (i / max(steps - 1, 1))
            if new <= cur or rng.random() < math.exp(-(new - cur) / max(T, 1e-6)):
                cur = new
                if new < best[0]:
                    best = (new, np.abs(res).copy())
                    if best[0] <= 1.0 and first10 < 0:
                        first10 = g_step
            else:
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    return best[0], best[1], first10, n_eval


# ── 표본 선정(결정론 층화·멱등) ───────────────────────────────────────────────
def build_targets(tag, n_uniform=60, n_mix3=40):
    p = R / f"{d5_io.run_id(EXP, tag)}_targets.csv"
    if p.exists():
        return pd.read_csv(p)
    df = pd.read_csv(SRC_RAW)
    un = df[df["cls_u10"] == "OK_UNREACHED"]
    rng = np.random.default_rng(640)
    parts = []
    for src, n in (("uniform", n_uniform), ("mix3", n_mix3)):
        g = un[un["source"] == src].sort_values("idx")
        take = g.iloc[sorted(rng.choice(len(g), size=min(n, len(g)), replace=False))]
        parts.append(take)
    out = pd.concat(parts, ignore_index=True)[["idx", "source", "label"] + KEYS + ["cert_margin", "w_best"]]
    out = out.rename(columns={"w_best": "w_prior"})
    out.to_csv(p, index=False)
    log.info(f"targets fixed: {len(out)} ({out.source.value_counts().to_dict()}) -> {p.name}")
    return out


def run_shard(tag, shard, nshards, budget, restarts):
    items = build_targets(tag)
    mine = [(i, r) for i, (_, r) in enumerate(items.iterrows()) if i % nshards == shard]
    sp = R / f"{d5_io.run_id(EXP, tag)}_raw_shard{shard}.csv"
    done = set(pd.read_csv(sp)["label"].astype(str)) if sp.exists() else set()
    if done: log.info(f"shard{shard}: resume, {len(done)} done")
    t0 = time.time()
    for j, (i, r) in enumerate(mine):
        if str(r["label"]) in done: continue
        t = {k: float(r[k]) for k in KEYS}
        spec = base.make_spec(t); env = base.SwapEnv(spec, forward_sweep=True)
        G0, res0 = env.reset(0); G0 = G0.copy()                    # d5_51과 동일 warm-start(seed 0)
        ts = time.time()
        w, resv, first10, n_eval = big_sa(env, G0, res0, budget, restarts, seed=int(r["idx"]))
        row = dict(idx=int(r["idx"]), source=r["source"], label=r["label"],
                   **{k: round(t[k], 5) for k in KEYS},
                   w_prior=round(float(r["w_prior"]), 4), w_sa=round(w, 4),
                   improved=round(float(r["w_prior"]) - w, 4),
                   **{f"rec_u{str(u).replace('.', '')}": int(w <= u) for u in U_REPORT},
                   first_step_u10=first10, n_eval=n_eval, budget=budget, restarts=restarts,
                   binding=KEYS[int(np.argmax(resv))], secs=round(time.time() - ts, 1))
        pd.DataFrame([row]).to_csv(sp, mode="a", header=not sp.exists(), index=False)
        log.info(f"  [{shard}:{j+1}/{len(mine)}] {r['source']}/{r['label']} w {row['w_prior']:.2f}->{w:.2f} "
                 f"rec_u10={row['rec_u10']} ({time.time()-t0:.0f}s)")
    log.info(f"shard{shard} done ({time.time()-t0:.0f}s)")


# ── B) 0.28 상수 근거: greedy 스텝당 개선 분포 ─────────────────────────────────
def run_stepdist(tag, n_targets=40, steps=30, k=4):
    p = R / f"{d5_io.run_id(EXP, tag)}_stepdist.csv"
    if p.exists():
        log.info(f"[skip] {p.name} exists"); return
    pool = pd.read_csv(R / "exp_d5_51_pool_B_b.csv") if (R / "exp_d5_51_pool_B_b.csv").exists() else pd.read_csv(SRC_RAW)
    pool = pool[pool["source"].isin(["uniform", "mix3", "ws"])]
    rng = np.random.default_rng(641)
    pick = pool.iloc[sorted(rng.choice(len(pool), size=min(n_targets, len(pool)), replace=False))]
    import random as _r
    abl = base.Ablation("stepdist", k_pe=0, frac_bridge=0.0)
    rows = []; t0 = time.time()
    for n_i, (_, r) in enumerate(pick.iterrows()):
        t = {kk: float(r[kk]) for kk in KEYS}
        env = base.SwapEnv(base.make_spec(t), forward_sweep=True)
        G, res = env.reset(0); G = G.copy(); n = G.number_of_nodes()
        w = float(np.abs(res).max()); rr = _r.Random(0)
        for st in range(steps):                                    # _greedy_feasible과 동일 (k=4 masked greedy)
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool_c = cands if len(cands) <= k else rr.sample(cands, k)
            bsw, bsc = None, 1e9
            for sw in pool_c:
                a, b, c, d = sw
                G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
                sc = float(np.abs(env.residuals(G)).max())
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
                if sc < bsc: bsc, bsw = sc, sw
            base.apply_swap(G, bsw)
            w_new = float(np.abs(env.residuals(G)).max())
            rows.append(dict(target=str(r.get("label", n_i)), source=r.get("source", "?"), step=st,
                             w_before=round(w, 4), dW=round(w - w_new, 4)))
            w = w_new
        log.info(f"  [stepdist {n_i+1}/{len(pick)}] w_end={w:.2f} ({time.time()-t0:.0f}s)")
    pd.DataFrame(rows).to_csv(p, index=False)
    log.info(f"wrote {p.name} ({len(rows)} steps)")


def wilson(kk, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    ph = kk / n; dn = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / dn; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / dn
    return (max(0.0, c - h), min(1.0, c + h))


def aggregate(tag):
    shards = sorted(R.glob(f"{d5_io.run_id(EXP, tag)}_raw_shard*.csv"))
    if not shards:
        print("[aggregate] no shard files"); return
    df = pd.concat([pd.read_csv(s) for s in shards]).sort_values("idx").reset_index(drop=True)
    df.to_csv(R / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    smoke = "smoke" in (tag or "")
    bud = int(df["budget"].iloc[0]); rst = int(df["restarts"].iloc[0])
    L = [f"# 260807_X2_bigsa.md — 대예산 SA 재수색: OK·UNREACHED 회수율 (모의리뷰2 X2·R1, tag={tag})\n",
         f"> exp_d5_64_bigsa.py. exp_d5_51(pool B)의 CERT-OK·UNREACHED에서 층화표본 {len(df)}개"
         f"(uniform·mix3), SA 총 {bud:,} swap(재시작 {rst}·기하냉각·연결성 보존·동일 warm-start seed 0). "
         f"기존 사다리(greedy30·MS4·beam·SA150) 대비 예산 ~{bud//150}× 확대.\n",
         "## 회수율 (w_SA ≤ u; 이전 사다리 전부 미도달이던 표본)\n",
         "| source | n | u1.0 회수 | u0.6 | u0.4 | w 중앙값(사다리→SA) |", "|---|---|---|---|---|---|"]
    for src, g in df.groupby("source"):
        n = len(g); r10 = int(g["rec_u10"].sum())
        lo, hi = wilson(r10, n)
        L.append(f"| {src} | {n} | {r10} ({100*r10/n:.0f}%, CI {100*lo:.0f}–{100*hi:.0f}%) | "
                 f"{int(g['rec_u06'].sum())} | {int(g['rec_u04'].sum())} | "
                 f"{g['w_prior'].median():.2f}→{g['w_sa'].median():.2f} |")
    n = len(df); r10 = int(df["rec_u10"].sum()); lo, hi = wilson(r10, n)
    L += [f"| **전체** | {n} | **{r10} ({100*r10/n:.0f}%, CI {100*lo:.0f}–{100*hi:.0f}%)** | "
          f"{int(df['rec_u06'].sum())} | {int(df['rec_u04'].sum())} | "
          f"{df['w_prior'].median():.2f}→{df['w_sa'].median():.2f} |",
          f"\n개선폭: ΔW 중앙값 {df['improved'].median():.2f}, P90 {df['improved'].quantile(0.9):.2f}, "
          f"최대 {df['improved'].max():.2f}. 회수 표본의 회수 시점(swap 수) 중앙값: "
          + (f"{df[df.rec_u10==1]['first_step_u10'].median():.0f}" if r10 else "—") + ".\n"]
    # B) stepdist
    ps = R / f"{d5_io.run_id(EXP, tag)}_stepdist.csv"
    if ps.exists():
        sd = pd.read_csv(ps); pos = sd[sd["dW"] > 0]["dW"]
        L += ["## B) _greedy_feasible 조기기각 상수 0.28/걸음의 실측 근거\n",
              f"> 동일 설정(masked greedy k=4, steps 30) {sd['target'].nunique()}타깃 {len(sd)}스텝의 스텝당 개선 ΔW 분포.\n",
              "| 통계 | ΔW(전체) | ΔW(개선 스텝만) |", "|---|---|---|",
              f"| 평균 | {sd['dW'].mean():.3f} | {pos.mean():.3f} |",
              f"| 중앙값 | {sd['dW'].median():.3f} | {pos.median():.3f} |",
              f"| P90 | {sd['dW'].quantile(0.9):.3f} | {pos.quantile(0.9):.3f} |",
              f"| P95 | {sd['dW'].quantile(0.95):.3f} | {pos.quantile(0.95):.3f} |",
              f"| 최대 | {sd['dW'].max():.3f} | {pos.max():.3f} |",
              f"\n→ 0.28은 실측 분포의 P{100*float((sd['dW']<0.28).mean()):.0f} 지점"
              f"(개선 스텝만 기준 P{100*float((pos<0.28).mean()):.0f}) — '스텝당 best-case 개선'으로서의 "
              "타당성 여부를 이 분위로 판단. 조기기각은 best>u+0.28·steps일 때만이라 과대 상수일수록 보수적"
              "(덜 기각) 방향임도 명시.\n"]
    rate = 100 * r10 / max(n, 1)
    L += ["## 판정\n",
          (f"★**{bud//1000}k-swap SA로도 회수 {rate:.0f}%** — 미도달의 대부분이 '수색 부족'이 아니라 "
           "**구조벽**임을 확증. 본문 99%-미도달 서술에 '10⁵-swap SA 재수색서도 회수 " + f"{rate:.0f}%'를 추가."
           if rate < 10 else
           f"★**회수율 {rate:.0f}%** — '99% 미도달'을 '이 예산(사다리) 기준'으로 정정하고 대예산 회수율을 "
           "명시(정직한 한정). certificate-설명 불가 클래스의 해석을 재검토."),
          f"\nraw=`results/{d5_io.run_id(EXP, tag)}_raw.csv`, 표본=`results/{d5_io.run_id(EXP, tag)}_targets.csv`"
          + (f", stepdist=`results/{ps.name}`" if ps.exists() else "") + ".\n"]
    name = "260807_X2_bigsa" + ("_smoke" if smoke else "")
    out = (R / f"{name}.md") if smoke else (Path(__file__).parent / f"{name}.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"[aggregate] {tag}: n={n} rec_u10={r10} ({rate:.0f}%) → wrote {out.name}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="b2")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=10)
    ap.add_argument("--budget", type=int, default=100_000); ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--stepdist", action="store_true"); ap.add_argument("--stepdist-targets", type=int, default=40)
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: 표본 3(u60·m40 층화 축소), budget 400·재시작 2 + stepdist 2타깃·6스텝")
        for sfx in ("targets.csv", "raw_shard0.csv", "stepdist.csv"):
            (R / f"{d5_io.run_id(EXP, 'smoke')}_{sfx}").unlink(missing_ok=True)
        build_targets("smoke", n_uniform=2, n_mix3=1)
        run_shard("smoke", 0, 1, 400, 2)
        run_stepdist("smoke", n_targets=2, steps=6, k=4)
        df = aggregate("smoke")
        # 주의: w_prior는 d5_51 사다리(beam 포함)의 best라 소예산 SA가 못 미칠 수 있음 → 단조 비교는 비검증
        assert df is not None and len(df) == 3 and df["rec_u10"].isin([0, 1]).all() and (df["n_eval"] > 0).all()
        log.info("SMOKE OK"); return
    if a.stepdist:
        d5_io.save_manifest(EXP, a.tag + "_stepdist", dict(n_targets=a.stepdist_targets))
        run_stepdist(a.tag, n_targets=a.stepdist_targets); return
    d5_io.save_manifest(EXP, a.tag, dict(shard=a.shard, nshards=a.nshards, budget=a.budget, restarts=a.restarts))
    run_shard(a.tag, a.shard, a.nshards, a.budget, a.restarts)


if __name__ == "__main__":
    main()
