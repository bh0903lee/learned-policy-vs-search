"""
exp_d5_41_native_kbar.py — ★⟨k⟩ 고정 vs native 매칭 feasibility probe (사용자 통찰 검증).

질문(사용자): "R6서 soft_rgg가 infeasible(0/80)인 건 ⟨k⟩=6 고정 탓 아니냐? 각 타깃을 자기 native ⟨k⟩서
warm-start하면(차수 보존 유지) feasible해지지 않나?"

검증: family별 타깃을 자기 native ⟨k⟩와 함께 샘플 → **동일 타깃**을 (a)⟨k⟩=6 고정 (b)native ⟨k⟩ 두 조건서
multi-start greedy feasibility(u1.0 도달) 측정. native서 feasible율이 크게 오르면 → soft_rgg infeasibility는
문제구조가 아니라 **⟨k⟩=6 고정의 산물**임을 확증(차수 변경 action 없이도 native 매칭으로 해결).

재사용: exp_d5_39._greedy_from(공유 warm-start multi-start greedy). base.make_spec(target, avg_degree=kbar).
산출: results/exp_d5_41_native_kbar.csv + 260718_native_kbar.md.
Usage:
    python exp_d5_41_native_kbar.py --smoke
    python exp_d5_41_native_kbar.py --n-per-fam 20 --n-starts 4 --steps 25
"""
import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base
import d5_targets as d5t
from exp_d5_39_unionfeas import _greedy_from
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-41")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
FAMILIES = ["soft_rgg", "sbm", "holme_kim"]
FAM_OFFSET = {"soft_rgg": 100, "sbm": 200, "holme_kim": 300}   # 고정 시드 오프셋(hash 비결정성 회피)


def _sample_with_kbar(fam, n, seed, kmin=4.5, kmax=9.5):
    """family서 n개 타깃을 (5-metric dict, native ⟨k⟩) 쌍으로 샘플.
    ★⟨k⟩ 범위 넓힘([4.5,9.5]) — soft_rgg의 자연 ⟨k⟩~7.4를 포함해야 '고정6 vs native' 대비가 의미 있음
    (기존 [5,7.5]는 soft_rgg를 ~6.9로 잘라 native 효과를 못 봄)."""
    rng = np.random.default_rng(seed + 1); gens = d5t._GEN[fam]; out = []; tried = 0
    while len(out) < n and tried < n * 60:
        tried += 1
        try: G = gens[len(out) % len(gens)](rng)
        except Exception: continue
        if G is None or not nx.is_connected(G): continue
        kbar = 2 * G.number_of_edges() / G.number_of_nodes()
        if not (kmin <= kbar <= kmax): continue
        t = d5t._target_from(G)
        if t is not None: out.append((t, float(kbar)))
    return out


def _feasible_at(target, kbar, steps, k, n_starts):
    """target을 avg_degree=kbar warm-start서 multi-start greedy로 u1.0 도달 가능? (kbar=None → 기본 ⟨k⟩=6)"""
    spec = base.make_spec(target, avg_degree=kbar)
    env = base.SwapEnv(spec, forward_sweep=True)
    G0, res0 = env.reset(0); G0 = G0.copy(); n = G0.number_of_nodes()
    abl = base.Ablation("feas", k_pe=0, frac_bridge=0.0)
    return any(_greedy_from(G0, res0, env, n, abl, steps, k, rseed=s) for s in range(n_starts))


def run(n_per_fam, n_starts, steps, k, tag, seed=0):
    t0 = time.time(); rows = []
    for fam in FAMILIES:
        pairs = _sample_with_kbar(fam, n_per_fam, seed + FAM_OFFSET[fam])
        log.info(f"[{fam}] {len(pairs)} 타깃 샘플(native ⟨k⟩ 평균 {np.mean([kb for _,kb in pairs]):.2f})")
        for i, (t, kbar) in enumerate(pairs):
            fx = _feasible_at(t, 6.0, steps, k, n_starts)       # 고정 ⟨k⟩=6
            nv = _feasible_at(t, kbar, steps, k, n_starts)      # native ⟨k⟩
            rows.append(dict(family=fam, i=i, kbar=round(kbar, 3), feas_fixed6=int(fx), feas_native=int(nv)))
            log.info(f"  [{fam} {i+1}/{len(pairs)}] ⟨k⟩={kbar:.2f}  fixed6={int(fx)}  native={int(nv)} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows); df.to_csv(R/f"exp_d5_41_{tag}.csv", index=False)
    _write_md(df, tag, time.time()-t0)
    return df


def _write_md(df, tag, secs):
    L = ["# 260718_native_kbar.md — ⟨k⟩ 고정 vs native 매칭 feasibility (사용자 통찰 검증)\n",
         f"> exp_d5_41_native_kbar.py({secs:.0f}s). 동일 타깃을 ⟨k⟩=6 고정 vs 자기 native ⟨k⟩서 warm-start → multi-start greedy feasibility(u1.0).",
         "> 차수 보존 유지(degree-changing action 아님) — native ⟨k⟩ warm-start만 바꿈.\n",
         "## family별 feasible율 (%)",
         "| family | 타깃수 | native ⟨k⟩(평균) | **⟨k⟩=6 고정** | **native 매칭** |",
         "|---|---|---|---|---|"]
    for fam in FAMILIES:
        sub = df[df["family"] == fam]
        if not len(sub): continue
        L.append(f"| {fam} | {len(sub)} | {sub['kbar'].mean():.2f} | {100*sub['feas_fixed6'].mean():.0f}% | "
                 f"**{100*sub['feas_native'].mean():.0f}%** |")
    sr = df[df["family"] == "soft_rgg"]
    fx = 100*sr['feas_fixed6'].mean() if len(sr) else 0; nv = 100*sr['feas_native'].mean() if len(sr) else 0
    # ★데이터 기반 판정(하드코딩 금지): native가 실제로 올랐나 비교
    if nv - fx >= 15:
        verdict = (f"soft_rgg feasible율 {fx:.0f}%(고정6)→**{nv:.0f}%(native)로 급증** ⟹ infeasibility는 ⟨k⟩=6 고정의 산물, "
                   "native-⟨k⟩ 매칭(차수 보존)만으로 feasible. degree-changing action 불필요.")
    else:
        verdict = (f"soft_rgg feasible율 {fx:.0f}%(고정6)→**{nv:.0f}%(native), 거의 변화 없음** ⟹ ★native-⟨k⟩ 매칭(평균차수만)은 "
                   "**충분조건 아님** — 차수 SEQUENCE + 기하가 함께 원인. per-target 차수시퀀스 매칭 또는 degree-changing action 필요(후속). "
                   "R6 soft_rgg/HK fold degeneracy는 native-⟨k⟩만으론 못 고침.")
    L.append(f"\n★**결론**: {verdict} raw=`results/exp_d5_41_{tag}.csv`.\n")
    (Path(__file__).parent/"260718_native_kbar.md").write_text("\n".join(L), encoding="utf-8")
    log.info("wrote 260718_native_kbar.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-fam", type=int, default=20); ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--steps", type=int, default=25); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--tag", type=str, default="probe"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info("SMOKE: n_per_fam=2, n_starts=2, steps=10")
        run(2, 2, 10, 4, "smoke"); return
    log.info(f"native-⟨k⟩ probe: n_per_fam={a.n_per_fam} n_starts={a.n_starts} steps={a.steps}")
    run(a.n_per_fam, a.n_starts, a.steps, a.k, a.tag)


if __name__ == "__main__":
    main()
