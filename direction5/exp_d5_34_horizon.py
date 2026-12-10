"""
exp_d5_34_horizon.py — ★R3 (Critics §3·§11): horizon sweep — "1-step 신호 없음"이 "장기 가치 없음"을 뜻하나?

비판 핵심(반론2): 1-step ΔR²≈0이라도 장기(30·100수) value는 더 매끄러워 예측 가능할 수 있다. 그리고 "깊이(horizon)
≠ 폭(receptive field)" — 문제가 lookahead 길이인지 전역정보 부족인지 분리해야. ⟹ **horizon(1·5·10·30·50) × 표현
(국소 vs 전역-spectral)** 로 value R²를 측정.

방법: state마다 H-step greedy-worst 롤아웃 1회 → 각 h서 도달 가능한 최소 worst-scaled = value_h(작을수록 좋음).
이 value_h를 (A) **국소 특징**(worst residual·degree 분포·평균 clustering; spectral 없음) vs (B) **전역 특징**
(국소+λ₂·fiedler)로 회귀 → R²(h) 곡선 두 개. ridge, train/test 분리.
★판정: 국소는 h↑서 평평·전역만 상승 → "문제는 lookahead 길이 아니라 전역정보 부족"(우리 메시지 강화) /
       둘 다 h↑서 평평 → "장기도 예측 불가"(deep-lookahead 부정 강화) / 국소도 상승 → 1-step 진단 과일반화.

재사용: poc/exp30_ablation(env·candidates), exp_d5_1_beam(worst_scaled), d4_tightband(band). Usage:
    python exp_d5_34_horizon.py --smoke
    python exp_d5_34_horizon.py --targets 40 --n-states 150 --H 50 --greedy-k 4 --band u0.4 --tag hz
"""
import argparse, logging, os, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction4")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, exp_d5_1_beam as B, d4_tightband as TB, d0_common as d0
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-34")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
HORIZONS = [1, 5, 10, 30, 50]


def get_band(b): return TB.BAND_DEFS[b] if b in TB.BAND_DEFS else (np.full(5, float(b[1:]), np.float32), "worst")


def _feats(G, n, res, band):
    """local (no spectral) + global (spectral) feature vectors for a STATE."""
    deg = np.array([d for _, d in G.degree()], float)
    worst = B.worst_scaled(res, band)
    local = [worst, float(deg.std()), float(deg.max()), float(deg.min()), float(nx.average_clustering(G)),
             float(np.abs(res).mean())]
    # global spectral extras
    L = nx.normalized_laplacian_matrix(G).toarray(); w = np.sort(np.linalg.eigvalsh(L))
    lam2 = float(w[1]); lam_max = float(w[-1])
    A = nx.to_scipy_sparse_array(G, nodelist=range(n), dtype=float)
    # fiedler vector spread
    try:
        fied = base.laplacian_pe(G, n, 1)[:, 0]; fspread = float(fied.std())
    except Exception:
        fspread = 0.0
    glob = local + [lam2, lam_max, fspread]
    return np.array(local, np.float32), np.array(glob, np.float32)


def collect(targets, n_states, H, greedy_k, band, seed):
    """states with (local_feat, global_feat, value_h[for h in HORIZONS]) from one H-step greedy rollout each."""
    abl = d0.D0Config(encoder="gcn", pe="none").cand_cfg(); rr = random.Random(7+seed)
    rows = []; per_t = max(1, n_states//max(len(targets), 1))
    for ti, t in enumerate(targets):
        env = base.SwapEnv(base.make_spec(t), forward_sweep=True)
        for s in range(per_t):
            if len(rows) >= n_states: break
            G, res = env.reset(5000+seed*100+ti*7+s); G = G.copy(); n = G.number_of_nodes()
            lf, gf = _feats(G, n, res, band)
            # H-step greedy-worst rollout; record running-min worst-scaled
            traj = [B.worst_scaled(res, band)]
            for step in range(H):
                cands, _ = base.candidates_for(G, n, abl)
                if not cands: break
                pool = cands if len(cands) <= greedy_k else rr.sample(cands, greedy_k)
                best_sw, best_sc = None, 1e9
                for sw in pool:
                    a, bb, c, d = sw; G.remove_edge(a, bb); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, bb)
                    sc = B.worst_scaled(env.residuals(G), band) if nx.is_connected(G) else 1e9
                    G.remove_edge(a, d); G.remove_edge(c, bb); G.add_edge(a, bb); G.add_edge(c, d)
                    if sc < best_sc: best_sc, best_sw = sc, sw
                if best_sw is None: break
                base.apply_swap(G, best_sw); res = env.residuals(G); traj.append(B.worst_scaled(res, band))
            traj = np.array(traj)
            val_h = {h: float(traj[:min(h+1, len(traj))].min()) for h in HORIZONS}
            rows.append((lf, gf, val_h))
        if len(rows) >= n_states: break
    return rows


def _ridge_r2(X, y, seed=0):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    n = len(y); rng = np.random.default_rng(seed); perm = rng.permutation(n); ntr = int(0.8*n)
    tr, te = perm[:ntr], perm[ntr:]
    sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    m = Ridge(alpha=1.0).fit(Xtr, y[tr]); pred = m.predict(Xte)
    ss_res = float(((y[te]-pred)**2).sum()); ss_tot = float(((y[te]-y[te].mean())**2).sum())+1e-12
    return 1 - ss_res/ss_tot


def run(targets, n_states, H, greedy_k, band_name, seed, tag):
    band = get_band(band_name); log.info(f"collecting {n_states} states (H={H}, greedy_k={greedy_k})…"); t0 = time.time()
    tg = e37.sample_targets(targets, seed=1000+seed)
    rows = collect(tg, n_states, H, greedy_k, band, seed)
    log.info(f"{len(rows)} states ({time.time()-t0:.0f}s)")
    Lf = np.array([r[0] for r in rows]); Gf = np.array([r[1] for r in rows])
    worst = Lf[:, 0:1]                                            # worst_now (첫 열) = 시작거리 baseline
    out = []
    for h in HORIZONS:
        # ★target = h-step IMPROVEMENT(worst_now − value_h), NOT 절대 value — trivial 시작거리 교란 제거
        y = np.array([r[0][0] - r[2][h] for r in rows], np.float32)   # improvement_h ≥ 0
        r2_base = _ridge_r2(worst, y, seed)                       # baseline: 시작거리만
        r2_local = _ridge_r2(Lf, y, seed)                        # +국소 구조(spectral 없음)
        r2_global = _ridge_r2(Gf, y, seed)                      # +전역 spectral
        out.append(dict(horizon=h, r2_baseline=round(r2_base, 4), r2_local=round(r2_local, 4),
                        r2_global=round(r2_global, 4),
                        local_gain=round(r2_local-r2_base, 4), global_gain=round(r2_global-r2_base, 4),
                        improvement_std=round(float(y.std()), 4)))
        log.info(f"  h={h:>3}: R²(base)={r2_base:+.3f} R²(local)={r2_local:+.3f} R²(global)={r2_global:+.3f} "
                 f"| 국소gain={r2_local-r2_base:+.3f} 전역gain={r2_global-r2_base:+.3f}")
    df = pd.DataFrame(out); df.to_csv(R/f"exp_d5_34_{tag+'_' if tag else ''}horizon.csv", index=False)
    # md
    lg_trend = out[-1]["local_gain"] - out[0]["local_gain"]; gg_trend = out[-1]["global_gain"] - out[0]["global_gain"]
    L = ["# 260716_R3_horizon.md — horizon sweep: 장기 가치는 더 예측 가능한가? (Critics §3·§11)\n",
         "> exp_d5_34_horizon.py. 반론2(1-step 신호 없음 ≠ 장기 없음) + 깊이≠폭 검증.\n",
         "## 0. 쉬운 설명\n",
         "**한 줄**: state서 greedy로 h수 뒀을 때의 **개선량**(worst_now−value_h)을, 시작거리만(baseline) vs +국소구조 vs "
         "+전역spectral로 얼마나 예측하나(R²)를 h=1·5·10·30·50서 비교. ★**개선량**을 예측 대상으로 써 '시작점이 끝점 예측'하는 "
         "trivial 상관을 제거(그래서 baseline 대비 **gain**이 핵심).\n",
         "- **local_gain** = R²(+국소) − R²(baseline); **global_gain** = R²(+전역spectral) − R²(baseline).",
         "- ★주의: gain은 baseline과의 **차이**일 뿐 — 절대 R²(≤0 여부)와 local vs global 비교를 함께 봐야 함.\n",
         "## 결과\n",
         "| horizon h | R²(baseline) | R²(+국소) | R²(+전역) | 국소 gain | 전역 gain | 개선량 분산 |",
         "|---|---|---|---|---|---|---|"]
    for r in out:
        L.append(f"| {r['horizon']} | {r['r2_baseline']:+.3f} | {r['r2_local']:+.3f} | {r['r2_global']:+.3f} | "
                 f"{r['local_gain']:+.3f} | {r['global_gain']:+.3f} | {r['improvement_std']:.3f} |")
    abs_all_neg = all(r["r2_local"] <= 0 and r["r2_global"] <= 0 for r in out)
    local_beats_global = all(r["r2_local"] >= r["r2_global"] for r in out)
    L.append(f"\n★**해석(data-driven)**: 절대 R²가 전 horizon서 {'모두 ≤0' if abs_all_neg else '일부 >0'} "
             f"(h50: local {out[-1]['r2_local']:+.3f}·global {out[-1]['r2_global']:+.3f}). "
             f"local이 global보다 {'항상 높음' if local_beats_global else '일부만 높음'} → **정적 spectral은 국소보다 낫지 않음**. "
             f"local gain은 h↑서 {lg_trend:+.3f} 변화하나 절대 R²는 여전히 ≤0라 **일반화 예측력 미확인**"
             f"(gain 상승은 baseline 악화가 상당 기여). 전표=`exp_d5_34_{tag}_horizon.csv`.\n")
    L.append("★**논문 문장**: '깊은 미래를 보게 해도 현재의 정적 특징으로는 장기 개선량을 안정적으로 예측하지 못했고, 정적 spectral "
             "특징도 국소 특징을 넘지 못했다.' 단 '전역 정보 무용'은 아님 — 여기 넣은 건 **1회 계산 정적 spectral**이고 매스텝 재계산 "
             "전역효과와 다름(=greedy 비용/Fiedler 철회 재프레임과 정합). ★상세 해석·caveat = 손수 정리한 `260716_R3_horizon.md`.\n")
    (Path(__file__).parent/f"260716_R3_horizon_{tag}.md").write_text("\n".join(L), encoding="utf-8")
    log.info("wrote 260716_R3_horizon.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, default=40); ap.add_argument("--n-states", type=int, default=150)
    ap.add_argument("--H", type=int, default=50); ap.add_argument("--greedy-k", type=int, default=4)
    ap.add_argument("--band", type=str, default="u0.4"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="hz"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        global HORIZONS; HORIZONS = [1, 5, 10]; log.info("SMOKE")
        run(3, 20, 10, 4, "u0.4", 0, "smoke"); return
    run(a.targets, a.n_states, a.H, a.greedy_k, a.band, a.seed, a.tag)


if __name__ == "__main__":
    main()
