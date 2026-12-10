"""
exp_d5_36_dynfiedler.py — ★T2-2 / E-A (리뷰 M1·R1-Q1): 매 스텝 재계산 Fiedler-endpoint value 정책.

리뷰 R1-Q1: "현재 상태의 Fiedler 벡터를 매 스텝 재계산해 입력으로 주면? — 비싼특징+값싼정책의 자연스러운 중간점."
기존 value_fiedler는 Fiedler PE를 GCN mean-pool로 흡수 → endpoint 신호 희석·후보 G'마다 Fiedler 재계산(비쌈).
E-A는 더 직접적: **매 스텝 현재 G의 Fiedler u를 1회 재계산(~11ms)** 후, 각 후보 swap을 그 **endpoint 성분**
(1차 섭동상 Δλ2 신호: (u_a−u_b)·(u_c−u_d) 등)으로 직접 채점 — greedy(K×111ms full residual)보다 훨씬 쌈.

★사전 등록 판독 2개(response M1):
  (1) 만족률(vs random/greedy): 동적 Fiedler-endpoint가 국소 특징 대비 예측/순위/closed-loop를 개선하나?
  (2) 총 평가 비용: 매 스텝 Fiedler eig 1회(~11ms) vs greedy K×full-residual(~K·111ms).
★사전 예측: 개선되면 → "값싼 per-step 전역특징이 λ2 신호를 회복"(→'전역=greedy비용' 주장 수정). 안 되면 → Fiedler
  endpoint로도 신호 없음(value_none≈value_fiedler·collision 0.93과 정합, 정리 강화). 어느 쪽이든 논문 날카롭게.

Part A(supervised, 저비용): LOCAL[차수·Δr·worst] vs +DYN_FIEDLER[endpoint] 특징으로 참 개선량 예측 → R²·Spearman·
   top1-regret·pairwise-acc 비교. Part B(closed-loop): 각 특징셋 선형 scorer를 argmax 정책으로 롤아웃 → 만족률 vs
   random/greedy + per-step 비용.
재사용: exp_d5_27(build_eval_pool·_cheap_feats: 이미 per-step Fiedler endpoint 계산), exp30/d0. Usage:
    python exp_d5_36_dynfiedler.py --smoke
    python exp_d5_36_dynfiedler.py --targets 40 --n-states 1000 --k-cand 16 --band u0.4 --tag ea
"""
import argparse, logging, os, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, networkx as nx
from scipy import stats as st
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import exp_d5_27_eoh_scoring as eoh
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import exp_d5_1_beam as B, d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-36")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
LOCAL_KEYS = ["d_a", "d_b", "d_c", "d_d", "delta_r", "worst_now"]              # 국소(spectral 없음)
DYN_KEYS = LOCAL_KEYS + ["fied_ab", "fied_cd", "fied_prod"]                     # +매스텝 Fiedler endpoint


def get_band(b): return TB.BAND_DEFS[b] if b in TB.BAND_DEFS else (np.full(5, float(b[1:]), np.float32), "worst")


def _fit_eval(pool, keys, seed=0):
    """ridge 예측 + held-out ranking 지표 (state 단위 split)."""
    ns = len(pool); rng = np.random.default_rng(seed); perm = rng.permutation(ns); ntr = int(0.8*ns)
    def rows(idxs):
        X, y, groups = [], [], []
        for gi, si in enumerate(idxs):
            st_ = pool[si]
            for f, im in zip(st_["feats"], st_["impr"]):
                X.append([f[k] for k in keys]); y.append(im); groups.append(gi)
        return np.array(X, float), np.array(y, float), np.array(groups)
    Xtr, ytr, _ = rows(perm[:ntr]); Xte, yte, gte = rows(perm[ntr:])
    sc = StandardScaler().fit(Xtr); m = Ridge(alpha=1.0).fit(sc.transform(Xtr), ytr)
    pred = m.predict(sc.transform(Xte))
    ss_res = float(((yte-pred)**2).sum()); ss_tot = float(((yte-yte.mean())**2).sum())+1e-12
    r2 = 1 - ss_res/ss_tot
    # ranking per held-out state
    sp, reg, pacc = [], [], []
    for g in np.unique(gte):
        mask = gte == g; yy, pp = yte[mask], pred[mask]
        if len(yy) < 3 or np.std(yy) < 1e-9: continue
        if np.std(pp) > 1e-12: sp.append(st.spearmanr(pp, yy).correlation)
        reg.append(float(yy.max() - yy[int(np.argmax(pp))]))
        ag = tot = 0
        for i in range(len(yy)):
            for j in range(i+1, len(yy)):
                if abs(yy[i]-yy[j]) < 1e-12: continue
                ag += int((pp[i]-pp[j] > 0) == (yy[i]-yy[j] > 0)); tot += 1
        if tot: pacc.append(ag/tot)
    return dict(r2=r2, spearman=float(np.nanmean(sp)) if sp else np.nan,
                top1_regret=float(np.mean(reg)) if reg else np.nan,
                pairwise_acc=float(np.mean(pacc)) if pacc else np.nan, weights=m.coef_, scaler=sc)


def _rollout_policy(spec, keys, w, sc, band, T, k_cand, seed):
    """선형 scorer(argmax 예측 개선)를 정책으로 롤아웃 → 만족 여부(bool)."""
    cfg = d0.D0Config(encoder="gcn", pe="none"); abl = cfg.cand_cfg()
    env = base.SwapEnv(spec, forward_sweep=True); G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    rr = random.Random(seed*13)
    for t in range(T):
        if B.worst_scaled(res, band) <= 1.0: return True
        cands, pe = base.candidates_for(G, n, abl); fied = pe[:, 0] if (pe is not None and pe.shape[1] > 0) else None
        if not cands: break
        take = cands if len(cands) <= k_cand else rr.sample(cands, k_cand)
        feats = eoh._cheap_feats(G, n, take, fied, B.worst_scaled(res, band))
        X = sc.transform(np.array([[f[k] for k in keys] for f in feats], float))
        sw = take[int(np.argmax(X @ w))]                                       # argmax 예측 개선
        base.apply_swap(G, sw); res = env.residuals(G)
    return B.worst_scaled(res, band) <= 1.0


def run(targets, n_states, k_cand, band_name, T, seed, tag):
    band = get_band(band_name)
    tg = e37.sample_targets(targets, seed=1000+seed)
    log.info(f"pool 수집 (targets={targets} n_states={n_states} band={band_name})…"); t0 = time.time()
    pool = eoh.build_eval_pool(tg, band, n_states, k_cand, seed)
    log.info(f"pool={len(pool)} states ({time.time()-t0:.0f}s)")
    # ── Part A: supervised LOCAL vs +DYN_FIEDLER ──
    rL = _fit_eval(pool, LOCAL_KEYS, seed); rD = _fit_eval(pool, DYN_KEYS, seed)
    log.info(f"[A supervised] LOCAL      : R²={rL['r2']:+.3f} spearman={rL['spearman']:+.3f} "
             f"top1reg={rL['top1_regret']:.3f} pairAcc={rL['pairwise_acc']:.3f}")
    log.info(f"[A supervised] +DYN_FIEDLER: R²={rD['r2']:+.3f} spearman={rD['spearman']:+.3f} "
             f"top1reg={rD['top1_regret']:.3f} pairAcc={rD['pairwise_acc']:.3f}")
    log.info(f"[A] ★Fiedler 이득: ΔR²={rD['r2']-rL['r2']:+.3f} Δspearman={rD['spearman']-rL['spearman']:+.3f} "
             f"Δtop1reg={rD['top1_regret']-rL['top1_regret']:+.3f}")
    # ── Part B: closed-loop 만족률 (LOCAL·DYN 정책 vs random·greedy) ──
    etg = e37.sample_targets(min(targets, 15), seed=7000+seed); especs = [base.make_spec(t) for t in etg]
    satL = satD = satR = satG = 0
    for sp in especs:
        s0 = 60000+seed
        satL += int(_rollout_policy(sp, LOCAL_KEYS, rL["weights"], rL["scaler"], band, T, k_cand, s0))
        satD += int(_rollout_policy(sp, DYN_KEYS, rD["weights"], rD["scaler"], band, T, k_cand, s0))
        satR += int(TB.eval_band("random", sp, d0.D0Config(), band, seed0=s0) >= 100)
        satG += int(TB.eval_band("greedy", sp, d0.D0Config(), band, seed0=s0, greedy_k=k_cand) >= 100)
    nT = len(especs)
    log.info(f"[B closed-loop] random={100*satR/nT:.0f}% LOCAL정책={100*satL/nT:.0f}% "
             f"DYN_FIEDLER정책={100*satD/nT:.0f}% greedy={100*satG/nT:.0f}%")
    # save + md
    rows = [dict(feature_set="LOCAL", **{k: rL[k] for k in ["r2","spearman","top1_regret","pairwise_acc"]},
                 closed_loop_sat=round(100*satL/nT, 1)),
            dict(feature_set="DYN_FIEDLER", **{k: rD[k] for k in ["r2","spearman","top1_regret","pairwise_acc"]},
                 closed_loop_sat=round(100*satD/nT, 1))]
    df = pd.DataFrame(rows); df.to_csv(R/f"exp_d5_36_{tag}_result.csv", index=False)
    _write_md(rL, rD, satR, satL, satD, satG, nT, band_name, tag)


def _write_md(rL, rD, satR, satL, satD, satG, nT, band, tag):
    dr2 = rD['r2']-rL['r2']; dsp = rD['spearman']-rL['spearman']
    helps = (dr2 > 0.05) or (dsp > 0.1) or (satD - satL >= 2)
    L = [f"# 260716_EA_dynfiedler.md — 매스텝 재계산 Fiedler-endpoint value 정책 (E-A·R1-Q1)\n",
         f"> exp_d5_36_dynfiedler.py. 리뷰 R1-Q1 직답. band={band}.\n",
         "## 결과\n",
         "| 특징셋 | R² | Spearman | top1-regret | pairwise-acc | closed-loop 만족 |",
         "|---|---|---|---|---|---|",
         f"| LOCAL(차수·Δr·worst) | {rL['r2']:+.3f} | {rL['spearman']:+.3f} | {rL['top1_regret']:.3f} | {rL['pairwise_acc']:.3f} | {100*satL/nT:.0f}% |",
         f"| +DYN_FIEDLER(endpoint) | {rD['r2']:+.3f} | {rD['spearman']:+.3f} | {rD['top1_regret']:.3f} | {rD['pairwise_acc']:.3f} | {100*satD/nT:.0f}% |",
         f"\n**closed-loop 만족률**: random {100*satR/nT:.0f}% · LOCAL정책 {100*satL/nT:.0f}% · DYN_FIEDLER정책 {100*satD/nT:.0f}% · greedy {100*satG/nT:.0f}%\n",
         f"★**동적 Fiedler 이득**: ΔR²={dr2:+.3f}, ΔSpearman={dsp:+.3f}, Δ만족={100*(satD-satL)/nT:+.0f}pp.\n",
         "## 판정\n",
         (f"★**동적 Fiedler-endpoint가 도움됨** → 값싼 per-step 전역특징(Fiedler eig ~11ms)이 λ2 신호를 회복 → "
          "'전역=greedy 비용(K×111ms)' 주장 **수정** 필요(값싼 전역특징도 유효). 단 여전히 greedy엔 미달인지 확인." if helps
          else "★**동적 Fiedler-endpoint도 국소 대비 이득 없음** → 매스텝 재계산 Fiedler로도 swap-ranking 신호 없음 "
          "(value_none≈value_fiedler·collision within-cluster 0.93과 정합). ⟹ '값싼 정적/동적 전역특징으로는 부족, "
          "필요한 건 매스텝 K×full-residual 재계산=greedy 비용' 재확증. 정리 강화.") + "\n",
         "## 비용 (사전 등록 판독 2)\n",
         "- **E-A per-step**: 현재 G의 Fiedler eig **1회(~11ms)** + 후보별 endpoint 조회(값쌈). = K후보에 ~11ms/스텝.",
         "- **greedy per-step**: 후보마다 full 5-metric residual = **K×111ms/스텝**(~K·10× 비쌈).",
         "- ⟹ E-A는 greedy보다 훨씬 싸다. 위 만족률로 '싼 비용에 얼마나 회복하나'를 Pareto로 판단.\n",
         "## 이 실험이 뭔가 (쉬운 설명)\n",
         "value 정책이 못하는 이유 중 하나는 'λ2를 좋게 하는 swap'을 국소 특징으론 모르기 때문. λ2 변화(Δλ2)는 1차 섭동상 "
         "**Fiedler 벡터의 endpoint 성분의 함수**다. 그래서 **매 스텝 현재 그래프의 Fiedler를 1회 재계산**하고 각 후보를 그 "
         "endpoint 성분으로 채점하면, greedy처럼 후보마다 λ2를 다 재계산하지 않고도(=훨씬 싸게) λ2 신호를 쓸 수 있을까? 를 테스트. "
         "정적 Fiedler PE(value_fiedler)는 GCN mean-pool로 희석됐는데, E-A는 endpoint를 직접 준다는 게 차이.\n",
         "★결과는 위 표 참조. `exp_d5_36_" + tag + "_result.csv`.\n"]
    (Path(__file__).parent/"260716_EA_dynfiedler.md").write_text("\n".join(L), encoding="utf-8")
    log.info("wrote 260716_EA_dynfiedler.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, default=40); ap.add_argument("--n-states", type=int, default=1000)
    ap.add_argument("--k-cand", type=int, default=16); ap.add_argument("--band", type=str, default="u0.4")
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="ea"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info("SMOKE"); run(3, 60, 10, "u0.4", 20, 0, "smoke"); return
    run(a.targets, a.n_states, a.k_cand, a.band, a.T, a.seed, a.tag)


if __name__ == "__main__":
    main()
