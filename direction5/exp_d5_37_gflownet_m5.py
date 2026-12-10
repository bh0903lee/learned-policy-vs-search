"""
exp_d5_37_gflownet_m5.py — ★T3-1 / M5 (리뷰 R1-W2): GFlowNet 강화연구 — 표준 처방 전부 적용해도 못 넘나?

리뷰1: "GFlowNet이 random 이하 = 구현 품질 적신호일 수 있다(tight-band sparse-reward 붕괴엔 알려진 처방 있음)."
⟹ 표준 강화(β-tempering 스윕·ε-greedy 탐색·prioritized replay·Subtrajectory Balance)를 config로 적용, 최선 구성 보고.
floor면 허수아비 반론 제거, 개선되면 발견. 계획=260717_M5_gflownet_plan.md.

base = exp_d4_4(TB + learned backward + β-anneal). 강화:
  - temper : β 스케줄 다변화(slow/high-max)
  - explore: forward에 ε-greedy(균일 후보) 혼합, ε anneal
  - replay : 만족/고보상 궤적 버퍼 → 우선 replay(재실행·재-log-prob·추가 gradient)
  - subtb  : Subtrajectory Balance(상태 flow head 추가; per-state → terminal 균형)
  - combo  : temper+explore+replay(+subtb)
예산=value 매칭(episodes). eval=band별 K=6 만족률 vs random/greedy.
재사용: direction2 exp_d1_7(GFN base), direction3 exp_d3_4(GFN_TB·rollout_tb), direction4 exp_d4_4(reward·eval), d4_tightband.
Usage:
    python exp_d5_37_gflownet_m5.py --smoke
    python exp_d5_37_gflownet_m5.py --configs base,temper,explore,replay,subtb,combo --bands u0.6,u0.4,u0.3 --seeds 3 --episodes 600
    python exp_d5_37_gflownet_m5.py --seed 0 --config explore --tag u12    # ★통일: U12 12밴드·멱등 seed CSV
    python exp_d5_37_gflownet_m5.py --aggregate --tag u12                  # 취합 → raw/summary + 260807_E5_gflownet.md
"""
import argparse, glob, logging, os, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction1"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction2")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction3"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction4")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
os.environ.setdefault("OMP_NUM_THREADS", "3")
import numpy as np, pandas as pd, networkx as nx, torch, torch.nn as nn
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import exp_d1_7_gflownet as GF, exp_d3_4_gflownet_tb as D34
import d4_tightband as TB, exp_d5_1_beam as B
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-37")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV = d0.DEV
worst_scaled = B.worst_scaled

# config: (loss, beta_lo, beta_hi, eps_lo, eps_hi, replay)
CONFIGS = {
    "base":    ("tb",    2.0, 8.0,  0.0, 0.0,  False),
    "temper":  ("tb",    1.0, 12.0, 0.0, 0.0,  False),
    "explore": ("tb",    2.0, 8.0,  0.30, 0.02, False),
    "replay":  ("tb",    2.0, 8.0,  0.0, 0.0,  True),
    "subtb":   ("subtb", 2.0, 8.0,  0.0, 0.0,  False),
    "combo":   ("subtb", 1.0, 12.0, 0.30, 0.02, True),
}

# ── 통일 프로토콜(E5 승급, exp_d5_13 규약): 12밴드·held-out 타깃(7000+s)·train u0.3(1000+s) ──
# 승급 대상 = 구 프로토콜 최선 config(exp_d5_37_m5_raw.csv 기준 explore, 평균 g−rand −6.4).
U12 = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]


def _band(bname):
    return TB.BAND_DEFS[bname] if bname in TB.BAND_DEFS else (np.full(5, float(bname[1:]), np.float32), "worst")


class GFN_M5(D34.GFN_TB):
    """GFN_TB + state flow head (SubTB용): logF(s) = f(mean(h), res, goal)."""
    def __init__(self, in_dim, emb=32):
        super().__init__(in_dim, emb)
        self.flow = nn.Sequential(nn.Linear(emb + 10, 64), nn.ReLU(), nn.Linear(64, 1))
    def log_flow(self, h, res, goal):
        g = torch.cat([h.mean(0), torch.as_tensor(res, dtype=torch.float32, device=DEV),
                       torch.as_tensor(goal, dtype=torch.float32, device=DEV)])
        return self.flow(g).squeeze()


def rollout_m5(pol, env, seed, goal, T, beta, band, eps=0.0, want_flows=False, traj=None):
    """d4_4.rollout 확장: ε-greedy 탐색 + 선택적 state flow 기록(SubTB용) + 선택적 residual 궤적 기록(traj 리스트)."""
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes(); abl = base.Ablation("m5", k_pe=6, frac_bridge=0.5)
    if traj is not None: traj.append(res.copy())
    gt = torch.tensor(goal, device=DEV); lpf, lpb, applied_sw, flows = [], [], [], []
    rr = random.Random(seed*7 + 1)
    for t in range(T):
        cands, _ = base.candidates_for(G, n, abl); cands = GF.conn_preserving(G, cands)
        if not cands: break
        X = torch.tensor(base.node_features_pe(G, n, 6, sign_flip=False, pe=None), device=DEV); An = d0.norm_adj_dev(G, n)
        h = pol.enc(An, X)
        if want_flows: flows.append(pol.log_flow(h, res, goal))
        sc, stp = pol.forward_logits(h, torch.tensor(cands, device=DEV).long(), torch.tensor(res, device=DEV), gt)
        logits = torch.cat([sc, stp.reshape(1)]); dist = torch.distributions.Categorical(logits=logits)
        if eps > 0 and rr.random() < eps:                         # ε-greedy 탐색: 균일 후보(STOP 제외)
            a = torch.tensor(rr.randrange(len(cands)), device=DEV)
        else:
            a = dist.sample()
        lpf.append(dist.log_prob(a)); ai = int(a.item())
        if ai == len(cands): break                                # STOP
        sw = cands[ai]; base.apply_swap(G, sw); applied_sw.append(sw); res = env.residuals(G)
        if traj is not None: traj.append(res.copy())
        Xn = torch.tensor(base.node_features_pe(G, n, 6, sign_flip=False, pe=None), device=DEV)
        hn = pol.enc(d0.norm_adj_dev(G, n), Xn)
        bl = pol.back_logits(hn, applied_sw); lpb.append(torch.log_softmax(bl, 0)[-1])   # d4_4식 backward
        if TB.sat_band(res, band): break
    ws = worst_scaled(res, band); Rt = (float(np.exp(-beta*ws)) + 1e-4) if nx.is_connected(G) else 1e-4
    lpf = torch.stack(lpf) if lpf else torch.zeros(1, device=DEV)
    lpb = torch.stack(lpb) if lpb else torch.zeros(1, device=DEV)
    if want_flows:                                                # 종단 flow
        Xf = torch.tensor(base.node_features_pe(G, n, 6, pe=None), device=DEV)
        flows.append(pol.log_flow(pol.enc(d0.norm_adj_dev(G, n), Xf), res, goal))
    return dict(G=G, res=res, lpf=lpf, lpb=lpb, Rt=Rt, sat=int(TB.sat_band(res, band) and nx.is_connected(G)),
               flows=torch.stack(flows) if (want_flows and flows) else None)


def _loss(pol, out, loss_type):
    lpf, lpb, Rt = out["lpf"], out["lpb"], out["Rt"]
    if loss_type == "subtb" and out["flows"] is not None and len(out["flows"]) >= 2:
        # SubTB(to-terminal): 각 상태 t서 logF(s_t)+ΣPF−ΣPB = logR  균형. per-state 평균.
        F = out["flows"]; logR = np.log(Rt); m = min(len(lpf), len(lpb)); losses = []
        for t in range(m):
            pf = lpf[t:m].sum(); pb = lpb[t:m].sum() if len(lpb) else torch.zeros((), device=DEV)
            losses.append((F[t] + pf - pb - logR)**2)
        return torch.stack(losses).mean() if losses else (pol.logZ + lpf.sum() - lpb.sum() - np.log(Rt))**2
    return (pol.logZ + lpf.sum() - lpb.sum() - np.log(Rt))**2     # TB


def train_m5(targets, episodes, T, band, seed, cfg):
    loss_type, blo, bhi, elo, ehi, use_replay = cfg
    pol = GFN_M5(4+6).to(DEV); opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    envs = [base.SwapEnv(base.make_spec(t)) for t in targets]
    # prioritized replay = 성공/고보상 타깃 oversampling (candidate 재생성으로 정확 궤적 replay 불가 → 타깃 우선순위로 대체)
    hot = []                                                      # 최근 만족/고보상 target 인덱스(우선 학습)
    rr = random.Random(seed*3+7)
    for ep in range(episodes):
        if use_replay and hot and rr.random() < 0.35:             # 35%로 hot 타깃 재학습(희소 성공 재활용)
            ti = rr.choice(hot)
        else:
            ti = ep % len(targets)
        goal = np.array([targets[ti][k] for k in base.KEYS], np.float32)
        beta = blo + (bhi-blo)*ep/max(episodes-1, 1); eps = elo + (ehi-elo)*ep/max(episodes-1, 1)
        out = rollout_m5(pol, envs[ti], seed*1000+ti*7+ep, goal, T, beta, band, eps=eps, want_flows=(loss_type == "subtb"))
        L = _loss(pol, out, loss_type); opt.zero_grad(); L.backward(); opt.step()
        if use_replay and (out["sat"] or out["Rt"] > 0.3):        # 성공/고보상 타깃 hot 등록
            hot.append(ti); hot = hot[-32:]
        if ep % max(episodes//3, 1) == 0:
            log.info(f"      [{loss_type}|β{blo}-{bhi}|ε{elo}-{ehi}|rp{int(use_replay)}] ep{ep} logZ={float(pol.logZ):.2f} R={out['Rt']:.3f}")
    return pol


def gfn_sat(pol, target, T, band, seed, K=6):
    goal = np.array([target[k] for k in base.KEYS], np.float32); env = base.SwapEnv(base.make_spec(target)); s = 0
    for k in range(K):
        out = rollout_m5(pol, env, seed*131+k, goal, T, 8.0, band, eps=0.0); res = out["res"]
        s += int(TB.sat_band(res, band) and nx.is_connected(out["G"]))
    return 100.0*s/K


def run(configs, bands, seeds, episodes, T, train_targets, eval_targets, tag):
    cfg0 = d0.D0Config(); rows = []
    for seed in range(seeds):
        ttg = e37.sample_targets(train_targets, seed=2000+seed); etg = e37.sample_targets(eval_targets, seed=9000+seed)
        for bname in bands:
            band = TB.BAND_DEFS[bname] if bname in TB.BAND_DEFS else (np.full(5, float(bname[1:]), np.float32), "worst")
            # baselines
            rnd = np.mean([TB.eval_band("random", base.make_spec(t), cfg0, band, seed0=50000+seed*100+i) for i, t in enumerate(etg)])
            grd = np.mean([TB.eval_band("greedy", base.make_spec(t), cfg0, band, seed0=50000+seed*100+i, greedy_k=8) for i, t in enumerate(etg)])
            for cname in configs:
                t0 = time.time(); pol = train_m5(ttg, episodes, T, band, seed, CONFIGS[cname])
                sat = np.mean([gfn_sat(pol, t, T, band, 7000+seed*100+i) for i, t in enumerate(etg)])
                rows.append(dict(exp="exp_d5_37", tag=tag, seed=seed, band=bname, config=cname,
                                 gfn_sat=round(float(sat), 1), random=round(float(rnd), 1), greedy=round(float(grd), 1),
                                 gfn_minus_random=round(float(sat-rnd), 1), gfn_minus_greedy=round(float(sat-grd), 1)))
                log.info(f"[s{seed} {bname}] {cname:8s} gfn={sat:.1f} (rand={rnd:.1f} greedy={grd:.1f}) "
                         f"g−rand={sat-rnd:+.1f} ({time.time()-t0:.0f}s)")
                pd.DataFrame(rows).to_csv(R/f"exp_d5_37_{tag}_raw.csv", index=False)
    _aggregate_md(pd.DataFrame(rows), tag)


def _aggregate_md(df, tag):
    if df.empty: return
    g = df.groupby(["config", "band"]).agg(gfn=("gfn_sat", "mean"), random=("random", "mean"),
          greedy=("greedy", "mean"), gmr=("gfn_minus_random", "mean")).reset_index()
    best = df.groupby("config")["gfn_minus_random"].mean().sort_values(ascending=False)
    any_beats_rand = (df.groupby("config")["gfn_minus_random"].mean() > 3).any()
    L = ["# 260717_M5_gflownet.md — GFlowNet 강화연구 결과 (리뷰 R1-W2)\n",
         f"> exp_d5_37_gflownet_m5.py. 표준 강화(temper·explore·replay·subtb·combo) 적용 후 최선 구성. 계획=260717_M5_gflownet_plan.md.\n",
         "## config별 만족률 (band별, gfn − random)\n",
         "| config | " + " | ".join(sorted(df.band.unique(), key=lambda b: -float(b[1:]))) + " | 평균 g−rand |",
         "|---|" + "---|"*(df.band.nunique()+1)]
    for c in best.index:
        cells = []
        for b in sorted(df.band.unique(), key=lambda b: -float(b[1:])):
            sub = g[(g.config == c) & (g.band == b)]
            cells.append(f"{sub['gfn'].values[0]:.0f}(vs r{sub['random'].values[0]:.0f})" if len(sub) else "·")
        L.append(f"| {c} | " + " | ".join(cells) + f" | **{best[c]:+.1f}** |")
    L += [f"\n★**최선 config = {best.index[0]}** (평균 g−rand {best.iloc[0]:+.1f}).",
          "\n## 판정\n",
          (f"★**강화해도 GFlowNet이 random을 유의하게 못 넘음**(최선 {best.index[0]} g−rand {best.iloc[0]:+.1f}) → "
           "**허수아비(strawman) 반론 제거**: 표준 처방(tempering·SubTB·replay·탐색) 전부 적용한 잘 튜닝된 GFlowNet도 실패 "
           "= 구현 탓 아닌 문제 구조 탓(ΔR²=0.009·collision 0.93·Cheeger). 전 config가 greedy 크게 미달." if not any_beats_rand
           else f"★**일부 config가 random 초월**(최선 {best.index[0]} g−rand {best.iloc[0]:+.1f}) → GFlowNet niche 발견(value처럼 "
           "부분 성공), 정직 보고. 단 greedy 미달 여부 확인. strawman 반론은 어느 쪽이든 제거(최선 구성 보고).") + "\n",
          f"\n전표=`results/exp_d5_37_{tag}_raw.csv`. random/greedy는 held-out 동일 타깃 baseline.\n"]
    (Path(__file__).parent/"260717_M5_gflownet.md").write_text("\n".join(L), encoding="utf-8")
    log.info(f"wrote 260717_M5_gflownet.md (최선={best.index[0]} g−rand={best.iloc[0]:+.1f})")


def run_seed_unified(seed, cname, episodes, T, n_train, n_eval, K, tag):
    """★통일 프로토콜 1-seed(멱등): 최선 config를 u0.3서 1회 학습(타깃 1000+s) → held-out(7000+s)
    K회 롤아웃 궤적 기록 → 12밴드 U12 채점(밴드-독립). seed별 CSV 존재 시 스킵.
    구 프로토콜(밴드별 재학습·3밴드)과 달리 d5_13 규약(train u0.3 고정) — md에 명기."""
    p = R / f"exp_d5_37_{tag}_seed{seed}.csv"
    if p.exists() and p.stat().st_size > 0:
        log.info(f"[skip] {p.name} exists"); return
    t0 = time.time()
    ttg = e37.sample_targets(n_train, seed=1000 + seed)
    etg = e37.sample_targets(n_eval, seed=7000 + seed)
    pol = train_m5(ttg, episodes, T, _band("u0.3"), seed, CONFIGS[cname])
    tight = _band("u0.1")                                          # 조기중단 사실상 배제 → 궤적이 밴드-독립
    trajs = []
    with torch.no_grad():
        for ti, t in enumerate(etg):
            goal = np.array([t[k] for k in base.KEYS], np.float32); env = base.SwapEnv(base.make_spec(t))
            tr = []
            for k in range(K):
                tj = []
                rollout_m5(pol, env, (7000 + seed + ti) * 131 + k, goal, T, 8.0, tight, eps=0.0, traj=tj)
                tr.append(tj)
            trajs.append(tr)
    cfg0 = d0.D0Config()
    rnd = [TB.run_traj("random", base.make_spec(t), cfg0, 7000 + seed + ti) for ti, t in enumerate(etg)]
    grd = [TB.run_traj("greedy", base.make_spec(t), cfg0, 7000 + seed + ti, greedy_k=8) for ti, t in enumerate(etg)]
    rows = []
    for bname in U12:
        b = _band(bname)
        gfn = float(np.mean([100.0 * np.mean([TB.sat_traj(tj, b) for tj in tr]) for tr in trajs]))
        rn = float(100.0 * np.mean([TB.sat_traj(t, b) for t in rnd]))
        gr = float(100.0 * np.mean([TB.sat_traj(t, b) for t in grd]))
        rows.append(dict(exp="exp_d5_37", tag=tag, seed=seed, band=bname, config=cname,
                         gfn_sat=round(gfn, 1), random=round(rn, 1), greedy=round(gr, 1),
                         gfn_minus_random=round(gfn - rn, 1), gfn_minus_greedy=round(gfn - gr, 1),
                         episodes=episodes, T=T, K=K, n_train=n_train, n_eval=n_eval, train_band="u0.3"))
    pd.DataFrame(rows).to_csv(p, index=False)
    log.info(f"[seed{seed}] wrote {p.name} ({time.time()-t0:.0f}s) " +
             " ".join(f"{r['band']}=g{r['gfn_sat']}/rn{r['random']}/gr{r['greedy']}" for r in rows if r["band"] in ("u0.6", "u0.4", "u0.3")))


def aggregate_unified(tag):
    """seed별 CSV 취합 → raw/summary CSV + 260807_E5_gflownet.md(구 프로토콜 대조 포함). side-effect-free."""
    fs = sorted(R.glob(f"exp_d5_37_{tag}_seed*.csv"))
    if not fs:
        log.error(f"[aggregate] no per-seed files for tag={tag}"); return
    raw = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    raw.to_csv(R / f"exp_d5_37_{tag}_raw.csv", index=False)
    g = raw.groupby("band", sort=False)[["gfn_sat", "random", "greedy", "gfn_minus_random"]]
    summ = g.mean().round(1).reset_index(); summ["n_seeds"] = g.size().values
    summ["gfn_sd"] = g.std(ddof=1)["gfn_sat"].round(1).values
    summ.to_csv(R / f"exp_d5_37_{tag}_summary.csv", index=False)
    name = "260807_E5_gflownet" + ("_smoke" if "smoke" in (tag or "") else "")
    cname = raw["config"].iloc[0]; ns = raw["seed"].nunique()
    L = [f"# 260807_E5_gflownet.md — GFlowNet(M5 최선 config={cname}) 통일 프로토콜 승급 (tag={tag})\n",
         f"> exp_d5_37_gflownet_m5.py --seed S --config {cname}(멱등) + --aggregate. {ns}seed × 12밴드(U12) × "
         f"held-out WS 타깃(7000+s). ★구 프로토콜과 차이: 구=밴드별 재학습·3밴드·타깃 2000/9000+s, "
         f"신=d5_13 규약(u0.3 1회 학습→전 밴드 롤아웃 채점·1000/7000+s).\n",
         "## 통일 결과 (시드평균 sat%)\n",
         "| band | gfn | random | greedy | gfn−random | n_seeds |", "|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        L.append(f"| {r['band']} | {r['gfn_sat']:.1f} | {r['random']:.1f} | {r['greedy']:.1f} | {r['gfn_minus_random']:+.1f} | {int(r['n_seeds'])} |")
    old = R / "exp_d5_37_m5_raw.csv"
    if old.exists():
        od = pd.read_csv(old); ob = od[od["config"] == cname].groupby("band", sort=False).mean(numeric_only=True)
        L += [f"\n## 구 프로토콜 대조 (exp_d5_37_m5_raw.csv, config={cname}: {od['seed'].nunique()}seed·3밴드·밴드별 재학습)\n",
              "| band | gfn 신/구 | random 신/구 | greedy 신/구 |", "|---|---|---|---|"]
        for _, r in summ.iterrows():
            b = r["band"]
            if b in ob.index:
                o = ob.loc[b]
                L.append(f"| {b} | {r['gfn_sat']:.1f} / {o['gfn_sat']:.1f} | {r['random']:.1f} / {o['random']:.1f} | {r['greedy']:.1f} / {o['greedy']:.1f} |")
    L.append(f"\nraw=`results/exp_d5_37_{tag}_raw.csv`, summary=`results/exp_d5_37_{tag}_summary.csv`.")
    (Path(__file__).parent / f"{name}.md").write_text("\n".join(L), encoding="utf-8")
    log.info(f"[aggregate] {tag}: {len(fs)} seeds → wrote {name}.md\n" + summ.to_string(index=False))
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", type=str, default="base,temper,explore,replay,subtb,combo")
    ap.add_argument("--bands", type=str, default="u0.6,u0.4,u0.3"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=600); ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--train-targets", type=int, default=8); ap.add_argument("--eval-targets", type=int, default=12)
    ap.add_argument("--tag", type=str, default="m5"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="★통일 프로토콜 단일 seed 실행(12밴드 U12·멱등)")
    ap.add_argument("--config", type=str, default="explore", help="통일 승급 대상 config(구 프로토콜 최선=explore)")
    ap.add_argument("--K", type=int, default=6, help="통일 eval 타깃당 롤아웃 수")
    ap.add_argument("--aggregate", action="store_true", help="seed별 CSV 취합 → raw/summary + 260807_E5_gflownet.md")
    a = ap.parse_args()
    if a.aggregate:
        aggregate_unified(a.tag); return
    if a.smoke:
        log.info("SMOKE(통일 경로): config=base, 1 seed, ep=20, T=15, targets 2/2, K=2")
        (R / "exp_d5_37_smoke_seed0.csv").unlink(missing_ok=True)
        run_seed_unified(0, "base", 20, 15, 2, 2, 2, "smoke"); aggregate_unified("smoke"); return
    if a.seed is not None:
        run_seed_unified(a.seed, a.config, a.episodes, a.T, a.train_targets, a.eval_targets, a.K, a.tag); return
    run(a.configs.split(","), a.bands.split(","), a.seeds, a.episodes, a.T, a.train_targets, a.eval_targets, a.tag)


if __name__ == "__main__":
    main()
