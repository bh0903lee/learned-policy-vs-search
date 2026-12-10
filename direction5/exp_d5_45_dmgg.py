"""
exp_d5_45_dmgg.py — ★T3-2 / E-C: DMGG factorized autoregressive 정책 5-지표 재구현.

DMGG(arXiv:2605.23285) 핵심 아키텍처를 이식: GIN+FiLM 인코더 → ★factorized 2-head swap 정책
(head1=첫 엣지, head2=둘째 엣지 given 첫엣지·valid swap 마스킹, O(E²)→O(E)) + potential-shaped reward REINFORCE.
가설: 아키텍처가 후보폭발은 줄이나 병목=ΔR²0.009(residual-free 후보변별 불가)는 아키텍처-독립 → ≈random 예상.
계획/세팅=13_EC_DMGG_factorized_0719.md. 재사용: exp30_ablation(SwapEnv·candidates_for·apply_swap), d4_tightband(baseline).
Usage:
    python exp_d5_45_dmgg.py --smoke
    python exp_d5_45_dmgg.py --seeds 3 --episodes 300 --tag ec          # 구 프로토콜(TB 밴드셋, 단일 CSV)
    python exp_d5_45_dmgg.py --seed 0 --tag u12                         # ★통일: U12 12밴드·멱등 seed CSV
    python exp_d5_45_dmgg.py --aggregate --tag u12                      # 취합 → raw/summary + 260807_E5_dmgg.md
"""
import argparse, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import networkx as nx
import exp30_ablation as base, d0_common as d0
import exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-45")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KEYS = base.KEYS; BANDS = list(TB.BAND_DEFS.keys())
# ── 통일 프로토콜(E5 승급, exp_d5_13 규약): 12밴드 grid·held-out 타깃(7000+s)·train u0.3(1000+s) ──
U12 = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]


def _band(bname):
    return TB.BAND_DEFS[bname] if bname in TB.BAND_DEFS else (np.full(5, float(bname[1:]), np.float32), "worst")


# ── GIN + FiLM 인코더 (목표 5-지표로 conditioning) ──
class GINFiLM(nn.Module):
    def __init__(self, in_dim, hid=64, n_layers=3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid)
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid)) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(n_layers)])   # ★안정화(폭발 방지)
        self.film = nn.Linear(5, 2 * hid)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)           # ★γ≈1·β≈0 시작
        self.hid = hid

    def forward(self, X, A, tgt):
        h = self.inp(X)
        gamma, beta = self.film(tgt).chunk(2, dim=-1)
        gamma = 1.0 + torch.tanh(gamma); beta = torch.tanh(beta)                   # γ∈(0,2)·β∈(−1,1) 제한
        for mlp, norm in zip(self.mlps, self.norms):
            agg = A @ h + h
            h = norm(F.relu(mlp(agg)))                            # LayerNorm
            h = gamma * h + beta
        return h


# ── factorized 정책: 엣지 임베딩 → head1(첫엣지)·head2(둘째엣지) ──
class FactorizedPolicy(nn.Module):
    def __init__(self, hid=64):
        super().__init__()
        self.enc = GINFiLM(4, hid)
        self.h1 = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Linear(hid, 1))       # 첫엣지 점수
        self.h2 = nn.Sequential(nn.Linear(4 * hid, hid), nn.ReLU(), nn.Linear(hid, 1))       # (첫,둘째)엣지 점수
        self.val = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))          # value head
        self.hid = hid

    def embed(self, X, A, tgt): return self.enc(X, A, tgt)

    def _edge_emb(self, h, edges):
        e = torch.as_tensor(np.asarray(edges, np.int64), device=h.device)
        return torch.cat([h[e[:, 0]], h[e[:, 1]]], dim=-1)        # (M, 2*hid)


def _feats(G, n):
    x = np.nan_to_num(d0.node_features(G, n, d0.D0Config(encoder="gcn", pe="none")), nan=0.0, posinf=3.0, neginf=-3.0)
    return torch.tensor(np.clip(x, -5, 5), device=DEV)            # ★sanitize(nan/inf 방지)


def _adj(G, n):
    A = np.zeros((n, n), np.float32)
    for u, v in G.edges(): A[u, v] = A[v, u] = 1.0
    deg = A.sum(1, keepdims=True); deg[deg == 0] = 1
    return torch.tensor(A / deg, device=DEV)                      # row-normalized


def _factorized_pick(pol, h, cands, greedy=False):
    """factorized: 후보 swap을 첫엣지로 그룹 → head1로 첫엣지, head2로 둘째엣지. return (swap, logprob)."""
    by_first = {}
    for sw in cands:
        by_first.setdefault((sw[0], sw[1]), []).append(sw)
    firsts = list(by_first.keys())
    fe = pol._edge_emb(h, firsts)
    l1 = torch.clamp(pol.h1(fe).squeeze(-1), -20, 20)             # ★logit clamp(inf 방지)
    p1 = F.softmax(l1, dim=0)
    i1 = int(torch.argmax(p1)) if greedy else int(torch.multinomial(p1, 1))
    first = firsts[i1]
    seconds = by_first[first]
    se = pol._edge_emb(h, [(s[2], s[3]) for s in seconds])
    fe_rep = fe[i1].unsqueeze(0).expand(len(seconds), -1)
    l2 = torch.clamp(pol.h2(torch.cat([fe_rep, se], dim=-1)).squeeze(-1), -20, 20)
    p2 = F.softmax(l2, dim=0)
    i2 = int(torch.argmax(p2)) if greedy else int(torch.multinomial(p2, 1))
    lp = torch.log(p1[i1] + 1e-9) + torch.log(p2[i2] + 1e-9)
    return seconds[i2], lp


def train_dmgg(targets, band, episodes, seed, T=60, k_cand=32, lr=1e-3, gamma=0.97):
    torch.manual_seed(seed); rng = random.Random(seed)
    pol = FactorizedPolicy().to(DEV); opt = torch.optim.Adam(pol.parameters(), lr=lr)
    abl = base.Ablation("dmgg", k_pe=0, frac_bridge=0.0)
    specs = [base.make_spec(t) for t in targets]
    tvecs = [torch.tensor([t[k] for k in KEYS], dtype=torch.float32, device=DEV) for t in targets]
    for ep in range(episodes):
        ti = ep % len(specs); env = base.SwapEnv(specs[ti], forward_sweep=True)
        G, res = env.reset(1000 + seed * 100 + ti); G = G.copy(); n = G.number_of_nodes()
        logps, rewards = [], []
        phi0 = -float(np.abs(res).max())
        for _ in range(T):
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool = cands if len(cands) <= k_cand else rng.sample(cands, k_cand)
            h = pol.embed(_feats(G, n), _adj(G, n), tvecs[ti])
            sw, lp = _factorized_pick(pol, h, pool, greedy=False)
            base.apply_swap(G, sw); res = env.residuals(G)
            phi1 = -float(np.abs(res).max())
            logps.append(lp); rewards.append(phi1 - phi0)         # potential shaping
            phi0 = phi1
            if np.abs(res).max() <= TB.BAND_DEFS[band][0][0]: break
        if not logps: continue
        # REINFORCE with return-to-go + baseline(mean)
        G_ret = []; acc = 0.0
        for r in reversed(rewards): acc = r + gamma * acc; G_ret.insert(0, acc)
        G_ret = torch.tensor(G_ret, device=DEV)
        G_ret = (G_ret - G_ret.mean()) / (G_ret.std(unbiased=False) + 1e-6)   # ★len1서 unbiased std=nan 방지
        loss = -(torch.stack(logps) * G_ret).sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        if ep % max(episodes // 4, 1) == 0:
            log.info(f"    [dmgg s{seed}] ep{ep} loss={loss.item():.2f}")
    return pol


def dmgg_traj(pol, spec, seed, T=60, k_cand=32):
    """학습된 factorized 정책 롤아웃 → residual 궤적(전 band 채점용)."""
    abl = base.Ablation("dmgg", k_pe=0, frac_bridge=0.0)
    env = base.SwapEnv(spec, forward_sweep=True); G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    tvec = torch.tensor([spec.scalar_targets[k] for k in KEYS], dtype=torch.float32, device=DEV)
    traj = [res.copy()]; rng = random.Random(seed)
    pol.eval()
    with torch.no_grad():
        for _ in range(T):
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool = cands if len(cands) <= k_cand else rng.sample(cands, k_cand)
            h = pol.embed(_feats(G, n), _adj(G, n), tvec)
            sw, _lp = _factorized_pick(pol, h, pool, greedy=True)
            base.apply_swap(G, sw); res = env.residuals(G); traj.append(res.copy())
    return traj


def _r_of(G):
    r = base.compute_metrics(G, ["assortativity"])["assortativity"]
    return 0.0 if (r is None or not np.isfinite(r)) else float(r)


def verify_single_r(episodes, seed, T=60, k_cand=32, shift=0.15):
    """★코드 검증(DMGG 재현): 단일 assortativity(r) 목표만 두고 factorized 정책이 도달하나.
    DMGG는 고정 degree서 r∝K(선형 proxy)라 단일-r 학습 성공 → 우리 아키텍처가 이를 재현하면 코드 신뢰.
    reward=potential(−|r−target|). eval: 정책 vs random의 최종 |r−target|."""
    torch.manual_seed(seed); rng = random.Random(seed)
    pol = FactorizedPolicy().to(DEV); opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    abl = base.Ablation("dmgg", k_pe=0, frac_bridge=0.0)
    G0 = nx.watts_strogatz_graph(200, 6, 0.1, seed=seed); n = 200
    r0 = _r_of(G0); target = r0 + shift                        # 도달 방향 목표(r 올리기)
    def cond(G):                                                # ★gap-aware 조건화: 현재 r·목표·gap → 정책이 방향 앎
        cr = _r_of(G); return torch.tensor([cr, target, target - cr, 0, 0], dtype=torch.float32, device=DEV)
    log.info(f"  [verify-r s{seed}] r0={r0:.3f} target={target:.3f}(+{shift})")
    for ep in range(episodes):
        G = G0.copy(); cur = abs(_r_of(G) - target); logps, rewards = [], []
        for _ in range(T):
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool = cands if len(cands) <= k_cand else rng.sample(cands, k_cand)
            h = pol.embed(_feats(G, n), _adj(G, n), cond(G))
            sw, lp = _factorized_pick(pol, h, pool, greedy=False)
            base.apply_swap(G, sw); new = abs(_r_of(G) - target)
            logps.append(lp); rewards.append((cur - new) * 50.0); cur = new   # ★보상 스케일(미세 Δr 신호 증폭)
            if cur < 0.01: break
        if not logps: continue
        Gr = []; acc = 0.0
        for r in reversed(rewards): acc = r + 0.97*acc; Gr.insert(0, acc)
        Gr = torch.tensor(Gr, device=DEV); Gr = (Gr - Gr.mean())/(Gr.std(unbiased=False)+1e-6)
        loss = -(torch.stack(logps)*Gr).sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        if ep % max(episodes//4, 1) == 0: log.info(f"    ep{ep} loss={loss.item():.2f}")
    # eval: policy / random / ★greedy(참 1-step, 목표 도달가능성 sanity)
    def rollout(mode):
        G = G0.copy(); best = abs(_r_of(G) - target)
        for _ in range(T):
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool = cands if len(cands) <= k_cand else rng.sample(cands, k_cand)
            if mode == "random":
                sw = rng.choice(pool)
            elif mode == "greedy":                            # 참 |r−target| 최소화(dense·정확 방향)
                bsw, bsc = pool[0], 1e9
                for c in pool:
                    a, b, cc, d = c; G.remove_edge(a, b); G.remove_edge(cc, d); G.add_edge(a, d); G.add_edge(cc, b)
                    sc = abs(_r_of(G) - target); G.remove_edge(a, d); G.remove_edge(cc, b); G.add_edge(a, b); G.add_edge(cc, d)
                    if sc < bsc: bsc, bsw = sc, c
                sw = bsw
            else:
                with torch.no_grad():
                    h = pol.embed(_feats(G, n), _adj(G, n), cond(G)); sw, _l = _factorized_pick(pol, h, pool, greedy=True)
            base.apply_swap(G, sw); best = min(best, abs(_r_of(G) - target))
        return best
    pol.eval(); pe = rollout("policy"); re = rollout("random"); ge = rollout("greedy")
    reached = pe < 0.02
    log.info(f"  [verify-r s{seed}] 최종 |r−target|: policy={pe:.3f} random={re:.3f} greedy={ge:.3f} → "
             f"{'★정책 도달' if reached else '정책 미도달'} (greedy 도달={ge < 0.02})")
    return dict(seed=seed, r0=round(r0,3), target=round(target,3), policy_err=round(pe,3),
                random_err=round(re,3), greedy_err=round(ge,3), reached=int(reached), greedy_reached=int(ge < 0.02))


def run_seed(seed, episodes, n_train, n_eval, T, tag, bands=None):
    """★통일 프로토콜 1-seed(멱등): train(u0.3, 타깃 1000+s) → held-out(7000+s) 궤적 1회 → 전 밴드 채점.
    seed별 CSV 존재 시 스킵. 궤적은 밴드-독립이라 12밴드 채점이 공짜(구 run()의 밴드별 재롤아웃 제거)."""
    bands = bands or U12
    p = R / f"exp_d5_45_{tag}_seed{seed}.csv"
    if p.exists() and p.stat().st_size > 0:
        log.info(f"[skip] {p.name} exists"); return
    t0 = time.time()
    ttargets = e37.sample_targets(n_train, seed=1000 + seed)
    etargets = e37.sample_targets(n_eval, seed=7000 + seed)
    especs = [base.make_spec(t) for t in etargets]
    pol = train_dmgg(ttargets, "u0.3", episodes, seed, T=T)
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    dm = [dmgg_traj(pol, sp, 7000 + seed + ti, T=T) for ti, sp in enumerate(especs)]
    rn = [TB.run_traj("random", sp, cfg, 7000 + seed + ti) for ti, sp in enumerate(especs)]
    gr = [TB.run_traj("greedy", sp, cfg, 7000 + seed + ti, greedy_k=8) for ti, sp in enumerate(especs)]
    nT = len(especs); rows = []
    for bname in bands:
        b = _band(bname)
        rows.append(dict(exp="exp_d5_45", tag=tag, seed=seed, band=bname,
                         dmgg=round(100 * sum(TB.sat_traj(t, b) for t in dm) / nT, 1),
                         random=round(100 * sum(TB.sat_traj(t, b) for t in rn) / nT, 1),
                         greedy=round(100 * sum(TB.sat_traj(t, b) for t in gr) / nT, 1),
                         episodes=episodes, n_train=n_train, n_eval=n_eval, T=T))
    pd.DataFrame(rows).to_csv(p, index=False)
    log.info(f"[seed{seed}] wrote {p.name} ({time.time()-t0:.0f}s) " +
             " ".join(f"{r['band']}=dm{r['dmgg']}/rn{r['random']}/gr{r['greedy']}" for r in rows if r["band"] in ("u0.6", "u0.4", "u0.3")))


def aggregate(tag):
    """seed별 CSV 취합 → raw/summary CSV + 260807_E5_dmgg.md(구 프로토콜 대조 포함). side-effect-free."""
    fs = sorted(R.glob(f"exp_d5_45_{tag}_seed*.csv"))
    if not fs:
        log.error(f"[aggregate] no per-seed files for tag={tag}"); return
    raw = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    raw.to_csv(R / f"exp_d5_45_{tag}_raw.csv", index=False)
    g = raw.groupby("band", sort=False)[["dmgg", "random", "greedy"]]
    summ = g.mean().round(1).reset_index(); summ["n_seeds"] = g.size().values
    sd = g.std(ddof=1).round(1)
    for c in ("dmgg", "random", "greedy"):
        summ[f"{c}_sd"] = sd[c].values
    summ.to_csv(R / f"exp_d5_45_{tag}_summary.csv", index=False)
    _write_e5_md(raw, summ, tag)
    log.info(f"[aggregate] {tag}: {len(fs)} seeds\n" + summ.to_string(index=False))
    return summ


def _write_e5_md(raw, summ, tag):
    name = "260807_E5_dmgg" + ("_smoke" if "smoke" in (tag or "") else "")
    ns = raw["seed"].nunique()
    L = [f"# 260807_E5_dmgg.md — DMGG factorized 통일 프로토콜 승급 (tag={tag})\n",
         f"> exp_d5_45_dmgg.py --seed S(멱등) + --aggregate. {ns}seed × 12밴드(U12 grid) × held-out WS 타깃(e37 seed 7000+s), "
         f"train=u0.3(타깃 1000+s). 궤적 1회 → 전 밴드 채점(밴드-독립).\n",
         "## 통일 결과 (시드평균 sat%)\n",
         "| band | dmgg | random | greedy | dmgg−random | n_seeds |", "|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        L.append(f"| {r['band']} | {r['dmgg']:.1f} | {r['random']:.1f} | {r['greedy']:.1f} | {r['dmgg']-r['random']:+.1f} | {int(r['n_seeds'])} |")
    old = R / "exp_d5_45_ec.csv"
    if old.exists():
        og = pd.read_csv(old).groupby("band", sort=False).mean(numeric_only=True)
        L += ["\n## 구 프로토콜 대조 (exp_d5_45_ec.csv: 3seed·TB 밴드셋·밴드별 재롤아웃)\n",
              "| band | dmgg 신/구 | random 신/구 | greedy 신/구 |", "|---|---|---|---|"]
        for _, r in summ.iterrows():
            b = r["band"]
            if b in og.index:
                o = og.loc[b]
                L.append(f"| {b} | {r['dmgg']:.1f} / {o['dmgg']:.1f} | {r['random']:.1f} / {o['random']:.1f} | {r['greedy']:.1f} / {o['greedy']:.1f} |")
        L.append("\n(구 프로토콜은 u0.45/u0.35/u0.25 미포함·u0.05/hard0.4/mean0.5 포함 — 공통 밴드만 표시.)")
    L.append(f"\nraw=`results/exp_d5_45_{tag}_raw.csv`, summary=`results/exp_d5_45_{tag}_summary.csv`.")
    (Path(__file__).parent / f"{name}.md").write_text("\n".join(L), encoding="utf-8")
    log.info(f"wrote {name}.md")


def run(seeds, episodes, n_train, n_eval, T, tag, smoke=False):
    t0 = time.time(); train_band = "u0.3"; rows = []
    for seed in range(seeds):
        ttargets = e37.sample_targets(n_train, seed=1000 + seed)
        etargets = e37.sample_targets(n_eval, seed=7000 + seed)
        especs = [base.make_spec(t) for t in etargets]
        pol = train_dmgg(ttargets, train_band, episodes, seed, T=T)
        cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
        for bname in BANDS:
            band = TB.BAND_DEFS[bname]; nT = len(especs)
            dm = sum(TB.sat_traj(dmgg_traj(pol, sp, 7000 + seed + ti, T=T), band) for ti, sp in enumerate(especs))
            rnd = sum(TB.sat_traj(TB.run_traj("random", sp, cfg, 7000 + seed + ti), band) for ti, sp in enumerate(especs))
            grd = sum(TB.sat_traj(TB.run_traj("greedy", sp, cfg, 7000 + seed + ti, greedy_k=8), band) for ti, sp in enumerate(especs))
            rows.append(dict(seed=seed, band=bname, dmgg=round(100*dm/nT, 1), random=round(100*rnd/nT, 1), greedy=round(100*grd/nT, 1)))
        log.info(f"[s{seed}] done ({time.time()-t0:.0f}s) u0.4: " +
                 " ".join(f"{r['band']}=dm{r['dmgg']}/rn{r['random']}/gr{r['greedy']}" for r in rows[-len(BANDS):] if r['band'] == 'u0.4'))
    df = pd.DataFrame(rows); df.to_csv(R/f"exp_d5_45_{tag}.csv", index=False)
    _write_md(df, seeds, tag, time.time()-t0)
    return df


def _write_md(df, seeds, tag, secs):
    agg = df.groupby("band", sort=False).mean(numeric_only=True).reindex(BANDS).reset_index()
    kb = ["u0.6", "u0.4", "u0.3", "u0.2"]
    L = [f"# (부록) exp_d5_45 DMGG factorized 결과 표 — 13_EC_DMGG_factorized_0719.md에 통합\n",
         f"> {seeds}seed·{secs:.0f}s. factorized autoregressive 정책 vs random/greedy(시드평균).\n",
         "| band | dmgg | random | greedy | dmgg−random |", "|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        if r["band"] in kb:
            L.append(f"| {r['band']} | {r['dmgg']:.1f} | {r['random']:.1f} | {r['greedy']:.1f} | {r['dmgg']-r['random']:+.1f} |")
    u4 = agg[agg["band"] == "u0.4"].iloc[0]
    verdict = ("**dmgg > random**(factorized 아키텍처가 신호 회복?)" if u4["dmgg"] - u4["random"] > 5
               else "**dmgg ≈ random**(아키텍처 이식해도 ΔR²0.009 천장 — 신호 부재가 근본, R1-Q3 봉쇄)")
    L.append(f"\n★**결론**: u0.4서 dmgg {u4['dmgg']:.1f} vs random {u4['random']:.1f} vs greedy {u4['greedy']:.1f} → {verdict}. raw=`results/exp_d5_45_{tag}.csv`.")
    (R/f"exp_d5_45_{tag}_result.md").write_text("\n".join(L), encoding="utf-8")
    log.info(f"wrote results/exp_d5_45_{tag}_result.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=11); ap.add_argument("--n-eval", type=int, default=12)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="ec")
    ap.add_argument("--verify-r", action="store_true", help="DMGG 재현 검증: 단일 assortativity 목표 도달")
    ap.add_argument("--seed", type=int, default=None, help="★통일 프로토콜 단일 seed 실행(12밴드 U12·held-out 7000+s·멱등)")
    ap.add_argument("--full-bands", action="store_true", help="★통일 12밴드(U12)로 --seeds 전부 실행 후 --aggregate까지")
    ap.add_argument("--aggregate", action="store_true", help="seed별 CSV 취합 → raw/summary + 260807_E5_dmgg.md")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info(f"SMOKE(통일 경로) device={DEV}: seed0, ep=8, targets 2/2, T=15, bands=[u0.6,u0.4,u0.3]")
        (R / "exp_d5_45_smoke_seed0.csv").unlink(missing_ok=True)
        run_seed(0, 8, 2, 2, 15, "smoke", bands=["u0.6", "u0.4", "u0.3"])
        aggregate("smoke"); return
    if a.verify_r:
        log.info(f"★DMGG 재현 검증(단일-r) device={DEV}: {a.seeds}seed·{a.episodes}ep")
        rows = [verify_single_r(a.episodes, s, T=a.T) for s in range(a.seeds)]
        df = pd.DataFrame(rows); df.to_csv(R/"exp_d5_45_verifyR.csv", index=False)
        nr = int(df["reached"].sum())
        log.info(f"★검증 결과: {nr}/{len(df)} seed서 단일-r 목표 도달(policy_err {df['policy_err'].mean():.3f} vs random {df['random_err'].mean():.3f})")
        return
    if a.seed is not None:
        log.info(f"★통일 1-seed device={DEV}: seed={a.seed} ep={a.episodes} targets {a.n_train}/{a.n_eval} T={a.T} tag={a.tag}")
        run_seed(a.seed, a.episodes, a.n_train, a.n_eval, a.T, a.tag); return
    if a.full_bands:
        log.info(f"★통일 12밴드 device={DEV}: seeds={a.seeds} ep={a.episodes} tag={a.tag}")
        for s in range(a.seeds):
            run_seed(s, a.episodes, a.n_train, a.n_eval, a.T, a.tag)
        aggregate(a.tag); return
    log.info(f"E-C DMGG device={DEV}: seeds={a.seeds} episodes={a.episodes}")
    run(a.seeds, a.episodes, a.n_train, a.n_eval, a.T, a.tag)


if __name__ == "__main__":
    main()
