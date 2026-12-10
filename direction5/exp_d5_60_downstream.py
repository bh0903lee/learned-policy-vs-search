"""
exp_d5_60_downstream.py — E8: joint 통제의 downstream 실증 (21_B_downstream데모_계획_0806.md §3′/§5).

두 데모에서 "X만 맞추는 naive 재배선 vs 5-지표 밴드 통제 생성"이 동역학 결론에 주는 confounding 편향을 실측:
  D1 동기화: 기질 WS p=0.3, X=λ₂(L_norm) 사다리, 고정 C·Q·r(u=0.4), ⟨ℓ⟩=보고 공변량.
             Kuramoto 차수정규화 결합, 1차 관측량 time-to-sync τ@K*(=파일럿 중앙 K_c×2), 부차 K_c(χ 피크).
  D2 확산  : 기질 Holme–Kim, X=r 사다리, 고정 C·⟨ℓ⟩·Q·λ₂(u=0.4).
             bond 퍼콜레이션(Reed–Frost 등가) T∈{1.2,1.5,2.0}·T_c(그래프별 실측), P(outbreak>5%N)·E[size|outbreak],
             부차 chain-binomial 피크시점.
arms: controlled(고정지표+X 타깃 greedy → 밴드 내 MH 탈상관 2000, Fosdick 규약) /
      n1 XBS-류 편향 재배선(D2=Xulvi-Brunet–Sokolov 차수기반, D1=스펙트럼 방향편향) /
      n2 단일-X 유한온도 MH / n3 단일-X greedy.  naive 종료: |X−rung|≤0.4·ε_X.
분석: drift/균형표(고정지표+미통제 패널 λ_N·k-core·knn기울기·(D1)⟨ℓ⟩),
      primary=양끝 rung Y 대비의 naive−controlled 차(그래프-cluster bootstrap 95% CI),
      secondary=공통지지 절단 후 Y~X 기울기 차. 인과 서술은 "within the constrained ensemble" 한정.

Usage:
    python exp_d5_60_downstream.py --sanity                 # Kuramoto/퍼콜레이션 단위 sanity
    python exp_d5_60_downstream.py --smoke                  # 전 경로 축소 검증 (멱등)
    python exp_d5_60_downstream.py --probe [--demo d1|d2]   # 사다리 확정 → results/exp_d5_60_ladder_{d1,d2}.csv
    python exp_d5_60_downstream.py --cell d1,controlled,0   # (demo,arm,rung) 셀 M=40 (멱등·행단위 재개)
    python exp_d5_60_downstream.py --aggregate              # raw/summary CSV + 21_B md §6 결과 블록 + DONE
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, logging, math, random, sys, time, zlib
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "poc"))
sys.path.insert(0, str(ROOT.parent / "src"))
import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path, connected_components

import exp30_ablation as base                      # KEYS·TOL·candidates_for·apply_swap·sample_candidates·Ablation
from exp_d5_51_certpartition import cert_margin        # [λ₂*−2(1−Q*)]₊/(ε_λ+2ε_Q), u=1 단위
from exp_d5_14_target_sampling import g_holme_kim      # noqa: F401 — 기질 계열(powerlaw_cluster m=3)의 출처 문서화
from chdgn.metrics import modularity as _modularity, spectral_gap as _spectral_gap

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING)
log = logging.getLogger("d5-60")
R = ROOT / "results"; R.mkdir(exist_ok=True)
MD_PATH = ROOT / "21_B_downstream데모_계획_0806.md"

KEYS = base.KEYS; TOL = base.TOL
SHORT = {"clustering": "C", "avg_path_length": "L", "modularity": "Q", "spectral_gap": "lam2", "assortativity": "r"}
U = 0.4              # 밴드 (controlled 채택 기준, ε 단위)
NAIVE_TOL = 0.4      # naive 종료 |X−rung| ≤ 0.4·ε_X (§3)
N = 200; KBAR = 6
ARMS = ["controlled", "n1", "n2", "n3"]
DEMOS = {
    "d1": dict(x="spectral_gap", fixed=["clustering", "modularity", "assortativity"], substrate="ws"),
    "d2": dict(x="assortativity", fixed=["clustering", "avg_path_length", "modularity", "spectral_gap"], substrate="hk"),
}
T_MULTS = (1.2, 1.5, 2.0)
DRAW_SEED = 606      # 공유 ω/θ₀ 마스터 시드 (전 그래프·arm 공유)

CFG = dict(tag="", smoke=False, M=40,
           greedy_T=400, greedy_k=8, mh_decor=2000, n1_steps=4000, n2_steps=4000, n3_T=400,
           n_draws=10, kur_dt=0.05, kur_tmax=100.0, kc_grid_n=12, kc_draws=3, kc_tmax=60.0,
           perc_real=200, chain_runs=50,
           probe_off=list(range(-5, 6)), probe_T=400, probe_starts=3, base_ens=20, pilot_graphs=5,
           pilot_draws=3, pilot_tmax=60.0, boot_B=2000)

SMOKE_OVERRIDE = dict(tag="smoke_", smoke=True, M=2,
                      greedy_T=40, greedy_k=4, mh_decor=100, n1_steps=400, n2_steps=400, n3_T=40,
                      n_draws=2, kur_tmax=30.0, kc_grid_n=6, kc_draws=2, kc_tmax=20.0,
                      perc_real=20, chain_runs=10,
                      probe_off=[-2, 0, 2], probe_T=60, probe_starts=5, base_ens=4, pilot_graphs=2,
                      pilot_draws=2, pilot_tmax=20.0, boot_B=200)


# ── fast metrics (chdgn 정의와 동치; ⟨ℓ⟩만 scipy BFS로 16× 가속, sanity에서 동치 확인) ──────────
def _adj(G):
    return nx.to_scipy_sparse_array(G, nodelist=range(G.number_of_nodes()), format="csr", dtype=np.float64)


def _apl_fast(G):
    A = _adj(G)
    nc, lab = connected_components(A, directed=False)
    if nc > 1:
        big = np.argmax(np.bincount(lab)); idx = np.where(lab == big)[0]
        A = A[idx][:, idx]
    n = A.shape[0]
    if n <= 1:
        return 0.0
    D = shortest_path(A, method="D", unweighted=True)
    return float(D.sum() / (n * (n - 1)))


def _assort(G):
    try:
        v = float(nx.degree_assortativity_coefficient(G))
        return v if np.isfinite(v) else 0.0
    except Exception:
        return 0.0


FASTF = {"clustering": lambda G: float(nx.average_clustering(G)),
         "avg_path_length": _apl_fast,
         "modularity": lambda G: float(_modularity(G)),
         "spectral_gap": lambda G: float(_spectral_gap(G)),
         "assortativity": _assort}


def metrics_of(G, keys):
    return {k: FASTF[k](G) for k in keys}


def W_of(G, targets, keys):
    m = metrics_of(G, keys)
    return max(abs(m[k] - targets[k]) / TOL[k] for k in keys), m


def uncontrolled_panel(G):
    Ln = nx.normalized_laplacian_matrix(G, nodelist=range(G.number_of_nodes())).toarray()
    lamN = float(np.linalg.eigvalsh(Ln)[-1])
    kcore = int(max(nx.core_number(G).values()))
    knn = nx.average_degree_connectivity(G)
    degs = np.array(sorted(knn)); vals = np.array([knn[d] for d in degs])
    dcnt = np.bincount([d for _, d in G.degree()])
    wts = np.array([dcnt[d] if d < len(dcnt) else 0 for d in degs], dtype=float)
    slope = float(np.polyfit(degs, vals, 1, w=np.sqrt(np.maximum(wts, 1e-9)))[0]) if len(degs) >= 2 else float("nan")
    return dict(lamN=round(lamN, 4), kcore=kcore, knn_slope=round(slope, 4))


# ── 생성 arms ────────────────────────────────────────────────────────────────
def _try_swap(G, sw):
    """swap 적용, 비연결이면 되돌리고 False."""
    base.apply_swap(G, sw)
    if nx.is_connected(G):
        return True
    a, b, c, d = sw
    G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    return False


def greedy_to_band(G0, targets, keys, T, k, rng, stop_w):
    """true-metric greedy(후보 k 부표본 best-of, exp_d5_51 관행): W=max|scaled res| 최소화.
    무조건 이동 + best 그래프 추적, stop_w 도달 시 조기 종료. (bestG, bestW, steps) 반환."""
    G = G0.copy(); n = G.number_of_nodes()
    abl = base.Ablation("d60", k_pe=0, frac_bridge=0.0)
    w, _ = W_of(G, targets, keys)
    bestG, bestW = G.copy(), w
    steps = 0
    for t in range(T):
        if bestW <= stop_w:
            break
        cands, _pe = base.candidates_for(G, n, abl)
        if not cands:
            break
        pool = cands if len(cands) <= k else rng.sample(cands, k)
        scored = []
        for sw in pool:
            a, b, c, d = sw
            G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
            ww, _m = W_of(G, targets, keys)
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
            scored.append((ww, sw))
        scored.sort(key=lambda x: x[0])
        moved = False
        for ww, sw in scored:
            if _try_swap(G, sw):
                moved = True; steps += 1
                if ww < bestW:
                    bestW, bestG = ww, G.copy()
                break
        if not moved:
            continue
    return bestG, bestW, steps


def mh_decorrelate(G0, targets, keys, steps, rng):
    """밴드 내 MH 탈상관(Fosdick 관행): 무작위 유효 스왑 제안 → 밴드(u=0.4) 위반·비연결 시 기각."""
    G = G0.copy(); acc = 0
    for _s in range(steps):
        cands = base.sample_candidates(G, 1)
        if not cands:
            continue
        sw = cands[0]
        if not _try_swap(G, sw):
            continue
        ww, _m = W_of(G, targets, keys)
        if ww <= U:
            acc += 1
        else:
            a, b, c, d = sw
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    return G, acc


def xbs_rewire(G0, x_key, x_target, steps, rng, p_bias=0.9):
    """n1: XBS-류 편향 재배선. D2(x=r)=Xulvi-Brunet–Sokolov 차수기반(assortative/disassortative 짝짓기),
    D1(x=λ₂)=스펙트럼 방향편향(두 재배선 중 타깃 방향을 p_bias로 선택). 종료 |X−rung|≤0.4ε."""
    G = G0.copy(); eps = TOL[x_key]
    x = FASTF[x_key](G)
    bestG, bestD = G.copy(), abs(x - x_target)
    deg_based = (x_key == "assortativity")
    s = 0
    for s in range(steps):
        if abs(x - x_target) <= NAIVE_TOL * eps:
            break
        edges = list(G.edges())
        (a, b), (c, d) = rng.choice(edges), rng.choice(edges)
        if len({a, b, c, d}) < 4:
            continue
        alts = []
        for pair in (((a, c), (b, d)), ((a, d), (b, c))):
            (u1, v1), (u2, v2) = pair
            if not (G.has_edge(u1, v1) or G.has_edge(u2, v2)):
                alts.append(pair)
        if not alts:
            continue
        if deg_based:
            dg = G.degree
            def _score(pair):
                (u1, v1), (u2, v2) = pair
                return abs(dg(u1) - dg(v1)) + abs(dg(u2) - dg(v2))
            want_assort = x < x_target
            ordered = sorted(alts, key=_score)          # 앞=assortative(차수차 최소)
            pick = (ordered[0] if want_assort else ordered[-1]) if rng.random() < p_bias else rng.choice(alts)
        else:
            evals = []
            for pair in alts:
                (u1, v1), (u2, v2) = pair
                G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(u1, v1); G.add_edge(u2, v2)
                evals.append((abs(FASTF[x_key](G) - x_target), pair))
                G.remove_edge(u1, v1); G.remove_edge(u2, v2); G.add_edge(a, b); G.add_edge(c, d)
            evals.sort(key=lambda e: e[0])
            pick = evals[0][1] if rng.random() < p_bias else rng.choice(alts)
        (u1, v1), (u2, v2) = pick
        G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(u1, v1); G.add_edge(u2, v2)
        if not nx.is_connected(G):
            G.remove_edge(u1, v1); G.remove_edge(u2, v2); G.add_edge(a, b); G.add_edge(c, d)
            continue
        x = FASTF[x_key](G)
        if abs(x - x_target) < bestD:
            bestD, bestG = abs(x - x_target), G.copy()
    return bestG, s


def mh_single_x(G0, x_key, x_target, steps, rng, temp_frac=0.5):
    """n2: 단일-X 유한온도 MH — accept min(1, exp(−Δ|X−t|/T)), T=0.5·ε_X. 종료 |X−rung|≤0.4ε."""
    G = G0.copy(); eps = TOL[x_key]; Tm = temp_frac * eps
    x = FASTF[x_key](G)
    bestG, bestD = G.copy(), abs(x - x_target)
    s = 0
    for s in range(steps):
        if abs(x - x_target) <= NAIVE_TOL * eps:
            break
        cands = base.sample_candidates(G, 1)
        if not cands:
            continue
        sw = cands[0]
        if not _try_swap(G, sw):
            continue
        xn = FASTF[x_key](G)
        dlt = abs(xn - x_target) - abs(x - x_target)
        if dlt <= 0 or rng.random() < math.exp(-dlt / Tm):
            x = xn
            if abs(x - x_target) < bestD:
                bestD, bestG = abs(x - x_target), G.copy()
        else:
            a, b, c, d = sw
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    return bestG, s


# ── 기질·warm start ──────────────────────────────────────────────────────────
WS_P_GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.45, 0.6]
HK_P_GRID = list(np.round(np.linspace(0.05, 0.95, 10), 3))


def _substrate(demo, p, seed):
    if DEMOS[demo]["substrate"] == "ws":
        return nx.connected_watts_strogatz_graph(N, KBAR, p, tries=200, seed=seed)
    G = nx.powerlaw_cluster_graph(N, 3, p, seed=seed)   # Holme–Kim (g_holme_kim과 동일 계열, 연결 보장)
    return G


def warm_start(demo, targets, keys, wseed, n_rep=2):
    """target-matched warm start(§3′ 'WS p 조정'의 일반화): 기질 파라미터 그리드×n_rep 시드 풀에서
    active-W 최소 그래프. (demo,targets,wseed)만의 함수 → 같은 (rung,i)면 전 arm 동일 warm start."""
    grid = WS_P_GRID if DEMOS[demo]["substrate"] == "ws" else HK_P_GRID
    best = None
    for rep in range(n_rep):
        for j, p in enumerate(grid):
            G = _substrate(demo, p, wseed * 100 + 47 * rep + j)
            w, _m = W_of(G, targets, keys)
            if best is None or w < best[0]:
                best = (w, G, p)
    return best[1], best[2], best[0]


def baseline_targets(demo, cfg):
    """기준 앙상블(§3: G₀ 측정 → 고정지표 목표) — 중앙값. D1=WS p=0.3 고정, D2=Holme–Kim p=0.5 고정.
    (D2를 g_holme_kim의 p~U(0,1) 앙상블 median으로 잡으면 off-manifold 타깃이 되어 baseline 자체가
    도달 불가(검증 실측 W plateau 0.50>u) → D1의 'WS p=0.3 고정'과 대칭으로 p=0.5 고정. 기질 계열은
    g_holme_kim과 동일한 powerlaw_cluster(N=200, m=3).)"""
    if DEMOS[demo]["substrate"] == "ws":
        graphs = [nx.connected_watts_strogatz_graph(N, KBAR, 0.3, tries=200, seed=s) for s in range(cfg["base_ens"])]
    else:
        graphs = [nx.powerlaw_cluster_graph(N, 3, 0.5, seed=s) for s in range(cfg["base_ens"])]
    mets = pd.DataFrame([metrics_of(G, KEYS) for G in graphs])
    return {k: float(mets[k].median()) for k in KEYS}, graphs


# ── Kuramoto (차수정규화 결합, 배치 RK4) ─────────────────────────────────────
def shared_draws(n_draws):
    rng = np.random.default_rng(DRAW_SEED)
    om = rng.standard_normal((10, N)); th = rng.uniform(0.0, 2 * np.pi, (10, N))
    return om[:n_draws], th[:n_draws]


def kuramoto_traj(A, K, omega, theta0, dt, tmax):
    """θ̇ᵢ=ωᵢ+(K/kᵢ)Σⱼ Aᵢⱼ sin(θⱼ−θᵢ) — 배치 RK4. omega/theta0: (R,N). 반환 r(t): (steps+1, R)."""
    deg = np.asarray(A.sum(axis=1)).ravel()
    coef = K / np.maximum(deg, 1.0)
    steps = int(round(tmax / dt))
    Th = theta0.copy()
    rs = np.empty((steps + 1, Th.shape[0]))

    def f(T_):
        s, c = np.sin(T_), np.cos(T_)
        As = (A @ s.T).T; Ac = (A @ c.T).T
        return omega + coef * (c * As - s * Ac)

    rs[0] = np.abs(np.exp(1j * Th).mean(axis=1))
    for t in range(1, steps + 1):
        k1 = f(Th); k2 = f(Th + 0.5 * dt * k1); k3 = f(Th + 0.5 * dt * k2); k4 = f(Th + dt * k3)
        Th = Th + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        rs[t] = np.abs(np.exp(1j * Th).mean(axis=1))
    return rs


def tau_from_traj(rs, dt, tmax):
    """time-to-sync τ: 이동평균(1 time unit) r가 0.9·r∞(마지막 25% 평균) 최초 도달 시각."""
    steps = rs.shape[0] - 1
    rinf = rs[int(0.75 * steps):].mean(axis=0)
    w = max(int(round(1.0 / dt)), 1)
    kern = np.ones(w) / w
    taus = np.empty(rs.shape[1])
    for j in range(rs.shape[1]):
        sm = np.convolve(rs[:, j], kern, mode="same")
        hit = np.nonzero(sm >= 0.9 * rinf[j])[0]
        taus[j] = hit[0] * dt if len(hit) else tmax
    return taus, rinf


def _pair_draws(om, th):
    Rn = om.shape[0] * th.shape[0]
    return np.repeat(om, th.shape[0], axis=0), np.tile(th, (om.shape[0], 1)), Rn


def kc_from_chi(A, kgrid, om, th, dt, tmax):
    """부차/음성대조 K_c: χ(K)=N·⟨var_t r⟩(정상 구간 후반 50%) 피크의 K."""
    Om, Th0, _ = _pair_draws(om, th)
    chis = []
    for K in kgrid:
        rs = kuramoto_traj(A, K, Om, Th0, dt, tmax)
        st = rs[rs.shape[0] // 2:]
        chis.append(float(A.shape[0] * st.var(axis=0).mean()))
    return float(kgrid[int(np.argmax(chis))]), chis


def d1_dynamics(G, k_star, cfg):
    A = _adj(G)
    om, th = shared_draws(cfg["n_draws"])
    Om, Th0, _ = _pair_draws(om, th)
    rs = kuramoto_traj(A, k_star, Om, Th0, cfg["kur_dt"], cfg["kur_tmax"])
    taus, rinf = tau_from_traj(rs, cfg["kur_dt"], cfg["kur_tmax"])
    kgrid = k_star * np.linspace(0.15, 1.25, cfg["kc_grid_n"])
    kc, _ = kc_from_chi(A, kgrid, om[:cfg["kc_draws"]], th[:cfg["kc_draws"]], cfg["kur_dt"], cfg["kc_tmax"])
    return dict(tau_mean=round(float(taus.mean()), 3), tau_med=round(float(np.median(taus)), 3),
                tau_sd=round(float(taus.std()), 3), r_inf=round(float(rinf.mean()), 4),
                kc_chi=round(kc, 3), k_star=round(float(k_star), 3))


# ── D2: bond 퍼콜레이션 + chain-binomial ─────────────────────────────────────
def perc_stats(G, T, n_real, rng):
    """bond 퍼콜레이션: 실현당 유지엣지 성분 → 전 시드(모든 노드) 동시 평가. P(outbreak>5%N)·E[size|outbreak]/N."""
    Nn = G.number_of_nodes()
    ed = np.array(list(G.edges()), dtype=np.int64)
    thr = 0.05 * Nn
    n_out = 0; sz = 0.0; cnt = 0
    for _ in range(n_real):
        keep = rng.random(len(ed)) < T
        ek = ed[keep]
        if len(ek):
            A = sp.coo_matrix((np.ones(len(ek)), (ek[:, 0], ek[:, 1])), shape=(Nn, Nn))
            _nc, lab = connected_components(A, directed=False)
            sizes = np.bincount(lab); node_sz = sizes[lab]
            ob = node_sz > thr
            n_out += int(ob.sum()); sz += float(node_sz[ob].sum()); cnt += int(ob.sum())
    P = n_out / (n_real * Nn)
    Esz = (sz / cnt) / Nn if cnt else float("nan")
    return P, Esz


def chain_binomial_peak(G, T, n_runs, rng):
    """부차: 이산 chain-binomial(Reed–Frost) 피크 세대 — outbreak(>5%N) 조건부 평균."""
    A = _adj(G); Nn = G.number_of_nodes()
    peaks = []
    for _ in range(n_runs):
        inf = np.zeros(Nn, bool); rec = np.zeros(Nn, bool)
        inf[int(rng.integers(Nn))] = True
        newc = [1]
        while inf.any() and len(newc) < 400:
            press = A @ inf.astype(float)
            p = 1.0 - (1.0 - T) ** press
            new = (rng.random(Nn) < p) & ~inf & ~rec
            rec |= inf; inf = new
            newc.append(int(new.sum()))
        if rec.sum() > 0.05 * Nn:
            peaks.append(int(np.argmax(newc)))
    return float(np.mean(peaks)) if peaks else float("nan")


def d2_dynamics(G, cfg, rng):
    deg = np.array([d for _, d in G.degree()], dtype=float)
    k1, k2 = deg.mean(), (deg ** 2).mean()
    tc = k1 / (k2 - k1)
    out = dict(tc=round(float(tc), 4))
    for mult in T_MULTS:
        T = min(mult * tc, 1.0)
        P, Esz = perc_stats(G, T, cfg["perc_real"], rng)
        tag = str(mult).replace(".", "")
        out[f"p_out_T{tag}"] = round(P, 4); out[f"esz_T{tag}"] = round(Esz, 4) if np.isfinite(Esz) else float("nan")
    out["peak_gen"] = round(chain_binomial_peak(G, min(1.5 * tc, 1.0), cfg["chain_runs"], rng), 3)
    return out


# ── probe: 사다리 확정 (멱등) ────────────────────────────────────────────────
def ladder_path(demo, cfg):
    return R / f"exp_d5_60_{cfg['tag']}ladder_{demo}.csv"


def pilot_kstar(cfg):
    """D1 파일럿: 기준 WS p=0.3 그래프에서 χ-피크 K_c 중앙값 → K*=2×중앙 K_c (§3′)."""
    om, th = shared_draws(cfg["pilot_draws"])
    kgrid = np.linspace(0.5, 4.0, cfg["kc_grid_n"])
    kcs = []
    for s in range(cfg["pilot_graphs"]):
        G = nx.connected_watts_strogatz_graph(N, KBAR, 0.3, tries=200, seed=1000 + s)
        kc, _ = kc_from_chi(_adj(G), kgrid, om, th, cfg["kur_dt"], cfg["pilot_tmax"])
        kcs.append(kc)
    med = float(np.median(kcs))
    log.info(f"  [pilot] K_c per graph={np.round(kcs,3).tolist()} median={med:.3f} → K*={2*med:.3f}")
    return 2.0 * med, med


def run_probe(demo, cfg):
    lp = ladder_path(demo, cfg)
    if lp.exists():
        df = pd.read_csv(lp)
        nr = int((df["row_type"] == "rung").sum())
        log.info(f"[probe {demo}] ladder exists ({lp.name}, {nr} rungs) — skip (멱등)")
        return df
    x_key = DEMOS[demo]["x"]; fixed = DEMOS[demo]["fixed"]; keys = fixed + [x_key]
    eps = TOL[x_key]
    med, _graphs = baseline_targets(demo, cfg)
    x0 = med[x_key]
    log.info(f"[probe {demo}] baseline medians: " + "  ".join(f"{SHORT[k]}={med[k]:.4f}" for k in KEYS))
    rows = []
    for j in cfg["probe_off"]:
        xt = x0 + j * eps
        full5 = {**med, x_key: xt}
        margin = cert_margin(full5)
        cert_ok = margin <= U
        rec = dict(row_type="cand", cand_off=j, x_target=round(xt, 5), cert_margin=round(margin, 4),
                   cert_ok=int(cert_ok), reached=0, w_best=float("nan"), x_achieved=float("nan"), secs=0.0)
        if cert_ok:
            targets = {**{k: med[k] for k in fixed}, x_key: xt}
            t0 = time.time()
            bb = None
            for s in range(cfg["probe_starts"]):        # 다중 start(사전등록): warm-start 운 방지, 도달 시 조기 종료
                random.seed(60_100 + 977 * s + j); np.random.seed(60_100 + 977 * s + j)
                rng = random.Random(60_100 + 977 * s + j)
                Gw, wp, _w0 = warm_start(demo, targets, keys, wseed=60_500 + 977 * s + j)
                Gb, wb, _st = greedy_to_band(Gw, targets, keys, cfg["probe_T"], cfg["greedy_k"], rng, stop_w=U)
                if bb is None or wb < bb[1]:
                    bb = (Gb, wb, wp)
                if wb <= U:
                    break
            Gb, wb, wp = bb
            rec.update(reached=int(wb <= U), w_best=round(wb, 4),
                       x_achieved=round(FASTF[x_key](Gb), 5), secs=round(time.time() - t0, 1), warm_p=wp)
        rows.append(rec)
        log.info(f"  [probe {demo}] off={j:+d} x*={xt:.4f} margin={margin:.3f} "
                 f"reached={rec['reached']} W={rec['w_best']} ({rec['secs']}s)")
    # 사다리 확정: baseline(off=0) 포함 연속 도달 구간 → 등간 5수준 (도달폭<2ε → 3수준, §3′ 사전등록)
    offs = sorted(cfg["probe_off"])
    reach = {r["cand_off"]: r["reached"] for r in rows}
    if not reach.get(0, 0):
        log.warning(f"[probe {demo}] baseline rung UNREACHED — 사다리 성립 불가 (전 후보 기록만)")
        lo = hi = None
    else:
        i0 = offs.index(0); ilo = ihi = i0
        while ilo - 1 >= 0 and reach.get(offs[ilo - 1], 0):
            ilo -= 1
        while ihi + 1 < len(offs) and reach.get(offs[ihi + 1], 0):
            ihi += 1
        lo, hi = x0 + offs[ilo] * eps, x0 + offs[ihi] * eps
    if lo is not None:
        width = hi - lo
        n_r = 5 if width >= 2 * eps else 3
        if width <= 0:
            n_r = 1
        rungs = np.linspace(lo, hi, n_r) if n_r > 1 else np.array([lo])
        if cfg["smoke"]:
            rungs = rungs[-1:]   # smoke: 데모당 1 rung
        log.info(f"[probe {demo}] reached span=[{lo:.4f},{hi:.4f}] width={width:.4f} "
                 f"({width/eps:.1f}ε) → {len(rungs)} rungs: {np.round(rungs,4).tolist()}")
        k_star = kc_med = float("nan")
        if demo == "d1":
            k_star, kc_med = pilot_kstar(cfg)
        for ri, xv in enumerate(rungs):
            rows.append(dict(row_type="rung", rung_idx=ri, x_target=round(float(xv), 5),
                             cert_margin=round(cert_margin({**med, x_key: float(xv)}), 4),
                             k_star=round(k_star, 4) if np.isfinite(k_star) else float("nan"),
                             pilot_kc=round(kc_med, 4) if np.isfinite(kc_med) else float("nan"),
                             **{f"tgt_{SHORT[k]}": round(med[k], 5) for k in KEYS}))
    df = pd.DataFrame(rows)
    df.to_csv(lp, index=False)
    log.info(f"[probe {demo}] wrote {lp.name}")
    return df


# ── cell: (demo, arm, rung) M그래프 생성+동역학 (멱등·행단위 재개) ───────────
def cell_path(demo, arm, rung, cfg):
    return R / f"exp_d5_60_{cfg['tag']}cell_{demo}_{arm}_r{rung}.csv"


def _load_ladder(demo, cfg):
    lp = ladder_path(demo, cfg)
    if not lp.exists():
        raise SystemExit(f"ladder missing: {lp} — run --probe first")
    df = pd.read_csv(lp)
    if "rung_idx" not in df.columns or not (df["row_type"] == "rung").any():
        raise SystemExit(f"ladder {lp.name} has no rungs (probe failed — baseline unreached?)")
    rungs = df[df["row_type"] == "rung"].sort_values("rung_idx")
    return rungs


def generate_arm(demo, arm, targets_ctrl, keys_ctrl, x_key, x_target, Gw, rng, cfg):
    """arm별 그래프 1개 생성. 반환 (G, ok, steps)."""
    if arm == "controlled":
        Gb, wb, st = greedy_to_band(Gw, targets_ctrl, keys_ctrl, cfg["greedy_T"], cfg["greedy_k"], rng, stop_w=U)
        if wb > U:   # 같은 warm start에서 greedy 경로만 재시도(arm 간 warm-start 공유 불변) — 미달 시 최선 기록·표기(§3)
            Gb2, wb2, st2 = greedy_to_band(Gw, targets_ctrl, keys_ctrl, cfg["greedy_T"], cfg["greedy_k"],
                                           rng, stop_w=U)
            if wb2 < wb:
                Gb, wb, st = Gb2, wb2, st + st2
        ok = wb <= U
        if ok:
            Gb, _acc = mh_decorrelate(Gb, targets_ctrl, keys_ctrl, cfg["mh_decor"], rng)
        return Gb, ok, st
    if arm == "n1":
        G, st = xbs_rewire(Gw, x_key, x_target, cfg["n1_steps"], rng)
    elif arm == "n2":
        G, st = mh_single_x(Gw, x_key, x_target, cfg["n2_steps"], rng)
    elif arm == "n3":
        G, wb, st = greedy_to_band(Gw, {x_key: x_target}, [x_key], cfg["n3_T"], cfg["greedy_k"], rng,
                                   stop_w=NAIVE_TOL)
        return G, wb <= NAIVE_TOL, st
    else:
        raise ValueError(arm)
    ok = abs(FASTF[x_key](G) - x_target) <= NAIVE_TOL * TOL[x_key]
    return G, ok, st


def run_cell(demo, arm, rung, cfg):
    rungs = _load_ladder(demo, cfg)
    row = rungs[rungs["rung_idx"] == rung]
    if not len(row):
        raise SystemExit(f"rung {rung} not in ladder ({sorted(rungs['rung_idx'])})")
    row = row.iloc[0]
    x_key = DEMOS[demo]["x"]; fixed = DEMOS[demo]["fixed"]; keys_ctrl = fixed + [x_key]
    x_target = float(row["x_target"])
    med = {k: float(row[f"tgt_{SHORT[k]}"]) for k in KEYS}
    targets_ctrl = {**{k: med[k] for k in fixed}, x_key: x_target}
    k_star = float(row["k_star"]) if demo == "d1" else float("nan")
    cp = cell_path(demo, arm, rung, cfg)
    done = set()
    if cp.exists():
        done = set(pd.read_csv(cp)["gidx"].astype(int))
        log.info(f"[cell {demo},{arm},r{rung}] resume: {len(done)}/{cfg['M']} done")
    t00 = time.time()
    for i in range(cfg["M"]):
        if i in done:
            continue
        wseed = 61_000 + rung * 101 + i                      # arm 무관: 같은 (rung,i) → 같은 warm start
        aseed = zlib.crc32(f"{demo}|{arm}|{rung}|{i}".encode()) % (2 ** 31)
        random.seed(aseed); np.random.seed(aseed)
        rng = random.Random(aseed); nrng = np.random.default_rng(aseed)
        Gw, wp, _w0 = warm_start(demo, targets_ctrl, keys_ctrl, wseed)
        t0 = time.time()
        G, ok, steps = generate_arm(demo, arm, targets_ctrl, keys_ctrl, x_key, x_target, Gw, rng, cfg)
        gsec = time.time() - t0
        m5 = metrics_of(G, KEYS)
        wact, _ = W_of(G, targets_ctrl, keys_ctrl)
        rec = dict(demo=demo, arm=arm, rung=rung, x_target=round(x_target, 5), gidx=i, warm_p=wp,
                   gen_ok=int(ok), gen_steps=steps, gen_secs=round(gsec, 1),
                   **{SHORT[k]: round(m5[k], 5) for k in KEYS},
                   W_active=round(wact, 4), **uncontrolled_panel(G))
        t1 = time.time()
        rec.update(d1_dynamics(G, k_star, cfg) if demo == "d1" else d2_dynamics(G, cfg, nrng))
        rec["dyn_secs"] = round(time.time() - t1, 1)
        pd.DataFrame([rec]).to_csv(cp, mode="a", header=not cp.exists(), index=False)
        log.info(f"  [{demo},{arm},r{rung}] g{i} ok={int(ok)} W={wact:.2f} "
                 f"{SHORT[x_key]}={m5[x_key]:.4f} gen={gsec:.0f}s dyn={rec['dyn_secs']}s "
                 f"({(time.time()-t00):.0f}s tot)")
    log.info(f"[cell {demo},{arm},r{rung}] complete ({time.time()-t00:.0f}s)")


# ── aggregate ────────────────────────────────────────────────────────────────
YCOLS = {"d1": [("tau_mean", "primary"), ("kc_chi", "negctrl")],
         "d2": [("p_out_T15", "primary"), ("esz_T15", "primary"),
                ("p_out_T12", "extraT"), ("esz_T12", "extraT"),
                ("p_out_T20", "extraT"), ("esz_T20", "extraT"), ("peak_gen", "secondaryY")]}
COVARS = {"d1": ["L", "lamN", "kcore", "knn_slope"], "d2": ["lamN", "kcore", "knn_slope"]}


def _boot_ci(fn, groups, B, rng):
    """groups: list of 1-D arrays; fn(list of resampled means?) — 여기선 fn이 [mean(g) for g]로 통계 계산."""
    obs = fn([g.mean() for g in groups])
    bs = np.empty(B)
    for b in range(B):
        bs[b] = fn([g[rng.integers(0, len(g), len(g))].mean() for g in groups])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _slope(x, y):
    if len(x) < 3 or np.std(x) < 1e-12:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def _boot_slope_diff(dn, dc, xcol, ycol, B, rng):
    """공통지지 절단 후 기울기 차(naive−controlled); rung-층화 그래프 재표본 bootstrap."""
    lo = max(dn[xcol].min(), dc[xcol].min()); hi = min(dn[xcol].max(), dc[xcol].max())
    dn = dn[(dn[xcol] >= lo) & (dn[xcol] <= hi)]; dc = dc[(dc[xcol] >= lo) & (dc[xcol] <= hi)]
    if len(dn) < 3 or len(dc) < 3:
        return (float("nan"),) * 5 + (lo, hi)
    sn = _slope(dn[xcol].values, dn[ycol].values); sc = _slope(dc[xcol].values, dc[ycol].values)
    bs = []
    for _b in range(B):
        def rs(d):
            parts = [g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 30)))
                     for _r, g in d.groupby("rung")]
            return pd.concat(parts)
        rn, rc = rs(dn), rs(dc)
        bs.append(_slope(rn[xcol].values, rn[ycol].values) - _slope(rc[xcol].values, rc[ycol].values))
    bs = np.array([b for b in bs if np.isfinite(b)])
    if not len(bs):
        return sn, sc, sn - sc, float("nan"), float("nan"), lo, hi
    q = np.percentile(bs, [2.5, 97.5])
    return sn, sc, sn - sc, float(q[0]), float(q[1]), lo, hi


def run_aggregate(cfg):
    cells = sorted(R.glob(f"exp_d5_60_{cfg['tag']}cell_*.csv"))
    if cfg["tag"] == "":   # smoke 셀 오염 방지
        cells = [c for c in cells if "smoke" not in c.name]
    if not cells:
        log.error("no cell CSVs — run --cell first"); return
    df = pd.concat([pd.read_csv(c) for c in cells], ignore_index=True)
    raw_p = R / f"exp_d5_60_{cfg['tag']}raw.csv"
    df.to_csv(raw_p, index=False)
    rng = np.random.default_rng(60606)
    rows = []
    complete = True
    for demo in sorted(df["demo"].unique()):
        dd = df[df["demo"] == demo]
        x_key = DEMOS[demo]["x"]; xs = SHORT[x_key]; fixed = DEMOS[demo]["fixed"]
        lad = _load_ladder(demo, cfg)
        med = {k: float(lad.iloc[0][f"tgt_{SHORT[k]}"]) for k in KEYS}
        n_rungs = len(lad)
        exp_rows = 4 * n_rungs * cfg["M"]
        if len(dd) < exp_rows:
            complete = False
            log.warning(f"[aggregate] {demo}: {len(dd)}/{exp_rows} rows — incomplete")
        # drift/균형표
        for (arm, rung), g in dd.groupby(["arm", "rung"]):
            for k in fixed:
                rows.append(dict(demo=demo, kind="drift", arm=arm, rung=rung, metric=SHORT[k],
                                 value=round(float((g[SHORT[k]] - med[k]).abs().mean() / TOL[k]), 3), n=len(g)))
            rows.append(dict(demo=demo, kind="x_dev", arm=arm, rung=rung, metric=xs,
                             value=round(float((g[xs] - g["x_target"]).abs().mean() / TOL[x_key]), 3), n=len(g)))
            rows.append(dict(demo=demo, kind="x_mean", arm=arm, rung=rung, metric=xs,
                             value=round(float(g[xs].mean()), 4), n=len(g)))
            rows.append(dict(demo=demo, kind="gen_ok", arm=arm, rung=rung, metric="gen_ok",
                             value=round(float(g["gen_ok"].mean()), 3), n=len(g)))
            for cv in COVARS[demo]:
                rows.append(dict(demo=demo, kind="covar", arm=arm, rung=rung, metric=cv,
                                 value=round(float(g[cv].mean()), 4), n=len(g)))
        # primary: 양끝 rung Y 대비 (naive−controlled 차, 그래프-cluster bootstrap)
        rlo, rhi = int(dd["rung"].min()), int(dd["rung"].max())
        for ycol, role in YCOLS[demo]:
            if ycol not in dd.columns:
                continue
            dc = dd[dd["arm"] == "controlled"]
            c_top = dc[dc["rung"] == rhi][ycol].dropna().values
            c_bot = dc[dc["rung"] == rlo][ycol].dropna().values
            for arm in ("n1", "n2", "n3"):
                da = dd[dd["arm"] == arm]
                a_top = da[da["rung"] == rhi][ycol].dropna().values
                a_bot = da[da["rung"] == rlo][ycol].dropna().values
                if min(map(len, (a_top, a_bot, c_top, c_bot))) < 2:
                    rows.append(dict(demo=demo, kind="primary", arm=arm, metric=ycol, role=role,
                                     value=float("nan"), n=0))
                    continue
                obs, lo, hi = _boot_ci(lambda m: (m[0] - m[1]) - (m[2] - m[3]),
                                       [a_top, a_bot, c_top, c_bot], cfg["boot_B"], rng)
                rows.append(dict(demo=demo, kind="primary", arm=arm, metric=ycol, role=role,
                                 value=round(obs, 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                                 contrast_naive=round(float(a_top.mean() - a_bot.mean()), 4),
                                 contrast_ctrl=round(float(c_top.mean() - c_bot.mean()), 4),
                                 n=len(a_top) + len(a_bot) + len(c_top) + len(c_bot)))
            # secondary: 공통지지 기울기
            dc2 = dd[dd["arm"] == "controlled"].dropna(subset=[ycol])
            for arm in ("n1", "n2", "n3"):
                da2 = dd[dd["arm"] == arm].dropna(subset=[ycol])
                sn, sc, dl, lo, hi, slo, shi = _boot_slope_diff(da2, dc2, xs, ycol, cfg["boot_B"], rng)
                rows.append(dict(demo=demo, kind="secondary_slope", arm=arm, metric=ycol, role=role,
                                 value=round(dl, 4) if np.isfinite(dl) else float("nan"),
                                 ci_lo=round(lo, 4) if np.isfinite(lo) else float("nan"),
                                 ci_hi=round(hi, 4) if np.isfinite(hi) else float("nan"),
                                 slope_naive=round(sn, 4) if np.isfinite(sn) else float("nan"),
                                 slope_ctrl=round(sc, 4) if np.isfinite(sc) else float("nan"),
                                 support_lo=round(slo, 4), support_hi=round(shi, 4)))
    summ = pd.DataFrame(rows)
    summ_p = R / f"exp_d5_60_{cfg['tag']}summary.csv"
    summ.to_csv(summ_p, index=False)
    log.info(f"[aggregate] wrote {raw_p.name} ({len(df)} rows), {summ_p.name} ({len(summ)} rows)")
    block = _md_block(df, summ, cfg, complete)
    if cfg["smoke"]:
        (R / "exp_d5_60_smoke_mdblock.md").write_text(block, encoding="utf-8")
        log.info("[aggregate] smoke: md block → results/exp_d5_60_smoke_mdblock.md (본 md 미수정)")
    else:
        _append_md(block)
        if complete:
            (R / "exp_d5_60.DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
            log.info("[aggregate] DONE marker written")
        else:
            log.warning("[aggregate] incomplete cells — DONE 미기록")


def _md_block(df, summ, cfg, complete):
    L = ["<!-- E8-RESULTS -->",
         f"### E8 결과 (자동 기입: exp_d5_60, {time.strftime('%Y-%m-%d %H:%M')}, "
         f"{len(df)} graphs{'' if complete else ' — INCOMPLETE'})", ""]
    for demo in sorted(df["demo"].unique()):
        x_key = DEMOS[demo]["x"]
        L.append(f"**{demo.upper()}** (X={SHORT[x_key]}, 기질={'WS p=0.3' if demo=='d1' else 'Holme–Kim'})")
        dr = summ[(summ["demo"] == demo) & (summ["kind"] == "drift")]
        if len(dr):
            L += ["", "| arm | 고정지표 최대 drift(|이탈|/ε, rung 평균) | 최악 rung |", "|---|---|---|"]
            for arm, g in dr.groupby("arm"):
                per_rung = g.groupby("rung")["value"].max()
                L.append(f"| {arm} | {per_rung.mean():.2f} | {per_rung.max():.2f} (r{int(per_rung.idxmax())}) |")
        pr = summ[(summ["demo"] == demo) & (summ["kind"] == "primary")]
        if len(pr):
            L += ["", "| Y | arm | Δnaive | Δctrl | bias(naive−ctrl) | 95% CI |", "|---|---|---|---|---|---|"]
            for _i, r in pr.iterrows():
                if not np.isfinite(r.get("value", float("nan"))):
                    L.append(f"| {r['metric']} | {r['arm']} | — | — | — | (표본부족) |")
                else:
                    L.append(f"| {r['metric']}({r['role']}) | {r['arm']} | {r['contrast_naive']:+.3f} | "
                             f"{r['contrast_ctrl']:+.3f} | {r['value']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] |")
        sl = summ[(summ["demo"] == demo) & (summ["kind"] == "secondary_slope")]
        if len(sl):
            L += ["", "| Y | arm | slope naive | slope ctrl | Δslope | 95% CI |", "|---|---|---|---|---|---|"]
            for _i, r in sl.iterrows():
                if not np.isfinite(r.get("value", float("nan"))):
                    L.append(f"| {r['metric']} | {r['arm']} | — | — | — | (지지부족) |")
                else:
                    L.append(f"| {r['metric']} | {r['arm']} | {r['slope_naive']:+.3f} | {r['slope_ctrl']:+.3f} | "
                             f"{r['value']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] |")
        L.append("")
    L += [f"raw=`results/exp_d5_60_{cfg['tag']}raw.csv`, summary=`results/exp_d5_60_{cfg['tag']}summary.csv`, "
          f"ladder=`results/exp_d5_60_{cfg['tag']}ladder_{{d1,d2}}.csv`", "<!-- /E8-RESULTS -->"]
    return "\n".join(L)


def _append_md(block, md_path=MD_PATH):
    txt = md_path.read_text(encoding="utf-8")
    B, E = "<!-- E8-RESULTS -->", "<!-- /E8-RESULTS -->"
    if B in txt and E in txt:
        pre = txt[:txt.index(B)]; post = txt[txt.index(E) + len(E):]
        txt = pre + block + post
    else:
        txt = txt.rstrip("\n") + "\n\n" + block + "\n"
    md_path.write_text(txt, encoding="utf-8")
    log.info(f"[aggregate] results block → {md_path.name} §6")


# ── sanity ───────────────────────────────────────────────────────────────────
def run_sanity():
    ok = True
    # fast metrics ≡ chdgn compute_metrics
    from chdgn.metrics import compute_metrics
    for G in (nx.connected_watts_strogatz_graph(N, KBAR, 0.3, seed=0),
              nx.powerlaw_cluster_graph(N, 3, 0.4, seed=1)):
        ref = compute_metrics(G, KEYS); m = metrics_of(G, KEYS)
        d = {k: abs(ref[k] - m[k]) for k in KEYS}
        log.info(f"[sanity] fast-metrics max |Δ| vs chdgn = {max(d.values()):.2e}")
        ok &= max(d.values()) < 1e-6
    # Kuramoto: 완전그래프 K≫K_c → 빠른 동기화 (τ 짧음, r∞ 높음); K≪K_c → 비동기
    Gc = nx.complete_graph(60); A = _adj(Gc)
    om, th = np.random.default_rng(1).standard_normal((3, 60)), np.random.default_rng(2).uniform(0, 2 * np.pi, (3, 60))
    rs_hi = kuramoto_traj(A, 10.0, om, th, 0.05, 50.0)
    taus, rinf = tau_from_traj(rs_hi, 0.05, 50.0)
    rs_lo = kuramoto_traj(A, 0.2, om, th, 0.05, 50.0)
    _t2, rinf_lo = tau_from_traj(rs_lo, 0.05, 50.0)
    log.info(f"[sanity] Kuramoto complete-graph: K=10 r∞={rinf.mean():.3f} τ={taus.mean():.2f} "
             f"(tmax=50) | K=0.2 r∞={rinf_lo.mean():.3f}")
    ok &= rinf.mean() > 0.8 and taus.mean() < 25.0 and rinf_lo.mean() < 0.4
    # 퍼콜레이션: T=0 → outbreak 없음; T=1 → 전 그래프 (connected) E[size|outbreak]=1
    Gp = nx.connected_watts_strogatz_graph(N, KBAR, 0.3, seed=3)
    rng = np.random.default_rng(4)
    p0, _ = perc_stats(Gp, 0.0, 50, rng)
    p1, e1 = perc_stats(Gp, 1.0, 5, rng)
    log.info(f"[sanity] percolation: T=0 P={p0} | T=1 P={p1} E[sz|ob]={e1}")
    ok &= p0 == 0.0 and p1 == 1.0 and abs(e1 - 1.0) < 1e-9
    log.info(f"[sanity] {'ALL PASS' if ok else 'FAIL'}")
    return ok


# ── main ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--demo", default="both", choices=["d1", "d2", "both"])
    ap.add_argument("--cell", type=str, default=None, help="demo,arm,rung  e.g. d1,controlled,0")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--M", type=int, default=None)
    a = ap.parse_args()
    cfg = dict(CFG)
    if a.smoke:
        cfg.update(SMOKE_OVERRIDE)
    if a.M is not None:
        cfg["M"] = a.M
    if a.sanity:
        sys.exit(0 if run_sanity() else 1)
    if a.smoke:
        log.info("SMOKE: 두 데모 각 1 rung × arm 4종 × M=2, 동역학 축소 — 전 경로 검증")
        for demo in ("d1", "d2"):
            run_probe(demo, cfg)
        for demo in ("d1", "d2"):
            rungs = _load_ladder(demo, cfg)
            for arm in ARMS:
                for ri in sorted(rungs["rung_idx"].astype(int)):
                    run_cell(demo, arm, ri, cfg)
        run_aggregate(cfg)
        return
    if a.probe:
        demos = ["d1", "d2"] if a.demo == "both" else [a.demo]
        for demo in demos:
            run_probe(demo, cfg)
        return
    if a.cell:
        demo, arm, rung = a.cell.split(",")
        assert demo in DEMOS and arm in ARMS
        run_cell(demo, arm, int(rung), cfg)
        return
    if a.aggregate:
        run_aggregate(cfg)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
