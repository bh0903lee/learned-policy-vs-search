"""
exp_d5_50 — ERGM / max-entropy target-matching baseline (ICLR review #4, C5 · R2-W5).

Why: R2 (network science) notes "clean baselines at every level" omits the field's canonical target-matching
generator — an ERGM (max-entropy graph distribution matching sufficient statistics). We add it. No R/statnet
available, so we implement a Metropolis–Hastings ERGM with computable sufficient statistics and fit θ by
Robbins–Monro stochastic approximation.

Sufficient statistics (all locally computable, standard ERGM terms):
  s = ( edges,  triangles,  two-stars,  degree-assortativity-numerator Σ_{(u,v)∈E} d_u d_v )
These control density(⟨k⟩), clustering(C), degree spread, and degree correlation(r). ★By construction an ERGM
CANNOT take modularity Q or spectral gap λ₂ as sufficient statistics (they are global, non-count) — so this
baseline tests whether matching the local counts of a target graph reproduces its FULL 5-metric structure.

Protocol: for each WS target graph (same distribution as the benchmark targets), fit an ERGM to its sufficient
statistics, draw samples, and score each sample's 5-metric vector against the target's, at every tolerance band
(worst-scaled, identical to the main benchmark). Report satisfaction vs random/MH. Degeneracy is diagnosed.

Run: python exp_d5_50_ergm.py --smoke   |   --n-targets 12 --seeds 5 --tag ergm   |   --aggregate --tag ergm
"""
import argparse, glob, logging, sys, time
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37
import d5_io

log = logging.getLogger("d5_50")
EXP = "exp_d5_50"
KEYS = base.KEYS
TOL = base.TOL
BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]
BV = {b: float(b[1:]) for b in BANDS}


# ── sufficient statistics ─────────────────────────────────────────────────────
def suff_stats(A, deg):
    """(edges, triangles, two-stars, assort-num) from dense adjacency A (0/1) and degree vector deg."""
    m = deg.sum() / 2.0
    tri = np.trace(A @ A @ A) / 6.0
    two_star = np.sum(deg * (deg - 1)) / 2.0
    assort = 0.5 * float(deg @ A @ deg)                 # Σ_{(u,v)∈E} d_u d_v
    return np.array([m, tri, two_star, assort], float)


def _delta_toggle(A, deg, u, v, add):
    """Δ(sufficient stats) for toggling edge (u,v). add=True→add, False→remove. Uses current A,deg."""
    du, dv = deg[u], deg[v]
    common = float(A[u] @ A[v])                          # common neighbors → Δtriangles
    sgn = 1.0 if add else -1.0
    d_edges = sgn
    d_tri = sgn * common
    if add:
        d_two = du + dv                                  # C(d+1,2)-C(d,2)=d for each endpoint
        # Δ assort-num: new edge (du+1)(dv+1) + sum of neighbor degrees of u and v (existing incident edges gain)
        sum_nu = float(A[u] @ deg); sum_nv = float(A[v] @ deg)
        d_assort = (du + 1) * (dv + 1) + sum_nu + sum_nv
    else:
        d_two = -((du - 1) + (dv - 1))                   # removing: each endpoint loses (d-1)
        sum_nu = float(A[u] @ deg) - dv                  # neighbor-degree sum excluding the edge being removed
        sum_nv = float(A[v] @ deg) - du
        d_assort = -(du * dv + sum_nu + sum_nv)
    return np.array([d_edges, d_tri, d_two, d_assort], float)


def mh_step(A, deg, theta, rng):
    """One MH edge-toggle under P(G)∝exp(θ·s). Modifies A,deg in place; returns Δs applied (0 if rejected)."""
    n = A.shape[0]
    u, v = rng.integers(n), rng.integers(n)
    if u == v:
        return np.zeros(4)
    add = A[u, v] == 0
    ds = _delta_toggle(A, deg, u, v, add)
    if np.log(rng.random() + 1e-300) < float(theta @ ds):    # accept exp(θ·Δs)
        A[u, v] = A[v, u] = 1 if add else 0
        deg[u] += 1 if add else -1; deg[v] += 1 if add else -1
        return ds
    return np.zeros(4)


def fit_ergm(s_target, n, seed, burn=None, ru_iters=500, mh_per=None):
    """Robbins–Monro: θ_{t+1}=θ_t + a_t·(s_target − E[s]). E[s] from short MH chains. Returns (theta, A, deg, diag)."""
    rng = np.random.default_rng(seed)
    m0 = int(round(s_target[0]))
    A = np.zeros((n, n), np.int8)                        # start from ER graph with ~m0 edges
    idx = rng.choice(n * n, size=min(2 * m0, n * (n - 1)), replace=False)
    for k in idx:
        i, j = divmod(int(k), n)
        if i != j:
            A[i, j] = A[j, i] = 1
    deg = A.sum(1).astype(float)
    theta = np.zeros(4)
    scale = np.maximum(np.abs(s_target), 1.0)            # per-stat step scaling
    mh_per = mh_per or (8 * m0)
    diag = {"empty": 0, "complete": 0}
    for t in range(ru_iters):
        for _ in range(mh_per):
            mh_step(A, deg, theta, rng)
        s = suff_stats(A, deg)
        a = 0.5 / (1 + t * 0.03)                         # decreasing step
        theta = theta + a * (s_target - s) / (scale ** 2)
        if deg.sum() == 0: diag["empty"] += 1
        if deg.sum() >= n * (n - 1): diag["complete"] += 1
    return theta, A, deg, diag


def sample_ergm(theta, A, deg, n, n_samples, seed, mh_per=None):
    """Draw n_samples graphs from the fitted ERGM (continue the MH chain, thinning)."""
    rng = np.random.default_rng(seed + 12345)
    m0 = int(deg.sum() / 2)
    mh_per = mh_per or (10 * max(m0, 1))
    A = A.copy(); deg = deg.copy(); out = []
    for _ in range(n_samples):
        for _ in range(mh_per):
            mh_step(A, deg, theta, rng)
        G = nx.from_numpy_array(A)
        G.remove_edges_from(nx.selfloop_edges(G))
        out.append(G)
    return out


# ── scoring ───────────────────────────────────────────────────────────────────
def score_graph(G, target):
    """worst-scaled residual res_k=(m_k−target_k)/TOL_k; satisfied at band u iff max|res|≤u."""
    if G.number_of_edges() == 0 or not nx.is_connected(G):
        # disconnected → avg_path_length undefined; use largest component (honest: metrics on LCC)
        if G.number_of_nodes() and G.number_of_edges():
            G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
        else:
            return {b: 0 for b in BANDS}, 1e9
    try:
        m = base.compute_metrics(G, KEYS)
    except Exception:
        return {b: 0 for b in BANDS}, 1e9
    res = np.array([(m[k] - target[k]) / TOL[k] for k in KEYS])
    worst = float(np.max(np.abs(res)))
    return {b: int(worst <= BV[b]) for b in BANDS}, worst


def run_seed(seed, n_targets, n_samples, tag, N=200, kbar=6):
    p = d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv"
    if p.exists() and p.stat().st_size > 0:
        log.info(f"skip seed {seed}"); return
    t0 = time.time()
    # target graphs = WS graphs (same distribution as benchmark targets)
    rng = np.random.default_rng(seed + 1)
    rows, degen = [], []
    for ti in range(n_targets):
        pw = float(rng.uniform(0.02, 0.5))
        Gt = nx.watts_strogatz_graph(N, kbar, pw, seed=int(rng.integers(1_000_000_000)))
        if not nx.is_connected(Gt):
            Gt = nx.convert_node_labels_to_integers(Gt.subgraph(max(nx.connected_components(Gt), key=len)).copy())
        n = Gt.number_of_nodes()
        target = e37.target_from(Gt)
        At = nx.to_numpy_array(Gt, dtype=np.int8); degt = At.sum(1).astype(float)
        s_target = suff_stats(At, degt)
        theta, A, deg, diag = fit_ergm(s_target, n, seed * 1000 + ti)
        samples = sample_ergm(theta, A, deg, n, n_samples, seed * 1000 + ti)
        # degeneracy diagnostic
        n_edges = [g.number_of_edges() for g in samples]
        frac_degen = np.mean([(e == 0 or e >= n * (n - 1) / 2 * 0.95) for e in n_edges])
        degen.append(frac_degen)
        sat = {b: 0 for b in BANDS}
        for g in samples:
            sc, _ = score_graph(g, target)
            for b in BANDS: sat[b] += sc[b]
        for b in BANDS:
            rows.append(dict(exp=EXP, tag=tag, seed=seed, ti=ti, band=b,
                             sat_rate=round(100 * sat[b] / len(samples), 1), frac_degen=round(frac_degen, 2)))
        log.info(f"[s{seed} t{ti}] ERGM u1.0={100*sat['u1.0']/len(samples):.0f} u0.6={100*sat['u0.6']/len(samples):.0f} "
                 f"u0.4={100*sat['u0.4']/len(samples):.0f} degen={frac_degen:.2f} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows)
    # aggregate per band over targets
    agg = df.groupby("band")["sat_rate"].mean()
    per_seed = pd.DataFrame([dict(seed=seed, band=b, sat_rate=round(agg[b], 1),
                                  frac_degen=round(float(np.mean(degen)), 2)) for b in BANDS])
    per_seed.to_csv(p, index=False)
    log.info(f"wrote {p} (mean degen={np.mean(degen):.2f}, {time.time()-t0:.0f}s)")


def aggregate(tag):
    fs = sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*.csv")))
    if not fs:
        print(f"[aggregate] no files for {tag}"); return
    raw = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for b, g in raw.groupby("band"):
        ps = g.groupby("seed")["sat_rate"].mean()
        out.append(dict(band=b, n_seeds=len(ps), ergm_sat=round(ps.mean(), 1),
                        ergm_se=round(ps.std(ddof=1) / np.sqrt(max(len(ps), 1)), 1) if len(ps) > 1 else 0.0,
                        frac_degen=round(g["frac_degen"].mean(), 2)))
    summ = pd.DataFrame(out).set_index("band").reindex(BANDS).reset_index()
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    print(f"[aggregate] {tag}: {len(fs)} seeds\n" + summ.to_string(index=False))


def diagnose_degeneracy(n_targets, N=200, kbar=6, seed=0):
    """★#4 재설계(A): 정준 +triangle ERGM을 K개 WS 타깃에 적합 → 충분통계별 fit 상대오차를 보고.
    모델이 자기 목표 통계(특히 triangle)를 못 맞추는 정도 = triangle-term ERGM near-degeneracy의 정량 증거
    (Handcock 2003). '만족률 0%'(적합 실패 산물)가 아니라 이 진단을 논문에 싣는다."""
    rng = np.random.default_rng(seed + 1)
    rows = []
    for ti in range(n_targets):
        pw = float(rng.uniform(0.05, 0.4))
        Gt = nx.watts_strogatz_graph(N, kbar, pw, seed=int(rng.integers(1_000_000_000)))
        At = nx.to_numpy_array(Gt, dtype=np.int8); degt = At.sum(1).astype(float)
        st = suff_stats(At, degt)
        theta, A, deg, _ = fit_ergm(st, N, seed * 1000 + ti)
        smp = sample_ergm(theta, A, deg, N, 6, seed * 1000 + ti)
        sm = np.mean([suff_stats(nx.to_numpy_array(g, dtype=np.int8),
                                 np.array([d for _, d in g.degree()], float)) for g in smp], axis=0)
        rel = (sm - st) / np.maximum(np.abs(st), 1)
        rows.append(dict(ti=ti, C_target=round(float(Gt.number_of_edges() and nx.average_clustering(Gt)), 3),
                         edges_relerr=round(rel[0], 2), tri_relerr=round(rel[1], 2),
                         twostar_relerr=round(rel[2], 2), assort_relerr=round(rel[3], 2),
                         theta_norm=round(float(np.linalg.norm(theta)), 3)))
        log.info(f"[t{ti}] triangle fit relerr={rel[1]:+.0%} ({'FAILS' if rel[1] < -0.4 else 'ok'})")
    df = pd.DataFrame(rows)
    df.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, 'diag')}_diag.csv", index=False)
    print(df.to_string(index=False))
    print(f"\n★평균 fit 상대오차: edges {df.edges_relerr.mean():+.0%}, triangles {df.tri_relerr.mean():+.0%}, "
          f"two-star {df.twostar_relerr.mean():+.0%}, assort {df.assort_relerr.mean():+.0%}")
    print(f"★triangle 통계를 {abs(df.tri_relerr.mean()):.0%} 미달 → 정준 +triangle ERGM은 clustered 타깃에 "
          f"적합조차 안 됨(near-degeneracy, Handcock 2003).")
    return df


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-targets", type=int, default=12)
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--tag", type=str, default="ergm")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--allow-unfit", action="store_true",
                    help="fit 수렴 검증 없이 강행(진단용). 기본은 BLOCKED — 아래 주석 참조.")
    ap.add_argument("--diagnose", type=int, default=0, metavar="K",
                    help="★#4(A): K개 WS 타깃에 +triangle ERGM 적합→충분통계 fit 상대오차 보고(degeneracy 정량화).")
    a = ap.parse_args()
    if a.diagnose:
        diagnose_degeneracy(a.diagnose); return

    # ─────────────────────────────────────────────────────────────────────────
    # ★2026-08-04 BLOCK: 현 fit_ergm은 자기 충분통계조차 못 맞춘다(수렴 실패).
    # 진단(3 타깃, N=200): E[s] vs s_target 상대오차 = edges +16%, triangles −80~−88%,
    # two-star +42%, assort-num +64%. Robbins–Monro 스텝 스케일을 고쳐도(Fisher형
    # 1/sd 스케일) θ가 (155, 298)로 발산하면서 통계는 타깃 −24~−89%에 정체 =
    # ★triangle-term ERGM의 고전적 near-degeneracy(MLE 부재; Handcock 2003).
    #
    # 따라서 이 스크립트가 내는 "ERGM 만족률 0%"는 **모델의 성질이 아니라 적합 실패의
    # 산물**이며, 그대로 논문에 넣으면 R2(네트워크과학)가 즉시 잡는다("충분통계도 못
    # 맞추는 baseline"). frac_degen=0.0도 오도적 — 실제 병리는 empty/complete 붕괴가
    # 아니라 θ 발산+통계 정체이므로 현 진단이 그것을 못 잡는다.
    #
    # 재설계 필요(§16 계획 #4 갱신): (A) 정준 ERGM(+triangle)은 **degeneracy 자체를
    # 정량 finding으로** 보고(θ 궤적·|E[s]−s_t|/|s_t|·정체 진단), (B) 잘 정의된 동족
    # 모델(edges+2star+assort, degree-based max-entropy=β-model/config)로 실제 baseline
    # 수치를 산출 — 후자는 dK-1(exp_d5_21, 0~16%)과 연속선상.
    # 그때까지 5-seed 풀런은 무의미한 CPU 소모라 차단한다.
    if not (a.aggregate or a.smoke or a.allow_unfit):
        log.error("BLOCKED: exp_d5_50 fit이 충분통계에 수렴하지 않음(near-degeneracy). "
                  "재설계 전까지 풀런 금지 — 상세는 main() 상단 주석·16_리뷰major_2to5_계획 §4. "
                  "강행하려면 --allow-unfit.")
        return

    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        log.info("SMOKE: 1 seed, 2 targets, 4 samples")
        run_seed(0, 2, 4, "smoke_ergm"); aggregate("smoke_ergm"); return
    if a.seed is not None:
        run_seed(a.seed, a.n_targets, a.n_samples, a.tag)
    else:
        for s in range(a.seeds):
            run_seed(s, a.n_targets, a.n_samples, a.tag)
        aggregate(a.tag)


if __name__ == "__main__":
    main()
