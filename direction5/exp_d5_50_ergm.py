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


def suff_stats(A, deg):
    m = deg.sum() / 2.0
    tri = np.trace(A @ A @ A) / 6.0
    two_star = np.sum(deg * (deg - 1)) / 2.0
    assort = 0.5 * float(deg @ A @ deg)
    return np.array([m, tri, two_star, assort], float)


def _delta_toggle(A, deg, u, v, add):
    du, dv = deg[u], deg[v]
    common = float(A[u] @ A[v])
    sgn = 1.0 if add else -1.0
    d_edges = sgn
    d_tri = sgn * common
    if add:
        d_two = du + dv
        sum_nu = float(A[u] @ deg); sum_nv = float(A[v] @ deg)
        d_assort = (du + 1) * (dv + 1) + sum_nu + sum_nv
    else:
        d_two = -((du - 1) + (dv - 1))
        sum_nu = float(A[u] @ deg) - dv
        sum_nv = float(A[v] @ deg) - du
        d_assort = -(du * dv + sum_nu + sum_nv)
    return np.array([d_edges, d_tri, d_two, d_assort], float)


def mh_step(A, deg, theta, rng):
    n = A.shape[0]
    u, v = rng.integers(n), rng.integers(n)
    if u == v:
        return np.zeros(4)
    add = A[u, v] == 0
    ds = _delta_toggle(A, deg, u, v, add)
    if np.log(rng.random() + 1e-300) < float(theta @ ds):
        A[u, v] = A[v, u] = 1 if add else 0
        deg[u] += 1 if add else -1; deg[v] += 1 if add else -1
        return ds
    return np.zeros(4)


def fit_ergm(s_target, n, seed, burn=None, ru_iters=500, mh_per=None):
    rng = np.random.default_rng(seed)
    m0 = int(round(s_target[0]))
    A = np.zeros((n, n), np.int8)
    idx = rng.choice(n * n, size=min(2 * m0, n * (n - 1)), replace=False)
    for k in idx:
        i, j = divmod(int(k), n)
        if i != j:
            A[i, j] = A[j, i] = 1
    deg = A.sum(1).astype(float)
    theta = np.zeros(4)
    scale = np.maximum(np.abs(s_target), 1.0)
    mh_per = mh_per or (8 * m0)
    diag = {"empty": 0, "complete": 0}
    for t in range(ru_iters):
        for _ in range(mh_per):
            mh_step(A, deg, theta, rng)
        s = suff_stats(A, deg)
        a = 0.5 / (1 + t * 0.03)
        theta = theta + a * (s_target - s) / (scale ** 2)
        if deg.sum() == 0: diag["empty"] += 1
        if deg.sum() >= n * (n - 1): diag["complete"] += 1
    return theta, A, deg, diag


def sample_ergm(theta, A, deg, n, n_samples, seed, mh_per=None):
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


def score_graph(G, target):
    if G.number_of_edges() == 0 or not nx.is_connected(G):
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
    print(f"mean relative error of the fit: edges {df.edges_relerr.mean():+.0%}, triangles {df.tri_relerr.mean():+.0%}, "
          f"two-star {df.twostar_relerr.mean():+.0%}, assortativity {df.assort_relerr.mean():+.0%}")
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
                    help="run without the convergence check of the fit")
    ap.add_argument("--diagnose", type=int, default=0, metavar="K",
                    help="fit an ERGM with a triangle term to K WS targets and report the relative error of the statistics")
    a = ap.parse_args()
    if a.diagnose:
        diagnose_degeneracy(a.diagnose); return

    if not (a.aggregate or a.smoke or a.allow_unfit):
        log.error("The ERGM fit does not converge to the observed statistics (near-degeneracy). "
                                    "Use --allow-unfit to run anyway.")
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
