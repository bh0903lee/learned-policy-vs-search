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
    deg = np.array([d for _, d in G.degree()], float)
    worst = B.worst_scaled(res, band)
    local = [worst, float(deg.std()), float(deg.max()), float(deg.min()), float(nx.average_clustering(G)),
             float(np.abs(res).mean())]
    L = nx.normalized_laplacian_matrix(G).toarray(); w = np.sort(np.linalg.eigvalsh(L))
    lam2 = float(w[1]); lam_max = float(w[-1])
    A = nx.to_scipy_sparse_array(G, nodelist=range(n), dtype=float)
    try:
        fied = base.laplacian_pe(G, n, 1)[:, 0]; fspread = float(fied.std())
    except Exception:
        fspread = 0.0
    glob = local + [lam2, lam_max, fspread]
    return np.array(local, np.float32), np.array(glob, np.float32)


def collect(targets, n_states, H, greedy_k, band, seed):
    abl = d0.D0Config(encoder="gcn", pe="none").cand_cfg(); rr = random.Random(7+seed)
    rows = []; per_t = max(1, n_states//max(len(targets), 1))
    for ti, t in enumerate(targets):
        env = base.SwapEnv(base.make_spec(t), forward_sweep=True)
        for s in range(per_t):
            if len(rows) >= n_states: break
            G, res = env.reset(5000+seed*100+ti*7+s); G = G.copy(); n = G.number_of_nodes()
            lf, gf = _feats(G, n, res, band)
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
    worst = Lf[:, 0:1]
    out = []
    for h in HORIZONS:
        y = np.array([r[0][0] - r[2][h] for r in rows], np.float32)
        r2_base = _ridge_r2(worst, y, seed)
        r2_local = _ridge_r2(Lf, y, seed)
        r2_global = _ridge_r2(Gf, y, seed)
        out.append(dict(horizon=h, r2_baseline=round(r2_base, 4), r2_local=round(r2_local, 4),
                        r2_global=round(r2_global, 4),
                        local_gain=round(r2_local-r2_base, 4), global_gain=round(r2_global-r2_base, 4),
                        improvement_std=round(float(y.std()), 4)))
        log.info(f"  h={h:>3}: R²(base)={r2_base:+.3f} R²(local)={r2_local:+.3f} R²(global)={r2_global:+.3f}")
    df = pd.DataFrame(out); df.to_csv(R/f"exp_d5_34_{tag+'_' if tag else ''}horizon.csv", index=False)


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
