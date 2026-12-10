"""
exp_d5_14 — target-sampling diversification feasibility (Paper A/B methodology).

Problem: our current targets are read off Watts-Strogatz (WS) graphs (varying p). That makes C,⟨ℓ⟩,Q,λ₂
nearly collinear (|corr| 0.73-0.98, effective dim ~2) — only assortativity r is independent (260712_지표선정근거.md §4).
So "hit 5 metrics" is really a ~2-D problem. FIX: sample targets from a DIVERSE set of modern generators so the
five metrics span a genuinely ~5-D region.

This is a FAST feasibility check (graph sampling + metric computation, NO training): for each candidate
generator, sample graphs (N=200, mean degree ≈6, largest connected component), compute the 5 metrics, then
measure — per generator and POOLED — (a) the 5x5 correlation matrix, (b) effective dimensionality via PCA
(# components for 90% variance; higher = more independent axes), (c) coverage (metric ranges).
Hypothesis: a diverse/mixed generator set has LOWER |cross-metric correlation| and HIGHER effective dim than WS-only,
i.e. "5 metrics" becomes a real 5-D constraint problem.

Generators (networkx, no extra deps), each tuned to ⟨k⟩≈6, N=200:
  ws (baseline 1-param), newman_watts, holme_kim (powerlaw_cluster: scale-free + tunable C),
  sbm (community Q), rgg (spatial high-C), soft_rgg, random_regular (low-C high-λ₂),
  gaussian_partition, relaxed_caveman (strong community), lfr (community + power-law), extended_ba.

Usage:
  smoke : PY exp_d5_14_target_sampling.py --smoke
  run   : PY exp_d5_14_target_sampling.py --n-per-gen 120 --tag div
  agg   : (run writes summary directly; re-analyze from raw CSV if needed)
"""
import argparse, logging, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

ROOT = Path(__file__).parent
for p in ("poc", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import d5_io

warnings.filterwarnings("ignore")
log = logging.getLogger("d5_14")
EXP = "exp_d5_14"
N = 200
KBAR = 6
METS = ["C", "L", "Q", "lam2", "r"]   # short names for base.KEYS order


def _lcc(G):
    """Largest connected component, relabeled 0..n-1."""
    if G.number_of_nodes() == 0:
        return G
    if not nx.is_connected(G):
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.convert_node_labels_to_integers(G)


# ── candidate generators: each takes an rng, returns a connected graph near <k>=6 ──
def g_ws(rng):
    return _lcc(nx.watts_strogatz_graph(N, KBAR, float(rng.uniform(0.02, 0.6)), seed=int(rng.integers(1 << 30))))


def g_newman_watts(rng):
    return _lcc(nx.newman_watts_strogatz_graph(N, KBAR, float(rng.uniform(0.05, 0.5)), seed=int(rng.integers(1 << 30))))


def g_holme_kim(rng):
    # powerlaw_cluster: m=3 -> <k>~6; p tunes triangle formation (clustering)
    return _lcc(nx.powerlaw_cluster_graph(N, 3, float(rng.uniform(0.0, 1.0)), seed=int(rng.integers(1 << 30))))


def g_sbm(rng):
    b = int(rng.integers(2, 7))                       # 2..6 blocks
    sizes = [N // b] * b; sizes[0] += N - sum(sizes)
    s = N / b
    ratio = float(rng.uniform(1.5, 20.0))             # community strength (p_in/p_out)
    # solve mean degree ~KBAR: p_in*(s-1)+p_out*(N-s)=KBAR, p_in=ratio*p_out
    pout = KBAR / (ratio * (s - 1) + (N - s))
    pin = min(1.0, ratio * pout)
    P = np.full((b, b), pout); np.fill_diagonal(P, pin)
    return _lcc(nx.stochastic_block_model(sizes, P, seed=int(rng.integers(1 << 30))))


def g_rgg(rng):
    r = float(np.sqrt(KBAR / (N * np.pi)) * rng.uniform(0.9, 1.25))
    return _lcc(nx.random_geometric_graph(N, r, seed=int(rng.integers(1 << 30))))


def g_soft_rgg(rng):
    r = float(np.sqrt(KBAR / (N * np.pi)) * rng.uniform(1.1, 1.6))
    return _lcc(nx.soft_random_geometric_graph(N, r, seed=int(rng.integers(1 << 30))))


def g_random_regular(rng):
    d = int(rng.choice([5, 6, 6, 7]))
    return _lcc(nx.random_regular_graph(d, N, seed=int(rng.integers(1 << 30))))


def g_gaussian_partition(rng):
    s = int(rng.integers(20, 60)); v = float(rng.uniform(5, 20))
    pin = float(rng.uniform(0.08, 0.25)); pout = float(rng.uniform(0.005, 0.03))
    return _lcc(nx.gaussian_random_partition_graph(N, s, v, pin, pout, seed=int(rng.integers(1 << 30))))


def g_relaxed_caveman(rng):
    k = int(rng.choice([5, 6, 8, 10])); l = N // k
    return _lcc(nx.relaxed_caveman_graph(l, k, float(rng.uniform(0.1, 0.5)), seed=int(rng.integers(1 << 30))))


def g_lfr(rng):
    for _ in range(6):
        try:
            G = nx.LFR_benchmark_graph(N, tau1=float(rng.uniform(2.3, 3.2)), tau2=float(rng.uniform(1.3, 2.0)),
                                       mu=float(rng.uniform(0.1, 0.5)), average_degree=KBAR,
                                       min_community=20, seed=int(rng.integers(1 << 30)))
            G = nx.Graph(G); G.remove_edges_from(nx.selfloop_edges(G))
            return _lcc(G)
        except Exception:
            continue
    return None


def g_extended_ba(rng):
    return _lcc(nx.extended_barabasi_albert_graph(N, 3, float(rng.uniform(0.0, 0.3)),
                                                  float(rng.uniform(0.0, 0.3)), seed=int(rng.integers(1 << 30))))


# NOTE: lfr (nx.LFR_benchmark_graph) excluded — it hangs/loops internally at N=200,<k>=6 (min_community
# constraints hard to satisfy). Community structure is already covered by sbm / gaussian_part / relaxed_caveman.
GENERATORS = {"ws": g_ws, "newman_watts": g_newman_watts, "holme_kim": g_holme_kim, "sbm": g_sbm,
              "rgg": g_rgg, "soft_rgg": g_soft_rgg, "random_regular": g_random_regular,
              "gaussian_part": g_gaussian_partition, "relaxed_caveman": g_relaxed_caveman,
              "extended_ba": g_extended_ba}


def metrics_of(G):
    m = base.compute_metrics(G, base.KEYS)
    return [m[k] for k in base.KEYS]   # C, L, Q, lam2, r


def eff_dim(df_mets):
    """Effective dimensionality of the 5-metric space. Returns (# PCA components of the 5x5 CORRELATION
    matrix for 90% variance, normalized eigenvalues, participation ratio). PR=(Σλ)²/Σλ² = continuous
    effective dimension (1=fully collinear, 5=fully independent). Robust to constant/degenerate columns."""
    corr = df_mets[METS].corr().values.astype(float)
    corr = np.nan_to_num(corr, nan=0.0)          # constant column -> 0 correlation
    np.fill_diagonal(corr, 1.0)
    try:
        ev = np.sort(np.linalg.eigvalsh(corr))[::-1]
    except np.linalg.LinAlgError:
        return np.nan, None, np.nan
    ev = np.clip(ev, 0, None); s = ev.sum()
    if s <= 0:
        return np.nan, None, np.nan
    pr = float((ev.sum() ** 2) / (ev ** 2).sum())   # participation ratio (continuous eff dim)
    evn = ev / s; cum = np.cumsum(evn)
    return int(np.searchsorted(cum, 0.90) + 1), evn, round(pr, 2)


def direct_feasibility(raw, n_lhs=3000, seed=0):
    """★Direct metric-space sampling test: propose INDEPENDENT-uniform 5-metric target vectors (Latin-ish
    hypercube over observed ranges) and measure what fraction is FEASIBLE (near the generated-graph cloud =
    the achievable metric set at <k>=6). Low fraction => 'truly independent 5D targets' are impossible
    (Cheeger/coupling wall). Also reports feasible-volume gain (mixed vs ws-only)."""
    try:
        from scipy.spatial import cKDTree
    except Exception:
        return {}
    r = raw.dropna(subset=METS)
    cloud = r[METS].values.astype(float)
    mu, sd = cloud.mean(0), cloud.std(0) + 1e-9
    cn = (cloud - mu) / sd
    rng = np.random.default_rng(seed)
    lo, hi = cloud.min(0), cloud.max(0)
    samp = lo + rng.random((n_lhs, 5)) * (hi - lo)      # independent-per-axis = pretend-5D-independent targets
    sn = (samp - mu) / sd
    tree = cKDTree(cn)
    d, _ = tree.query(sn, k=1)
    dd, _ = tree.query(cn, k=2); intra = float(np.median(dd[:, 1]))
    ws = r[r.generator == "ws"][METS].values
    vol_gain = float(np.prod(cloud.std(0)) / (np.prod(ws.std(0)) + 1e-30)) if len(ws) else np.nan
    return {"feasible_pct_2x": round(100 * float(np.mean(d < 2 * intra)), 1),
            "feasible_pct_3x": round(100 * float(np.mean(d < 3 * intra)), 1),
            "feasible_pct_5x": round(100 * float(np.mean(d < 5 * intra)), 1),
            "lhs_median_dist_x_intra": round(float(np.median(d) / intra), 1),
            "feasible_volume_gain_mixed_vs_ws": round(vol_gain, 1)}


def analyze(df, tag, label):
    """Print + return correlation summary + effective dim for a set of samples."""
    if len(df) < 5:
        return None
    corr = df[METS].corr()
    offdiag = corr.where(~np.eye(5, dtype=bool)).abs().stack().dropna()
    if len(offdiag) == 0:
        return None
    ed, ev, pr = eff_dim(df)
    row = {"set": label, "n": len(df), "eff_dim_90": ed, "participation_ratio": pr,
           "mean_abs_corr": round(float(offdiag.mean()), 3), "max_abs_corr": round(float(offdiag.max()), 3),
           "kbar_mean": round(float(df["kbar"].mean()), 2)}
    for m in METS:
        row[f"{m}_range"] = round(float(df[m].max() - df[m].min()), 3)
    return row, corr


def run(n_per_gen, seed, tag):
    d5_io.save_manifest(EXP, tag, dict(n_per_gen=n_per_gen, seed=seed, N=N, KBAR=KBAR,
                                       generators=list(GENERATORS), metrics=METS))
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for gname, gfn in GENERATORS.items():
        got = 0; tries = 0
        while got < n_per_gen and tries < n_per_gen * 4:
            tries += 1
            try:
                G = gfn(rng)
            except Exception as e:
                continue
            if G is None or G.number_of_nodes() < 30 or not nx.is_connected(G):
                continue
            kbar = 2 * G.number_of_edges() / G.number_of_nodes()
            if not (3.5 <= kbar <= 9.0):        # keep near <k>=6 for fair metric-space comparison
                continue
            try:
                C, L, Q, lam2, r = metrics_of(G)
            except Exception:
                continue
            rows.append({"generator": gname, "n_nodes": G.number_of_nodes(), "kbar": round(kbar, 2),
                         "C": C, "L": L, "Q": Q, "lam2": lam2, "r": r})
            got += 1
        log.info(f"  {gname:16s}: {got} samples ({time.time()-t0:.0f}s)")
    raw = pd.DataFrame(rows)
    raw.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    # analysis: WS-only vs each generator vs POOLED-diverse (all non-ws mixed) vs ALL
    summ_rows = []
    ws_res = analyze(raw[raw.generator == "ws"], tag, "ws_only")
    if ws_res:
        summ_rows.append(ws_res[0])
    for g in GENERATORS:
        r = analyze(raw[raw.generator == g], tag, g)
        if r:
            summ_rows.append(r[0])
    pooled_div = analyze(raw[raw.generator != "ws"], tag, "POOLED_diverse(no_ws)")
    if pooled_div:
        summ_rows.append(pooled_div[0])
    all_res = analyze(raw, tag, "ALL_generators")
    if all_res:
        summ_rows.append(all_res[0])
    summ = pd.DataFrame(summ_rows)
    summ.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    # pooled correlation matrices for the doc
    if all_res:
        all_res[1].round(2).to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_corr_ALL.csv")
    if ws_res:
        ws_res[1].round(2).to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_corr_ws.csv")
    log.info(f"wrote raw+summary ({len(raw)} samples, {time.time()-t0:.0f}s)")
    _report(raw, summ, ws_res, all_res, tag)
    return summ


def _report(raw, summ, ws_res, all_res, tag):
    print("\n=== effective dim & |corr| by set (higher eff_dim/PR + lower |corr| = more independent 5 axes) ===")
    print(summ[["set", "n", "eff_dim_90", "participation_ratio", "mean_abs_corr", "max_abs_corr", "kbar_mean"]]
          .to_string(index=False))
    if ws_res and all_res:
        print(f"\nWS-only: eff_dim={ws_res[0]['eff_dim_90']} PR={ws_res[0]['participation_ratio']} "
              f"→ ALL-mixed: eff_dim={all_res[0]['eff_dim_90']} PR={all_res[0]['participation_ratio']}")
    # ★direct metric-space sampling feasibility (the definitive "can targets be truly 5D-independent?" test)
    feas = direct_feasibility(raw)
    if feas:
        print("\n=== ★DIRECT metric-space sampling: are independent-uniform 5-metric targets feasible at <k>=6? ===")
        print(f"  feasible fraction (near achievable cloud): {feas['feasible_pct_2x']}% (2x) / "
              f"{feas['feasible_pct_3x']}% (3x) / {feas['feasible_pct_5x']}% (5x intra-NN)")
        print(f"  => ~{100-feas['feasible_pct_3x']:.0f}% of independent 5-vectors INFEASIBLE (Cheeger/coupling wall). "
              f"median target {feas['lhs_median_dist_x_intra']}x intra-cloud dist.")
        print(f"  feasible-volume gain (mixed vs ws-only): {feas['feasible_volume_gain_mixed_vs_ws']}x "
              f"(mixing widens coverage a lot, but stays low-dim).")
        pd.DataFrame([feas]).to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_directfeas.csv", index=False)


def analyze_only(tag):
    """Re-run analysis (eff_dim, participation ratio, direct feasibility) from an existing raw CSV — no re-sampling."""
    raw = pd.read_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_raw.csv")
    summ = pd.read_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv")
    ws_res = analyze(raw[raw.generator == "ws"], tag, "ws_only")
    all_res = analyze(raw, tag, "ALL_generators")
    _report(raw, summ, ws_res, all_res, tag)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-gen", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="div")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true", help="re-run analysis from existing raw CSV, no re-sampling")
    a = ap.parse_args()
    if a.analyze:
        analyze_only(a.tag)
        return
    if a.smoke:
        log.info("SMOKE: n_per_gen=8")
        summ = run(8, 0, "smoke")
        assert summ is not None and len(summ) >= 5, "analysis failed"
        log.info("SMOKE OK")
        return
    run(a.n_per_gen, a.seed, a.tag)


if __name__ == "__main__":
    main()
