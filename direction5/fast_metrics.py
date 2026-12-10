"""
fast_metrics.py — 대형N 전용 fast 5-metric (샘플 APL + shift-invert λ2). exact 대비 정확도 벤치 포함.

병목(실측): compute_metrics가 N2000서 28s/call — (1) avg_path_length=전쌍 BFS O(N²), (2) spectral_gap=eigsh
which="SM"(작은 고유값 수렴 느림). 이 둘만 교체하고 clustering/modularity/assortativity는 exact 유지.
  - APL: k개 소스에서만 BFS(O(k·M)) → 평균. k=256이면 N2000서 ~8× 적은 BFS.
  - λ2: shift-invert eigsh(sigma≈0)로 최소 고유값 빠르게.
★N≤800은 기존 exact 유지(비교가능성 보존), N≥1000만 fast 적용 권장. exact 대비 오차는 __main__ 벤치서 보고.

Usage(벤치): python fast_metrics.py    # N=200/800/1200/2000서 fast vs exact 정확도·속도 표
"""
import random, time
import numpy as np, networkx as nx
from scipy.sparse.linalg import eigsh

KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]


def sampled_apl(G, n_samples=256, seed=0):
    """APL estimate via BFS from n_samples random sources in the LCC (O(k·M))."""
    if G.number_of_nodes() <= 1:
        return 0.0
    lcc = max(nx.connected_components(G), key=len); Gl = G.subgraph(lcc)
    nodes = list(Gl)
    if len(nodes) <= 1:
        return 0.0
    rng = random.Random(seed)
    srcs = nodes if len(nodes) <= n_samples else rng.sample(nodes, n_samples)
    tot = cnt = 0
    for s in srcs:
        for t, dist in nx.single_source_shortest_path_length(Gl, s).items():
            if t != s:
                tot += dist; cnt += 1
    return tot / cnt if cnt else 0.0


def fast_lam2(G):
    """λ2 (2nd-smallest normalized-Laplacian eigenvalue) via shift-invert (fast for smallest)."""
    n = G.number_of_nodes()
    if n <= 2 or G.number_of_edges() == 0:
        return 0.0
    L = nx.normalized_laplacian_matrix(G).astype(float)
    for sigma in (-1e-3, -1e-2, -0.1):                     # small negative shift → (L−σI) invertible; near-0 eigs
        try:
            vals = eigsh(L, k=2, sigma=sigma, which="LM", return_eigenvectors=False, tol=1e-4)
            return float(max(0.0, sorted(np.real(vals))[1]))
        except Exception:
            continue
    try:                                                    # fallback: original SM
        vals = eigsh(L, k=min(3, n - 1), which="SM", return_eigenvectors=False, tol=1e-3)
        return float(max(0.0, sorted(np.real(vals))[1]))
    except Exception:
        return 0.0


def make_fast_eigsh(orig_eigsh, threshold=1000):
    """eigsh 래퍼: 대형행렬의 which='SM'(작은 고유값)을 shift-invert로 대체(빠름·동일값). Stage5·metrics 공용 patch용."""
    def _wrapped(A, k=6, which="LM", **kw):
        if which == "SM" and A.shape[0] >= threshold:
            kw.pop("sigma", None)
            for sigma in (-1e-3, -1e-2, -0.1):
                try:
                    return orig_eigsh(A, k=k, sigma=sigma, which="LM", **kw)
                except Exception:
                    continue
        return orig_eigsh(A, k=k, which=which, **kw)
    return _wrapped


def make_fast_apl(orig_apl, n_samples=256, threshold=1000):
    """nx.average_shortest_path_length 래퍼: 대형 그래프는 샘플 소스 BFS(O(k·M))로 추정. Stage3·metrics 공용."""
    def _wrapped(G, **kw):
        if G.number_of_nodes() >= threshold:
            return sampled_apl(G, n_samples)
        return orig_apl(G, **kw)
    return _wrapped


def fast_compute_metrics(G, which=None, n_samples=256, seed=0):
    """fast 5-metric: sampled APL + shift-invert λ2; exact clustering/modularity/assortativity."""
    which = which or KEYS; out = {}
    if "clustering" in which:
        out["clustering"] = float(nx.average_clustering(G))
    if "avg_path_length" in which:
        out["avg_path_length"] = float(sampled_apl(G, n_samples, seed))
    if "assortativity" in which:
        try:
            out["assortativity"] = float(nx.degree_assortativity_coefficient(G)) if G.number_of_edges() else 0.0
        except Exception:
            out["assortativity"] = 0.0
    if "modularity" in which:
        try:
            from networkx.algorithms.community import greedy_modularity_communities
            c = list(greedy_modularity_communities(G))
            out["modularity"] = float(nx.algorithms.community.quality.modularity(G, c))
        except Exception:
            out["modularity"] = 0.0
    if "spectral_gap" in which:
        out["spectral_gap"] = fast_lam2(G)
    return out


def _bench():
    import sys
    sys.path.insert(0, "../src")
    from chdgn.metrics import compute_metrics as exact
    print(f"{'N':>6} {'metric':>16} {'exact':>10} {'fast':>10} {'abs_err':>9} | {'t_exact':>8} {'t_fast':>8} {'speedup':>8}")
    for N in [200, 800, 1200, 2000]:
        G = nx.watts_strogatz_graph(N, 6, 0.1, seed=1)
        t0 = time.time(); me = exact(G, KEYS); te = time.time() - t0
        t0 = time.time(); mf = fast_compute_metrics(G); tf = time.time() - t0
        for k in KEYS:
            print(f"{N:>6} {k:>16} {me[k]:>10.4f} {mf[k]:>10.4f} {abs(me[k]-mf[k]):>9.4f} |"
                  f"{te if k=='avg_path_length' else '':>8} {tf if k=='avg_path_length' else '':>8}"
                  f"{te/tf if k=='avg_path_length' else '':>8}")
        print(f"{'':>6} {'[TOTAL time]':>16} {'':>10} {'':>10} {'':>9} | {te:>8.2f} {tf:>8.2f} {te/tf:>7.1f}x")
        print()


if __name__ == "__main__":
    _bench()
