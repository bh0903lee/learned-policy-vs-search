from pathlib import Path
import numpy as np, networkx as nx, pandas as pd
HERE = Path(__file__).parent


def lam2_normalized(G):
    n = G.number_of_nodes()
    if n < 2 or not nx.is_connected(G): return np.nan
    L = nx.normalized_laplacian_matrix(G).toarray()
    w = np.sort(np.linalg.eigvalsh(L))
    return float(w[1])


def q_cnm(G):
    try:
        comms = nx.community.greedy_modularity_communities(G)
        return float(nx.community.modularity(G, comms))
    except Exception:
        return np.nan


def check(G):
    q = q_cnm(G); l2 = lam2_normalized(G)
    if np.isnan(q) or np.isnan(l2): return None
    bound = 2*(1-q)
    return dict(n=G.number_of_nodes(), m=G.number_of_edges(), q_cnm=q, lam2=l2,
                bound=bound, slack=bound - l2, violation=int(l2 > bound + 1e-9))


def run_atlas():
    from networkx.generators.atlas import graph_atlas_g
    rows = []
    for G in graph_atlas_g():
        if G.number_of_nodes() >= 3 and nx.is_connected(G):
            r = check(G)
            if r: rows.append(r)
    return pd.DataFrame(rows)


def run_real():
    f = HERE/"real_networks"/"network_stats.csv"
    if not f.exists(): return pd.DataFrame()
    d = pd.read_csv(f)
    d = d.dropna(subset=["modularity", "spectral_gap"])
    out = []
    for _, r in d.iterrows():
        bound = 2*(1 - r["modularity"])
        out.append(dict(label=r["label"], q_cnm=float(r["modularity"]), lam2=float(r["spectral_gap"]),
                        bound=bound, slack=bound - r["spectral_gap"], violation=int(r["spectral_gap"] > bound + 1e-9)))
    return pd.DataFrame(out)


def main():
    print("="*80); print("Lemma 1 with CNM (heuristic) modularity: λ2 ≤ 2(1−Q_CNM)?"); print("="*80)
    atlas = run_atlas()
    if len(atlas):
        v = int(atlas["violation"].sum())
        print(f"\n(a) NetworkX atlas connected graphs: n={len(atlas)}  violations={v}  "
              f"(min slack={atlas['slack'].min():+.4f}, mean slack={atlas['slack'].mean():.3f})")
        print(f"    max λ2={atlas['lam2'].max():.3f}, 2(1−Q_CNM) range=[{atlas['bound'].min():.3f},{atlas['bound'].max():.3f}]")
    real = run_real()
    if len(real):
        v = int(real["violation"].sum())
        print(f"\n(b) real networks (network_stats.csv): n={len(real)}  violations={v}  "
              f"(min slack={real['slack'].min():+.4f})")
        tightest = real.nsmallest(3, "slack")[["label","q_cnm","lam2","bound","slack"]]
        print("    three smallest slacks:"); print(tightest.to_string(index=False))
    va = int(atlas["violation"].sum()) if len(atlas) else 0
    vr = int(real["violation"].sum()) if len(real) else 0
    if len(atlas): atlas.to_csv(HERE/"results"/"verify_lemma1_cnm_atlas.csv", index=False)
    if len(real): real.to_csv(HERE/"results"/"verify_lemma1_cnm_real.csv", index=False)
    print(f"\ntotal violations: atlas={va}, real={vr}")


if __name__ == "__main__":
    main()
