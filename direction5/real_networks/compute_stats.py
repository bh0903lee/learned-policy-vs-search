"""compute_stats.py — 5-metric target vectors + analytic certificate for every downloaded network
(260714_real_networks.md §5 checklist item 2/3-analytic-part).

Per network: N, M, <k>, the 5 repo-standard metrics (clustering, APL, Q, lambda2, r),
and two pre-computable feasibility indicators:
  cert_margin = lambda2 - 2(1-Q)                 [Lemma 1: > 0 would certify infeasibility of the
                                                  (Q, lambda2) pair itself; targets from real graphs
                                                  always satisfy <= 0, but the *slack* tells how close
                                                  the target sits to the Cheeger wall]
  cert_fire_u1 = 1 if [lam2* - 2(1-Q*)]_+ / (TOL_l + 2*TOL_Q) > 1   [Corollary 1 at f=1]
  r_Hmin_ws6  = Corollary-2 step lower bound to reach r* from a WS(N,6) warm start (r0 ~= 0)

Writes network_stats.csv.   Run:  python compute_stats.py
"""
import csv
import time
from pathlib import Path

import networkx as nx
import numpy as np
from rn_common import KEYS, TOL, compute_metrics

HERE = Path(__file__).parent
EDGE_DIR = HERE / "edgelists"


def ws_delta_r_max(N, k=6, seed=0):
    """delta_r^max = (d_max-d_min)^2 / (m sigma_e^2) for a WS(N,k) warm start (Cor. 2)."""
    G = nx.connected_watts_strogatz_graph(N, k, 0.3, seed=seed)
    deg = np.array([d for _, d in G.degree()], float)
    m = G.number_of_edges()
    mu = (deg ** 2).sum() / (2 * m)
    sig2 = (deg ** 3).sum() / (2 * m) - mu ** 2
    if sig2 <= 0:
        return float("inf")  # exactly regular: r undefined / immobile
    return (deg.max() - deg.min()) ** 2 / (m * sig2)


def main():
    rows = []
    for path in sorted(EDGE_DIR.glob("*.edgelist")):
        label = path.stem
        G = nx.read_edgelist(path, nodetype=int)
        n, m = G.number_of_nodes(), G.number_of_edges()
        t0 = time.time()
        met = compute_metrics(G, apl_exact_max=1300)
        lam2, Q, r = met["spectral_gap"], met["modularity"], met["assortativity"]
        cert_margin = lam2 - 2 * (1 - Q)
        cert_fire = max(lam2 - 2 * (1 - Q), 0.0) / (TOL["spectral_gap"] + 2 * TOL["modularity"]) > 1.0
        drmax = ws_delta_r_max(min(n, 2000))
        r_hmin = int(np.ceil(max(abs(r) - TOL["assortativity"], 0) / drmax)) if np.isfinite(drmax) else -1
        rows.append({
            "label": label, "N": n, "M": m, "avg_degree": round(2 * m / n, 2),
            **{k: round(met[k], 4) for k in KEYS},
            "n_communities": met["n_communities"],
            "cert_margin": round(cert_margin, 4),
            "cert_fire_u1": int(cert_fire),
            "r_Hmin_ws6": r_hmin,
            "apl_mode": "exact" if n <= 1300 else "sampled96",
            "secs": round(time.time() - t0, 1),
        })
        print(f"{label:<20} N={n:<5} <k>={2*m/n:<5.2f} C={met['clustering']:.3f} "
              f"L={met['avg_path_length']:.2f} Q={met['modularity']:.3f} "
              f"l2={met['spectral_gap']:.4f} r={met['assortativity']:+.3f} "
              f"cert={cert_margin:+.3f} rHmin={r_hmin} ({rows[-1]['secs']}s)")
    with open(HERE / "network_stats.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"\nwrote network_stats.csv ({len(rows)} networks)")


if __name__ == "__main__":
    main()
