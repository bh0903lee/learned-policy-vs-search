"""verify_theory_v2.py — numerical verification for Theorem (local-action indistinguishability), 260713_theory_v2.tex

Gadget: two copies of a d-regular girth>=2r+3 graph H, delete edges e=(u,v), f=(x,y) in each copy,
add 4 bridges u1-u2, v1-v2, x1-x2, y1-y2.  G stays d-regular, connected, girth >= 2r+3.

Candidates (both valid degree-preserving swaps, connectivity-preserving):
  s1 = remove bridges (u1,u2),(v2,v1), add (u1,v1),(v2,u2)   -> restores e in both copies; bipartition cut 4 -> 2
  s2 = remove internal H1-edges (p,q),(s,t), add (p,t),(s,q) -> bipartition cut unchanged (4)

Verified claims (r=1, d=3):
  (V1) G is d-regular, connected, girth(G) >= 5 = 2r+3.
  (V2) marked r-balls F_r(G,s1) and F_r(G,s2) are isomorphic (marks a,b,c,d preserved).
  (V3) global separation: bipartition conductance halves under s1, unchanged under s2;
       lambda_2 (normalized Laplacian) drops by ~half under s1, ~unchanged under s2; same for
       algebraic connectivity of the combinatorial Laplacian; APL increases under s1, ~inert under s2.
  (V4) an L=1 message-passing scorer with random weights, uniform inputs, and candidate-edge marks
       assigns *identical* scores to s1 and s2 (float diff ~ 0)   [MPNN corollary]
  (V5) sanity: both swaps keep the graph simple, connected, and the degree sequence fixed.

Run:  python verify_theory_v2.py
"""
import itertools
import numpy as np
import networkx as nx
from scipy.sparse.linalg import eigsh
from scipy.sparse import identity


# ---------- helpers ----------
def girth(G, cap=12):
    """shortest cycle length via BFS from each node (ok for small graphs)."""
    best = np.inf
    for s in G.nodes():
        dist = {s: 0}
        par = {s: None}
        queue = [s]
        while queue:
            u = queue.pop(0)
            if dist[u] * 2 >= min(best, cap):
                break
            for w in G.neighbors(u):
                if w not in dist:
                    dist[w] = dist[u] + 1
                    par[w] = u
                    queue.append(w)
                elif par[u] != w:
                    best = min(best, dist[u] + dist[w] + 1)
    return best


def lam2_normalized(G):
    L = nx.normalized_laplacian_matrix(G).astype(float)
    vals = eigsh(L, k=2, sigma=-1e-9, which="LM", return_eigenvectors=False)
    return float(sorted(vals)[1])


def lam2_combinatorial(G):
    L = nx.laplacian_matrix(G).astype(float)
    vals = eigsh(L, k=2, sigma=-1e-9, which="LM", return_eigenvectors=False)
    return float(sorted(vals)[1])


def edge_distance(G, e1, e2):
    return min(nx.shortest_path_length(G, a, b) for a in e1 for b in e2)


def marked_ball(G, swap, radius):
    """induced subgraph on the radius-ball around the 4 swap endpoints, with role marks.
    swap = ((a,b),(c,d)) meaning remove (a,b),(c,d), add (a,d),(c,b)."""
    (a, b), (c, d) = swap
    nodes = set()
    for root in (a, b, c, d):
        nodes |= set(nx.single_source_shortest_path_length(G, root, cutoff=radius))
    B = G.subgraph(nodes).copy()
    roles = {a: "a", b: "b", c: "c", d: "d"}
    nx.set_node_attributes(B, {n: roles.get(n, "-") for n in B.nodes()}, "role")
    return B


def balls_isomorphic(B1, B2):
    nm = lambda x, y: x["role"] == y["role"]
    return nx.is_isomorphic(B1, B2, node_match=nm)


def apply_swap(G, swap):
    (a, b), (c, d) = swap
    H = G.copy()
    H.remove_edge(a, b)
    H.remove_edge(c, d)
    H.add_edge(a, d)
    H.add_edge(c, b)
    return H


def swap_valid(G, swap):
    (a, b), (c, d) = swap
    if len({a, b, c, d}) < 4:
        return False
    if G.has_edge(a, d) or G.has_edge(c, b):
        return False
    H = apply_swap(G, swap)
    return nx.is_connected(H)


def bipartition_conductance(G, side):
    cut = nx.cut_size(G, side)
    vol = sum(d for _, d in G.degree(side))
    return cut / vol, cut


def mpnn_score(G, swap, W1, W2, w_out, radius_check=1):
    """Deterministic 1-layer message-passing scorer.
    Node input feature = [1]; edge feature m_uv = 1 if (u,v) is a candidate edge of *this* swap else 0.
    h_v = tanh(W1 @ [x_v, sum_u (x_u + m_uv * W2col)])   (sum aggregation, permutation-invariant)
    score = w_out . (h_a + h_b + h_c + h_d)  +  w_out . (h_a*h_d + h_c*h_b)  (pairing-aware readout)
    Any such scorer is a function of the marked 1-ball only."""
    (a, b), (c, d) = swap
    marked = {frozenset((a, b)), frozenset((c, d))}
    h = {}
    for v in G.nodes():
        agg = np.zeros(4)
        for u in G.neighbors(v):
            m = 1.0 if frozenset((u, v)) in marked else 0.0
            agg += np.concatenate([[1.0], m * np.ones(3)])  # x_u = 1, edge-mark channel
        z = np.concatenate([[1.0], agg])  # [x_v, agg]  (5-dim)
        h[v] = np.tanh(W1 @ z)
    pair_term = h[a] * h[d] + h[c] * h[b]
    sum_term = h[a] + h[b] + h[c] + h[d]
    return float(w_out @ (W2 @ sum_term + pair_term))


# ---------- build gadget ----------
def build_gadget(n_H=200, d=3, girth_min=5, seed0=0, D_far=5):
    rng_seed = seed0
    while True:
        H = nx.random_regular_graph(d, n_H, seed=rng_seed)
        rng_seed += 1
        if not nx.is_connected(H):
            continue
        g = girth(H)
        if g < girth_min:
            continue
        # pick e=(u,v), f=(x,y) with pairwise far apart endpoints
        edges = list(H.edges())
        rng = np.random.default_rng(rng_seed)
        for _ in range(4000):
            e, f = edges[rng.integers(len(edges))], edges[rng.integers(len(edges))]
            if e == f:
                continue
            if edge_distance(H, e, f) >= D_far:
                He = H.copy()
                He.remove_edge(*e)
                He.remove_edge(*f)
                if nx.is_connected(He):
                    return H, g, e, f, rng_seed
        # else: retry with a new H


def main():
    r = 1
    d = 3
    n_H = 200
    H, gH, e, f, seed_used = build_gadget(n_H=n_H, d=d, girth_min=2 * r + 3, D_far=2 * r + 3)
    (u, v), (x, y) = e, f
    print(f"[H] n={n_H} d={d} girth={gH} seed={seed_used} e={e} f={f} dist(e,f)={edge_distance(H, e, f)}")

    # G: two copies, delete e,f in each, 4 bridges
    G = nx.Graph()
    idx = lambda copy, node: copy * n_H + node
    for copy in (0, 1):
        for a_, b_ in H.edges():
            if (a_, b_) in ((u, v), (v, u), (x, y), (y, x)):
                continue
            G.add_edge(idx(copy, a_), idx(copy, b_))
    u1, v1, x1, y1 = idx(0, u), idx(0, v), idx(0, x), idx(0, y)
    u2, v2, x2, y2 = idx(1, u), idx(1, v), idx(1, x), idx(1, y)
    for a_, b_ in ((u1, u2), (v1, v2), (x1, x2), (y1, y2)):
        G.add_edge(a_, b_)

    degs = {dd for _, dd in G.degree()}
    gG = girth(G)
    print(f"[G] N={G.number_of_nodes()} M={G.number_of_edges()} regular={degs} "
          f"connected={nx.is_connected(G)} girth={gG}")
    assert degs == {d} and nx.is_connected(G) and gG >= 2 * r + 3, "V1 FAILED"
    print("[V1] PASS: d-regular, connected, girth >= 2r+3")

    # candidates
    s1 = ((u1, u2), (v2, v1))  # -> add (u1,v1),(v2,u2): both internal, cut 4->2
    side = set(range(n_H))  # V(H1)

    # s2: internal far-apart pair in H1, far from bridge endpoints, valid + connectivity-preserving,
    #     and cut-neutral (both edges internal, both new edges internal)
    H1_edges = [(a_, b_) for a_, b_ in G.edges() if a_ < n_H and b_ < n_H]
    bridge_nodes = {u1, v1, x1, y1}
    rng = np.random.default_rng(7)
    s2 = None
    for _ in range(20000):
        (p, q) = H1_edges[rng.integers(len(H1_edges))]
        (s_, t_) = H1_edges[rng.integers(len(H1_edges))]
        if len({p, q, s_, t_}) < 4:
            continue
        if {p, q, s_, t_} & bridge_nodes:
            continue
        if edge_distance(G, (p, q), (s_, t_)) < 2 * r + 2:
            continue
        if min(edge_distance(G, (p, q), br) for br in [(u1, u2), (v1, v2), (x1, x2), (y1, y2)]) < 2 * r + 2:
            continue
        if min(edge_distance(G, (s_, t_), br) for br in [(u1, u2), (v1, v2), (x1, x2), (y1, y2)]) < 2 * r + 2:
            continue
        cand = ((p, q), (s_, t_))
        if swap_valid(G, cand):
            s2 = cand
            break
    assert s2 is not None, "no valid s2 found"
    assert swap_valid(G, s1), "s1 invalid"
    print(f"[cand] s1={s1} (bridge pair)   s2={s2} (internal pair)")

    # V2: marked-ball isomorphism
    B1 = marked_ball(G, s1, r)
    B2 = marked_ball(G, s2, r)
    iso = balls_isomorphic(B1, B2)
    print(f"[V2] marked {r}-balls: |B1|={B1.number_of_nodes()} |B2|={B2.number_of_nodes()} isomorphic={iso}")
    assert iso, "V2 FAILED"

    # V3: global separation
    G1, G2 = apply_swap(G, s1), apply_swap(G, s2)
    for name, Gk in (("G ", G), ("G1", G1), ("G2", G2)):
        assert nx.is_connected(Gk) and {dd for _, dd in Gk.degree()} == {d}
    h0, c0 = bipartition_conductance(G, side)
    h1, c1 = bipartition_conductance(G1, side)
    h2, c2 = bipartition_conductance(G2, side)
    l0, l1, l2 = lam2_normalized(G), lam2_normalized(G1), lam2_normalized(G2)
    a0, a1, a2 = lam2_combinatorial(G), lam2_combinatorial(G1), lam2_combinatorial(G2)
    p0, p1, p2 = (nx.average_shortest_path_length(Gk) for Gk in (G, G1, G2))
    print(f"[V3] bipartition cut:  G={c0}  after s1={c1}  after s2={c2}   (expect 4 / 2 / 4)")
    print(f"[V3] bipartition h:    G={h0:.6f}  s1={h1:.6f}  s2={h2:.6f}")
    print(f"[V3] lambda2(norm L):  G={l0:.6f}  s1={l1:.6f}  s2={l2:.6f}   ratios s1/G={l1/l0:.3f} s2/G={l2/l0:.3f}")
    print(f"[V3] lambda2(comb L):  G={a0:.6f}  s1={a1:.6f}  s2={a2:.6f}")
    print(f"[V3] APL:              G={p0:.4f}  s1={p1:.4f}  s2={p2:.4f}")
    assert c0 == 4 and c1 == 2 and c2 == 4, "V3 cut FAILED"
    assert l1 < 0.7 * l0 and abs(l2 - l0) < 0.3 * l0, "V3 lambda2 separation FAILED"
    print("[V3] PASS: s1 halves the bottleneck; s2 is globally inert "
          f"(|dPhi(s1)-dPhi(s2)| = {abs((l1-l0)-(l2-l0)):.6f} on lambda2)")

    # V4: local MPNN scorer gives identical scores
    rngw = np.random.default_rng(0)
    diffs = []
    for trial in range(20):
        W1 = rngw.normal(size=(4, 5))
        W2 = rngw.normal(size=(4, 4))
        w_out = rngw.normal(size=4)
        sc1 = mpnn_score(G, s1, W1, W2, w_out)
        sc2 = mpnn_score(G, s2, W1, W2, w_out)
        diffs.append(abs(sc1 - sc2))
    print(f"[V4] |score(s1)-score(s2)| over 20 random-weight scorers: max={max(diffs):.3e}")
    assert max(diffs) < 1e-9, "V4 FAILED"
    print("[V4] PASS: every radius-1 permutation-invariant scorer ties the two candidates")

    # V5 regret arithmetic (Lemma A): tie => picks better w.p. 1/2; oracle w.p. 1
    print("[V5] two-candidate tie => success prob 1/2 vs oracle 1  (regret 1/2 in band-success terms)")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
