"""
Numerical check of the conductance lemma on the gadget (theory appendix of the paper).

Usage:
    python verify_lemma_conduct.py
"""
import numpy as np
import networkx as nx
from itertools import combinations


def build_gadget_from(H, e, f):
    n_H = H.number_of_nodes()
    (u, v), (x, y) = e, f
    G = nx.Graph()
    for copy in (0, 1):
        for a_, b_ in H.edges():
            if frozenset((a_, b_)) in (frozenset(e), frozenset(f)):
                continue
            G.add_edge(copy * n_H + a_, copy * n_H + b_)
    br = [(u, u + n_H), (v, v + n_H), (x, x + n_H), (y, y + n_H)]
    G.add_edges_from(br)
    return G, br


def apply_swap(G, swap):
    (a, b), (c, d) = swap
    Gp = G.copy()
    Gp.remove_edge(a, b)
    Gp.remove_edge(c, d)
    Gp.add_edge(a, d)
    Gp.add_edge(c, b)
    return Gp


def exhaustive_check(G, n_H, d, kappa, label):
    N = G.number_of_nodes()
    assert N == 2 * n_H
    edges = np.array(G.edges(), dtype=np.int64)
    masks = np.arange(1, 1 << N, dtype=np.uint32)
    size = np.bitwise_count(masks).astype(np.int32)
    keep = (size >= 1) & (size <= n_H)
    masks, size = masks[keep], size[keep]
    cut = np.zeros(masks.shape[0], dtype=np.int32)
    for a_, b_ in edges:
        cut += (((masks >> np.uint32(a_)) ^ (masks >> np.uint32(b_))) & 1).astype(np.int32)
    ratio = cut / (d * size)
    hmin = ratio.min()
    target = kappa / (d * n_H)
    side1 = np.uint32((1 << n_H) - 1)
    side2 = np.uint32(((1 << n_H) - 1) << n_H)
    argmin = masks[ratio == hmin]
    is_sides = set(argmin.tolist()) == {int(side1), int(side2)}
    others = ~np.isin(masks, np.array([side1, side2], dtype=np.uint32))
    bad = others & (cut <= kappa) & (ratio <= target + 1e-12)
    print(f"  [{label}] h_min={hmin:.6f} target={target:.6f} "
          f"argmin==copy-sides:{is_sides} violations:{int(bad.sum())}")
    ok = abs(hmin - target) < 1e-12 and is_sides and bad.sum() == 0
    print(f"  [{label}] {'PASS' if ok else '*** FAIL ***'}")
    return ok


def part_A():
    print("Exhaustive enumeration, Petersen gadget (N=20, 2^20 subsets)")
    H = nx.petersen_graph()
    n_H, d = 10, 3
    e, f = (0, 1), (5, 7)
    assert H.has_edge(*e) and H.has_edge(*f)
    He = H.copy(); He.remove_edge(*e); He.remove_edge(*f)
    assert nx.is_connected(He)
    G, br = build_gadget_from(H, e, f)
    assert nx.is_connected(G) and {dd for _, dd in G.degree()} == {d}
    (u, v), (x, y) = e, f
    u1, v1 = u, v
    u2, v2 = u + n_H, v + n_H
    s1 = ((u1, u2), (v2, v1))
    G1 = apply_swap(G, s1)
    assert nx.is_connected(G1)
    marked = {u, v, x, y}
    s2 = None
    H1_edges = [(a_, b_) for a_, b_ in G.edges() if a_ < n_H and b_ < n_H]
    for (p, q), (s_, t_) in combinations(H1_edges, 2):
        if {p, q, s_, t_} & marked or len({p, q, s_, t_}) < 4:
            continue
        if G.has_edge(p, t_) or G.has_edge(s_, q):
            continue
        cand = ((p, q), (s_, t_))
        Gc = apply_swap(G, cand)
        if nx.is_connected(Gc):
            s2 = cand
            G2 = Gc
            break
    assert s2 is not None
    print(f"  gadget: e={e} f={f} s1={s1} s2={s2}")
    okG = exhaustive_check(G, n_H, d, 4, "G  (kappa=4)")
    okG1 = exhaustive_check(G1, n_H, d, 2, "G1 (kappa=2)")
    okG2 = exhaustive_check(G2, n_H, d, 4, "G2 (kappa=4)")
    return okG and okG1 and okG2


if __name__ == "__main__":
    ok = part_A()
    print("=" * 60)
    print("conductance check:", "PASS" if ok else "*** FAILURES FOUND ***")
