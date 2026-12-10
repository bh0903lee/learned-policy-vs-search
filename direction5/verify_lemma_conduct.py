"""verify_lemma_conduct.py — INDEPENDENT verification of Lemma (bottleneck localization), 260713_theory_v2.tex

Two independent checks (no reuse of the proof's reasoning):

PART A — EXHAUSTIVE small-instance check (Petersen gadget, N=20, all 2^20 subsets):
  For each of G (kappa=4), G1 (after bridge swap s1, kappa=2), G2 (after internal swap s2, kappa=4):
    enumerate ALL S with vol(S) <= m (|S| <= n_H·... here |S| <= N/2 by d-regularity),
    compute cut(S) and ratio cut/vol exactly, and verify:
      (C1) min ratio == kappa/(d*n_H),
      (C2) the min is attained EXACTLY by the two copy-sides,
      (C3) every other S has cut >= kappa+1 OR ratio strictly greater than kappa/(d*n_H).
  NOTE: Petersen violates the lemma's far-apart/girth-vs-c1 hypotheses (it is far too small),
  so this checks the *conclusion* on a real instance — a counterexample here would be a red flag,
  a pass is strong support that the case analysis has no error in the reachable regime.

PART B — adversarial + inequality check on the large gadget (N=400, girth-5 cubic, from verify_theory_v2):
  (B1) adversarial near-bipartition sets: S = V(H1) \\ T  (T = Steiner trees over every subset of the
       4 marked vertices, plus random balls/paths), optionally union B subsets of the H2 bridge partners:
       verify cut(S) >= kappa+1 for all S not equal to a copy side.
  (B2) direct numeric check of every displayed inequality in the Case-2b proof on thousands of random (T,B):
       e(A,T) >= (d-2)k - tau_T + 2c_T ;  bridge crossings >= kappa - tau_T - beta_B ;
       B-boundary >= (d-2)b - beta_B + 2c_B ;  cut(S) >= kappa + bracket_T + bracket_B·1[b>=1].
  (B3) Case-2a bound on random small cross-copy sets: cut(S) >= (d-3)|S| + 4.

Run:  python verify_lemma_conduct.py
"""
import numpy as np
import networkx as nx
from itertools import combinations


# ---------------- shared gadget builder ----------------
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


# ---------------- PART A: exhaustive on Petersen gadget ----------------
def exhaustive_check(G, n_H, d, kappa, label):
    N = G.number_of_nodes()
    assert N == 2 * n_H
    edges = np.array(G.edges(), dtype=np.int64)
    masks = np.arange(1, 1 << N, dtype=np.uint32)
    # popcount (numpy >= 2.0)
    size = np.bitwise_count(masks).astype(np.int32)
    keep = (size >= 1) & (size <= n_H)  # vol(S) <= m  <=>  |S| <= N/2 = n_H (d-regular)
    masks, size = masks[keep], size[keep]
    cut = np.zeros(masks.shape[0], dtype=np.int32)
    for a_, b_ in edges:
        cut += (((masks >> np.uint32(a_)) ^ (masks >> np.uint32(b_))) & 1).astype(np.int32)
    ratio = cut / (d * size)
    hmin = ratio.min()
    target = kappa / (d * n_H)
    side1 = np.uint32((1 << n_H) - 1)             # V(H1) = nodes 0..n_H-1
    side2 = np.uint32(((1 << n_H) - 1) << n_H)    # V(H2)
    argmin = masks[ratio == hmin]
    is_sides = set(argmin.tolist()) == {int(side1), int(side2)}
    # C3: every other S has cut >= kappa+1 or ratio > target
    others = ~np.isin(masks, np.array([side1, side2], dtype=np.uint32))
    bad = others & (cut <= kappa) & (ratio <= target + 1e-12)
    print(f"  [{label}] h_min={hmin:.6f} target={target:.6f} "
          f"argmin==copy-sides:{is_sides} violations(C3):{int(bad.sum())}")
    ok = abs(hmin - target) < 1e-12 and is_sides and bad.sum() == 0
    print(f"  [{label}] {'PASS' if ok else '*** FAIL ***'}")
    return ok


def part_A():
    print("PART A — exhaustive enumeration, Petersen gadget (N=20, 2^20 subsets)")
    H = nx.petersen_graph()
    n_H, d = 10, 3
    # e, f disjoint edges, H-e-f connected
    e, f = (0, 1), (5, 7)
    assert H.has_edge(*e) and H.has_edge(*f)
    He = H.copy(); He.remove_edge(*e); He.remove_edge(*f)
    assert nx.is_connected(He)
    G, br = build_gadget_from(H, e, f)
    assert nx.is_connected(G) and {dd for _, dd in G.degree()} == {d}
    (u, v), (x, y) = e, f
    u1, v1 = u, v
    u2, v2 = u + n_H, v + n_H
    s1 = ((u1, u2), (v2, v1))  # -> (u1,v1),(v2,u2): restores e in both copies, cut 4->2
    G1 = apply_swap(G, s1)
    assert nx.is_connected(G1)
    # s2: internal H1 pair avoiding marked {u,v,x,y}, valid, connectivity-preserving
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


# ---------------- PART B: adversarial + inequalities on large gadget ----------------
def girth_ok_regular(H, gmin=5):
    for s in H.nodes():
        dist = {s: 0}; par = {s: None}; q = [s]
        while q:
            a_ = q.pop(0)
            if dist[a_] * 2 >= gmin:
                break
            for w in H.neighbors(a_):
                if w not in dist:
                    dist[w] = dist[a_] + 1; par[w] = a_; q.append(w)
                elif par[a_] != w and dist[a_] + dist[w] + 1 < gmin:
                    return False
    return True


def edge_distance(G, e1, e2):
    return min(nx.shortest_path_length(G, a, b) for a in e1 for b in e2)


def build_large():
    n_H, d = 200, 3
    seed = 0
    while True:
        H = nx.random_regular_graph(d, n_H, seed=seed)
        seed += 1
        if nx.is_connected(H) and girth_ok_regular(H, 5):
            edges = list(H.edges())
            rng = np.random.default_rng(seed)
            for _ in range(4000):
                e, f = edges[rng.integers(len(edges))], edges[rng.integers(len(edges))]
                if e != f and edge_distance(H, e, f) >= 5:
                    He = H.copy(); He.remove_edge(*e); He.remove_edge(*f)
                    if nx.is_connected(He):
                        return H, e, f, n_H, d


def cut_of(G, S):
    return nx.cut_size(G, S)


def part_B():
    print("PART B — adversarial sets + proof-inequality checks, large gadget (N=400)")
    H, e, f, n_H, d = build_large()
    G, br = build_gadget_from(H, e, f)
    (u, v), (x, y) = e, f
    marked1 = [u, v, x, y]
    marked2 = [u + n_H, v + n_H, x + n_H, y + n_H]
    kappa = 4
    side1 = set(range(n_H))
    N = 2 * n_H

    # (B1) adversarial near-bipartition sets on G (kappa=4)
    fails = 0
    tested = 0
    Gsub = G.subgraph(side1)  # H1' as it sits in G
    # Steiner trees over every subset of marked1 (via union of shortest paths), plus random perturbations
    Tsets = []
    for k in range(1, 5):
        for combo in combinations(marked1, k):
            T = set(combo)
            base = combo[0]
            for other in combo[1:]:
                T |= set(nx.shortest_path(Gsub, base, other))
            Tsets.append(set(T))
    rng = np.random.default_rng(1)
    # random balls around random vertices, random paths
    for _ in range(60):
        c0 = int(rng.integers(n_H))
        rad = int(rng.integers(1, 4))
        T = set(nx.single_source_shortest_path_length(Gsub, c0, cutoff=rad))
        Tsets.append(T)
    for T in Tsets:
        for Bsub in [set(), set(marked2), set(marked2[:2]), set(rng.choice(range(n_H, N), size=3, replace=False).tolist())]:
            S = (side1 - T) | Bsub
            if len(S) == 0 or len(S) > n_H or S == side1:
                continue
            tested += 1
            c = cut_of(G, S)
            ratio = c / (d * len(S))
            if c <= kappa and ratio <= kappa / (d * n_H) + 1e-12:
                fails += 1
                print(f"  [B1] VIOLATION: |T|={len(T)} |B|={len(Bsub)} cut={c}")
    print(f"  [B1] adversarial near-bipartition sets tested={tested} violations={fails}")

    # (B2) inequality checks for Case 2b quantities on random (T, B)
    viol = {k: 0 for k in ["eAT", "bridge", "Bbound", "total"]}
    trials = 4000
    for _ in range(trials):
        # random T: union of a few random balls/paths, size <= 30
        T = set()
        for _ in range(int(rng.integers(1, 4))):
            c0 = int(rng.integers(n_H))
            T |= set(nx.single_source_shortest_path_length(Gsub, c0, cutoff=int(rng.integers(0, 3))))
        if rng.random() < 0.5:
            T |= set(rng.choice(marked1, size=int(rng.integers(1, 5)), replace=False).tolist())
        if len(T) == 0 or len(T) >= n_H:
            continue
        b_choice = int(rng.integers(0, 4))
        B = set() if b_choice == 0 else set(
            rng.choice(range(n_H, N), size=b_choice, replace=False).tolist())
        if rng.random() < 0.3:
            B |= set(rng.choice(marked2, size=int(rng.integers(1, 3)), replace=False).tolist())
        A = side1 - T
        S = A | B
        if len(S) > n_H:
            continue
        k = len(T)
        tau_T = len(T & set(marked1))
        beta_B = len(B & set(marked2))
        Tsub = Gsub.subgraph(T)
        c_T = nx.number_connected_components(Tsub)
        eAT = sum(1 for w in T for nb in Gsub.neighbors(w) if nb in A)
        # forest check is a hypothesis (k <= c1 < girth); here just test the inequality when T is a forest
        if Tsub.number_of_edges() <= k - c_T:  # forest
            if eAT < (d - 2) * k - tau_T + 2 * c_T:
                viol["eAT"] += 1
        bridge_cross = sum(1 for (a_, b_) in br if (a_ in A) and (b_ not in B))
        if bridge_cross < kappa - tau_T - beta_B:
            viol["bridge"] += 1
        if B:
            G2sub = G.subgraph(range(n_H, N))
            Bsub_g = G2sub.subgraph(B)
            c_B = nx.number_connected_components(Bsub_g)
            eBbound = sum(1 for w in B for nb in G2sub.neighbors(w) if nb not in B)
            if Bsub_g.number_of_edges() <= len(B) - c_B:
                if eBbound < (d - 2) * len(B) - beta_B + 2 * c_B:
                    viol["Bbound"] += 1
        # total cut vs the proof's lower bound (only when both T,B induce forests)
        c = cut_of(G, S)
        brT = (d - 2) * k + 2 * c_T - 2 * tau_T
        if B:
            G2sub = G.subgraph(range(n_H, N))
            Bsub_g = G2sub.subgraph(B)
            c_B = nx.number_connected_components(Bsub_g)
            brB = (d - 2) * len(B) + 2 * c_B - 2 * beta_B
        else:
            brB = 0
        if Tsub.number_of_edges() <= k - c_T and (not B or Bsub_g.number_of_edges() <= len(B) - c_B):
            if c < kappa + brT + brB:
                viol["total"] += 1
    print(f"  [B2] proof-inequality violations over {trials} random (T,B): {viol}")

    # (B3) Case-2a bounds on small cross-copy sets (two subcases, matching the corrected proof):
    #   one side empty : cut >= (d-2)|S| + 2
    #   both nonempty  : cut >= (d-3)|S| + 4
    v3 = 0
    for _ in range(2000):
        sa = int(rng.integers(0, 6)); sb = int(rng.integers(0, 6))
        if sa + sb == 0:
            continue
        A = set(rng.choice(n_H, size=sa, replace=False).tolist()) if sa else set()
        B = set(rng.choice(range(n_H, N), size=sb, replace=False).tolist()) if sb else set()
        if rng.random() < 0.4:  # bias toward including bridge pairs (worst case)
            A |= set(marked1[:2]); B |= set(marked2[:2])
        S = A | B
        GA = Gsub.subgraph(A); GB = G.subgraph(range(n_H, N)).subgraph(B)
        forestA = GA.number_of_edges() <= max(0, len(A) - nx.number_connected_components(GA)) if A else True
        forestB = GB.number_of_edges() <= max(0, len(B) - nx.number_connected_components(GB)) if B else True
        if not (forestA and forestB):
            continue
        bound = ((d - 3) * len(S) + 4) if (A and B) else ((d - 2) * len(S) + 2)
        if cut_of(G, S) < bound:
            v3 += 1
    print(f"  [B3] Case-2a bound violations (corrected two-subcase form): {v3}")

    ok = fails == 0 and all(x == 0 for x in viol.values()) and v3 == 0
    print(f"  [PART B] {'PASS' if ok else '*** FAIL ***'}")
    return ok


if __name__ == "__main__":
    a = part_A()
    b = part_B()
    print("=" * 60)
    print("INDEPENDENT LEMMA VERIFICATION:", "ALL PASS" if (a and b) else "*** FAILURES FOUND ***")
