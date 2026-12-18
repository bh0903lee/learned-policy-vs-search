#!/usr/bin/env python3
"""
Numerical checks of the exclusion bound under exact partitions and of the Delta-r identity (theory appendix of the paper).
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from fractions import Fraction

import networkx as nx
import numpy as np

TOL = 1e-10


def set_partitions(items: Sequence[int]) -> Iterator[list[list[int]]]:
    if not items:
        yield []
        return
    first = items[0]
    for rest in set_partitions(items[1:]):
        yield [[first]] + [block[:] for block in rest]
        for i in range(len(rest)):
            out = [block[:] for block in rest]
            out[i] = [first] + out[i]
            yield out


def normalized_lambda2(G: nx.Graph) -> float:
    nodes = list(G.nodes())
    A = nx.to_numpy_array(G, nodelist=nodes, dtype=float)
    deg = A.sum(axis=1)
    if np.any(deg <= 0):
        raise ValueError("normalized Laplacian requires positive degrees")
    dinv = np.diag(1.0 / np.sqrt(deg))
    L = np.eye(len(nodes)) - dinv @ A @ dinv
    vals = np.linalg.eigvalsh(L)
    return float(vals[1])


def partition_stats(G: nx.Graph, partition: list[list[int]]) -> tuple[float, list[float], list[int], list[float]]:
    m = G.number_of_edges()
    deg = dict(G.degree())
    vols: list[int] = []
    cuts: list[int] = []
    ps: list[float] = []
    internal = 0
    for block in partition:
        S = set(block)
        vol = sum(deg[v] for v in S)
        cut = sum(1 for u, v in G.edges() if (u in S) ^ (v in S))
        mc = sum(1 for u, v in G.edges() if u in S and v in S)
        vols.append(vol)
        cuts.append(cut)
        ps.append(vol / (2.0 * m))
        internal += mc
    q = internal / m - sum(p * p for p in ps)
    ratios = [c / v for c, v in zip(cuts, vols)]
    return q, ps, vols, ratios


def check_q_lambda() -> dict[str, float | int]:
    graphs = [G.copy() for G in nx.graph_atlas_g() if 2 <= G.number_of_nodes() <= 7 and nx.is_connected(G)]
    partitions_checked = 0
    first_violations = 0
    second_violations = 0
    worst_first_excess = -float("inf")
    worst_second_excess = -float("inf")
    min_first_slack = float("inf")

    for G in graphs:
        G = nx.convert_node_labels_to_integers(G)
        lam2 = normalized_lambda2(G)
        nodes = list(G.nodes())
        for P in set_partitions(nodes):
            if len(P) < 2:
                continue
            partitions_checked += 1
            q, ps, vols, ratios = partition_stats(G, P)
            sum_p2 = sum(p * p for p in ps)

            second_excess = lam2 - 2.0 * (1.0 - q)
            worst_second_excess = max(worst_second_excess, second_excess)
            if second_excess > TOL:
                second_violations += 1

            denom = 1.0 - sum_p2
            if denom <= 0:
                raise AssertionError("nontrivial partition must have positive denominator")
            first = (1.0 - q - sum_p2) / denom
            first_excess = lam2 - first
            worst_first_excess = max(worst_first_excess, first_excess)
            min_first_slack = min(min_first_slack, first - lam2)
            if first_excess > TOL:
                first_violations += 1

    return {
        "connected_graphs": len(graphs),
        "partitions_checked": partitions_checked,
        "first_bound_violations": first_violations,
        "worst_first_bound_excess": worst_first_excess,
        "min_first_bound_slack": min_first_slack,
        "second_bound_violations": second_violations,
        "worst_second_bound_excess": worst_second_excess,
    }


def assortativity_from_definition(G: nx.Graph) -> tuple[float, float, float, float]:
    m = G.number_of_edges()
    deg = dict(G.degree())
    mu = sum(d * d for d in deg.values()) / (2.0 * m)
    sigma2 = sum(d ** 3 for d in deg.values()) / (2.0 * m) - mu * mu
    prod_mean = sum(deg[u] * deg[v] for u, v in G.edges()) / m
    r = (prod_mean - mu * mu) / sigma2 if sigma2 > 0 else float("nan")
    return r, mu, sigma2, prod_mean


def check_assortativity_increment() -> dict[str, float | int]:
    tested = 0
    violations = 0
    max_abs_error = 0.0
    max_abs_error_vs_networkx = 0.0
    graphs = [G.copy() for G in nx.graph_atlas_g() if 4 <= G.number_of_nodes() <= 7 and G.number_of_edges() > 0]
    for G in graphs:
        G = nx.convert_node_labels_to_integers(G)
        r0, _, sigma2, _ = assortativity_from_definition(G)
        if not math.isfinite(r0) or sigma2 <= TOL:
            continue
        m = G.number_of_edges()
        deg = dict(G.degree())
        edges = list(G.edges())
        for (a, b), (c, d) in itertools.combinations(edges, 2):
            if len({a, b, c, d}) < 4:
                continue
            if G.has_edge(a, d) or G.has_edge(c, b):
                continue
            H = G.copy()
            H.remove_edges_from([(a, b), (c, d)])
            H.add_edges_from([(a, d), (c, b)])
            r1, _, sigma2_h, _ = assortativity_from_definition(H)
            if abs(sigma2_h - sigma2) > TOL:
                raise AssertionError("degree-preserving swap changed endpoint variance")
            predicted = (deg[a] - deg[c]) * (deg[d] - deg[b]) / (m * sigma2)
            err = abs((r1 - r0) - predicted)
            max_abs_error = max(max_abs_error, err)
            r1_nx = nx.degree_assortativity_coefficient(H)
            if math.isfinite(r1_nx):
                max_abs_error_vs_networkx = max(max_abs_error_vs_networkx, abs(r1 - r1_nx))
            tested += 1
            if err > 1e-9:
                violations += 1
    return {"valid_swaps_tested": tested, "violations": violations, "max_abs_error": max_abs_error,
            "max_abs_error_vs_networkx": max_abs_error_vs_networkx}


def near_regular_example(n: int = 100) -> dict[str, float | int | bool]:
    if n < 12 or n % 4 != 0:
        raise ValueError("n must be divisible by 4 and at least 12")
    G = nx.cycle_graph(n)
    high = [0, n // 4, n // 2, 3 * n // 4]
    G.add_edge(high[0], high[2])
    G.add_edge(high[1], high[3])

    a, b = 0, 1
    c, d = n // 4 + 1, n // 4
    removed = [(a, b), (c, d)]
    added = [(a, d), (c, b)]
    valid = (
        len({a, b, c, d}) == 4
        and all(G.has_edge(*e) for e in removed)
        and all(not G.has_edge(*e) for e in added)
    )
    H = G.copy()
    H.remove_edges_from(removed)
    H.add_edges_from(added)
    valid = valid and nx.is_connected(H)

    r0, _, sigma2, _ = assortativity_from_definition(G)
    r1, _, sigma2_h, _ = assortativity_from_definition(H)
    m = G.number_of_edges()
    deg = dict(G.degree())
    predicted = (deg[a] - deg[c]) * (deg[d] - deg[b]) / (m * sigma2)
    return {
        "n": n,
        "m": m,
        "degree_spread": max(deg.values()) - min(deg.values()),
        "swap_is_valid_and_connected": valid,
        "sigma2_numeric": sigma2,
        "delta_r_numeric": r1 - r0,
        "delta_r_predicted": predicted,
        "delta_limit": 1.0 / 6.0,
        "sigma2_preserved": abs(sigma2_h - sigma2) <= TOL,
    }


def _integrate_poly(coeffs: list[Fraction], lo: Fraction, hi: Fraction) -> Fraction:
    return sum((c * (hi ** (k + 1) - lo ** (k + 1)) / (k + 1) for k, c in enumerate(coeffs)), Fraction(0))


def uniform_example(K: int = 3) -> dict[str, str]:
    lo, hi = Fraction(-1), Fraction(1)
    half = Fraction(1, 2)
    e_s = _integrate_poly([Fraction(0), half], lo, hi)
    e_s2 = _integrate_poly([Fraction(0), Fraction(0), half], lo, hi)
    e_s3 = _integrate_poly([Fraction(0), Fraction(0), Fraction(0), half], lo, hi)
    cov = e_s3 - e_s * e_s2
    cdf_pow = [Fraction(1)]
    for _ in range(K - 1):
        nxt = [Fraction(0)] * (len(cdf_pow) + 1)
        for k, c in enumerate(cdf_pow):
            nxt[k] += c * half
            nxt[k + 1] += c * half
        cdf_pow = nxt
    density = [K * half * c for c in cdf_pow]
    e_max2 = _integrate_poly([Fraction(0), Fraction(0)] + density, lo, hi)
    return {
        "K": str(K),
        "cov(S,S^2)": str(cov),
        "E_random_delta": str(e_s2),
        "E_selected_delta": str(e_max2),
        "gain": str(e_max2 - e_s2),
    }


def main() -> None:
    ql = check_q_lambda()
    dr = check_assortativity_increment()
    nrs = [near_regular_example(n) for n in (100, 1000, 10000)]
    uc = uniform_example()

    print("[1] Exclusion bound on the NetworkX graph atlas, all partitions")
    print("    first bound:  lambda2 <= (1 - Q(P) - sum_c p_c^2) / (1 - sum_c p_c^2)")
    print("    second bound: lambda2 <= 2 (1 - Q(P))")
    for k, v in ql.items():
        print(f"{k}: {v}")

    print("\n[2] Assortativity increment identity")
    for k, v in dr.items():
        print(f"{k}: {v}")

    print("\n[3] Cycle with two chords: degree spread 1, Delta r -> 1/6")
    for nr in nrs:
        print(", ".join(f"{k}={v}" for k, v in nr.items()))

    print("\n[4] S ~ U(-1,1), Delta = S^2, argmax selection over K i.i.d. draws")
    for k, v in uc.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
