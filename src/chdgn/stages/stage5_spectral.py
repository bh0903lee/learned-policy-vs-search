"""
Stage 5: Spectral Gap (Fiedler Value) Refinement

Adjusts the algebraic connectivity λ₂ (second-smallest eigenvalue of the
normalized Laplacian) toward the target.

Algorithm: Fiedler-vector-guided edge swaps

The key insight:
  - The Fiedler vector φ partitions the graph into two sets by sign.
  - Adding edge (u,v) increases λ₂ by approximately 2(φ_u - φ_v)².
  - Removing edge (u,v) decreases λ₂ by approximately 2(φ_u - φ_v)².

To INCREASE λ₂ (better connectivity):
  - Find edge (u,a) where |φ_u - φ_a| is small (same side of partition).
  - Find non-edge (u,v) where |φ_u - φ_v| is large (opposite sides).
  - Swap: remove (u,a),(v,b) → add (u,v),(a,b)
  - This replaces a "same-side" edge with a "cross-side" edge → increases λ₂.

To DECREASE λ₂ (weaker connectivity):
  - Find edge (u,v) where |φ_u - φ_v| is large (cross-side).
  - Swap to move it to same-side.

Constraint Inheritance:
  - Degree sequence: preserved (degree-preserving swaps)
  - Clustering: approximately preserved (non-triangle edges preferred)
  - Modularity and path length: approximately preserved by random non-triangle
    swaps that don't significantly restructure communities.
"""

from __future__ import annotations

import logging
import random
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh

if TYPE_CHECKING:
    from ..constraint_dag import ConstraintSpec

logger = logging.getLogger(__name__)


def _compute_fiedler_vector(G: nx.Graph) -> np.ndarray | None:
    """Compute the Fiedler vector (eigenvector of λ₂ of normalized Laplacian)."""
    n = G.number_of_nodes()
    if n < 3:
        return None
    try:
        L = nx.normalized_laplacian_matrix(G).astype(float)
        k = min(3, n - 1)
        vals, vecs = eigsh(L, k=k, which="SM", tol=1e-3)
        idx = np.argsort(vals)
        # Second smallest eigenvalue → index 1
        fiedler = np.real(vecs[:, idx[1]])
        return fiedler
    except Exception:
        return None


def _fiedler_indexed(G: nx.Graph) -> dict[int, float] | None:
    """Map node index to Fiedler vector component."""
    nodes = list(G.nodes())
    fvec = _compute_fiedler_vector(G)
    if fvec is None:
        return None
    return {nodes[i]: float(fvec[i]) for i in range(len(nodes))}


def _in_triangle(G: nx.Graph, u: int, v: int) -> bool:
    return len(set(G.neighbors(u)) & set(G.neighbors(v))) > 0


def _try_increase_spectral_gap(
    G: nx.Graph,
    fiedler_map: dict[int, float],
    max_attempts: int = 200,
) -> bool:
    """
    Degree-preserving swap that increases spectral gap.
    Replaces same-partition edges with cross-partition edges.
    Only operates on non-triangle edges.
    """
    edges = list(G.edges())
    rng = random.Random()

    for _ in range(max_attempts):
        # Pick non-triangle edge (u, a) where u and a are on the same side
        u, a = rng.choice(edges)
        if _in_triangle(G, u, a):
            continue
        phi_u = fiedler_map.get(u, 0.0)
        phi_a = fiedler_map.get(a, 0.0)
        if abs(phi_u - phi_a) > 0.3:
            continue  # already cross-partition — skip

        # Find a node v not connected to u, on the opposite side
        candidates_v = [
            v for v in G.nodes()
            if v != u and v != a
            and not G.has_edge(u, v)
            and abs(fiedler_map.get(v, 0.0) - phi_u) > 0.2
        ]
        if not candidates_v:
            continue
        v = rng.choice(candidates_v)

        # Find non-triangle edge (v, b) where b ≠ u, no edge (a,b)
        nbrs_v = list(G.neighbors(v))
        candidates_b = [
            b for b in nbrs_v
            if b != u and b != a
            and not G.has_edge(a, b)
            and not _in_triangle(G, v, b)
        ]
        if not candidates_b:
            continue
        b = rng.choice(candidates_b)

        # Check new edges won't form triangles (preserves clustering)
        if len(set(G.neighbors(u)) & set(G.neighbors(v))) > 0:
            continue
        if len(set(G.neighbors(a)) & set(G.neighbors(b))) > 0:
            continue

        # Swap: (u,a),(v,b) → (u,v),(a,b)
        G.remove_edge(u, a)
        G.remove_edge(v, b)
        G.add_edge(u, v)
        G.add_edge(a, b)
        return True

    return False


def _try_decrease_spectral_gap(
    G: nx.Graph,
    fiedler_map: dict[int, float],
    max_attempts: int = 200,
) -> bool:
    """
    Degree-preserving swap that decreases spectral gap.
    Replaces cross-partition edges with same-partition edges.
    """
    edges = list(G.edges())
    rng = random.Random()

    for _ in range(max_attempts):
        u, v = rng.choice(edges)
        if _in_triangle(G, u, v):
            continue
        phi_u = fiedler_map.get(u, 0.0)
        phi_v = fiedler_map.get(v, 0.0)
        if abs(phi_u - phi_v) < 0.2:
            continue  # same partition — skip

        # Find same-partition edge (a, b) to swap with
        candidates_ab = []
        for _ in range(50):
            a, b = rng.choice(edges)
            if a == u or a == v or b == u or b == v:
                continue
            if _in_triangle(G, a, b):
                continue
            phi_a = fiedler_map.get(a, 0.0)
            phi_b = fiedler_map.get(b, 0.0)
            if abs(phi_a - phi_b) > 0.3:
                continue  # cross-partition, skip
            candidates_ab.append((a, b))
            break

        if not candidates_ab:
            continue
        a, b = candidates_ab[0]

        # Swap: (u,v),(a,b) → (u,a),(v,b) — both new edges same-partition
        if not G.has_edge(u, a) and not G.has_edge(v, b):
            if len(set(G.neighbors(u)) & set(G.neighbors(a))) > 0:
                continue
            if len(set(G.neighbors(v)) & set(G.neighbors(b))) > 0:
                continue
            G.remove_edge(u, v)
            G.remove_edge(a, b)
            G.add_edge(u, a)
            G.add_edge(v, b)
            return True

    return False


class Stage5SpectralGap:
    """
    Stage 5: Adjust spectral gap (Fiedler value) while preserving all
    previous constraints via non-triangle, Fiedler-guided edge swaps.

    Constraint Inheritance:
        - Degree sequence: preserved
        - Clustering: approximately preserved (non-triangle edges)
        - Path length and modularity: approximately preserved
    """

    def __init__(
        self,
        spec: "ConstraintSpec",
        max_iterations: int = 10_000,
        check_interval: int = 200,
        fiedler_recompute_interval: int = 500,
        verbose: bool = False,
    ) -> None:
        self.spec = spec
        self.max_iterations = max_iterations
        self.check_interval = check_interval
        self.fiedler_recompute_interval = fiedler_recompute_interval
        self.verbose = verbose

    def run(self, G: nx.Graph) -> nx.Graph:
        target = self.spec.spectral_gap
        if target is None:
            logger.info("Stage 5: no spectral gap target, skipping.")
            return G

        tol = self.spec.tolerances.get("spectral_gap", 0.05)
        current = self._compute_sg(G)
        logger.info(f"Stage 5: spectral gap target={target:.4f}, current={current:.4f}")

        fiedler_map = _fiedler_indexed(G) or {}
        n_success = 0

        for i in range(self.max_iterations):
            if i % self.fiedler_recompute_interval == 0:
                fiedler_map = _fiedler_indexed(G) or fiedler_map

            if i % self.check_interval == 0:
                current = self._compute_sg(G)
                if abs(current - target) <= tol:
                    logger.info(f"  Converged at iter {i}: spectral_gap={current:.4f}")
                    break

            if current < target:
                ok = _try_increase_spectral_gap(G, fiedler_map)
            else:
                ok = _try_decrease_spectral_gap(G, fiedler_map)

            if ok:
                n_success += 1

        final = self._compute_sg(G)
        logger.info(
            f"Stage 5 done: spectral_gap={final:.4f} "
            f"(target={target:.4f}, |Δ|={abs(final-target):.4f}, swaps={n_success})"
        )
        return G

    def _compute_sg(self, G: nx.Graph) -> float:
        n = G.number_of_nodes()
        if n < 3:
            return 0.0
        try:
            L = nx.normalized_laplacian_matrix(G).astype(float)
            vals = eigsh(L, k=min(3, n - 1), which="SM",
                         return_eigenvectors=False, tol=1e-3)
            vals = sorted(np.real(vals))
            return float(max(0.0, vals[1]))
        except Exception:
            return 0.0
