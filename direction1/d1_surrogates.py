"""
direction1 shared module: DIFFERENTIABLE descriptor surrogates on a soft adjacency
matrix, for feasibility-guided graph generation (Direction 1).

Given a soft, symmetric adjacency A in [0,1]^{NxN} (zero diagonal), each function
returns a scalar torch tensor that is differentiable in A, so we can guide a graph
toward a target descriptor vector by gradient and project onto the Cheeger-feasible
region. Runs on GPU when available (D1_DEVICE / CUDA), but is not over-specialized:
plain torch ops, CPU-compatible.

Surrogates (correlate with the exact metrics in src/chdgn/metrics.py):
  lambda2_soft   : 2nd eigenvalue of the normalized Laplacian (torch.linalg.eigvalsh)
  clustering_soft: global clustering ~ 3*triangles/triads via A^3
  apl_soft       : average path length surrogate via average effective resistance
  modularity_soft: Newman modularity of the soft Fiedler bipartition (matches the
                   balanced-bisection Q(S) used by the Cheeger bound)
  assortativity_soft : degree assortativity (Pearson corr of endpoint degrees)

Validation (exp_d1_1) checks each surrogate's correlation with the exact metric and
that a gradient step moves the discretized graph's true metric in the intended
direction.
"""
import os
import numpy as np
import torch

_env = os.environ.get("D1_DEVICE", "").strip()
if _env:
    DEV = torch.device(_env)
elif torch.cuda.is_available():
    DEV = torch.device("cuda")
else:
    DEV = torch.device("cpu")
EPS = 1e-8


def to_soft_adj(G, n, device=None):
    """0/1 symmetric adjacency (zero diag) as a float tensor on device."""
    import networkx as nx
    A = nx.to_numpy_array(G, nodelist=range(n), dtype=np.float64)
    t = torch.tensor(A, dtype=torch.float64, device=device or DEV)
    t = 0.5 * (t + t.T)
    t.fill_diagonal_(0.0)
    return t


def _sym(A):
    A = 0.5 * (A + A.T)
    return A - torch.diag(torch.diag(A))


def degrees(A):
    return A.sum(dim=1)


def norm_laplacian(A):
    A = _sym(A)
    d = degrees(A).clamp_min(EPS)
    dinv = torch.rsqrt(d)
    n = A.shape[0]
    L = torch.eye(n, dtype=A.dtype, device=A.device) - dinv[:, None] * A * dinv[None, :]
    return 0.5 * (L + L.T)


def _safe_eigh(L, vectors=True):
    """Symmetric eig with diagonal jitter retry (robust to ill-conditioned/degenerate
    matrices that can arise during aggressive optimization)."""
    n = L.shape[0]
    I = torch.eye(n, dtype=L.dtype, device=L.device)
    for jit in (0.0, 1e-6, 1e-5, 1e-4, 1e-3):
        try:
            M = L + jit * I
            return torch.linalg.eigh(M) if vectors else (torch.linalg.eigvalsh(M), None)
        except Exception:
            continue
    # last resort: symmetric eigendecomp on CPU double
    M = (L + 1e-3 * I).double().cpu()
    w, v = torch.linalg.eigh(M)
    return (w.to(L.dtype).to(L.device), v.to(L.dtype).to(L.device)) if vectors \
        else (w.to(L.dtype).to(L.device), None)


def lambda2_soft(A):
    """Second-smallest eigenvalue of the normalized Laplacian (differentiable)."""
    L = norm_laplacian(A)
    w, _ = _safe_eigh(L, vectors=False)   # ascending, real (symmetric)
    return w[1].clamp_min(0.0)


def fiedler_soft(A):
    L = norm_laplacian(A)
    w, v = _safe_eigh(L, vectors=True)
    return v[:, 1]                        # Fiedler vector


def clustering_soft(A):
    """Global clustering coefficient surrogate = 3*triangles / (number of paths of
    length 2). triangles ~ tr(A^3)/6, paths ~ sum_i deg_i*(deg_i-1)/2."""
    A = _sym(A)
    A3 = torch.matrix_power(A, 3)
    tri = torch.diagonal(A3).sum() / 6.0
    d = degrees(A)
    paths = (d * (d - 1.0)).sum() / 2.0
    return (3.0 * tri) / (paths + EPS)


def apl_soft(A):
    """Average path length surrogate via mean effective resistance. For a connected
    graph the effective resistance R_ij correlates monotonically with distance;
    average R over pairs is a smooth, differentiable proxy for APL."""
    A = _sym(A)
    n = A.shape[0]
    d = degrees(A)
    L = torch.diag(d) - A                                  # combinatorial Laplacian
    # regularized inverse: +J (rank-one) removes the constant null space, +eps*I
    # keeps it invertible even if the soft graph (dis)connects during optimization.
    J = torch.full((n, n), 1.0 / n, dtype=A.dtype, device=A.device)
    I = torch.eye(n, dtype=A.dtype, device=A.device)
    # ridge large enough to stay invertible even if the soft graph degenerates
    # (isolated/near-isolated nodes) during optimization; APL is a low-weight surrogate.
    M = L + J + 1e-2 * I
    Lp = torch.linalg.solve(M, I) - J
    diagLp = torch.diagonal(Lp)
    R = diagLp[:, None] + diagLp[None, :] - 2.0 * Lp       # effective-resistance matrix
    off = R - torch.diag(torch.diag(R))
    return off.sum() / (n * (n - 1))


def modularity_soft(A, s=None):
    """Newman modularity of the (soft) Fiedler bipartition. s in {-1,+1}^n soft via
    tanh(scale * fiedler). Matches the balanced-bisection Q(S) in the Cheeger bound."""
    A = _sym(A)
    m = A.sum() / 2.0
    d = degrees(A)
    if s is None:
        s = torch.tanh(8.0 * fiedler_soft(A))              # soft +/-1 membership
    # Q = 1/(2m) * sum_ij (A_ij - d_i d_j/2m) * (s_i s_j + 1)/2   (same-community indicator)
    same = 0.5 * (s[:, None] * s[None, :] + 1.0)
    B = A - torch.outer(d, d) / (2.0 * m)
    return (B * same).sum() / (2.0 * m)


def assortativity_soft(A):
    """Degree assortativity: Pearson correlation of the degrees at the two ends of
    an edge, weighted by (soft) edge presence."""
    A = _sym(A)
    d = degrees(A)
    W = A / (A.sum() + EPS)                                # edge weight distribution
    mu = (W.sum(1) * d).sum()                              # mean end-degree
    di = d[:, None]; dj = d[None, :]
    cov = (W * (di - mu) * (dj - mu)).sum()
    var = (W * (di - mu) ** 2).sum()
    return cov / (var + EPS)


SURROGATES = {
    "clustering": clustering_soft,
    "avg_path_length": apl_soft,
    "modularity": modularity_soft,
    "spectral_gap": lambda2_soft,
    "assortativity": assortativity_soft,
}
