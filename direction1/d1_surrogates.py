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
    n = L.shape[0]
    I = torch.eye(n, dtype=L.dtype, device=L.device)
    for jit in (0.0, 1e-6, 1e-5, 1e-4, 1e-3):
        try:
            M = L + jit * I
            return torch.linalg.eigh(M) if vectors else (torch.linalg.eigvalsh(M), None)
        except Exception:
            continue
    M = (L + 1e-3 * I).double().cpu()
    w, v = torch.linalg.eigh(M)
    return (w.to(L.dtype).to(L.device), v.to(L.dtype).to(L.device)) if vectors \
        else (w.to(L.dtype).to(L.device), None)


def lambda2_soft(A):
    L = norm_laplacian(A)
    w, _ = _safe_eigh(L, vectors=False)
    return w[1].clamp_min(0.0)


def fiedler_soft(A):
    L = norm_laplacian(A)
    w, v = _safe_eigh(L, vectors=True)
    return v[:, 1]


def clustering_soft(A):
    A = _sym(A)
    A3 = torch.matrix_power(A, 3)
    tri = torch.diagonal(A3).sum() / 6.0
    d = degrees(A)
    paths = (d * (d - 1.0)).sum() / 2.0
    return (3.0 * tri) / (paths + EPS)


def apl_soft(A):
    A = _sym(A)
    n = A.shape[0]
    d = degrees(A)
    L = torch.diag(d) - A
    J = torch.full((n, n), 1.0 / n, dtype=A.dtype, device=A.device)
    I = torch.eye(n, dtype=A.dtype, device=A.device)
    M = L + J + 1e-2 * I
    Lp = torch.linalg.solve(M, I) - J
    diagLp = torch.diagonal(Lp)
    R = diagLp[:, None] + diagLp[None, :] - 2.0 * Lp
    off = R - torch.diag(torch.diag(R))
    return off.sum() / (n * (n - 1))


def modularity_soft(A, s=None):
    A = _sym(A)
    m = A.sum() / 2.0
    d = degrees(A)
    if s is None:
        s = torch.tanh(8.0 * fiedler_soft(A))
    same = 0.5 * (s[:, None] * s[None, :] + 1.0)
    B = A - torch.outer(d, d) / (2.0 * m)
    return (B * same).sum() / (2.0 * m)


def assortativity_soft(A):
    A = _sym(A)
    d = degrees(A)
    W = A / (A.sum() + EPS)
    mu = (W.sum(1) * d).sum()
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
