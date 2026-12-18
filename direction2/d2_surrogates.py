import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "direction1"))
import torch
import d1_surrogates as S1

DEV = S1.DEV
EPS = 1e-8
to_soft_adj = S1.to_soft_adj
_sym = S1._sym
degrees = S1.degrees
clustering_soft = S1.clustering_soft
lambda2_soft = S1.lambda2_soft
assortativity_soft = S1.assortativity_soft


def modularity_spectral(A, scale=8.0):
    A = _sym(A); d = degrees(A); m = A.sum() / 2.0
    B = A - torch.outer(d, d) / (2.0 * m)
    B = 0.5 * (B + B.T)
    w, v = S1._safe_eigh(B, vectors=True)
    u = v[:, -1]
    s = torch.tanh(scale * u)
    return (s @ (B @ s)) / (4.0 * m)


def apl_softminplus(A, iters=8, tau=0.25, big=8.0):
    A = _sym(A); n = A.shape[0]
    C = A * 1.0 + (1.0 - A) * big
    C = C - torch.diag(torch.diag(C))
    D = C.clone()
    for _ in range(iters):
        M = D[:, :, None] + C[None, :, :]
        D = -tau * torch.logsumexp(-M / tau, dim=1)
        D = 0.5 * (D + D.T)
        D = D - torch.diag(torch.diag(D))
    return D.sum() / (n * (n - 1))


SURROGATES = {
    "clustering": clustering_soft,
    "avg_path_length": apl_softminplus,
    "modularity": modularity_spectral,
    "spectral_gap": lambda2_soft,
    "assortativity": assortativity_soft,
}
