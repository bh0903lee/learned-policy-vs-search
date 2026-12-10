"""
direction1 shared generation logic: feasibility-guided refinement of a soft
adjacency toward a target descriptor vector, with an optional Cheeger projection,
followed by discretization. Used by exp-d1-2/3/5.

Design (honest, minimal, GPU-capable):
  * start from the deterministic warm-start graph G0 (our asset) as a soft adjacency;
  * gradient-descend a weighted surrogate residual toward the target;
  * optionally PROJECT onto the Cheeger-feasible region (if soft lambda_2 exceeds
    1 - 2*soft_Q, add a penalty pulling it back);
  * discretize (density-preserving top-|E|), keep the largest connected component.
Stochasticity (a random start perturbation + seed) yields DIVERSE graphs at one
target (exp-d1-3/5).

The surrogate reliability differs by descriptor (see exp-d1-1); weights let us lean
on the reliable ones (clustering, spectral_gap) while still nudging the others.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "poc"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np
import networkx as nx
import torch
import exp30_ablation as base
import d1_surrogates as S

KEYS = base.KEYS
TOL = base.TOL
# default per-descriptor guidance weights (lean on reliable surrogates)
DEFAULT_W = {"clustering": 1.0, "avg_path_length": 0.0, "modularity": 0.3,
             "spectral_gap": 1.0, "assortativity": 0.1}  # APL=0: unreliable+fragile surrogate,
# left to the deterministic warm start (hybrid); lean on reliable C/lambda2 (exp-d1-1)


def warm_start_graph(target, seed):
    import random
    random.seed(seed); np.random.seed(seed)
    spec = base.make_spec(target)
    return base.CHDGN(spec, n_passes=5, verbose=False, stage_configs=base.STAGE_CFG).generate()


def _largest_cc(G):
    if G.number_of_nodes() and nx.is_connected(G):
        return G
    comps = list(nx.connected_components(G))
    if not comps:
        return G
    return nx.convert_node_labels_to_integers(G.subgraph(max(comps, key=len)).copy())


def discretize(A, m):
    """Free density-preserving top-m discretization (can disconnect)."""
    n = A.shape[0]
    A = 0.5 * (A + A.T); A = A.clamp(0, 1)
    iu = torch.triu_indices(n, n, 1, device=A.device)
    vals = A[iu[0], iu[1]]
    idx = torch.topk(vals, min(m, vals.numel())).indices
    Ab = torch.zeros_like(A)
    Ab[iu[0][idx], iu[1][idx]] = 1.0
    return Ab + Ab.T


def perturbative_discretize(G0, A, frac=0.05):
    """Keep G0's backbone; swap the lowest-scored existing edges for the
    highest-scored non-edges (bounded change), which preserves connectivity far
    better than free top-|E| discretization. `A` is the optimized soft adjacency."""
    n = G0.number_of_nodes()
    A = 0.5 * (A + A.T)
    Adj = nx.to_numpy_array(G0, nodelist=range(n))
    Anp = A.detach().cpu().numpy()
    E = [(u, v) for u, v in G0.edges()]
    k = max(1, int(frac * len(E)))
    # remove k existing edges with lowest soft score
    E_scored = sorted(E, key=lambda uv: Anp[uv[0], uv[1]])
    remove = E_scored[:k]
    # candidate non-edges with highest soft score
    iu = np.triu_indices(n, 1)
    mask = (Adj[iu] == 0)
    cand = list(zip(iu[0][mask], iu[1][mask]))
    cand.sort(key=lambda uv: -Anp[uv[0], uv[1]])
    add = cand[:k]
    Gd = G0.copy()
    Gd.remove_edges_from(remove)
    Gd.add_edges_from(add)
    return Gd


def guided_generate(target, seed, steps=150, lr=0.05, weights=None,
                    cheeger_proj=False, noise=0.0, G0=None):
    """Return (discretized graph, exact residual dict, connected bool)."""
    w = weights or DEFAULT_W
    if G0 is None:
        G0 = _largest_cc(warm_start_graph(target, seed))
    n = G0.number_of_nodes(); m = G0.number_of_edges()
    A = S.to_soft_adj(G0, n)
    if noise > 0:
        g = torch.zeros_like(A).uniform_(-noise, noise, generator=None)
        A = (A + 0.5 * (g + g.T)).clamp(0, 1); A.fill_diagonal_(0.0)
    A = A.clone().requires_grad_(True)
    opt = torch.optim.Adam([A], lr=lr)
    tgt = {k: float(target[k]) for k in KEYS}
    for _ in range(steps):
        opt.zero_grad()
        loss = 0.0
        soft = {}
        for k in KEYS:
            if w[k] <= 0 and not (cheeger_proj and k in ("spectral_gap", "modularity")):
                continue
            sk = S.SURROGATES[k](A); soft[k] = sk
            loss = loss + w[k] * ((sk - tgt[k]) / TOL[k]) ** 2
        if cheeger_proj:
            # feasible: lambda_2 <= 1 - 2 Q(S); penalize violation
            viol = torch.relu(soft["spectral_gap"] - (1.0 - 2.0 * soft["modularity"]))
            loss = loss + 10.0 * viol ** 2
        loss.backward()
        opt.step()
        with torch.no_grad():
            A.data = (0.5 * (A.data + A.data.T)).clamp(0, 1).fill_diagonal_(0.0)
    with torch.no_grad():
        Gd = _largest_cc(perturbative_discretize(G0, A.detach()))
    mx = base.compute_metrics(Gd, KEYS)
    res = {k: (mx[k] - tgt[k]) / TOL[k] for k in KEYS}
    return Gd, res, bool(nx.is_connected(Gd) and Gd.number_of_nodes() == n)


def guided_swap_generate(target, seed, steps=60, weights=None, cheeger_proj=False,
                         keep_connected=True, G0=None):
    """Gradient-guided DEGREE-PRESERVING swap search (leverages our swap asset +
    the reliable differentiable surrogates). Each step: compute the soft residual
    loss and its gradient g=dloss/dA once; score candidate swaps by the linear
    estimate delta_loss ~ g[a,d]+g[c,b]-g[a,b]-g[c,d]; apply the best (optionally
    only if it keeps the graph connected). Preserves degree and connectivity far
    better than free-form soft-adjacency optimization."""
    import random
    w = weights or DEFAULT_W
    if G0 is None:
        G0 = _largest_cc(warm_start_graph(target, seed))
    G = G0.copy(); n = G.number_of_nodes()
    tgt = {k: float(target[k]) for k in KEYS}
    abl = base.Ablation("d1", k_pe=6, frac_bridge=0.5)
    random.seed(seed)
    for _ in range(steps):
        A = S.to_soft_adj(G, n).clone().requires_grad_(True)
        loss = 0.0
        for k in KEYS:
            if w[k] <= 0 and not (cheeger_proj and k in ("spectral_gap", "modularity")):
                continue
            sk = S.SURROGATES[k](A)
            loss = loss + w[k] * ((sk - tgt[k]) / TOL[k]) ** 2
        if cheeger_proj:
            sl = S.SURROGATES["spectral_gap"](A); sq = S.SURROGATES["modularity"](A)
            loss = loss + 10.0 * torch.relu(sl - (1.0 - 2.0 * sq)) ** 2
        g, = torch.autograd.grad(loss, A)
        cands, _ = base.candidates_for(G, n, abl)
        if not cands:
            break
        gnp = g.detach()
        best, best_d = None, 1e18
        for (a, b, c, d) in cands:
            dl = float(gnp[a, d] + gnp[c, b] - gnp[a, b] - gnp[c, d])  # remove ab,cd; add ad,cb
            if dl < best_d:
                best_d, best = dl, (a, b, c, d)
        if best is None or best_d >= 0:
            break                                     # no improving swap
        a, b, c, d = best
        G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
        if keep_connected and not nx.is_connected(G):
            G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
    mx = base.compute_metrics(G, KEYS)
    res = {k: (mx[k] - tgt[k]) / TOL[k] for k in KEYS}
    return G, res, bool(nx.is_connected(G))


def satisfied(res, gated_connected=True, connected=True):
    ok = all(abs(res[k]) <= 1.0 for k in KEYS)
    return ok and (connected if gated_connected else True)


def graph_distance(G1, G2):
    """Cheap structural distance = L1 over the 5 normalized descriptors."""
    m1 = base.compute_metrics(G1, KEYS); m2 = base.compute_metrics(G2, KEYS)
    return float(np.mean([abs(m1[k] - m2[k]) / TOL[k] for k in KEYS]))
