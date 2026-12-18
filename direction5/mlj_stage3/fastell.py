from __future__ import annotations

import contextlib
import inspect

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components, shortest_path

from mlj import protocol as P
import chdgn.metrics as CM

ORIG_ELL = CM.avg_path_length
ORIG_NX_APL = nx.average_shortest_path_length
CALLS = {'exact': 0, 'fallback': 0, 'nx_patched': 0}


def _csr(G):
    return nx.to_scipy_sparse_array(G, nodelist=list(G), weight=None, format='csr', dtype=np.float64)


def _connected_sum(A):
    """(is_connected, exact distance sum as float) for a CSR adjacency (BFS, unweighted)."""
    ncc, _ = connected_components(A, directed=False)
    if ncc != 1:
        return False, None
    D = shortest_path(A, method='D', directed=False, unweighted=True)
    return True, float(D.sum())


def avg_path_length_exact(G):
    """Bit-identical replacement of chdgn.metrics.avg_path_length (see module docstring)."""
    n = G.number_of_nodes()
    if n <= 1:
        return 0.0
    ok, total = _connected_sum(_csr(G))
    if not ok:
        CALLS['fallback'] += 1
        return ORIG_ELL(G)
    CALLS['exact'] += 1
    return float(total / float(n * (n - 1)))


def nx_apl_exact(G, weight=None, method=None, **kw):
    """networkx.average_shortest_path_length for the warm start; identical double or delegation."""
    if weight is not None or method not in (None, 'unweighted') or kw or G.is_directed() or G.is_multigraph():
        return ORIG_NX_APL(G, weight=weight, method=method, **kw)
    n = G.number_of_nodes()
    if n < 2:
        return ORIG_NX_APL(G)
    ok, total = _connected_sum(_csr(G))
    if not ok:
        return ORIG_NX_APL(G)                 # raises NetworkXError exactly as before
    CALLS['nx_patched'] += 1
    return float(total / float(n * (n - 1)))


@contextlib.contextmanager
def patched_nx_apl():
    orig = nx.average_shortest_path_length
    nx.average_shortest_path_length = nx_apl_exact
    try:
        yield
    finally:
        nx.average_shortest_path_length = orig


def nx_apl_is_original():
    return nx.average_shortest_path_length is ORIG_NX_APL


def accelerator_source():
    return [inspect.getsource(f) for f in (_csr, _connected_sum, avg_path_length_exact, nx_apl_exact)]
