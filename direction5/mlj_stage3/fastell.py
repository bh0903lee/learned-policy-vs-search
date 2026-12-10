"""Exact average shortest-path length (ℓ) by CSR breadth-first search — the A7 accelerator (plan §4.6).

WHAT. ``avg_path_length_exact(G)`` returns exactly the value of ``chdgn.metrics.avg_path_length(G)``:
  * n <= 1                       -> 0.0 (chdgn: n <= 1 -> 0.0)
  * G connected, n >= 2          -> sum of all ordered-pair BFS distances / (n (n - 1)), computed with
                                    scipy.sparse.csgraph.shortest_path(unweighted=True) on the CSR adjacency;
  * G not connected              -> FALLBACK: the unmodified chdgn function (LCC subgraph + networkx).
WHY BIT-IDENTICAL. networkx 3.x ``average_shortest_path_length`` (unweighted) sums the integer BFS distances as Python
integers and returns ``s / (n*(n-1))`` — the correctly rounded quotient of two integers. On the CSR side every
distance is an integer-valued float64 and every partial sum is an integer below ~24 * 2000 * 1999 ~ 1e8 << 2**53, so
the float64 sum is EXACT in any summation order; ``float(total) / float(n*(n-1))`` divides two exactly representable
floats, which IEEE-754 rounds correctly — the same double as the integer quotient. The return value is a Python float
(``type(...) is float``), never a numpy scalar (JSON / hash serialisation stability).
For a connected graph the LCC is the whole graph, so chdgn's subgraph step changes nothing (the sum does not depend
on the node order). The fallback keeps every disconnected-graph edge case (LCC of size <= 1, etc.) exactly chdgn's.

WARM-START PATCH. The chdgn warm start (stage 3, ``_compute_apl``) calls ``nx.average_shortest_path_length`` directly,
not through METRIC_FUNCTIONS. ``patched_nx_apl()`` (context manager, A7 bank builds only) replaces the networkx module
attribute by ``nx_apl_exact``, which returns the identical double for undirected, connected, unweighted calls with
n >= 2 and delegates EVERY other call (weights, methods, directed, n < 2, disconnected -> raises as before) to the
original. Because the returned values are bit-identical, the warm start takes the same control-flow branches from the
same RNG state; the distribution of G0 is unchanged (G0 hashes cannot be compared directly: stage 5 eigsh draws OS
entropy, see mlj.protocol BANK_RNG_DESCRIPTION).

PROVENANCE. ``P.oracle_id()`` hashes the source of ``CM.avg_path_length`` and therefore does NOT see this replacement;
mlj_stage3.common.S3 oracle id = "dense-csrell:" + sha256(P.oracle_id(), source of this module's functions).
``CALLS`` counts accelerated evaluations (tests prove the A6 path never calls it).
"""
from __future__ import annotations

import contextlib
import inspect

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components, shortest_path

from mlj import protocol as P  # noqa: F401  (sets sys.path for chdgn; nothing else used)
import chdgn.metrics as CM  # noqa: E402

ORIG_ELL = CM.avg_path_length                 # the chdgn function object (METRIC_FUNCTIONS entry at import time)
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
    """Within the block networkx.average_shortest_path_length is nx_apl_exact; restored on exit (also on error)."""
    orig = nx.average_shortest_path_length
    nx.average_shortest_path_length = nx_apl_exact
    try:
        yield
    finally:
        nx.average_shortest_path_length = orig


def nx_apl_is_original():
    return nx.average_shortest_path_length is ORIG_NX_APL


def accelerator_source():
    """Source text that defines the accelerator (part of the S3 oracle id)."""
    return [inspect.getsource(f) for f in (_csr, _connected_sum, avg_path_length_exact, nx_apl_exact)]
