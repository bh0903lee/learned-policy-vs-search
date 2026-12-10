"""Start-graph constructions of `fam` (plan §2.5) and the seeded warm-start context used by every new bank.

PROVENANCE (copied, not imported; see PROVENANCE.json):
  source  (an earlier, unpublished code base of the authors) pc_ops.py
  commit  95cb913a570b49947a2e0b61e394456f00a22d23
  sha256  f0135b909211ec22d6ecf910aad7fdfd7e179e64c37d94c1b077282c12c5e53c
  lines   175-180 (_valid, swap case), 196-204 (_sample_swap: both orientations with probability 1/2),
          532-550 (noise_swaps: connected uniform double-edge swaps, prefix property)
CHANGES: the swap is applied with Paper A's ``base.apply_swap``; the stream is ``random.Random`` keyed by the entry's
derived warm seed and salt 957; snapshots at the requested prefix lengths are taken in one pass.

Constructions (all return a graph on the source's node set 0..n_src-1 except `wsp`):
  own   ``spec = base.make_spec({**target, 'degree_seq': D}, n_nodes=n_src, avg_degree=2m/n_src)`` with D the source's
        per-node degree sequence; global RNG seeded with the derived warm seed; ``Stage1DegreeSequence(spec).run()``
        (Havel-Hakimi + 10 m ``nx.double_edge_swap``; connectivity not preserved); then Stage 2-6 sweeps
        (``base.STAGE_CLASSES`` run directly with STAGE_CAPS) until the graph is connected, at most MAX_SWEEPS;
        if still disconnected, the degree-preserving connectivity repair. ``g0_source`` in {forward_sweep, repaired}.
        Module globals (base.DEGREE_SEQ, N_NODES, AVG_DEG, STAGE_CFG) are never changed (checked).
  deg   10 m accepted connected uniform double-edge swaps from the source.
  nK    K accepted swaps of the SAME stream (prefix property: n15 < n60 < n240 < deg).
  wsp   the existing warm-start pipeline (``P._RecordingEnv(base.make_spec(target))._start(warm)``, default
        base.STAGE_CFG, N = 200, <k> = 6), WS stratum only.

SEEDED STAGES. The chdgn stages 2-6 construct ``random.Random()`` without a seed and Stage 5 calls eigsh without a
start vector, so the legacy warm start is not a function of its seed. ``seeded_stages(seed)`` replaces, for the
duration of a build only, the ``random`` name inside the five stage modules by a proxy whose ``Random()`` returns
generators seeded from SeedSequence(seed, salt) (every other attribute is the real module), and Stage 5's ``eigsh``
by a wrapper that supplies a seeded start vector. The frozen source is not modified; the law of the construction is
unchanged (same algorithm, seeded instead of OS-entropy streams); builds become reproducible from the seeds.
"""
from __future__ import annotations

import contextlib
import random

import networkx as nx
import numpy as np

from chdgn.stages import stage2_clustering, stage3_path, stage4_community, stage5_spectral, stage6_assortativity
from chdgn.stages.stage1_degree import Stage1DegreeSequence
from mlj import protocol as P
from mlj_stage3 import fastell as F

base = P.base
# == exp_d5_48_warmstart.STAGE_CAPS (unit-tested equal); the default base.STAGE_CFG has no cap for stages 3/4/6.
STAGE_CAPS = {'stage2': {'max_iterations': 2000}, 'stage3': {'max_iterations': 1500},
              'stage4': {'max_iterations': 600}, 'stage5': {'max_iterations': 500},
              'stage6': {'max_iterations': 1500}}
STAGE_KEYS = ('stage2', 'stage3', 'stage4', 'stage5', 'stage6')
MAX_SWEEPS = 5
SALT_NOISE = 957
SALT_REPAIR = 958
SALT_STAGE = 959
DEG_SWAPS_PER_EDGE = 10
NOISED = {'n15': 15, 'n60': 60, 'n240': 240}
STARTS = ('own', 'deg', 'n60', 'n15', 'n240', 'wsp')
TRAIN_STARTS = ('own', 'deg', 'n60')
_STAGE_MODULES = (stage2_clustering, stage3_path, stage4_community, stage5_spectral, stage6_assortativity)


def globals_snapshot():
    return {'DEGREE_SEQ': base.DEGREE_SEQ, 'N_NODES': base.N_NODES, 'AVG_DEG': base.AVG_DEG,
            'STAGE_CFG': {k: dict(v) for k, v in base.STAGE_CFG.items()}}


class _RandomProxy:
    """Stands in for the ``random`` module inside a stage module: unseeded ``Random()`` becomes seeded."""

    def __init__(self, real, seeds):
        self._real = real; self._seeds = seeds; self.n_seeded = 0

    def Random(self, *a, **k):
        if a or k:
            return self._real.Random(*a, **k)
        self.n_seeded += 1
        return self._real.Random(next(self._seeds))

    def __getattr__(self, name):
        return getattr(self._real, name)


def _seed_stream(seed, salt):
    g = np.random.default_rng(np.random.SeedSequence([int(seed), int(salt)]))
    while True:
        yield int(g.integers(1 << 62))


@contextlib.contextmanager
def seeded_stages(seed):
    """See the module docstring. Restores every replaced attribute on exit, also on an exception."""
    proxy = _RandomProxy(random, _seed_stream(seed, SALT_STAGE))
    vgen = np.random.default_rng(np.random.SeedSequence([int(seed), SALT_STAGE, 1]))
    orig_eigsh = stage5_spectral.eigsh

    def eigsh_seeded(A, *args, **kw):
        if kw.get('v0') is None:
            kw['v0'] = vgen.uniform(-1.0, 1.0, A.shape[0])
        return orig_eigsh(A, *args, **kw)

    saved = [(m, m.random) for m in _STAGE_MODULES]
    for m in _STAGE_MODULES:
        m.random = proxy
    stage5_spectral.eigsh = eigsh_seeded
    try:
        yield proxy
    finally:
        for m, r in saved:
            m.random = r
        stage5_spectral.eigsh = orig_eigsh


@contextlib.contextmanager
def build_context(seed):
    """seeded stages + (under the csrell oracle) the bit-identical CSR average-path-length for the stages' direct
    networkx calls, as the Stage 3 bank builder."""
    import mlj_stage3.common as C3
    apl = F.patched_nx_apl() if C3.current_mode() == 'dense-csrell' else contextlib.nullcontext()
    with seeded_stages(seed) as proxy, apl:
        yield proxy


def rng_states():
    return P.py_state_to_json(random.getstate()), P.np_state_to_json(np.random.get_state())


def _simple(G):
    return nx.number_of_selfloops(G) == 0 and not G.is_multigraph()


# ───────────────────────────── connectivity repair ─────────────────────────────
def repair_connectivity(G, seed):
    """IN PLACE: merge components with degree-preserving swaps until G is connected. One swap takes a NON-BRIDGE edge
    (a,b) of one component and any edge (c,d) of another and replaces them by (a,d),(c,b): the first component stays
    connected without (a,b), and both parts of the second are attached to it, so every swap removes one component.
    Returns the applied swaps. Raises when no component has a cycle edge or a component has no edge."""
    rng = random.Random(P._ss_int(seed, SALT_REPAIR)); done = []
    while not nx.is_connected(G):
        comps = sorted(nx.connected_components(G), key=lambda c: (-len(c), min(c)))
        host = cyc = None
        for i, comp in enumerate(comps):
            H = G.subgraph(comp)
            br = {frozenset(e) for e in nx.bridges(H)}
            ce = sorted(tuple(sorted(e)) for e in H.edges() if frozenset(e) not in br)
            if ce:
                host, cyc = i, ce; break
        if host is None:
            raise RuntimeError('connectivity repair impossible: no component has a cycle edge')
        other = comps[1] if host == 0 else comps[0]
        oe = sorted(tuple(sorted(e)) for e in G.subgraph(other).edges())
        if not oe:
            raise RuntimeError('connectivity repair impossible: a component has no edge (degree-0 node)')
        a, b = rng.choice(cyc); c, d = rng.choice(oe)
        if rng.random() < 0.5:
            c, d = d, c
        base.apply_swap(G, (a, b, c, d)); done.append((a, b, c, d))
    return done


# ───────────────────────────── own ─────────────────────────────
def own_start(target, degree_seq, warm_seed, max_sweeps=MAX_SWEEPS):
    """(G0, info). degree_seq: the source's per-node degree sequence (node i of G0 has degree degree_seq[i])."""
    D = [int(x) for x in degree_seq]; n = len(D); m = sum(D) // 2
    spec = base.make_spec({**{k: float(target[k]) for k in P.KEYS}, 'degree_seq': D}, n_nodes=n,
                          avg_degree=2.0 * m / n)
    before = globals_snapshot()
    with build_context(warm_seed) as proxy:
        random.seed(warm_seed); np.random.seed(warm_seed)
        G = Stage1DegreeSequence(spec, verbose=False).run()
        s1_conn = bool(nx.is_connected(G)); sweeps = 0
        while True:
            for key, cls in zip(STAGE_KEYS, base.STAGE_CLASSES):
                G = cls(spec, **STAGE_CAPS[key], verbose=False).run(G)
            sweeps += 1
            if nx.is_connected(G) or sweeps >= max_sweeps:
                break
        n_seeded = proxy.n_seeded
    if globals_snapshot() != before:
        raise RuntimeError('own start changed a module global of exp30_ablation')
    py, npst = rng_states()
    rep = []
    if not nx.is_connected(G):
        rep = repair_connectivity(G, warm_seed)
    check_degree_preserved(G, D, 'own')
    return G, {'g0_source': 'repaired' if rep else 'forward_sweep', 'n_sweeps': sweeps, 'n_repair': len(rep),
               'stage1_connected': s1_conn, 'n_seeded_streams': n_seeded, 'py_rng': py, 'np_rng': npst}


def check_degree_preserved(G, D, what):
    n = len(D)
    if sorted(G.nodes()) != list(range(n)) or [G.degree(i) for i in range(n)] != list(D) or not _simple(G):
        raise RuntimeError(f'{what} start: node set / per-node degree sequence differs from the source, or not simple')
    if not nx.is_connected(G):
        raise RuntimeError(f'{what} start is not connected')


# ───────────────────────────── noised / degree-only ─────────────────────────────
def _valid_swap(G, a, b, c, d):
    return (len({a, b, c, d}) == 4 and G.has_edge(a, b) and G.has_edge(c, d)
            and not G.has_edge(a, d) and not G.has_edge(c, b))


def noise_swaps(G, k, rng, tries_per=200, snapshots=None):
    """IN PLACE: k accepted connected uniform double-edge swaps (both orientations with probability 1/2; a swap that
    disconnects the graph is reverted and redrawn). The draw sequence does not depend on k (prefix property).
    snapshots: {count: None} is filled with a copy of G after exactly `count` accepted swaps. Returns the applied
    swaps (fewer than k only if no connected swap is found within tries_per draws)."""
    done = []
    if snapshots is not None and 0 in snapshots:
        snapshots[0] = G.copy()
    for _ in range(int(k)):
        ok = False
        for _t in range(tries_per):
            edges = list(G.edges())
            (a, b), (c, d) = rng.choice(edges), rng.choice(edges)
            if rng.random() < 0.5:
                c, d = d, c
            if not _valid_swap(G, a, b, c, d):
                continue
            base.apply_swap(G, (a, b, c, d))
            if nx.is_connected(G):
                done.append((a, b, c, d)); ok = True
                break
            base.apply_swap(G, P._revert((a, b, c, d)))
        if not ok:
            break
        if snapshots is not None and len(done) in snapshots:
            snapshots[len(done)] = G.copy()
    return done


def noise_rng(warm_seed):
    return random.Random(P._ss_int(warm_seed, SALT_NOISE))


def noised_start(source, warm_seed, k):
    """(G0, info) after k accepted swaps of the entry's noise stream. k = 10 m gives the `deg` construction."""
    if source.is_multigraph() or nx.number_of_selfloops(source) or sorted(source.nodes()) != list(range(source.number_of_nodes())):
        raise ValueError('noised start: the source must be a simple graph on nodes 0..n-1 (self-loops / relabelling)')
    G = source.copy()
    ops = noise_swaps(G, k, noise_rng(warm_seed))
    random.seed(warm_seed); np.random.seed(warm_seed)
    py, npst = rng_states()
    check_degree_preserved(G, [source.degree(i) for i in range(source.number_of_nodes())], 'noised')
    se = {frozenset(e) for e in source.edges()}
    return G, {'g0_source': 'noised', 'n_swaps_requested': int(k), 'n_swaps_applied': len(ops),
               'edge_overlap': sum(frozenset(e) in se for e in G.edges()) / max(source.number_of_edges(), 1),
               'ops': [list(o) for o in ops] if k <= max(NOISED.values()) else None, 'py_rng': py, 'np_rng': npst}


def one_support_fraction(G0, ops):
    """Share of the reverse swaps (walking G0 back to the source along the recorded path) that the one-rewiring
    generator can propose: `one` proposes, for stored orientations (x,y) and (z,w) of the two removed edges, only the
    rewiring (x,w),(z,y). Orientation is the ``G.edges()`` orientation of the walked graph object."""
    if not ops:
        return float('nan')
    G = G0.copy(); ok = 0
    for a, b, c, d in reversed([tuple(o) for o in ops]):
        orient = {frozenset(e): e for e in G.edges()}
        x, y = orient[frozenset((a, d))]; z, w = orient[frozenset((c, b))]
        ok += int({frozenset((x, w)), frozenset((z, y))} == {frozenset((a, b)), frozenset((c, d))})
        base.apply_swap(G, (a, d, c, b))
    return ok / len(ops)


def k_for(start, m):
    if start == 'deg':
        return DEG_SWAPS_PER_EDGE * int(m)
    return NOISED[start]


# ───────────────────────────── wsp / legacy pipeline ─────────────────────────────
def wsp_start(target, warm_seed):
    """The existing warm-start pipeline with default settings (N = 200, <k> = 6), captured as in P.build_entry."""
    before = globals_snapshot()
    with build_context(warm_seed):
        env = P._RecordingEnv(base.make_spec({k: float(target[k]) for k in P.KEYS}), forward_sweep=True)
        env._start(warm_seed)
    if globals_snapshot() != before:
        raise RuntimeError('wsp start changed a module global of exp30_ablation')
    cap = env.captured[warm_seed]
    G = P.graph_from_record(cap['graph'])
    return G, {'g0_source': 'ws_pipeline', 'py_rng': cap['py_rng'], 'np_rng': cap['np_rng'],
               'graph_rec': cap['graph']}


def build_start(start, target, source, warm_seed):
    """Dispatch -> (G0, info). `source` is the slot's source graph (nodes 0..n_src-1)."""
    if start == 'own':
        return own_start(target, [source.degree(i) for i in range(source.number_of_nodes())], warm_seed)
    if start == 'wsp':
        return wsp_start(target, warm_seed)
    if start in NOISED or start == 'deg':
        G, info = noised_start(source, warm_seed, k_for(start, source.number_of_edges()))
        if start == 'n60':
            info['one_support_frac'] = one_support_fraction(G, info['ops'])
        return G, info
    raise ValueError(f'unknown start construction {start!r}')
