from __future__ import annotations

import contextlib
import random
import sys

from mlj import protocol as P

base = P.base
GENS = ('one', 'both')
FROZEN = {'sample_candidates': base.sample_candidates, 'sample_candidates_spectral': base.sample_candidates_spectral,
          '_spectral_instr': P._spectral_instr}
_STATE = {'gen': None}
STATS = {'calls': 0, 'bridge_calls': 0, 'proposed': 0, 'flipped': 0, 'invalid': 0, 'frozen_calls': 0}


def _flip():
    return _STATE['gen'] == 'both'


def _ok(G, a, b, c, d):
    return (len({a, b, c, d}) == 4 and G.has_edge(a, b) and G.has_edge(c, d)
            and not G.has_edge(a, d) and not G.has_edge(c, b))


def sample_candidates(G, k):
    both = _flip()
    STATS['calls'] += 1
    edges = list(G.edges()); cands = []; tries = 0
    while len(cands) < k and tries < k * 8:
        tries += 1
        (a, b), (c, d) = random.choice(edges), random.choice(edges)
        fl = False
        if both and random.random() < 0.5:
            c, d = d, c; fl = True
        if len({a, b, c, d}) < 4:
            continue
        if G.has_edge(a, d) or G.has_edge(c, b):
            continue
        cands.append((a, b, c, d))
        STATS['proposed'] += 1; STATS['flipped'] += int(fl); STATS['invalid'] += int(not _ok(G, a, b, c, d))
    return cands


def _bridge_part(G, k, fiedler, frac_bridge):
    both = _flip()
    pos = fiedler >= 0
    edges = list(G.edges())
    pos_edges = [(u, v) for u, v in edges if pos[u] and pos[v]]
    neg_edges = [(u, v) for u, v in edges if (not pos[u]) and (not pos[v])]
    cands, seen = [], set()
    n_bridge = int(k * frac_bridge); tries = 0
    while len(cands) < n_bridge and pos_edges and neg_edges and tries < k * 10:
        tries += 1
        a, b = random.choice(pos_edges); c, d = random.choice(neg_edges)
        fl = False
        if both and random.random() < 0.5:
            c, d = d, c; fl = True
        if len({a, b, c, d}) < 4 or G.has_edge(a, d) or G.has_edge(c, b):
            continue
        key = (a, b, c, d)
        if key in seen:
            continue
        seen.add(key); cands.append(key)
        STATS['proposed'] += 1; STATS['flipped'] += int(fl); STATS['invalid'] += int(not _ok(G, a, b, c, d))
    return cands


def sample_candidates_spectral(G, k, fiedler, frac_bridge):
    if frac_bridge <= 0 or fiedler is None or fiedler.size == 0:
        return sample_candidates(G, k)
    STATS['bridge_calls'] += 1
    cands = _bridge_part(G, k, fiedler, frac_bridge)
    cands += sample_candidates(G, k - len(cands))
    return cands[:k]


def spectral_instr(G, k, fiedler, frac_bridge):
    if frac_bridge <= 0 or fiedler is None or fiedler.size == 0:
        return sample_candidates(G, k), 0
    STATS['bridge_calls'] += 1
    cands = _bridge_part(G, k, fiedler, frac_bridge)
    nb = len(cands)
    cands += sample_candidates(G, k - len(cands))
    return cands[:k], min(nb, k)


def foreign_references():
    frozen = {id(f): n for n, f in FROZEN.items()}
    out = []
    for name, mod in list(sys.modules.items()):
        if mod is None or mod is sys.modules[__name__]:
            continue
        d = getattr(mod, '__dict__', None)
        if not isinstance(d, dict):
            continue
        for attr, val in list(d.items()):
            if id(val) in frozen and callable(val):
                if (mod is base and attr == frozen[id(val)] and attr != '_spectral_instr') or \
                        (mod is P and attr == '_spectral_instr'):
                    continue
                out.append(f'{name}.{attr}')
    return sorted(out)


def install(gen):
    if gen not in GENS:
        raise ValueError(f'generator must be one of {GENS}, got {gen!r}')
    if _STATE['gen'] is not None:
        if _STATE['gen'] != gen:
            raise RuntimeError(f'generator {_STATE["gen"]!r} is installed; one process cannot switch to {gen!r}')
        require(gen); return gen
    bad = foreign_references()
    if bad:
        raise RuntimeError(f'modules hold direct references to the frozen samplers (would bypass install): {bad}')
    _STATE['gen'] = gen
    base.sample_candidates = sample_candidates
    base.sample_candidates_spectral = sample_candidates_spectral
    P._spectral_instr = spectral_instr
    require(gen)
    return gen


def installed():
    return _STATE['gen']


def require(gen=None):
    if _STATE['gen'] is None:
        raise RuntimeError('no candidate generator installed; call gen_law.install(gen) first')
    if gen is not None and _STATE['gen'] != gen:
        raise RuntimeError(f'generator {_STATE["gen"]!r} installed, {gen!r} required')
    if base.sample_candidates is not sample_candidates or \
            base.sample_candidates_spectral is not sample_candidates_spectral or P._spectral_instr is not spectral_instr:
        raise RuntimeError('candidate sampler attributes were replaced after install')
    return _STATE['gen']


def stats():
    s = dict(STATS)
    s['gen'] = _STATE['gen']
    s['flipped_frac'] = (s['flipped'] / s['proposed']) if s['proposed'] else float('nan')
    return s


def reset_stats():
    for k in STATS:
        STATS[k] = 0


@contextlib.contextmanager
def audit():
    codes = {f.__code__ for f in FROZEN.values()}
    prev = sys.getprofile()

    def prof(frame, event, arg):
        if event == 'call' and frame.f_code in codes:
            STATS['frozen_calls'] += 1
        if prev is not None:
            prev(frame, event, arg)

    sys.setprofile(prof)
    try:
        yield STATS
    finally:
        sys.setprofile(prev)


def _uninstall_for_tests():
    base.sample_candidates = FROZEN['sample_candidates']
    base.sample_candidates_spectral = FROZEN['sample_candidates_spectral']
    P._spectral_instr = FROZEN['_spectral_instr']
    _STATE['gen'] = None
    reset_stats()
