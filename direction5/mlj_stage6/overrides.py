"""Runtime-scoped overrides of frozen module attributes (Stage 6). NOTHING frozen is edited.

Each override replaces ONE attribute of a frozen module for the duration of a ``with`` block, checks on entry that the
attribute still holds the frozen object (value), and restores it on exit (also on an exception). Every caller of the
replaced attribute resolves it at call time (module-global or module-attribute lookup); ``foreign_references()``
refuses to install when another loaded module holds a direct reference that would bypass the replacement.

  tol_profile(eps, name)   mlj.protocol.counted_residuals -> the frozen function (oracle call, strict error policy,
                           counting, env.last_m) followed by ``TolProfile(name, eps).res(env.last_m, env.targets)``.
                           Every residual of the process (BankEnv.residuals: rollouts, the tight teacher's wl1 score,
                           the stop band, the student's input, the satisfaction test) is then in units of eps instead
                           of the default TOL. base.TOL, the bank entries, ORACLE_ID and validate_entry are untouched
                           (bank loading and the a2train live-W check must run OUTSIDE the block: they compare with
                           the stored default-unit residuals). With eps == TOL the wrapper is bit-identical to the
                           frozen function (same float64 arithmetic, same float32 cast as TolProfile.res).
  train_band(b)            mlj.protocol.TRAIN_BAND 'u0.3' -> b. Read at call time by run_unified.train (value labels /
                           collection stop, REINFORCE/PPO-form terminal band) and run_unified.train_meta (fingerprint).
                           Multi-epoch PPO takes the band as an explicit PPOConfig field (no override needed).
  candidate_pool(mode)     mlj.protocol.candidates_instrumented and exp30_ablation.candidates_for -> the frozen
                           functions called with ``dataclasses.replace(abl, frac_bridge=0.0)`` ('uniform': all 32
                           candidates from the frozen uniform sampler, i.e. the frozen no-bridge branch) or with abl
                           unchanged ('bridge': identity, used by the equivalence runs). The Fiedler PE features
                           (abl.k_pe) are unchanged.
"""
from __future__ import annotations

import contextlib
import dataclasses
import sys

import numpy as np

from mlj import protocol as P

base = P.base
FROZEN = {'counted_residuals': P.counted_residuals, 'candidates_instrumented': P.candidates_instrumented,
          'candidates_for': base.candidates_for}
FROZEN_TRAIN_BAND = 'u0.3'
FROZEN_FRAC_BRIDGE = 0.5
POOL_MODES = ('bridge', 'uniform')
_ACTIVE = {}


def active():
    """Description of the overrides installed now (recorded in every Stage 6 bundle config)."""
    return {k: dict(v) for k, v in sorted(_ACTIVE.items())}


def foreign_references(names):
    """Loaded modules (other than their home modules) holding a direct reference to a frozen function in `names`."""
    targets = {id(FROZEN[n]): n for n in names}
    home = {('mlj.protocol', 'counted_residuals'), ('mlj.protocol', 'candidates_instrumented'),
            ('exp30_ablation', 'candidates_for'), (__name__, 'FROZEN')}
    out = []
    for mname, mod in list(sys.modules.items()):
        d = getattr(mod, '__dict__', None)
        if mod is None or not isinstance(d, dict) or mname == __name__:
            continue
        for attr, val in list(d.items()):
            if id(val) in targets and callable(val) and (mname, attr) not in home:
                out.append(f'{mname}.{attr}')
    return sorted(out)


def _check_frozen(mod, attr):
    if getattr(mod, attr) is not FROZEN[attr]:
        raise RuntimeError(f'{mod.__name__}.{attr} is not the frozen object (another override active?)')


@contextlib.contextmanager
def tol_profile(eps, name):
    eps = tuple(float(x) for x in eps)
    if len(eps) != 5 or not all(np.isfinite(x) and x > 0 for x in eps):
        raise ValueError(f'eps needs 5 finite positive values, got {eps}')
    if 'tol' in _ACTIVE:
        raise RuntimeError('a tolerance override is already active')
    _check_frozen(P, 'counted_residuals')
    bad = foreign_references(['counted_residuals'])
    if bad:
        raise RuntimeError(f'direct references to counted_residuals would bypass the override: {bad}')
    prof = P.TolProfile(name, eps)
    orig = FROZEN['counted_residuals']

    def counted_residuals_profile(env, G):
        orig(env, G)                                    # strict + counted oracle call; sets env.last_m
        r = prof.res(env.last_m, env.targets)
        if not np.all(np.isfinite(r)):                  # cannot happen for finite metrics and eps > 0
            raise P.OracleError('non-finite profile residual')
        return r

    P.counted_residuals = counted_residuals_profile
    _ACTIVE['tol'] = {'attr': 'mlj.protocol.counted_residuals', 'profile': name, 'eps': list(eps),
                      'is_default': bool(prof.is_default)}
    try:
        yield prof
    finally:
        P.counted_residuals = orig
        _ACTIVE.pop('tol', None)


@contextlib.contextmanager
def train_band(b):
    if b not in P.BANDS:
        raise ValueError(f'unknown band {b!r}')
    if 'band' in _ACTIVE:
        raise RuntimeError('a training-band override is already active')
    if P.TRAIN_BAND != FROZEN_TRAIN_BAND:
        raise RuntimeError(f'mlj.protocol.TRAIN_BAND is {P.TRAIN_BAND!r}, frozen value {FROZEN_TRAIN_BAND!r}')
    P.TRAIN_BAND = b
    _ACTIVE['band'] = {'attr': 'mlj.protocol.TRAIN_BAND', 'band': b, 'is_default': b == FROZEN_TRAIN_BAND}
    try:
        yield b
    finally:
        P.TRAIN_BAND = FROZEN_TRAIN_BAND
        _ACTIVE.pop('band', None)


@contextlib.contextmanager
def candidate_pool(mode):
    if mode not in POOL_MODES:
        raise ValueError(f'pool mode must be one of {POOL_MODES}')
    if 'pool' in _ACTIVE:
        raise RuntimeError('a candidate-pool override is already active')
    _check_frozen(P, 'candidates_instrumented'); _check_frozen(base, 'candidates_for')
    bad = foreign_references(['candidates_instrumented', 'candidates_for'])
    if bad:
        raise RuntimeError(f'direct references to the candidate builders would bypass the override: {bad}')
    if base.FRAC_BRIDGE_DEFAULT != FROZEN_FRAC_BRIDGE:
        raise RuntimeError('exp30_ablation.FRAC_BRIDGE_DEFAULT changed')
    oci, ocf = FROZEN['candidates_instrumented'], FROZEN['candidates_for']
    stats = {'calls': 0, 'abl_frac_bridge_seen': set()}

    def _abl(abl):
        stats['calls'] += 1; stats['abl_frac_bridge_seen'].add(float(abl.frac_bridge))
        return abl if mode == 'bridge' else dataclasses.replace(abl, frac_bridge=0.0)

    def candidates_instrumented(G, n, abl):
        return oci(G, n, _abl(abl))

    def candidates_for(G, n, abl):
        return ocf(G, n, _abl(abl))

    P.candidates_instrumented = candidates_instrumented
    base.candidates_for = candidates_for
    _ACTIVE['pool'] = {'attr': 'mlj.protocol.candidates_instrumented, exp30_ablation.candidates_for', 'mode': mode,
                       'frac_bridge': FROZEN_FRAC_BRIDGE if mode == 'bridge' else 0.0, 'is_default': mode == 'bridge'}
    try:
        yield stats
    finally:
        P.candidates_instrumented = oci
        base.candidates_for = ocf
        _ACTIVE.pop('pool', None)


def assert_restored():
    """Every frozen attribute holds its frozen object / value (end of a job and tests)."""
    for attr, mod in (('counted_residuals', P), ('candidates_instrumented', P), ('candidates_for', base)):
        _check_frozen(mod, attr)
    if P.TRAIN_BAND != FROZEN_TRAIN_BAND:
        raise RuntimeError('TRAIN_BAND not restored')
    if _ACTIVE:
        raise RuntimeError(f'overrides still active: {sorted(_ACTIVE)}')
    return True
