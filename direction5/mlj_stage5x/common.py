"""Stage 5x (plan §13: fresh, rob, svb, bandre) provenance and bundle contract. ADAPTED COPY of mlj_stage5/common.py
(itself a copy of mlj_stage4/common.py; PROVENANCE.json) with kinds mlj_s5x_*, prefix tag r_mlj_s5x_ and the Stage 5x
producer digest (stage5x_source); fingerprints also bind the Stage 5 producer digest because Stage 5 loaders are
imported. The Stage 5 package is read only (its digest is unchanged). The memory wait is mlj_stage5.common.mem_wait.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path

import pandas as pd

from mlj_stage4 import common as C4
from mlj_stage5 import common as C5

P = C4.P
GL = C4.GL
PKG = Path(__file__).resolve().parent
D5 = PKG.parent
TAG_PREFIX = 'r_mlj_s5x_'
SMOKE_TAG = 'r_mlj_s5x_smoke'
ROOT = 'results/mlj_s5x_r_mlj_s5x'
BANK_ROOT = 'results'
DEV_SEEDS = range(19100, 19110)
BOOT_SEED, N_BOOT = C4.BOOT_SEED, C4.N_BOOT
jsonable, timing_row = C4.jsonable, C4.timing_row
init, require, current_mode, s4_oracle_id = C4.init, C4.require, C4.current_mode, C4.s4_oracle_id
assert_no_leak, assert_unique_ids, w0, max_rss_mb = C4.assert_no_leak, C4.assert_unique_ids, C4.w0, C4.max_rss_mb

EVAL_TABLES = {'bands', 'targets', 'traj', 'timing'}
SCHEMAS = {
    'mlj_s5x_seedreg': ({'seeds', 'checks'}, 0, ('_seedreg.json',)),
    'mlj_s5x_arm': (EVAL_TABLES, None, ()),
    'mlj_s5x_collect': ({'states', 'timing'}, 0, ('_data.pkl.gz',)),
    'mlj_s5x_excluded': ({'failure'}, 0, ()),
    'mlj_s5x_rob': ({'targets', 'prefix_bands', 'profile_targets', 'selfcheck', 'timing'}, 0, ()),
    'mlj_s5x_replay': ({'steps', 'summary', 'timing'}, 0, ()),
    'mlj_s5x_analysis': ({'contrasts'}, 0, ()),
}
ORACLE_FREE = {'mlj_s5x_seedreg', 'mlj_s5x_analysis'}
PRODUCER_MODULES = ('__init__.py', 'common.py', 'registry.py', 'fresh_run.py', 'rob_run.py', 'svb_run.py', 'replay.py')
_DIGEST = {}


# ───────────────────────────── provenance ─────────────────────────────
def source_digest():
    """Stage 5 producer digest: sha256 over PRODUCER_MODULES (name + bytes, sorted). Cached per process."""
    if 'v' not in _DIGEST:
        h = hashlib.sha256()
        for name in sorted(PRODUCER_MODULES):
            h.update(name.encode()); h.update(b'\0'); h.update((PKG / name).read_bytes()); h.update(b'\0')
        _DIGEST['v'] = h.hexdigest()
    return _DIGEST['v']


def file_digest(module_file):
    return hashlib.sha256(Path(module_file).read_bytes()).hexdigest()


def fingerprint(mode, gen, **parts):
    """Stage 4 fingerprint + the Stage 5x producer digest + the Stage 5 producer digest (imported code)."""
    return C4.fingerprint(mode, gen, stage5x_source=source_digest(), stage5_source=C5.source_digest(), **parts)


def identity_of(kind):
    if kind in ORACLE_FREE:
        return 'oracle-free', 'gen-free'
    mode, gen = require()
    return mode, gen


# ───────────────────────────── guards ─────────────────────────────
def is_pilot(prefix):
    return '_pilot' in Path(prefix).name


def is_smoke(prefix):
    return SMOKE_TAG in Path(prefix).name


def is_equiv(prefix):
    return '_equiv_' in Path(prefix).name


def relaxed(prefix):
    return is_smoke(prefix) or is_pilot(prefix)


def check_prefix(prefix, gen=None):
    """Copy of mlj_stage4.common.check_prefix with the Stage 5 tag; Stage 5 runs generator `one` only."""
    name = Path(prefix).name
    if '_r_' not in name or TAG_PREFIX not in name:
        raise ValueError(f'output prefix {name!r} must contain "_r_" and "{TAG_PREFIX}" (pull filter contract)')
    if gen not in (None, 'one'):
        raise ValueError(f'{name!r}: Stage 5 artifacts are written under generator one only')
    if '_both_' in name:
        raise ValueError(f'{name!r}: a "_both_" prefix cannot hold Stage 5 artifacts')


def guard(seeds, prefix, gen=None):
    check_prefix(prefix, gen)
    seeds = [seeds] if isinstance(seeds, int) else [int(s) for s in seeds]
    dev = [s for s in seeds if s in DEV_SEEDS]
    rel = relaxed(prefix)
    if rel and len(dev) != len(seeds):
        raise ValueError('smoke / pilot artifacts use dev seeds 19100-19109 only')
    if dev and not rel:
        raise ValueError('dev seeds 19100-19109 are reserved for smoke / pilot artifacts')
    return rel


def fixed(prefix, **pairs):
    if relaxed(prefix):
        return
    bad = {k: v for k, v in pairs.items() if v[0] != v[1]}
    if bad:
        raise ValueError(f'fixed recipe violated outside smoke / pilot: {bad}')


# ───────────────────────────── bundles (copied from mlj_stage4.common, Stage 5 kinds) ─────────────────────────────
def contract(kind, tables, models, inputs, prefix):
    if kind not in SCHEMAS:
        raise ValueError(f'unknown Stage 5 kind {kind}')
    required, nmodels, sidecars = SCHEMAS[kind]
    if not required <= set(tables):
        raise ValueError(f'{kind}: missing required tables {sorted(required - set(tables))}')
    if nmodels is not None and len(models) != nmodels:
        raise ValueError(f'{kind}: {len(models)} checkpoints, {nmodels} required')
    names = {Path(x).resolve() for x in inputs}
    for suffix in sidecars:
        if Path(str(prefix) + suffix).resolve() not in names:
            raise ValueError(f'{kind}: missing required sidecar {suffix}')
    return required


def _request_path(prefix):
    return Path(str(prefix) + '_request.json')


def preflight(prefix, kind, config):
    prefix = Path(prefix)
    mode, gen = identity_of(kind)
    check_prefix(prefix, gen if gen in GL.GENS else None)
    bp = Path(str(prefix) + '_bundle.json'); rp = _request_path(prefix)
    identity = fingerprint(mode, gen, kind=kind, config=jsonable(config))
    if rp.exists():
        if json.loads(rp.read_text()).get('identity') != identity:
            raise ValueError(f'{prefix.name}: request identity conflict; choose a new output prefix')
    elif bp.exists() or any(p for p in prefix.parent.glob(prefix.name + '_*')):
        raise ValueError(f'{prefix.name}: unowned artifacts without a request identity; choose a new output prefix')
    if bp.exists():
        try:
            validate_bundle(bp, kind)
        except (ValueError, OSError, KeyError, RuntimeError, json.JSONDecodeError):
            pass
        else:
            print(f'[skip] {bp.name}: complete bundle of the same request')
            return bp
    prefix.parent.mkdir(parents=True, exist_ok=True)
    P.atomic_write_text(rp, json.dumps({'kind': kind, 'config': jsonable(config), 'identity': identity,
                                        'attempt_id': P.ATTEMPT_ID, 'stage5x_source': source_digest(),
                                        'stage4_source': C4.source_digest(), 'oracle_mode': mode, 'gen': gen}, indent=1))
    return None


def is_complete(prefix, kind=None):
    bp = Path(str(prefix) + '_bundle.json')
    if not bp.exists():
        return False
    try:
        validate_bundle(bp, kind)
        return True
    except (ValueError, OSError, KeyError, RuntimeError, json.JSONDecodeError):
        return False


def write_artifacts(prefix, kind, config, tables, *, extra_files=(), checkpoints=(), metadata=None):
    prefix = Path(prefix)
    mode, gen = identity_of(kind)
    check_prefix(prefix, gen if gen in GL.GENS else None)
    contract(kind, tables, checkpoints, extra_files, prefix)
    rp = _request_path(prefix)
    identity = fingerprint(mode, gen, kind=kind, config=jsonable(config))
    if not rp.exists() or json.loads(rp.read_text()).get('identity') != identity:
        raise ValueError(f'{prefix.name}: write_artifacts without a matching preflight request identity')
    bp = Path(str(prefix) + '_bundle.json'); mp = Path(str(prefix) + '_manifest.json')
    rel = lambda p: os.path.relpath(Path(p), bp.parent)
    models = {rel(p): P.file_sha256(p) for p in checkpoints}
    inputs = {rel(p): P.file_sha256(p) for p in extra_files}
    fp = fingerprint(mode, gen, kind=kind, config=jsonable(config), models=models, inputs=inputs)
    sid = s4_oracle_id(mode)
    files = []
    for suffix, table in tables.items():
        if not suffix.replace('_', '').isalnum():
            raise ValueError(f'invalid table suffix {suffix!r}')
        df = pd.DataFrame(table).copy()
        df['CODE_VERSION'] = P.code_version(); df['S4_ORACLE_ID'] = sid; df['gen'] = gen
        df['stage4_source'] = C4.source_digest(); df['stage5x_source'] = source_digest()
        p = Path(f'{prefix}_{suffix}.csv'); P.atomic_to_csv(P.stamp(df, fp), p); files.append(p)
    manifest = {'kind': kind, 'config': jsonable(config), 'metadata': jsonable(metadata or {}), 'fingerprint': fp,
                'identity': identity, 'attempt_id': P.ATTEMPT_ID, 'stage5x_source': source_digest(),
                'stage4_source': C4.source_digest(), 'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(),
                'S4_ORACLE_ID': sid, 'oracle_mode': mode, 'gen': gen, 'reused': C4.reused_digests(),
                'gen_stats': GL.stats(), 'tables': sorted(tables), 'models': models, 'inputs': inputs,
                'threads': P.thread_info(), 'env': P.env_versions()}
    P.atomic_write_text(mp, json.dumps(manifest, indent=1))
    files += [mp, rp] + [Path(p) for p in extra_files] + [Path(p) for p in checkpoints]
    P.write_bundle(bp, fp, list(dict.fromkeys(files)),
                   {'stage5x_source': source_digest(), 'stage4_source': C4.source_digest(), 'S4_ORACLE_ID': sid,
                    'oracle_mode': mode, 'gen': gen, 'models': models,
                    'model_id': next(iter(models.values())) if len(models) == 1 else ''},
                   kind=kind, manifest=mp)
    validate_bundle(bp, kind)
    return bp


def read_manifest(bp):
    bp = Path(bp); b = json.loads(bp.read_text())
    return b, json.loads((bp.parent / b['manifest']).read_text())


def validate_bundle(path, expected_kind=None, _seen=None, links=True):
    """Refuse incomplete, changed, unstamped, resealed or foreign-provenance Stage 5x bundles."""
    path = Path(path); key = path.resolve()
    _seen = set() if _seen is None else _seen
    if key in _seen:
        raise ValueError(f'cyclic bundle linkage: {path}')
    _seen = _seen | {key}
    status, b = P.bundle_status(path, kind=expected_kind)
    if status != 'complete':
        raise ValueError(f'{path.name}: {status}')
    kind = b.get('kind', '')
    if kind not in SCHEMAS:
        raise ValueError(f'{path.name}: not a Stage 5x bundle ({kind})')
    mf = b.get('manifest')
    if not mf or mf not in b['files']:
        raise ValueError(f'{path.name}: manifest not linked')
    manifest = json.loads((path.parent / mf).read_text())
    for field in ('kind', 'attempt_id', 'CODE_VERSION', 'S4_ORACLE_ID', 'stage4_source', 'stage5x_source',
                  'fingerprint', 'oracle_mode', 'gen'):
        if manifest.get(field) != b.get(field):
            raise ValueError(f'{path.name}: manifest/bundle {field} mismatch')
    mode, gen = b.get('oracle_mode'), b.get('gen')
    if (kind in ORACLE_FREE) != (mode == 'oracle-free'):
        raise ValueError(f'{path.name}: oracle mode {mode} inconsistent with kind {kind}')
    if b.get('CODE_VERSION') != P.code_version():
        raise ValueError(f'{path.name}: CODE_VERSION provenance mismatch')
    if b.get('S4_ORACLE_ID') != s4_oracle_id(mode):
        raise ValueError(f'{path.name}: Stage 4 oracle id mismatch')
    if b.get('stage4_source') != C4.source_digest() or b.get('stage5x_source') != source_digest():
        raise ValueError(f'{path.name}: Stage 4 / Stage 5 source digest mismatch')
    if manifest.get('reused') != C4.reused_digests():
        raise ValueError(f'{path.name}: reused-code digests mismatch')
    recomputed = fingerprint(mode, gen, kind=kind, config=manifest.get('config'), models=manifest.get('models', {}),
                             inputs=manifest.get('inputs', {}))
    if recomputed != b['fingerprint']:
        raise ValueError(f'{path.name}: manifest fingerprint does not recompute (resealed manifest?)')
    if fingerprint(mode, gen, kind=kind, config=manifest.get('config')) != manifest.get('identity'):
        raise ValueError(f'{path.name}: request identity does not recompute')
    pre = str(path)[:-len('_bundle.json')]
    check_prefix(pre, gen if gen in GL.GENS else None)
    contract(kind, manifest.get('tables', []), manifest.get('models', {}),
             [path.parent / x for x in manifest.get('inputs', {})], pre)
    if manifest.get('models', {}) != b.get('models', {}):
        raise ValueError(f'{path.name}: model linkage mismatch')
    for group in ('models', 'inputs'):
        for name, digest in manifest.get(group, {}).items():
            if b['files'].get(name) != digest:
                raise ValueError(f'{path.name}: {group} linkage mismatch for {name}')
    for t in manifest.get('tables', []):
        name = os.path.relpath(Path(f'{pre}_{t}.csv'), path.parent)
        if name not in b['files']:
            raise ValueError(f'{path.name}: table {t} not listed')
        frame = pd.read_csv(path.parent / name, low_memory=False, nrows=5)
        need = {'fingerprint', 'attempt_id', 'CODE_VERSION', 'S4_ORACLE_ID', 'stage4_source', 'stage5x_source', 'gen'}
        if not need <= set(frame.columns):
            raise ValueError(f'{path.name}: unstamped table {t}')
        if not frame.empty and (not frame.fingerprint.eq(b['fingerprint']).all()
                                or not frame.attempt_id.eq(b['attempt_id']).all()):
            raise ValueError(f'{path.name}: table {t} identity mismatch')
    if links:
        for name in manifest.get('inputs', {}):
            if name.endswith('_bundle.json'):
                validate_any(path.parent / name, _seen)
    return b


def validate_any(path, _seen=None):
    kind = json.loads(Path(path).read_text()).get('kind', '')
    if kind.startswith('mlj_s5x_'):
        return validate_bundle(path, None, _seen)
    return C4.validate_any(path, _seen)


# ───────────────────────────── exclusions (copied from mlj_stage4.arms, Stage 5 kind) ─────────────────────────────
def excluded_prefix(prefix):
    return str(prefix) + '_excluded'


def is_excluded(prefix):
    return is_complete(excluded_prefix(prefix), 'mlj_s5x_excluded')


def write_excluded(prefix, config, reason, diagnostics):
    ep = excluded_prefix(prefix)
    cfg = {'arm_config': config, 'reason': reason}
    if preflight(ep, 'mlj_s5x_excluded', cfg):
        return Path(ep + '_bundle.json')
    print(f'[excluded] {Path(str(prefix)).name}: {reason}')
    return write_artifacts(ep, 'mlj_s5x_excluded', cfg,
                           {'failure': pd.DataFrame([{'reason': reason, 'diagnostics': str(jsonable(diagnostics))}])},
                           metadata={'excluded': True, 'reason': reason, 'diagnostics': diagnostics})


# ───────────────────────────── memory wait: Stage 5's ─────────────────────────────
mem_wait, release, MemoryWaitTimeout = C5.mem_wait, C5.release, C5.MemoryWaitTimeout
