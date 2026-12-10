"""Stage 6 (plan journal_MLJ/실험계획_Stage6_ABC_1202.md) provenance and bundle contract.

ADAPTED COPY of mlj_stage5x/common.py (itself a copy of mlj_stage5 / mlj_stage4 common; PROVENANCE.json): kinds
``mlj_s6_*``, prefix tag ``r_mlj_s6_``, the Stage 6 producer digest (``PRODUCER_MODULES``). Fingerprints also bind the
Stage 5 and Stage 5x producer digests (their memory wait / bundle validators are imported). The frozen packages are read only.

``assert_frozen()`` (first call of every entry point) recomputes the frozen digests and refuses to run when any differs
from PROVENANCE.json ``expect``: a frozen file was edited, so the runtime overrides (mlj_stage6/overrides.py) would no
longer replace what the plan says they replace.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from mlj_stage4 import common as C4
from mlj_stage5 import common as C5
from mlj_stage5x import common as C5X

P = C4.P
GL = C4.GL
PKG = Path(__file__).resolve().parent
D5 = PKG.parent
REPO = D5.parent
TAG_PREFIX = 'r_mlj_s6_'
SMOKE_TAG = 'r_mlj_s6_smoke'
ROOT = 'results/mlj_s6_r_mlj_s6'
DEV_SEEDS = range(19100, 19110)
jsonable, timing_row = C4.jsonable, C4.timing_row
init, require, current_mode, s4_oracle_id = C4.init, C4.require, C4.current_mode, C4.s4_oracle_id
assert_no_leak, assert_unique_ids, max_rss_mb = C4.assert_no_leak, C4.assert_unique_ids, C4.max_rss_mb

EVAL_TABLES = {'bands', 'targets', 'traj', 'timing'}
SCHEMAS = {
    'mlj_s6_arm': (EVAL_TABLES, None, ()),
    'mlj_s6_excluded': ({'failure'}, 0, ()),
    'mlj_s6_analysis': ({'contrasts'}, 0, ()),
}
ORACLE_FREE = {'mlj_s6_analysis'}
PRODUCER_MODULES = ('__init__.py', 'common.py', 'overrides.py', 'abc_run.py')
_DIGEST = {}

# Frozen sources (read only; byte-identical). Runtime check: the digest over these files must equal PROVENANCE.json.
FROZEN_GLOBS_D5 = ('*.py', 'mlj/*.py', 'mlj/stage1/*.py', 'mlj_stage2/*.py', 'mlj_stage3/*.py', 'mlj_stage4/*.py',
                   'mlj_stage5/*.py', 'mlj_stage5x/*.py', 'mlj_stage5r/*.py', 'mlj_stage5xr/*.py', 'mlj_ops/*.py',
                   'mlj_tretrain/*.py', 'mlj_poolfeas/*.py')
FROZEN_GLOBS_REPO = ('poc/*.py', 'direction0/*.py', 'direction1/*.py', 'direction4/*.py', 'src/chdgn/*.py',
                     'src/chdgn/stages/*.py')
FROZEN_ORCH = ('orchestrator_rtx/orchestrate.py', 'orchestrator_rtx/jobwrap.py')   # checked by tests / deploy_check only


def frozen_files():
    out = []
    for g in FROZEN_GLOBS_D5:
        out += [p for p in D5.glob(g) if p.is_file()]
    for g in FROZEN_GLOBS_REPO:
        out += [p for p in REPO.glob(g) if p.is_file()]
    return sorted(set(out), key=lambda p: str(p.relative_to(REPO)))


def frozen_tree_digest(files=None):
    h = hashlib.sha256()
    for p in (files if files is not None else frozen_files()):
        h.update(str(p.relative_to(REPO)).encode()); h.update(b'\0'); h.update(p.read_bytes()); h.update(b'\0')
    return h.hexdigest()


def frozen_digests():
    """Runtime check: the digests of every frozen producer this package imports or overrides (recomputed from the files
    on disk). CODE_VERSION covers poc, direction0-4, src, direction5/*.py and mlj/*.py; stage1/2/3/4/5/5x_source cover
    the producer modules of those packages. The wider frozen tree (frozen_tree_digest: also mlj_ops, mlj_tretrain,
    mlj_poolfeas, mlj_stage5r, mlj_stage5xr) and the orchestrator files are checked locally by the tests."""
    return {'CODE_VERSION': P.code_version(), 'stage4_source': C4.source_digest(),
            'stage5_source': C5.source_digest(), 'stage5x_source': C5X.source_digest(), **{
                k: v for k, v in C4.reused_digests().items() if k != 'reused_sha'}}


def provenance():
    return json.loads((PKG / 'PROVENANCE.json').read_text())


def assert_frozen():
    """Refuse to run unless every frozen digest equals the PROVENANCE.json expectation (cached per process)."""
    if 'frozen_ok' in _DIGEST:
        return _DIGEST['frozen_ok']
    want = provenance()['expect']; have = frozen_digests()
    bad = {k: (want.get(k), have.get(k)) for k in want if want.get(k) != have.get(k)}
    if bad:
        raise RuntimeError(f'Stage 6: frozen producer code changed (expected / found): {bad}')
    _DIGEST['frozen_ok'] = have
    return have


# ───────────────────────────── provenance ─────────────────────────────
def source_digest():
    """Stage 6 producer digest: sha256 over PRODUCER_MODULES (name + bytes, sorted). Cached per process."""
    if 'v' not in _DIGEST:
        h = hashlib.sha256()
        for name in sorted(PRODUCER_MODULES):
            h.update(name.encode()); h.update(b'\0'); h.update((PKG / name).read_bytes()); h.update(b'\0')
        _DIGEST['v'] = h.hexdigest()
    return _DIGEST['v']


def file_digest(module_file):
    return hashlib.sha256(Path(module_file).read_bytes()).hexdigest()


def fingerprint(mode, gen, **parts):
    """Stage 4 fingerprint (CODE_VERSION, Stage 1-4 digests) + Stage 6 producer digest + Stage 5 / 5x producer digests."""
    return C4.fingerprint(mode, gen, stage6_source=source_digest(), stage5_source=C5.source_digest(),
                          stage5x_source=C5X.source_digest(), **parts)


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
    name = Path(prefix).name
    if '_r_' not in name or TAG_PREFIX not in name:
        raise ValueError(f'output prefix {name!r} must contain "_r_" and "{TAG_PREFIX}" (pull filter contract)')
    if gen not in (None, 'one'):
        raise ValueError(f'{name!r}: Stage 6 artifacts are written under generator one only')
    if '_both_' in name:
        raise ValueError(f'{name!r}: a "_both_" prefix cannot hold Stage 6 artifacts')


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


# ───────────────────────────── bundles (copied from mlj_stage5x.common, Stage 6 kinds) ─────────────────────────────
def contract(kind, tables, models, inputs, prefix):
    if kind not in SCHEMAS:
        raise ValueError(f'unknown Stage 6 kind {kind}')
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
                                        'attempt_id': P.ATTEMPT_ID, 'stage6_source': source_digest(),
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
        df['stage4_source'] = C4.source_digest(); df['stage6_source'] = source_digest()
        p = Path(f'{prefix}_{suffix}.csv'); P.atomic_to_csv(P.stamp(df, fp), p); files.append(p)
    manifest = {'kind': kind, 'config': jsonable(config), 'metadata': jsonable(metadata or {}), 'fingerprint': fp,
                'identity': identity, 'attempt_id': P.ATTEMPT_ID, 'stage6_source': source_digest(),
                'stage4_source': C4.source_digest(), 'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(),
                'S4_ORACLE_ID': sid, 'oracle_mode': mode, 'gen': gen, 'reused': C4.reused_digests(),
                'frozen': _DIGEST.get('frozen_ok'), 'gen_stats': GL.stats(), 'tables': sorted(tables),
                'models': models, 'inputs': inputs, 'threads': P.thread_info(), 'env': P.env_versions()}
    P.atomic_write_text(mp, json.dumps(manifest, indent=1))
    files += [mp, rp] + [Path(p) for p in extra_files] + [Path(p) for p in checkpoints]
    P.write_bundle(bp, fp, list(dict.fromkeys(files)),
                   {'stage6_source': source_digest(), 'stage4_source': C4.source_digest(), 'S4_ORACLE_ID': sid,
                    'oracle_mode': mode, 'gen': gen, 'models': models,
                    'model_id': next(iter(models.values())) if len(models) == 1 else ''},
                   kind=kind, manifest=mp)
    validate_bundle(bp, kind)
    return bp


def read_manifest(bp):
    bp = Path(bp); b = json.loads(bp.read_text())
    return b, json.loads((bp.parent / b['manifest']).read_text())


def validate_bundle(path, expected_kind=None, _seen=None, links=True):
    """Refuse incomplete, changed, unstamped, resealed or foreign-provenance Stage 6 bundles."""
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
        raise ValueError(f'{path.name}: not a Stage 6 bundle ({kind})')
    mf = b.get('manifest')
    if not mf or mf not in b['files']:
        raise ValueError(f'{path.name}: manifest not linked')
    manifest = json.loads((path.parent / mf).read_text())
    for field in ('kind', 'attempt_id', 'CODE_VERSION', 'S4_ORACLE_ID', 'stage4_source', 'stage6_source',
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
    if b.get('stage4_source') != C4.source_digest() or b.get('stage6_source') != source_digest():
        raise ValueError(f'{path.name}: Stage 4 / Stage 6 source digest mismatch')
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
        need = {'fingerprint', 'attempt_id', 'CODE_VERSION', 'S4_ORACLE_ID', 'stage4_source', 'stage6_source', 'gen'}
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
    if kind.startswith('mlj_s6_'):
        return validate_bundle(path, None, _seen)
    if kind.startswith('mlj_s5x_'):
        return C5X.validate_bundle(path, None, _seen)
    if kind.startswith('mlj_s5_'):
        return C5.validate_any(path, _seen)
    return C4.validate_any(path, _seen)


# ───────────────────────────── exclusions (Stage 6 kind) ─────────────────────────────
def excluded_prefix(prefix):
    return str(prefix) + '_excluded'


def is_excluded(prefix):
    return is_complete(excluded_prefix(prefix), 'mlj_s6_excluded')


def write_excluded(prefix, config, reason, diagnostics):
    ep = excluded_prefix(prefix)
    cfg = {'arm_config': config, 'reason': reason}
    if preflight(ep, 'mlj_s6_excluded', cfg):
        return Path(ep + '_bundle.json')
    print(f'[excluded] {Path(str(prefix)).name}: {reason}')
    return write_artifacts(ep, 'mlj_s6_excluded', cfg,
                           {'failure': pd.DataFrame([{'reason': reason, 'diagnostics': str(jsonable(diagnostics))}])},
                           metadata={'excluded': True, 'reason': reason, 'diagnostics': diagnostics})


# ───────────────────────────── memory wait: Stage 5's (same host-local reservation directory) ─────────────────────
# The reservations live in mlj_stage5.common.reservation_dir() (S5_MEMRES_DIR or /tmp/r1_s5_memres_<uid>), i.e. Stage 6
# jobs and running Stage 5 jobs on one host see each other's reservations and priority tickets.
mem_wait, release, MemoryWaitTimeout = C5.mem_wait, C5.release, C5.MemoryWaitTimeout
# need (GB) per training arm; x 1.3 inside mem_wait. D4: Stage 4 / 5x measured peak RSS 8.0-8.3 GB (60,000 labels;
# independent of the tolerance profile and the pool rule: labels = teacher budget / K_expert); 9.3 = fresh_run.MEM.
MEM_NEED_GB = {'dagger_tight_D4': 9.3, 'value_fiedler': 1.0, 'value_none': 1.0, 'reinforce_pf': 1.0, 'ppo_me': 1.0}
