"""Stage 2 provenance, guards and validated artifact bundles.

* ``source_digest()`` hashes the PRODUCER modules only (PRODUCER_MODULES: __init__, common, splits, cells, c1_ladder,
  b4_collisions, a5_ppo). It is part of EVERY Stage 2 fingerprint, together with the Stage 0 CODE_VERSION and
  ORACLE_ID. ``analysis.py``, ``queue.py``, ``deploy_check.py`` and ``tests/`` are OUTSIDE it (review M1): a later
  analysis fix does not invalidate production bundles. Analysis bundles and registries record ``file_digest()`` of
  their own module instead. Nothing here is hashed by the Stage 0 / Stage 1 digests.
* Every entry point calls ``init_dense()`` FIRST (Stage 1 lesson: analysis entry points that forgot the dense oracle
  rejected every bundle).
* Output prefixes must contain ``_r_`` (pull filter ``*_r_*``) and ``r_mlj_s2_``; smoke prefixes ``r_mlj_s2_smoke``.
* Completion = a complete bundle (``<prefix>_bundle.json``, written last) whose manifest fingerprint recomputes,
  whose tables are stamped with the bundle identity and whose linked input bundles validate recursively (Stage 2
  inputs with this module, Stage 0/1 inputs with ``mlj.stage1.common.validate_bundle``).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from mlj import protocol as P

PKG = Path(__file__).resolve().parent
D5 = PKG.parent
TAG_PREFIX = 'r_mlj_s2_'
SMOKE_TAG = 'r_mlj_s2_smoke'
ROOT = 'results/mlj_s2_r_mlj_s2'          # '<exp>_r_<tag>' so the pull filter '*_r_*' fetches every artifact
DEV_SEEDS = range(9000, 10000)

# kind -> (required tables, required number of checkpoints or None = any, required sidecar suffixes)
SCHEMAS = {
    'mlj_s2_seedreg': ({'seeds', 'checks'}, 0, ('_seedreg.json',)),
    'mlj_s2_cell': ({'bands', 'targets', 'traj', 'timing'}, None, ()),
    'mlj_s2_c1_collect': ({'states', 'timing'}, 0, ('_data.pkl.gz',)),
    'mlj_s2_c1_arm': ({'bands', 'targets', 'traj', 'timing', 'train'}, 1, ()),
    'mlj_s2_b4': ({'thresholds', 'pairs', 'transitions', 'ranking', 'noise', 'timing'}, None, ()),
    'mlj_s2_a5_train': ({'bands', 'targets', 'traj', 'timing', 'ppo_log', 'episodes'}, 1, ()),
    'mlj_s2_a5_select': ({'grid'}, 0, ('_selection.json',)),
    'mlj_s2_analysis': ({'contrasts'}, 0, ()),
    'mlj_s2_analysis_a5': ({'contrasts', 'curves', 'costs', 'ppo_diag', 'ppo_epochs'}, 0, ()),
}
EVAL_TABLES = {'bands', 'targets', 'traj', 'timing'}


# ───────────────────────────── provenance ─────────────────────────────
def init_dense():
    """Install the dense oracle (author decision 2026-11-09). Must be the first call of every entry point."""
    P.set_oracle('dense')
    return P.oracle_id()


def require_dense():
    if P.ORACLE_MODE != 'dense':
        raise RuntimeError(f'Stage 2 requires the dense oracle (installed: {P.ORACLE_MODE}); call init_dense() first')


PRODUCER_MODULES = ('__init__.py', 'a5_ppo.py', 'b4_collisions.py', 'c1_ladder.py', 'cells.py', 'common.py',
                    'splits.py')
_DIGEST = {}


def source_digest():
    """Producer digest: sha256 over PRODUCER_MODULES (name + bytes, sorted). Cached per process."""
    if 'v' not in _DIGEST:
        h = hashlib.sha256()
        for name in sorted(PRODUCER_MODULES):
            h.update(name.encode()); h.update(b'\0'); h.update((PKG / name).read_bytes()); h.update(b'\0')
        _DIGEST['v'] = h.hexdigest()
    return _DIGEST['v']


def file_digest(module_file):
    """sha256 of ONE non-producer module (analysis.py, queue.py), recorded in the artifacts that module writes."""
    return hashlib.sha256(Path(module_file).read_bytes()).hexdigest()


def fingerprint(**parts):
    require_dense()
    return P.fingerprint(stage2_source=source_digest(), code=P.code_version(), oracle_id=P.oracle_id(), **parts)


def jsonable(obj):
    return json.loads(json.dumps(obj, default=str))


# ───────────────────────────── guards ─────────────────────────────
def check_prefix(prefix, smoke=False):
    name = Path(prefix).name
    if '_r_' not in name or TAG_PREFIX not in name:
        raise ValueError(f'output prefix {name!r} must contain "_r_" and "{TAG_PREFIX}" (pull filter contract)')
    if smoke and SMOKE_TAG not in name:
        raise ValueError(f'smoke output prefix must contain "{SMOKE_TAG}"')
    if not smoke and SMOKE_TAG in name:
        raise ValueError('smoke prefix used without --smoke')


def guard_smoke(seeds, targets, horizon, smoke, prefix):
    """Smokes: dev seeds 9000..9999 only, <=3 targets, every horizon/path length <=10, smoke prefix."""
    check_prefix(prefix, smoke)
    if smoke:
        seeds = [seeds] if isinstance(seeds, int) else list(seeds)
        if any(s not in DEV_SEEDS for s in seeds) or targets > 3 or horizon > 10:
            raise ValueError('smoke requires dev seeds 9000..9999, <=3 targets, T<=10 and an r_mlj_s2_smoke prefix')


def int_strict(v, what='value'):
    """Finite integer BEFORE any cast (1.5 is rejected, not truncated)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f'non-numeric {what}: {v!r}')
    if not np.isfinite(x) or x != int(x):
        raise ValueError(f'non-integer {what}: {v!r}')
    return int(x)


# ───────────────────────────── bundles ─────────────────────────────
def contract(kind, tables, models, inputs, prefix):
    if kind not in SCHEMAS:
        raise ValueError(f'unknown Stage 2 kind {kind}')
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
    """Reserve the request identity before any sidecar write. Returns the bundle path when a COMPLETE bundle of the
    same request already exists (skip). A different request under the same prefix, or unowned partial artifacts,
    are refused (use a new prefix); an interrupted identical request is regenerated."""
    prefix = Path(prefix)
    bp = Path(str(prefix) + '_bundle.json'); rp = _request_path(prefix)
    identity = fingerprint(kind=kind, config=jsonable(config))
    if rp.exists():
        if json.loads(rp.read_text()).get('identity') != identity:
            raise ValueError(f'{prefix.name}: request identity conflict; choose a new output prefix')
    elif bp.exists() or any(prefix.parent.glob(prefix.name + '_*')):
        raise ValueError(f'{prefix.name}: unowned artifacts without a request identity; choose a new output prefix')
    if bp.exists():
        try:
            validate_bundle(bp, kind)
        except (ValueError, OSError, KeyError, json.JSONDecodeError):
            pass
        else:
            return bp
    prefix.parent.mkdir(parents=True, exist_ok=True)
    P.atomic_write_text(rp, json.dumps({'kind': kind, 'config': jsonable(config), 'identity': identity,
                                        'attempt_id': P.ATTEMPT_ID, 'stage2_source': source_digest()}, indent=1))
    return None


def write_artifacts(prefix, kind, config, tables, *, extra_files=(), checkpoints=(), metadata=None):
    """Stamp every table, write the manifest, then the bundle (LAST) with the sha256 of every file; validate."""
    require_dense()
    prefix = Path(prefix); check_prefix(prefix, smoke=SMOKE_TAG in prefix.name)
    contract(kind, tables, checkpoints, extra_files, prefix)
    rp = _request_path(prefix)
    identity = fingerprint(kind=kind, config=jsonable(config))
    if not rp.exists() or json.loads(rp.read_text()).get('identity') != identity:
        raise ValueError(f'{prefix.name}: write_artifacts without a matching preflight request identity')
    bp = Path(str(prefix) + '_bundle.json'); mp = Path(str(prefix) + '_manifest.json')
    rel = lambda p: os.path.relpath(Path(p), bp.parent)
    models = {rel(p): P.file_sha256(p) for p in checkpoints}
    inputs = {rel(p): P.file_sha256(p) for p in extra_files}
    fp = fingerprint(kind=kind, config=jsonable(config), models=models, inputs=inputs)
    files = []
    for suffix, table in tables.items():
        if not suffix.replace('_', '').isalnum():
            raise ValueError(f'invalid table suffix {suffix!r}')
        df = pd.DataFrame(table).copy()
        df['CODE_VERSION'] = P.code_version(); df['ORACLE_ID'] = P.oracle_id(); df['stage2_source'] = source_digest()
        p = Path(f'{prefix}_{suffix}.csv'); P.atomic_to_csv(P.stamp(df, fp), p); files.append(p)
    manifest = {'kind': kind, 'config': jsonable(config), 'metadata': jsonable(metadata or {}), 'fingerprint': fp,
                'identity': identity, 'attempt_id': P.ATTEMPT_ID, 'stage2_source': source_digest(),
                'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(), 'tables': sorted(tables),
                'models': models, 'inputs': inputs, 'threads': P.thread_info(), 'env': P.env_versions()}
    P.atomic_write_text(mp, json.dumps(manifest, indent=1))
    files += [mp, rp] + [Path(p) for p in extra_files] + [Path(p) for p in checkpoints]
    P.write_bundle(bp, fp, list(dict.fromkeys(files)),
                   {'stage2_source': source_digest(), 'models': models,
                    'model_id': next(iter(models.values())) if len(models) == 1 else ''},
                   kind=kind, manifest=mp)
    validate_bundle(bp, kind)
    return bp


def read_manifest(bp):
    bp = Path(bp); b = json.loads(bp.read_text())
    return b, json.loads((bp.parent / b['manifest']).read_text())


def validate_bundle(path, expected_kind=None, _seen=None):
    """Refuse incomplete, changed, unstamped, resealed or foreign-provenance bundles; validate linked input bundles
    recursively (cycle-guarded). Returns the bundle dict."""
    require_dense()
    path = Path(path); key = path.resolve()
    _seen = set() if _seen is None else _seen
    if key in _seen:
        raise ValueError(f'cyclic bundle linkage: {path}')
    _seen = _seen | {key}
    status, b = P.bundle_status(path, kind=expected_kind)
    if status != 'complete':
        raise ValueError(f'{path.name}: {status}')
    kind = b.get('kind', '')
    if not kind.startswith('mlj_s2_'):
        raise ValueError(f'{path.name}: not a Stage 2 bundle ({kind}); use external_bundle()')
    mf = b.get('manifest')
    if not mf or mf not in b['files']:
        raise ValueError(f'{path.name}: manifest not linked')
    manifest = json.loads((path.parent / mf).read_text())
    for field in ('kind', 'attempt_id', 'CODE_VERSION', 'ORACLE_ID', 'stage2_source', 'fingerprint'):
        want = b.get(field) if field != 'stage2_source' else b.get('stage2_source')
        if manifest.get(field) != want:
            raise ValueError(f'{path.name}: manifest/bundle {field} mismatch')
    if b.get('CODE_VERSION') != P.code_version() or b.get('ORACLE_ID') != P.oracle_id():
        raise ValueError(f'{path.name}: CODE_VERSION/ORACLE_ID provenance mismatch')
    if b.get('stage2_source') != source_digest():
        raise ValueError(f'{path.name}: Stage 2 source digest mismatch')
    recomputed = fingerprint(kind=kind, config=manifest.get('config'), models=manifest.get('models', {}),
                             inputs=manifest.get('inputs', {}))
    if recomputed != b['fingerprint']:
        raise ValueError(f'{path.name}: manifest fingerprint does not recompute (resealed manifest?)')
    if fingerprint(kind=kind, config=manifest.get('config')) != manifest.get('identity'):
        raise ValueError(f'{path.name}: request identity does not recompute')
    pre = str(path)[:-len('_bundle.json')]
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
        frame = pd.read_csv(path.parent / name)
        need = {'fingerprint', 'attempt_id', 'CODE_VERSION', 'ORACLE_ID', 'stage2_source'}
        if not need <= set(frame.columns):
            raise ValueError(f'{path.name}: unstamped table {t}')
        if not frame.empty and (not frame.fingerprint.eq(b['fingerprint']).all()
                                or not frame.attempt_id.eq(b['attempt_id']).all()):
            raise ValueError(f'{path.name}: table {t} identity mismatch')
    for name in manifest.get('inputs', {}):
        if name.endswith('_bundle.json'):
            q = path.parent / name
            if json.loads(q.read_text()).get('kind', '').startswith('mlj_s2_'):
                validate_bundle(q, None, _seen)
            else:
                external_bundle(q)
    return b


def external_bundle(path, expected_kind=None):
    """Validate a Stage 0/1 bundle with the UNMODIFIED Stage 1 validator (recursive, provenance, model linkage)."""
    require_dense()
    from mlj.stage1 import common as C1
    b = C1.validate_bundle(Path(path), expected_kind)
    return b


def load_checkpoint_blob(path, expected_method=None, expected_seed=None):
    """Stage 2 checkpoint: provenance fields + recomputed training fingerprint."""
    require_dense()
    ck = P.torch_load(path)
    need = {'state_dict', 'method', 'cfg', 'train_meta', 'train_bank', 'train_fingerprint', 'train_cost',
            'CODE_VERSION', 'ORACLE_ID', 'stage2_source'}
    if not need <= set(ck):
        raise ValueError(f'{Path(path).name}: missing checkpoint fields {sorted(need - set(ck))}')
    if ck['CODE_VERSION'] != P.code_version() or ck['ORACLE_ID'] != P.oracle_id() or \
            ck['stage2_source'] != source_digest():
        raise ValueError(f'{Path(path).name}: checkpoint provenance mismatch')
    if ck['train_meta'].get('method') != ck['method']:
        raise ValueError(f'{Path(path).name}: checkpoint method differs from train_meta')
    fp = fingerprint(train_meta=ck['train_meta'], model_cfg=ck['cfg'], train_bank=ck['train_bank'])
    if fp != ck['train_fingerprint']:
        raise ValueError(f'{Path(path).name}: training fingerprint does not recompute')
    if expected_method is not None and ck['method'] != expected_method:
        raise ValueError(f'{Path(path).name}: method {ck["method"]} != {expected_method}')
    if expected_seed is not None and ck['train_meta'].get('seed') != expected_seed:
        raise ValueError(f'{Path(path).name}: training seed {ck["train_meta"].get("seed")} != {expected_seed}')
    return ck


def timing_row(meta, phase, cost):
    cost = cost or {}
    return {**meta, 'phase': phase, 'wall_s': cost.get('wall_s', np.nan), 'cpu_s': cost.get('cpu_s', np.nan),
            'oracle_calls': cost.get('oracle_calls', np.nan)}


def eligible_ids(rec):
    """Eligible target ids of an eligibility record (mlj_stage2.splits.select_eligible)."""
    return list(rec['eligible_ids'])
