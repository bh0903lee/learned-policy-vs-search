"""Stage 3 provenance, oracle guards and validated artifact bundles (plan 실험계획_A6A7_1112.md §2, §4.6, §6).

* ``source_digest()`` hashes the PRODUCER modules only (PRODUCER_MODULES). It enters EVERY Stage 3 fingerprint together
  with the Stage 0 CODE_VERSION, the protocol ORACLE_ID and the Stage 3 oracle id. ``analysis.py``, ``queue.py``,
  ``deploy_check.py``, ``oracle_gate.py``, ``pilot.py`` and ``tests/`` are OUTSIDE it; their artifacts record
  ``file_digest()`` of their own module. Nothing here is hashed by the Stage 0/1/2 digests.
* Oracles. ``init_oracle(mode)`` must be the FIRST call of every entry point:
    'dense'         A6 (and every A6 artifact): exactly the Stage 1/2 dense oracle; the CSR ℓ accelerator is NOT
                    installed (tests prove it); S3 oracle id == P.oracle_id(), so A6 pairs with the B1 bundles.
    'dense-csrell'  A7: the dense oracle with METRIC_FUNCTIONS['avg_path_length'] replaced by the bit-identical
                    fastell.avg_path_length_exact. S3_ORACLE_ID = "dense-csrell:" + sha256(P.oracle_id(), accelerator
                    source) is written into every fingerprint, sidecar, table stamp and bundle.
  ``P.set_oracle()`` never restores the ℓ entry, so a process that installed the accelerator refuses to switch back to
  'dense' (A6 and A7 run in separate processes). ``require_s3_oracle(mode)`` checks the five METRIC_FUNCTIONS objects.
* Kinds carry a fixed oracle mode (KIND_MODE); oracle-free kinds (registry, gate, pilot) record s3 id 'oracle-free' in
  their fingerprint so they can be validated from either mode.
* Every fingerprint also carries ``reused_digests()`` (review M5): Stage 1 source digest, Stage 2 producer digest and
  the sha256 of mlj_ops/*.py and mlj_stage2/analysis.py — reused code that CODE_VERSION does not hash.
* Prefixes must contain ``_r_`` and ``r_mlj_s3_`` (results/mlj_s3_r_mlj_s3_<cell>_seed<S>_*); smokes ``r_mlj_s3_smoke``,
  dev seeds 19000-19009 only, <= 3 targets, T <= 10.
* Bundle contract (as Stage 2): request identity reserved by ``preflight`` before any sidecar; stamped tables;
  manifest; bundle written LAST with the sha256 of every file; fingerprint recomputed on validation; linked input
  bundles validated recursively (Stage 3 with this module, Stage 2 with mlj_stage2.common, Stage 0/1 with the
  unmodified Stage 1 validator); skip only a complete bundle of the same request.
Kind-independent helpers are imported from mlj_stage2.common (jsonable, int_strict, timing_row, file_digest).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import networkx as nx
import pandas as pd

from mlj import protocol as P
from mlj_stage2 import common as C2
from mlj_stage3 import fastell as F

CM = F.CM
PKG = Path(__file__).resolve().parent
D5 = PKG.parent
TAG_PREFIX = 'r_mlj_s3_'
SMOKE_TAG = 'r_mlj_s3_smoke'
ROOT = 'results/mlj_s3_r_mlj_s3'
BANK_ROOT = 'results'                      # banks: <BANK_ROOT>/g0bank_r_mlj_s3_<cell>/ (flat, '_r_' for the pull filter)
DEV_SEEDS = range(19000, 19010)
MODES = ('dense', 'dense-csrell')
jsonable, int_strict, timing_row, file_digest = C2.jsonable, C2.int_strict, C2.timing_row, C2.file_digest

EVAL_TABLES = {'bands', 'targets', 'traj', 'timing'}
# kind -> (required tables, required #checkpoints or None = any, required sidecar suffixes, oracle mode or None)
SCHEMAS = {
    'mlj_s3_seedreg': ({'seeds', 'checks', 'slots'}, 0, ('_seedreg.json',), None),
    'mlj_s3_gate': ({'compare'}, None, (), None),
    'mlj_s3_pilot': ({'timing'}, None, (), None),
    'mlj_s3_gfn_train': ({'train_log', 'timing'}, 1, (), 'dense'),
    'mlj_s3_gfn_eval': (EVAL_TABLES | {'samples'}, 0, (), 'dense'),
    'mlj_s3_a6_base': (EVAL_TABLES, 0, (), 'dense'),
    'mlj_s3_a6_select': ({'grid', 'grid_bands'}, 0, ('_selection.json',), 'dense'),
    'mlj_s3_dmgg': (EVAL_TABLES | {'adapter'}, 1, (), 'dense'),
    'mlj_s3_sampler': (EVAL_TABLES, 0, (), 'dense'),
    'mlj_s3_a7_arm': (EVAL_TABLES, None, (), 'dense-csrell'),
    'mlj_s3_a7_tight': (EVAL_TABLES | {'episodes', 'updates'}, 1, (), 'dense-csrell'),
    'mlj_s3_a7_cert': ({'cert'}, 0, (), 'dense-csrell'),
    'mlj_s3_a7_witness': ({'runs', 'bands', 'registry'}, 0, ('_witness.json',), 'dense-csrell'),
    'mlj_s3_a7_describe': ({'describe', 'steps'}, 0, (), 'dense-csrell'),
    'mlj_s3_analysis_a6': ({'contrasts'}, 0, (), 'dense'),
    'mlj_s3_analysis_a7': ({'contrasts'}, 0, (), 'dense-csrell'),
}
OPTIONAL_TN = ('bands_tn', 'targets_tn')

_STATE = {'mode': None, 'ever_accel': False}


# ───────────────────────────── oracle ─────────────────────────────
def s3_oracle_id(mode=None):
    mode = mode or _STATE['mode']
    if mode == 'dense':
        return P.oracle_id('dense')
    if mode == 'dense-csrell':
        return 'dense-csrell:' + P.sha256_json({'protocol_oracle_id': P.oracle_id('dense'),
                                                'accelerator': F.accelerator_source()})[:20]
    raise ValueError(f'unknown Stage 3 oracle mode {mode!r}')


def expected_functions(mode):
    return {'clustering': CM.clustering_coefficient,
            'avg_path_length': F.avg_path_length_exact if mode == 'dense-csrell' else F.ORIG_ELL,
            'modularity': P.modularity_strict, 'spectral_gap': P.spectral_gap_dense,
            'assortativity': P.assortativity_strict}


def init_oracle(mode, _allow_switch=False):
    """Install the Stage 3 oracle. Must be the first call of every entry point. Returns the S3 oracle id."""
    if mode not in MODES:
        raise ValueError(f'Stage 3 oracle mode must be one of {MODES}')
    if mode == 'dense' and _STATE['ever_accel'] and not _allow_switch:
        raise RuntimeError('this process installed the accelerated ℓ oracle; A6 (dense) must run in a separate process')
    P.set_oracle('dense')                     # restores λ2 / Q / r only — the ℓ entry is handled here
    CM.METRIC_FUNCTIONS['avg_path_length'] = F.avg_path_length_exact if mode == 'dense-csrell' else F.ORIG_ELL
    if mode == 'dense-csrell':
        _STATE['ever_accel'] = True
    elif not F.nx_apl_is_original():
        raise RuntimeError('networkx.average_shortest_path_length is patched in a dense (A6) process')
    _STATE['mode'] = mode
    require_s3_oracle(mode)
    return s3_oracle_id(mode)


def current_mode():
    return _STATE['mode']


def require_s3_oracle(mode=None):
    """Guard: protocol oracle 'dense' and the five METRIC_FUNCTIONS entries are exactly the expected objects."""
    if _STATE['mode'] is None:
        raise RuntimeError('Stage 3 oracle not initialised; call common.init_oracle(mode) first')
    if mode is not None and _STATE['mode'] != mode:
        raise RuntimeError(f'Stage 3 oracle {_STATE["mode"]} installed, {mode} required')
    if P.ORACLE_MODE != 'dense':
        raise RuntimeError(f'protocol oracle {P.ORACLE_MODE} installed; Stage 3 requires dense')
    for k, f in expected_functions(_STATE['mode']).items():
        if CM.METRIC_FUNCTIONS.get(k) is not f:
            raise RuntimeError(f'METRIC_FUNCTIONS[{k!r}] is not the expected {_STATE["mode"]} function')
    if _STATE['mode'] == 'dense' and not F.nx_apl_is_original():
        raise RuntimeError('networkx APL patched under the dense (A6) oracle')
    return _STATE['mode']


def kind_mode(kind):
    return SCHEMAS[kind][3]


# ───────────────────────────── provenance ─────────────────────────────
PRODUCER_MODULES = ('__init__.py', 'a6_select.py', 'a7_cells.py', 'a7_feas.py', 'a7_imitation.py', 'common.py',
                    'dmgg_b.py', 'fastell.py', 'gfn.py', 'regimes.py', 'registry.py', 'rollout_s3.py', 'samplers_b.py')
_DIGEST = {}


def source_digest():
    """Producer digest: sha256 over PRODUCER_MODULES (name + bytes, sorted). Cached per process."""
    if 'v' not in _DIGEST:
        h = hashlib.sha256()
        for name in sorted(PRODUCER_MODULES):
            h.update(name.encode()); h.update(b'\0'); h.update((PKG / name).read_bytes()); h.update(b'\0')
        _DIGEST['v'] = h.hexdigest()
    return _DIGEST['v']


REUSED_FILES = ('mlj_ops/witness_v2.py', 'mlj_ops/dense_entry.py', 'mlj_ops/constructive_v2.py', 'mlj_stage2/analysis.py')


def reused_digests():
    """Digests of the reused code that CODE_VERSION does not cover (review M5): the Stage 1 source digest
    (mlj/stage1/*.py: imitation, witness proposal, a2bank, runner), the Stage 2 producer digest (cells, splits) and
    the sha256 of each REUSED_FILES entry (mlj_ops, mlj_stage2/analysis.py). CODE_VERSION already covers poc/,
    direction0-4/, src/, direction5/*.py and direction5/mlj/*.py (legacy trainers, chdgn)."""
    if 'reused' not in _DIGEST:
        from mlj.stage1 import common as S1
        _DIGEST['reused'] = {'stage1_source': S1.source_digest(), 'stage2_source': C2.source_digest(),
                             'reused_sha': {f: hashlib.sha256((D5 / f).read_bytes()).hexdigest() for f in REUSED_FILES}}
    return _DIGEST['reused']


def fingerprint(kind_or_mode='current', **parts):
    """kind_or_mode: a Stage 3 kind (its fixed mode), 'oracle-free', or 'current' (installed mode)."""
    require_s3_oracle()
    if kind_or_mode in SCHEMAS:
        m = kind_mode(kind_or_mode)
        sid = 'oracle-free' if m is None else s3_oracle_id(m)
        if m is not None and m != _STATE['mode']:
            raise RuntimeError(f'{kind_or_mode} requires the {m} oracle (installed {_STATE["mode"]})')
    elif kind_or_mode == 'oracle-free':
        sid = 'oracle-free'
    else:
        sid = s3_oracle_id()
    return P.fingerprint(stage3_source=source_digest(), code=P.code_version(), oracle_id=P.oracle_id(),
                         s3_oracle_id=sid, reused=reused_digests(), **parts)


def bundle_s3_id(kind):
    m = kind_mode(kind)
    return 'oracle-free' if m is None else s3_oracle_id(m)


# ───────────────────────────── guards ─────────────────────────────
def check_prefix(prefix, smoke=False):
    name = Path(prefix).name
    if '_r_' not in name or TAG_PREFIX not in name:
        raise ValueError(f'output prefix {name!r} must contain "_r_" and "{TAG_PREFIX}" (pull filter contract)')
    if smoke and SMOKE_TAG not in name:
        raise ValueError(f'smoke output prefix must contain "{SMOKE_TAG}"')
    if not smoke and SMOKE_TAG in name:
        raise ValueError('smoke prefix used without --smoke')


def guard_smoke(seeds, targets, horizon, smoke, prefix=None):
    """Smokes: dev seeds 19000..19009 only, <=3 targets, every horizon <=10, smoke prefix. Dev seeds outside smoke
    are allowed only for pilot artifacts (prefix containing '_pilot')."""
    if prefix is not None:
        check_prefix(prefix, smoke)
    seeds = [seeds] if isinstance(seeds, int) else list(seeds)
    if smoke:
        if any(s not in DEV_SEEDS for s in seeds) or targets > 3 or horizon > 10:
            raise ValueError('smoke requires dev seeds 19000..19009, <=3 targets, T<=10 and an r_mlj_s3_smoke prefix')
    elif any(s in DEV_SEEDS for s in seeds) and (prefix is None or '_pilot' not in Path(prefix).name):
        raise ValueError('dev seeds 19000..19009 are reserved for smokes and pilot artifacts')


# ───────────────────────────── bundles ─────────────────────────────
def contract(kind, tables, models, inputs, prefix):
    if kind not in SCHEMAS:
        raise ValueError(f'unknown Stage 3 kind {kind}')
    required, nmodels, sidecars, _ = SCHEMAS[kind]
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
    """Reserve the request identity before any sidecar write; return the bundle path when a COMPLETE bundle of the same
    request exists (skip). Another request under the same prefix or unowned partial artifacts are refused."""
    prefix = Path(prefix)
    bp = Path(str(prefix) + '_bundle.json'); rp = _request_path(prefix)
    identity = fingerprint(kind, kind=kind, config=jsonable(config))
    if rp.exists():
        if json.loads(rp.read_text()).get('identity') != identity:
            raise ValueError(f'{prefix.name}: request identity conflict; choose a new output prefix')
    elif bp.exists() or any(prefix.parent.glob(prefix.name + '_*')):
        raise ValueError(f'{prefix.name}: unowned artifacts without a request identity; choose a new output prefix')
    if bp.exists():
        try:
            validate_bundle(bp, kind)
        except (ValueError, OSError, KeyError, RuntimeError, json.JSONDecodeError):
            pass
        else:
            return bp
    prefix.parent.mkdir(parents=True, exist_ok=True)
    P.atomic_write_text(rp, json.dumps({'kind': kind, 'config': jsonable(config), 'identity': identity,
                                        'attempt_id': P.ATTEMPT_ID, 'stage3_source': source_digest(),
                                        'S3_ORACLE_ID': bundle_s3_id(kind)}, indent=1))
    return None


def is_complete(prefix, kind):
    bp = Path(str(prefix) + '_bundle.json')
    if not bp.exists():
        return False
    try:
        validate_bundle(bp, kind)
        return True
    except (ValueError, OSError, KeyError, RuntimeError, json.JSONDecodeError):
        return False


def write_artifacts(prefix, kind, config, tables, *, extra_files=(), checkpoints=(), metadata=None):
    """Stamp every table, write the manifest, then the bundle (LAST) with the sha256 of every file; validate."""
    require_s3_oracle(kind_mode(kind))
    prefix = Path(prefix); check_prefix(prefix, smoke=SMOKE_TAG in prefix.name)
    contract(kind, tables, checkpoints, extra_files, prefix)
    rp = _request_path(prefix)
    identity = fingerprint(kind, kind=kind, config=jsonable(config))
    if not rp.exists() or json.loads(rp.read_text()).get('identity') != identity:
        raise ValueError(f'{prefix.name}: write_artifacts without a matching preflight request identity')
    bp = Path(str(prefix) + '_bundle.json'); mp = Path(str(prefix) + '_manifest.json')
    rel = lambda p: os.path.relpath(Path(p), bp.parent)
    models = {rel(p): P.file_sha256(p) for p in checkpoints}
    inputs = {rel(p): P.file_sha256(p) for p in extra_files}
    fp = fingerprint(kind, kind=kind, config=jsonable(config), models=models, inputs=inputs)
    sid = bundle_s3_id(kind)
    files = []
    for suffix, table in tables.items():
        if not suffix.replace('_', '').isalnum():
            raise ValueError(f'invalid table suffix {suffix!r}')
        df = pd.DataFrame(table).copy()
        df['CODE_VERSION'] = P.code_version(); df['ORACLE_ID'] = P.oracle_id(); df['S3_ORACLE_ID'] = sid
        df['stage3_source'] = source_digest()
        p = Path(f'{prefix}_{suffix}.csv'); P.atomic_to_csv(P.stamp(df, fp), p); files.append(p)
    manifest = {'kind': kind, 'config': jsonable(config), 'metadata': jsonable(metadata or {}), 'fingerprint': fp,
                'identity': identity, 'attempt_id': P.ATTEMPT_ID, 'stage3_source': source_digest(),
                'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(), 'S3_ORACLE_ID': sid,
                'tables': sorted(tables), 'models': models, 'inputs': inputs, 'threads': P.thread_info(),
                'env': P.env_versions()}
    P.atomic_write_text(mp, json.dumps(manifest, indent=1))
    files += [mp, rp] + [Path(p) for p in extra_files] + [Path(p) for p in checkpoints]
    P.write_bundle(bp, fp, list(dict.fromkeys(files)),
                   {'stage3_source': source_digest(), 'S3_ORACLE_ID': sid, 'models': models,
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
    require_s3_oracle()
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
        raise ValueError(f'{path.name}: not a Stage 3 bundle ({kind}); use external()')
    m = kind_mode(kind)
    if m is not None and m != _STATE['mode']:
        raise ValueError(f'{path.name}: {kind} bundles are validated under the {m} oracle (installed {_STATE["mode"]})')
    mf = b.get('manifest')
    if not mf or mf not in b['files']:
        raise ValueError(f'{path.name}: manifest not linked')
    manifest = json.loads((path.parent / mf).read_text())
    for field in ('kind', 'attempt_id', 'CODE_VERSION', 'ORACLE_ID', 'S3_ORACLE_ID', 'stage3_source', 'fingerprint'):
        if manifest.get(field) != b.get(field):
            raise ValueError(f'{path.name}: manifest/bundle {field} mismatch')
    if b.get('CODE_VERSION') != P.code_version() or b.get('ORACLE_ID') != P.oracle_id():
        raise ValueError(f'{path.name}: CODE_VERSION/ORACLE_ID provenance mismatch')
    if b.get('S3_ORACLE_ID') != bundle_s3_id(kind):
        raise ValueError(f'{path.name}: Stage 3 oracle id mismatch')
    if b.get('stage3_source') != source_digest():
        raise ValueError(f'{path.name}: Stage 3 source digest mismatch')
    recomputed = fingerprint(kind, kind=kind, config=manifest.get('config'), models=manifest.get('models', {}),
                             inputs=manifest.get('inputs', {}))
    if recomputed != b['fingerprint']:
        raise ValueError(f'{path.name}: manifest fingerprint does not recompute (resealed manifest?)')
    if fingerprint(kind, kind=kind, config=manifest.get('config')) != manifest.get('identity'):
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
        frame = pd.read_csv(path.parent / name, low_memory=False)
        need = {'fingerprint', 'attempt_id', 'CODE_VERSION', 'ORACLE_ID', 'S3_ORACLE_ID', 'stage3_source'}
        if not need <= set(frame.columns):
            raise ValueError(f'{path.name}: unstamped table {t}')
        if not frame.empty and (not frame.fingerprint.eq(b['fingerprint']).all()
                                or not frame.attempt_id.eq(b['attempt_id']).all()
                                or not frame.S3_ORACLE_ID.eq(b['S3_ORACLE_ID']).all()):
            raise ValueError(f'{path.name}: table {t} identity mismatch')
    for name in manifest.get('inputs', {}):
        if name.endswith('_bundle.json'):
            validate_any(path.parent / name, _seen)
    return b


def validate_any(path, _seen=None):
    """Stage 3 / Stage 2 / Stage 0-1 bundle, each with its own validator."""
    kind = json.loads(Path(path).read_text()).get('kind', '')
    if kind.startswith('mlj_s3_'):
        return validate_bundle(path, None, _seen)
    if kind.startswith('mlj_s2_'):
        return C2.validate_bundle(path)
    return external(path)


def external(path, expected_kind=None):
    """Stage 0/1 bundle with the UNMODIFIED Stage 1 validator (recursive, provenance, model linkage)."""
    require_s3_oracle()
    from mlj.stage1 import common as S1
    return S1.validate_bundle(Path(path), expected_kind)


# ───────────────────────────── checkpoints ─────────────────────────────
CKPT_FIELDS = {'state_dict', 'method', 'cfg', 'train_meta', 'train_bank', 'train_fingerprint', 'train_cost',
               'CODE_VERSION', 'ORACLE_ID', 'S3_ORACLE_ID', 'stage3_source'}


def train_fingerprint(train_meta, model_cfg, train_bank):
    return fingerprint('current', train_meta=jsonable(train_meta), model_cfg=jsonable(model_cfg), train_bank=train_bank)


def save_checkpoint(path, *, state_dict, method, cfg, train_meta, train_bank, train_cost, extra=None, **more):
    tfp = train_fingerprint(train_meta, cfg, train_bank)
    blob = {'state_dict': {k: v.detach().cpu() for k, v in state_dict.items()}, 'method': method, 'cfg': jsonable(cfg),
            'train_meta': jsonable(train_meta), 'train_bank': train_bank, 'train_fingerprint': tfp,
            'train_cost': jsonable(train_cost), 'extra': jsonable(extra or {}), 'seed': train_meta.get('seed'),
            'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(), 'S3_ORACLE_ID': s3_oracle_id(),
            'stage3_source': source_digest(), **more}
    P.atomic_torch_save(blob, path)
    return blob


def load_checkpoint_blob(path, expected_method=None, expected_seed=None):
    """Stage 3 checkpoint: provenance fields (incl. the installed S3 oracle id) + recomputed training fingerprint."""
    require_s3_oracle()
    ck = P.torch_load(path)
    if not CKPT_FIELDS <= set(ck):
        raise ValueError(f'{Path(path).name}: missing checkpoint fields {sorted(CKPT_FIELDS - set(ck))}')
    if ck['CODE_VERSION'] != P.code_version() or ck['ORACLE_ID'] != P.oracle_id() or \
            ck['S3_ORACLE_ID'] != s3_oracle_id() or ck['stage3_source'] != source_digest():
        raise ValueError(f'{Path(path).name}: checkpoint provenance mismatch')
    if ck['train_meta'].get('method') != ck['method']:
        raise ValueError(f'{Path(path).name}: checkpoint method differs from train_meta')
    if train_fingerprint(ck['train_meta'], ck['cfg'], ck['train_bank']) != ck['train_fingerprint']:
        raise ValueError(f'{Path(path).name}: training fingerprint does not recompute')
    if expected_method is not None and ck['method'] != expected_method:
        raise ValueError(f'{Path(path).name}: method {ck["method"]} != {expected_method}')
    if expected_seed is not None and ck['train_meta'].get('seed') != expected_seed:
        raise ValueError(f'{Path(path).name}: training seed {ck["train_meta"].get("seed")} != {expected_seed}')
    return ck


def g0_connected(entry):
    return bool(nx.is_connected(P.graph_from_record(entry['graph'])))
