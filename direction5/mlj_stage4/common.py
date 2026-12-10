"""Stage 4 provenance, oracle / generator guards and validated artifact bundles (plan §2.0, §3.1, §3.3, §8).

* ``init(mode, gen)`` is the FIRST call of every entry point: it installs the oracle (``dense`` for the benchmark-cell
  experiments, ``dense-csrell`` for `fam` via ``mlj_stage3.common.init_oracle``; ``eigsh`` only for the Protocol A
  rerun `orc`(b)) and the candidate generator (``gen_law.install``; one generator per process).
* ``source_digest()`` hashes the PRODUCER modules. Every fingerprint binds: Stage 4 producer digest, CODE_VERSION,
  protocol oracle id, Stage 4 oracle id, generator id, Stage 1 source digest, Stage 2 and Stage 3 producer digests and
  the sha256 of the reused files CODE_VERSION does not hash (``REUSED_FILES``). ``analysis.py``, ``report.py``,
  ``queue.py``, ``pilot.py``, ``deploy_check.py`` and ``tests/`` are outside the digest and record ``file_digest()`` of
  their own module.
* The fingerprint is computed from the bundle's recorded (mode, gen), not from the installed state, so a registry or
  analysis process can validate bundles of every mode. Producers still write only under their own mode / generator
  (``write_artifacts`` checks the installed state).
* Bundle contract (as Stage 2/3, own implementation): ``preflight`` reserves the request identity before any sidecar
  and returns the bundle path when a COMPLETE bundle of the same request exists (skip); partial artifacts of the same
  request are regenerated; another request under the same prefix is refused. Tables are stamped; the manifest is
  written; the bundle is written LAST with the sha256 of every file. Validation recomputes the fingerprint and
  validates linked input bundles with their own validators.
* Prefixes contain ``_r_`` and ``r_mlj_s4_`` (pull filter). Generator `both` artifacts must carry ``_both_`` or
  ``_dec_`` in the prefix and `one` artifacts must not carry ``_both_`` (frozen fingerprints have no generator id).
* Dev seeds 19100-19109 are allowed only under smoke (``r_mlj_s4_smoke``) or pilot (``_pilot``) prefixes; recipe
  overrides are allowed only there.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from mlj import protocol as P
from mlj_stage2 import common as C2
from mlj_stage3 import common as C3            # init_oracle / require_s3_oracle / s3_oracle_id only (plan §3.1)
from mlj_stage4 import gen_law as GL

PKG = Path(__file__).resolve().parent
D5 = PKG.parent
TAG_PREFIX = 'r_mlj_s4_'
SMOKE_TAG = 'r_mlj_s4_smoke'
ROOT = 'results/mlj_s4_r_mlj_s4'
BANK_ROOT = 'results'
DEV_SEEDS = range(19100, 19110)
MODES = ('dense', 'dense-csrell', 'eigsh')
BOOT_SEED = 20261119
N_BOOT = 10000
jsonable, int_strict, timing_row = C2.jsonable, C2.int_strict, C2.timing_row

EVAL_TABLES = {'bands', 'targets', 'traj', 'timing'}
# kind -> (required tables, #checkpoints or None = any, required sidecar suffixes)
SCHEMAS = {
    'mlj_s4_seedreg': ({'seeds', 'checks', 'slots'}, 0, ('_seedreg.json',)),
    'mlj_s4_arm': (EVAL_TABLES, None, ()),
    'mlj_s4_collect': ({'states', 'timing'}, 0, ('_data.pkl.gz',)),
    'mlj_s4_excluded': ({'failure'}, 0, ()),
    'mlj_s4_cert': ({'cert'}, 0, ()),
    'mlj_s4_witness': ({'runs', 'bands', 'registry'}, 0, ('_witness.json',)),
    'mlj_s4_describe': ({'describe', 'targets'}, 0, ()),
    'mlj_s4_tdim': ({'tdim', 'corr'}, 0, ()),
    'mlj_s4_cost': ({'arms', 'targets', 'timing', 'selfcheck'}, 0, ()),
    'mlj_s4_orca': ({'graphs', 'summary'}, 0, ()),
    'mlj_s4_orcb_bank': ({'entries'}, 0, ()),
    'mlj_s4_rean': ({'index'}, 0, ()),
    'mlj_s4_analysis': ({'contrasts'}, 0, ()),
    'mlj_s4_pilot': ({'checks'}, 0, ()),
}
ORACLE_FREE = {'mlj_s4_seedreg', 'mlj_s4_rean', 'mlj_s4_analysis', 'mlj_s4_pilot', 'mlj_s4_tdim'}

_STATE = {'mode': None}


# ───────────────────────────── oracle / generator ─────────────────────────────
def init(mode, gen='one'):
    """Install oracle `mode` and candidate generator `gen`. Returns (S4 oracle id, generator id)."""
    if mode not in MODES:
        raise ValueError(f'Stage 4 oracle mode must be one of {MODES}')
    if _STATE['mode'] is not None and _STATE['mode'] != mode:
        raise RuntimeError(f'oracle {_STATE["mode"]} already installed; {mode} needs a separate process')
    if mode == 'eigsh':
        P.set_oracle('eigsh')
    else:
        C3.init_oracle(mode)
    _STATE['mode'] = mode
    GL.install(gen)
    require(mode, gen)
    return s4_oracle_id(mode), gen


def current_mode():
    return _STATE['mode']


def current_gen():
    return GL.installed()


def require(mode=None, gen=None):
    if _STATE['mode'] is None:
        raise RuntimeError('Stage 4 not initialised; call common.init(mode, gen) first')
    if mode is not None and _STATE['mode'] != mode:
        raise RuntimeError(f'Stage 4 oracle {_STATE["mode"]} installed, {mode} required')
    if _STATE['mode'] == 'eigsh':
        if P.ORACLE_MODE != 'eigsh':
            raise RuntimeError(f'protocol oracle {P.ORACLE_MODE} installed, eigsh required')
    else:
        C3.require_s3_oracle(_STATE['mode'])
    GL.require(gen)
    return _STATE['mode'], GL.installed()


def protocol_mode(mode):
    return 'eigsh' if mode == 'eigsh' else 'dense'


def s4_oracle_id(mode=None):
    mode = mode or _STATE['mode']
    if mode == 'oracle-free':
        return 'oracle-free'
    if mode == 'eigsh':
        return P.oracle_id('eigsh')
    return C3.s3_oracle_id(mode)                # 'dense' -> P.oracle_id('dense'); 'dense-csrell' -> S3_ORACLE_ID


# ───────────────────────────── provenance ─────────────────────────────
PRODUCER_MODULES = ('__init__.py', 'arms.py', 'banks.py', 'bud_bank.py', 'bud_run.py', 'common.py', 'cost_batch.py',
                    'fam_bank.py', 'fam_feas.py', 'fam_run.py', 'families.py', 'gen_decide.py', 'gen_law.py',
                    'gen_run.py', 'head_s4p.py', 'orc_audit.py', 'proto_a.py', 'reanalysis.py', 'registry.py',
                    'screen_verify.py', 'starts.py', 'tdim.py')
REUSED_FILES = ('mlj_ops/witness_v2.py', 'mlj_ops/dense_entry.py', 'mlj_ops/constructive_v2.py',
                'mlj_poolfeas/bounds.py', 'mlj_stage2/analysis.py', 'mlj_stage3/fastell.py', 'mlj_stage3/common.py')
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
    return hashlib.sha256(Path(module_file).read_bytes()).hexdigest()


def reused_digests():
    if 'reused' not in _DIGEST:
        from mlj.stage1 import common as S1
        _DIGEST['reused'] = {'stage1_source': S1.source_digest(), 'stage2_source': C2.source_digest(),
                             'stage3_source': C3.source_digest(),
                             'reused_sha': {f: hashlib.sha256((D5 / f).read_bytes()).hexdigest() for f in REUSED_FILES}}
    return _DIGEST['reused']


def fingerprint(mode, gen, **parts):
    """mode: a Stage 4 oracle mode or 'oracle-free'; gen: 'one' | 'both' | 'gen-free'. Independent of the installed
    state (recomputable by a registry / analysis process)."""
    if mode not in MODES + ('oracle-free',) or gen not in GL.GENS + ('gen-free',):
        raise ValueError(f'bad fingerprint identity ({mode}, {gen})')
    oid = 'oracle-free' if mode == 'oracle-free' else P.oracle_id(protocol_mode(mode))
    return P.fingerprint(stage4_source=source_digest(), code=P.code_version(), oracle_id=oid,
                         s4_oracle_id=s4_oracle_id(mode), gen=gen, reused=reused_digests(), **parts)


def identity_of(kind):
    """(mode, gen) under which `kind` is written by this process."""
    if kind in ORACLE_FREE:
        return 'oracle-free', 'gen-free'
    require()
    return _STATE['mode'], GL.installed()


def resolve_gen(arg):
    """'one' | 'both' | '@<decision json>' -> (gen id, decision file sha256 or '')."""
    if arg in GL.GENS:
        return arg, ''
    if isinstance(arg, str) and arg.startswith('@'):
        p = Path(arg[1:])
        d = json.loads(p.read_text())
        from mlj_stage4 import gen_decide as GD
        if d.get('verdict') not in GL.GENS or d.get('rule') != GD.RULE or d.get('n_seeds') != len(GD.SEEDS):
            raise ValueError(f'{p}: not a D-GEN decision file of the current rule over {len(GD.SEEDS)} seeds')
        return d['verdict'], P.file_sha256(p)
    raise ValueError(f'--gen must be one | both | @decision.json, got {arg!r}')


# ───────────────────────────── guards ─────────────────────────────
def is_pilot(prefix):
    return '_pilot' in Path(prefix).name


def is_smoke(prefix):
    return SMOKE_TAG in Path(prefix).name


def relaxed(prefix):
    """Smoke and pilot artifacts may override the fixed recipe (dev seeds only)."""
    return is_smoke(prefix) or is_pilot(prefix)


def check_prefix(prefix, gen=None):
    name = Path(prefix).name
    if '_r_' not in name or TAG_PREFIX not in name:
        raise ValueError(f'output prefix {name!r} must contain "_r_" and "{TAG_PREFIX}" (pull filter contract)')
    if gen == 'both' and not ('_both_' in name or '_dec_' in name or name.endswith('_both')):
        raise ValueError(f'{name!r}: generator both requires "_both_" (or "_dec_") in the prefix')
    if gen == 'one' and '_both_' in name:
        raise ValueError(f'{name!r}: a "_both_" prefix cannot hold generator one artifacts')


def guard(seeds, prefix, gen=None):
    """Prefix contract + dev-seed rule. Returns True when the run is relaxed (smoke / pilot)."""
    check_prefix(prefix, gen)
    seeds = [seeds] if isinstance(seeds, (int, np.integer)) else list(seeds)
    dev = [s for s in seeds if s in DEV_SEEDS]
    rel = relaxed(prefix)
    if rel and len(dev) != len(seeds):
        raise ValueError('smoke / pilot artifacts use dev seeds 19100-19109 only')
    if dev and not rel:
        raise ValueError('dev seeds 19100-19109 are reserved for smoke / pilot artifacts')
    return rel


def fixed(prefix, **pairs):
    """Recipe values fixed by the plan: name=(value, required). Overrides only in smoke / pilot runs."""
    if relaxed(prefix):
        return
    bad = {k: v for k, v in pairs.items() if v[0] != v[1]}
    if bad:
        raise ValueError(f'fixed recipe violated outside smoke / pilot: {bad}')


def assert_no_leak(eval_entries, train_entries, what=''):
    """No evaluation target may appear in a training / tuning set (entry digest, G0 hash or target vector)."""
    ev_d = {e['entry_digest'] for e in eval_entries}; ev_t = {P.tkey(e['target']) for e in eval_entries}
    bad = [(e['split'], e['seed'], e['target_id']) for e in train_entries
           if e['entry_digest'] in ev_d or P.tkey(e['target']) in ev_t]
    if bad:
        raise RuntimeError(f'evaluation target leaked into the training set {what}: {bad[:5]}')
    return True


def assert_unique_ids(entries, what=''):
    ids = [e['target_id'] for e in entries]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise RuntimeError(f'target_id not unique inside the training set {what}: {dup[:10]}')
    return True


# ───────────────────────────── bundles ─────────────────────────────
def contract(kind, tables, models, inputs, prefix):
    if kind not in SCHEMAS:
        raise ValueError(f'unknown Stage 4 kind {kind}')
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
    """Reserve the request identity; return the bundle path when a COMPLETE bundle of the same request exists."""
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
                                        'attempt_id': P.ATTEMPT_ID, 'stage4_source': source_digest(),
                                        'oracle_mode': mode, 'gen': gen}, indent=1))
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
    """Stamp every table, write the manifest, then the bundle (LAST) with the sha256 of every file; validate."""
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
        df['stage4_source'] = source_digest()
        p = Path(f'{prefix}_{suffix}.csv'); P.atomic_to_csv(P.stamp(df, fp), p); files.append(p)
    manifest = {'kind': kind, 'config': jsonable(config), 'metadata': jsonable(metadata or {}), 'fingerprint': fp,
                'identity': identity, 'attempt_id': P.ATTEMPT_ID, 'stage4_source': source_digest(),
                'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(), 'S4_ORACLE_ID': sid,
                'oracle_mode': mode, 'gen': gen, 'reused': reused_digests(), 'gen_stats': GL.stats(),
                'tables': sorted(tables), 'models': models, 'inputs': inputs, 'threads': P.thread_info(),
                'env': P.env_versions()}
    P.atomic_write_text(mp, json.dumps(manifest, indent=1))
    files += [mp, rp] + [Path(p) for p in extra_files] + [Path(p) for p in checkpoints]
    P.write_bundle(bp, fp, list(dict.fromkeys(files)),
                   {'stage4_source': source_digest(), 'S4_ORACLE_ID': sid, 'oracle_mode': mode, 'gen': gen,
                    'models': models, 'model_id': next(iter(models.values())) if len(models) == 1 else ''},
                   kind=kind, manifest=mp)
    validate_bundle(bp, kind)
    return bp


def read_manifest(bp):
    bp = Path(bp); b = json.loads(bp.read_text())
    return b, json.loads((bp.parent / b['manifest']).read_text())


def validate_bundle(path, expected_kind=None, _seen=None, links=True):
    """Refuse incomplete, changed, unstamped, resealed or foreign-provenance bundles. Returns the bundle dict."""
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
        raise ValueError(f'{path.name}: not a Stage 4 bundle ({kind})')
    mf = b.get('manifest')
    if not mf or mf not in b['files']:
        raise ValueError(f'{path.name}: manifest not linked')
    manifest = json.loads((path.parent / mf).read_text())
    for field in ('kind', 'attempt_id', 'CODE_VERSION', 'S4_ORACLE_ID', 'stage4_source', 'fingerprint',
                  'oracle_mode', 'gen'):
        if manifest.get(field) != b.get(field):
            raise ValueError(f'{path.name}: manifest/bundle {field} mismatch')
    mode, gen = b.get('oracle_mode'), b.get('gen')
    if (kind in ORACLE_FREE) != (mode == 'oracle-free'):
        raise ValueError(f'{path.name}: oracle mode {mode} inconsistent with kind {kind}')
    if b.get('CODE_VERSION') != P.code_version():
        raise ValueError(f'{path.name}: CODE_VERSION provenance mismatch')
    if b.get('S4_ORACLE_ID') != s4_oracle_id(mode):
        raise ValueError(f'{path.name}: Stage 4 oracle id mismatch')
    if b.get('stage4_source') != source_digest():
        raise ValueError(f'{path.name}: Stage 4 source digest mismatch')
    if manifest.get('reused') != reused_digests():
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
        need = {'fingerprint', 'attempt_id', 'CODE_VERSION', 'S4_ORACLE_ID', 'stage4_source', 'gen'}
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
    """Stage 4 / Stage 3 / Stage 2 / Stage 0-1 bundle, each with its own validator (the older validators need the
    dense protocol oracle; under another installed oracle the linked bundle is checked for completeness only)."""
    kind = json.loads(Path(path).read_text()).get('kind', '')
    if kind.startswith('mlj_s4_'):
        return validate_bundle(path, None, _seen)
    if P.ORACLE_MODE != 'dense':
        st, b = P.bundle_status(path)
        if st != 'complete':
            raise ValueError(f'{Path(path).name}: {st}')
        return b
    if kind.startswith('mlj_s3_'):
        if C3.current_mode() is None:
            C3.init_oracle('dense')
        st, b = P.bundle_status(path)
        if st != 'complete':
            raise ValueError(f'{Path(path).name}: {st}')
        return b if C3.kind_mode(kind) not in (None, C3.current_mode()) else C3.validate_bundle(path, None)
    if kind.startswith('mlj_s2_'):
        return C2.validate_bundle(path)
    from mlj.stage1 import common as S1
    return S1.validate_bundle(Path(path), None)


# ───────────────────────────── checkpoints ─────────────────────────────
CKPT_FIELDS = {'state_dict', 'method', 'cfg', 'train_meta', 'train_bank', 'train_fingerprint', 'train_cost',
               'CODE_VERSION', 'S4_ORACLE_ID', 'oracle_mode', 'gen', 'stage4_source'}


def train_fingerprint(mode, gen, train_meta, model_cfg, train_bank):
    return fingerprint(mode, gen, train_meta=jsonable(train_meta), model_cfg=jsonable(model_cfg),
                       train_bank=train_bank)


def save_checkpoint(path, *, state_dict, method, cfg, train_meta, train_bank, train_cost, extra=None, **more):
    mode, gen = require()
    tfp = train_fingerprint(mode, gen, train_meta, cfg, train_bank)
    blob = {'state_dict': {k: v.detach().cpu() for k, v in state_dict.items()}, 'method': method, 'cfg': jsonable(cfg),
            'train_meta': jsonable(train_meta), 'train_bank': train_bank, 'train_fingerprint': tfp,
            'train_cost': jsonable(train_cost), 'extra': jsonable(extra or {}), 'seed': train_meta.get('seed'),
            'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(), 'S4_ORACLE_ID': s4_oracle_id(mode),
            'oracle_mode': mode, 'gen': gen, 'stage4_source': source_digest(), 'gen_stats': GL.stats(), **more}
    P.atomic_torch_save(blob, path)
    return blob


def load_checkpoint_blob(path, expected_method=None, expected_seed=None, any_gen=False):
    """Stage 4 checkpoint: provenance (installed oracle; installed generator unless any_gen) + recomputed training
    fingerprint."""
    mode, gen = require()
    ck = P.torch_load(path)
    if not CKPT_FIELDS <= set(ck):
        raise ValueError(f'{Path(path).name}: missing checkpoint fields {sorted(CKPT_FIELDS - set(ck))}')
    if ck['CODE_VERSION'] != P.code_version() or ck['stage4_source'] != source_digest() or \
            ck['oracle_mode'] != mode or ck['S4_ORACLE_ID'] != s4_oracle_id(mode):
        raise ValueError(f'{Path(path).name}: checkpoint provenance mismatch')
    if not any_gen and ck['gen'] != gen:
        raise ValueError(f'{Path(path).name}: checkpoint trained under generator {ck["gen"]}, installed {gen}')
    if ck['train_meta'].get('method') != ck['method']:
        raise ValueError(f'{Path(path).name}: checkpoint method differs from train_meta')
    if train_fingerprint(ck['oracle_mode'], ck['gen'], ck['train_meta'], ck['cfg'], ck['train_bank']) != \
            ck['train_fingerprint']:
        raise ValueError(f'{Path(path).name}: training fingerprint does not recompute')
    if expected_method is not None and ck['method'] != expected_method:
        raise ValueError(f'{Path(path).name}: method {ck["method"]} != {expected_method}')
    if expected_seed is not None and ck['train_meta'].get('seed') != expected_seed:
        raise ValueError(f'{Path(path).name}: training seed {ck["train_meta"].get("seed")} != {expected_seed}')
    return ck


def g0_connected(entry):
    import networkx as nx
    return bool(nx.is_connected(P.graph_from_record(entry['graph'])))


def w0(entry):
    return max(abs(float(x)) for x in entry['res0_at_build'])


def max_rss_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
