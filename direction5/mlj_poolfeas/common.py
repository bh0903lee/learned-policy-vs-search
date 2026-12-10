"""Pool feasibility (PF) common: paths, constants, provenance, oracle guard and sealed JSON artifacts.

Plan (binding): journal_MLJ/실험계획_poolfeas_1113.md ("개정 1113" section first); review
journal_MLJ/review_실험계획_poolfeas_1113.md. Only imports existing code; nothing under mlj/, mlj_ops/, mlj_stage2/,
mlj_stage3/ or direction5/exp_d5_*.py is modified.

* PRODUCER digest ``source_digest()`` hashes PRODUCER_MODULES (name + bytes, sorted). It enters every fingerprint
  together with the CODE_VERSION (mlj.protocol.code_version: poc/, src/, direction0-4/, direction5/*.py, mlj/*.py),
  the protocol ORACLE_ID and ``reused_digests()`` (sha256 of the reused files CODE_VERSION does not cover:
  mlj_ops/witness_v2.py, mlj/stage1/witness.py, mlj/cert_recompute.py) and the sha256 of the pool inputs.
* Oracle: the Stage 1/2 dense oracle (P.set_oracle('dense')); ``require_dense()`` checks the installed functions.
* Artifacts: one JSON per job, written atomically, ``{"kind", "config", "identity", "fingerprint", "provenance",
  "payload"}``; ``identity`` = fingerprint(kind, config) (request identity), ``fingerprint`` additionally binds the
  payload sha256. ``load_artifact`` recomputes both; a mismatch (other code / oracle / inputs / edited payload) raises.
  A job whose artifact already exists with the same identity and validates is skipped (idempotent retries).
* Names: every result path contains '_r_' (remote_sync pull filter): results/mlj_pf_r_mlj_pf_<phase>_t<idx>[_c<r>].json,
  bank results/g0bank_r_mlj_pf/g0bank_r_mlj_pf_t<idx>.json; smoke tag r_mlj_pf_smoke. Smoke names also contain '_r_'
  (the pull filter would fetch them), so smokes are written ONLY under a temporary --root, never under results/.
* Oracles: the original denominators (unreached = raw w_best > u) were scored by the legacy oracle (eigsh lambda_2);
  every PF quantity (bank metrics, witness, replay) uses the dense oracle. Outputs record this in 'oracle_note'.
* Freeze: CODE_VERSION (direction5/*.py, mlj/*.py, poc/, src/, ...) is in every fingerprint, so NO push of those files
  may happen while PF jobs run; otherwise finished bank/chain artifacts no longer validate and later jobs fail.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
D5 = PKG.parent
if str(D5) not in sys.path:
    sys.path.insert(0, str(D5))

from mlj import protocol as P  # noqa: E402

base = P.base
CM = P.CM
KEYS = P.KEYS
BANDS = P.BANDS
BAND_U = {b: float(b[1:]) for b in BANDS}
TOL = {k: float(base.TOL[k]) for k in KEYS}

RES = D5 / 'results'
POOL_CSV = RES / 'exp_d5_51_pool_B_b.csv'          # full-precision targets read by exp_d5_51 (build_pool)
RAW_CSV = RES / 'exp_d5_51_b_raw.csv'              # original ladder outcome (w_best; legacy oracle; W_STOP 0.4)
LOCAL_OUT = D5 / 'journal_MLJ' / 'poolfeas_local_1113'
DEGSEQ_MANIFEST = LOCAL_OUT / 'degseq_747.json'     # local Stage-1 degree sequences (shipped; remote re-derives)
SAMPLE_JSON = LOCAL_OUT / 'pf_sample.json'          # fixed stratified sample (shipped)
BOUNDS_CSV = LOCAL_OUT / 'bounds_747.csv'           # B1/B2/certificate per target (shipped; re-derived by analysis)

TAG = 'r_mlj_pf'
SMOKE_TAG = 'r_mlj_pf_smoke'
BANK_DIRNAME = 'g0bank_r_mlj_pf'

PF_SEED = 61000            # witness `seed` argument == bank entry 'seed' (witness_v2.rescore requires equality)
WARM_SEED = 0              # legacy warm-start seed of exp_d5_51 (env.reset(0)); Stage 1 is a function of it
BUDGET = 20000             # per chain (witness_v2 definition: 1 + pilot + post-pilot valid proposals)
CHAINS = (0, 1, 2)         # witness_v2.RUNS = SA restarts 0, 1, 2
SPLIT = 'pf'
RNG_DESIGN = 'pf-seed0-v1'  # NOT 'mixed-v1' -> P.validate_entry skips the mixed-v1 derived-seed check (review MINOR 7)
MAX_ATTEMPTS = 5           # Stage 2-6 repeats until a connected G0 (Stage 1 never re-run/re-seeded); then Stage-1 fallback
REPORT_BANDS = (1.0, 0.4, 0.1)
ORACLE_NOTE = ('denominators (unreached = exp_d5_51 raw w_best > u) were scored by the legacy oracle (eigsh lambda_2); '
               'witness search, replay and bank metrics use the dense oracle (re-scored under the benchmark dense oracle)')

PRODUCER_MODULES = ('__init__.py', 'common.py', 'degseq.py', 'bank.py', 'bounds.py', 'registry.py', 'witness.py')
# analysis.py, owndeg.py, queue.py, deploy_check.py and tests/ are OUTSIDE the producer digest (an analysis fix must not
# invalidate finished witness runs); their artifacts record the sha256 of their own module.
REUSED_FILES = ('mlj_ops/witness_v2.py', 'mlj/stage1/witness.py', 'mlj/cert_recompute.py', 'exp_d5_51_certpartition.py')
_CACHE = {}


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source_digest():
    if 'src' not in _CACHE:
        h = hashlib.sha256()
        for name in sorted(PRODUCER_MODULES):
            h.update(name.encode()); h.update(b'\0'); h.update((PKG / name).read_bytes()); h.update(b'\0')
        _CACHE['src'] = h.hexdigest()
    return _CACHE['src']


def reused_digests():
    if 'reused' not in _CACHE:
        _CACHE['reused'] = {f: sha256_file(D5 / f) for f in REUSED_FILES}
    return _CACHE['reused']


def input_digests():
    if 'inputs' not in _CACHE:
        _CACHE['inputs'] = {p.name: sha256_file(p) for p in (POOL_CSV, RAW_CSV)}
    return _CACHE['inputs']


def env_versions():
    import networkx as nx, numpy as np, scipy
    return {'python': sys.version.split()[0], 'networkx': nx.__version__, 'numpy': np.__version__,
            'scipy': scipy.__version__}


# ───────────────────────────── oracle ─────────────────────────────
def init_oracle():
    P.set_oracle('dense')
    return require_dense()


def require_dense():
    if P.ORACLE_MODE != 'dense':
        raise RuntimeError(f'PF requires the dense oracle (installed {P.ORACLE_MODE})')
    exp = {'spectral_gap': P.spectral_gap_dense, 'modularity': P.modularity_strict,
           'assortativity': P.assortativity_strict}
    for k, f in exp.items():
        if CM.METRIC_FUNCTIONS.get(k) is not f:
            raise RuntimeError(f'METRIC_FUNCTIONS[{k}] is not the dense-oracle function')
    if CM.METRIC_FUNCTIONS.get('avg_path_length') is not CM.avg_path_length:
        raise RuntimeError('avg_path_length replaced (PF uses the original exact networkx APL)')
    return P.oracle_id()


# ───────────────────────────── pool ─────────────────────────────
def load_pool():
    """747 rows in idx order: source, label, full-precision targets (pool CSV) + original ladder outcome (raw CSV)."""
    import pandas as pd
    pool = pd.read_csv(POOL_CSV)
    raw = pd.read_csv(RAW_CSV).sort_values('idx').reset_index(drop=True)
    if len(pool) != 747 or len(raw) != 747 or list(raw.idx) != list(range(747)):
        raise ValueError('pool/raw size or idx mismatch')
    if list(pool.label.astype(str)) != list(raw.label.astype(str)) or list(pool.source) != list(raw.source):
        raise ValueError('pool CSV and raw CSV disagree on label/source order')
    for k in KEYS:                              # raw stores round(t, 5)
        if (abs(pool[k] - raw[k]) > 5.0001e-6).any():      # half-way cases may round either way
            raise ValueError(f'raw {k} is not round(pool {k}, 5)')
    out = pool.copy()
    out.insert(0, 'idx', range(747))
    out['w_best_ladder'] = raw.w_best.values
    out['binding_ladder'] = raw.binding.values
    return out


def target_of(row):
    return {k: float(row[k]) for k in KEYS}


STRATUM = {'ws': 'WS', 'mix3': 'mix', 'uniform': 'uniform', 'real': 'real', 'certfire': 'certfire'}


# ───────────────────────────── artifacts ─────────────────────────────
def jsonable(obj):
    def d(o):
        if hasattr(o, 'item'):
            return o.item()
        if hasattr(o, 'tolist'):
            return o.tolist()
        return str(o)
    return json.loads(json.dumps(obj, default=d))


def sha256_json(obj):
    return hashlib.sha256(json.dumps(jsonable(obj), sort_keys=True).encode()).hexdigest()


def fingerprint(kind, config, payload_sha=None, oracle=True):
    parts = {'kind': kind, 'config': jsonable(config), 'pf_source': source_digest(), 'code': P.code_version(),
             'reused': reused_digests(), 'inputs': input_digests(),
             'oracle_id': P.oracle_id() if oracle else 'oracle-free'}
    if payload_sha is not None:
        parts['payload_sha256'] = payload_sha
    return sha256_json(parts)


def check_name(path, smoke=False):
    name = Path(path).name
    if '_r_' not in name or (SMOKE_TAG in name) != bool(smoke) or (TAG not in name and BANK_DIRNAME not in str(path)):
        raise ValueError(f'{name}: PF artifact names must contain "_r_" and "{TAG}" (smoke: "{SMOKE_TAG}")')


def write_artifact(path, kind, config, payload, smoke=False, oracle=True):
    path = Path(path); check_name(path, smoke)
    if oracle:
        require_dense()
    ps = sha256_json(payload)
    art = {'kind': kind, 'config': jsonable(config), 'identity': fingerprint(kind, config, oracle=oracle),
           'fingerprint': fingerprint(kind, config, ps, oracle=oracle), 'payload_sha256': ps,
           'provenance': {'pf_source': source_digest(), 'CODE_VERSION': P.code_version(),
                          'ORACLE_ID': P.oracle_id() if oracle else 'oracle-free', 'reused': reused_digests(),
                          'inputs': input_digests(), 'env': env_versions(), 'attempt_id': P.ATTEMPT_ID,
                          'written': time.strftime('%Y-%m-%d %H:%M:%S')},
           'payload': jsonable(payload)}
    path.parent.mkdir(parents=True, exist_ok=True)
    P.atomic_write_text(path, json.dumps(art))
    load_artifact(path, kind)
    return path


def load_artifact(path, kind=None, config=None, oracle=True):
    art = json.loads(Path(path).read_text())
    if kind is not None and art.get('kind') != kind:
        raise ValueError(f'{Path(path).name}: kind {art.get("kind")} != {kind}')
    if config is not None and jsonable(config) != art['config']:
        raise ValueError(f'{Path(path).name}: config differs from the request')
    if sha256_json(art['payload']) != art['payload_sha256']:
        raise ValueError(f'{Path(path).name}: payload edited')
    if fingerprint(art['kind'], art['config'], oracle=oracle) != art['identity']:
        raise ValueError(f'{Path(path).name}: identity does not recompute (code/oracle/inputs changed)')
    if fingerprint(art['kind'], art['config'], art['payload_sha256'], oracle=oracle) != art['fingerprint']:
        raise ValueError(f'{Path(path).name}: fingerprint does not recompute')
    return art


def done_or_none(path, kind, config, oracle=True):
    """Idempotency: return the artifact when a valid one of the SAME request exists; refuse a different request."""
    path = Path(path)
    if not path.exists():
        return None
    art = json.loads(path.read_text())
    if art.get('identity') != fingerprint(kind, config, oracle=oracle):
        raise ValueError(f'{path.name}: exists with another request identity; refusing to overwrite')
    return load_artifact(path, kind, config, oracle=oracle)


def bank_path(idx, root=RES, smoke=False):
    tag = SMOKE_TAG if smoke else TAG
    return Path(root) / BANK_DIRNAME / f'g0bank_{tag}_t{idx}.json'


def job_path(phase, idx, chain=None, root=RES, smoke=False):
    tag = SMOKE_TAG if smoke else TAG
    c = '' if chain is None else f'_c{chain}'
    return Path(root) / f'mlj_pf_{tag}_{phase}_t{idx}{c}.json'


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


