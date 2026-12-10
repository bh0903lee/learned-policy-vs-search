"""Stage 5 provenance, prefix / kind contract, validated artifact bundles and the memory wait (plan §3, §10-2, §10-6).

* Oracle / generator installation is Stage 4's (``mlj_stage4.common.init`` is called unmodified; one oracle and one
  generator per process). Trainers, evaluators and checkpoints are Stage 4's (``mlj_stage4.arms``), so checkpoints
  carry Stage 4 provenance and are validated by ``mlj_stage4.common.load_checkpoint_blob``.
* Stage 5 bundles: kinds ``mlj_s5_*``; prefixes contain ``_r_`` and ``r_mlj_s5_`` (pull filter); generator `one` only.
  ``preflight`` / ``write_artifacts`` / ``validate_bundle`` are COPIES of the Stage 4 functions (mlj_stage4/common.py,
  see PROVENANCE.json) with the Stage 5 kinds and tag; the fingerprint is Stage 4's fingerprint plus the Stage 5
  producer digest (``stage5_source``). Stage 4 modules are never patched.
* Dev seeds 19100-19109 only under ``r_mlj_s5_smoke`` or ``_pilot`` prefixes (recipe overrides allowed there only).
* ``mem_wait`` (plan §10-6): before training, wait until MemAvailable minus the remaining growth of the Stage 5 jobs
  already holding a reservation on this host is >= need x 1.3, at most 24 h; the wait is recorded in the bundle.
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

P = C4.P
GL = C4.GL
PKG = Path(__file__).resolve().parent
D5 = PKG.parent
TAG_PREFIX = 'r_mlj_s5_'
SMOKE_TAG = 'r_mlj_s5_smoke'
ROOT = 'results/mlj_s5_r_mlj_s5'
BANK_ROOT = 'results'
DEV_SEEDS = range(19100, 19110)
BOOT_SEED, N_BOOT = C4.BOOT_SEED, C4.N_BOOT
jsonable, timing_row = C4.jsonable, C4.timing_row
init, require, current_mode, s4_oracle_id = C4.init, C4.require, C4.current_mode, C4.s4_oracle_id
assert_no_leak, assert_unique_ids, w0, max_rss_mb = C4.assert_no_leak, C4.assert_unique_ids, C4.w0, C4.max_rss_mb

EVAL_TABLES = {'bands', 'targets', 'traj', 'timing'}
SCHEMAS = {
    'mlj_s5_seedreg': ({'seeds', 'checks', 'slots'}, 0, ('_seedreg.json',)),
    'mlj_s5_arm': (EVAL_TABLES, None, ()),
    'mlj_s5_collect': ({'states', 'timing'}, 0, ('_data.pkl.gz',)),
    'mlj_s5_excluded': ({'failure'}, 0, ()),
    'mlj_s5_diag': ({'ranking', 'thresholds', 'pairs', 'transitions', 'noise', 'bestofk', 'signcheck', 'timing'}, 0, ()),
    'mlj_s5_replay': ({'steps', 'summary', 'timing'}, 0, ()),
    'mlj_s5_analysis': ({'contrasts'}, 0, ()),
}
ORACLE_FREE = {'mlj_s5_seedreg', 'mlj_s5_analysis'}
PRODUCER_MODULES = ('__init__.py', 'common.py', 'registry.py', 'banks.py', 's5_bank.py', 's5_run.py', 'famb_run.py', 'diag.py',
                    'grid_run.py', 'real_run.py')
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
    """Stage 4 fingerprint (Stage 4 producer digest, CODE_VERSION, oracle ids, generator, reused digests) + the Stage 5
    producer digest. Independent of the installed state."""
    return C4.fingerprint(mode, gen, stage5_source=source_digest(), **parts)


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
                                        'attempt_id': P.ATTEMPT_ID, 'stage5_source': source_digest(),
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
        df['stage4_source'] = C4.source_digest(); df['stage5_source'] = source_digest()
        p = Path(f'{prefix}_{suffix}.csv'); P.atomic_to_csv(P.stamp(df, fp), p); files.append(p)
    manifest = {'kind': kind, 'config': jsonable(config), 'metadata': jsonable(metadata or {}), 'fingerprint': fp,
                'identity': identity, 'attempt_id': P.ATTEMPT_ID, 'stage5_source': source_digest(),
                'stage4_source': C4.source_digest(), 'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(),
                'S4_ORACLE_ID': sid, 'oracle_mode': mode, 'gen': gen, 'reused': C4.reused_digests(),
                'gen_stats': GL.stats(), 'tables': sorted(tables), 'models': models, 'inputs': inputs,
                'threads': P.thread_info(), 'env': P.env_versions()}
    P.atomic_write_text(mp, json.dumps(manifest, indent=1))
    files += [mp, rp] + [Path(p) for p in extra_files] + [Path(p) for p in checkpoints]
    P.write_bundle(bp, fp, list(dict.fromkeys(files)),
                   {'stage5_source': source_digest(), 'stage4_source': C4.source_digest(), 'S4_ORACLE_ID': sid,
                    'oracle_mode': mode, 'gen': gen, 'models': models,
                    'model_id': next(iter(models.values())) if len(models) == 1 else ''},
                   kind=kind, manifest=mp)
    validate_bundle(bp, kind)
    return bp


def read_manifest(bp):
    bp = Path(bp); b = json.loads(bp.read_text())
    return b, json.loads((bp.parent / b['manifest']).read_text())


def validate_bundle(path, expected_kind=None, _seen=None, links=True):
    """Refuse incomplete, changed, unstamped, resealed or foreign-provenance Stage 5 bundles."""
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
        raise ValueError(f'{path.name}: not a Stage 5 bundle ({kind})')
    mf = b.get('manifest')
    if not mf or mf not in b['files']:
        raise ValueError(f'{path.name}: manifest not linked')
    manifest = json.loads((path.parent / mf).read_text())
    for field in ('kind', 'attempt_id', 'CODE_VERSION', 'S4_ORACLE_ID', 'stage4_source', 'stage5_source',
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
    if b.get('stage4_source') != C4.source_digest() or b.get('stage5_source') != source_digest():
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
        need = {'fingerprint', 'attempt_id', 'CODE_VERSION', 'S4_ORACLE_ID', 'stage4_source', 'stage5_source', 'gen'}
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
    if kind.startswith('mlj_s5_'):
        return validate_bundle(path, None, _seen)
    return C4.validate_any(path, _seen)


# ───────────────────────────── exclusions (copied from mlj_stage4.arms, Stage 5 kind) ─────────────────────────────
def excluded_prefix(prefix):
    return str(prefix) + '_excluded'


def is_excluded(prefix):
    return is_complete(excluded_prefix(prefix), 'mlj_s5_excluded')


def write_excluded(prefix, config, reason, diagnostics):
    ep = excluded_prefix(prefix)
    cfg = {'arm_config': config, 'reason': reason}
    if preflight(ep, 'mlj_s5_excluded', cfg):
        return Path(ep + '_bundle.json')
    print(f'[excluded] {Path(str(prefix)).name}: {reason}')
    return write_artifacts(ep, 'mlj_s5_excluded', cfg,
                           {'failure': pd.DataFrame([{'reason': reason, 'diagnostics': str(jsonable(diagnostics))}])},
                           metadata={'excluded': True, 'reason': reason, 'diagnostics': diagnostics})


# ───────────────────────────── memory wait (plan §10-6) ─────────────────────────────
# Peak training RSS (GB) per arm: tight DAgger from the Stage 4 slope (0.123 MB / label; D4 8.1 GB at 60,000 labels)
# -> D8 ~16 GB, D16 ~30 GB; famb D4 (56 targets) ~70,000 labels ~ 10 GB (+ margin); the other arms measured < 1.5 GB
# at D16 (bud_analysis_diagnostics) and are given a small allowance.
# The two dagger values carry the 15 % margin of plan §10-6 / review 6 (16 x 1.15, 30 x 1.15); mem_wait adds x 1.3.
MEM_NEED_GB = {('dagger_tight', 8): 18.4, ('dagger_tight', 16): 34.5, ('dagger_tight', 4): 9.0, ('famb', 4): 12.0,
               ('value_fiedler', 64): 3.0, ('value_fiedler', 32): 2.0, ('value_fiedler', 16): 1.5, ('ppo', 64): 1.5,
               ('ppo', 32): 1.2, ('ppo', 16): 1.0, ('ppo', 4): 1.0, ('S4', 16): 2.0}
MEM_FACTOR = 1.3
MEM_MAX_WAIT_S = 7 * 24 * 3600      # fix verification 1: 7 days (the static lane budget keeps our own heads inside the
                                    # host's memory, so a wait is only for other users); queue timeouts include it
MEM_HOST_FRAC = 0.6                 # shared servers: our reservations x 1.3 <= 0.6 x MemTotal (user rule 11-26)
MEM_SMALL_GB = 3.0                  # jobs needing <= 3 GB may backfill: only BIG tickets ahead count against them
MEM_POLL_S = 60


class MemoryWaitTimeout(RuntimeError):
    pass


def mem_need_gb(learner, mult):
    return MEM_NEED_GB.get((learner, int(mult) if float(mult) >= 1 else mult), 1.0)


def mem_total_gb(meminfo='/proc/meminfo'):
    for line in Path(meminfo).read_text().splitlines():
        if line.startswith('MemTotal:'):
            return int(line.split()[1]) / 2 ** 20
    raise RuntimeError(f'{meminfo}: no MemTotal line')


def mem_available_gb(meminfo='/proc/meminfo'):
    for line in Path(meminfo).read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 2 ** 20
    raise RuntimeError(f'{meminfo}: no MemAvailable line')


def _rss_gb(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 2 ** 20
    except OSError:
        return None
    return 0.0


def _proc_start(pid):
    """Start time of a process (clock ticks since boot, /proc/<pid>/stat field 22) or None: with the pid it identifies
    a process uniquely (review minor: a reused pid must not keep a dead job's reservation alive)."""
    try:
        return int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _alive(pid, start=None, proc_start=_proc_start):
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return start is None or proc_start(pid) == start


def reservation_dir():
    """Host-local directory (default under /tmp, which is per host also on the NAS nodes)."""
    return Path(os.environ.get('S5_MEMRES_DIR', f'/tmp/r1_s5_memres_{os.getuid()}'))


def _live(rdir, pattern, host, alive):
    out = []
    for f in sorted(Path(rdir).glob(pattern)):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if r.get('host') != host:
            continue
        if not alive(r['pid'], r.get('start')):
            try:
                f.unlink()
            except OSError:
                pass
            continue
        out.append(r)
    return out


def reserved_growth_gb(rdir, host, rss_of=_rss_gb, alive=_alive):
    """Sum over live reservations of this host of max(0, need - current RSS): memory those jobs may still take."""
    live = _live(rdir, 'res_*.json', host, alive)
    return sum(max(0.0, float(r['need_gb']) - (rss_of(r['pid']) or 0.0)) for r in live), live


def mem_wait(need_gb, what='', *, priority=50, factor=MEM_FACTOR, max_wait_s=MEM_MAX_WAIT_S, poll_s=MEM_POLL_S,
             avail=mem_available_gb, rdir=None, host=None, sleep=time.sleep, clock=time.time, pid=None,
             rss_of=_rss_gb, alive=_alive, proc_start=_proc_start, mem_total=None):
    """Block until avail() - remaining growth of the live Stage 5 reservations on this host - the needs of the waiting
    jobs AHEAD of this one >= factor x need_gb; then write this process's reservation (removed at exit / when the
    process is gone). Waiting jobs hold a TICKET ordered by (priority, registration time): a job of lower priority
    (larger number, the queue convention) may not take memory that a waiting higher-priority job needs (review 4).
    Returns the record for the bundle. Raises MemoryWaitTimeout after max_wait_s (the job fails; its retry waits
    again; the queue timeout includes the maximum wait)."""
    import fcntl
    rdir = Path(rdir or reservation_dir()); rdir.mkdir(parents=True, exist_ok=True)
    host = host or socket.gethostname(); pid = pid or os.getpid(); start = proc_start(pid)
    t0 = clock(); polls = 0; first = None
    ticket = rdir / f'wait_{host}_{pid}_{start}.json'
    P.atomic_write_text(ticket, json.dumps({'host': host, 'pid': pid, 'start': start, 'need_gb': need_gb, 'what': what,
                                            'priority': int(priority), 't_reg': float(clock())}))
    mine = (int(priority), float(json.loads(ticket.read_text())['t_reg']), pid)
    try:
        while True:
            with open(rdir / '.lock', 'w') as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                grow, live = reserved_growth_gb(rdir, host, rss_of, alive)
                waiting = [t for t in _live(rdir, 'wait_*.json', host, alive) if t['pid'] != pid]
                ahead = sum(float(t['need_gb']) for t in waiting if (int(t['priority']), float(t['t_reg']), t['pid']) < mine
                            and (need_gb > MEM_SMALL_GB or float(t['need_gb']) > MEM_SMALL_GB))
                a = float(avail()); first = a if first is None else first
                free = a - grow - ahead
                ours = sum(float(r['need_gb']) for r in live)
                total = float(mem_total()) if mem_total else mem_total_gb()
                if free >= factor * need_gb and factor * (ours + need_gb) <= MEM_HOST_FRAC * total + 1e-9:
                    res = rdir / f'res_{host}_{pid}_{start}.json'
                    P.atomic_write_text(res, json.dumps({'host': host, 'pid': pid, 'start': start, 'need_gb': need_gb,
                                                         'what': what, 'priority': int(priority),
                                                         'since': time.strftime('%Y-%m-%d %H:%M:%S')}))
                    ticket.unlink()
                    rec = {'need_gb': need_gb, 'factor': factor, 'priority': int(priority),
                           'mem_available_gb_first': round(first, 2), 'mem_available_gb_start': round(a, 2),
                           'reserved_growth_gb': round(grow, 2), 'waiting_ahead_gb': round(ahead, 2),
                           'n_live_reservations': len(live), 'wait_s': round(clock() - t0, 1), 'polls': polls,
                           'host': host, 'reservation': str(res)}
                    break
            if clock() - t0 >= max_wait_s:
                raise MemoryWaitTimeout(f'{what}: MemAvailable {a:.1f} GB - reserved {grow:.1f} GB - ahead {ahead:.1f} GB '
                                        f'< {factor} x {need_gb} GB for {max_wait_s / 3600:.1f} h')
            polls += 1
            if polls == 1 or polls % 60 == 0:
                print(f'[mem_wait] {what}: free {free:.1f} GB < {factor * need_gb:.1f} GB; waiting', flush=True)
            sleep(poll_s)
    finally:
        if ticket.exists():
            ticket.unlink()
    import atexit
    atexit.register(lambda p=res: p.unlink() if p.exists() else None)
    return rec


def release(rec):
    p = Path(rec.get('reservation', ''))
    if rec.get('reservation') and p.exists():
        p.unlink()
