#!/usr/bin/env python
"""Run an analysis script on the released files, without the bundle checks that only the original runs can pass.

The study analyses refuse a run whose bundle lists a file that is missing (trajectories and checkpoints are not in the
release) or whose recorded source hash differs from the running code (comments and messages were shortened for publication).
This wrapper keeps the check that can be made here: every file that a bundle lists and that is present must have the
recorded sha256, otherwise the run stops. The exceptions are the seed registries in which local paths were replaced for
the release (see README); these are only reported. Absent files are counted. The analysis itself is unchanged.

Usage, from direction5/:
    python ../scripts/release_run.py paper_autofill/derive_exact_signs_s5.py --parts sat c61
"""
import atexit
import fnmatch
import importlib
import json
import multiprocessing as mp
import os
import runpy
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.getcwd())

SEEN = set()
REDACTED = ('*_seedreg_*', 'mlj_s1_r_mlj_s1_registry.json', 'mlj_s1_r_mlj_s1_p1_registry.json')
LOG = tempfile.NamedTemporaryFile('w', prefix='release_run_', suffix='.log', delete=False).name


def note(kind, names):
    with open(LOG, 'a') as f:
        f.write(''.join(f'{kind}\t{n}\n' for n in names))


def check(path, kind=None):
    from mlj import protocol as P
    path = Path(path)
    b = json.loads(path.read_text())
    if kind is not None and b.get('kind') != kind:
        raise ValueError(f'{path.name}: kind {b.get("kind")} != {kind}')
    if path.resolve() not in SEEN:
        SEEN.add(path.resolve())
        note('bundle', [path.name])
        for name, digest in b.get('files', {}).items():
            f = path.parent / name
            if not f.exists():
                note('absent', [name])
            elif P.file_sha256(f) != digest:
                if not any(fnmatch.fnmatch(f.name, r) for r in REDACTED):
                    raise ValueError(f'{path.name}: {name} differs from its recorded sha256')
                note('redacted', [name])
    return b


def validate(path, expected_kind=None, *args, **kwargs):
    return check(path, expected_kind)


def bundle_status(path, fp=None, kind=None, required=None):
    if not Path(path).exists():
        return 'missing', None
    b = check(path, kind)
    return ('fingerprint_mismatch' if fp is not None and b.get('fingerprint') != fp else 'complete'), b


def report(pid=os.getpid()):
    if os.getpid() != pid:
        return
    rows = set(Path(LOG).read_text().splitlines())
    os.unlink(LOG)
    n = {k: sum(r.startswith(k + '\t') for r in rows) for k in ('bundle', 'absent', 'redacted')}
    if n['bundle']:
        print(f'[release_run] {n["bundle"]} bundles read; every listed file that is present has the recorded sha256, except '
              f'{n["redacted"]} redacted seed registries; listed files not in the release: {n["absent"]}', file=sys.stderr)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    import mlj.protocol as P
    P.bundle_status = bundle_status
    for pkg in ('mlj.stage1', 'mlj_stage2', 'mlj_stage3', 'mlj_stage4', 'mlj_stage5', 'mlj_stage5x', 'mlj_stage6'):
        m = importlib.import_module(pkg + '.common')
        for f in ('validate_bundle', 'validate_any', 'external_bundle'):
            if hasattr(m, f):
                setattr(m, f, validate)
    fork = mp.get_context('fork')
    mp.get_context = lambda method=None: fork
    atexit.register(report)
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, str(Path(script).resolve().parent))
    runpy.run_path(script, run_name='__main__')


if __name__ == '__main__':
    main()
