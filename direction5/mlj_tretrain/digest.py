"""TR_DIGEST: sha256 over the package modules (sorted *.py outside tests/, name + NUL + bytes + NUL). Stdlib only.
deploy_check.py re-implements the same algorithm (it runs as a stand-alone script); a unit test asserts equality.
The package is outside mlj.provenance.source_files() and outside mlj/stage1, so CODE_VERSION and the Stage 1 source
digest do not change when it is pushed; TR_DIGEST is recorded in everything this package writes."""
from __future__ import annotations

import hashlib
from pathlib import Path

PKG = Path(__file__).resolve().parent


def module_files(pkg=PKG):
    return sorted(p for p in Path(pkg).glob('*.py'))


def tr_digest(pkg=PKG):
    h = hashlib.sha256()
    for p in module_files(pkg):
        h.update(p.name.encode()); h.update(b'\0'); h.update(p.read_bytes()); h.update(b'\0')
    return h.hexdigest()
