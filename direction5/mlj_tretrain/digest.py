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
