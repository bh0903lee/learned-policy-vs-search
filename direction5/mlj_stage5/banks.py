"""Stage 5 bank files: protocol entry format + a Stage 5 sidecar. COPY of mlj_stage4/banks.py (write / read_raw /
check_side / load; see PROVENANCE.json) with the sidecar suffix ``_s5.json`` and the Stage 5 producer digest.
Pure helpers (locking, eligibility summary, entry checks, file sha256) are imported from mlj_stage4.banks.

One file per (bank dir, seed, split): ``<dir>/g0bank_r_mlj_seed<S>_<split>_dense.json`` + ``..._dense_s5.json``
(rule, one record per drawn slot, eligible-id summary, ordered entry digests, digest over all of it).
Loading NEVER builds and validates every entry, the sidecar digest and its binding to the stored entries.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from mlj_stage4 import banks as B4
from mlj_stage5 import common as C

P = C.P
locked, first_eligible, check_entry, files_sha, digests = B4.locked, B4.first_eligible, B4.check_entry, B4.files_sha, B4.digests
side_digest = B4.side_digest
FAM_DESIGN = B4.FAM_DESIGN


def bank_file(bank_dir, seed, split):
    return P.bank_file(seed, split, bank_dir, 'dense')


def side_file(bf):
    return Path(str(bf)[:-len('.json')] + '_s5.json')


def read_raw(bank_dir, seed, split):
    bf = bank_file(bank_dir, seed, split); sp = side_file(bf)
    bank = json.loads(bf.read_text()) if bf.exists() else {'meta': {}, 'entries': []}
    side = json.loads(sp.read_text()) if sp.exists() else None
    return bank, side


def write(bank_dir, seed, split, have, side_body, meta_extra=None, sessions=None):
    C.require()
    bf = bank_file(bank_dir, seed, split); sp = side_file(bf)
    order = [have[i]['entry_digest'] for i in sorted(have)]
    bank = {'entries': [have[i] for i in sorted(have)],
            'meta': {'seed': seed, 'split': split, 'oracle': P.ORACLE_MODE, 'oracle_id': P.oracle_id(),
                     'S4_ORACLE_ID': C.s4_oracle_id(), 'oracle_mode': C.current_mode(),
                     'root_entropy': hex(P.BANK_ROOT_ENTROPY), 'CODE_VERSION': P.code_version(),
                     'stage5_source': C.source_digest(), 'stage4_source': C.C4.source_digest(),
                     'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'build_sessions': sessions or [],
                     **(meta_extra or {})}}
    P.atomic_write_text(bf, json.dumps(bank))
    side = {**side_body, 'split': split, 'seed': seed, 'S4_ORACLE_ID': C.s4_oracle_id(),
            'oracle_mode': C.current_mode(), 'stage5_source': C.source_digest(), 'order': order}
    side['digest'] = side_digest(side)
    P.atomic_write_text(sp, json.dumps(side, indent=1))
    return side


def check_side(side, bank, seed, split, where):
    if side.get('digest') != side_digest(side):
        raise ValueError(f'{where}: Stage 5 sidecar digest mismatch')
    if (side.get('split'), side.get('seed')) != (split, seed):
        raise ValueError(f'{where}: sidecar belongs to {side.get("split")}/seed{side.get("seed")}')
    if side.get('S4_ORACLE_ID') != C.s4_oracle_id():
        raise ValueError(f'{where}: bank built under oracle {side.get("S4_ORACLE_ID")}, installed {C.s4_oracle_id()}')
    if side.get('order') != [e['entry_digest'] for e in sorted(bank['entries'], key=lambda e: e['target_id'])]:
        raise ValueError(f'{where}: sidecar does not bind the stored entries')


def load(bank_dir, seed, split, expect=None):
    """Validated ({target_id: entry}, sidecar). The stored producer digest is recorded, not required (a bank built by
    an earlier Stage 5 digest stays readable; its content is fixed by the entry digests)."""
    C.require()
    bf = bank_file(bank_dir, seed, split); sp = side_file(bf)
    where = f'{Path(bank_dir).name}/{split}/seed{seed}'
    if not bf.exists() or not sp.exists():
        raise FileNotFoundError(f'{bf} (or its Stage 5 sidecar) missing')
    bank = json.loads(bf.read_text()); P._check_bank_oracle(bank, bf)
    side = json.loads(sp.read_text()); check_side(side, bank, seed, split, where)
    for k, v in (expect or {}).items():
        if side.get(k) != v:
            raise ValueError(f'{where}: sidecar {k} = {side.get(k)!r}, expected {v!r}')
    by = {}
    for e in bank['entries']:
        check_entry(e, seed, split, where)
        by[e['target_id']] = e
    for s in side['slots']:
        if s['status'] == 'built' and s.get('entry_digest') != by[s['target_id']]['entry_digest']:
            raise ValueError(f'{where}: slot record of t{s["target_id"]} does not match its entry')
    return by, side


def content_key(side):
    """Machine-independent content of a bank (reproducibility test): entry digests in order and the slot records
    without timing fields."""
    keep = ('target_id', 'slot', 'status', 'eligible', 'entry_digest', 'family', 'target_digest')
    return {'order': side['order'], 'rule': side.get('rule') or side.get('rules'),
            'slots': [{k: s.get(k) for k in keep if k in s} for s in side['slots']]}
