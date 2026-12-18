from __future__ import annotations

import contextlib
import fcntl
import json
import time
from pathlib import Path

from mlj_stage4 import common as C

P = C.P
FAM_DESIGN = 's4-fam-v1'


def bank_file(bank_dir, seed, split):
    return P.bank_file(seed, split, bank_dir, 'dense')


def side_file(bf):
    return Path(str(bf)[:-len('.json')] + '_s4.json')


@contextlib.contextmanager
def locked(bf):
    bf = Path(bf); bf.parent.mkdir(parents=True, exist_ok=True)
    with open(bf.with_suffix('.lock'), 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        yield


def side_digest(side):
    return P.sha256_json({k: v for k, v in side.items() if k != 'digest'})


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
                     'stage4_source': C.source_digest(), 'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
                     'build_sessions': sessions or [], **(meta_extra or {})}}
    P.atomic_write_text(bf, json.dumps(bank))
    side = {**side_body, 'split': split, 'seed': seed, 'S4_ORACLE_ID': C.s4_oracle_id(),
            'oracle_mode': C.current_mode(), 'stage4_source': C.source_digest(), 'order': order}
    side['digest'] = side_digest(side)
    P.atomic_write_text(sp, json.dumps(side, indent=1))
    return side


def check_side(side, bank, seed, split, where):
    if side.get('digest') != side_digest(side):
        raise ValueError(f'{where}: Stage 4 sidecar digest mismatch')
    if (side.get('split'), side.get('seed')) != (split, seed):
        raise ValueError(f'{where}: sidecar belongs to {side.get("split")}/seed{side.get("seed")}')
    if side.get('S4_ORACLE_ID') != C.s4_oracle_id():
        raise ValueError(f'{where}: bank built under oracle {side.get("S4_ORACLE_ID")}, installed {C.s4_oracle_id()}')
    if side.get('order') != [e['entry_digest'] for e in sorted(bank['entries'], key=lambda e: e['target_id'])]:
        raise ValueError(f'{where}: sidecar does not bind the stored entries')


def check_entry(e, seed, split, where):
    P.validate_entry(e, where, bank_file_entry=(e.get('rng_design') == P.BANK_RNG_DESIGN))
    if e['split'] != split or e['seed'] != seed:
        raise ValueError(f'{where}: entry split/seed mismatch')
    if e['warm_seed'] != P.derived_seed(split, seed, e['target_id'], 'warm') or \
            e['target_seed_derived'] != P.derived_seed(split, seed, e['target_id'], 'target'):
        raise ValueError(f'{where}: t{e["target_id"]} derived seeds do not match (split, seed, target_id)')


def load(bank_dir, seed, split, expect=None):
    C.require()
    bf = bank_file(bank_dir, seed, split); sp = side_file(bf)
    where = f'{Path(bank_dir).name}/{split}/seed{seed}'
    if not bf.exists() or not sp.exists():
        raise FileNotFoundError(f'{bf} (or its Stage 4 sidecar) missing')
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


def first_eligible(slots, n):
    el, drawn = [], []
    for s in slots:
        if len(el) == n:
            break
        drawn.append(s['target_id'])
        if s['status'] == 'built' and s['eligible']:
            el.append(s['target_id'])
    return {'eligible_ids': el, 'n_drawn': len(drawn), 'rejected_ids': [t for t in drawn if t not in el],
            'n_requested': n, 'exhausted': len(el) < n, 'excluded': len(el) == 0}


def digests(entries):
    return P.bank_digests(entries)


def files_sha(bank_dir, seeds, splits):
    out = {}
    for s in seeds:
        for sp in splits:
            f = P.bank_file(s, sp, bank_dir, 'dense')
            if f.exists():
                out[f.name] = P.file_sha256(f)
    return out
