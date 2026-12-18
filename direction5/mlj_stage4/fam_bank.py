"""Build the start-graph banks of the target-family study."""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import networkx as nx

from mlj_stage4 import banks as B
from mlj_stage4 import common as C
from mlj_stage4 import families as FAM
from mlj_stage4 import registry as REG
from mlj_stage4 import starts as ST

P = C.P
ORACLE_MODE = 'dense-csrell'
SPLITS = ('s4feval', 's4ftrain', 's4fa2train')
N_EVAL, MAX_EVAL = 8, 12
N_TRAIN, N_TRAIN_ALONE = 2, 12
A2_W0_GT = 1.0
ALONE_FAMILIES = ('holme_kim', 'sbm')


def bank_dir(bank_root, start, suffix=''):
    return Path(bank_root) / f'g0bank_r_mlj_s4_fam_{start}{suffix}'


def families_of(start):
    return ('ws',) if start == 'wsp' else FAM.FAMILIES


def rule_for(split, start, family, n_override=None):
    alone = start == 'own' and family in ALONE_FAMILIES
    if split == 's4feval':
        n, md, f = N_EVAL, MAX_EVAL, 'source'
    elif split == 's4ftrain':
        n = N_TRAIN_ALONE if alone else N_TRAIN
        md, f = n + 8, 'source'
    elif split == 's4fa2train':
        n, md, f = (N_TRAIN_ALONE, 60, 'w0') if alone else (N_TRAIN, 20, 'w0')
    else:
        raise ValueError(split)
    if n_override is not None:
        n = min(n, int(n_override)); md = min(md, n + 4)
    return n, md, f


def target_digest(target, source_sha1):
    return P.sha256_json({'target': [float(target[k]) for k in P.KEYS], 'source': source_sha1})


def build_slot(start, split, seed, tid, family):
    slot, fi = REG.fam_slot(tid)
    t0, c0 = time.time(), time.process_time()
    src, target, tries = FAM.sample_slot(split, seed, tid, family)
    rec = {'target_id': tid, 'family': family, 'family_index': fi, 'slot': slot, 'sample_tries': tries}
    if src is None:
        return None, {**rec, 'status': 'source_fail', 'eligible': False}
    tc = {'sample_wall_s': round(time.time() - t0, 4), 'sample_cpu_s': round(time.process_time() - c0, 4),
          'sample_oracle_calls': 1, 'family': family, 'family_index': fi, 'slot': slot, 'start': start,
          **FAM.source_stats(src)}
    warm = P.derived_seed(split, seed, tid, 'warm')
    t0, c0 = time.time(), time.process_time()
    G, info = ST.build_start(start, target, src, warm)
    grec = info.pop('graph_rec', None) or P.graph_to_record(G)
    ops = info.pop('ops', None)
    e = P.make_entry(seed, split, tid, target, warm, grec, info.pop('py_rng'), info.pop('np_rng'), None, None, tc,
                     rng_design=B.FAM_DESIGN, target_seed_derived=P.derived_seed(split, seed, tid, 'target'))
    e['build_wall_s'] = round(time.time() - t0, 3); e['build_cpu_s'] = round(time.process_time() - c0, 3)
    P.validate_entry(e, 'fam_bank')
    ssha = P.edge_sha1(src)
    rec.update(status='built', entry_digest=e['entry_digest'], target_digest=target_digest(target, ssha),
               source_sha1=ssha, source=P.graph_to_record(src), connected=bool(e['connected']), W0=C.w0(e),
               g0_n=e['n_nodes'], g0_m=e['n_edges'], build_cpu_s=e['build_cpu_s'], n_ops_recorded=len(ops or []),
               **FAM.source_stats(src), **info)
    return e, rec


def eligible(split, start, family, rec):
    if rec['status'] != 'built':
        return False
    if rule_for(split, start, family)[2] == 'w0':
        return rec['W0'] > A2_W0_GT
    return True


def summarize(split, start, slots, n_override=None):
    out = {}
    for fam in families_of(start):
        n = rule_for(split, start, fam, n_override)[0]
        out[fam] = B.first_eligible([s for s in slots if s['family'] == fam], n)
    return out


def sibling_check(bank_root, start, split, seed, slots, suffix=''):
    mine = {s['target_id']: s['target_digest'] for s in slots if s['status'] == 'built'}
    for other in ST.STARTS:
        if other == start:
            continue
        _, side = B.read_raw(bank_dir(bank_root, other, suffix), seed, split)
        if side is None:
            continue
        for s in side['slots']:
            if s['status'] == 'built' and s['target_id'] in mine and s['target_digest'] != mine[s['target_id']]:
                raise RuntimeError(f'target digest of {split}/seed{seed}/t{s["target_id"]} differs between '
                                   f'constructions {start} and {other} (banks built on different machines? the '
                                   f'target vector must be bit-identical; nothing of this slot was stored)')


def build(start, split, seed, bank_root, ineligible=frozenset(), registry_id='', n_override=None, suffix=''):
    C.require(ORACLE_MODE)
    d = bank_dir(bank_root, start, suffix); bf = B.bank_file(d, seed, split)
    with B.locked(bf):
        bank, side = B.read_raw(d, seed, split)
        P._check_bank_oracle(bank, bf)
        if side is not None:
            B.check_side(side, bank, seed, split, f'{d.name}/{split}/seed{seed}')
            if side.get('start') != start or side.get('n_override') != n_override:
                raise ValueError('existing bank was built for another construction / size')
        have = {e['target_id']: e for e in bank['entries']}
        slots = list(side['slots']) if side else []
        sessions = bank.get('meta', {}).get('build_sessions', [])
        t_s, c_s, built = time.time(), time.process_time(), 0

        def flush():
            body = {'kind': 'fam', 'start': start, 'n_override': n_override, 'registry_id': registry_id,
                    'stage_caps': ST.STAGE_CAPS, 'max_sweeps': ST.MAX_SWEEPS, 'families': list(families_of(start)),
                    'rules': {f: rule_for(split, start, f, n_override) for f in families_of(start)},
                    'ws_p': list(FAM.WS_P), 'kband': list(FAM.KBAND), 'min_n': FAM.MIN_N,
                    'slots': slots, 'summary': summarize(split, start, slots, n_override)}
            B.write(d, seed, split, have, body, {'start': start},
                    sessions + [{'attempt_id': P.ATTEMPT_ID, 'entries_built': built,
                                 'wall_s': round(time.time() - t_s, 3), 'cpu_s': round(time.process_time() - c_s, 3)}])

        for fam in families_of(start):
            fi = FAM.INDEX[fam]; n, md, _ = rule_for(split, start, fam, n_override)
            while True:
                fs = [s for s in slots if s['family'] == fam]
                if len(B.first_eligible(fs, n)['eligible_ids']) >= n or len(fs) >= md:
                    break
                tid = REG.fam_tid(len(fs), fi)
                if tid in ineligible:
                    slots.append({'target_id': tid, 'family': fam, 'family_index': fi, 'slot': len(fs),
                                  'status': 'skipped_collision', 'eligible': False})
                else:
                    e, rec = build_slot(start, split, seed, tid, fam)
                    rec['eligible'] = eligible(split, start, fam, rec)
                    if rec['status'] == 'built':
                        sibling_check(bank_root, start, split, seed, [rec], suffix)
                    if e is not None:
                        have[tid] = e; built += 1
                    slots.append(rec)
                    P.log.info(f'[fam_bank] {start} {split} seed{seed} {fam} slot{rec["slot"]}: {rec["status"]} '
                               f'el={rec["eligible"]} W0={rec.get("W0")} src={rec.get("g0_source")}')
                flush()
        if not slots:
            raise RuntimeError('nothing drawn')
        flush()
        sibling_check(bank_root, start, split, seed, slots, suffix)
    return load(start, split, seed, bank_root, suffix=suffix)


def load(start, split, seed, bank_root, suffix=''):
    C.require(ORACLE_MODE)
    d = bank_dir(bank_root, start, suffix)
    by, side = B.load(d, seed, split, expect={'kind': 'fam', 'start': start})
    n_over = side.get('n_override')
    for s in side['slots']:
        if s['status'] == 'built':
            e = by[s['target_id']]
            if eligible(split, start, s['family'], {**s, 'W0': C.w0(e)}) != s['eligible'] or \
                    e['target_cost'].get('family') != s['family']:
                raise ValueError(f'{d.name}/{split}/seed{seed} t{s["target_id"]}: recorded eligibility / family not '
                                 f'reproduced')
            if start != 'wsp':
                src = P.graph_from_record(s['source'])
                G = P.graph_from_record(e['graph'])
                if P.edge_sha1(src) != s['source_sha1'] or \
                        [G.degree(i) for i in range(len(src))] != [src.degree(i) for i in range(len(src))] or \
                        G.number_of_nodes() != src.number_of_nodes() or not nx.is_connected(G):
                    raise ValueError(f'{d.name}/{split}/seed{seed} t{s["target_id"]}: start graph does not keep the '
                                     f'source degree sequence / node count, or is disconnected')
    sibling_check(bank_root, start, split, seed, side['slots'], suffix)
    summ = summarize(split, start, side['slots'], n_over)
    if summ != side['summary']:
        raise ValueError('sidecar summary not reproduced')
    ents = {f: [by[t] for t in summ[f]['eligible_ids']] for f in summ}
    rec = {'start': start, 'split': split, 'seed': seed, 'summary': summ, 'sidecar_digest': side['digest'],
           'registry_id': side.get('registry_id'), 'n_override': n_over,
           'target_digests': {str(s['target_id']): s['target_digest'] for s in side['slots'] if s['status'] == 'built'}}
    return ents, rec


def slots_of(start, split, seed, bank_root, suffix=''):
    return B.read_raw(bank_dir(bank_root, start, suffix), seed, split)[1]['slots']


def flat(ents, families=None, n=None):
    out = []
    for f in (families or list(ents)):
        out += ents[f][:n] if n is not None else ents[f]
    C.assert_unique_ids(out, 'fam bank selection')
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--start', required=True, choices=ST.STARTS)
    ap.add_argument('--split', required=True, choices=SPLITS)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--bank-root', default=C.BANK_ROOT); ap.add_argument('--seed-registry')
    ap.add_argument('--suffix', default='', help='bank directory suffix (_pilot / _pilotg1 / _smoke; dev seeds only)')
    ap.add_argument('--n', type=int, default=None, help='cap n per family (dev seeds only)')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(ORACLE_MODE, 'one')
    P.setup_logging()
    dev = a.seed in C.DEV_SEEDS
    if (a.suffix or a.n is not None) and not dev:
        raise ValueError('--suffix / --n are dev-seed (smoke / pilot) options')
    if dev and not re.fullmatch(r'_pilot\d*(g1)?|_smoke', a.suffix):
        raise ValueError('dev seeds build into a _pilot or _smoke bank directory (--suffix)')
    if a.start not in ST.TRAIN_STARTS and a.split != 's4feval':
        raise ValueError(f'{a.start} is evaluated with frozen models: only s4feval is built')
    bad, reg_id = REG.ineligible_for(a.seed_registry, a.split, a.seed, dev)
    ents, rec = build(a.start, a.split, a.seed, a.bank_root, bad, reg_id, a.n, a.suffix)
    print(f'{a.start} {a.split} seed {a.seed}: ' + ', '.join(
        f'{f} {len(v)}/{rec["summary"][f]["n_requested"]} (drawn {rec["summary"][f]["n_drawn"]})'
        for f, v in ents.items()) + f' (registry {reg_id[:12]})')
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
