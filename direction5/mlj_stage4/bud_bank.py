"""`bud` D-axis training banks (plan §2.3) and the dev-seed benchmark-cell banks of the pilot (plan §6).

New splits, new directory ``<bank-root>/g0bank_r_mlj_s4_bud/`` only (existing banks are read, never written):
  s4train    slots 0-179 per seed, B1 train law (``P.build_entry``: WS target from its own stream, unmodified legacy
             warm start, NO filter); target_id = 12 + slot. D-axis sets: existing train ids 0-11 + the first
             12 (m - 1) built slots (12 < 48 < 192 nested).
  s4a2train  slots in order until 36 targets have W(G0) > 1 (at most 240 draws); target_id = 80 + slot. Tight D4
             set: the 12 eligible a2train targets + these 36.
The warm start runs inside ``starts.build_context`` (seeded stage streams; same law, reproducible).
Collision slots of the seed registry are skipped (count as draws).

Dev seeds only (``--split eval|train|a2train`` with ``--bank-dir results/g0bank_r_mlj_s4_pilot`` or a smoke
directory): the frozen builders ``P.build_bank`` / ``mlj.stage1.a2bank.build`` write a benchmark-cell bank for the
pilot into that NEW directory.

CLI (from direction5):
  python -m mlj_stage4.bud_bank --seed 0 --split s4train --seed-registry results/mlj_s4_r_mlj_s4_seedreg_bundle.json
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from mlj_stage4 import banks as B
from mlj_stage4 import common as C
from mlj_stage4 import registry as REG
from mlj_stage4 import starts as ST

P = C.P
ORACLE_MODE = 'dense'
BUD_DIR = 'g0bank_r_mlj_s4_bud'
PILOT_DIR = 'g0bank_r_mlj_s4_pilot'
RULES = {'s4train': {'n': REG.BUD_SLOTS['s4train'], 'max_draws': REG.BUD_SLOTS['s4train'], 'filter': 'none'},
         's4a2train': {'n': REG.BUD_A2_N, 'max_draws': REG.BUD_SLOTS['s4a2train'], 'filter': 'w0'}}
A2_W0_GT = 1.0


def eligible(split, entry):
    return C.w0(entry) > A2_W0_GT if RULES[split]['filter'] == 'w0' else True


def build(split, seed, bank_dir, ineligible=frozenset(), registry_id='', n=None, max_draws=None):
    C.require(ORACLE_MODE)
    rule = dict(RULES[split])
    if n is not None:
        rule['n'] = int(n); rule['max_draws'] = int(max_draws if max_draws is not None else min(rule['max_draws'], 4 * n + 4))
    bf = B.bank_file(bank_dir, seed, split)
    with B.locked(bf):
        bank, side = B.read_raw(bank_dir, seed, split)
        P._check_bank_oracle(bank, bf)
        if side is not None:
            B.check_side(side, bank, seed, split, f'{Path(bank_dir).name}/{split}/seed{seed}')
            if side.get('rule') != rule:
                raise ValueError('existing bank was built under another rule')
        have = {e['target_id']: e for e in bank['entries']}
        slots = list(side['slots']) if side else []
        sessions = bank.get('meta', {}).get('build_sessions', [])
        t_s, c_s, built = time.time(), time.process_time(), 0
        while True:
            summ = B.first_eligible(slots, rule['n'])
            if len(summ['eligible_ids']) >= rule['n'] or len(slots) >= rule['max_draws']:
                break
            tid = REG.bud_tid(split, len(slots))
            if tid in ineligible:
                slots.append({'target_id': tid, 'slot': len(slots), 'status': 'skipped_collision', 'eligible': False})
            else:
                with ST.build_context(P.derived_seed(split, seed, tid, 'warm')):
                    e = P.build_entry(seed, split, tid)
                P.validate_entry(e, 'bud_bank', bank_file_entry=True)
                have[tid] = e; built += 1
                slots.append({'target_id': tid, 'slot': len(slots), 'status': 'built', 'eligible': bool(eligible(split, e)),
                              'connected': bool(e['connected']), 'W0': C.w0(e), 'entry_digest': e['entry_digest'],
                              'ws_p': e['target_cost'].get('ws_p'), 'build_cpu_s': e['build_cpu_s']})
            B.write(bank_dir, seed, split, have,
                    {'kind': 'bud', 'rule': rule, 'registry_id': registry_id, 'id_offset': REG.ID_OFFSET[split],
                     'stage_rng': 'seeded_stages', 'slots': slots, 'summary': B.first_eligible(slots, rule['n'])},
                    {'rng_design': P.BANK_RNG_DESIGN},
                    sessions + [{'attempt_id': P.ATTEMPT_ID, 'entries_built': built,
                                 'wall_s': round(time.time() - t_s, 3), 'cpu_s': round(time.process_time() - c_s, 3)}])
        if not slots:
            raise RuntimeError('nothing drawn')
    return load(split, seed, bank_dir)


def load(split, seed, bank_dir, n=None):
    """Validated (eligible entries in draw order [first n], record). Never builds."""
    C.require(ORACLE_MODE)
    by, side = B.load(bank_dir, seed, split, expect={'kind': 'bud'})
    for s in side['slots']:
        if s['status'] == 'built' and bool(eligible(split, by[s['target_id']])) != s['eligible']:
            raise ValueError(f'{split}/seed{seed} t{s["target_id"]}: recorded eligibility not reproduced')
    summ = B.first_eligible(side['slots'], side['rule']['n'])
    if summ != side['summary']:
        raise ValueError('sidecar summary not reproduced')
    ids = summ['eligible_ids'] if n is None else summ['eligible_ids'][:n]
    if n is not None and len(ids) < n:
        raise ValueError(f'{split} seed {seed}: {len(ids)} eligible targets, {n} required')
    return [by[t] for t in ids], {**summ, 'split': split, 'seed': seed, 'rule': side['rule'], 'n_used': len(ids),
                                  'sidecar_digest': side['digest'], 'registry_id': side.get('registry_id')}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--split', required=True, choices=['s4train', 's4a2train', 'eval', 'train', 'a2train'])
    ap.add_argument('--bank-dir', default=str(Path(C.BANK_ROOT) / BUD_DIR))
    ap.add_argument('--seed-registry')
    ap.add_argument('--n', type=int, default=None, help='dev seeds only')
    ap.add_argument('--max-draws', type=int, default=None, help='dev seeds only')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(ORACLE_MODE, 'one')
    P.setup_logging()
    dev = a.seed in C.DEV_SEEDS
    name = Path(a.bank_dir).name
    if 'g0bank_r_mlj_s4_' not in name:
        raise ValueError('Stage 4 writes only into g0bank_r_mlj_s4_* directories')
    if dev != bool(re.search(r'(_pilot\d*|_smoke)$', name)):
        raise ValueError('dev seeds build into a *_pilot / *_smoke bank directory, and only dev seeds do')
    if (a.n is not None or a.max_draws is not None) and not dev:
        raise ValueError('--n / --max-draws are dev-seed options')
    if a.split in ('eval', 'train', 'a2train'):
        if not dev:
            raise ValueError('benchmark-cell banks of non-dev seeds already exist and are read only')
        if a.split == 'a2train':
            from mlj.stage1 import a2bank
            ents, rec = a2bank.build(a.seed, a.bank_dir, a.n or a2bank.N_ELIGIBLE, a.max_draws or a2bank.MAX_DRAWS)
            print(f'a2train seed {a.seed}: {len(ents)} eligible ({rec["n_drawn"] if "n_drawn" in rec else "?"} drawn)')
        else:
            ents = P.build_bank(a.seed, a.split, a.n or (20 if a.split == 'eval' else 12), a.bank_dir)
            print(f'{a.split} seed {a.seed}: {len(ents)} entries')
        return
    bad, reg_id = REG.ineligible_for(a.seed_registry, a.split, a.seed, dev)
    ents, rec = build(a.split, a.seed, a.bank_dir, bad, reg_id, a.n, a.max_draws)
    print(f'{a.split} seed {a.seed}: {len(ents)} eligible; drawn {rec["n_drawn"]}, exhausted={rec["exhausted"]} '
          f'(registry {reg_id[:12]})')
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
