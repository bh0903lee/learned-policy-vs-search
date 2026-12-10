"""Stage 5x seed registry (plan §13.6-5): the fresh benchmark-cell seeds 81000-81021 without 81005 / 81014 (dev 19100-19109 for pilot /
smoke). No new split code: the fresh banks use the protocol / Stage 1 / Stage 4 splits (eval, train, a2train, s4train,
s4a2train) under new protocol seeds, built by the frozen builders (P.build_bank, mlj.stage1.a2bank.build,
mlj_stage4.bud_bank.build) into results/g0bank_r_mlj_s5x_fresh/.

Checks (``check_all``; the registry bundle is written only if all pass):
  1. the fresh seeds lie outside every used range (0-19, 8000, 9000-9999, 19000-19109, 20000-20079, 30000-30002,
     40000-40004, 50000-50019, 60000-60019, 70000-71039) and do not occur in existing artifact names;
  2. derived target / warm seeds of every planned fresh slot vs the OLD set = Stage 5's old set (Stage 0-4 plans, all
     Stage 4 slots) + every Stage 5 planned slot + every derived seed in any bank file on disk. eval / train / a2train
     are built by frozen builders that cannot skip a slot, so a collision there FAILS the registry (choose other seeds);
     s4train / s4a2train collisions follow the uint32 rule (skipped, counted as draws);
  3. evaluation and training slots share no derived target seed (eval-train disjointness);
  4. target_id unique in the fresh training sets (a2train 0-79 + s4a2train 80-319; train 0-11 + s4train 12-191).

CLI (from direction5):  python -m mlj_stage5x.registry --out-prefix results/mlj_s5x_r_mlj_s5x_seedreg_nas
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from mlj_stage4 import registry as REG4
from mlj_stage5 import registry as REG5            # noqa: F401  (registers codes 1-23)
from mlj_stage5x import common as C

P = C.P
# 81005 / 81014 collide with the frozen a2train builder (pilot g2 xregcheck); replaced by 81020 / 81021
FRESH_SEEDS = tuple(s for s in range(81000, 81022) if s not in (81005, 81014))
DEV_SEEDS = tuple(C.DEV_SEEDS)
USED = [(0, 19), (8000, 8000), (9000, 9999), (19000, 19109), (20000, 20079), (30000, 30002), (40000, 40004),
        (50000, 50019), (60000, 60019), (70000, 71039)]
STRICT = {'eval': 50, 'train': 12, 'a2train': 80}            # frozen builders: no skipping
SKIPPABLE = {'s4train': 180, 's4a2train': 240}
FRESH_DIR = 'g0bank_r_mlj_s5x_fresh'


def new_slots(seeds=FRESH_SEEDS):
    out = []
    for s in seeds:
        out += [(sp, s, t) for sp, k in STRICT.items() for t in range(k)]
        out += [(sp, s, REG4.bud_tid(sp, i)) for sp, k in SKIPPABLE.items() for i in range(k)]
    return out


def check_all(results_dir, slots=None, old=None, seeds=FRESH_SEEDS):
    checks = []
    bad_range = [s for s in seeds for lo, hi in USED if lo <= s <= hi]
    if bad_range:
        raise RuntimeError(f'fresh seeds inside used ranges: {bad_range[:5]}')
    used = set()
    if results_dir and Path(results_dir).exists():
        for f in Path(results_dir).iterdir():
            if C.TAG_PREFIX in f.name:
                continue
            used |= {int(m) for m in re.findall(r'_seed(\d+)(?:_|\.|$)', f.name)}
    if set(seeds) & used:
        raise RuntimeError(f'fresh seeds already used in artifact names: {sorted(set(seeds) & used)[:5]}')
    checks.append({'check': '1_fresh_seeds_unused', 'n': len(seeds), 'status': 'pass', 'detail': json.dumps(USED)})
    old = (REG5.old_values() | {v for sp, s, t in REG5.new_slots() for v in REG4.derived(sp, s, t).values()}) \
        if old is None else old
    disk, _ = REG5.scan_disk(results_dir)
    slots = new_slots(seeds) if slots is None else slots
    bad = REG4.collision_slots(slots, old, disk)
    strict = [k for k in bad if k[0] in STRICT]
    if strict:
        raise RuntimeError(f'collision in a frozen-builder split (cannot skip): {strict[:3]}; choose other fresh seeds')
    checks.append({'check': '2_derived_seeds', 'n': len(slots), 'n_old': len(old), 'n_disk': len(disk), 'status': 'pass',
                   'detail': f'{len(bad)} s4 slot(s) ineligible under the uint32 rule'})
    ev = {P.derived_seed('eval', s, t, 'target') for sp, s, t in slots if sp == 'eval'}
    tr = {P.derived_seed(sp, s, t, 'target') for sp, s, t in slots if sp != 'eval' and (sp, s, t) not in bad}
    if ev & tr:
        raise RuntimeError('an evaluation slot shares its derived target seed with a training slot')
    checks.append({'check': '3_eval_train_disjoint', 'n': len(ev), 'n_train': len(tr), 'status': 'pass'})
    for name, ids in {'tight_D4': list(range(80)) + [REG4.bud_tid('s4a2train', i) for i in range(240)],
                      'S4_D4': list(range(12)) + [REG4.bud_tid('s4train', i) for i in range(180)]}.items():
        if len(set(ids)) != len(ids):
            raise RuntimeError(f'target ids not unique in {name}')
    checks.append({'check': '4_train_ids_unique', 'status': 'pass'})
    return checks, bad


def write_registry(a):
    C.check_prefix(a.out_prefix)
    config = {'fresh_seeds': list(FRESH_SEEDS), 'strict': STRICT, 'skippable': SKIPPABLE, 'used_ranges': USED,
              'root_entropy': hex(P.BANK_ROOT_ENTROPY)}
    if C.preflight(a.out_prefix, 'mlj_s5x_seedreg', config):
        return Path(a.out_prefix + '_bundle.json')
    checks, bad = check_all(a.results_dir)
    side = Path(a.out_prefix + '_seedreg.json')
    P.atomic_write_text(side, json.dumps({'fresh_seeds': list(FRESH_SEEDS), 'ineligible_slots': [list(k) for k in sorted(bad)],
                                          'checks': checks, 'registry_py_sha256': C.file_digest(__file__)}, indent=1))
    rows = [{'split': sp, 'seed': s, 'target_id': t, 'ineligible': int((sp, s, t) in bad)} for sp, s, t in new_slots()]
    return C.write_artifacts(a.out_prefix, 'mlj_s5x_seedreg', config,
                             {'seeds': pd.DataFrame(rows), 'checks': pd.DataFrame(checks)}, extra_files=[side])


def ineligible_for(path, split, seed, dev):
    if path:
        C.validate_bundle(path, 'mlj_s5x_seedreg')
        side = json.loads(Path(str(path)[:-len('_bundle.json')] + '_seedreg.json').read_text())
        if seed not in side['fresh_seeds']:
            raise ValueError(f'seed {seed} is not a registered fresh seed')
        return {t for sp, s, t in side['ineligible_slots'] if sp == split and s == seed}, P.file_sha256(path)
    if not dev:
        raise ValueError('non-dev fresh bank builds require --seed-registry')
    return set(), 'none(dev)'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out-prefix', default=C.ROOT + '_seedreg_nas'); ap.add_argument('--results-dir', default=str(P.RES))
    a = ap.parse_args(argv)
    C.init('dense', 'one')
    print(write_registry(a))


if __name__ == '__main__':
    main()
