"""Stage 5 splits, seed registry and collision checks (plan §2, §10-3).

Splits (registered with the Stage 0 protocol at RUN TIME; protocol.py is not modified):
  s5train    code 19  `sat` D-axis training targets (B1 train law, no filter)   target_id = 400 + slot, slot 0-639
  s5a2train  code 20  `sat` tight training targets (W(G0) > 1)                   target_id = 1200 + slot, slot 0-599
  s5fa2train code 21  `famb` tight training targets (W(G0) > 1)                  target_id = 7 * slot + family,
                                                                                 slot 1000-1079 per family
  s5ca2train code 22  `gridb` tight training targets per A7 cell (W(G0) > 1)    target_id = 2000 + slot, slot 0-199
  s5real     code 23  `realb` start graphs of the real networks                 target_id = network index 0-10,
                                                                                 seeds 70000-70019 (eval), 71000-71039 (train)
Codes 1-18 are registered by importing mlj_stage4.registry (which imports mlj_stage3.registry).
Seeds: benchmark cell 0-19, fam 60000-60019, dev 19100-19109. No new protocol seed, no tuning seed, no new salt.

Checks (``check_all``; the registry bundle is written only if all pass):
  1. split codes unique (1-21) and the new target-id ranges disjoint from every id range of the same cell;
  2. derived target / warm seeds of every planned new slot vs the OLD set = every planned Stage 0-3 population
     (``mlj_stage4.registry.old_plan``), EVERY planned Stage 4 slot (``mlj_stage4.registry.new_slots()``, incl. dev)
     and every derived seed stored in ANY existing bank file under results/g0bank_r_mlj* (Stage 4 bank files and
     dev / pilot banks included — review item 3; Stage 4's own scan skipped them). UINT32 RULE: a colliding new slot
     is INELIGIBLE, skipped by the builders and counted as a draw. Non-dev Stage 5 banks must not exist before the
     registry (strict);
  3. no new protocol seed (recorded); 4. legacy re-seed note for the D64 value collection (recorded);
  5. target_id unique inside every Stage 5 training set definition (D8 / D16 tight, D32 / D64, D16 refill, famb);
  6. evaluation and (eligible) training slots share no derived target seed (eval-train disjointness);
     the entry-digest check runs in every job (``common.assert_no_leak``).
``verify_built`` (g9, before the analyses): the derived seeds of the BUILT Stage 5 entries do not occur in any other
bank file on that disk (the full pulled result tree).

CLI (from direction5):
  python -m mlj_stage5.registry registry --out-prefix results/mlj_s5_r_mlj_s5_seedreg_nas
  python -m mlj_stage5.registry verify-built --out results/mlj_s5_r_mlj_s5_seedreg_verify_g9.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from mlj_stage4 import registry as REG4          # noqa: F401  (import registers split codes 1-18)
from mlj_stage5 import common as C

P = C.P
NEW_SPLITS = {'s5train': 19, 's5a2train': 20, 's5fa2train': 21, 's5ca2train': 22, 's5real': 23}
BENCH_SEEDS = tuple(range(20))
FAM_SEEDS = tuple(range(60000, 60020))
DEV_SEEDS = tuple(C.DEV_SEEDS)
GRID_SEEDS = tuple(range(50000, 50020))                # gridb (Stage 3 A7 seeds; s5ca2train target_id 2000 + slot)
GRID_ID0, GRID_MAX_DRAWS = 2000, 200
REAL_SEEDS = tuple(range(70000, 70020)) + tuple(range(71000, 71040))   # realb eval starts / own training starts
N_REAL = 11                                            # realb networks: target_id = network index
N_FAMILIES = REG4.N_FAMILIES
ID_OFFSET = {'s5train': 400, 's5a2train': 1200}
MAX_DRAWS = {'s5train': 640, 's5a2train': 600}
A2_N = 144                                   # s5a2train eligible targets: D16 tight = 12 + 36 (s4a2train) + 144
D_TOTAL = {32: 12 * 32, 64: 12 * 64}         # D-axis set sizes
S4_TRAIN_SLOTS = REG4.BUD_SLOTS['s4train']   # 180
FAM_SLOT0 = 1000
FAM_MAX_DRAWS = 80                           # per family and construction
FAM_N = 8                                    # wanted per family (existing s4fa2train found + new)
ID_RANGES = {'train': (0, 50), 'a2train': (0, 80), 's4train': (12, 12 + 180), 's4a2train': (80, 80 + 240),
             's5train': (400, 400 + 640), 's5a2train': (1200, 1200 + 600)}


def register():
    used = dict(P.SPLIT_CODE)
    for name, code in NEW_SPLITS.items():
        if used.get(name, code) != code or code in {v for k, v in used.items() if k != name}:
            raise RuntimeError(f'split code collision for {name} ({code}): {used}')
        P.SPLIT_CODE[name] = code; used[name] = code
        P.SPLITS.setdefault(name, dict(target_seed=lambda s: None,
                                       warm_seed=lambda s, ti, _n=name: P.derived_seed(_n, s, ti, 'warm')))
    return dict(P.SPLIT_CODE)


register()


def bud_tid(split, slot):
    return ID_OFFSET[split] + int(slot)


def fam_tid(j, family_index):
    """j = 0, 1, ... (draw index of the family); slot = 1000 + j."""
    return N_FAMILIES * (FAM_SLOT0 + int(j)) + int(family_index)


def new_slots(bench=BENCH_SEEDS, fam=FAM_SEEDS, dev=DEV_SEEDS):
    """Every planned new slot as (split, seed, target_id). s5fa2train slots are shared by the constructions (the
    target and the warm seed depend on (split, seed, target_id) only, as in Stage 4)."""
    out = []
    for s in list(bench) + list(dev):
        for sp in ('s5train', 's5a2train'):
            out += [(sp, s, bud_tid(sp, i)) for i in range(MAX_DRAWS[sp])]
    for s in list(fam) + list(dev):
        out += [('s5fa2train', s, fam_tid(j, f)) for j in range(FAM_MAX_DRAWS) for f in range(N_FAMILIES)]
    for s in list(GRID_SEEDS) + list(dev):
        out += [('s5ca2train', s, GRID_ID0 + i) for i in range(GRID_MAX_DRAWS)]
    for s in list(REAL_SEEDS) + list(dev):
        out += [('s5real', s, t) for t in range(N_REAL)]
    return out


def old_values():
    """Derived seeds of every planned Stage 0-3 population and every planned Stage 4 slot (incl. dev)."""
    vals = {P.derived_seed(sp, s, ti, pur) for sp, s, k in REG4.old_plan() for ti in range(k) for pur in P.PURPOSE_CODE}
    vals |= {v for sp, s, t in REG4.new_slots() for v in REG4.derived(sp, s, t).values()}
    return vals


def scan_disk(results_dir, extra_dirs=(), dev_seeds=DEV_SEEDS, skip_s5=True):
    """(derived seeds stored in bank files, non-dev Stage 5 bank files found). Every g0bank_r_mlj* directory under
    results_dir (recursively, Stage 4 and pilot banks included) except Stage 5's own; sidecars skipped."""
    vals, s5_nondev = set(), []
    dirs = [Path(d) for d in extra_dirs]
    if results_dir and Path(results_dir).exists():
        dirs += [p for p in sorted(Path(results_dir).glob('g0bank_r_mlj*')) if p.is_dir()]
    for d in dict.fromkeys(dirs):
        if not d.exists():
            continue
        for f in sorted(d.rglob('g0bank_r_mlj_seed*_*.json')):
            if f.name.endswith(('_s3.json', '_s4.json', '_s5.json')):
                continue
            m = re.match(r'g0bank_r_mlj_seed(\d+)_(\w+?)_dense\.json$', f.name)
            split = m.group(2) if m else ''
            if skip_s5 and split.startswith('s5'):
                # review 1: only Stage 5 SPLITS are Stage 5 banks; other files under s5 folders (the Stage 3
                # a7a2train of N400_k6, Stage 4 dev prerequisites of the pilot) are ordinary old values below
                if int(m.group(1)) not in dev_seeds and '_pilot' not in str(f) and '_smoke' not in str(f):
                    s5_nondev.append(str(f))
                continue
            try:
                bank = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            for e in bank.get('entries', []) + bank.get('candidates', []):
                for k in ('warm_seed', 'target_seed_derived'):
                    if isinstance(e.get(k), int):
                        vals.add(e[k])
    return vals, s5_nondev


def training_sets():
    """target_id lists of the Stage 5 training-set definitions at their largest extent (check 5)."""
    s4 = [12 + i for i in range(S4_TRAIN_SLOTS)]; s5 = [bud_tid('s5train', i) for i in range(MAX_DRAWS['s5train'])]
    s4a = [80 + i for i in range(REG4.BUD_SLOTS['s4a2train'])]; s5a = [bud_tid('s5a2train', i) for i in range(MAX_DRAWS['s5a2train'])]
    out = {f'sat_D{m}': list(range(12)) + (s4 + s5)[:12 * m - 12] for m in (16, 32, 64)}
    out['sat_D64_all_slots'] = list(range(12)) + s4 + s5
    out['sat_tight_all_slots'] = list(range(80)) + s4a + s5a
    fam4 = [REG4.fam_tid(i, f) for f in range(N_FAMILIES) for i in range(REG4.FAM_MAX_SLOT['s4fa2train'])]
    out['famb_all_slots'] = fam4 + [fam_tid(j, f) for f in range(N_FAMILIES) for j in range(FAM_MAX_DRAWS)]
    out['gridb_all_slots'] = list(range(80)) + [GRID_ID0 + i for i in range(GRID_MAX_DRAWS)]
    return out


def check_all(results_dir, extra_dirs=(), slots=None, old=None):
    checks = []
    codes = list(P.SPLIT_CODE.values())
    if len(set(codes)) != len(codes) or any(P.SPLIT_CODE.get(k) != v for k, v in NEW_SPLITS.items()):
        raise RuntimeError(f'split codes not unique / not registered: {P.SPLIT_CODE}')
    for x in ('s5train', 's5a2train'):
        lo, hi = ID_RANGES[x]
        for y, (a, b) in ID_RANGES.items():
            if y != x and lo < b and a < hi:
                raise RuntimeError(f'target-id range of {x} overlaps {y}')
    checks.append({'check': '1_split_codes_and_id_ranges', 'n': len(codes), 'status': 'pass',
                   'detail': json.dumps({'codes': NEW_SPLITS, 'id_ranges': ID_RANGES})})
    old = old_values() if old is None else old
    disk, s5_nondev = scan_disk(results_dir, extra_dirs)
    if s5_nondev:
        raise RuntimeError(f'non-dev Stage 5 banks exist before the registry (strict): {s5_nondev[:3]}')
    slots = new_slots() if slots is None else slots
    bad = REG4.collision_slots(slots, old, disk)
    checks.append({'check': '2_derived_seeds', 'n': len(slots), 'n_old': len(old), 'n_disk': len(disk),
                   'status': 'pass', 'detail': f'{len(bad)} slot(s) ineligible under the uint32 rule'})
    used = set()
    if results_dir and Path(results_dir).exists():
        for f in Path(results_dir).iterdir():
            if C.TAG_PREFIX in f.name:
                continue
            used |= {int(m) for m in re.findall(r'_seed(\d+)(?:_|\.|$)', f.name)}
    clash = sorted(set(REAL_SEEDS) & used)
    if clash:
        raise RuntimeError(f'new realb protocol seeds already used in artifact names: {clash[:5]}')
    checks.append({'check': '3_protocol_seeds', 'status': 'pass', 'n': len(REAL_SEEDS),
                   'detail': 'new: realb 70000-70019 / 71000-71039 (unused in existing names); reused: benchmark 0-19, '
                             'fam 60000-60019, A7 50000-50019, dev 19100-19109; no tuning seed; no new salt'})
    checks.append({'check': '4_note_D64_reseed_overlap', 'status': 'recorded',
                   'detail': 'value_PE D32 / D64 collection uses VAL.collect seeds 1000 + 100 s + ti with ti < 384 / '
                             '768: these overlap the ranges of seeds s+1 .. s+7 (frozen trainer rule; data-stream '
                             'randomness only; evaluation targets are unaffected; never paired)'})
    for name, ids in training_sets().items():
        if len(set(ids)) != len(ids):
            raise RuntimeError(f'target_id not unique in training set {name}')
    checks.append({'check': '5_train_target_ids_unique', 'n': len(training_sets()), 'status': 'pass',
                   'detail': json.dumps({k: len(v) for k, v in training_sets().items()})})
    ev = {P.derived_seed('eval', s, t, 'target') for s in BENCH_SEEDS + DEV_SEEDS for t in range(50)}
    ev |= {P.derived_seed('s4feval', s, REG4.fam_tid(i, f), 'target') for s in FAM_SEEDS + DEV_SEEDS
           for i in range(REG4.FAM_MAX_SLOT['s4feval']) for f in range(N_FAMILIES)}
    ev |= {P.derived_seed('a7eval', s, t, 'target') for s in GRID_SEEDS for t in range(50)}
    tr = {P.derived_seed(sp, s, t, 'target') for sp, s, t in slots if (sp, s, t) not in bad and sp != 's5real'}
    # s5real: the target IS the network (start graphs differ by seed); the own-network learner of realb trains on the
    # same target by design (plan §12.4-11) and is reported apart; its eval / train START graphs are disjoint seeds
    if ev & tr:
        raise RuntimeError('an evaluation slot shares its derived target seed with an eligible Stage 5 training slot')
    checks.append({'check': '6_eval_train_target_seeds_disjoint', 'n': len(ev), 'n_train': len(tr), 'status': 'pass',
                   'detail': 'entry-digest check: common.assert_no_leak in every job'})
    return checks, bad


def write_registry(a):
    C.check_prefix(a.out_prefix)
    groups = {'bench': list(BENCH_SEEDS), 'fam': list(FAM_SEEDS), 'grid': list(GRID_SEEDS), 'real': list(REAL_SEEDS),
              'dev': list(DEV_SEEDS)}
    config = {'split_codes': NEW_SPLITS, 'groups': groups, 'id_offset': ID_OFFSET, 'max_draws': MAX_DRAWS,
              'fam_slot0': FAM_SLOT0, 'fam_max_draws': FAM_MAX_DRAWS, 'a2_n': A2_N, 'fam_n': FAM_N,
              'root_entropy': hex(P.BANK_ROOT_ENTROPY), 'results_dir': str(a.results_dir)}
    if C.preflight(a.out_prefix, 'mlj_s5_seedreg', config):
        return Path(a.out_prefix + '_bundle.json')
    checks, bad = check_all(a.results_dir)
    slots = new_slots()
    rows = [{'split': sp, 'seed': s, 'target_id': t, **{f'derived_{p}': v for p, v in REG4.derived(sp, s, t).items()},
             'ineligible': int((sp, s, t) in bad)} for sp, s, t in slots]
    bad_rows = [{'split': sp, 'seed': s, 'target_id': t, 'reasons': json.dumps(r)} for (sp, s, t), r in sorted(bad.items())]
    side = Path(a.out_prefix + '_seedreg.json')
    P.atomic_write_text(side, json.dumps({'groups': groups, 'split_codes': NEW_SPLITS,
                                          'ineligible_slots': [[sp, s, t] for sp, s, t in sorted(bad)],
                                          'checks': checks, 'registry_py_sha256': C.file_digest(__file__)}, indent=1))
    return C.write_artifacts(a.out_prefix, 'mlj_s5_seedreg', config,
                             {'seeds': pd.DataFrame(rows), 'checks': pd.DataFrame(checks),
                              'slots': pd.DataFrame(bad_rows, columns=['split', 'seed', 'target_id', 'reasons'])},
                             extra_files=[side])


def load_registry(path):
    C.validate_bundle(path, 'mlj_s5_seedreg')
    side = json.loads(Path(str(path)[:-len('_bundle.json')] + '_seedreg.json').read_text())
    side['ineligible'] = {tuple(x) for x in side['ineligible_slots']}
    return side


def ineligible_for(path, split, seed, dev):
    if path:
        side = load_registry(path)
        group = {'s5fa2train': 'fam', 's5ca2train': 'grid', 's5real': 'real'}.get(split, 'bench')
        if seed not in side['groups'][group] and seed not in side['groups']['dev']:
            raise ValueError(f'seed {seed} is not registered for split {split}')
        return {t for (sp, s, t) in side['ineligible'] if sp == split and s == seed}, P.file_sha256(path)
    if not (dev and seed in C.DEV_SEEDS):
        raise ValueError('non-dev bank builds require --seed-registry')
    return set(), 'none(dev)'


def verify_built(results_dir):
    """Derived seeds of the built non-dev Stage 5 entries vs every other bank file on this disk. Returns a dict."""
    res = Path(results_dir)
    other, _ = scan_disk(res, skip_s5=True)
    mine, n = {}, 0
    for f in sorted(res.glob('g0bank_r_mlj_s5_*/**/g0bank_r_mlj_seed*_s5*_dense.json')):
        if '_pilot' in str(f) or '_smoke' in str(f):
            continue
        for e in json.loads(f.read_text()).get('entries', []):
            n += 1
            for k in ('warm_seed', 'target_seed_derived'):
                if e.get(k) in other:
                    mine.setdefault(f.name, []).append([e['target_id'], k])
                if e.get(k) != P.derived_seed(e['split'], e['seed'], e['target_id'], 'warm' if k == 'warm_seed' else 'target'):
                    mine.setdefault(f.name, []).append([e['target_id'], f'{k}_not_derived'])
    return {'n_entries': n, 'n_other_seeds': len(other), 'collisions': mine, 'ok': not mine}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['registry', 'verify-built'])
    ap.add_argument('--out-prefix', default=C.ROOT + '_seedreg_nas')
    ap.add_argument('--out', default=C.ROOT + '_seedreg_verify_g9.json')
    ap.add_argument('--results-dir', default=str(P.RES))
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init('dense', 'one')
    if a.action == 'registry':
        print(write_registry(a))
    else:
        r = verify_built(a.results_dir)
        P.atomic_write_text(a.out, json.dumps(r, indent=1))
        print(f'verify-built: {r["n_entries"]} entries, collisions {len(r["collisions"])} -> {a.out}')
        if not r['ok']:
            raise SystemExit(1)
    C.require('dense')


if __name__ == '__main__':
    main()
