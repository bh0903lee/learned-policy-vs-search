"""Stage 3 splits, seed registry and collision checks (plan §3.6, §4.2, §4.3).

Splits (registered with the Stage 0 protocol at RUN TIME; protocol.py is not modified):
  a6val     code 9   A6 validation targets (selection only), connected G0 until 20 (<= 2n+10 = 50 draws)
  a6train   code 10  A6 tuning-run training targets: the first 12 slots, NO filter (same law as the B1 train split)
  a7eval    code 11  A7 evaluation targets, connected G0 until 20 (<= 50 draws), per cell
  a7train   code 12  A7 value/BC training targets, connected G0 until 12 (<= 34 draws), per cell
  a7a2train code 13  A7 tight-imitation training targets: W(G0) > 1 until 12 (<= 80 draws), NO connectivity filter
Existing codes: eval 1, train 2, calib 3, a2train 4, b2eval 5, b2train 6, a5val 7, a5train 8.
Seeds: A6 tuning 40000-40004; A6 test = the existing B1 seeds 0-19 (banks reused, never rebuilt); A7 protocol
seeds 50000-50019; dev/smoke/pilot 19000-19009. CELL SHARING (intended): the derived target/warm seeds depend on
(split, seed, slot) only, so every A7 cell shares them (same WS p and WS seed across cells; only N and <k> differ).
Every check below therefore runs on the (split, seed, slot) set AFTER de-duplication across cells.

Five checks (``check_all``; the registry bundle is written only if all pass):
  1. split codes unique (incl. the existing 1-8);
  2. derived seeds of every planned new slot (max draws) vs the derived seeds of every planned OLD population
     (Stage 0/1/2: eval/train 0-19, a2train 0-19, calib 8000, the declared dev range 9000-9999 over every old split,
     B2 20000-20079, A5 30000-30002) and every derived seed stored in existing bank files (results/g0bank_r_mlj and,
     strict, any non-dev Stage 3 bank). UINT32 RULE (fixed, outcome-independent): a new slot whose derived seed collides
     (with an old seed, or with an earlier new slot in plan order) is recorded INELIGIBLE and the builders skip it
     (the slot still counts as a draw); the same slot is excluded in every cell;
  3. new protocol seeds (40000-40004, 50000-50019, 19000-19009) do not occur in existing artifact names;
  4. legacy trainer re-seeds of the new protocol seeds (1000+100s+ti, 100+s+ti, seed_everything(s)/(100+s)) are
     disjoint from those of all previously used seeds and between the new groups;
  5. widened trainer seeds (s' = 10 s) of GFlowNet (episode seeds s'*1000 + 7 ti + ep, ep < 600 and < 1200) and DMGG
     (reset seeds 1000 + 100 s' + ti) occupy disjoint intervals across protocol seeds (the 600- and 1200-episode runs
     of the SAME seed share their first stream by construction; recorded).
Salts of the new sampling streams: GFN sample 941, random best-of-6 943, MH/SA 947, DMGG redraw 949, witness pick 951;
they differ from the existing 913/914/919/920/929/933/934 (checked).

CLI (from direction5):
  python -m mlj_stage3.registry registry --out-prefix results/mlj_s3_r_mlj_s3_seedreg
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from mlj_stage2 import splits as SP2            # registers codes 4-8 (a2train, b2*, a5*) on import
from mlj_stage3 import common as C

P = C.P
NEW_SPLITS = {'a6val': 9, 'a6train': 10, 'a7eval': 11, 'a7train': 12, 'a7a2train': 13}
A6_TUNE_SEEDS = tuple(range(40000, 40005))
A6_TEST_SEEDS = tuple(range(20))
A7_SEEDS = tuple(range(50000, 50020))
DEV_SEEDS = tuple(C.DEV_SEEDS)
SALTS = {'gfn_sample': 941, 'random_bo6': 943, 'mh_sa': 947, 'dmgg_redraw': 949, 'witness_pick': 951}
OLD_SALTS = {'s1_witness_sa': 913, 's1_witness_mh': 914, 's1_witness_pop': 919, 's1_misc': 920,
             'w2_pop': 929, 'w2_sa': 933, 'w2_mh': 934}
N_TARGET = {'a6val': 20, 'a6train': 12, 'a7eval': 20, 'a7train': 12, 'a7a2train': 12}
MAX_DRAWS = {'a6val': 50, 'a6train': 12, 'a7eval': 50, 'a7train': 34, 'a7a2train': 80}
GFN_N_TRAIN = 12
GFN_EPISODES = (600, 1200)
DMGG_N_TRAIN = 12
TRAINER_SEED_FACTOR = 10
OLD_DEV = range(9000, 10000)
OLD_SPLITS_DEV = ('eval', 'train', 'a2train', 'b2eval', 'b2train', 'a5val', 'a5train')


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


def old_plan():
    """Planned OLD populations (split, seed, max slots) of Stage 0/1/2 incl. the declared dev range 9000-9999."""
    out = [(sp, s, 50) for sp in ('eval', 'train') for s in range(20)]
    out += [('a2train', s, 80) for s in range(20)] + [('calib', 8000, 200)]
    out += [('b2eval', s, 50) for s in range(20000, 20080)] + [('b2train', s, 34) for s in range(20000, 20080)]
    out += [('a5val', s, 34) for s in range(30000, 30003)] + [('a5train', s, 34) for s in range(30000, 30003)]
    for s in OLD_DEV:
        out += [('eval', s, 50), ('train', s, 34), ('a2train', s, 80), ('b2eval', s, 50), ('b2train', s, 34),
                ('a5val', s, 34), ('a5train', s, 34)]
    return out


def new_plan(a6_tune=A6_TUNE_SEEDS, a7=A7_SEEDS, dev=DEV_SEEDS):
    """(split, seed, max_draws) of every new slot; A7 slots are cell-independent (de-duplicated by construction)."""
    out = []
    for s in a6_tune:
        out += [('a6val', s, MAX_DRAWS['a6val']), ('a6train', s, MAX_DRAWS['a6train'])]
    for s in list(a7) + list(dev):
        out += [(sp, s, MAX_DRAWS[sp]) for sp in ('a7eval', 'a7train', 'a7a2train')]
    for s in dev:
        out += [('a6val', s, MAX_DRAWS['a6val']), ('a6train', s, MAX_DRAWS['a6train'])]
    return out


def slot_iter(plan):
    for split, seed, k in plan:
        for ti in range(k):
            for pur in P.PURPOSE_CODE:
                yield (split, seed, ti, pur), P.derived_seed(split, seed, ti, pur)


def s3_bank_dirs(root):
    """The flat Stage 3 cell bank directories under root (g0bank_r_mlj_s3_<cell>/)."""
    return sorted(str(p) for p in Path(root).glob('g0bank_r_mlj_s3_*') if p.is_dir()) if Path(root).exists() else []


def scan_disk(bank_dirs, results_dir, dev_seeds=DEV_SEEDS):
    """Derived seeds stored in bank files; protocol seeds in bank/result names. Stage 3 dev banks are skipped.
    The flat Stage 3 bank directories under results_dir are always scanned."""
    derived, protocol, s3_nondev = set(), set(), []
    bank_dirs = list(dict.fromkeys(list(bank_dirs) + (s3_bank_dirs(results_dir) if results_dir else [])))
    for d in bank_dirs:
        d = Path(d)
        if not d.exists():
            continue
        for f in sorted(d.rglob('g0bank_r_mlj_seed*_*.json')):
            if f.name.endswith('_s3.json'):
                continue
            m = re.match(r'g0bank_r_mlj_seed(\d+)_', f.name)
            seed = int(m.group(1)) if m else None
            if 'g0bank_r_mlj_s3' in str(f):
                if seed in dev_seeds:
                    continue
                s3_nondev.append(str(f))
            if seed is not None:
                protocol.add(seed)
            try:
                bank = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            for e in bank.get('entries', []) + bank.get('candidates', []):
                for k in ('warm_seed', 'target_seed_derived'):
                    if isinstance(e.get(k), int):
                        derived.add(e[k])
    if results_dir and Path(results_dir).exists():
        for f in Path(results_dir).iterdir():
            for m in re.finditer(r'_seed(\d+)(?:_|\.|$)', f.name):
                protocol.add(int(m.group(1)))
    return derived, protocol, s3_nondev


def collision_slots(new, old_values, disk_values):
    """UINT32 rule: slots whose derived seed equals an old/disk seed or an EARLIER new slot -> ineligible."""
    seen, bad = {}, {}
    for (split, seed, ti, pur), v in new:
        reason = None
        if v in old_values:
            reason = 'old_plan'
        elif v in disk_values:
            reason = 'on_disk'
        elif v in seen and seen[v][:3] != (split, seed, ti):
            reason = f'new_plan:{seen[v]}'
        if reason:
            bad.setdefault((split, seed, ti), []).append({'purpose': pur, 'derived_seed': v, 'reason': reason})
        seen.setdefault(v, (split, seed, ti, pur))
    return bad


def gfn_interval(seed, episodes, n_train=GFN_N_TRAIN):
    s2 = TRAINER_SEED_FACTOR * int(seed)
    return s2 * 1000, s2 * 1000 + 7 * (n_train - 1) + episodes - 1


def dmgg_interval(seed, n_train=DMGG_N_TRAIN):
    s2 = TRAINER_SEED_FACTOR * int(seed)
    return 1000 + 100 * s2, 1000 + 100 * s2 + n_train - 1


def intervals_disjoint(iv):
    """iv: list of (label, lo, hi). Raise on any overlap between different labels."""
    srt = sorted(iv, key=lambda x: (x[1], x[2]))
    for (la, lo_a, hi_a), (lb, lo_b, hi_b) in zip(srt, srt[1:]):
        if lo_b <= hi_a and la != lb:
            raise RuntimeError(f'widened trainer seed intervals overlap: {la} [{lo_a},{hi_a}] vs {lb} [{lo_b},{hi_b}]')
    return len(srt)


def check_all(plan, bank_dirs, results_dir, groups):
    """Returns (checks, ineligible slot dict). Raises on any non-recoverable collision."""
    checks = []
    codes = list(P.SPLIT_CODE.values())
    if len(set(codes)) != len(codes) or any(P.SPLIT_CODE.get(k) != v for k, v in NEW_SPLITS.items()):
        raise RuntimeError(f'split codes not unique / not registered: {P.SPLIT_CODE}')
    checks.append({'check': '1_split_codes_unique', 'n': len(codes), 'status': 'pass', 'detail': json.dumps(P.SPLIT_CODE)})
    salts = list(SALTS.values()) + list(OLD_SALTS.values())
    if len(set(salts)) != len(salts):
        raise RuntimeError('stream salt collision')
    checks.append({'check': 'salts_unique', 'n': len(salts), 'status': 'pass', 'detail': json.dumps(SALTS)})
    old_vals = {v for _, v in slot_iter(old_plan())}
    on_disk, proto_disk, s3_nondev = scan_disk(bank_dirs, results_dir)
    if s3_nondev:
        raise RuntimeError(f'non-dev Stage 3 banks exist before the registry (strict): {s3_nondev[:3]}')
    new = list(slot_iter(plan))
    bad = collision_slots(new, old_vals, on_disk)
    checks.append({'check': '2_derived_seeds', 'n': len(new), 'n_old': len(old_vals), 'n_disk': len(on_disk),
                   'status': 'pass', 'detail': f'{len(bad)} slot(s) ineligible under the uint32 rule'})
    new_proto = sorted({s for g in groups.values() for s in g})
    clash = set(new_proto) & proto_disk
    if clash:
        raise RuntimeError(f'new protocol seeds already used in artifact names: {sorted(clash)[:5]}')
    checks.append({'check': '3_protocol_seeds_unused', 'n': len(new_proto), 'n_disk': len(proto_disk), 'status': 'pass'})
    old_seeds = sorted(set(range(20)) | set(OLD_DEV) | set(range(20000, 20080)) | set(range(30000, 30003)) | {8000})
    old_legacy = set().union(*(SP2.legacy_reseeds(s) for s in old_seeds))
    for name, g in groups.items():
        lg = set().union(*(SP2.legacy_reseeds(s) for s in g)) if g else set()
        if lg & old_legacy:
            raise RuntimeError(f'legacy re-seed collision for group {name}: {sorted(lg & old_legacy)[:5]}')
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            la = set().union(*(SP2.legacy_reseeds(s) for s in groups[a])) if groups[a] else set()
            lb = set().union(*(SP2.legacy_reseeds(s) for s in groups[b])) if groups[b] else set()
            if (set(groups[a]) & set(groups[b])) or (la & lb):
                raise RuntimeError(f'new seed groups {a} / {b} overlap (protocol seeds or legacy re-seeds)')
    checks.append({'check': '4_legacy_reseeds_disjoint', 'n_old': len(old_legacy), 'status': 'pass',
                   'detail': json.dumps({k: len(v) for k, v in groups.items()})})
    gseeds = sorted(set(A6_TUNE_SEEDS) | set(A6_TEST_SEEDS) | set(DEV_SEEDS))
    n_iv = 0
    for eps in GFN_EPISODES:
        n_iv += intervals_disjoint([(s, *gfn_interval(s, eps)) for s in gseeds])
    n_iv += intervals_disjoint([(s, *gfn_interval(s, max(GFN_EPISODES))) for s in gseeds])
    n_iv += intervals_disjoint([(s, *dmgg_interval(s)) for s in sorted(set(A6_TEST_SEEDS) | set(DEV_SEEDS))])
    checks.append({'check': '5_widened_trainer_intervals', 'n': n_iv, 'status': 'pass',
                   'detail': 'GFN s*10000+[0,7*11+eps); DMGG 1000+1000s+[0,12); same-seed 600/1200 share their prefix'})
    checks.append({'check': 'note_cross_experiment_numeric_overlap', 'status': 'recorded',
                   'detail': 'GFN episode seeds (0..191276) and DMGG reset seeds (1000+1000s+ti) of the A6 test seeds '
                             'coincide numerically with B1 legacy re-seeds (1000+100s+ti, 100+s+ti) of OTHER seeds; '
                             'cross-experiment, never paired; outside check 5 (plan §3.6) (review m13)'})
    return checks, bad


def write_registry(a):
    C.check_prefix(a.out_prefix, smoke=a.smoke)
    groups = {'a6_tune': list(A6_TUNE_SEEDS), 'a7': list(A7_SEEDS), 'dev': list(DEV_SEEDS)}
    plan = new_plan()
    config = {'split_codes': NEW_SPLITS, 'groups': groups, 'a6_test_seeds': list(A6_TEST_SEEDS), 'n_target': N_TARGET,
              'max_draws': MAX_DRAWS, 'salts': SALTS, 'old_salts': OLD_SALTS, 'root_entropy': hex(P.BANK_ROOT_ENTROPY),
              'trainer_seed_factor': TRAINER_SEED_FACTOR, 'bank_dirs': [str(x) for x in a.bank_dirs]}
    if C.preflight(a.out_prefix, 'mlj_s3_seedreg', config):
        return Path(a.out_prefix + '_bundle.json')
    checks, bad = check_all(plan, a.bank_dirs, a.results_dir, groups)
    rows = [{'split': sp, 'seed': s, 'target_id': ti, 'purpose': pur, 'derived_seed': v,
             'ineligible': int((sp, s, ti) in bad)} for (sp, s, ti, pur), v in slot_iter(plan)]
    slots = [{'split': sp, 'seed': s, 'target_id': ti, 'reasons': json.dumps(r)} for (sp, s, ti), r in sorted(bad.items())]
    side = Path(a.out_prefix + '_seedreg.json')
    P.atomic_write_text(side, json.dumps({'groups': groups, 'a6_test_seeds': list(A6_TEST_SEEDS),
                                          'split_codes': NEW_SPLITS, 'plan': plan, 'salts': SALTS,
                                          'ineligible_slots': [[sp, s, ti] for sp, s, ti in sorted(bad)],
                                          'checks': checks}, indent=1))
    return C.write_artifacts(a.out_prefix, 'mlj_s3_seedreg', config,
                             {'seeds': pd.DataFrame(rows), 'checks': pd.DataFrame(checks),
                              'slots': pd.DataFrame(slots, columns=['split', 'seed', 'target_id', 'reasons'])},
                             extra_files=[side])


def load_registry(path):
    """Validated registry bundle -> sidecar dict (with 'ineligible' as a set of (split, seed, slot))."""
    C.validate_bundle(path, 'mlj_s3_seedreg')
    side = json.loads(Path(str(path)[:-len('_bundle.json')] + '_seedreg.json').read_text())
    side['ineligible'] = {tuple(x) for x in side['ineligible_slots']}
    return side


def require_registered(side, split, seed):
    group = {'a6val': 'a6_tune', 'a6train': 'a6_tune'}.get(split, 'a7')
    if seed not in side['groups'][group] and seed not in side['groups']['dev']:
        raise ValueError(f'seed {seed} is not registered for split {split}')


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['registry'])
    ap.add_argument('--out-prefix', default=C.ROOT + '_seedreg')
    ap.add_argument('--bank-dirs', nargs='+', default=[str(P.BANK_DIR)],
                    help='old bank dirs; the flat Stage 3 dirs under --results-dir are always added')
    ap.add_argument('--results-dir', default=str(P.RES))
    ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    C.init_oracle('dense')                       # oracle-free kind; any Stage 3 mode validates it
    a = build_parser().parse_args(argv)
    print(write_registry(a))


if __name__ == '__main__':
    main()
