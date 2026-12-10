"""Stage 4 splits, seed registry and collision checks (plan §2.10).

Splits (registered with the Stage 0 protocol at RUN TIME; protocol.py is not modified):
  s4train    code 14  `bud` D-axis training targets (B1 train law, no filter)      target_id = 12 + slot, slot 0-179
  s4a2train  code 15  `bud` D-axis tight-imitation targets (W(G0) > 1)             target_id = 80 + slot, slot 0-239
  s4feval    code 16  `fam` evaluation targets                                      target_id = 7*slot + family
  s4ftrain   code 17  `fam` value/BC/S4 training targets                            target_id = 7*slot + family
  s4fa2train code 18  `fam` tight-imitation training targets (W(G0) > 1)            target_id = 7*slot + family
Existing codes 1-13 (Stage 0-3) are registered by importing mlj_stage3.registry (import only; its checks are
re-implemented here for the Stage 4 plan).
Seeds: benchmark cell 0-19 (existing eval/train/a2train banks are read only; D-axis slots are new); `fam` protocol
seeds 60000-60019; dev / smoke / pilot 19100-19109; `orc`(b) uses the Protocol A legacy law of seeds 0-9. No tuning.
Salts: witness sample 953, noised-swap stream 957, connectivity-repair stream 958 (all differ from the existing ones).

Checks (``check_all``; the registry bundle is written only if all pass):
  1. split codes unique (incl. 1-13);
  2. derived target / warm seeds of every planned new slot vs every planned OLD population (Stage 0-3 plans incl.
     their dev ranges) and every derived seed stored in existing bank files. UINT32 RULE (fixed, outcome-independent):
     a new slot whose derived seed collides is recorded INELIGIBLE and skipped by the builders (it still counts as a
     draw). Non-dev Stage 4 banks must not exist before the registry (strict);
  3. new protocol seeds (60000-60019, 19100-19109) do not occur in existing artifact names (Stage 4's own
     r_mlj_s4_ artifacts are not counted, so the registry can be re-issued after the pilot);
  4. legacy trainer re-seeds of the new `fam` protocol seeds are disjoint from those of all previously used seeds
     and from the dev group (the dev seeds' overlap with the Stage 3 dev seeds is recorded; D-axis runs reuse seeds 0-19 by design; their within-group overlap for slot indices
     >= 100 is a property of the frozen trainer rule 1000 + 100 s + ti and is RECORDED, not an error);
  5. witness chain seeds of the `fam` sample are disjoint from the Stage 1 / Stage 3 witness chains;
  6. target_id unique inside every training set (`fam` mixed 14, family-alone 12, `bud` D-axis 48 / 192 and the
     tight D4 set a2train + s4a2train);
  7. evaluation and training slots share no derived target seed (so no evaluation target can be a training target);
     the entry-digest check itself runs in every job (``common.assert_no_leak``) and in the analysis registries.

CLI (from direction5):
  python -m mlj_stage4.registry registry --out-prefix results/mlj_s4_r_mlj_s4_seedreg
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage3 import registry as _REG3        # noqa: F401  (import registers split codes 4-13)
from mlj_stage4 import common as C

P = C.P
NEW_SPLITS = {'s4train': 14, 's4a2train': 15, 's4feval': 16, 's4ftrain': 17, 's4fa2train': 18}
BENCH_SEEDS = tuple(range(20))
FAM_SEEDS = tuple(range(60000, 60020))
WITNESS_SEEDS = tuple(range(60000, 60010))
ORCB_SEEDS = tuple(range(10))
DEV_SEEDS = tuple(C.DEV_SEEDS)
N_FAMILIES = 7
SALTS = {'witness_pick': 953, 'noise_stream': 957, 'repair_stream': 958}
OLD_SALTS = {'s1_witness_sa': 913, 's1_witness_mh': 914, 's1_witness_pop': 919, 's1_misc': 920, 'w2_pop': 929,
             'w2_sa': 933, 'w2_mh': 934, 'gfn_sample': 941, 'random_bo6': 943, 'mh_sa': 947, 'dmgg_redraw': 949,
             'witness_pick_s3': 951, 'pf_a': 971, 'pf_b': 972}
ID_OFFSET = {'s4train': 12, 's4a2train': 80}
BUD_SLOTS = {'s4train': 180, 's4a2train': 240}        # max draws (slots) per seed
BUD_A2_N = 36                                         # eligible s4a2train targets for tight D4 (12 + 36 = 48)
FAM_MAX_SLOT = {'s4feval': 12, 's4ftrain': 20, 's4fa2train': 60}   # max draws per family (largest rule)
LEGACY_MAX_TI = 200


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


def fam_tid(slot, family_index):
    return N_FAMILIES * int(slot) + int(family_index)


def fam_slot(tid):
    return int(tid) // N_FAMILIES, int(tid) % N_FAMILIES


def bud_tid(split, slot):
    return ID_OFFSET[split] + int(slot)


def new_slots(bench=BENCH_SEEDS, fam=FAM_SEEDS, dev=DEV_SEEDS):
    """Every planned new slot as (split, seed, target_id)."""
    out = []
    for s in list(bench) + list(dev):
        out += [('s4train', s, bud_tid('s4train', i)) for i in range(BUD_SLOTS['s4train'])]
        out += [('s4a2train', s, bud_tid('s4a2train', i)) for i in range(BUD_SLOTS['s4a2train'])]
    for s in list(fam) + list(dev):
        for sp, k in FAM_MAX_SLOT.items():
            out += [(sp, s, fam_tid(i, f)) for i in range(k) for f in range(N_FAMILIES)]
    return out


def old_plan():
    """Planned OLD populations (split, seed, max slots) of Stage 0-3 incl. their declared dev ranges."""
    out = [(sp, s, 50) for sp in ('eval', 'train') for s in range(20)]
    out += [('a2train', s, 80) for s in range(20)] + [('calib', 8000, 200)]
    out += [('b2eval', s, 50) for s in range(20000, 20080)] + [('b2train', s, 34) for s in range(20000, 20080)]
    out += [('a5val', s, 34) for s in range(30000, 30003)] + [('a5train', s, 34) for s in range(30000, 30003)]
    for s in range(9000, 10000):
        out += [('eval', s, 50), ('train', s, 34), ('a2train', s, 80), ('b2eval', s, 50), ('b2train', s, 34),
                ('a5val', s, 34), ('a5train', s, 34)]
    for s in range(40000, 40005):
        out += [('a6val', s, 50), ('a6train', s, 12)]
    for s in list(range(50000, 50020)) + list(range(19000, 19010)):
        out += [('a7eval', s, 50), ('a7train', s, 34), ('a7a2train', s, 80)]
    for s in range(19000, 19010):
        out += [('a6val', s, 50), ('a6train', s, 12)]
    return out


def derived(split, seed, tid):
    return {pur: P.derived_seed(split, seed, tid, pur) for pur in P.PURPOSE_CODE}


def scan_disk(bank_dirs, results_dir, dev_seeds=DEV_SEEDS):
    """Derived seeds stored in existing bank files and protocol seeds in bank / result names. Stage 4 dev banks are
    skipped; non-dev Stage 4 banks are reported (strict rule)."""
    derived_vals, protocol, s4_nondev = set(), set(), []
    dirs = list(bank_dirs)
    if results_dir and Path(results_dir).exists():
        dirs += [str(p) for p in sorted(Path(results_dir).glob('g0bank_r_mlj*')) if p.is_dir()]
    for d in dict.fromkeys(dirs):
        d = Path(d)
        if not d.exists():
            continue
        for f in sorted(d.rglob('g0bank_r_mlj_seed*_*.json')):
            if f.name.endswith(('_s3.json', '_s4.json')):
                continue
            m = re.match(r'g0bank_r_mlj_seed(\d+)_', f.name)
            seed = int(m.group(1)) if m else None
            is_s4 = 'g0bank_r_mlj_s4' in str(f)
            if is_s4:
                if seed in dev_seeds:
                    continue
                if 'g0bank_r_mlj_s4_orc' not in str(f):
                    s4_nondev.append(str(f))
                continue
            if seed is not None:
                protocol.add(seed)
            try:
                bank = json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            for e in bank.get('entries', []) + bank.get('candidates', []):
                for k in ('warm_seed', 'target_seed_derived'):
                    if isinstance(e.get(k), int):
                        derived_vals.add(e[k])
    if results_dir and Path(results_dir).exists():
        for f in Path(results_dir).iterdir():
            if C.TAG_PREFIX in f.name:              # Stage 4's own artifacts (pilot / earlier attempts) are not 'old'
                continue
            for m in re.finditer(r'_seed(\d+)(?:_|\.|$)', f.name):
                protocol.add(int(m.group(1)))
    return derived_vals, protocol, s4_nondev


def collision_slots(slots, old_values, disk_values):
    """UINT32 rule: a slot whose derived seed equals an old / on-disk seed or an EARLIER new slot's is ineligible."""
    seen, bad = {}, {}
    for split, seed, tid in slots:
        for pur, v in derived(split, seed, tid).items():
            reason = None
            if v in old_values:
                reason = 'old_plan'
            elif v in disk_values:
                reason = 'on_disk'
            elif v in seen and seen[v][:3] != (split, seed, tid):
                reason = f'new_plan:{seen[v]}'
            if reason:
                bad.setdefault((split, seed, tid), []).append({'purpose': pur, 'derived_seed': v, 'reason': reason})
            seen.setdefault(v, (split, seed, tid, pur))
    return bad


def legacy_reseeds(seed, n_ti=LEGACY_MAX_TI):
    """Integer seeds the legacy trainers derive from a protocol seed (run_unified.train / VAL.collect)."""
    s = int(seed)
    return ({100 + s + ti for ti in range(n_ti)} | {1000 + s * 100 + ti for ti in range(n_ti)} | {s, 100 + s})


def training_sets():
    """target_id lists of every Stage 4 training set definition (check 6)."""
    out = {'fam_mixed_14': [fam_tid(i, f) for f in range(N_FAMILIES) for i in range(2)],
           'fam_mixed_14_worst_slots': [fam_tid(i, f) for f in range(N_FAMILIES)
                                        for i in (FAM_MAX_SLOT['s4fa2train'] - 2, FAM_MAX_SLOT['s4fa2train'] - 1)],
           'fam_alone_12': [fam_tid(i, 1) for i in range(12)]}
    for m in (4, 16):
        out[f'bud_D{m}_train'] = list(range(12)) + [bud_tid('s4train', i) for i in range(12 * (m - 1))]
    out['bud_D4_a2train'] = list(range(80)) + [bud_tid('s4a2train', i) for i in range(BUD_SLOTS['s4a2train'])]
    return out


def witness_chain_seeds(seeds, tids):
    from mlj_ops import witness_v2 as WV2        # import installs plain dense; callers re-check their oracle
    return {WV2.chain_seed(s, t, solver, r) for s in seeds for t in tids for solver, r in WV2.RUNS}


def check_all(bank_dirs, results_dir, groups, slots=None, old=None):
    checks = []
    codes = list(P.SPLIT_CODE.values())
    if len(set(codes)) != len(codes) or any(P.SPLIT_CODE.get(k) != v for k, v in NEW_SPLITS.items()):
        raise RuntimeError(f'split codes not unique / not registered: {P.SPLIT_CODE}')
    checks.append({'check': '1_split_codes_unique', 'n': len(codes), 'status': 'pass', 'detail': json.dumps(P.SPLIT_CODE)})
    salts = list(SALTS.values()) + list(OLD_SALTS.values())
    if len(set(salts)) != len(salts):
        raise RuntimeError('stream salt collision')
    checks.append({'check': 'salts_unique', 'n': len(salts), 'status': 'pass', 'detail': json.dumps(SALTS)})
    old = old_plan() if old is None else old
    old_vals = {P.derived_seed(sp, s, ti, pur) for sp, s, k in old for ti in range(k) for pur in P.PURPOSE_CODE}
    on_disk, proto_disk, s4_nondev = scan_disk(bank_dirs, results_dir)
    if s4_nondev:
        raise RuntimeError(f'non-dev Stage 4 banks exist before the registry (strict): {s4_nondev[:3]}')
    slots = new_slots() if slots is None else slots
    bad = collision_slots(slots, old_vals, on_disk)
    checks.append({'check': '2_derived_seeds', 'n': len(slots), 'n_old': len(old_vals), 'n_disk': len(on_disk),
                   'status': 'pass', 'detail': f'{len(bad)} slot(s) ineligible under the uint32 rule'})
    new_proto = sorted(set(groups['fam']) | set(groups['dev']))
    clash = set(new_proto) & proto_disk
    if clash:
        raise RuntimeError(f'new protocol seeds already used in artifact names: {sorted(clash)[:5]}')
    checks.append({'check': '3_protocol_seeds_unused', 'n': len(new_proto), 'n_disk': len(proto_disk), 'status': 'pass'})
    old_seeds = sorted(set(range(20)) | set(range(9000, 10000)) | set(range(20000, 20080)) | set(range(30000, 30003))
                       | {8000} | set(range(40000, 40005)) | set(range(50000, 50020)) | set(range(19000, 19010)))
    old_legacy = set().union(*(legacy_reseeds(s) for s in old_seeds))
    lg = {n: (set().union(*(legacy_reseeds(s) for s in groups[n])) if groups[n] else set()) for n in ('fam', 'dev')}
    if lg['fam'] & old_legacy:
        raise RuntimeError(f'legacy re-seed collision for group fam: {sorted(lg["fam"] & old_legacy)[:5]}')
    if (set(groups['fam']) & set(groups['dev'])) or (lg['fam'] & lg['dev']):
        raise RuntimeError('new seed groups fam / dev overlap (protocol seeds or legacy re-seeds)')
    checks.append({'check': '4_legacy_reseeds_disjoint', 'n_old': len(old_legacy), 'status': 'pass',
                   'detail': json.dumps({k: len(v) for k, v in lg.items()})})
    checks.append({'check': 'note_dev_reseed_overlap', 'status': 'recorded', 'n': len(lg['dev'] & old_legacy),
                   'detail': 'dev seeds 19100-19109: legacy re-seeds 100 + s + ti overlap those of the Stage 3 dev '
                             'seeds 19000-19009 (dev / smoke / pilot artifacts only; never analysed, never paired)'})
    checks.append({'check': 'note_bud_D_axis_reseed_overlap', 'status': 'recorded',
                   'detail': 'D-axis value collection uses VAL.collect seeds 1000 + 100 s + ti with ti < 12 m; for '
                             'm = 16 (ti up to 191) these overlap the ranges of seeds s+1 (frozen trainer rule; '
                             'different targets and start graphs; never paired)'})
    fam_tids = sorted({fam_tid(i, f) for i in range(FAM_MAX_SLOT['s4feval']) for f in range(N_FAMILIES)})
    new_chain = witness_chain_seeds(groups['witness'], fam_tids)
    old_chain = witness_chain_seeds(list(range(20)) + list(range(50000, 50010)) + list(range(19000, 19010)),
                                    range(50))
    if new_chain & old_chain:
        raise RuntimeError(f'witness chain seed collision: {sorted(new_chain & old_chain)[:5]}')
    checks.append({'check': '5_witness_chain_seeds', 'n': len(new_chain), 'n_old': len(old_chain), 'status': 'pass'})
    for name, ids in training_sets().items():
        if len(set(ids)) != len(ids):
            raise RuntimeError(f'target_id not unique in training set {name}')
    checks.append({'check': '6_train_target_ids_unique', 'n': len(training_sets()), 'status': 'pass',
                   'detail': json.dumps({k: len(v) for k, v in training_sets().items()})})
    ev = {P.derived_seed(sp, s, t, 'target') for sp, s, t in slots if sp == 's4feval'}
    ev |= {P.derived_seed('eval', s, t, 'target') for s in BENCH_SEEDS for t in range(50)}
    tr = {P.derived_seed(sp, s, t, 'target') for sp, s, t in slots if sp != 's4feval'}
    tr |= {P.derived_seed(sp, s, t, 'target') for sp, k in (('train', 50), ('a2train', 80)) for s in BENCH_SEEDS
           for t in range(k)}
    if ev & tr:
        raise RuntimeError('an evaluation slot shares its derived target seed with a training slot')
    checks.append({'check': '7_eval_train_target_seeds_disjoint', 'n': len(ev), 'n_train': len(tr), 'status': 'pass',
                   'detail': 'entry-digest check: common.assert_no_leak in every job + analysis registries'})
    return checks, bad


def write_registry(a):
    C.check_prefix(a.out_prefix)
    groups = {'bench': list(BENCH_SEEDS), 'fam': list(FAM_SEEDS), 'witness': list(WITNESS_SEEDS),
              'orcb': list(ORCB_SEEDS), 'dev': list(DEV_SEEDS)}
    config = {'split_codes': NEW_SPLITS, 'groups': groups, 'id_offset': ID_OFFSET, 'bud_slots': BUD_SLOTS,
              'fam_max_slot': FAM_MAX_SLOT, 'n_families': N_FAMILIES, 'salts': SALTS, 'old_salts': OLD_SALTS,
              'root_entropy': hex(P.BANK_ROOT_ENTROPY), 'bank_dirs': [str(x) for x in a.bank_dirs]}
    if C.preflight(a.out_prefix, 'mlj_s4_seedreg', config):
        return Path(a.out_prefix + '_bundle.json')
    checks, bad = check_all(a.bank_dirs, a.results_dir, groups)
    slots = new_slots()
    rows = [{'split': sp, 'seed': s, 'target_id': t, **{f'derived_{p}': v for p, v in derived(sp, s, t).items()},
             'ineligible': int((sp, s, t) in bad)} for sp, s, t in slots]
    bad_rows = [{'split': sp, 'seed': s, 'target_id': t, 'reasons': json.dumps(r)} for (sp, s, t), r in sorted(bad.items())]
    side = Path(a.out_prefix + '_seedreg.json')
    P.atomic_write_text(side, json.dumps({'groups': groups, 'split_codes': NEW_SPLITS, 'salts': SALTS,
                                          'ineligible_slots': [[sp, s, t] for sp, s, t in sorted(bad)],
                                          'checks': checks, 'registry_py_sha256': C.file_digest(__file__)}, indent=1))
    return C.write_artifacts(a.out_prefix, 'mlj_s4_seedreg', config,
                             {'seeds': pd.DataFrame(rows), 'checks': pd.DataFrame(checks),
                              'slots': pd.DataFrame(bad_rows, columns=['split', 'seed', 'target_id', 'reasons'])},
                             extra_files=[side])


def load_registry(path):
    """Validated registry bundle -> sidecar dict (with 'ineligible' as a set of (split, seed, target_id))."""
    C.validate_bundle(path, 'mlj_s4_seedreg')
    side = json.loads(Path(str(path)[:-len('_bundle.json')] + '_seedreg.json').read_text())
    side['ineligible'] = {tuple(x) for x in side['ineligible_slots']}
    return side


def ineligible_for(path, split, seed, prefix_relaxed):
    """Collision slots of (split, seed) from the validated registry. Dev-seed (smoke / pilot) builds may run
    without a registry (recorded)."""
    if path:
        side = load_registry(path)
        group = 'bench' if split in ID_OFFSET else 'fam'
        if seed not in side['groups'][group] and seed not in side['groups']['dev']:
            raise ValueError(f'seed {seed} is not registered for split {split}')
        return {t for (sp, s, t) in side['ineligible'] if sp == split and s == seed}, P.file_sha256(path)
    if not (prefix_relaxed and seed in C.DEV_SEEDS):
        raise ValueError('non-dev bank builds require --seed-registry')
    return set(), 'none(dev)'


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['registry'])
    ap.add_argument('--out-prefix', default=C.ROOT + '_seedreg')
    ap.add_argument('--bank-dirs', nargs='+', default=[str(P.BANK_DIR)])
    ap.add_argument('--results-dir', default=str(P.RES))
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init('dense', 'one')
    print(write_registry(a))
    C.require('dense')


if __name__ == '__main__':
    main()
