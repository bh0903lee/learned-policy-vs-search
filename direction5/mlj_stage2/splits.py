"""Fresh Stage 2 bank splits and the B2 seed registry with collision checks (plan §5 B2; audit §3 B2).

New splits (registered with the Stage 0 protocol at RUN TIME; protocol.py is not modified):
  b2eval  split code 5  — B2 evaluation targets (fresh replication population)
  b2train split code 6  — B2 training targets
  a5val   split code 7  — A5 PPO validation targets (hyper-parameter selection only; never test targets)
  a5train split code 8  — A5 PPO TUNING-run training targets (tuning seeds only)
A5 tuning seeds are 30000-30002: disjoint from the final seeds 0-19 (review N2), so no final model is a model that
was selected on validation.
Existing codes: eval 1, train 2, calib 3 (protocol), a2train 4 (mlj.stage1.a2bank).
Each new entry draws its target and warm seed from SeedSequence(BANK_ROOT_ENTROPY, spawn_key=(code, seed, tid,
purpose)) — a fresh purpose key because the split code is new. B2 protocol seeds are 20000-20079 (80 seeds).

``registry`` (a bundle, kind mlj_s2_seedreg) fixes the B2 seed list BEFORE any B2 data exist and checks:
  1. split codes are unique (incl. a2train);
  2. every derived target/warm seed of every planned new entry is distinct from every derived seed of the planned
     OLD populations (eval/train 0-19, calib, dev 9000, a2train up to MAX_DRAWS) and from every seed stored in the
     existing bank files (warm_seed, target_seed_derived);
  3. the new protocol seeds (candidate-law keys) do not occur among protocol seeds of existing bank files or
     results artifacts ('_seed<S>_' in names);
  4. legacy trainer re-seeds derived from the protocol seed (value collect 1000+100s+ti, legacy _start 100+s+ti,
     seed_everything(s) / (100+s)) of the new seeds are disjoint from those of all previously used seeds, and
     the B2 group and the A5 tuning group are disjoint from each other.
The check is STRICT on re-runs: once the new banks exist, a new registry cannot be written (their seeds are then
"already on disk"). If the registry bundle is invalidated (e.g. a producer-module edit) after banks were built,
delete the b2eval/b2train/a5val/a5train bank files first, then re-run registry and the bank jobs (review N8).

Eligibility (author decision 2026-11-11): a target is eligible ONLY if its stored G0 is connected (recomputed with
nx.is_connected from the stored graph; the warm start sometimes leaves an isolated node that degree-preserving swaps
can never repair). Outcome-independent and recorded everywhere:
  * new splits (b2eval, b2train, a5val, a5train): candidates are drawn in target-id order until the requested number of
    connected-G0 targets exists (at most max_draws(n) = 2n+10 draws); rejected ids are recorded;
  * existing splits (eval, train; fixed Stage 0/1 populations): the first n stored entries are FILTERED; the
    rejected ids are recorded and the per-seed population can be smaller than n (existing bank files are never
    extended or rewritten).

CLI (from direction5):
  python -m mlj_stage2.splits registry --out-prefix results/mlj_s2_r_mlj_s2_seedreg [--b2-seeds 80]
  python -m mlj_stage2.splits build-bank --split b2eval --seed 20000 --n 20 --bank-dir results/g0bank_r_mlj
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import networkx as nx
import pandas as pd

from mlj_stage2 import common as C

P = C.P
NEW_SPLITS = {'b2eval': 5, 'b2train': 6, 'a5val': 7, 'a5train': 8}
B2_SEED_BASE = 20000
A5_TUNE_SEEDS = (30000, 30001, 30002)
OLD_PROTOCOL_SEEDS = list(range(20)) + [9000]        # B1/A1-A4 seeds and the Stage 0 dev seed
OLD_PLAN = ([('eval', s, 20) for s in OLD_PROTOCOL_SEEDS] + [('train', s, 12) for s in OLD_PROTOCOL_SEEDS]
            + [('a2train', s, 80) for s in range(20)] + [('calib', 8000, 200)])
LEGACY_MAX_TI = 200


def register():
    from mlj.stage1 import a2bank            # registers a2train (code 4) first; import has no other side effect
    used = {k: v for k, v in P.SPLIT_CODE.items()}
    for name, code in NEW_SPLITS.items():
        if used.get(name, code) != code or code in {v for k, v in used.items() if k != name}:
            raise RuntimeError(f'split code collision for {name} ({code}): {used}')
        P.SPLIT_CODE[name] = code; used[name] = code
        P.SPLITS.setdefault(name, dict(target_seed=lambda s: None,
                                       warm_seed=lambda s, ti, _n=name: P.derived_seed(_n, s, ti, 'warm')))
    return dict(P.SPLIT_CODE), a2bank.SPLIT_CODE


register()


ELIGIBILITY_RULE = ('eligible iff the stored G0 is connected (nx.is_connected on the stored graph); new splits: draw '
                    'in target-id order until n eligible (<= 2n+10 draws); existing splits: filter the first n')


def max_draws(n):
    return 2 * int(n) + 10


def g0_connected(entry):
    return bool(nx.is_connected(P.graph_from_record(entry['graph'])))


def select_eligible(entries, n, split, seed, fixed_pool):
    """entries: validated, contiguous target ids 0..k-1. fixed_pool: filter entries[:n]; else first n eligible."""
    entries = sorted(entries, key=lambda e: e['target_id'])
    if [e['target_id'] for e in entries] != list(range(len(entries))):
        raise ValueError(f'{split} seed {seed}: bank entries are not the contiguous draw sequence')
    if fixed_pool:
        drawn = entries[:n]
        if len(drawn) != n:
            raise ValueError(f'{split} seed {seed}: fewer than {n} stored entries')
        keep = [e for e in drawn if g0_connected(e)]
    else:
        keep, drawn = [], []
        for e in entries:
            if len(keep) == n:
                break
            drawn.append(e)
            if g0_connected(e):
                keep.append(e)
        if len(keep) < n:
            raise ValueError(f'{split} seed {seed}: only {len(keep)} connected-G0 targets in {len(entries)} draws')
    rec = {'rule': ELIGIBILITY_RULE, 'split': split, 'seed': int(seed), 'n_requested': int(n), 'fixed_pool': fixed_pool,
           'n_drawn': len(drawn), 'eligible_ids': [int(e['target_id']) for e in keep],
           'rejected_ids': [int(e['target_id']) for e in drawn if e not in keep]}
    return keep, rec


def _stored_count(seed, split, bank_dir):
    f = P.bank_file(seed, split, bank_dir)
    if not f.exists():
        raise FileNotFoundError(f)
    return len(json.loads(f.read_text()).get('entries', []))


def load_eligible(seed, split, n, bank_dir):
    """Validated, eligibility-filtered entries + the eligibility record (never builds)."""
    C.require_dense()
    if split in NEW_SPLITS:
        k = _stored_count(seed, split, bank_dir)
        ents = P.load_bank(seed, split, k, bank_dir, build_if_missing=False)
        return select_eligible(ents, n, split, seed, fixed_pool=False)
    ents = P.load_bank(seed, split, n, bank_dir, build_if_missing=False)
    return select_eligible(ents, n, split, seed, fixed_pool=True)


def build_eligible(seed, split, n, bank_dir):
    """New splits only: build (resumable) in draw order until n connected-G0 targets exist."""
    if split not in NEW_SPLITS:
        raise ValueError('existing splits are never extended')
    k = n
    while True:
        ents = P.build_bank(seed, split, k, bank_dir)
        c = sum(g0_connected(e) for e in ents)
        if c >= n:
            return load_eligible(seed, split, n, bank_dir)
        if k >= max_draws(n):
            raise RuntimeError(f'{split} seed {seed}: fewer than {n} connected G0 in {k} draws')
        k = min(max_draws(n), k + (n - c))


def b2_seeds(n):
    return [B2_SEED_BASE + i for i in range(n)]


def legacy_reseeds(seed, n_ti=LEGACY_MAX_TI):
    """Integer seeds that legacy trainers derive from a protocol seed (see run_unified.train / VAL.collect)."""
    s = int(seed)
    return ({100 + s + ti for ti in range(n_ti)} | {1000 + s * 100 + ti for ti in range(n_ti)}
            | {s, 100 + s})


def derived_set(plan):
    out = {}
    for split, seed, k in plan:
        for ti in range(k):
            for pur in P.PURPOSE_CODE:
                out.setdefault(P.derived_seed(split, seed, ti, pur), []).append((split, seed, ti, pur))
    return out


def scan_existing(bank_dir, results_dir):
    """Seeds already in use on disk: derived seeds in every bank entry, protocol seeds in bank/result names."""
    derived, protocol = set(), set()
    for f in sorted(Path(bank_dir).glob('g0bank_r_mlj_seed*_*.json')):
        m = re.match(r'g0bank_r_mlj_seed(\d+)_', f.name)
        if m:
            protocol.add(int(m.group(1)))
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
    return derived, protocol


def check_registry(new_plan, old_plan, bank_dir=None, results_dir=None, new_protocol_seeds=(), groups=()):
    """Raise on any collision; return a list of check records (all must be 'pass')."""
    checks = []
    codes = list(P.SPLIT_CODE.values())
    if len(set(codes)) != len(codes):
        raise RuntimeError(f'duplicate split codes: {P.SPLIT_CODE}')
    checks.append({'check': 'split_codes_unique', 'n': len(codes), 'status': 'pass'})
    new = derived_set(new_plan)
    dup_new = {v: w for v, w in new.items() if len(w) > 1}
    if dup_new:
        raise RuntimeError(f'derived-seed collision inside the new plan: {list(dup_new.items())[:3]}')
    checks.append({'check': 'new_derived_unique', 'n': len(new), 'status': 'pass'})
    old = derived_set(old_plan)
    both = set(new) & set(old)
    if both:
        v = sorted(both)[0]
        raise RuntimeError(f'derived seed {v} of {new[v]} collides with planned old entry {old[v]}')
    checks.append({'check': 'new_vs_old_plan_derived', 'n_old': len(old), 'status': 'pass'})
    if bank_dir is not None:
        # STRICT: the registry is fixed before any new bank exists, so ANY new derived seed found on disk is a
        # collision (a registry re-run after the banks were built fails safely instead of blessing them).
        on_disk, proto_disk = scan_existing(bank_dir, results_dir)
        hit = set(new) & on_disk
        if hit:
            raise RuntimeError(f'new derived seeds already present in existing banks: {sorted(hit)[:5]}')
        checks.append({'check': 'new_vs_disk_derived', 'n_disk': len(on_disk), 'status': 'pass'})
        proto_clash = set(new_protocol_seeds) & proto_disk
        if proto_clash:
            raise RuntimeError(f'protocol seeds already used on disk: {sorted(proto_clash)[:5]}')
        checks.append({'check': 'protocol_seeds_unused_on_disk', 'n_disk': len(proto_disk), 'status': 'pass'})
    old_seeds = sorted({s for _, s, _ in old_plan} | set(OLD_PROTOCOL_SEEDS))
    old_legacy = set().union(*(legacy_reseeds(s) for s in old_seeds))
    new_legacy = set().union(*(legacy_reseeds(s) for s in new_protocol_seeds)) if new_protocol_seeds else set()
    clash = new_legacy & old_legacy
    if clash:
        raise RuntimeError(f'legacy trainer re-seed collision: {sorted(clash)[:5]}')
    checks.append({'check': 'legacy_reseeds_disjoint', 'n_old': len(old_legacy), 'n_new': len(new_legacy),
                   'status': 'pass'})
    if set(new_protocol_seeds) & set(old_seeds):
        raise RuntimeError('new protocol seeds overlap the old protocol seeds')
    checks.append({'check': 'protocol_seeds_disjoint', 'status': 'pass'})
    for i, ga in enumerate(groups):                          # e.g. B2 seeds vs A5 tuning seeds
        for gb in groups[i + 1:]:
            la = set().union(*(legacy_reseeds(s) for s in ga)) if ga else set()
            lb = set().union(*(legacy_reseeds(s) for s in gb)) if gb else set()
            if (set(ga) & set(gb)) or (la & lb):
                raise RuntimeError('new seed groups overlap (protocol seeds or legacy re-seeds)')
    checks.append({'check': 'new_groups_disjoint', 'n': len(groups), 'status': 'pass'})
    return checks


def plan_new(b2_n, eval_targets, train_targets, a5_tune_seeds, a5val_targets):
    seeds = b2_seeds(b2_n)
    # the plan covers every possible draw (max_draws), so redraws for eligibility can never collide either
    return ([('b2eval', s, max_draws(eval_targets)) for s in seeds] + [('b2train', s, max_draws(train_targets)) for s in seeds]
            + [('a5val', s, max_draws(a5val_targets)) for s in a5_tune_seeds]
            + [('a5train', s, max_draws(train_targets)) for s in a5_tune_seeds]), seeds


def write_registry(a):
    C.guard_smoke(9000, 0, 0, a.smoke, a.out_prefix) if a.smoke else C.check_prefix(a.out_prefix)
    new_plan, seeds = plan_new(a.b2_seeds, a.eval_targets, a.train_targets, a.a5_tune_seeds, a.a5val_targets)
    config = {'b2_seeds': seeds, 'eval_targets': a.eval_targets, 'train_targets': a.train_targets,
              'a5_tune_seeds': a.a5_tune_seeds, 'a5val_targets': a.a5val_targets, 'split_codes': NEW_SPLITS,
              'old_plan': OLD_PLAN, 'root_entropy': hex(P.BANK_ROOT_ENTROPY), 'eligibility': ELIGIBILITY_RULE}
    if C.preflight(a.out_prefix, 'mlj_s2_seedreg', config):
        return Path(a.out_prefix + '_bundle.json')
    checks = check_registry(new_plan, OLD_PLAN, a.bank_dir, a.results_dir, seeds + list(a.a5_tune_seeds),
                            groups=(seeds, list(a.a5_tune_seeds)))
    rows = [{'split': sp, 'seed': s, 'target_id': ti, 'purpose': pur, 'derived_seed': P.derived_seed(sp, s, ti, pur)}
            for sp, s, k in new_plan for ti in range(k) for pur in P.PURPOSE_CODE]
    side = Path(a.out_prefix + '_seedreg.json')
    P.atomic_write_text(side, json.dumps({'b2_seeds': seeds, 'a5_tune_seeds': a.a5_tune_seeds, 'split_codes': NEW_SPLITS,
                                          'plan': new_plan, 'checks': checks}, indent=1))
    return C.write_artifacts(a.out_prefix, 'mlj_s2_seedreg', config,
                             {'seeds': pd.DataFrame(rows), 'checks': pd.DataFrame(checks)}, extra_files=[side])


def load_registry_bundle(path):
    """Validated seed registry (B2 producers require it)."""
    b = C.validate_bundle(path, 'mlj_s2_seedreg')
    side = json.loads(Path(str(path)[:-len('_bundle.json')] + '_seedreg.json').read_text())
    return b, side


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['registry', 'build-bank', 'validate-bank'])
    ap.add_argument('--out-prefix', default=C.ROOT + '_seedreg')
    ap.add_argument('--b2-seeds', type=int, default=80)
    ap.add_argument('--eval-targets', type=int, default=20)
    ap.add_argument('--train-targets', type=int, default=12)
    ap.add_argument('--a5-tune-seeds', type=int, nargs='*', default=list(A5_TUNE_SEEDS))
    ap.add_argument('--a5val-targets', type=int, default=12)
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--results-dir', default=str(P.RES))
    ap.add_argument('--split', choices=sorted(NEW_SPLITS), default='b2eval')
    ap.add_argument('--seed', type=int, default=B2_SEED_BASE)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed-registry', help='registry bundle (required for b2 splits outside smoke)')
    ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    C.init_dense()
    a = build_parser().parse_args(argv)
    if a.action == 'registry':
        print(write_registry(a)); return
    if a.smoke and (a.seed not in C.DEV_SEEDS or a.n > 3):
        raise ValueError('bank smoke: dev seed, <=3 entries')
    if not a.smoke:
        if not a.seed_registry:
            raise ValueError('new-split banks require --seed-registry (fixed before any new bank exists)')
        _, side = load_registry_bundle(a.seed_registry)
        allowed = side['b2_seeds'] if a.split.startswith('b2') else side['a5_tune_seeds']
        if a.seed not in allowed:
            raise ValueError(f'seed {a.seed} is not registered for split {a.split}')
    ents, rec = (build_eligible if a.action == 'build-bank' else load_eligible)(a.seed, a.split, a.n, a.bank_dir)
    print(f'{a.action}: {len(ents)} eligible {a.split} entries for seed {a.seed}; drawn {rec["n_drawn"]}, '
          f'rejected (disconnected G0) {rec["rejected_ids"]}')


if __name__ == '__main__':
    main()
