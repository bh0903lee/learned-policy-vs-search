"""`gridb` (plan §12.1, §12.4-1/2/3/7/10): training budget in other (N, <k>) cells. Oracle dense-csrell, generator one.

Cells and seeds: N200_k4, N200_k8, N200_k10, N400_k6 (seeds 50000-50019), N800_k6 (seeds 50000-50009).
Bank ``s5ca2train`` (split code 22): per cell ``results/g0bank_r_mlj_s5_grid_<cell>/``; slots in order until 36 targets
have W(G0) > 1 (at most 200 draws); target_id = 2000 + slot; entries made by the UNMODIFIED Stage 3 cell builder
(``mlj_stage3.regimes.build_entry_cell``: the cell's WS target law and legacy warm start in the cell context).
N400_k6 has no Stage 3 a7a2train bank: the frozen Stage 3 CLI builds its 12 into the NEW root
``results/g0bank_r_mlj_s5_grid_N400_k6`` (``python -m mlj_stage3.regimes build-bank --cell N400_k6 --split a7a2train
--bank-root results/g0bank_r_mlj_s5_grid_N400_k6 ...``); the Stage 3 tight guard (N in {200, 800}) is widened in this
copy only.
Arms (one bundle per (cell, seed, arm); evaluation = the cell's a7eval targets, 20 per seed):
  dagger_tight_D4   a7a2train 12 + s5ca2train 36 = 48 targets, quota 10,000 per target, updates 1,200
  dagger_tight_1x   (N400_k6 only) a7a2train 12, updates 300 (the Stage 3 A2 recipe)
  wgreedy_K32       full-pool W-greedy (score W, K = 32)
  wgreedy_K6_tn / random_tn   (N400_k6 only) the T_N = 120 re-runs of the stored T = 60 arms
  frozen_bench_D4   the benchmark-cell Stage 4 tight D4 model of seed s - 50000, evaluated in the cell (transfer)
T: main T = 60; N400_k6 and N800_k6 run ONE rollout to T_N (120; N800: Stage 3 t_scaled = 240) and report its exact
T = 60 prefix as the main tables (``mlj_stage3.a7_cells.split_prefix``) plus *_tn tables.
Memory wait as s5_run (needs: N200 D4 9.3, N400 1x 6, N400 D4 18.4, N800 D4 34.5 GB; pilot measures RSS).

CLI (from direction5):
  python -m mlj_stage5.grid_run bank --cell N200_k4 --seed 50000 --seed-registry results/mlj_s5_r_mlj_s5_seedreg_nas_bundle.json
  python -m mlj_stage5.grid_run arm --cell N200_k4 --seed 50000 --arm dagger_tight_D4 \
      --out-prefix results/mlj_s5_r_mlj_s5_gridb_N200_k4_dagger_tight_D4_seed50000
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd

from mlj_stage2 import cells as CELLS2
from mlj_stage3 import a7_cells as A7
from mlj_stage3 import regimes as RG
from mlj_stage4 import arms as A
from mlj_stage5 import banks as B
from mlj_stage5 import common as C
from mlj_stage5 import registry as REG

P = C.P
ORACLE_MODE = 'dense-csrell'
CELLS = {'N200_k4': (200, 4), 'N200_k8': (200, 8), 'N200_k10': (200, 10), 'N400_k6': (400, 6), 'N800_k6': (800, 6)}
SEEDS = {c: tuple(range(50000, 50010 if c == 'N800_k6' else 50020)) for c in CELLS}
TN = {'N400_k6': 120, 'N800_k6': RG.t_scaled(800, 6)}
SPLIT = 's5ca2train'
N_NEW, MAX_DRAWS, ID0 = 36, 200, 2000
ARMS = ('dagger_tight_D4', 'dagger_tight_1x', 'wgreedy_K32', 'wgreedy_K6_tn', 'random_tn', 'frozen_bench_D4')
MEM = {('N200', 'D4'): 9.3, ('N400', '1x'): 6.0, ('N400', 'D4'): 18.4, ('N800', 'D4'): 34.5}
BENCH_D4 = 'results/mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed{s}'


def grid_dir(cell, root='results'):
    return Path(root) / f'g0bank_r_mlj_s5_grid_{cell}'


def a2_root(cell, root='results'):
    """Bank root of the cell's a7a2train (Stage 3's for N200 / N800; the new Stage 5 root for N400)."""
    return str(grid_dir(cell, root)) if cell == 'N400_k6' else root


# ───────────────────────────── s5ca2train bank ─────────────────────────────
def build_ca2(cell, seed, bank_dir, ineligible=frozenset(), registry_id='', n=N_NEW, max_draws=MAX_DRAWS):
    C.require(ORACLE_MODE)
    N, k = CELLS[cell]
    rule = {'n': int(n), 'max_draws': int(max_draws), 'filter': 'w0', 'cell': cell, 'N': N, 'kbar': k}
    bf = B.bank_file(bank_dir, seed, SPLIT)
    with B.locked(bf):
        bank, side = B.read_raw(bank_dir, seed, SPLIT)
        P._check_bank_oracle(bank, bf)
        if side is not None:
            B.check_side(side, bank, seed, SPLIT, f'{Path(bank_dir).name}/{SPLIT}/seed{seed}')
            if side.get('rule') != rule:
                raise ValueError('existing bank was built under another rule')
        have = {e['target_id']: e for e in bank['entries']}
        slots = list(side['slots']) if side else []
        sessions = bank.get('meta', {}).get('build_sessions', []); t_s, c_s, built = time.time(), time.process_time(), 0
        while True:
            summ = B.first_eligible(slots, rule['n'])
            if len(summ['eligible_ids']) >= rule['n'] or len(slots) >= rule['max_draws']:
                break
            tid = ID0 + len(slots)
            if tid in ineligible:
                slots.append({'target_id': tid, 'slot': len(slots), 'status': 'skipped_collision', 'eligible': False})
            else:
                e, wsd = RG.build_entry_cell(seed, SPLIT, tid, N, k)
                P.validate_entry(e, 'grid_bank', bank_file_entry=True)
                have[tid] = e; built += 1
                slots.append({'target_id': tid, 'slot': len(slots), 'status': 'built', 'eligible': bool(C.w0(e) > 1.0),
                              'connected': bool(C.C4.g0_connected(e)), 'W0': C.w0(e), 'entry_digest': e['entry_digest'],
                              'build_cpu_s': e['build_cpu_s'], **wsd})
            B.write(bank_dir, seed, SPLIT, have,
                    {'kind': 's5grid', 'rule': rule, 'registry_id': registry_id, 'slots': slots,
                     'summary': B.first_eligible(slots, rule['n'])}, {'cell': cell, 'rng_design': P.BANK_RNG_DESIGN},
                    sessions + [{'attempt_id': P.ATTEMPT_ID, 'entries_built': built, 'wall_s': round(time.time() - t_s, 3),
                                 'cpu_s': round(time.process_time() - c_s, 3)}])
    return load_ca2(cell, seed, bank_dir)


def load_ca2(cell, seed, bank_dir, n=None):
    C.require(ORACLE_MODE)
    N, k = CELLS[cell]
    by, side = B.load(bank_dir, seed, SPLIT, expect={'kind': 's5grid'})
    if (side['rule']['N'], side['rule']['kbar']) != (N, k):
        raise ValueError(f'{bank_dir}: bank of another cell')
    for e in by.values():
        if e['n_nodes'] != N or abs(2 * e['n_edges'] / e['n_nodes'] - k) > RG.KBAR_TOL:
            raise ValueError(f'{cell}: entry t{e["target_id"]} does not belong to the cell')
    for s in side['slots']:
        if s['status'] == 'built' and bool(C.w0(by[s['target_id']]) > 1.0) != s['eligible']:
            raise ValueError('recorded eligibility not reproduced')
    summ = B.first_eligible(side['slots'], side['rule']['n'])
    if summ != side['summary']:
        raise ValueError('sidecar summary not reproduced')
    from mlj_stage5 import s5_bank as SB
    SB.require_complete(summ, len(side['slots']), side['rule']['n'], side['rule']['max_draws'], f'{bank_dir}/seed{seed}')
    ids = summ['eligible_ids'][:n] if n is not None else summ['eligible_ids']
    return [by[t] for t in ids], {**summ, 'cell': cell, 'seed': seed, 'sidecar_digest': side['digest'],
                                  'registry_id': side.get('registry_id')}


# ───────────────────────────── arms ─────────────────────────────
def training_set(cell, seed, mult, root='results', base=12):
    """root: the parent of the Stage 5 grid folders (and, for N200 / N800, of Stage 3's a7a2train banks)."""
    tr, trec = RG.load_bank(cell, 'a7a2train', seed, a2_root(cell, root) if cell == 'N400_k6' else 'results'); tr = tr[:base]
    rec = {'a7a2train_ids': [e['target_id'] for e in tr], 'a7a2train_record': trec, 'n_a7': len(tr), 'n_new': 0}
    if mult > 1:
        new, nrec = load_ca2(cell, seed, grid_dir(cell, root))
        need = base * (mult - 1); new = new[:need]
        rec.update(new_ids=[e['target_id'] for e in new], new_record=nrec, n_new=len(new), short=max(0, need - len(new)))
        tr = tr + new
    C.assert_unique_ids(tr, f'gridb {cell}')
    return tr, rec


def load_transfer(bundle, seed):
    """Policy of a Stage 1 / 4 / 5 tight evaluation bundle, without the installed-oracle check (models trained under
    dense are evaluated under dense-csrell: bit-identical exact metrics); the training fingerprint is recomputed."""
    from mlj_stage5 import real_run as RR
    return RR.load_policy_any(bundle, seed)


def evaluate(ev, kind, T, K, score, seed, meta, kw, tn):
    if not tn:
        return CELLS2.evaluate(ev, kind, T, K, score, seed, meta, **kw)
    full = CELLS2.evaluate(ev, kind, tn, K, score, seed, {**meta, 'eval_T': tn, 'tscale': 1}, **kw)
    pre = A7.split_prefix(full, T, {**meta, 'tscale': 1, 'prefix_of_T': tn})
    return {'bands': pre['bands'], 'targets': pre['targets'], 'traj': full['traj'], 'bands_tn': full['bands'],
            'targets_tn': full['targets']}


def cmd_arm(a):
    C.guard(a.seed, a.out_prefix, 'one') if a.seed in C.DEV_SEEDS else C.check_prefix(a.out_prefix, 'one')
    pilot = C.is_pilot(a.out_prefix)
    N, k = CELLS[a.cell]
    if not pilot:
        if a.seed not in SEEDS[a.cell]:
            raise ValueError(f'{a.cell}: seeds {SEEDS[a.cell][0]}-{SEEDS[a.cell][-1]}')
        if a.arm in ('dagger_tight_1x', 'wgreedy_K6_tn', 'random_tn') and a.cell != 'N400_k6':
            raise ValueError(f'{a.arm} is an N400_k6 arm')
        C.fixed(a.out_prefix, quota=(a.quota, A.TIGHT['quota']), eval_targets=(a.eval_targets, 20),
                mem_need_gb=(a.mem_need_gb, None), grid_root=(a.grid_root, 'results'))
    tn = 0 if a.no_tn else TN.get(a.cell, 0)
    ev, erec = RG.load_bank(a.cell, 'a7eval', a.seed, a.bank_root); ev = ev[:a.eval_targets]
    tr, trec, ck, inputs = [], None, None, []
    mult = 4 if a.arm == 'dagger_tight_D4' else 1
    if a.arm.startswith('dagger_tight'):
        tr, trec = training_set(a.cell, a.seed, mult, a.grid_root)
        C.assert_no_leak(ev, tr, f'gridb {a.cell}')
    config = {**{x: v for x, v in vars(a).items() if x not in ('bank_root', 'grid_root', 'mem_max_wait_h', 'mem_priority', 'cmd')}, 'experiment': 'gridb',
              'N': N, 'kbar': k, 'T_N': tn, 'mult': mult, 'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr),
              'eval_record': erec, 'training_set': trec}
    if a.arm == 'frozen_bench_D4':
        src = Path(BENCH_D4.format(s=a.seed - 50000) + '_bundle.json'); inputs.append(src)
        config['frozen_bundle_sha256'] = P.file_sha256(src)
    if C.preflight(a.out_prefix, 'mlj_s5_arm', config):
        return
    if C.is_excluded(a.out_prefix):
        print('[skip] excluded by rule'); return
    meta = {**CELLS2.eval_meta(a.seed, a.arm, 60, 6, 'W', 'a7eval'), 'arm': a.arm, 'cell': a.cell, 'N': N, 'kbar': k,
            'experiment': 'gridb'}
    kw, mw = {}, None
    if a.arm.startswith('dagger_tight'):
        if trec.get('short'):
            print(f'[gridb] {a.cell} seed {a.seed}: s5ca2train short by {trec["short"]} (exhaustion rule: trained on found)')
        size = 'N200' if N == 200 else f'N{N}'
        need = a.mem_need_gb if a.mem_need_gb is not None else MEM.get((size, 'D4' if mult == 4 else '1x'), 6.0)
        mw = C.mem_wait(need, Path(a.out_prefix).name, priority=a.mem_priority, max_wait_s=a.mem_max_wait_h * 3600)
        path = a.out_prefix + '_model.pt'
        xm = {'experiment': 'gridb', 'cell': a.cell, 'N': N, 'kbar': k, 'mult': mult, 'train_split': 'a7a2train+s5ca2train'}
        try:
            with RG.cell_context(N, k):
                ck = A.train_tight('dagger_tight', a.seed, tr, path, {'quota': a.quota, 'updates': a.updates or 300 * mult,
                                                                       'train_T': 60}, xm)
        except A.Excluded as ex:
            C.write_excluded(a.out_prefix, config, ex.reason, ex.diagnostics); C.release(mw); return
        net, cfg = A.model_from(ck); kw = {'policy': net, 'pcfg': cfg}; kind, K = 'learned', 6
        meta.update(train_fingerprint=ck['train_fingerprint'], model_id=P.file_sha256(path))
    elif a.arm == 'frozen_bench_D4':
        net, cfg, rec = load_transfer(inputs[0], a.seed - 50000); kw = {'policy': net, 'pcfg': cfg}; kind, K = 'learned', 6
        meta.update(model_id=rec['model_sha256'], transfer='benchmark cell (200, 6) -> ' + a.cell)
    elif a.arm == 'wgreedy_K32':
        kind, K = 'greedy', 32
    elif a.arm == 'wgreedy_K6_tn':
        kind, K = 'greedy', 6
    else:
        kind, K = 'random', None
    tm = P.Timer()
    with RG.cell_context(N, k):
        tables = evaluate(ev, kind, 60, K, 'W', a.seed, meta, kw, tn)
    cost = tm.read()
    tables['timing'] = pd.DataFrame([C.timing_row(meta, 'eval', cost)] +
                                    ([C.timing_row(meta, 'train_original', ck['train_cost'])] if ck else []))
    if ck:
        tables['train'] = A.train_table(meta, ck).assign(mem_wait_s=mw['wait_s'] if mw else 0)
    C.write_artifacts(a.out_prefix, 'mlj_s5_arm', config, tables, extra_files=inputs,
                      checkpoints=[a.out_prefix + '_model.pt'] if ck else [],
                      metadata={**meta, 'T_N': tn, 'training_set': trec, 'mem_wait': mw,
                                'training': (ck or {}).get('extra', {})})
    if mw:
        C.release(mw)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('bank')
    b.add_argument('--cell', required=True, choices=sorted(CELLS)); b.add_argument('--seed', type=int, required=True)
    b.add_argument('--bank-root', default='results'); b.add_argument('--seed-registry')
    b.add_argument('--n', type=int); b.add_argument('--max-draws', type=int)
    r = sub.add_parser('arm')
    r.add_argument('--cell', required=True, choices=sorted(CELLS)); r.add_argument('--seed', type=int, required=True)
    r.add_argument('--arm', required=True, choices=ARMS); r.add_argument('--out-prefix', required=True)
    r.add_argument('--bank-root', default='results', help='root of the Stage 3 cell banks (a7eval)')
    r.add_argument('--grid-root', default='results', help='root of the Stage 5 grid folders (pilot: a pilot root)')
    r.add_argument('--eval-targets', type=int, default=20)
    r.add_argument('--quota', type=int, default=A.TIGHT['quota']); r.add_argument('--updates', type=int, default=0)
    r.add_argument('--no-tn', action='store_true', help='pilot only')
    r.add_argument('--mem-need-gb', type=float); r.add_argument('--mem-max-wait-h', type=float, default=168.0)
    r.add_argument('--mem-priority', type=int, default=50)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(ORACLE_MODE, 'one'); P.setup_logging()
    if a.cmd == 'bank':
        dev = a.seed in C.DEV_SEEDS
        if (a.n is not None or a.max_draws is not None) and not dev:
            raise ValueError('--n / --max-draws are dev-seed options')
        root = Path(a.bank_root); d = grid_dir(a.cell, root)
        if dev != bool(re.search(r'_(pilot|smoke)', str(root))):
            raise ValueError('dev seeds build under a *_pilot* / *_smoke* bank root, and only dev seeds do')
        bad, reg_id = REG.ineligible_for(a.seed_registry, SPLIT, a.seed, dev)
        ents, rec = build_ca2(a.cell, a.seed, d, bad, reg_id, a.n or N_NEW, a.max_draws or MAX_DRAWS)
        print(f'{a.cell} {SPLIT} seed {a.seed}: {len(ents)} eligible; drawn {rec["n_drawn"]}, exhausted={rec["exhausted"]}')
    else:
        if a.no_tn and not C.is_pilot(a.out_prefix):
            raise ValueError('--no-tn is a pilot option')
        if a.arm == 'dagger_tight_D4' and a.updates and not C.is_pilot(a.out_prefix) and a.updates != 1200:
            raise ValueError('D4 uses updates 1,200 outside the pilot')
        cmd_arm(a)
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
