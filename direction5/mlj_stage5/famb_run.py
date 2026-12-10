"""`famb` (plan §1.2, §10-4): tight DAgger "D4" on the seven-family mixed training set of one (construction, seed).
Adapted COPY of the tight-DAgger path of mlj_stage4/fam_run.py (PROVENANCE.json); trainer / evaluator / annotation
are Stage 4 functions called unmodified. Oracle dense-csrell, generator `one` (the D-GEN decision).

Training set per cell (construction x family): the Stage 4 mixed tight targets of that cell (s4fa2train, slot < 20,
first 2 — exactly mlj_stage4.fam_run) followed by the s5fa2train targets (8 - found); a cell that the banks could not
fill trains with what was found (recorded per family in metadata.cells). Recipe: quota 10,000 per target, updates
300 x 4 = 1,200, train_T 60. Evaluation identical to Stage 4 `fam`: the construction's s4feval bank (8 per family),
T = 60, K = 6, pool 32, conn reject, rng seeded. Memory wait as in s5_run (need 12 GB).
Claim scope (plan §10 optional items): the same TOTAL data as bud D4, per-family data 1/6 of bud D4.

CLI (from direction5):
  python -m mlj_stage5.famb_run --start own --seed 60000 \
      --out-prefix results/mlj_s5_r_mlj_s5_famb_own_dagger_tight_D4_seed60000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mlj_stage4 import arms as A
from mlj_stage4 import fam_bank as FB4
from mlj_stage4 import fam_run as FR4
from mlj_stage4 import families as FAM
from mlj_stage5 import common as C
from mlj_stage5 import s5_bank as SB

P = C.P
ORACLE_MODE = 'dense-csrell'
MULT = 4
UPDATES = 300 * MULT
DEC = 'results/mlj_s4_r_mlj_s4_gendecide_g2.json'


def training_set(start, seed, s4_root, s5_root, s4_suffix=''):
    mixed, mrec = SB.s4_mixed(start, seed, s4_root, s4_suffix)
    new, nrec = SB.load_fam(start, seed, s5_root)
    if nrec['s4_mixed_ids'] != {f: [e['target_id'] for e in v] for f, v in mixed.items()}:
        raise ValueError('the s5fa2train bank was built against another Stage 4 mixed set')
    tr, cells = [], {}
    for f in FAM.FAMILIES:
        part = list(mixed[f]) + list(new[f])
        tr += part
        cells[f] = {'n_s4': len(mixed[f]), 'n_s5': len(new[f]), 'n': len(part), 'short': max(0, 8 - len(part)),
                    'ids': [e['target_id'] for e in part]}
    C.assert_unique_ids(tr, f'famb {start}')
    return tr, {'cells': cells, 'n': len(tr), 'n_short_cells': sum(c['short'] > 0 for c in cells.values()),
                's4_sidecar_digest': mrec['sidecar_digest'], 's5_sidecar_digest': nrec['sidecar_digest'],
                's5_registry_id': nrec['registry_id']}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--start', required=True, choices=SB.FAM_STARTS); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--bank-root', default=C.BANK_ROOT, help='root of the Stage 4 fam banks')
    ap.add_argument('--s5-root', default=str(Path(C.BANK_ROOT) / SB.FAM_DIR)); ap.add_argument('--s4-suffix', default='')
    ap.add_argument('--K', type=int, default=A.K_EVAL); ap.add_argument('--eval-T', type=int, default=A.T_EVAL)
    ap.add_argument('--quota', type=int, default=A.TIGHT['quota']); ap.add_argument('--updates', type=int, default=UPDATES)
    ap.add_argument('--train-T', type=int, default=60)
    ap.add_argument('--mem-need-gb', type=float, default=None); ap.add_argument('--mem-max-wait-h', type=float, default=168.0)
    ap.add_argument('--mem-priority', type=int, default=50)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(ORACLE_MODE, 'one')
    P.setup_logging()
    rel = C.guard(a.seed, a.out_prefix, 'one')
    C.fixed(a.out_prefix, eval_T=(a.eval_T, A.T_EVAL), K=(a.K, A.K_EVAL), quota=(a.quota, A.TIGHT['quota']),
            updates=(a.updates, UPDATES), train_T=(a.train_T, 60), s4_suffix=(a.s4_suffix, ''),
            mem_need_gb=(a.mem_need_gb, None), mem_max_wait_h=(a.mem_max_wait_h, 168.0))
    if not rel and a.seed not in range(60000, 60020):
        raise ValueError('famb seeds are 60000-60019')
    ev_all, erec = FB4.load(a.start, 's4feval', a.seed, a.bank_root, a.s4_suffix)
    ev = FB4.flat(ev_all, list(ev_all))
    tr, trec = training_set(a.start, a.seed, a.bank_root, a.s5_root, a.s4_suffix)
    C.assert_no_leak(ev, tr, f'famb {a.start}')
    dec = Path(DEC)
    config = {**{k: v for k, v in vars(a).items() if k not in ('bank_root', 's5_root', 'mem_max_wait_h', 'mem_priority')},
              'experiment': 'famb', 'arm': 'dagger_tight', 'mult': MULT, 'gen_resolved': 'one',
              'decision_sha256': P.file_sha256(dec) if dec.exists() else '', 'families': list(ev_all),
              'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr), 'train_start': a.start,
              'eval_sidecar': erec['sidecar_digest'], 'training_set': trec,
              'eval_target_digests': [erec['target_digests'][str(e['target_id'])] for e in ev]}
    if C.preflight(a.out_prefix, 'mlj_s5_arm', config):
        return
    if C.is_excluded(a.out_prefix):
        print('[skip] excluded by rule (exclusion bundle complete)'); return
    if not tr:
        C.write_excluded(a.out_prefix, config, 'no eligible training target (exhaustion rule)', trec); return
    xm = {'experiment': 'famb', 'start': a.start, 'families': list(ev_all), 'train_family': 'mixed', 'mult': MULT,
          'n_src': [e['target_cost']['n_src'] for e in tr], 'train_split': 's4fa2train+s5fa2train'}
    need = a.mem_need_gb if a.mem_need_gb is not None else C.mem_need_gb('famb', MULT)
    mw = C.mem_wait(need, Path(a.out_prefix).name, priority=a.mem_priority, max_wait_s=a.mem_max_wait_h * 3600)
    path = a.out_prefix + '_model.pt'
    try:
        ck = A.train_tight('dagger_tight', a.seed, tr, path, {'quota': a.quota, 'updates': a.updates,
                                                               'train_T': a.train_T}, xm)
    except A.Excluded as ex:
        C.write_excluded(a.out_prefix, config, ex.reason, {**ex.diagnostics, 'mem_wait': mw}); C.release(mw); return
    meta = A.eval_meta(a.seed, 'dagger_tight', a.K, 's4feval',
                       {'experiment': 'famb', 'start': a.start, 'gen': 'one', 'train_start': a.start,
                        'train_family': 'mixed', 'frozen': 0, 'mult': MULT, 'train_fingerprint': ck['train_fingerprint'],
                        'model_id': P.file_sha256(path)}, a.eval_T)
    tm = P.Timer()
    tables = A.evaluate(ev, 'dagger_tight', a.seed, meta, a.K, a.eval_T, ck)
    cost = tm.read()
    FR4.annotate(tables, ev, a.start)
    tables['bands_family'] = FR4.family_bands(tables['targets'], meta)
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, cost, ck))
    tables['train'] = A.train_table(meta, ck).assign(mem_wait_s=mw['wait_s'], mem_need_gb=need)
    C.write_artifacts(a.out_prefix, 'mlj_s5_arm', config, tables, checkpoints=[path],
                      metadata={**meta, 'families': list(ev_all), 'training': ck.get('extra', {}), 'training_set': trec,
                                'eval_summary': erec['summary'], 'mem_wait': mw})
    C.release(mw)
    C.require(ORACLE_MODE, 'one')


if __name__ == '__main__':
    main()
