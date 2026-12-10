"""`fresh` (plan §13.1, §13.6-5): the headline result on 20 NEW benchmark-cell seeds 81000-81021 without 81005 / 81014. Oracle dense,
generator one. Settings and recipes identical to Stage 4 `bud` (T = 60, K = 6, pool 32, conn reject, rng seeded).

Banks (results/g0bank_r_mlj_s5x_fresh/, frozen builders only):
  eval       P.build_bank(seed, 'eval', 20)                     (the benchmark eval law; connected targets analysed)
  a2train    mlj.stage1.a2bank.build(seed, n=12, max_draws=80)  (Stage 1 a2bank rule, W(G0) > 1)
  s4a2train  mlj_stage4.bud_bank.build('s4a2train', n=36)       (Stage 4 law; registry collisions skipped)
  train / s4train  only for the S4 D4 arm (train 12 + s4train 36)
Arms (one bundle per (arm, seed)): random, wgreedy_K6, wgreedy_K32, dagger_tight_1x (a2train 12, quota 10,000,
updates 300), dagger_tight_D4 (a2train 12 + s4a2train 36, updates 1,200), S4 D4 (collect 4 episodes on 48 targets,
updates 12,000; collection is a separate job as in Stage 4).
Decision (fixed): D4 - W-greedy K6, paired-t 95% CI (m = 1; bootstrap secondary): lower > 0 'reproduced',
contains 0 'not reproduced (no difference detected)', upper < 0 'reversed'. Reported apart from seeds 0-19.

CLI (from direction5):
  python -m mlj_stage5x.fresh_run bank --seed 81000 --what eval --seed-registry results/mlj_s5x_r_mlj_s5x_seedreg_nas_bundle.json
  python -m mlj_stage5x.fresh_run arm --seed 81000 --arm dagger_tight_D4 --out-prefix results/mlj_s5x_r_mlj_s5x_fresh_dagger_tight_D4_seed81000
"""
from __future__ import annotations

import argparse
import dataclasses
import re
from pathlib import Path

import pandas as pd

from mlj.stage1 import a2bank
from mlj_stage2 import c1_ladder as C1
from mlj_stage4 import arms as A
from mlj_stage4 import banks as B4
from mlj_stage4 import bud_bank as BB4
from mlj_stage5x import common as C
from mlj_stage5x import registry as REG

P = C.P
ORACLE_MODE = 'dense'
ARMS = ('random', 'wgreedy_K6', 'wgreedy_K32', 'dagger_tight_1x', 'dagger_tight_D4', 'S4collect_D4', 'S4_D4')
WHAT = {'eval': 20, 'a2train': 12, 's4a2train': 36, 'train': 12, 's4train': 36}
MEM = {'dagger_tight_1x': 3.0, 'dagger_tight_D4': 9.3, 'S4collect_D4': 2.0, 'S4_D4': 2.0}


def bank_dir(root='results'):
    return Path(root) / REG.FRESH_DIR


def files_sha(d, seed):
    return B4.files_sha(d, [seed], tuple(WHAT)) | {f.name: P.file_sha256(f) for f in Path(d).glob(f'g0bank_r_mlj_seed{seed}_*_s4.json')}


def build(what, seed, d, ineligible=frozenset(), reg_id='', n=None):
    n = n or WHAT[what]
    if what in ('eval', 'train'):
        return P.build_bank(seed, what, n, d)
    if what == 'a2train':
        return a2bank.build(seed, d, n, max(80, 4 * n + 4))[0]
    return BB4.build(what, seed, d, ineligible, reg_id, n, {'s4a2train': 240, 's4train': 180}[what] if n == WHAT[what] else 4 * n + 8)[0]


def training_set(arm, seed, d, base=12, extra=36):
    if arm.startswith('dagger_tight'):
        tr, rec = a2bank.load(seed, base, d); rec = {'a2train': rec}
        if arm.endswith('D4'):
            x, xr = BB4.load('s4a2train', seed, d, n=extra); tr = tr + x; rec['s4a2train'] = xr
    else:
        tr = P.load_bank(seed, 'train', base, d, build_if_missing=False); rec = {'train': len(tr)}
        x, xr = BB4.load('s4train', seed, d, n=extra); tr = tr + x; rec['s4train'] = xr
    C.assert_unique_ids(tr, f'fresh {arm}')
    return tr, rec


def cmd_arm(a):
    rel = C.guard(a.seed, a.out_prefix, 'one')
    if not rel:
        if a.seed not in REG.FRESH_SEEDS:
            raise ValueError(f'fresh seeds are {REG.FRESH_SEEDS}')
        C.fixed(a.out_prefix, base=(a.base, 12), extra=(a.extra, 36), quota=(a.quota, A.TIGHT['quota']),
                eval_targets=(a.eval_targets, 20), eval_T=(a.eval_T, A.T_EVAL), mem_need_gb=(a.mem_need_gb, None),
                collect_episodes=(a.collect_episodes, 4), updates=(a.updates, 0))
    d = Path(a.bank_dir); sha0 = files_sha(d, a.seed)
    ev = P.load_bank(a.seed, 'eval', a.eval_targets, d, build_if_missing=False)
    tr, trec = ([], None)
    if a.arm not in ('random', 'wgreedy_K6', 'wgreedy_K32'):
        tr, trec = training_set(a.arm, a.seed, d, a.base, a.extra)
        C.assert_no_leak(ev, tr, f'fresh {a.arm}')
    config = {**{k: v for k, v in vars(a).items() if k not in ('bank_dir', 'mem_max_wait_h', 'mem_priority', 'cmd')},
              'experiment': 'fresh', 'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr), 'training_set': trec,
              'bank_files_sha256': sha0}
    meta = A.eval_meta(a.seed, a.arm, 6, 'eval', {'experiment': 'fresh', 'gen': 'one'}, a.eval_T)
    if a.arm == 'S4collect_D4':
        if C.preflight(a.out_prefix, 'mlj_s5x_collect', config):
            return
        mw = C.mem_wait(a.mem_need_gb or MEM[a.arm], Path(a.out_prefix).name, priority=a.mem_priority, max_wait_s=a.mem_max_wait_h * 3600)
        states, rows, cost = A.s4_collect(tr, a.seed, a.collect_episodes)
        data = Path(a.out_prefix + '_data.pkl.gz')
        P.atomic_pickle_gz({'states': states, 'content_id': C1.content_id(states), 'cfg': dataclasses.asdict(C1.model_cfg()),
                            'train_bank': P.bank_digests(tr)}, data)
        C.write_artifacts(a.out_prefix, 'mlj_s5x_collect', config,
                          {'states': rows.assign(seed=a.seed),
                           'timing': pd.DataFrame([C.timing_row({'seed': a.seed}, 'collect', cost)])},
                          extra_files=[data], metadata={'content_id': C1.content_id(states), 'mem_wait': mw})
        C.release(mw); _same(d, a.seed, sha0); return
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    ck, inputs, mw, path = None, [], None, a.out_prefix + '_model.pt'
    if a.arm.startswith('dagger_tight') or a.arm == 'S4_D4':
        mw = C.mem_wait(a.mem_need_gb or MEM[a.arm], Path(a.out_prefix).name, priority=a.mem_priority, max_wait_s=a.mem_max_wait_h * 3600)
    xm = {'experiment': 'fresh', 'axis': 'D', 'mult': 4 if a.arm.endswith('D4') else 1}
    if a.arm.startswith('dagger_tight'):
        m = 4 if a.arm.endswith('D4') else 1
        ck = A.train_tight('dagger_tight', a.seed, tr, path, {'quota': a.quota, 'updates': a.updates or 300 * m, 'train_T': 60}, xm)
        tables = A.evaluate(ev, 'dagger_tight', a.seed, {**meta, 'train_fingerprint': ck['train_fingerprint']}, 6, a.eval_T, ck)
    elif a.arm == 'S4_D4':
        cb = Path(a.collect_bundle); C.validate_bundle(cb, 'mlj_s5x_collect'); inputs.append(cb)
        data = P.gz_pickle_load(str(cb)[:-len('_bundle.json')] + '_data.pkl.gz')
        if data['train_bank'] != P.bank_digests(tr):
            raise ValueError('collection of another training set')
        ck = A.s4_train(data['states'], a.seed, path, P.bank_digests(tr), updates=a.updates or 3000 * 4, extra_meta=xm)
        tables = A.s4_evaluate(ev, ck, a.seed, {**meta, 'train_fingerprint': ck['train_fingerprint']}, 6, a.eval_T)
    else:
        arm, K = {'random': ('random', 6), 'wgreedy_K6': ('wgreedy', 6), 'wgreedy_K32': ('wgreedy', 32)}[a.arm]
        tables = A.evaluate(ev, arm, a.seed, A.eval_meta(a.seed, arm, K, 'eval', {'experiment': 'fresh'}, a.eval_T), K, a.eval_T)
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, {}, ck))
    if ck is not None:
        tables['train'] = A.train_table(meta, ck).assign(mem_wait_s=mw['wait_s'] if mw else 0)
    C.write_artifacts(a.out_prefix, 'mlj_s5x_arm', config, tables, extra_files=inputs, checkpoints=[path] if ck else [],
                      metadata={**meta, 'training_set': trec, 'mem_wait': mw})
    if mw:
        C.release(mw)
    _same(d, a.seed, sha0)


def _same(d, seed, sha0):
    if files_sha(d, seed) != sha0:
        raise RuntimeError('a fresh bank file changed during the run')


def write_manifest(d, out):
    """sha256 of every fresh bank file (+ Stage 4 sidecars) after load-validating each seed's banks."""
    import json
    import time
    d = Path(d); files = sorted(d.glob('g0bank_r_mlj_seed*_*_dense*.json'))
    seeds = sorted({int(f.name.split('_seed')[1].split('_')[0]) for f in files})
    for s in seeds:
        verify_seed(d, s)
    doc = {'what': 'fresh', 'root': str(d), 'files': {f.name: P.file_sha256(f) for f in files}, 'seeds': seeds,
           'stage5x_source': C.source_digest(), 'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    P.atomic_write_text(out, json.dumps(doc, indent=1))
    return doc


def verify_seed(d, s):
    P.load_bank(s, 'eval', WHAT['eval'], d, build_if_missing=False)
    a2bank.load(s, WHAT['a2train'], d)
    BB4.load('s4a2train', s, d, n=WHAT['s4a2train'])
    if (Path(d) / f'g0bank_r_mlj_seed{s}_train_dense.json').exists():
        P.load_bank(s, 'train', WHAT['train'], d, build_if_missing=False); BB4.load('s4train', s, d, n=WHAT['s4train'])


def verify_copy(manifest, root=None):
    import json
    doc = json.loads(Path(manifest).read_text()); d = Path(root or doc['root'])
    bad = [n for n, h in doc['files'].items() if not (d / n).exists() or P.file_sha256(d / n) != h]
    if bad:
        raise SystemExit(f'verify: {len(bad)} fresh bank file(s) missing or different: {bad[:3]}')
    for s in doc['seeds']:
        verify_seed(d, s)
    return len(doc['files'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('bank')
    b.add_argument('--seed', type=int, required=True); b.add_argument('--what', required=True, choices=sorted(WHAT))
    b.add_argument('--bank-dir', default=str(bank_dir())); b.add_argument('--seed-registry'); b.add_argument('--n', type=int)
    m = sub.add_parser('manifest'); m.add_argument('--out', required=True); m.add_argument('--bank-dir', default=str(bank_dir()))
    v = sub.add_parser('verify'); v.add_argument('--manifest', required=True); v.add_argument('--bank-dir')
    rd = sub.add_parser('ready', help='load-validate one finished fresh bank (local stand-in for a mirrored bank job)')
    rd.add_argument('--what', required=True, choices=sorted(WHAT)); rd.add_argument('--seed', type=int, required=True)
    rd.add_argument('--bank-dir', default=str(bank_dir()))
    r = sub.add_parser('arm')
    r.add_argument('--seed', type=int, required=True); r.add_argument('--arm', required=True, choices=ARMS)
    r.add_argument('--out-prefix', required=True); r.add_argument('--bank-dir', default=str(bank_dir()))
    r.add_argument('--collect-bundle'); r.add_argument('--base', type=int, default=12); r.add_argument('--extra', type=int, default=36)
    r.add_argument('--quota', type=int, default=A.TIGHT['quota']); r.add_argument('--updates', type=int, default=0)
    r.add_argument('--collect-episodes', type=int, default=4)
    r.add_argument('--eval-targets', type=int, default=20); r.add_argument('--eval-T', type=int, default=A.T_EVAL)
    r.add_argument('--mem-need-gb', type=float); r.add_argument('--mem-priority', type=int, default=50)
    r.add_argument('--mem-max-wait-h', type=float, default=168.0)
    a = ap.parse_args(argv)
    C.init(ORACLE_MODE, 'one'); P.setup_logging()
    if a.cmd == 'manifest':
        doc = write_manifest(a.bank_dir, a.out); print(f'fresh manifest: {len(doc["files"])} files, seeds {len(doc["seeds"])}')
    elif a.cmd == 'ready':
        w, d = a.what, a.bank_dir
        n = (len(P.load_bank(a.seed, w, WHAT[w], d, build_if_missing=False)) if w in ('eval', 'train') else
             len(a2bank.load(a.seed, WHAT[w], d)[0]) if w == 'a2train' else len(BB4.load(w, a.seed, d, n=WHAT[w])[0]))
        print(f'fresh ready {w} seed {a.seed}: {n} entries')
    elif a.cmd == 'verify':
        print(f'fresh verify: {verify_copy(a.manifest, a.bank_dir)} files identical and valid')
    elif a.cmd == 'bank':
        dev = a.seed in C.DEV_SEEDS
        if dev != bool(re.search(r'_(pilot|smoke)', Path(a.bank_dir).name)):
            raise ValueError('dev seeds build into a *_pilot* / *_smoke* directory, and only dev seeds do')
        if a.n is not None and not dev:
            raise ValueError('--n is a dev-seed option')
        if not dev and Path(a.bank_dir).name != REG.FRESH_DIR:
            raise ValueError(f'fresh banks go to results/{REG.FRESH_DIR}')
        bad, reg_id = REG.ineligible_for(a.seed_registry, a.what, a.seed, dev)
        out = build(a.what, a.seed, a.bank_dir, bad, reg_id, a.n)
        print(f'fresh {a.what} seed {a.seed}: {len(out)} entries')
    else:
        if a.arm == 'S4_D4' and not a.collect_bundle:
            raise ValueError('S4_D4 needs --collect-bundle (the S4collect_D4 job)')
        cmd_arm(a)
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
