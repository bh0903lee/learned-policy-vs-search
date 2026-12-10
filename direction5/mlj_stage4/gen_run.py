"""`gen` (plan §2.1): one benchmark-cell arm under a chosen candidate generator. Oracle dense.

Population: the existing benchmark-cell eval bank of the seed (20 stored targets, read with build_if_missing=False;
the analysis restricts to the connected stored G0, i.e. the 380-target population). Training sets: the existing
`train` bank (12, no filter; value_fiedler and bc, the B1 common settings) and the eligible `a2train` targets (12;
tight BC / tight DAgger; the teacher runs under the same generator). Arms:
  random, wgreedy (K = 6), value_fiedler (K = 6), bc, bc_tight, dagger_tight.
Controls are the stored one-rewiring results of the same seeds and targets (Stage 1: b1_random,
matched_greedy_W_k6, b1_value_fiedler, b1_bc, a2eval_{bc,dagger}_tight). ``--gen one`` re-runs an arm through the
Stage 4 installation path (pilot P-2: must equal the Stage 1 bundle bit for bit; prefix ..._gen_one_...).
The existing bank directory is never written: the sha256 of the bank files is taken before and after the run and a
difference fails the job.

CLI (from direction5):
  python -m mlj_stage4.gen_run --seed 0 --arm wgreedy --gen both \
      --out-prefix results/mlj_s4_r_mlj_s4_gen_both_wgreedy_seed0
"""
from __future__ import annotations

import argparse

import pandas as pd

from mlj.stage1 import a2bank
from mlj_stage4 import arms as A
from mlj_stage4 import banks as B
from mlj_stage4 import common as C

P = C.P
ORACLE_MODE = 'dense'
ARMS = ('random', 'wgreedy', 'value_fiedler', 'bc', 'bc_tight', 'dagger_tight')
N_EVAL, N_TRAIN = 20, 12


def load_benchmark(seed, bank_dir, n_eval=N_EVAL, n_train=N_TRAIN, need=('eval',)):
    """Existing benchmark-cell banks, read only. Returns {split: entries} and the eligibility record of a2train."""
    out, rec = {}, {}
    if 'eval' in need:
        out['eval'] = P.load_bank(seed, 'eval', n_eval, bank_dir, build_if_missing=False)
    if 'train' in need:
        out['train'] = P.load_bank(seed, 'train', n_train, bank_dir, build_if_missing=False)
    if 'a2train' in need:
        out['a2train'], rec['a2train'] = a2bank.load(seed, n_train, bank_dir)
    return out, rec


def train_split(arm):
    return {'value_fiedler': 'train', 'bc': 'train', 'bc_tight': 'a2train', 'dagger_tight': 'a2train'}.get(arm)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--arm', required=True, choices=ARMS)
    ap.add_argument('--gen', required=True, choices=['one', 'both']); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--K', type=int, default=A.K_EVAL); ap.add_argument('--eval-T', type=int, default=A.T_EVAL)
    ap.add_argument('--eval-targets', type=int, default=N_EVAL); ap.add_argument('--train-targets', type=int, default=N_TRAIN)
    ap.add_argument('--episodes', type=int, default=A.EPISODES)
    ap.add_argument('--quota', type=int, default=A.TIGHT['quota']); ap.add_argument('--updates', type=int, default=A.TIGHT['updates'])
    ap.add_argument('--train-T', type=int, default=60)
    ap.add_argument('--audit', action='store_true', help='count executions of the frozen samplers (slow; pilot P-3)')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(ORACLE_MODE, a.gen)
    P.setup_logging()
    C.guard(a.seed, a.out_prefix, a.gen)
    C.fixed(a.out_prefix, K=(a.K, A.K_EVAL), eval_T=(a.eval_T, A.T_EVAL), eval_targets=(a.eval_targets, N_EVAL),
            train_targets=(a.train_targets, N_TRAIN), episodes=(a.episodes, A.EPISODES),
            quota=(a.quota, A.TIGHT['quota']), updates=(a.updates, A.TIGHT['updates']), train_T=(a.train_T, 60))
    ts = train_split(a.arm)
    sha0 = B.files_sha(a.bank_dir, [a.seed], ('eval', 'train', 'a2train'))
    banks, rec = load_benchmark(a.seed, a.bank_dir, a.eval_targets, a.train_targets, ('eval',) + ((ts,) if ts else ()))
    ev = banks['eval']; tr = banks.get(ts, [])
    C.assert_no_leak(ev, tr, f'gen {a.arm}')
    config = {**{k: v for k, v in vars(a).items() if k not in ('bank_dir', 'audit')}, 'experiment': 'gen',
              'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr), 'train_split': ts or '',
              'eligibility': rec, 'bank_files_sha256': sha0}
    if C.preflight(a.out_prefix, 'mlj_s4_arm', config):
        return
    if A.is_excluded(a.out_prefix):
        print('[skip] excluded by rule (exclusion bundle complete)'); return
    ck = None; ckpt = []
    with (C.GL.audit() if a.audit else _null()):
        if ts:
            path = a.out_prefix + '_model.pt'; ckpt = [path]
            xm = {'experiment': 'gen', 'train_split': ts}
            if a.arm in ('value_fiedler', 'bc'):
                ck = A.train_legacy(a.arm, a.seed, tr, path, episodes=a.episodes, train_T=a.train_T, extra_meta=xm)
            else:
                try:
                    ck = A.train_tight(a.arm, a.seed, tr, path, {'quota': a.quota, 'updates': a.updates,
                                                                 'train_T': a.train_T}, xm)
                except A.Excluded as ex:
                    A.write_excluded(a.out_prefix, config, ex.reason, ex.diagnostics); return
        meta = A.eval_meta(a.seed, a.arm, a.K, 'eval', {'experiment': 'gen', 'gen': a.gen,
                                                        'train_fingerprint': ck['train_fingerprint'] if ck else '',
                                                        'model_id': P.file_sha256(ckpt[0]) if ckpt else ''}, a.eval_T)
        tm = P.Timer()
        tables = A.evaluate(ev, a.arm, a.seed, meta, a.K, a.eval_T, ck)
        cost = tm.read()
    if B.files_sha(a.bank_dir, [a.seed], ('eval', 'train', 'a2train')) != sha0:
        raise RuntimeError('an existing benchmark-cell bank file changed during the run')
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, cost, ck))
    tables['train'] = A.train_table(meta, ck)
    C.write_artifacts(a.out_prefix, 'mlj_s4_arm', config, tables, checkpoints=ckpt,
                      metadata={**meta, 'gen_stats': C.GL.stats(), 'audit': bool(a.audit),
                                'training': (ck or {}).get('extra', {})})
    C.require(ORACLE_MODE, a.gen)


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


if __name__ == '__main__':
    main()
