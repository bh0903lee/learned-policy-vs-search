"""`head` new arm S4p (plan §2.8; exploratory, post-hoc design): S4 with one input change. Oracle dense, generator one.

S4 feeds, per candidate, the exact one-step residual CHANGE dr = r(after swap) - r(now) of all five metrics. S4p feeds
the scaled residual AFTER the swap r(after swap) instead. Everything else is S4: the stored Stage 2 collection bundle
of the seed (states, candidates, labels), architecture and initial weights, label log1p(W after swap), loss, optimiser,
3000 updates, minibatch sequence, evaluation rollout (K = 6, T = 60, conn=reject, seeded law, eval bank).
Implementation: ``mlj_stage2.c1_ladder.train_arm`` and ``c1_rollout`` are called UNMODIFIED inside
``after_swap_inputs()``, a context manager that wraps two c1_ladder functions for its duration:
  tensors(s, mask, norm)      -> the returned per-candidate channel tensor is replaced by r_after * mask
  deltas_for(G, cands, keys, targets, r_now, cost) -> called with r_now = 0, so it returns r(after swap) exactly
The current residual r(now) still reaches the model through its own input (unchanged).
The contrast S4p - S4 and W-greedy - S4p are labelled exploratory; no Bonferroni column.

CLI (from direction5):
  python -m mlj_stage4.head_s4p --seed 0 --collect-bundle results/mlj_s2_r_mlj_s2_c1collect_seed0_bundle.json \
      --out-prefix results/mlj_s4_r_mlj_s4_head_S4p_seed0
"""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mlj_stage2 import c1_ladder as C1
from mlj_stage4 import arms as A
from mlj_stage4 import banks as B
from mlj_stage4 import common as C

P = C.P
ORACLE_MODE = 'dense'
ARM = 'S4'                     # channel mask of S4 (all five open)
METHOD = 'c1_S4p'


@contextlib.contextmanager
def after_swap_inputs():
    """Within the block the C1 scorer's per-candidate channels are r(after swap) instead of dr."""
    orig_t, orig_d = C1.tensors, C1.deltas_for

    def tensors(s, mask_np, norm):
        An, X, cands, r_now, tgt, _delta, y = orig_t(s, mask_np, norm)
        after = torch.tensor(s['r_after'] * mask_np[None, :], device=P.DEV)
        return An, X, cands, r_now, tgt, after, y

    def deltas_for(G, cands_valid, keys, targets, r_now, cost):
        return orig_d(G, cands_valid, keys, targets, np.zeros(5, np.float32), cost)

    C1.tensors = tensors; C1.deltas_for = deltas_for
    try:
        yield
    finally:
        C1.tensors = orig_t; C1.deltas_for = orig_d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--collect-bundle', required=True)
    ap.add_argument('--out-prefix', required=True); ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--eval-targets', type=int, default=20); ap.add_argument('--eval-T', type=int, default=A.T_EVAL)
    ap.add_argument('--K', type=int, default=A.K_EVAL); ap.add_argument('--updates', type=int, default=A.S4_KW['updates'])
    a = ap.parse_args(argv)
    C.init(ORACLE_MODE, 'one')
    P.setup_logging()
    C.guard(a.seed, a.out_prefix, 'one')
    C.fixed(a.out_prefix, eval_targets=(a.eval_targets, 20), eval_T=(a.eval_T, A.T_EVAL), K=(a.K, A.K_EVAL),
            updates=(a.updates, A.S4_KW['updates']))
    kind = C.P.bundle_status(a.collect_bundle)[1] or {}
    if kind.get('kind') == 'mlj_s4_collect':                       # a Stage 4 collection (smoke / pilot)
        C.validate_bundle(a.collect_bundle, 'mlj_s4_collect'); _, man = C.read_manifest(a.collect_bundle)
        data = P.gz_pickle_load(str(a.collect_bundle)[:-len('_bundle.json')] + '_data.pkl.gz')
    else:                                                          # the stored Stage 2 collection (validated)
        _, man, data = C1.load_collection(a.collect_bundle)
    if man['config']['seed'] != a.seed:
        raise ValueError('collection seed mismatch')
    sha0 = B.files_sha(a.bank_dir, [a.seed], ('eval',))
    ev = P.load_bank(a.seed, 'eval', a.eval_targets, a.bank_dir, build_if_missing=False)
    tb = man['config']['train_bank']
    if set(P.bank_digests(ev)) & set(tb):
        raise RuntimeError('evaluation target leaked into the S4p training set')
    config = {**{k: v for k, v in vars(a).items() if k != 'bank_dir'}, 'experiment': 'head', 'arm': 'S4p',
              'eval_bank': P.bank_digests(ev), 'train_bank': tb, 'collection_id': man['metadata']['content_id'],
              'input_change': 'per-candidate channels = scaled residual after the swap (S4: residual change)'}
    if C.preflight(a.out_prefix, 'mlj_s4_arm', config):
        return
    path = a.out_prefix + '_model.pt'
    with after_swap_inputs():
        ck = A.s4_train(data['states'], a.seed, path, tb, updates=a.updates, arm=ARM, method=METHOD,
                        extra_meta={'experiment': 'head', 'input': 'r_after'})
        del data
        meta = A.eval_meta(a.seed, 'S4p', a.K, 'eval', {'experiment': 'head', 'gen': 'one',
                                                         'train_fingerprint': ck['train_fingerprint'],
                                                         'model_id': P.file_sha256(path)}, a.eval_T)
        tm = P.Timer()
        tables = A.s4_evaluate(ev, ck, a.seed, meta, a.K, a.eval_T)
        cost = tm.read()
    if C1.tensors.__module__ != C1.__name__ or C1.deltas_for.__module__ != C1.__name__:
        raise RuntimeError('c1_ladder functions were not restored')
    if B.files_sha(a.bank_dir, [a.seed], ('eval',)) != sha0:
        raise RuntimeError('the eval bank file changed during the run')
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, cost, ck))
    tables['train'] = A.train_table(meta, ck)
    C.write_artifacts(a.out_prefix, 'mlj_s4_arm', config, tables, extra_files=[Path(a.collect_bundle)],
                      checkpoints=[path], metadata={**meta, 'training': ck.get('extra', {}), 'exploratory': True})
    C.require(ORACLE_MODE, 'one')


if __name__ == '__main__':
    main()
