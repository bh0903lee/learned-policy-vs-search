"""Stage 2 protocol cells: random / greedy / value_none / value_fiedler on any registered split.

Used by B2 (fresh b2eval/b2train population, plan §5 B2) and by C1's positive control (direct W-greedy K6 on the
B1 eval banks). Evaluation semantics are exactly the Stage 1 runner's (mlj.protocol.rollout, conn=reject,
rng=seeded, dense oracle, banked G0, K-valid walk); value models are trained with the UNMODIFIED legacy trainer
(run_unified.train: VAL.collect + VAL.train_value, train band u0.3, bank G0, fixed trainer seeding).

CLI (from direction5):
  python -m mlj_stage2.cells --seed 20000 --method value_fiedler --eval-split b2eval --train-split b2train \
      --seed-registry results/mlj_s2_r_mlj_s2_seedreg_bundle.json --out-prefix results/mlj_s2_r_mlj_s2_b2_value_fiedler_seed20000
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pandas as pd

from mlj import run_unified as R
from mlj_stage2 import common as C
from mlj_stage2 import splits as SP

P = C.P
METHODS = ('random', 'greedy', 'value_none', 'value_fiedler')


def eval_meta(seed, method, eval_T, K, score, split, extra=None):
    label = (f'{method}-{score}-K{K}' if method == 'greedy' else f'{method}-K{K}' if method in R.VALUE else method)
    return dict(seed=seed, method=method, label=label, eval_T=eval_T, K=K, score=score if method == 'greedy' else '',
                conn='reject', rng='seeded', eps_profile='tol', eval_split=split, **(extra or {}))


def evaluate(entries, method, eval_T, K, score, seed, meta, *, net=None, cfg=None, policy=None, pcfg=None,
             score_fn=None):
    """Per-target rollouts -> {'bands','targets','traj'} tables (Stage 1 runner semantics)."""
    C.require_dense()
    kind = {'random': 'random', 'greedy': 'greedy', 'value_none': 'value', 'value_fiedler': 'value',
            'learned': 'learned', 'head': 'head'}[method]
    kw = {'net': net, 'value_cfg': cfg} if kind == 'value' else {'policy': policy, 'd0cfg': pcfg} \
        if kind == 'learned' else {'score_fn': score_fn} if kind == 'head' else {}
    traj, summ = [], []
    with P.ORACLE.phase('eval'):
        for e in entries:
            P.validate_entry(e)
            rows, s = P.rollout(e, P.RolloutCfg(kind, T=eval_T, K=K, conn='reject', rng='seeded', seed=seed,
                                                score=score), **kw)
            traj += [{**meta, **r} for r in rows]
            summ.append({**meta, **s, 'g0_connected': int(e['connected'])})
    return {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)), 'targets': pd.DataFrame(summ),
            'traj': pd.DataFrame(traj)}


def legacy_args(method, seed, train_T, train_targets, episodes, value_kw):
    a = R.build_parser().parse_args([])
    a.method = method; a.seed = seed; a.T = train_T; a.train_targets = train_targets; a.episodes = episodes
    a.oracle = 'dense'; a.train_g0 = 'bank'; a.trainer_seeding = 'fixed'
    for k, v in value_kw.items():
        setattr(a, k, v)
    return a


def train_value(method, seed, train_entries, train_T, episodes, value_kw, split, ckpt_path):
    """Legacy value trainer on the given (validated) train entries; immutable Stage 2 checkpoint."""
    if method not in R.VALUE:
        raise ValueError(method)
    cfg = R.model_cfg(method, train_T)
    la = legacy_args(method, seed, train_T, len(train_entries), episodes, value_kw)
    meta = {**R.train_meta(la), 'train_T': train_T, 'train_split': split}
    bank = P.bank_digests(train_entries)
    fp = C.fingerprint(train_meta=meta, model_cfg=dataclasses.asdict(cfg), train_bank=bank)
    if Path(ckpt_path).exists():
        ck = C.load_checkpoint_blob(ckpt_path, method, seed)
        if ck['train_fingerprint'] != fp:
            raise ValueError('existing checkpoint has another training configuration; use a new prefix')
        return ck
    tm = P.Timer()
    model, extra = R.train(method, cfg, seed, train_entries, la)
    cost = tm.read()
    P.atomic_torch_save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                         'method': method, 'cfg': dataclasses.asdict(cfg), 'train_meta': meta,
                         'train_fingerprint': fp, 'train_bank': bank, 'train_cost': cost,
                         'train_bank_build_cost': R.warm_build_cost(train_entries), 'extra': extra, 'seed': seed,
                         'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(),
                         'stage2_source': C.source_digest()}, ckpt_path)
    return C.load_checkpoint_blob(ckpt_path, method, seed)


def value_model(ck):
    cfg = R.d0.D0Config(**ck['cfg']); net = R.new_model(ck['method'], cfg)
    net.load_state_dict(ck['state_dict']); net.eval()
    return net, cfg


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--method', choices=METHODS, required=True)
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--eval-split', choices=['eval', 'b2eval'], default='eval')
    ap.add_argument('--train-split', choices=['train', 'b2train'], default='train')
    ap.add_argument('--seed-registry', help='validated B2 seed registry bundle (required for b2 splits)')
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--eval-targets', type=int, default=20)
    ap.add_argument('--train-targets', type=int, default=12)
    ap.add_argument('--eval-T', type=int, default=60)
    ap.add_argument('--train-T', type=int, default=60)
    ap.add_argument('--episodes', type=int, default=300)
    ap.add_argument('--K', type=int, default=6)
    ap.add_argument('--score', choices=['W', 'wl1', 'l1'], default='W')
    for name, default in [('value-depth', 3), ('value-b', 4), ('value-kexpand', 6), ('value-rollouts', 2),
                          ('value-rollout-len', 10), ('value-collect-k', 6)]:
        ap.add_argument('--' + name, type=int, default=default)
    ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    C.init_dense(); P.setup_logging()
    a = build_parser().parse_args(argv)
    learned = a.method in R.VALUE
    C.guard_smoke(a.seed, max(a.eval_targets, a.train_targets if learned else 0),
                  max(a.eval_T, a.train_T if learned else 0), a.smoke, a.out_prefix)
    if (a.eval_split == 'b2eval') != (a.train_split == 'b2train'):
        raise ValueError('B2 cells use b2eval AND b2train; B1-population cells use eval AND train')
    inputs = []
    if a.eval_split == 'b2eval':
        if not a.seed_registry:
            raise ValueError('b2 cells require --seed-registry')
        _, side = SP.load_registry_bundle(a.seed_registry)
        if a.seed not in side['b2_seeds'] and not a.smoke:
            raise ValueError(f'seed {a.seed} not in the B2 seed registry')
        inputs.append(Path(a.seed_registry))
    entries, erec = SP.load_eligible(a.seed, a.eval_split, a.eval_targets, a.bank_dir)
    train, trec = SP.load_eligible(a.seed, a.train_split, a.train_targets, a.bank_dir) if learned else ([], None)
    value_kw = {k: getattr(a, k) for k in ('value_depth', 'value_b', 'value_kexpand', 'value_rollouts',
                                           'value_rollout_len', 'value_collect_k')}
    config = {**{k: v for k, v in vars(a).items() if k not in ('bank_dir',)},
              'eval_bank': P.bank_digests(entries), 'train_bank': P.bank_digests(train),
              'eligibility': {'eval': erec, 'train': trec},
              'seed_registry_id': P.file_sha256(a.seed_registry) if a.seed_registry else ''}
    if C.preflight(a.out_prefix, 'mlj_s2_cell', config):
        return
    ck = None; ckpt = []
    if learned:
        path = a.out_prefix + '_model.pt'
        ck = train_value(a.method, a.seed, train, a.train_T, a.episodes, value_kw, a.train_split, path)
        ckpt = [path]
    extra = {'train_T': a.train_T if learned else None, 'train_split': a.train_split if learned else '',
             'train_fingerprint': ck['train_fingerprint'] if ck else '',
             'model_id': P.file_sha256(ckpt[0]) if ckpt else ''}
    meta = eval_meta(a.seed, a.method, a.eval_T, a.K, a.score, a.eval_split, extra)
    tm = P.Timer()
    kw = {}
    if learned:
        net, cfg = value_model(ck); kw = {'net': net, 'cfg': cfg}
    tables = evaluate(entries, a.method, a.eval_T, a.K, a.score, a.seed, meta, **kw)
    cost = tm.read()
    timing = [C.timing_row(meta, 'eval', cost)]
    if ck:
        timing += [C.timing_row(meta, 'train_original', ck['train_cost']),
                   C.timing_row(meta, 'warm_train', ck['train_bank_build_cost'])]
    tables['timing'] = pd.DataFrame(timing)
    C.write_artifacts(a.out_prefix, 'mlj_s2_cell', config, tables, extra_files=inputs, checkpoints=ckpt,
                      metadata={**meta, 'eligibility': {'eval': erec, 'train': trec}})


if __name__ == '__main__':
    main()
