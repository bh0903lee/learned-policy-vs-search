"""A7 cell x seed x arm runs and the N = 800 T-scale evaluation path (plan §4.2-§4.5, §4.8). Oracle: dense +
exact CSR ℓ ('dense-csrell'; S3_ORACLE_ID in every fingerprint).

Arms (one job / bundle each; kind mlj_s3_a7_arm):
  random        Protocol B random                                   61 calls/target
  wgreedy       greedy, score W, K = 6 (primary greedy)             421
  wl1           greedy, score wl1, K = 8 (B1 greedy; bridge to Protocol A)  541
  value_fiedler B1 recipe (legacy VAL.collect + VAL.train_value, u0.3, 300 episodes), K = 6    421 + training
  bc            B1 recipe (U.train_bc_offline, expert wl1 K8, stops at u1.0, 300 updates)       61 + training
Evaluation semantics = the Stage 1/2 runner (mlj_stage2.cells.evaluate -> mlj.protocol.rollout: conn=reject,
rng=seeded, banked G0, K-valid walk). Learners train ONLY on the same cell's a7train bank (connected G0; legacy trainers
started from the banked G0 inside the cell context, fixed trainer seeding as B1). Training-data volume (BC demo states
and expert calls; value collected states, label distribution and saturation >= 3.0) is captured by call-through
wrappers of d0.greedy_select / VAL.collect (no RNG use) and stored in the checkpoint and the manifest.
T-SCALE (--tscale; N = 800 cells, seeds 50000-50009): the rollout runs to T_N = round(60 m / 600) (160/240/320/400 for
<k> = 4/6/8/10) WITHOUT retraining; the T = 60 tables (bands/targets) are the exact prefix of the same rollouts
(rollout_s3.prefix_summary; tested equal to a separate T = 60 run); bands_tn/targets_tn hold T_N; traj holds the full
T_N path.

CLI: python -m mlj_stage3.a7_cells --cell N200_k6 --seed 50000 --arm value_fiedler --seed-registry R \
        --out-prefix results/mlj_s3_r_mlj_s3_a7_N200_k6_value_fiedler_seed50000 [--tscale]
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from mlj import run_unified as R
from mlj_stage2 import cells as CELLS2
from mlj_stage3 import common as C
from mlj_stage3 import regimes as RG
from mlj_stage3 import registry as REG
from mlj_stage3 import rollout_s3 as RS

P = C.P
ORACLE_MODE = 'dense-csrell'
ARMS = {'random': ('random', None, 'W'), 'wgreedy': ('greedy', 6, 'W'), 'wl1': ('greedy', 8, 'wl1'),
        'value_fiedler': ('value_fiedler', 6, 'W'), 'bc': ('bc', 6, 'W')}
LEARNED = ('value_fiedler', 'bc')
VALUE_KW = {'value_depth': 3, 'value_b': 4, 'value_kexpand': 6, 'value_rollouts': 2, 'value_rollout_len': 10,
            'value_collect_k': 6}


@contextlib.contextmanager
def capture_training_data(stats):
    """Call-through wrappers recording training-data volume (BC demo states; value states and labels)."""
    VAL, d0 = R.VAL, R.d0
    orig_collect, orig_gs = VAL.collect, d0.greedy_select

    def collect(*args, **kw):
        data = orig_collect(*args, **kw)
        lab = np.array([float(d[2]) for d in data], float)
        stats.update(value_states=len(data), label_mean=float(lab.mean()) if len(lab) else float('nan'),
                     label_q10=float(np.quantile(lab, .1)) if len(lab) else float('nan'),
                     label_q50=float(np.quantile(lab, .5)) if len(lab) else float('nan'),
                     label_q90=float(np.quantile(lab, .9)) if len(lab) else float('nan'),
                     label_sat_frac_ge3=float((lab >= 3.0).mean()) if len(lab) else float('nan'))
        return data

    def gs(*args, **kw):
        stats['bc_demo_states'] = stats.get('bc_demo_states', 0) + 1
        return orig_gs(*args, **kw)

    VAL.collect = collect; d0.greedy_select = gs
    try:
        yield stats
    finally:
        VAL.collect = orig_collect; d0.greedy_select = orig_gs


def train_learner(method, seed, train_entries, train_T, episodes, cell, ckpt_path):
    """Legacy B1 trainer on the cell's a7train entries; immutable Stage 3 checkpoint (reused if it matches)."""
    N, k = RG.cell_of(cell)
    cfg = R.model_cfg(method, train_T)
    la = CELLS2.legacy_args(method, seed, train_T, len(train_entries), episodes, VALUE_KW)
    meta = {**R.train_meta(la), 'train_T': train_T, 'train_split': 'a7train', 'cell': cell, 'N': N, 'kbar': k}
    bank = P.bank_digests(train_entries)
    if Path(ckpt_path).exists():
        ck = C.load_checkpoint_blob(ckpt_path, method, seed)
        if ck['train_fingerprint'] != C.train_fingerprint(meta, dataclasses.asdict(cfg), bank):
            raise ValueError('existing checkpoint has another training configuration; use a new prefix')
        return ck
    stats = {}
    tm = P.Timer(); ph0 = dict(P.ORACLE.by_phase)
    with RG.cell_context(N, k), capture_training_data(stats):
        model, extra = R.train(method, cfg, seed, train_entries, la)
    cost = {**tm.read(), 'oracle_calls': sum(v - ph0.get(p, 0) for p, v in P.ORACLE.by_phase.items()
                                             if p in ('train', 'collect')),
            'oracle_by_phase': {p: v - ph0.get(p, 0) for p, v in P.ORACLE.by_phase.items() if v - ph0.get(p, 0)}}
    stats['expert_or_collect_calls'] = cost['oracle_calls']
    C.save_checkpoint(ckpt_path, state_dict=model.state_dict(), method=method, cfg=dataclasses.asdict(cfg),
                      train_meta=meta, train_bank=bank, train_cost=cost, extra={**extra, **stats},
                      train_bank_build_cost=R.warm_build_cost(train_entries))
    return C.load_checkpoint_blob(ckpt_path, method, seed)


def model_from(ck):
    cfg = R.d0.D0Config(**ck['cfg']); net = R.new_model(ck['method'], cfg)
    net.load_state_dict(ck['state_dict']); net.eval()
    return net, cfg


def eval_kwargs(arm, ck):
    if ck is None:
        return {}
    net, cfg = model_from(ck)
    return {'net': net, 'cfg': cfg} if arm == 'value_fiedler' else {'policy': net, 'pcfg': cfg}


def evaluate_arm(entries, arm, eval_T, seed, meta, kw):
    method, K, score = ARMS[arm]
    m = 'learned' if arm == 'bc' else method
    return CELLS2.evaluate(entries, m, eval_T, K or 6, score, seed, meta, **kw)


def split_prefix(tables, T, meta60):
    """T-step tables (bands, targets) from the full-horizon tables of the same rollouts."""
    traj = tables['traj']; out = []
    for s in tables['targets'].to_dict('records'):
        rows = traj[(traj.target_id == s['target_id']) & (traj.row_kind == 'path')].sort_values('step').to_dict('records')
        out.append({**RS.prefix_summary(rows, s, T), **meta60})
    return {'bands': pd.DataFrame(P.band_rows_from_summaries(out, meta60)), 'targets': pd.DataFrame(out)}


def run_eval_tables(entries, arm, seed, eval_T, tn, meta, kw):
    """eval_T tables; with tn (T_N > eval_T) the T_N rollout and its exact eval_T prefix."""
    if not tn:
        return evaluate_arm(entries, arm, eval_T, seed, meta, kw)
    meta_tn = {**meta, 'eval_T': tn, 'tscale': 1}
    full = evaluate_arm(entries, arm, tn, seed, meta_tn, kw)
    pre = split_prefix(full, eval_T, {**meta, 'tscale': 1, 'prefix_of_T': tn})
    return {'bands': pre['bands'], 'targets': pre['targets'], 'traj': full['traj'],
            'bands_tn': full['bands'], 'targets_tn': full['targets']}


def check_tscale(a, N, k):
    if not a.tscale:
        return 0
    if N != 800 and not a.smoke:
        raise ValueError('the T-scale evaluation is defined for the N = 800 row')
    if not a.smoke and a.seed not in range(50000, 50010):
        raise ValueError('T-scale seeds are 50000-50009')
    tn = a.tn_override if a.smoke and a.tn_override else RG.t_scaled(N, k)
    if tn <= a.eval_T:
        raise ValueError('T_N must exceed the eval horizon')
    return tn


def common_inputs(a):
    if a.seed_registry:
        side = REG.load_registry(a.seed_registry)
        if a.seed not in side['groups']['a7'] and a.seed not in side['groups']['dev']:
            raise ValueError(f'seed {a.seed} is not an A7 seed')
        return [Path(a.seed_registry)]
    if not a.smoke and a.seed not in C.DEV_SEEDS:
        raise ValueError('--seed-registry required')
    return []


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cell', required=True, choices=sorted({**RG.CELLS, **RG.E1_CELLS}))
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--arm', required=True, choices=sorted(ARMS))
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--eval-T', type=int, default=60); ap.add_argument('--train-T', type=int, default=60)
    ap.add_argument('--episodes', type=int, default=300)
    ap.add_argument('--eval-targets', type=int, default=20); ap.add_argument('--train-targets', type=int, default=12)
    ap.add_argument('--tscale', action='store_true'); ap.add_argument('--tn-override', type=int, default=0)
    ap.add_argument('--bank-root', default=C.BANK_ROOT); ap.add_argument('--seed-registry')
    ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    C.init_oracle(ORACLE_MODE)
    P.setup_logging()
    a = build_parser().parse_args(argv)
    learned = a.arm in LEARNED
    C.guard_smoke(a.seed, max(a.eval_targets, a.train_targets if learned else 0),
                  max(a.eval_T, a.train_T if learned else 0, a.tn_override), a.smoke, a.out_prefix)
    if not a.smoke and (a.eval_T, a.train_T, a.episodes) != (60, 60, 300):
        raise ValueError('A7 uses the fixed edit budget T = 60 and the B1 training recipe')
    N, k = RG.cell_of(a.cell)
    tn = check_tscale(a, N, k)
    inputs = common_inputs(a)
    entries, erec = RG.load_bank(a.cell, 'a7eval', a.seed, a.bank_root); entries = entries[:a.eval_targets]
    train, trec = (RG.load_bank(a.cell, 'a7train', a.seed, a.bank_root) if learned else ([], None))
    train = train[:a.train_targets]
    if not entries or (learned and not train):
        print(f'{a.cell} seed {a.seed}: no eligible {"evaluation" if not entries else "training"} targets '
              f'(exhaustion rule: this (cell, seed) is excluded for arm {a.arm})'); return
    config = {**{x: v for x, v in vars(a).items() if x not in ('bank_root',)}, 'N': N, 'kbar': k, 'T_N': tn,
              'eval_bank': P.bank_digests(entries), 'train_bank': P.bank_digests(train),
              'eligibility': {'eval': erec, 'train': trec}, 'value_kw': VALUE_KW if a.arm == 'value_fiedler' else {},
              'seed_registry_id': P.file_sha256(a.seed_registry) if a.seed_registry else ''}
    if C.preflight(a.out_prefix, 'mlj_s3_a7_arm', config):
        return
    ck = None; ckpt = []
    if learned:
        path = a.out_prefix + '_model.pt'
        ck = train_learner(a.arm, a.seed, train, a.train_T, a.episodes, a.cell, path); ckpt = [path]
    method, K, score = ARMS[a.arm]
    meta = {**CELLS2.eval_meta(a.seed, method if a.arm != 'bc' else 'bc', a.eval_T, K or 6, score, 'a7eval'),
            'arm': a.arm, 'cell': a.cell, 'N': N, 'kbar': k, 'train_T': a.train_T if learned else None,
            'train_fingerprint': ck['train_fingerprint'] if ck else '', 'model_id': P.file_sha256(ckpt[0]) if ckpt else ''}
    if a.arm == 'bc':
        meta['label'] = 'bc-current'
    tm = P.Timer()
    with RG.cell_context(N, k):
        tables = run_eval_tables(entries, a.arm, a.seed, a.eval_T, tn, meta, eval_kwargs(a.arm, ck))
    cost = tm.read()
    timing = [C.timing_row(meta, 'eval' if not tn else 'eval_TN', cost)]
    if ck:
        timing += [C.timing_row(meta, 'train_original', ck['train_cost']),
                   C.timing_row(meta, 'warm_train', ck['train_bank_build_cost'])]
    tables['timing'] = pd.DataFrame(timing)
    C.write_artifacts(a.out_prefix, 'mlj_s3_a7_arm', config, tables, extra_files=inputs, checkpoints=ckpt,
                      metadata={**meta, 'eligibility': {'eval': erec, 'train': trec},
                                'training_data': (ck or {}).get('extra', {}), 'T_N': tn,
                                'edit_budget': 'fixed edit budget T = 60'})


if __name__ == '__main__':
    main()
