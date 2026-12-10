"""`cost` (plan §2.7): same-machine, same-process timing batch of the quality-cost frontier. Oracle dense.

One job per seed evaluates, in ONE process and in a seed-fixed permutation of the arm order, on the benchmark-cell
eval bank (20 stored targets; analysis uses the connected ones):
  random; tight BC and tight DAgger (Stage 1 a2train checkpoints); S0, S3_lam, S4 (Stage 2 C1 checkpoints);
  W-greedy K in {1,2,3,4,6,8}; beam (b = 4, K = 6, rank W).
Nothing is trained. Recorded per (arm, target): inference oracle calls, process CPU seconds, wall seconds, W_min, the
12 first-hit steps and the oracle-call count at each first hit (for budget-truncated curves); per arm: totals and the
1-minute load average before and after; per job: load averages at start and end, the arm order.
SELF-CHECK: for every arm with a stored bundle of the same seed (b1_random, a2eval_{bc,dagger}_tight, c1_{S0,S3_lam,
S4}, matched_greedy_W_k{6,8}, b1_beam) the re-evaluated first-hit steps of every target must equal the stored ones;
a difference fails the job (no bundle is written).
``--rep 2`` is the repeated measurement at the end of the queue (seeds 0-4; prefix ..._cost_batch_rep2_seed<S>).
``--gen both --arms wgreedy1 ...`` is the conditional sensitivity run (prefix ..._cost_both_...; no self-check).

CLI (from direction5):
  python -m mlj_stage4.cost_batch --seed 0 --out-prefix results/mlj_s4_r_mlj_s4_cost_batch_seed0
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mlj.stage1 import runner as S1R
from mlj_stage2 import c1_ladder as C1
from mlj_stage4 import banks as B
from mlj_stage4 import common as C

P = C.P
ORACLE_MODE = 'dense'
GREEDY_K = (1, 2, 3, 4, 6, 8)
ARMS = ('random', 'bc_tight', 'dagger_tight', 'S0', 'S3_lam', 'S4') + tuple(f'wgreedy{k}' for k in GREEDY_K) + ('beam',)
S1 = 'results/mlj_s1_r_mlj_s1'
S2 = 'results/mlj_s2_r_mlj_s2'
CKPT = {'bc_tight': S1 + '_a2train_bc_tight_seed{s}_model.pt', 'dagger_tight': S1 + '_a2train_dagger_tight_seed{s}_model.pt',
        'S0': S2 + '_c1_S0_seed{s}_model.pt', 'S3_lam': S2 + '_c1_S3_lam_seed{s}_model.pt',
        'S4': S2 + '_c1_S4_seed{s}_model.pt'}
REFERENCE = {'random': S1 + '_b1_random_seed{s}', 'bc_tight': S1 + '_a2eval_bc_tight_seed{s}',
             'dagger_tight': S1 + '_a2eval_dagger_tight_seed{s}', 'S0': S2 + '_c1_S0_seed{s}',
             'S3_lam': S2 + '_c1_S3_lam_seed{s}', 'S4': S2 + '_c1_S4_seed{s}',
             'wgreedy6': S1 + '_matched_greedy_W_k6_seed{s}', 'wgreedy8': S1 + '_matched_greedy_W_k8_seed{s}',
             'beam': S1 + '_b1_beam_seed{s}'}
T, K = 60, 6


def arm_order(seed, arms=ARMS):
    g = np.random.default_rng(np.random.SeedSequence([int(seed), 0xC057]))
    return [arms[i] for i in g.permutation(len(arms))]


def run_arm(arm, entries, seed, root):
    """List of per-target summaries of one arm (protocol rollouts; nothing is trained)."""
    out = []
    if arm in ('bc_tight', 'dagger_tight'):
        model, cfg, _ = S1R.load_checkpoint(str(Path(root) / CKPT[arm].format(s=seed)))
        rc = P.RolloutCfg('learned', T=T, K=K, conn='reject', rng='seeded', seed=seed, score='W')
        fn = lambda e: P.rollout(e, rc, policy=model, d0cfg=cfg)[1]
    elif arm in ('S0', 'S3_lam', 'S4'):
        m, _, norm = C1.load_arm_model(str(Path(root) / CKPT[arm].format(s=seed)), arm)
        fn = lambda e: C1.c1_rollout(e, m, arm, norm, T, K, seed)[1]
    elif arm.startswith('wgreedy'):
        rc = P.RolloutCfg('greedy', T=T, K=int(arm[len('wgreedy'):]), conn='reject', rng='seeded', seed=seed, score='W')
        fn = lambda e: P.rollout(e, rc)[1]
    elif arm == 'beam':
        rc = P.RolloutCfg('beam', T=T, K=K, conn='reject', rng='seeded', seed=seed, score='W', beam_b=4)
        fn = lambda e: {k: v for k, v in P.rollout(e, rc)[1].items() if k != 'beam_nodes'}
    elif arm == 'random':
        rc = P.RolloutCfg('random', T=T, K=K, conn='reject', rng='seeded', seed=seed, score='W')
        fn = lambda e: P.rollout(e, rc)[1]
    else:
        raise ValueError(arm)
    with P.ORACLE.phase('eval'):
        for e in entries:
            s = fn(e)
            out.append({'arm': arm, 'seed': seed, 'g0_connected': int(e['connected']),
                        **{k: v for k, v in s.items() if not str(k).startswith(('witness_', 'hit_node_'))}})
    return out


def selfcheck(arm, rows, seed, root):
    """Compare first-hit steps with the stored bundle of the same arm / seed. Returns a record."""
    ref = REFERENCE.get(arm)
    if ref is None:
        return {'arm': arm, 'reference': '', 'n_compared': 0, 'n_mismatch': 0, 'status': 'no stored reference'}
    f = Path(root) / (ref.format(s=seed) + '_targets.csv')
    if not f.exists():
        return {'arm': arm, 'reference': f.name, 'n_compared': 0, 'n_mismatch': 0, 'status': 'reference missing'}
    old = pd.read_csv(f, low_memory=False).set_index('target_id')
    bad = n = skip = 0
    for r in rows:
        if r['target_id'] not in old.index:
            # stored ladder tables (Stage 2 c1_*) hold the connected targets only; the batch evaluates all 20
            if int(r['g0_connected']) == 0:
                skip += 1; continue
            raise RuntimeError(f'{arm}: connected target {r["target_id"]} is absent from the stored reference {f.name}')
        o = old.loc[r['target_id']]
        if o['entry_digest'] != r['entry_digest']:
            raise RuntimeError(f'{arm}: stored reference used another start graph for target {r["target_id"]}')
        n += 1
        bad += int(any(int(o[f'hit_{b}']) != int(r[f'hit_{b}']) for b in P.BANDS))
    return {'arm': arm, 'reference': f.name, 'n_compared': n, 'n_mismatch': bad, 'n_skipped_disconnected': skip,
            'status': 'equal' if bad == 0 and n > 0 else ('MISMATCH' if bad else 'nothing compared')}


def call_columns(d):
    """Per-target inference cost in oracle calls (review C-08). The C1 ladder arms count only the state evaluations
    in oracle_total; their candidate evaluations are in ch_calls_<metric>:
      calls              = oracle_total + max over metrics of ch_calls (candidate evaluations; S4: 61 + 360 = 421)
      calls_state        = oracle_total
      calls_metric_equiv = oracle_total + sum(ch_calls) / 5 (a candidate evaluation of k of 5 metrics counts k/5)
    Other arms have no ch_calls columns: all three equal oracle_total."""
    chc = [c for c in d.columns if c.startswith('ch_calls_')]
    ch = d[chc].fillna(0) if chc else None
    return (d.oracle_total + (ch.max(axis=1) if chc else 0), d.oracle_total,
            d.oracle_total + (ch.sum(axis=1) / 5.0 if chc else 0))


def arm_summary(rows):
    d = pd.DataFrame(rows); d['calls'], d['calls_state'], d['calls_metric_equiv'] = call_columns(d)
    c = d[d.g0_connected == 1]
    sat = [100.0 * (c[f'hit_{b}'] >= 0).mean() for b in P.BANDS] if len(c) else [float('nan')]
    return {'arm': rows[0]['arm'], 'seed': rows[0]['seed'], 'n_targets': len(d), 'n_connected': len(c),
            'twelve_band_mean': float(np.mean(sat)), 'calls_mean': float(c.calls.mean()) if len(c) else np.nan,
            'calls_state_mean': float(c.calls_state.mean()) if len(c) else np.nan,
            'calls_metric_equiv_mean': float(c.calls_metric_equiv.mean()) if len(c) else np.nan,
            'cpu_s_mean': float(c.cpu_s.mean()) if len(c) else np.nan,
            'cpu_s_median': float(c.cpu_s.median()) if len(c) else np.nan,
            'wall_s_mean': float(c.wall_s.mean()) if len(c) else np.nan}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--gen', default='one', choices=['one', 'both']); ap.add_argument('--rep', type=int, default=1)
    ap.add_argument('--arms', nargs='+', choices=ARMS, default=None)
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR)); ap.add_argument('--root', default='.')
    ap.add_argument('--eval-targets', type=int, default=20)
    ap.add_argument('--no-selfcheck', action='store_true', help='smoke / pilot or generator both only')
    a = ap.parse_args(argv)
    C.init(ORACLE_MODE, a.gen)
    P.setup_logging()
    rel = C.guard(a.seed, a.out_prefix, a.gen)
    arms = tuple(a.arms) if a.arms else ARMS
    if not rel:
        C.fixed(a.out_prefix, eval_targets=(a.eval_targets, 20))
        if a.gen == 'one' and (arms != ARMS or a.no_selfcheck):
            raise ValueError('the timing batch runs every arm with the self-check')
        if a.gen == 'both' and not all(x.startswith('wgreedy') for x in arms):
            raise ValueError('generator both: W-greedy arms only (stored checkpoints were trained under one)')
    check = a.gen == 'one' and not a.no_selfcheck
    sha0 = B.files_sha(a.bank_dir, [a.seed], ('eval',))
    ev = P.load_bank(a.seed, 'eval', a.eval_targets, a.bank_dir, build_if_missing=False)
    order = arm_order(a.seed, arms)
    ckpts = {x: str(Path(a.root) / CKPT[x].format(s=a.seed)) for x in arms if x in CKPT}
    config = {'seed': a.seed, 'gen': a.gen, 'rep': a.rep, 'arms': list(arms), 'order': order, 'T': T, 'K': K,
              'eval_bank': P.bank_digests(ev), 'eval_targets': a.eval_targets, 'selfcheck': check,
              'checkpoints_sha256': {x: P.file_sha256(p) for x, p in ckpts.items()}, 'experiment': 'cost'}
    if C.preflight(a.out_prefix, 'mlj_s4_cost', config):
        return
    load0 = os.getloadavg(); t_job = P.Timer()
    targets, arm_rows, timing, checks = [], [], [], []
    for pos, arm in enumerate(order):
        l0 = os.getloadavg()[0]; tm = P.Timer(); t0 = time.strftime('%Y-%m-%d %H:%M:%S')
        rows = run_arm(arm, ev, a.seed, a.root)
        cost = tm.read()
        targets += [{**r, 'order_pos': pos, 'rep': a.rep} for r in rows]
        arm_rows.append({**arm_summary(rows), 'order_pos': pos, 'rep': a.rep})
        timing.append({'arm': arm, 'seed': a.seed, 'rep': a.rep, 'order_pos': pos, 'start': t0, **cost,
                       'load1_before': l0, 'load1_after': os.getloadavg()[0]})
        if check:
            checks.append({'seed': a.seed, **selfcheck(arm, rows, a.seed, a.root)})
        else:
            checks.append({'seed': a.seed, 'arm': arm, 'reference': '', 'n_compared': 0, 'n_mismatch': 0,
                           'status': 'self-check off'})
    bad = [c for c in checks if c['status'] in ('MISMATCH', 'reference missing', 'nothing compared')]
    if check and bad:
        raise RuntimeError(f'cost batch self-check failed (no bundle written): {bad}')
    if B.files_sha(a.bank_dir, [a.seed], ('eval',)) != sha0:
        raise RuntimeError('the eval bank file changed during the run')
    load1 = os.getloadavg()
    timing.append({'arm': '_job', 'seed': a.seed, 'rep': a.rep, 'order_pos': -1, **t_job.read(),
                   'load1_before': load0[0], 'load1_after': load1[0]})
    C.write_artifacts(a.out_prefix, 'mlj_s4_cost', config,
                      {'arms': pd.DataFrame(arm_rows), 'targets': pd.DataFrame(targets), 'timing': pd.DataFrame(timing),
                       'selfcheck': pd.DataFrame(checks)},
                      metadata={'loadavg_start': list(load0), 'loadavg_end': list(load1), 'order': order,
                                'host': P.env_versions()['host'], 'threads': P.thread_info()})
    C.require(ORACLE_MODE, a.gen)


if __name__ == '__main__':
    main()
