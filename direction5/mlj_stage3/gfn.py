"""A6-a GFlowNet under Protocol B (plan §3.2-§3.3) — training wrapper, checkpoint, two evaluation modes, best-of-6,
and the A6 random baselines. Oracle: the standard DENSE oracle (no ℓ accelerator; pairs with the B1 bundles).

TRAINING. ``exp_d5_37_gflownet_m5.train_m5`` and ``CONFIGS`` are imported UNMODIFIED. G0s come from the bank
(P.bank_patched_swapenv: base.SwapEnv -> BankEnv; every reset returns the stored G0, hash-checked and recorded), the
training band is u0.3, T_train = 60, 600 episodes (1200 for the 2x arm). Trainer seed s' = 10 s (episode seeds
s'*1000 + 7 ti + ep stay disjoint across protocol seeds even at 1200 episodes; registry check 5). Before train_m5 the
process is seeded with P.seed_everything(s') (the legacy trainer never seeded torch). The trainer's own candidate law
(GF.conn_preserving over base.candidates_for, unseeded global RNG) is left as is — the same train/eval law asymmetry
as the B1 legacy learners (table footnote). Diagnostics are recorded by wrapping ``M5.rollout_m5`` (call-through,
no RNG use): logZ, reward R, R > 0.3, STOP, trajectory length, satisfaction during training, G0 hash per reset.
The sha256 of train_m5's / rollout_m5's source is part of train_meta.
EVALUATION (Protocol B, mlj_stage3.rollout_s3.sample_rollout): seeded pool + CRN keyed by the protocol seed, conn=reject,
the whole valid pool is scored, policy samples from stream salt 941, T = 60, one oracle call per step, eps = 0.
Modes: 'allow' (STOP allowed: the recipe) and 'block' (STOP masked; T steps). Per target n_s = 6 independent
trajectories; 'p_<band>' = mean first-hit indicator (expected satisfaction of ONE trajectory, 61 calls),
'bo_<band>' = any of the 6 (best-of-6, 366 calls).
ROLES. tune: train on a6train (cell 'a6', 12 unfiltered slots) of a tuning seed 40000-40004, evaluate both modes on
a6val (connected). test: train on the unfiltered B1 train bank of seed 0-19, evaluate on the connected B1 eval targets
(380 over 20 seeds). double: 1200 episodes, the selected mode only. test/double take the configuration (and mode)
from the sealed a6select bundle; --skip-if-selected makes the explore job a no-op when explore is the winner.
Baselines: ``baseline`` = Protocol B random (single trajectory, CRN) on a6val; ``random-bo6`` = 6 uniform-random
trajectories per target from stream salt 943 (best-of-6 comparator, 366 calls).

CLI (from direction5):
  python -m mlj_stage3.gfn run --role tune --seed 40000 --config explore --seed-registry R --out-prefix results/mlj_s3_r_mlj_s3_a6tune_explore_seed40000
  python -m mlj_stage3.gfn run --role test --seed 0 --selection results/mlj_s3_r_mlj_s3_a6select_bundle.json --out-prefix ...
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage2 import splits as SP2
from mlj_stage3 import common as C
from mlj_stage3 import regimes as RG
from mlj_stage3 import registry as REG
from mlj_stage3 import rollout_s3 as RS

P = C.P
ORACLE_MODE = 'dense'
SALT = REG.SALTS['gfn_sample']
SALT_RANDOM = REG.SALTS['random_bo6']
MODES = ('allow', 'block')
TRAIN_BAND = 'u0.3'


def m5():
    import exp_d5_37_gflownet_m5 as M5          # legacy module, imported unmodified (sets its own sys.path)
    return M5


def m5_source_sha():
    M5 = m5()
    return hashlib.sha256(''.join(inspect.getsource(f) for f in (M5.train_m5, M5.rollout_m5, M5._loss, M5.GFN_M5))
                          .encode()).hexdigest()


def trainer_seed(seed):
    return REG.TRAINER_SEED_FACTOR * int(seed)


def train_gfn(entries, config, episodes, T, seed):
    """Unmodified train_m5 on banked G0s; returns (policy, per-episode log)."""
    M5 = m5()
    s2 = trainer_seed(seed)
    targets = [e['target'] for e in entries]
    logs = []
    orig = M5.rollout_m5

    def recording(pol, env, sd, goal, T_, beta, band, eps=0.0, want_flows=False, traj=None):
        out = orig(pol, env, sd, goal, T_, beta, band, eps=eps, want_flows=want_flows, traj=traj)
        lpf, lpb = out['lpf'], out['lpb']
        acts = len(lpf) if lpf.requires_grad else 0
        applied = len(lpb) if lpb.requires_grad else 0
        g0 = env._cache.get(sd)
        logs.append({'episode': len(logs), 'env_seed': int(sd), 'target_id': int(env.entry['target_id']),
                     'g0_ok': int(g0 is not None and P.edge_sha1(g0) == env.entry['g0_sha1']),
                     'logZ': float(pol.logZ.detach()), 'beta': float(beta), 'eps': float(eps), 'R': float(out['Rt']),
                     'R_gt_0.3': int(out['Rt'] > 0.3), 'sat_train_band': int(out['sat']), 'actions': acts,
                     'applied': applied, 'stop': int(acts == applied + 1)})
        return out

    M5.rollout_m5 = recording
    try:
        with P.bank_patched_swapenv(entries), P.ORACLE.phase('train'), RG.cell_context(200, 6):
            P.seed_everything(s2)
            pol = M5.train_m5(targets, episodes, T, M5._band(TRAIN_BAND), s2, M5.CONFIGS[config])
    finally:
        M5.rollout_m5 = orig
    pol.eval()
    return pol, logs


def load_policy(ck):
    M5 = m5()
    pol = M5.GFN_M5(4 + 6).to(P.d0.DEV)
    pol.load_state_dict(ck['state_dict']); pol.eval()
    return pol


def eval_meta(seed, method, label, eval_T, split, extra=None):
    return dict(seed=seed, method=method, label=label, eval_T=eval_T, K='', score='', conn='reject', rng='seeded',
                eps_profile='tol', eval_split=split, **(extra or {}))


def eval_sampled(entries, scorer_for, *, T, seed, n_samples, select, stop_mode, salt, meta):
    """n_samples trajectories per target -> tables bands / targets (p_ and bo_ per band) / samples / traj."""
    traj, samples = [], []
    with P.ORACLE.phase('eval'):
        for e in entries:
            P.validate_entry(e)
            for k in range(n_samples):
                rows, s = RS.sample_rollout(e, T, seed, scorer_for(e), select=select, stop_mode=stop_mode,
                                            sample_idx=k, salt=salt)
                traj += [{**meta, 'sample': k, **r} for r in rows]
                samples.append({**meta, **s, 'g0_connected': int(e['connected'])})
    S = pd.DataFrame(samples)
    tg = []
    for tid, g in S.groupby('target_id', sort=True):
        row = {**meta, 'target_id': int(tid), 'entry_digest': g.entry_digest.iloc[0], 'g0_sha1': g.g0_sha1.iloc[0],
               'n_samples': len(g), 'oracle_total_mean': float(g.oracle_total.mean()),
               'stop_frac': float((g.stopped_at >= 0).mean()), 'steps_mean': float(g.steps.mean())}
        for b in P.BANDS:
            hit = g[f'hit_{b}'] >= 0
            row[f'p_{b}'] = float(hit.mean()); row[f'bo_{b}'] = int(hit.any())
        tg.append(row)
    T_ = pd.DataFrame(tg)
    bands = [{**meta, 'band': b, 'n_targets': len(T_), 'sat_rate': round(100 * float(T_[f'p_{b}'].mean()), 3),
              'bo_rate': round(100 * float(T_[f'bo_{b}'].mean()), 3)} for b in P.BANDS]
    return {'bands': pd.DataFrame(bands), 'targets': T_, 'samples': S, 'traj': pd.DataFrame(traj)}


# ───────────────────────────── populations ─────────────────────────────
def populations(a):
    """(train entries, train record, eval entries, eval record, inputs)."""
    inputs = []
    if a.role == 'tune':
        side = None
        if a.seed_registry:
            side = REG.load_registry(a.seed_registry); inputs.append(Path(a.seed_registry))
            if a.seed not in side['groups']['a6_tune']:
                raise ValueError('tuning seed not registered')
        elif not a.smoke:
            raise ValueError('tune role requires --seed-registry')
        tr, trec = RG.load_bank('a6', 'a6train', a.seed, a.s3_bank_root)
        ev, erec = RG.load_bank('a6', 'a6val', a.seed, a.s3_bank_root)
        if not a.smoke and (trec['n_requested'] != 12 or erec['n_requested'] != 20):
            raise ValueError('a6 banks must have the registered sizes')
        return tr, trec, ev[:a.eval_targets], erec, inputs
    if a.seed in REG.A6_TUNE_SEEDS:
        raise ValueError('tuning seeds never enter the test role')
    if not a.smoke and a.seed not in REG.A6_TEST_SEEDS:
        raise ValueError('test seeds are 0-19')
    if a.smoke:                                   # smokes: tiny banks of the a6 cell (dev seeds only)
        tr, trec = RG.load_bank('a6', 'a6train', a.seed, a.s3_bank_root)
        ev, erec = RG.load_bank('a6', 'a6val', a.seed, a.s3_bank_root)
        return tr[:a.train_targets], trec, ev[:a.eval_targets], erec, inputs
    tr = P.load_bank(a.seed, 'train', a.train_targets, a.bank_dir, build_if_missing=False)
    trec = {'split': 'train', 'filter': 'none (B1 rule)', 'n_disconnected_used': sum(not C.g0_connected(e) for e in tr)}
    ev, erec = SP2.load_eligible(a.seed, 'eval', a.eval_targets, a.bank_dir)
    return tr, trec, ev, erec, inputs


def read_selection(path):
    from mlj_stage3 import a6_select as SEL
    return SEL.load_selection(path)


def cmd_run(a):
    C.guard_smoke(a.seed, max(a.eval_targets, a.train_targets), max(a.eval_T, a.train_T), a.smoke, a.out_prefix)
    sel = None; inputs_sel = []
    if a.role in ('test', 'double'):
        if not a.selection:
            raise ValueError('test/double roles read the sealed a6select bundle (--selection)')
        sel = read_selection(a.selection); inputs_sel = [Path(a.selection)]
        if a.skip_if_selected and a.config == sel['winner']['config']:
            print(f'{a.config} is the selected configuration; this arm is identical to GFN_sel (no artifacts)'); return
        if not a.config:
            a.config = sel['winner']['config']
        if a.role == 'double':
            a.modes = [sel['winner']['mode']]
    elif a.selection or a.skip_if_selected:
        raise ValueError('the tune role never reads a selection')
    M5 = m5()
    if a.config not in M5.CONFIGS:
        raise ValueError(f'unknown config {a.config}')
    tr, trec, ev, erec, inputs = populations(a)
    tprefix = a.out_prefix + '_train'
    tmeta = {'method': 'gfn', 'config': a.config, 'config_tuple': list(M5.CONFIGS[a.config]), 'episodes': a.episodes,
             'train_T': a.train_T, 'train_band': TRAIN_BAND, 'seed': a.seed, 'trainer_seed': trainer_seed(a.seed),
             'role': a.role, 'train_split': trec.get('split'), 'm5_source_sha256': m5_source_sha(),
             'seeding': 'P.seed_everything(10 s) before train_m5'}
    tconfig = {**tmeta, 'train_bank': P.bank_digests(tr), 'train_record': trec,
               'selection_id': P.file_sha256(a.selection) if a.selection else ''}
    if not C.preflight(tprefix, 'mlj_s3_gfn_train', tconfig):
        tm = P.Timer(); ph0 = dict(P.ORACLE.by_phase)
        pol, logs = train_gfn(tr, a.config, a.episodes, a.train_T, a.seed)
        cost = {**tm.read(), 'oracle_calls': P.ORACLE.by_phase.get('train', 0) - ph0.get('train', 0)}
        ck = tprefix + '_model.pt'
        C.save_checkpoint(ck, state_dict=pol.state_dict(), method='gfn', cfg={'in_dim': 10, 'config': a.config},
                          train_meta=tmeta, train_bank=P.bank_digests(tr), train_cost=cost)
        L = pd.DataFrame(logs)
        if len(L) and not L.g0_ok.all():
            raise RuntimeError('a training reset did not return the banked G0')
        C.write_artifacts(tprefix, 'mlj_s3_gfn_train', tconfig,
                          {'train_log': L, 'timing': pd.DataFrame([C.timing_row({'seed': a.seed}, 'train', cost)])},
                          extra_files=inputs + inputs_sel, checkpoints=[ck],
                          metadata={'diagnostics': train_diagnostics(L), 'train_record': trec,
                                    'footnote': 'trainer candidate law = legacy GF.conn_preserving (unseeded); eval law '
                                                '= Protocol B seeded pool + reject (as for the B1 legacy learners)'})
    ck = C.load_checkpoint_blob(tprefix + '_model.pt', 'gfn', a.seed)
    pol = load_policy(ck)
    for mode in a.modes:
        eprefix = f'{a.out_prefix}_{mode}'
        econfig = {'role': a.role, 'seed': a.seed, 'config': a.config, 'mode': mode, 'eval_T': a.eval_T,
                   'n_samples': a.n_samples, 'salt': SALT, 'eval_bank': P.bank_digests(ev), 'eval_record': erec,
                   'train_fingerprint': ck['train_fingerprint']}
        if C.preflight(eprefix, 'mlj_s3_gfn_eval', econfig):
            continue
        split = erec.get('split', 'eval')
        meta = eval_meta(a.seed, 'gfn', f'gfn-{a.config}-{mode}', a.eval_T, split,
                         {'role': a.role, 'config': a.config, 'mode': mode, 'episodes': a.episodes,
                          'n_samples': a.n_samples, 'train_fingerprint': ck['train_fingerprint'],
                          'model_id': P.file_sha256(tprefix + '_model.pt')})
        tm = P.Timer()
        tables = eval_sampled(ev, lambda e: RS.gfn_scorer(pol, e['target']), T=a.eval_T, seed=a.seed,
                              n_samples=a.n_samples, select='sample', stop_mode=mode, salt=SALT, meta=meta)
        tables['timing'] = pd.DataFrame([C.timing_row(meta, 'eval', tm.read()),
                                         C.timing_row(meta, 'train_original', ck['train_cost'])])
        C.write_artifacts(eprefix, 'mlj_s3_gfn_eval', econfig, tables,
                          extra_files=[Path(tprefix + '_bundle.json')] + inputs + inputs_sel,
                          metadata={**meta, 'eval_record': erec})


def train_diagnostics(L):
    if L.empty:
        return {}
    return {'episodes': len(L), 'logZ_first': float(L.logZ.iloc[0]), 'logZ_last': float(L.logZ.iloc[-1]),
            'R_mean': float(L.R.mean()), 'R_gt_0.3_frac': float(L['R_gt_0.3'].mean()), 'stop_frac': float(L.stop.mean()),
            'applied_mean': float(L.applied.mean()), 'sat_train_frac': float(L.sat_train_band.mean())}


def cmd_baseline(a):
    """Protocol B random (single trajectory) on the validation split (selection statistic's common baseline)."""
    from mlj_stage2 import cells as CELLS2
    C.guard_smoke(a.seed, a.eval_targets, a.eval_T, a.smoke, a.out_prefix)
    inputs = []
    if a.seed_registry:
        side = REG.load_registry(a.seed_registry); inputs.append(Path(a.seed_registry))
        if a.seed not in side['groups']['a6_tune']:
            raise ValueError('baseline seeds are the tuning seeds')
    elif not a.smoke:
        raise ValueError('--seed-registry required')
    ev, erec = RG.load_bank('a6', 'a6val', a.seed, a.s3_bank_root); ev = ev[:a.eval_targets]
    config = {'seed': a.seed, 'method': 'random', 'eval_T': a.eval_T, 'eval_bank': P.bank_digests(ev), 'eval_record': erec}
    if C.preflight(a.out_prefix, 'mlj_s3_a6_base', config):
        return
    meta = CELLS2.eval_meta(a.seed, 'random', a.eval_T, 6, 'W', 'a6val', {'role': 'tune'})
    tm = P.Timer()
    tables = CELLS2.evaluate(ev, 'random', a.eval_T, 6, 'W', a.seed, meta)
    tables['timing'] = pd.DataFrame([C.timing_row(meta, 'eval', tm.read())])
    C.write_artifacts(a.out_prefix, 'mlj_s3_a6_base', config, tables, extra_files=inputs,
                      metadata={**meta, 'eval_record': erec})


def cmd_random_bo6(a):
    C.guard_smoke(a.seed, a.eval_targets, a.eval_T, a.smoke, a.out_prefix)
    a.role = 'test'
    _, _, ev, erec, inputs = populations(a)
    config = {'seed': a.seed, 'method': 'random_bo6', 'eval_T': a.eval_T, 'n_samples': a.n_samples,
              'salt': SALT_RANDOM, 'eval_bank': P.bank_digests(ev), 'eval_record': erec}
    if C.preflight(a.out_prefix, 'mlj_s3_gfn_eval', config):
        return
    meta = eval_meta(a.seed, 'random_bo6', 'random-uniform-x6', a.eval_T, erec.get('split', 'eval'),
                     {'role': 'test', 'n_samples': a.n_samples, 'mode': 'none'})
    tm = P.Timer()
    tables = eval_sampled(ev, lambda e: RS.uniform_scorer, T=a.eval_T, seed=a.seed, n_samples=a.n_samples,
                          select='uniform', stop_mode='none', salt=SALT_RANDOM, meta=meta)
    tables['timing'] = pd.DataFrame([C.timing_row(meta, 'eval', tm.read())])
    C.write_artifacts(a.out_prefix, 'mlj_s3_gfn_eval', config, tables, extra_files=inputs,
                      metadata={**meta, 'eval_record': erec})


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'baseline', 'random-bo6'):
        s = sub.add_parser(name)
        s.add_argument('--seed', type=int, required=True); s.add_argument('--out-prefix', required=True)
        s.add_argument('--eval-T', type=int, default=60); s.add_argument('--eval-targets', type=int, default=20)
        s.add_argument('--train-targets', type=int, default=12)
        s.add_argument('--n-samples', type=int, default=6)
        s.add_argument('--bank-dir', default=str(P.BANK_DIR)); s.add_argument('--s3-bank-root', default=C.BANK_ROOT)
        s.add_argument('--seed-registry'); s.add_argument('--smoke', action='store_true')
    r = sub.choices['run']
    r.add_argument('--role', choices=['tune', 'test', 'double'], required=True)
    r.add_argument('--config', default='')
    r.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    r.add_argument('--episodes', type=int, default=600); r.add_argument('--train-T', type=int, default=60)
    r.add_argument('--selection'); r.add_argument('--skip-if-selected', action='store_true')
    return ap


def main(argv=None):
    C.init_oracle(ORACLE_MODE)                  # A6: standard dense oracle, no accelerator
    P.setup_logging()
    a = build_parser().parse_args(argv)
    if a.cmd == 'run':
        if a.role == 'double' and a.episodes != 1200 and not a.smoke:
            raise ValueError('the 2x arm trains 1200 episodes')
        cmd_run(a)
    elif a.cmd == 'baseline':
        cmd_baseline(a)
    else:
        cmd_random_bo6(a)
    C.require_s3_oracle(ORACLE_MODE)


if __name__ == '__main__':
    main()
