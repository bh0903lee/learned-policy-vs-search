"""Shared training / evaluation of Stage 4 arms on explicit bank entries (plan §3.3: function-level reuse).

Every trainer below is an EXISTING function called unmodified; this module only assembles the training set, calls the
trainer under the installed oracle and generator, and stores an immutable Stage 4 checkpoint:
  value_fiedler, bc   ``mlj.run_unified.train`` (legacy VAL.collect + VAL.train_value / U.train_bc_offline; banked G0,
                      fixed trainer seeding; the B1 "common settings")
  bc_tight, dagger_tight  ``mlj.stage1.imitation.train_imitation`` (A2 recipe; quota / updates scale with the budget)
  S4 (C1 scorer)      ``mlj_stage2.c1_ladder.collect`` / ``train_arm`` / ``c1_rollout``
  ppo                 ``mlj_stage2.a5_ppo.train_ppo``
Evaluation is ``mlj_stage2.cells.evaluate`` -> ``mlj.protocol.rollout`` (conn=reject, rng=seeded, banked G0, K-valid
walk), i.e. the Stage 1 runner semantics. No `a7_*` function of Stage 3 is called.
Each (seed, arm) records: training oracle calls by phase, collected states / labels, label saturation, DAgger rounds
and updates per round, final loss, CPU seconds, peak RSS.
"""
from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mlj import run_unified as R
from mlj.stage1 import imitation as IM
from mlj_stage2 import a5_ppo as A5
from mlj_stage2 import c1_ladder as C1
from mlj_stage2 import cells as CELLS2
from mlj_stage4 import common as C

P = C.P
d0 = R.d0
VALUE_KW = {'value_depth': 3, 'value_b': 4, 'value_kexpand': 6, 'value_rollouts': 2, 'value_rollout_len': 10,
            'value_collect_k': 6}
TIGHT = {'train_T': 60, 'quota': 10000, 'updates': 300, 'batch_size': 32, 'expert_k': 8, 'stop_band': 0.1,
         'score': 'wl1', 'deep_depth': 30, 'eligibility_w0_gt': 1.0}
S4_KW = {'collect_episodes': 4, 'collect_T': 60, 'collect_K': 8, 'p_greedy': 0.5, 'updates': 3000,
         'states_per_batch': 8, 'lr': 1e-3}
EPISODES = 300
T_EVAL = 60
K_EVAL = 6
# arm -> (protocol method for CELLS2.evaluate, checkpoint method name, default K)
EVAL_KIND = {'random': ('random', None), 'wgreedy': ('greedy', None), 'value_fiedler': ('value_fiedler', 'value_fiedler'),
             'bc': ('learned', 'bc'), 'bc_tight': ('learned', 'bc'), 'dagger_tight': ('learned', 'dagger'),
             'ppo': ('learned', 'ppo_real')}
TIGHT_METHOD = {'bc_tight': 'bc', 'dagger_tight': 'dagger'}
LABEL = {'random': 'random', 'value_fiedler': 'value_fiedler-K6', 'bc': 'bc-current', 'bc_tight': 'bc-tight',
         'dagger_tight': 'dagger-tight', 'ppo': 'ppo_real', 'S4': 'c1_S4', 'S4p': 'c1_S4p'}


class Excluded(Exception):
    """The arm is removed for this seed by a pre-specified rule (exhaustion, BudgetUnderfillError)."""

    def __init__(self, reason, diagnostics=None):
        super().__init__(reason); self.reason = reason; self.diagnostics = diagnostics or {}


@contextlib.contextmanager
def capture_training_data(stats):
    """Call-through wrappers recording training-data volume (BC demo states; value states and labels). No RNG use."""
    VAL = R.VAL
    orig_collect, orig_gs = VAL.collect, d0.greedy_select

    def collect(*args, **kw):
        data = orig_collect(*args, **kw)
        lab = np.array([float(d[2]) for d in data], float)
        stats.update(value_states=len(data), label_mean=float(lab.mean()) if len(lab) else float('nan'),
                     label_q50=float(np.quantile(lab, .5)) if len(lab) else float('nan'),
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


class _Cost:
    def __init__(self):
        self.tm = P.Timer(); self.ph0 = dict(P.ORACLE.by_phase)

    def read(self):
        by = {p: v - self.ph0.get(p, 0) for p, v in P.ORACLE.by_phase.items() if v - self.ph0.get(p, 0)}
        return {**self.tm.read(), 'oracle_by_phase': by, 'max_rss_mb': round(C.max_rss_mb(), 1),
                'host': P.env_versions()['host']}


def _reuse(ckpt_path, method, seed, meta, cfg_d, bank):
    """An existing checkpoint is reused only when its training fingerprint equals the requested one."""
    if not Path(ckpt_path).exists():
        return None
    ck = C.load_checkpoint_blob(ckpt_path, method, seed)
    mode, gen = C.require()
    if ck['train_fingerprint'] != C.train_fingerprint(mode, gen, meta, cfg_d, bank):
        raise ValueError(f'{Path(ckpt_path).name}: existing checkpoint has another training configuration')
    return ck


def train_legacy(method, seed, entries, ckpt_path, *, episodes=EPISODES, value_kw=None, train_T=60, extra_meta=None):
    """value_fiedler / bc with the B1 recipe on `entries`; returns the validated checkpoint blob."""
    if method not in ('value_fiedler', 'bc'):
        raise ValueError(method)
    C.assert_unique_ids(entries, method)
    cfg = R.model_cfg(method, train_T)
    la = CELLS2.legacy_args(method, seed, train_T, len(entries), episodes, value_kw or VALUE_KW)
    meta = {**R.train_meta(la), 'train_T': train_T, **(extra_meta or {})}
    bank = P.bank_digests(entries); cfg_d = dataclasses.asdict(cfg)
    ck = _reuse(ckpt_path, method, seed, meta, cfg_d, bank)
    if ck is not None:
        return ck
    stats = {}; cost = _Cost()
    with capture_training_data(stats):
        model, extra = R.train(method, cfg, seed, entries, la)
    tc = cost.read()
    stats['train_oracle_calls'] = tc['oracle_calls']
    C.save_checkpoint(ckpt_path, state_dict=model.state_dict(), method=method, cfg=cfg_d, train_meta=meta,
                      train_bank=bank, train_cost=tc, extra={**extra, **stats},
                      train_bank_build_cost=R.warm_build_cost(entries))
    return C.load_checkpoint_blob(ckpt_path, method, seed)


def tight_config(method, seed, n_targets, recipe):
    r = dict(recipe)
    return IM.TrainConfig(method=method, train_T=r['train_T'], quota=r['quota'], teacher_budget=r['quota'] * n_targets,
                          updates=r['updates'], batch_size=r['batch_size'], expert_k=r['expert_k'],
                          stop_band=r['stop_band'], seed=seed, score=r['score'], deep_depth=r['deep_depth'],
                          eligibility_w0_gt=r['eligibility_w0_gt'])


def tight_diagnostics(stats):
    ep = pd.DataFrame(stats['episodes'])
    rounds = int(ep.episode.max()) + 1 if len(ep) else 0
    return {'episodes': len(ep), 'rounds': rounds, 'updates': stats['updates'],
            'updates_per_round': stats['updates'] / rounds if rounds else float('nan'),
            'mean_stop_depth': float(ep.stop_depth.mean()) if len(ep) else float('nan'),
            'teacher_tight_hit_rate': stats['teacher_candidate_tight_hit_rate'],
            'deep_label_fraction': stats['deep_label_fraction'], 'labels': stats['labels'],
            'teacher_calls': stats['teacher_calls'], 'transitions': stats['transitions'],
            'final_loss': float(np.mean(stats['losses'][-20:])) if stats['losses'] else float('nan')}


def train_tight(arm, seed, entries, ckpt_path, recipe=None, extra_meta=None):
    """bc_tight / dagger_tight (A2 recipe). BudgetUnderfillError -> Excluded (pre-specified rule, plan §2.3)."""
    method = TIGHT_METHOD[arm]; recipe = {**TIGHT, **(recipe or {})}
    C.assert_unique_ids(entries, arm)
    tc = tight_config(method, seed, len(entries), recipe)
    cfg = R.model_cfg(method, tc.train_T); cfg_d = dataclasses.asdict(cfg)
    meta = {**dataclasses.asdict(tc), 'T': tc.train_T, 'conn': 'reject', 'rng': 'seeded', **(extra_meta or {})}
    bank = P.bank_digests(entries)
    ck = _reuse(ckpt_path, method, seed, meta, cfg_d, bank)
    if ck is not None:
        return ck
    cost = _Cost()
    try:
        model, _data, stats, _ = IM.train_imitation(entries, tc)
    except IM.BudgetUnderfillError as exc:
        raise Excluded('BudgetUnderfillError', {'message': str(exc), **C.jsonable(exc.diagnostics)}) from exc
    del _data
    tcost = cost.read()
    C.save_checkpoint(ckpt_path, state_dict=model.state_dict(), method=method, cfg=cfg_d, train_meta=meta,
                      train_bank=bank, train_cost=tcost, extra=tight_diagnostics(stats),
                      collection_stats={'episodes': stats['episodes'], 'losses': stats['losses']},
                      train_bank_build_cost=R.warm_build_cost(entries), training_distribution=IM.A2_DISTRIBUTION_NOTE)
    return C.load_checkpoint_blob(ckpt_path, method, seed)


def train_ppo(seed, entries, ckpt_path, lr, clip, episodes, extra_meta=None):
    """Multi-epoch PPO (Stage 2 A5 implementation) with the selected (lr, clip); no re-selection per budget."""
    pc = A5.PPOConfig(lr=lr, clip=clip, total_episodes=int(episodes))
    cfg = A5.model_cfg(pc); cfg_d = dataclasses.asdict(cfg)
    meta = {'method': 'ppo_real', 'seed': seed, 'ppo': dataclasses.asdict(pc), 'train_targets': len(entries),
            **(extra_meta or {})}
    bank = P.bank_digests(entries)
    ck = _reuse(ckpt_path, 'ppo_real', seed, meta, cfg_d, bank)
    if ck is not None:
        return ck
    cost = _Cost()
    policy, cfg, plog, eps, counts = A5.train_ppo(entries, pc, seed)
    tcost = {**cost.read(), **counts}
    if plog.empty:
        raise RuntimeError('PPO produced no update (no transitions)')
    summ = A5.ppo_summary(plog)
    C.save_checkpoint(ckpt_path, state_dict=policy.state_dict(), method='ppo_real', cfg=cfg_d, train_meta=meta,
                      train_bank=bank, train_cost=tcost, extra={**counts, **summ},
                      train_bank_build_cost=R.warm_build_cost(entries))
    return C.load_checkpoint_blob(ckpt_path, 'ppo_real', seed)


def model_from(ck):
    cfg = d0.D0Config(**ck['cfg']); net = R.new_model(ck['method'], cfg)
    net.load_state_dict(ck['state_dict']); net.eval()
    return net, cfg


def eval_meta(seed, arm, K, split, extra=None, T=T_EVAL):
    method, _ = EVAL_KIND.get(arm, (arm, None))
    label = f'greedy-W-K{K}' if arm == 'wgreedy' else LABEL.get(arm, arm)
    return dict(seed=seed, method=arm, label=label, arm=arm, eval_T=T, K=K if K is not None else -1,
                score='W' if arm == 'wgreedy' else '', conn='reject', rng='seeded', eps_profile='tol',
                eval_split=split, **(extra or {}))


def evaluate(entries, arm, seed, meta, K=K_EVAL, T=T_EVAL, ck=None):
    """{'bands','targets','traj'} of `arm` on `entries` (Stage 1 runner semantics)."""
    kind, _ = EVAL_KIND[arm]
    kw = {}
    if ck is not None:
        net, cfg = model_from(ck)
        kw = {'net': net, 'cfg': cfg} if kind == 'value_fiedler' else {'policy': net, 'pcfg': cfg}
    elif kind in ('value_fiedler', 'learned'):
        raise ValueError(f'{arm} needs a checkpoint')
    return CELLS2.evaluate(entries, kind, T, K if arm != 'ppo' else None, 'W', seed, meta, **kw)


# ───────────────────────────── S4 (C1 scorer, all five channels) ─────────────────────────────
def s4_collect(entries, seed, episodes=None, kw=None):
    kw = {**S4_KW, **(kw or {})}
    C.assert_unique_ids(entries, 'S4 collection')
    cost = _Cost()
    with P.ORACLE.phase('collect'):
        states, rows = C1.collect(entries, seed, episodes if episodes is not None else kw['collect_episodes'],
                                  kw['collect_T'], kw['collect_K'], kw['p_greedy'], C1.model_cfg())
    if not states:
        raise RuntimeError('S4 collection produced no states')
    return states, rows, cost.read()


def s4_train(states, seed, ckpt_path, train_bank, updates=None, kw=None, arm='S4', extra_meta=None, method=None):
    kw = {**S4_KW, **(kw or {})}; updates = int(updates if updates is not None else kw['updates'])
    method = method or ('c1_' + arm)
    cid = C1.content_id(states)
    meta = {'method': method, 'arm': arm, 'seed': seed, 'updates': updates, 'states_per_batch': kw['states_per_batch'],
            'lr': kw['lr'], 'collection_id': cid, 'n_states': len(states), 'label': 'log1p(W after swap, exact dense)',
            'loss': 'MSE', 'open_channels': list(C1.ARMS[arm]), **(extra_meta or {})}
    cfg_d = dataclasses.asdict(C1.model_cfg())
    ck = _reuse(ckpt_path, method, seed, meta, cfg_d, train_bank)
    if ck is not None:
        return ck
    cost = _Cost()
    model, cfg, norm, log, diag = C1.train_arm(states, arm, seed, updates, kw['states_per_batch'], kw['lr'])
    tcost = cost.read()
    C.save_checkpoint(ckpt_path, state_dict=model.state_dict(), method=method, cfg=dataclasses.asdict(cfg),
                      train_meta=meta, train_bank=train_bank, train_cost=tcost,
                      extra={**diag, 'final_loss': log[-1]['train_mse'] if log else float('nan')},
                      norm={k: np.asarray(v).tolist() for k, v in norm.items()}, train_log=log, c1_arm=arm)
    return C.load_checkpoint_blob(ckpt_path, method, seed)


def s4_model(ck):
    cfg = d0.D0Config(**ck['cfg']); m = C1.C1Scorer(4 + cfg.k_pe, cfg).to(P.DEV)
    m.load_state_dict(ck['state_dict']); m.eval()
    if not np.array_equal(m.mask.cpu().numpy(), C1.mask_of(ck['c1_arm'])):
        raise ValueError('C1 checkpoint mask differs from its arm definition')
    return m, {k: np.array(v, np.float32) for k, v in ck['norm'].items()}


def s4_evaluate(entries, ck, seed, meta, K=K_EVAL, T=T_EVAL):
    model, norm = s4_model(ck); traj, summ = [], []
    with P.ORACLE.phase('eval'):
        for e in entries:
            P.validate_entry(e)
            rows, s = C1.c1_rollout(e, model, ck['c1_arm'], norm, T, K, seed)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s})
    return {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)), 'targets': pd.DataFrame(summ),
            'traj': pd.DataFrame(traj)}


# ───────────────────────────── bundle helpers ─────────────────────────────
def timing_rows(meta, eval_cost, ck=None):
    rows = [C.timing_row(meta, 'eval', eval_cost)]
    if ck is not None:
        rows.append({**C.timing_row(meta, 'train_original', ck['train_cost']),
                     'max_rss_mb': ck['train_cost'].get('max_rss_mb'),
                     'oracle_by_phase': str(ck['train_cost'].get('oracle_by_phase', {}))})
        if ck.get('train_bank_build_cost'):
            rows.append(C.timing_row(meta, 'warm_train', ck['train_bank_build_cost']))
    return rows


def train_table(meta, ck):
    """One row of training diagnostics (plan §2.3 'diagnostics') for the arm bundle."""
    if ck is None:
        return pd.DataFrame([{**meta, 'trained': 0}])
    ex = {k: v for k, v in (ck.get('extra') or {}).items() if isinstance(v, (int, float, str, bool))}
    tc = ck['train_cost']
    return pd.DataFrame([{**meta, 'trained': 1, 'train_cpu_s': tc.get('cpu_s'), 'train_wall_s': tc.get('wall_s'),
                          'train_oracle_calls': tc.get('oracle_calls'), 'train_max_rss_mb': tc.get('max_rss_mb'),
                          'train_targets': len(ck['train_bank']), 'train_gen': ck['gen'],
                          'train_fingerprint': ck['train_fingerprint'], **{f'd_{k}': v for k, v in ex.items()}}])


def excluded_prefix(prefix):
    return str(prefix) + '_excluded'


def is_excluded(prefix):
    """True when a complete exclusion bundle of this arm exists (restart: the job is done)."""
    return C.is_complete(excluded_prefix(prefix), 'mlj_s4_excluded')


def write_excluded(prefix, config, reason, diagnostics):
    """A complete bundle `<prefix>_excluded_bundle.json` stating that the arm is excluded for this seed by a
    pre-specified rule, so the job ends successfully (DONE) and the registry can tell an exclusion from a failure."""
    ep = excluded_prefix(prefix)
    cfg = {'arm_config': config, 'reason': reason}
    if C.preflight(ep, 'mlj_s4_excluded', cfg):
        return Path(ep + '_bundle.json')
    print(f'[excluded] {Path(str(prefix)).name}: {reason}')
    return C.write_artifacts(ep, 'mlj_s4_excluded', cfg,
                             {'failure': pd.DataFrame([{'reason': reason, 'diagnostics': str(C.jsonable(diagnostics))}])},
                             metadata={'excluded': True, 'reason': reason, 'diagnostics': diagnostics})


def torch_threads():
    return torch.get_num_threads()
