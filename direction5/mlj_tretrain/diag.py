"""TR training-side diagnostics (plan 개정 1113 R.2, R.3; review M2, M3). Descriptive only.

A2 (DAgger-tight, BC-tight, conditional fixed-episode arm), per (T, seed), from the training bundle's episodes.csv,
_data.pkl.gz and checkpoint collection_stats:
  episodes; stop-reason shares; mean stop depth; share that ran to the episode-length cap; teacher u=0.1 hit rate;
  label shares with depth >= 30 and >= 60; teacher W at labels (median, p10);
  collection ROUNDS (one pass over the 12 training targets; DAgger updates only between rounds) and policy updates
  per round; per label the number of optimizer updates completed BEFORE it was collected (reconstructed from the
  label's cumulative teacher_calls and round index: updates after round r = floor(calls_end(r) * updates / budget));
  share of labels collected before any update; expected share of student-chosen actions (weight 1 - beta) taken by
  the untrained policy.  BC (beta = 1, updates after collection) has 0 updates before every label by construction.
B1 common-setting BC: training oracle calls; states ~ (calls - n_targets) / (expert_k + 1) (one reset call per target,
  K expert calls + 1 residual per step; exact when every step has >= K valid candidates); states beyond the T=60
  model's; weights identical to the T=60 model.
REINFORCE: training oracle calls, calls per episode; weights identical to the T=60 model (not expected).
"""
from __future__ import annotations

import gzip
import pickle

import numpy as np
import pandas as pd
import torch

from mlj_tretrain import cells as C
from mlj_tretrain.abcheck import compare_state_dicts


def _ck(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def rounds_and_updates(data, method, updates, budget):
    """Per-label updates completed before collection, rounds, updates per round (see module doc)."""
    if not data:
        return np.array([]), 0, []
    rnd = np.array([d['episode'] for d in data]); calls = np.array([d['teacher_calls'] for d in data])
    rounds = sorted(set(rnd.tolist()))
    after = {}
    for r in rounds:
        end = int(calls[rnd == r].max())
        after[r] = min(updates, end * updates // budget) if method == 'dagger' else 0
    before, prev = {}, 0
    for r in rounds:
        before[r] = prev; prev = after[r]
    per_round = [after[r] - before[r] for r in rounds]
    return np.array([before[r] for r in rnd]), len(rounds), per_round


def a2_row(train_prefix, method, T, seed, learner):
    ck = _ck(train_prefix + '_model.pt'); st = ck['collection_stats']; cfg = ck['train_meta']
    ep = pd.read_csv(train_prefix + '_episodes.csv')
    with gzip.open(train_prefix + '_data.pkl.gz', 'rb') as f:
        data = pickle.load(f)
    depth = np.array([d['depth'] for d in data]); tw = np.array([d['teacher_W'] for d in data], float)
    beta = np.array([d['beta'] for d in data], float)
    ub, n_rounds, per_round = rounds_and_updates(data, method, cfg['updates'], cfg['teacher_budget'])
    w_student = 1.0 - beta
    reasons = ep.reason.value_counts(normalize=True)
    row = {'learner': learner, 'T': T, 'train_T': cfg['train_T'], 'seed': seed, 'episodes': len(ep),
           'mean_stop_depth': float(ep.stop_depth.mean()), 'frac_to_cap': float((ep.reason == 'horizon').mean()),
           'teacher_tight_hit_rate': float(ep.teacher_tight_hit.mean()),
           'labels': len(data), 'teacher_calls': st['teacher_calls'], 'updates': st['updates'],
           'frac_labels_depth_ge30': float((depth >= 30).mean()), 'frac_labels_depth_ge60': float((depth >= 60).mean()),
           'teacher_W_median': float(np.median(tw)), 'teacher_W_p10': float(np.percentile(tw, 10)),
           'rounds': n_rounds, 'updates_per_round_mean': float(np.mean(per_round)) if per_round else float('nan'),
           'updates_before_label_mean': float(ub.mean()), 'frac_labels_before_any_update': float((ub == 0).mean()),
           'student_action_share_untrained': (float(w_student[ub == 0].sum() / w_student.sum())
                                              if method == 'dagger' and w_student.sum() > 0 else float('nan')),
           'train_cpu_s': ck['train_cost']['cpu_s'], 'train_oracle_calls': ck['train_cost']['oracle_calls']}
    for r in ('horizon', 'stop_band', 'teacher_budget', 'no_valid_candidate'):
        row[f'reason_{r}'] = float(reasons.get(r, 0.0))
    return row


def b1_row(spec, learner, T, seed):
    ckp = C.checkpoint_for(spec, learner, T, seed); ck = _ck(ckp)
    base = _ck(C.s1_checkpoint(spec, learner, seed))
    same, _ = compare_state_dicts(ck['state_dict'], base['state_dict'])
    calls = float(ck['train_cost']['oracle_calls'])
    row = {'learner': learner, 'T': T, 'train_T': ck['train_meta']['train_T'], 'seed': seed,
           'train_oracle_calls': calls, 'train_cpu_s': ck['train_cost']['cpu_s'], 'identical_to_T60': bool(same)}
    if learner == 'bc':
        k = ck['train_meta']['expert_k']; n = ck['train_meta']['train_targets']
        st = (calls - n) / (k + 1); st60 = (float(base['train_cost']['oracle_calls']) - n) / (k + 1)
        row.update(states_approx=st, states_beyond_T60_model_approx=st - st60,
                   frac_states_beyond_T60_model_approx=(st - st60) / st if st > 0 else float('nan'))
    else:
        row.update(calls_per_episode=calls / ck['train_meta']['episodes'])
    return row


def collect(spec, fixep=False):
    rows = []
    for learner in ('dagger_tight', 'bc_tight'):
        for T in C.TRAIN_TS[learner]:
            for s in spec.seeds:
                rows.append(a2_row(C.checkpoint_for(spec, learner, T, s)[:-len('_model.pt')], C.METHOD[learner], T, s, learner))
    if fixep:
        for s in spec.seeds:
            rows.append(a2_row(C.checkpoint_for(spec, 'dagger_tight_fixep', 240, s)[:-len('_model.pt')], 'dagger', 240, s,
                               'dagger_tight_fixep'))
    for learner in ('bc', 'reinforce'):
        for T in C.TRAIN_TS[learner]:
            for s in spec.seeds:
                rows.append(b1_row(spec, learner, T, s))
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in ('learner', 'T', 'seed') and pd.api.types.is_numeric_dtype(df[c])]
    summ = df.groupby(['learner', 'T'])[num].mean().reset_index().assign(seed='mean')
    return pd.concat([df, summ], ignore_index=True)


def identity(spec, fixep=False):
    """Per learner, T != 60, seed: weights identical to the T=60 model?"""
    rows = []
    for learner in C.LEARNERS:
        for T in C.TRAIN_TS[learner]:
            if T == 60:
                continue
            for s in spec.seeds:
                a = _ck(C.checkpoint_for(spec, learner, T, s))['state_dict']
                b = _ck(C.checkpoint_for(spec, learner, 60, s))['state_dict']
                same = compare_state_dicts(a, b)[0]
                hits = None
                if same:                       # code review m7: identical weights must give identical evaluations
                    ta = pd.read_csv(C.eval_prefix(spec, learner, T, s) + '_targets.csv').sort_values('target_id')
                    tb = pd.read_csv(C.eval_prefix(spec, learner, 60, s) + '_targets.csv').sort_values('target_id')
                    cols = [c for c in ta.columns if c.startswith('hit_u')]
                    hits = bool(len(cols) == 12 and ta[cols].to_numpy().tolist() == tb[cols].to_numpy().tolist())
                rows.append({'learner': learner, 'T': T, 'seed': s, 'identical_to_T60': same,
                             'hits_identical_if_weights_identical': hits})
    df = pd.DataFrame(rows)
    summ = df.groupby(['learner', 'T']).identical_to_T60.agg(['sum', 'count']).reset_index()
    summ = summ.rename(columns={'sum': 'n_identical', 'count': 'n_seeds'})
    bad = df[df.identical_to_T60 & (df.hits_identical_if_weights_identical != True)]   # noqa: E712
    summ['n_identical_weights_but_hits_differ'] = [int(((bad.learner == r.learner) & (bad['T'] == r.T)).sum())
                                                   for r in summ.itertuples()]
    return df, summ
