"""`bud` (plan §2.3): training-budget scaling on the benchmark cell. Oracle dense, generator `one` (fixed reference;
``--gen both`` only for the conditional sensitivity runs behind R_GATE_S4_BOTHX, prefix ..._bud_both_...).

Axes (m = --mult):
  U  same 12 training targets, data volume and optimisation steps both x m
  D  12 m training targets (existing 12 + new slots, nested 12 < 48 < 192), data volume and steps as U
  O  data as 1x, optimisation steps x m (S4 only)
learner        1x recipe                                   U                                   D
value_fiedler  value_rollouts 2 per target, episodes 300   value_rollouts 2m, episodes 300m    rollouts 2 per target on 12m targets, episodes 300m
S4             collect episodes 4 (12 targets), 3000 upd.  collect episodes 4m, updates 3000m  collect 4 ep. on 12m targets, updates 3000m
                                                           O: 1x collection, updates 3000m
ppo            episodes 300 (lr, clip of the a5select bundle; no re-selection per budget)
                                                           episodes 300m                       + 12m targets
dagger_tight / bc_tight  quota 10,000 x 12, updates 300    quota 10,000m, updates 300m         quota 10,000, 12m targets, updates 300m
                         (m in {1/4, 1, 4}; D only m = 4: the 12 eligible a2train targets + 36 s4a2train targets)
Allowed (learner, axis, mult) combinations are ALLOWED below; anything else is refused outside smoke / pilot runs.
Training sets are assembled here and passed to the unmodified trainers (mlj_stage4.arms). target_id is unique inside
every set (existing ids 0-11 / 0-79; new ids 12 + slot / 80 + slot) and no evaluation target is in a training set
(both checked; a violation fails the job). Existing banks are read with build_if_missing=False and their file sha256
is compared before / after.
A BudgetUnderfillError of a tight arm ends the job with an exclusion bundle (<prefix>_excluded_bundle.json): that
seed is removed from the arm by rule.

S4 runs in two jobs: ``--stage collect`` (kind mlj_s4_collect; the state set is a sidecar) and ``--stage arm
--collect-bundle <bundle>``. The O-axis arms read the 1x collection.

CLI (from direction5):
  python -m mlj_stage4.bud_run --seed 0 --learner value_fiedler --axis U --mult 16 \
      --out-prefix results/mlj_s4_r_mlj_s4_bud_value_fiedler_U16_seed0
  python -m mlj_stage4.bud_run --seed 0 --learner S4 --axis D --mult 4 --stage collect \
      --out-prefix results/mlj_s4_r_mlj_s4_bud_S4collect_D4_seed0
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pandas as pd

from mlj_stage2 import a5_ppo as A5
from mlj_stage2 import c1_ladder as C1
from mlj_stage4 import arms as A
from mlj_stage4 import banks as B
from mlj_stage4 import bud_bank as BB
from mlj_stage4 import common as C
from mlj_stage4 import gen_run as GR

P = C.P
ORACLE_MODE = 'dense'
LEARNERS = ('value_fiedler', 'S4', 'ppo', 'dagger_tight', 'bc_tight')
ALLOWED = {'value_fiedler': {'U': (1, 4, 16), 'D': (4, 16)},
           'S4': {'U': (1, 4, 16), 'D': (4, 16), 'O': (4, 16)},
           'ppo': {'U': (1, 4, 16), 'D': (4, 16)},
           'dagger_tight': {'U': (0.25, 1, 4), 'D': (4,)},
           'bc_tight': {'U': (0.25, 1, 4), 'D': (4,)}}
SELECTION = 'results/mlj_s2_r_mlj_s2_a5select_bundle.json'


def mult_tag(m):
    return 'q' if float(m) == 0.25 else str(int(m))


def scaled(base_value, m):
    v = base_value * float(m)
    if v != int(v):
        raise ValueError(f'{base_value} x {m} is not an integer')
    return int(v)


def value_recipe(axis, m, rollouts_1x=2, episodes_1x=300):
    """(value_rollouts per target, episodes) of value_PE. Rollouts are PER TARGET (VAL.collect): U scales them by m
    on the 12 targets; D keeps them on 12 m targets, so both axes collect m times the 1x data (plan §2.3: 'D: data
    volume and steps as U'; review C-07 — scaling both gave m^2). Optimisation steps (episodes) scale by m on both."""
    return (scaled(rollouts_1x, m) if axis == 'U' else int(rollouts_1x)), scaled(episodes_1x, m)


def n_train_targets(learner, axis, m, base=12):
    return base * int(m) if axis == 'D' else base


def training_set(learner, axis, m, seed, bank_dir, bud_dir, base=12):
    """(entries, record). Existing bank first (ids 0..), then the new D-axis slots."""
    tight = learner in A.TIGHT_METHOD
    banks, rec = GR.load_benchmark(seed, bank_dir, n_train=base, need=('a2train' if tight else 'train',))
    ents = list(banks['a2train' if tight else 'train'])
    out = {'existing_split': 'a2train' if tight else 'train', 'existing_ids': [e['target_id'] for e in ents],
           'existing_record': rec.get('a2train')}
    if axis == 'D' and int(m) > 1:
        split = 's4a2train' if tight else 's4train'
        extra, xrec = BB.load(split, seed, bud_dir, n=base * (int(m) - 1))
        ents += extra
        out.update(new_split=split, new_ids=[e['target_id'] for e in extra], new_record=xrec)
    C.assert_unique_ids(ents, f'bud {learner} {axis}{m}')
    if len(ents) != n_train_targets(learner, axis, m, base):
        raise ValueError(f'bud {learner} {axis}{m}: {len(ents)} training targets')
    return ents, out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--learner', required=True, choices=LEARNERS)
    ap.add_argument('--axis', required=True, choices=['U', 'D', 'O']); ap.add_argument('--mult', type=float, required=True)
    ap.add_argument('--out-prefix', required=True); ap.add_argument('--gen', default='one', choices=['one', 'both'])
    ap.add_argument('--stage', default='arm', choices=['arm', 'collect']); ap.add_argument('--collect-bundle')
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--bud-bank-dir', default=str(Path(C.BANK_ROOT) / BB.BUD_DIR))
    ap.add_argument('--selection', default=SELECTION)
    ap.add_argument('--eval-targets', type=int, default=GR.N_EVAL); ap.add_argument('--base-targets', type=int, default=12)
    ap.add_argument('--eval-T', type=int, default=A.T_EVAL); ap.add_argument('--K', type=int, default=A.K_EVAL)
    ap.add_argument('--episodes', type=int, default=A.EPISODES, help='1x value / PPO episodes')
    ap.add_argument('--value-rollouts', type=int, default=A.VALUE_KW['value_rollouts'], help='1x value rollouts')
    ap.add_argument('--quota', type=int, default=A.TIGHT['quota'], help='1x tight quota per target')
    ap.add_argument('--updates', type=int, default=None, help='1x updates (tight 300, S4 3000)')
    ap.add_argument('--collect-episodes', type=int, default=A.S4_KW['collect_episodes'], help='1x S4 collection episodes')
    ap.add_argument('--train-T', type=int, default=60)
    ap.add_argument('--lr', type=float, default=None); ap.add_argument('--clip', type=float, default=None)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(ORACLE_MODE, a.gen)
    P.setup_logging()
    rel = C.guard(a.seed, a.out_prefix, a.gen)
    m = a.mult
    if a.updates is None:
        a.updates = A.S4_KW['updates'] if a.learner == 'S4' else A.TIGHT['updates']
    if not rel:
        if m not in ALLOWED[a.learner].get(a.axis, ()):
            raise ValueError(f'({a.learner}, {a.axis}, {m}) is not a planned budget point')
        C.fixed(a.out_prefix, eval_targets=(a.eval_targets, GR.N_EVAL), base_targets=(a.base_targets, 12),
                eval_T=(a.eval_T, A.T_EVAL), K=(a.K, A.K_EVAL), episodes=(a.episodes, A.EPISODES),
                value_rollouts=(a.value_rollouts, 2), quota=(a.quota, A.TIGHT['quota']), train_T=(a.train_T, 60),
                updates=(a.updates, A.S4_KW['updates'] if a.learner == 'S4' else A.TIGHT['updates']),
                collect_episodes=(a.collect_episodes, 4), lr=(a.lr, None), clip=(a.clip, None))
    if (a.stage == 'collect') != (a.learner == 'S4' and a.stage == 'collect') or (a.learner == 'S4' and a.stage == 'arm'
                                                                                 and not a.collect_bundle):
        raise ValueError('S4 runs as --stage collect, then --stage arm --collect-bundle; other learners use --stage arm')
    sha0 = B.files_sha(a.bank_dir, [a.seed], ('eval', 'train', 'a2train'))
    ev = P.load_bank(a.seed, 'eval', a.eval_targets, a.bank_dir, build_if_missing=False)
    data_axis = 'U' if a.axis == 'O' else a.axis                 # O: the 1x data set
    data_mult = 1 if a.axis == 'O' else m
    tr, trec = training_set(a.learner, data_axis, data_mult, a.seed, a.bank_dir, a.bud_bank_dir, a.base_targets)
    C.assert_no_leak(ev, tr, f'bud {a.learner}')
    recipe = {'axis': a.axis, 'mult': m, 'train_targets': len(tr)}
    config = {**{k: v for k, v in vars(a).items() if k not in ('bank_dir', 'bud_bank_dir', 'selection')},
              'experiment': 'bud', 'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr),
              'training_set': trec, 'bank_files_sha256': sha0}
    xm = {'experiment': 'bud', 'axis': a.axis, 'mult': m}

    # ---------------- S4 collection ----------------
    if a.stage == 'collect':
        episodes = scaled(a.collect_episodes, m) if a.axis == 'U' else a.collect_episodes
        config['collect_episodes_used'] = episodes
        if C.preflight(a.out_prefix, 'mlj_s4_collect', config):
            return
        states, rows, cost = A.s4_collect(tr, a.seed, episodes)
        cid = C1.content_id(states)
        data = Path(a.out_prefix + '_data.pkl.gz')
        P.atomic_pickle_gz({'states': states, 'content_id': cid, 'cfg': dataclasses.asdict(C1.model_cfg()),
                            'train_bank': P.bank_digests(tr)}, data)
        meta = {'seed': a.seed, 'experiment': 'bud', 'axis': a.axis, 'mult': m, 'n_states': len(states),
                'content_id': cid, 'collect_episodes': episodes, 'train_targets': len(tr)}
        C.write_artifacts(a.out_prefix, 'mlj_s4_collect', config,
                          {'states': rows.assign(seed=a.seed), 'timing': pd.DataFrame([C.timing_row(meta, 'collect', cost)])},
                          extra_files=[data], metadata={**meta, 'max_rss_mb': C.max_rss_mb()})
        _bank_unchanged(a, sha0); return

    inputs = []; ck = None
    path = a.out_prefix + '_model.pt'
    if a.learner == 'S4':
        b = C.validate_bundle(a.collect_bundle, 'mlj_s4_collect')
        _, man = C.read_manifest(a.collect_bundle)
        mc = man['config']
        if mc['seed'] != a.seed or mc['train_bank'] != P.bank_digests(tr) or b['gen'] != a.gen or \
                (mc['axis'], mc['mult']) != (data_axis, float(data_mult)):
            raise ValueError('collection bundle belongs to another seed / training set / generator / budget point')
        config['collection_id'] = man['metadata']['content_id']; inputs.append(Path(a.collect_bundle))
    if a.learner == 'ppo':
        if a.lr is None or a.clip is None:
            sel = A5.load_selection(a.selection); a.lr, a.clip = sel['lr'], sel['clip']
            inputs.append(Path(a.selection)); config['selection_id'] = P.file_sha256(a.selection)
            if a.seed in sel['tune_seeds']:
                raise ValueError('a final seed must not be a tuning seed')
        config['lr'], config['clip'] = a.lr, a.clip
    if C.preflight(a.out_prefix, 'mlj_s4_arm', config):
        return
    if A.is_excluded(a.out_prefix):
        print('[skip] excluded by rule (exclusion bundle complete)'); return
    try:
        if a.learner == 'value_fiedler':
            vr, ep = value_recipe(a.axis, m, a.value_rollouts, a.episodes)
            vkw = {**A.VALUE_KW, 'value_rollouts': vr}
            recipe.update(value_rollouts=vr, episodes=ep)
            ck = A.train_legacy('value_fiedler', a.seed, tr, path, episodes=recipe['episodes'], value_kw=vkw,
                                train_T=a.train_T, extra_meta=xm)
        elif a.learner == 'ppo':
            recipe.update(episodes=scaled(a.episodes, m), lr=a.lr, clip=a.clip)
            ck = A.train_ppo(a.seed, tr, path, a.lr, a.clip, recipe['episodes'], extra_meta=xm)
        elif a.learner in A.TIGHT_METHOD:
            q = scaled(a.quota, m) if a.axis == 'U' else a.quota
            recipe.update(quota=q, updates=scaled(a.updates, m))
            ck = A.train_tight(a.learner, a.seed, tr, path, {'quota': q, 'updates': recipe['updates'],
                                                             'train_T': a.train_T}, xm)
        else:                                                       # S4 arm
            data = P.gz_pickle_load(str(a.collect_bundle)[:-len('_bundle.json')] + '_data.pkl.gz')
            if data['content_id'] != config['collection_id']:
                raise ValueError('collection content id mismatch')
            recipe.update(updates=scaled(a.updates, m), n_states=len(data['states']))
            ck = A.s4_train(data['states'], a.seed, path, P.bank_digests(tr), updates=recipe['updates'], extra_meta=xm)
            del data
    except A.Excluded as ex:
        A.write_excluded(a.out_prefix, config, ex.reason, ex.diagnostics)
        _bank_unchanged(a, sha0); return
    meta = A.eval_meta(a.seed, a.learner, a.K, 'eval',
                       {'experiment': 'bud', 'axis': a.axis, 'mult': m, 'gen': a.gen, 'train_targets': len(tr),
                        'train_fingerprint': ck['train_fingerprint'], 'model_id': P.file_sha256(path)}, a.eval_T)
    tm = P.Timer()
    tables = (A.s4_evaluate(ev, ck, a.seed, meta, a.K, a.eval_T) if a.learner == 'S4'
              else A.evaluate(ev, a.learner, a.seed, meta, a.K, a.eval_T, ck))
    cost = tm.read()
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, cost, ck))
    tables['train'] = A.train_table({**meta, **{f'recipe_{k}': v for k, v in recipe.items()}}, ck)
    C.write_artifacts(a.out_prefix, 'mlj_s4_arm', config, tables, extra_files=inputs, checkpoints=[path],
                      metadata={**meta, 'recipe': recipe, 'training': ck.get('extra', {}), 'training_set': trec})
    _bank_unchanged(a, sha0)
    C.require(ORACLE_MODE, a.gen)


def _bank_unchanged(a, sha0):
    if B.files_sha(a.bank_dir, [a.seed], ('eval', 'train', 'a2train')) != sha0:
        raise RuntimeError('an existing benchmark-cell bank file changed during the run')


if __name__ == '__main__':
    main()
