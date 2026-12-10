"""`sat` (plan §1.1, §10-1, §10-2, §10-6): the D axis of Stage 4 `bud`, extended. Oracle dense, generator `one`.
Adapted COPY of mlj_stage4/bud_run.py (training-set assembly, recipe, bundle record; PROVENANCE.json); the trainers,
evaluators and checkpoints are Stage 4's (``mlj_stage4.arms``, unmodified).

D_m (m = --mult) has 12 m training targets, data volume and optimisation steps scale as Stage 4's D axis:
  value_fiedler  rollouts 2 per target on 12 m targets, episodes 300 m          planned: D32, D64
  ppo            episodes 300 m on 12 m targets (lr, clip of the a5select bundle)  planned: D32, D64
  dagger_tight   quota 10,000 per target, 12 m targets (W(G0) > 1), updates 300 m  planned: D8, D16
  S4             collect 4 episodes on 12 m targets, updates 3000 m             refill only (D16, seed 2)
  refills        value_fiedler / ppo / S4 (collect + arm) at D16 for seed 2 only (Stage 4's registry-collision gap)
Training sets (plan §10-1, every seed): train 0-11 + the first 12 m - 12 eligible targets of (s4train, then s5train);
tight: the 12 eligible a2train targets + the first 12 m - 12 of (s4a2train's 36, then s5a2train). So D16 of seed 2 is
s4train 179 + s5train 1, the sets are nested (12 < 48 < 192 < 384 < 768; tight 12 < 48 < 96 < 192) and no target
appears twice. target_id unique and no evaluation target in a training set (checked; a violation fails the job).
Existing banks (benchmark eval / train / a2train, Stage 4 s4train / s4a2train) and the Stage 5 banks read by the job
are compared by sha256 before / after (a change fails the job).
Memory (plan §10-6): before training the job waits (common.mem_wait) until MemAvailable minus the remaining growth of
the Stage 5 jobs already running on this host is >= 1.3 x the arm's need (16 GB dagger D8, 30 GB dagger D16, small
otherwise), at most 24 h; the wait is recorded in the bundle (metadata.mem_wait).
Equivalence run (plan §10-2): ``--equiv-stage4`` with a ``_equiv_`` prefix runs a Stage 4 D point (e.g. ppo D4,
seed 0) through this code; the pilot compares hit_u* with the Stage 4 bundle.

CLI (from direction5):
  python -m mlj_stage5.s5_run --seed 0 --learner dagger_tight --mult 16 \
      --out-prefix results/mlj_s5_r_mlj_s5_sat_dagger_tight_D16_seed0
  python -m mlj_stage5.s5_run --seed 2 --learner S4 --mult 16 --stage collect \
      --out-prefix results/mlj_s5_r_mlj_s5_sat_S4collect_D16_seed2
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pandas as pd

from mlj_stage2 import a5_ppo as A5
from mlj_stage2 import c1_ladder as C1
from mlj_stage4 import arms as A
from mlj_stage4 import bud_bank as BB4
from mlj_stage4 import bud_run as BR4
from mlj_stage4 import gen_run as GR
from mlj_stage5 import banks as B
from mlj_stage5 import common as C
from mlj_stage5 import s5_bank as SB

P = C.P
ORACLE_MODE = 'dense'
LEARNERS = ('value_fiedler', 'ppo', 'dagger_tight', 'S4')
ALLOWED = {'value_fiedler': (32, 64), 'ppo': (32, 64), 'dagger_tight': (8, 16)}
REFILL = {'value_fiedler': 16, 'ppo': 16, 'S4': 16}
REFILL_SEEDS = (2,)
SELECTION = BR4.SELECTION
scaled, value_recipe = BR4.scaled, BR4.value_recipe


def out_name(learner, m, seed, stage='arm'):
    return f'{C.ROOT}_sat_{learner}{"collect" if stage == "collect" else ""}_D{int(m)}_seed{seed}'


def planned(learner, m, seed):
    return int(m) in ALLOWED.get(learner, ()) or (REFILL.get(learner) == int(m) and seed in REFILL_SEEDS)


def training_set(learner, m, seed, bank_dir, s4_dir, s5_dir, base=12):
    """(entries, record) of D_m (plan §10-1)."""
    tight = learner in A.TIGHT_METHOD
    banks, rec = GR.load_benchmark(seed, bank_dir, n_train=base, need=('a2train' if tight else 'train',))
    ents = list(banks['a2train' if tight else 'train'])
    out = {'existing_split': 'a2train' if tight else 'train', 'existing_ids': [e['target_id'] for e in ents],
           'existing_record': rec.get('a2train'), 'n_existing': len(ents), 'n_s4': 0, 'n_s5': 0}
    need = base * (int(m) - 1)
    if need > 0:
        s4sp, s5sp = ('s4a2train', 's5a2train') if tight else ('s4train', 's5train')
        s4, s4rec = BB4.load(s4sp, seed, s4_dir)
        take4 = s4[:need]
        out.update(s4_split=s4sp, s4_ids=[e['target_id'] for e in take4], s4_record=s4rec, n_s4=len(take4),
                   s4_bank_eligible=len(s4))
        extra = list(take4)
        if len(take4) < need:
            s5, s5rec = SB.load_bud(s5sp, seed, s5_dir)
            take5 = s5[:need - len(take4)]
            if len(take5) < need - len(take4):
                raise ValueError(f'sat {learner} D{m} seed {seed}: {len(take4)} + {len(take5)} < {need} training targets')
            extra += take5
            out.update(s5_split=s5sp, s5_ids=[e['target_id'] for e in take5], s5_record=s5rec, n_s5=len(take5))
        ents += extra
    C.assert_unique_ids(ents, f'sat {learner} D{m}')
    if len(ents) != base * int(m):
        raise ValueError(f'sat {learner} D{m}: {len(ents)} training targets')
    if seed in REFILL_SEEDS and out['n_s5'] and int(m) == 16:
        out['note'] = (f'seed {seed} D16 refill: s4 {out["n_s4"]} + s5 {out["n_s5"]} (the Stage 4 set lacked one target '
                       f'after a registry-collision skip; same B1 law)')
    return ents, out


def banks_sha(a):
    """sha256 of every bank file (and sidecar) the job reads."""
    out = {}
    for d, splits in ((a.bank_dir, ('eval', 'train', 'a2train')), (a.s4_bud_dir, ('s4train', 's4a2train')),
                      (a.s5_bud_dir, ('s5train', 's5a2train'))):
        for sp in splits:
            f = P.bank_file(a.seed, sp, d, 'dense')
            for g in (f, Path(str(f)[:-5] + '_s4.json'), B.side_file(f)):
                if g.exists():
                    out[str(g)] = P.file_sha256(g)
    return out


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--learner', required=True, choices=LEARNERS)
    ap.add_argument('--mult', type=float, required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--axis', default='D', choices=['D', 'U'], help='U only for --equiv-stage4 (tight Uq, plan review)')
    ap.add_argument('--stage', default='arm', choices=['arm', 'collect']); ap.add_argument('--collect-bundle')
    ap.add_argument('--equiv-stage4', action='store_true', help='Stage 4 D point through this code (_equiv_ prefix)')
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--s4-bud-dir', default=SB.S4_BUD_DIR)
    ap.add_argument('--s5-bud-dir', default=str(Path(C.BANK_ROOT) / SB.BUD_DIR))
    ap.add_argument('--selection', default=SELECTION)
    ap.add_argument('--eval-targets', type=int, default=GR.N_EVAL); ap.add_argument('--base-targets', type=int, default=12)
    ap.add_argument('--eval-T', type=int, default=A.T_EVAL); ap.add_argument('--K', type=int, default=A.K_EVAL)
    ap.add_argument('--episodes', type=int, default=A.EPISODES, help='1x value / PPO episodes')
    ap.add_argument('--value-rollouts', type=int, default=A.VALUE_KW['value_rollouts'])
    ap.add_argument('--quota', type=int, default=A.TIGHT['quota'], help='tight quota per target')
    ap.add_argument('--updates', type=int, default=None, help='1x updates (tight 300, S4 3000)')
    ap.add_argument('--collect-episodes', type=int, default=A.S4_KW['collect_episodes'])
    ap.add_argument('--train-T', type=int, default=60)
    ap.add_argument('--lr', type=float, default=None); ap.add_argument('--clip', type=float, default=None)
    ap.add_argument('--mem-need-gb', type=float, default=None, help='smoke / pilot only')
    ap.add_argument('--mem-max-wait-h', type=float, default=168.0)
    ap.add_argument('--mem-priority', type=int, default=50, help='queue priority (memory tickets)')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init(ORACLE_MODE, 'one')
    P.setup_logging()
    rel = C.guard(a.seed, a.out_prefix, 'one')
    m = a.mult if a.axis == 'U' else int(a.mult)
    if a.updates is None:
        a.updates = A.S4_KW['updates'] if a.learner == 'S4' else A.TIGHT['updates']
    if a.axis == 'U' and not (a.equiv_stage4 and (a.learner, m) == ('dagger_tight', 0.25)):
        raise ValueError('axis U exists only for the Stage 4 tight Uq equivalence run')
    if a.equiv_stage4:
        if not C.is_equiv(a.out_prefix) or not (a.axis == 'U' or m in BR4.ALLOWED.get(a.learner, {}).get('D', ())):
            raise ValueError('--equiv-stage4: a Stage 4 D point (bud_run.ALLOWED) or tight Uq under an "_equiv_" prefix')
    elif C.is_equiv(a.out_prefix):
        raise ValueError('"_equiv_" prefixes are reserved for --equiv-stage4')
    if not rel:
        if not a.equiv_stage4 and not planned(a.learner, m, a.seed):
            raise ValueError(f'({a.learner}, D{m}, seed {a.seed}) is not a planned Stage 5 point')
        if a.mem_need_gb is not None:
            raise ValueError('--mem-need-gb is a smoke / pilot option')
        C.fixed(a.out_prefix, eval_targets=(a.eval_targets, GR.N_EVAL), base_targets=(a.base_targets, 12),
                eval_T=(a.eval_T, A.T_EVAL), K=(a.K, A.K_EVAL), episodes=(a.episodes, A.EPISODES),
                value_rollouts=(a.value_rollouts, 2), quota=(a.quota, A.TIGHT['quota']), train_T=(a.train_T, 60),
                updates=(a.updates, A.S4_KW['updates'] if a.learner == 'S4' else A.TIGHT['updates']),
                collect_episodes=(a.collect_episodes, 4), lr=(a.lr, None), clip=(a.clip, None),
                mem_max_wait_h=(a.mem_max_wait_h, 168.0))
    if (a.stage == 'collect') != (a.learner == 'S4' and a.stage == 'collect') or \
            (a.learner == 'S4' and a.stage == 'arm' and not a.collect_bundle):
        raise ValueError('S4 runs as --stage collect, then --stage arm --collect-bundle; other learners use --stage arm')
    sha0 = banks_sha(a)
    ev = P.load_bank(a.seed, 'eval', a.eval_targets, a.bank_dir, build_if_missing=False)
    tr, trec = training_set(a.learner, 1 if a.axis == 'U' else m, a.seed, a.bank_dir, a.s4_bud_dir, a.s5_bud_dir, a.base_targets)
    C.assert_no_leak(ev, tr, f'sat {a.learner}')
    recipe = {'axis': a.axis, 'mult': m, 'train_targets': len(tr)}
    config = {**{k: v for k, v in vars(a).items() if k not in ('bank_dir', 's4_bud_dir', 's5_bud_dir', 'selection',
                                                                  'mem_max_wait_h', 'mem_priority')},
              'experiment': 'sat', 'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr),
              'training_set': trec, 'bank_files_sha256': {Path(k).name: v for k, v in sha0.items()}}
    # train_meta extra: the equivalence run uses Stage 4's exact convention (so the training fingerprint can be compared)
    xm = ({'experiment': 'bud', 'axis': a.axis, 'mult': float(m)} if a.equiv_stage4
          else {'experiment': 'sat', 'axis': 'D', 'mult': m, 'stage': 5})
    need = a.mem_need_gb if a.mem_need_gb is not None else C.mem_need_gb(a.learner, m)

    if a.stage == 'collect':
        config['collect_episodes_used'] = a.collect_episodes
        if C.preflight(a.out_prefix, 'mlj_s5_collect', config):
            return
        mw = C.mem_wait(need, Path(a.out_prefix).name, priority=a.mem_priority, max_wait_s=a.mem_max_wait_h * 3600)
        states, rows, cost = A.s4_collect(tr, a.seed, a.collect_episodes)
        cid = C1.content_id(states)
        data = Path(a.out_prefix + '_data.pkl.gz')
        P.atomic_pickle_gz({'states': states, 'content_id': cid, 'cfg': dataclasses.asdict(C1.model_cfg()),
                            'train_bank': P.bank_digests(tr)}, data)
        meta = {'seed': a.seed, 'experiment': 'sat', 'axis': 'D', 'mult': m, 'n_states': len(states),
                'content_id': cid, 'collect_episodes': a.collect_episodes, 'train_targets': len(tr)}
        C.write_artifacts(a.out_prefix, 'mlj_s5_collect', config,
                          {'states': rows.assign(seed=a.seed), 'timing': pd.DataFrame([C.timing_row(meta, 'collect', cost)])},
                          extra_files=[data], metadata={**meta, 'max_rss_mb': C.max_rss_mb(), 'mem_wait': mw})
        C.release(mw); _unchanged(a, sha0); return

    inputs = []; ck = None
    path = a.out_prefix + '_model.pt'
    if a.learner == 'S4':
        b = C.validate_bundle(a.collect_bundle, 'mlj_s5_collect')
        _, man = C.read_manifest(a.collect_bundle)
        mc = man['config']
        if mc['seed'] != a.seed or mc['train_bank'] != P.bank_digests(tr) or b['gen'] != 'one' or int(mc['mult']) != m:
            raise ValueError('collection bundle belongs to another seed / training set / budget point')
        config['collection_id'] = man['metadata']['content_id']; inputs.append(Path(a.collect_bundle))
    if a.learner == 'ppo':
        if a.lr is None or a.clip is None:
            sel = A5.load_selection(a.selection); a.lr, a.clip = sel['lr'], sel['clip']
            inputs.append(Path(a.selection)); config['selection_id'] = P.file_sha256(a.selection)
            if a.seed in sel['tune_seeds']:
                raise ValueError('a final seed must not be a tuning seed')
        config['lr'], config['clip'] = a.lr, a.clip
    if C.preflight(a.out_prefix, 'mlj_s5_arm', config):
        return
    if C.is_excluded(a.out_prefix):
        print('[skip] excluded by rule (exclusion bundle complete)'); return
    mw = C.mem_wait(need, Path(a.out_prefix).name, priority=a.mem_priority, max_wait_s=a.mem_max_wait_h * 3600)
    try:
        if a.learner == 'value_fiedler':
            vr, ep = value_recipe('D', m, a.value_rollouts, a.episodes)
            vkw = {**A.VALUE_KW, 'value_rollouts': vr}
            recipe.update(value_rollouts=vr, episodes=ep)
            ck = A.train_legacy('value_fiedler', a.seed, tr, path, episodes=ep, value_kw=vkw, train_T=a.train_T,
                                extra_meta=xm)
        elif a.learner == 'ppo':
            recipe.update(episodes=scaled(a.episodes, m), lr=a.lr, clip=a.clip)
            ck = A.train_ppo(a.seed, tr, path, a.lr, a.clip, recipe['episodes'], extra_meta=xm)
        elif a.learner in A.TIGHT_METHOD:
            q = scaled(a.quota, m) if a.axis == 'U' else a.quota          # Stage 4 U axis: quota and updates x m
            recipe.update(quota=q, updates=scaled(a.updates, m))
            ck = A.train_tight(a.learner, a.seed, tr, path, {'quota': q, 'updates': recipe['updates'],
                                                             'train_T': a.train_T}, xm)
        else:
            data = P.gz_pickle_load(str(a.collect_bundle)[:-len('_bundle.json')] + '_data.pkl.gz')
            if data['content_id'] != config['collection_id']:
                raise ValueError('collection content id mismatch')
            recipe.update(updates=scaled(a.updates, m), n_states=len(data['states']))
            ck = A.s4_train(data['states'], a.seed, path, P.bank_digests(tr), updates=recipe['updates'], extra_meta=xm)
            del data
    except A.Excluded as ex:
        C.write_excluded(a.out_prefix, config, ex.reason, {**ex.diagnostics, 'mem_wait': mw})
        C.release(mw); _unchanged(a, sha0); return
    meta = A.eval_meta(a.seed, a.learner, a.K, 'eval',
                       {'experiment': 'sat', 'axis': a.axis, 'mult': m, 'gen': 'one', 'train_targets': len(tr),
                        'train_fingerprint': ck['train_fingerprint'], 'model_id': P.file_sha256(path)}, a.eval_T)
    tm = P.Timer()
    tables = (A.s4_evaluate(ev, ck, a.seed, meta, a.K, a.eval_T) if a.learner == 'S4'
              else A.evaluate(ev, a.learner, a.seed, meta, a.K, a.eval_T, ck))
    cost = tm.read()
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, cost, ck))
    tables['train'] = A.train_table({**meta, **{f'recipe_{k}': v for k, v in recipe.items()}}, ck).assign(
        mem_wait_s=mw['wait_s'], mem_need_gb=need)
    C.write_artifacts(a.out_prefix, 'mlj_s5_arm', config, tables, extra_files=inputs, checkpoints=[path],
                      metadata={**meta, 'recipe': recipe, 'training': ck.get('extra', {}), 'training_set': trec,
                                'mem_wait': mw})
    C.release(mw)
    _unchanged(a, sha0)
    C.require(ORACLE_MODE, 'one')


def _unchanged(a, sha0):
    now = banks_sha(a)
    if now != sha0:
        raise RuntimeError(f'a bank file changed during the run: {sorted(set(now.items()) ^ set(sha0.items()))[:4]}')


if __name__ == '__main__':
    main()
