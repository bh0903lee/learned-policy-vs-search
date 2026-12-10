"""`fam` (plan §2.5): one arm of one (start construction, seed), all seven families in one job. Oracle dense-csrell.

Evaluation: the construction's s4feval bank (8 targets per family = 56 per seed; with --train-family only that
family's 8). T = 60, K = 6 (W-greedy K in {1,2,3,4,6}), pool 32, conn=reject, rng=seeded.
Arms:
  random, wgreedy                        no training; run under an explicit generator (both generators, ungated)
  value_fiedler, bc                      B1 common settings on the mixed s4ftrain set (2 per family = 14 targets)
  bc_tight, dagger_tight                 A2 recipe (quota 10,000 per target) on the mixed s4fa2train set (W(G0) > 1)
  S4                                     C1 scorer with all five channels: collection (4 episodes x 14 targets) and
                                         3000 updates in the same job (the state set is a sidecar of the bundle)
One model per (construction, seed, arm) is trained on the seven families together. ``--train-family F`` (family-alone
control: Holme-Kim, SBM; `own`; value_fiedler and dagger_tight) trains on F's 12 s4ftrain / s4fa2train targets and
evaluates F's eval targets. ``--frozen-from START`` evaluates the model of the same (seed, arm, generator) trained on
construction START without retraining (n15 / n240 <- n60; wsp <- own).
``--gen one | both | @<decision json>``: the gated learner arms read the generator from the D-GEN decision file; its
sha256 enters the fingerprint. Their prefixes carry ``_dec_``.
Exhaustion rules (recorded, pre-specified): fewer training targets than requested -> train on those found; 0 found ->
the arm is excluded for this (construction, seed); family-alone tight control with < 6 targets -> excluded;
BudgetUnderfillError -> excluded. An exclusion writes <prefix>_excluded_bundle.json and the job ends successfully.
train_meta records family list, construction and the node counts of the training graphs.

CLI (from direction5):
  python -m mlj_stage4.fam_run --start own --seed 60000 --arm dagger_tight \
      --gen @results/mlj_s4_r_mlj_s4_gendecide_g2.json --seed-registry results/mlj_s4_r_mlj_s4_seedreg_bundle.json \
      --out-prefix results/mlj_s4_r_mlj_s4_fam_own_dec_dagger_tight_seed60000
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pandas as pd

from mlj_stage2 import c1_ladder as C1
from mlj_stage4 import arms as A
from mlj_stage4 import common as C
from mlj_stage4 import fam_bank as FB
from mlj_stage4 import families as FAM
from mlj_stage4 import registry as REG
from mlj_stage4 import starts as ST

P = C.P
ORACLE_MODE = 'dense-csrell'
ARMS = ('random', 'wgreedy', 'value_fiedler', 'bc', 'bc_tight', 'dagger_tight', 'S4')
LEARNED = ARMS[2:]
ALONE_ARMS = ('value_fiedler', 'dagger_tight')
ALONE_MIN_TIGHT = 6
MIXED_A2_MAX_SLOT = 20            # own x {Holme-Kim, SBM} banks draw up to 60 slots for the family-alone control
K_LADDER = (1, 2, 3, 4, 6)


def train_split(arm):
    return 's4fa2train' if arm in A.TIGHT_METHOD else 's4ftrain'


def model_prefix(out_prefix, start, frozen_from):
    """Prefix of the training job whose model a frozen evaluation reads (same naming scheme, other construction)."""
    name = Path(out_prefix).name
    token = f'_fam_{start}_'
    if token not in name:
        raise ValueError(f'cannot derive the model prefix: {name!r} lacks {token!r}')
    return str(Path(out_prefix).with_name(name.replace(token, f'_fam_{frozen_from}_', 1)))


def family_bands(targets, meta):
    rows = []
    for fam, g in targets.groupby('family', sort=False):
        for b in P.BANDS:
            s = int((g[f'hit_{b}'] >= 0).sum())
            rows.append({**meta, 'family': fam, 'band': b, 'n_targets': len(g), 'n_sat': s,
                         'sat_rate': 100.0 * s / max(len(g), 1)})
    return pd.DataFrame(rows)


def annotate(tables, entries, start):
    info = {e['target_id']: e['target_cost'] for e in entries}
    w0 = {e['target_id']: C.w0(e) for e in entries}
    for name in ('targets', 'traj'):
        df = tables[name]
        df['family'] = df.target_id.map(lambda t: info[t]['family'])
        df['start'] = start
    t = tables['targets']
    t['n_src'] = t.target_id.map(lambda x: info[x]['n_src']); t['W0'] = t.target_id.map(w0)
    return tables


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--start', required=True, choices=ST.STARTS); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--arm', required=True, choices=ARMS); ap.add_argument('--gen', required=True)
    ap.add_argument('--out-prefix', required=True); ap.add_argument('--K', type=int, default=A.K_EVAL)
    ap.add_argument('--train-family', choices=FAM.FAMILIES); ap.add_argument('--frozen-from', choices=ST.TRAIN_STARTS)
    ap.add_argument('--model-prefix', help='override the derived prefix of the training job (frozen evaluation)')
    ap.add_argument('--bank-root', default=C.BANK_ROOT); ap.add_argument('--suffix', default='')
    ap.add_argument('--seed-registry')
    ap.add_argument('--eval-T', type=int, default=A.T_EVAL); ap.add_argument('--episodes', type=int, default=A.EPISODES)
    ap.add_argument('--quota', type=int, default=A.TIGHT['quota']); ap.add_argument('--updates', type=int, default=A.TIGHT['updates'])
    ap.add_argument('--train-T', type=int, default=60)
    ap.add_argument('--collect-episodes', type=int, default=A.S4_KW['collect_episodes'])
    ap.add_argument('--s4-updates', type=int, default=A.S4_KW['updates'])
    ap.add_argument('--audit', action='store_true', help='count executions of the frozen samplers (slow; pilot P-3)')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    gen, dec_sha = C.resolve_gen(a.gen)
    C.init(ORACLE_MODE, gen)
    P.setup_logging()
    rel = C.guard(a.seed, a.out_prefix, gen)
    C.fixed(a.out_prefix, eval_T=(a.eval_T, A.T_EVAL), episodes=(a.episodes, A.EPISODES),
            quota=(a.quota, A.TIGHT['quota']), updates=(a.updates, A.TIGHT['updates']), train_T=(a.train_T, 60),
            collect_episodes=(a.collect_episodes, 4), s4_updates=(a.s4_updates, 3000), suffix=(a.suffix, ''))
    learned = a.arm in LEARNED
    if not rel:
        if a.K not in K_LADDER or (a.K != A.K_EVAL and a.arm != 'wgreedy'):
            raise ValueError('K = 6 everywhere; the K ladder {1,2,3,4} is defined for wgreedy only')
        if a.train_family and (a.train_family not in FB.ALONE_FAMILIES or a.start != 'own' or a.arm not in ALONE_ARMS):
            raise ValueError('family-alone control: Holme-Kim / SBM, construction own, value_fiedler / dagger_tight')
        if not a.seed_registry:
            raise ValueError('--seed-registry required')
        if a.gen.startswith('@') != ('_dec_' in Path(a.out_prefix).name):
            raise ValueError('decision-file runs carry "_dec_" in the prefix, explicit-generator runs do not')
    if a.start not in ST.TRAIN_STARTS and learned and not a.frozen_from:
        raise ValueError(f'construction {a.start} has no training bank: use --frozen-from')
    if a.frozen_from and (not learned or a.frozen_from == a.start):
        raise ValueError('--frozen-from needs a learned arm and another construction')
    inputs = []
    if a.seed_registry:
        side = REG.load_registry(a.seed_registry)
        if a.seed not in side['groups']['fam'] and a.seed not in side['groups']['dev']:
            raise ValueError(f'seed {a.seed} is not a registered fam seed')
        inputs.append(Path(a.seed_registry))
    if a.gen.startswith('@'):
        inputs.append(Path(a.gen[1:]))
    ev_all, erec = FB.load(a.start, 's4feval', a.seed, a.bank_root, a.suffix)
    fams = [a.train_family] if a.train_family else list(ev_all)
    ev = FB.flat(ev_all, fams)
    tr, trec, excluded = [], None, None
    tstart = a.frozen_from or a.start
    if learned:
        tr_all, trec = FB.load(tstart, train_split(a.arm), a.seed, a.bank_root, a.suffix)
        n_per = FB.N_TRAIN_ALONE if a.train_family else FB.N_TRAIN
        tfams = fams if a.train_family else [f for f in FAM.FAMILIES if f in tr_all]
        if not a.train_family and a.arm in A.TIGHT_METHOD:            # mixed set: the plan's 20-draw limit per family
            tr_all = {f: [e for e in es if e['target_cost']['slot'] < MIXED_A2_MAX_SLOT] for f, es in tr_all.items()}
        tr = FB.flat(tr_all, tfams, n_per)
        if not tr:
            excluded = f'{train_split(a.arm)}: no eligible training target (exhaustion rule)'
        elif a.train_family and a.arm in A.TIGHT_METHOD and len(tr) < ALONE_MIN_TIGHT:
            excluded = f'family-alone tight control: {len(tr)} < {ALONE_MIN_TIGHT} eligible targets'
        C.assert_no_leak(ev, tr, f'fam {a.start} {a.arm}')
    if not ev:
        excluded = 's4feval: no eligible evaluation target'
    config = {**{k: v for k, v in vars(a).items() if k not in ('bank_root', 'audit', 'model_prefix')},
              'experiment': 'fam', 'gen_resolved': gen, 'decision_sha256': dec_sha, 'families': fams,
              'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr), 'train_start': tstart if learned else '',
              'eval_sidecar': erec['sidecar_digest'], 'train_sidecar': trec['sidecar_digest'] if trec else '',
              'eval_target_digests': [erec['target_digests'][str(e['target_id'])] for e in ev],
              'seed_registry_id': P.file_sha256(a.seed_registry) if a.seed_registry else ''}
    if C.preflight(a.out_prefix, 'mlj_s4_arm', config):
        return
    if A.is_excluded(a.out_prefix):
        print('[skip] excluded by rule (exclusion bundle complete)'); return
    if excluded:
        A.write_excluded(a.out_prefix, config, excluded, {'train_record': trec, 'eval_summary': erec['summary']})
        return
    xm = {'experiment': 'fam', 'start': tstart, 'families': fams, 'train_family': a.train_family or 'mixed',
          'n_src': [e['target_cost']['n_src'] for e in tr], 'train_split': train_split(a.arm) if learned else ''}
    ck = None; ckpt = []; extra = list(inputs); data_path = None
    try:
        with (C.GL.audit() if a.audit else _null()):
            if learned:
                path = (a.model_prefix or model_prefix(a.out_prefix, a.start, a.frozen_from)) + '_model.pt' \
                    if a.frozen_from else a.out_prefix + '_model.pt'
                if a.frozen_from and A.is_excluded(path[:-len('_model.pt')]):
                    raise A.Excluded(f'the model of construction {a.frozen_from} was excluded by rule', {})
                if a.frozen_from:
                    method = {'S4': 'c1_S4', **{k: v[1] for k, v in A.EVAL_KIND.items()}}[a.arm]
                    ck = C.load_checkpoint_blob(path, method, a.seed)
                    if ck['train_bank'] != P.bank_digests(tr) or ck['train_meta'].get('start') != a.frozen_from:
                        raise ValueError('frozen model was not trained on the expected training set / construction')
                    extra.append(Path(path))
                elif a.arm in ('value_fiedler', 'bc'):
                    ck = A.train_legacy(a.arm, a.seed, tr, path, episodes=a.episodes, train_T=a.train_T, extra_meta=xm)
                elif a.arm in A.TIGHT_METHOD:
                    ck = A.train_tight(a.arm, a.seed, tr, path, {'quota': a.quota, 'updates': a.updates,
                                                                 'train_T': a.train_T}, xm)
                else:
                    data_path = Path(a.out_prefix + '_data.pkl.gz')
                    data = P.load_or_quarantine(data_path, P.gz_pickle_load)
                    if data is None or data.get('train_bank') != P.bank_digests(tr) or data.get('gen') != gen:
                        states, rows, ccost = A.s4_collect(tr, a.seed, a.collect_episodes)
                        data = {'states': states, 'content_id': C1.content_id(states), 'train_bank': P.bank_digests(tr),
                                'gen': gen, 'collect_cost': ccost, 'cfg': dataclasses.asdict(C1.model_cfg())}
                        P.atomic_pickle_gz(data, data_path)
                    ck = A.s4_train(data['states'], a.seed, path, P.bank_digests(tr), updates=a.s4_updates,
                                    extra_meta={**xm, 'collect_episodes': a.collect_episodes,
                                                'collect_cost': data['collect_cost']})
                    extra.append(data_path); del data
                if not a.frozen_from:
                    ckpt = [path]
            meta = A.eval_meta(a.seed, a.arm, a.K, 's4feval',
                               {'experiment': 'fam', 'start': a.start, 'gen': gen, 'train_start': tstart if learned else '',
                                'train_family': a.train_family or ('mixed' if learned else ''),
                                'frozen': int(bool(a.frozen_from)),
                                'train_fingerprint': ck['train_fingerprint'] if ck else '',
                                'model_id': P.file_sha256(path) if learned else ''}, a.eval_T)
            tm = P.Timer()
            tables = (A.s4_evaluate(ev, ck, a.seed, meta, a.K, a.eval_T) if a.arm == 'S4'
                      else A.evaluate(ev, a.arm, a.seed, meta, a.K, a.eval_T, ck))
            cost = tm.read()
    except A.Excluded as ex:
        A.write_excluded(a.out_prefix, config, ex.reason, ex.diagnostics)
        return
    annotate(tables, ev, a.start)
    tables['bands_family'] = family_bands(tables['targets'], meta)
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, cost, ck))
    tables['train'] = A.train_table(meta, ck)
    C.write_artifacts(a.out_prefix, 'mlj_s4_arm', config, tables, extra_files=extra, checkpoints=ckpt,
                      metadata={**meta, 'families': fams, 'gen_stats': C.GL.stats(), 'audit': bool(a.audit),
                                'training': (ck or {}).get('extra', {}), 'train_record': trec,
                                'eval_summary': erec['summary']})
    C.require(ORACLE_MODE, gen)


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


if __name__ == '__main__':
    main()
