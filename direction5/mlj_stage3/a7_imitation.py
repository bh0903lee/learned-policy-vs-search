"""A7 tight imitation learners per cell x seed: BC-tight then DAgger-tight in ONE job (plan §4.4, review S1/M3).

Training: ``mlj.stage1.imitation.train_imitation`` is called UNMODIFIED inside the cell context with the Stage 1 A2
recipe: TrainConfig(method, train_T 60, stop_band 0.1, quota 10,000 teacher calls per target, teacher_budget =
quota x #targets (120k for 12), updates 300, batch 32, expert wl1 K8, seed = protocol seed,
eligibility_w0_gt = 1.0). Training targets: the SAME cell's a7a2train bank (Stage 1 a2bank rule: W(G0) > 1, first 12,
<= 80 draws, no connectivity filter; exhaustion -> train on the eligible found, recorded; 0 -> both arms excluded).
Per arm one bundle (kind mlj_s3_a7_tight, checkpoint + episodes/updates tables + evaluation tables); a restart skips a
complete arm and reuses a matching checkpoint. Evaluation: Protocol B learned kind on the cell's a7eval targets at
T = 60; with --tscale (N = 800, seeds 50000-50009) the T_N rollout and its exact T = 60 prefix (as a7_cells).
Diagnostics per arm (T-A7-1): episodes, mean stop depth, teacher u0.1 reach rate, deep-label fraction, labels,
a7a2train eligible / drawn.

CLI: python -m mlj_stage3.a7_imitation --cell N800_k6 --seed 50000 --seed-registry R \
        --out-prefix results/mlj_s3_r_mlj_s3_a7tight_N800_k6_seed50000 [--tscale]
"""
from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from mlj import run_unified as R
from mlj.stage1 import imitation as IM
from mlj_stage2 import cells as CELLS2
from mlj_stage3 import a7_cells as A7
from mlj_stage3 import common as C
from mlj_stage3 import regimes as RG

P = C.P
ORACLE_MODE = 'dense-csrell'
METHODS = ('bc', 'dagger')
RECIPE = {'train_T': 60, 'quota': 10000, 'updates': 300, 'batch_size': 32, 'expert_k': 8, 'stop_band': 0.1,
          'score': 'wl1', 'deep_depth': 30, 'eligibility_w0_gt': RG.A2_W0_GT}


def train_config(method, seed, n_targets, recipe):
    r = dict(recipe)
    return IM.TrainConfig(method=method, train_T=r['train_T'], quota=r['quota'], teacher_budget=r['quota'] * n_targets,
                          updates=r['updates'], batch_size=r['batch_size'], expert_k=r['expert_k'],
                          stop_band=r['stop_band'], seed=seed, score=r['score'], deep_depth=r['deep_depth'],
                          eligibility_w0_gt=r['eligibility_w0_gt'])


def diagnostics(stats, trec):
    ep = pd.DataFrame(stats['episodes'])
    return {'episodes': len(ep), 'mean_stop_depth': float(ep.stop_depth.mean()) if len(ep) else float('nan'),
            'teacher_tight_hit_rate': stats['teacher_candidate_tight_hit_rate'],
            'deep_label_fraction': stats['deep_label_fraction'], 'labels': stats['labels'],
            'teacher_calls': stats['teacher_calls'], 'transitions': stats['transitions'],
            'a7a2train_eligible': len(trec['eligible_ids']), 'a7a2train_drawn': trec['n_drawn'],
            'a7a2train_disconnected_used': trec.get('n_disconnected_used'), 'a7a2train_exhausted': trec['exhausted']}


def train_arm(method, seed, entries, trec, cell, recipe, ckpt_path):
    N, k = RG.cell_of(cell)
    tc = train_config(method, seed, len(entries), recipe)
    cfg = R.model_cfg(method, tc.train_T)
    meta = {**dataclasses.asdict(tc), 'T': tc.train_T, 'conn': 'reject', 'rng': 'seeded', 'cell': cell, 'N': N,
            'kbar': k, 'train_split': 'a7a2train'}
    bank = P.bank_digests(entries)
    if Path(ckpt_path).exists():
        try:
            ck = C.load_checkpoint_blob(ckpt_path, method, seed)
            if ck['train_fingerprint'] == C.train_fingerprint(meta, dataclasses.asdict(cfg), bank):
                return ck
        except (ValueError, KeyError):
            pass
    tm = P.Timer(); ph0 = dict(P.ORACLE.by_phase)
    with RG.cell_context(N, k):
        model, _data, stats, _ = IM.train_imitation(entries, tc)
    cost = {**tm.read(), 'oracle_calls': sum(v - ph0.get(p, 0) for p, v in P.ORACLE.by_phase.items()),
            'oracle_by_phase': {p: v - ph0.get(p, 0) for p, v in P.ORACLE.by_phase.items() if v - ph0.get(p, 0)}}
    C.save_checkpoint(ckpt_path, state_dict=model.state_dict(), method=method, cfg=dataclasses.asdict(cfg),
                      train_meta=meta, train_bank=bank, train_cost=cost, extra=diagnostics(stats, trec),
                      collection_stats={x: v for x, v in stats.items()},
                      train_bank_build_cost=R.warm_build_cost(entries), training_distribution=IM.A2_DISTRIBUTION_NOTE)
    return C.load_checkpoint_blob(ckpt_path, method, seed)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cell', required=True, choices=sorted(RG.CELLS))
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    ap.add_argument('--eval-T', type=int, default=60); ap.add_argument('--eval-targets', type=int, default=20)
    ap.add_argument('--train-targets', type=int, default=12)
    ap.add_argument('--tscale', action='store_true'); ap.add_argument('--tn-override', type=int, default=0)
    for name in ('train-T', 'quota', 'updates'):
        ap.add_argument('--' + name, type=int, default=RECIPE[name.replace('-', '_')])
    ap.add_argument('--bank-root', default=C.BANK_ROOT); ap.add_argument('--seed-registry')
    ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    C.init_oracle(ORACLE_MODE)
    P.setup_logging()
    a = build_parser().parse_args(argv)
    C.guard_smoke(a.seed, max(a.eval_targets, a.train_targets), max(a.eval_T, a.train_T, a.tn_override), a.smoke,
                  a.out_prefix)
    recipe = {**RECIPE, 'train_T': a.train_T, 'quota': a.quota, 'updates': a.updates}
    if recipe != RECIPE and not (a.smoke or (a.seed in C.DEV_SEEDS and '_pilot' in a.out_prefix)):
        raise ValueError('the A2 recipe is fixed outside smokes / pilot runs')
    if a.cell not in RG.TIGHT_CELLS and not a.smoke:
        raise ValueError('tight learners run in the N in {200, 800} cells')
    N, k = RG.cell_of(a.cell)
    tn = A7.check_tscale(a, N, k)
    inputs = A7.common_inputs(a)
    ev, erec = RG.load_bank(a.cell, 'a7eval', a.seed, a.bank_root); ev = ev[:a.eval_targets]
    tr, trec = RG.load_bank(a.cell, 'a7a2train', a.seed, a.bank_root); tr = tr[:a.train_targets]
    if not tr or not ev:
        print(f'{a.cell} seed {a.seed}: a7a2train eligible {len(tr)}, a7eval eligible {len(ev)} -> tight arms excluded '
              f'for this (cell, seed) (exhaustion rule)'); return
    for method in a.methods:
        prefix = f'{a.out_prefix}_{method}_tight'
        config = {'cell': a.cell, 'N': N, 'kbar': k, 'seed': a.seed, 'method': method, 'recipe': recipe,
                  'eval_T': a.eval_T, 'T_N': tn, 'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr),
                  'eligibility': {'eval': erec, 'a7a2train': trec},
                  'seed_registry_id': P.file_sha256(a.seed_registry) if a.seed_registry else ''}
        if C.preflight(prefix, 'mlj_s3_a7_tight', config):
            print(f'{prefix}: complete, skipped'); continue
        ckp = prefix + '_model.pt'
        ck = train_arm(method, a.seed, tr, trec, a.cell, recipe, ckp)
        net, cfg = A7.model_from(ck)
        meta = {**CELLS2.eval_meta(a.seed, method, a.eval_T, 6, 'W', 'a7eval'), 'label': f'{method}-tight',
                'arm': f'{method}_tight', 'cell': a.cell, 'N': N, 'kbar': k, 'train_T': recipe['train_T'],
                'train_fingerprint': ck['train_fingerprint'], 'model_id': P.file_sha256(ckp)}
        tm = P.Timer()
        with RG.cell_context(N, k):
            if tn:
                full = CELLS2.evaluate(ev, 'learned', tn, 6, 'W', a.seed, {**meta, 'eval_T': tn, 'tscale': 1},
                                       policy=net, pcfg=cfg)
                pre = A7.split_prefix(full, a.eval_T, {**meta, 'tscale': 1, 'prefix_of_T': tn})
                tables = {'bands': pre['bands'], 'targets': pre['targets'], 'traj': full['traj'],
                          'bands_tn': full['bands'], 'targets_tn': full['targets']}
            else:
                tables = CELLS2.evaluate(ev, 'learned', a.eval_T, 6, 'W', a.seed, meta, policy=net, pcfg=cfg)
        cs = ck['collection_stats']
        tables['episodes'] = pd.DataFrame(cs['episodes']).assign(seed=a.seed, cell=a.cell, method=method)
        tables['updates'] = pd.DataFrame({'update': np.arange(1, len(cs['losses']) + 1), 'loss': cs['losses']})
        tables['timing'] = pd.DataFrame([C.timing_row(meta, 'eval', tm.read()),
                                         C.timing_row(meta, 'train_original', ck['train_cost']),
                                         C.timing_row(meta, 'warm_train', ck['train_bank_build_cost'])])
        C.write_artifacts(prefix, 'mlj_s3_a7_tight', config, tables, extra_files=inputs, checkpoints=[ckp],
                          metadata={**meta, 'diagnostics': ck['extra'], 'T_N': tn,
                                    'training_distribution': IM.A2_DISTRIBUTION_NOTE})


if __name__ == '__main__':
    main()
