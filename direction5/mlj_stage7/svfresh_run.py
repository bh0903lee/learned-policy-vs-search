"""`svfresh`: screen-then-verify on a FRESH seed with that seed's fresh tight DAgger D4 checkpoint (inference only).

Same rollout as `mlj_stage5x.svb_run` (the frozen ``mlj_stage4.screen_verify.sv_rollout`` is called unchanged: per step
the policy ranks the seeded pool of 32, the first k valid candidates in rank order are measured with the oracle and the
best is applied; T = 60; calls 1 + k T), but the scorer is the fresh-seed D4 checkpoint of `mlj_stage5x.fresh_run`
(results/mlj_s5x_r_mlj_s5x_fresh_dagger_tight_D4_seed<s>) and the targets are that seed's fresh evaluation targets
(results/g0bank_r_mlj_s5x_fresh). Oracle dense, generator one. k in {1, 2, 4}. k = 1 must reproduce the stored fresh D4
evaluation of the same checkpoint (targets.csv first-hit steps), else the job fails.

`wg` sub-command: W-greedy at K = 6 / 12 / 16 on the fresh targets through the same call as the stored fresh
wgreedy_K6 / wgreedy_K32 arms (``A.evaluate(ev, 'wgreedy', seed, …, K, T)``). K = 6 is only for the reproduction check
(``--check-against`` compares hit columns with a stored targets.csv and fails on any difference).

Artifacts go through `mlj_stage5x.common.write_artifacts` (kind mlj_s5x_arm; the pull-filter prefix contract requires
the r_mlj_s5x_ tag), so prefixes are results/mlj_s5x_r_mlj_s5x_svfresh_dagger_tight_D4_k<k>_seed<s> and
results/mlj_s5x_r_mlj_s5x_wgfresh_K<K>_seed<s>. This file's sha256 is stored in the config (it is not in the Stage 5x
producer digest).

CLI (from direction5):
  python -m mlj_stage7.svfresh_run sv --k 2 --seed 81000 --out-prefix results/mlj_s5x_r_mlj_s5x_svfresh_dagger_tight_D4_k2_seed81000
  python -m mlj_stage7.svfresh_run wg --K 12 --seed 81000 --out-prefix results/mlj_s5x_r_mlj_s5x_wgfresh_K12_seed81000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from mlj_stage4 import arms as A
from mlj_stage4 import common as C4
from mlj_stage4 import screen_verify as SV
from mlj_stage5x import common as C
from mlj_stage5x import fresh_run as FR
from mlj_stage5x import registry as REG

P = C.P
ORACLE_MODE = 'dense'
SCORER = 'results/mlj_s5x_r_mlj_s5x_fresh_dagger_tight_D4_seed{s}'
KS = (1, 2, 4)
WG_K = (6, 12, 16)
T = 60


def _common(a):
    C.init(ORACLE_MODE, 'one'); P.setup_logging()
    rel = C.guard(a.seed, a.out_prefix, 'one')
    if not rel and a.seed not in REG.FRESH_SEEDS:
        raise ValueError(f'fresh seeds are {REG.FRESH_SEEDS}')
    if a.max_targets and not C.is_pilot(a.out_prefix):
        raise ValueError('--max-targets is a pilot option')
    d = Path(a.bank_dir)
    ev = P.load_bank(a.seed, 'eval', 20, d, build_if_missing=False)[:a.max_targets or None]
    return ev, {'eval_bank': P.bank_digests(ev), 'svfresh_run_sha256': P.file_sha256(__file__)}


def _check(summ, ref_csv, what):
    ref = pd.read_csv(ref_csv).set_index('target_id')
    cols = [f'hit_{x}' for x in P.BANDS]; mine = pd.DataFrame(summ).set_index('target_id')[cols]
    if not (mine == ref.loc[mine.index, cols]).all().all():
        raise RuntimeError(f'{what} does not reproduce {Path(ref_csv).name}')
    print(f'[check] {what} reproduces {Path(ref_csv).name} on {len(mine)} targets')


def cmd_sv(a):
    ev, base = _common(a)
    if a.k not in KS:
        raise ValueError(f'k in {KS}')
    src = SCORER.format(s=a.seed); bp = Path(src + '_bundle.json')
    C.validate_bundle(bp, 'mlj_s5x_arm', links=False)
    b = json.loads(bp.read_text())
    mp = bp.parent / next(iter(b['models']))
    ck = C4.load_checkpoint_blob(mp, 'dagger', a.seed)
    policy, cfg = A.model_from(ck)
    config = {**base, 'experiment': 'svfresh', 'scorer': 'fresh_dagger_tight_D4', 'k': a.k, 'seed': a.seed,
              'source_bundle_sha256': P.file_sha256(bp), 'classification': 'candidate-oracle-augmented'}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, f'sv_fresh_dagger_tight_D4_k{a.k}', 6, 'eval',
                       {'experiment': 'svfresh', 'gen': 'one', 'k_verify': a.k, 'scorer': 'fresh_dagger_tight_D4',
                        'model_id': P.file_sha256(mp)}, T)
    tm = P.Timer(); traj, summ = [], []
    with P.ORACLE.phase('eval'):
        for e in ev:
            rows, s = SV.sv_rollout(e, policy, cfg, a.k, T, a.seed)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s})
    if a.k == 1:
        _check(summ, src + '_targets.csv', 'k = 1')
    tr = ck['train_cost']; teacher = (ck.get('extra') or {}).get('teacher_calls')
    C.write_artifacts(a.out_prefix, 'mlj_s5x_arm', config,
                      {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)),
                       'targets': pd.DataFrame(summ).assign(train_oracle_calls=tr.get('oracle_calls'), teacher_calls=teacher),
                       'traj': pd.DataFrame(traj), 'timing': pd.DataFrame([C.timing_row(meta, 'eval', tm.read())])},
                      extra_files=[bp], metadata={**meta, 'train_oracle_calls': tr.get('oracle_calls'), 'teacher_calls': teacher})


def cmd_wg(a):
    ev, base = _common(a)
    if a.K not in WG_K:
        raise ValueError(f'K in {WG_K}')
    config = {**base, 'experiment': 'wgfresh', 'arm': f'wgreedy_K{a.K}', 'K': a.K, 'seed': a.seed, 'eval_T': T}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, f'wgreedy_K{a.K}', 6, 'eval', {'experiment': 'wgfresh', 'gen': 'one'}, T)
    tables = A.evaluate(ev, 'wgreedy', a.seed, A.eval_meta(a.seed, 'wgreedy', a.K, 'eval', {'experiment': 'wgfresh'}, T), a.K, T)
    if a.check_against:
        _check(tables['targets'], a.check_against, f'W-greedy K = {a.K}')
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, {}, None))
    C.write_artifacts(a.out_prefix, 'mlj_s5x_arm', config, tables, metadata=meta)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('sv', 'wg'):
        s = sub.add_parser(name)
        s.add_argument('--seed', type=int, required=True); s.add_argument('--out-prefix', required=True)
        s.add_argument('--bank-dir', default=str(FR.bank_dir())); s.add_argument('--max-targets', type=int, default=0)
        if name == 'sv':
            s.add_argument('--k', type=int, required=True)
        else:
            s.add_argument('--K', type=int, required=True); s.add_argument('--check-against')
    a = ap.parse_args(argv)
    (cmd_sv if a.cmd == 'sv' else cmd_wg)(a)
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
