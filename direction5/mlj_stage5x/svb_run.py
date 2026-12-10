"""`svb` (plan §13.3, §13.6-6): screen-then-verify with budget-scaled tight DAgger scorers (U4, D4). Oracle dense.

The frozen ``mlj_stage4.screen_verify.sv_rollout`` is called unchanged: per step the policy ranks the seeded pool,
the first k valid candidates in rank order are evaluated with the oracle and the best is applied (calls 1 + k T).
k in {1, 2, 4}. k = 1 must reproduce the stored evaluation of the same checkpoint (Stage 4 bud targets.csv, first-hit
steps; else the job fails). Classified as candidate-oracle-augmented. Call pairs with W-greedy (1 + (K + 1) T):
k = 2 <-> K = 1, k = 4 <-> K = 3 (analysis), and the truncated curves on the srch call grid; accountings: inference
calls, and inference + amortized teacher calls.

CLI (from direction5):
  python -m mlj_stage5x.svb_run --scorer dagger_tight_D4 --k 2 --seed 0 --out-prefix results/mlj_s5x_r_mlj_s5x_svb_dagger_tight_D4_k2_seed0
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

P = C.P
ORACLE_MODE = 'dense'
S4 = 'results/mlj_s4_r_mlj_s4'
SCORERS = {'dagger_tight_U4': S4 + '_bud_dagger_tight_U4_seed{s}', 'dagger_tight_D4': S4 + '_bud_dagger_tight_D4_seed{s}'}
KS = (1, 2, 4)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scorer', required=True, choices=sorted(SCORERS)); ap.add_argument('--k', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR)); ap.add_argument('--max-targets', type=int, default=0)
    a = ap.parse_args(argv)
    C.init(ORACLE_MODE, 'one'); P.setup_logging()
    C.check_prefix(a.out_prefix, 'one')
    if a.k not in KS:
        raise ValueError(f'k in {KS}')
    if a.max_targets and not C.is_pilot(a.out_prefix):
        raise ValueError('--max-targets is a pilot option')
    src = SCORERS[a.scorer].format(s=a.seed); bp = Path(src + '_bundle.json')
    C4.validate_bundle(bp, 'mlj_s4_arm', links=False)
    b = json.loads(bp.read_text())
    ck = C4.load_checkpoint_blob(bp.parent / next(iter(b['models'])), 'dagger', a.seed)
    policy, cfg = A.model_from(ck)
    ev = P.load_bank(a.seed, 'eval', 20, a.bank_dir, build_if_missing=False)[:a.max_targets or None]
    config = {'experiment': 'svb', 'scorer': a.scorer, 'k': a.k, 'seed': a.seed, 'eval_bank': P.bank_digests(ev),
              'source_bundle_sha256': P.file_sha256(bp), 'classification': 'candidate-oracle-augmented'}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, f'sv_{a.scorer}_k{a.k}', 6, 'eval', {'experiment': 'svb', 'gen': 'one', 'k_verify': a.k,
                                                                    'scorer': a.scorer, 'model_id': P.file_sha256(bp.parent / next(iter(b['models'])))}, 60)
    tm = P.Timer(); traj, summ = [], []
    with P.ORACLE.phase('eval'):
        for e in ev:
            rows, s = SV.sv_rollout(e, policy, cfg, a.k, 60, a.seed)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s})
    if a.k == 1:
        ref = pd.read_csv(src + '_targets.csv').set_index('target_id')
        cols = [f'hit_{x}' for x in P.BANDS]; mine = pd.DataFrame(summ).set_index('target_id')[cols]
        if not (mine == ref.loc[mine.index, cols]).all().all():
            raise RuntimeError('k = 1 does not reproduce the stored evaluation of the scorer')
    tr = ck['train_cost']; teacher = (ck.get('extra') or {}).get('teacher_calls')
    C.write_artifacts(a.out_prefix, 'mlj_s5x_arm', config,
                      {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)),
                       'targets': pd.DataFrame(summ).assign(train_oracle_calls=tr.get('oracle_calls'), teacher_calls=teacher),
                       'traj': pd.DataFrame(traj), 'timing': pd.DataFrame([C.timing_row(meta, 'eval', tm.read())])},
                      extra_files=[bp], metadata={**meta, 'train_oracle_calls': tr.get('oracle_calls'), 'teacher_calls': teacher})
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
