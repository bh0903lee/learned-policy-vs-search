#!/usr/bin/env python
"""Crossover K* for every stored training-budget level of the five learners (post hoc).

K* is the number of candidates per step at which W-greedy reaches the learner's twelve-band mean satisfaction, by
linear interpolation between the points of the W-greedy K ladder (K = 1, 2, 3, 4, 6, 8, 12, 16, 32).  The function,
the ladder, the seed pairing and the bootstrap index matrix are those of the stored srch analysis:
mlj_stage5.analysis.crossover / ladder / curves (imported, not copied or patched).  Censoring: K* at or below K=1 is
reported as '<= K1', above K=32 as '> K32'; the 95% interval is the percentile interval over all resamples with
censored resamples placed at their bound.

Arms (connected evaluation targets, seeds 0-19):
  1x       : mlj_stage4.analysis.ONE_CONTROL (tight DAgger, tight BC, PPO) or the stored U1 arm (value_PE, S4),
             exactly as the training-budget analysis (mlj_stage4.analysis, gain contrasts) uses them;
  D / U    : mlj_s4 bud arms (D4, D16, U4, U16) and the Stage 5 saturation arms (D8, D16, D32, D64), merged as in
             mlj_stage5.analysis.curves (seed-2 D16 refills).
Self-check: the four stored crossovers (results/mlj_s5_r_mlj_s5_srch_analysis_crossover.csv) are reproduced exactly.
Writes results/mlj_s5_r_mlj_s5_kstar_budget.csv and a provenance json next to it.  Run from direction5:
  python paper_autofill/derive_kstar_budget.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from mlj_stage5 import common as C  # noqa: E402

C.init('dense', 'one')
from mlj_stage4 import analysis as AN4  # noqa: E402
from mlj_stage5 import analysis as A  # noqa: E402

R = Path('results')
OUT = R / 'mlj_s5_r_mlj_s5_kstar_budget.csv'
S4P = 'results/mlj_s4_r_mlj_s4_bud_{L}_{lv}_seed{s}'
LEARNERS = ('dagger_tight', 'bc_tight', 'ppo', 'value_fiedler', 'S4')
ONE_FROM_U1 = ('value_fiedler', 'S4')            # the training-budget analysis uses the stored U1 arm as 1x


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    conn = A.connected('.')
    srch = A.srch_arms(A.read_reg(A.SRCH_REG, '.'), '.', conn)
    lad = A.ladder('.', conn, srch=srch)
    cur = A.curves(A.read_reg(A.SAT_REG, '.'), '.', conn)
    ks_avail = sorted((A.K_OF[k], k) for k in lad if k in A.K_OF)
    ks = [K for K, _ in ks_avail]

    arms = {}
    for L in LEARNERS:
        if L in ONE_FROM_U1:
            arms[(L, '1x')] = AN4.control(f'{L}_U1', S4P.format(L=L, lv='U1', s='{s}'), A.SEEDS, '.', conn)
        else:
            arms[(L, '1x')] = AN4.control(f'{L}_1x', AN4.ONE_CONTROL[L], A.SEEDS, '.', conn)
        for lv in ('D4', 'D16', 'U4', 'U16'):
            if any(Path(S4P.format(L=L, lv=lv, s=s) + '_targets.csv').exists() for s in A.SEEDS):
                arms[(L, lv)] = AN4.control(f'{L}_{lv}', S4P.format(L=L, lv=lv, s='{s}'), A.SEEDS, '.', conn)
    for (L, pt), a in cur.items():                   # Stage 5 saturation points and merged D16 refills win
        if L in LEARNERS and pt != '1x' and a.t:
            arms[(L, pt)] = a

    rows = []
    for (L, pt), la in sorted(arms.items()):
        if not la.t:
            continue
        ss = sorted(set(la.t).intersection(*[set(lad[k].t) for _, k in ks_avail]))
        if len(ss) < 2:
            continue
        W = np.column_stack([lad[k].series(ss) for _, k in ks_avail]); Lv = la.series(ss)
        rows.append({'learner': L, 'point': pt, 'arm': f'{L}_{pt}', 'n_seeds': len(ss), 'level': float(Lv.mean()),
                     'ladder': json.dumps(ks), **A.crossover(Lv, W, ks, ss), 'design': 'post hoc'})
    df = pd.DataFrame(rows)

    # self-check against the stored srch crossovers
    ref = pd.read_csv(R / 'mlj_s5_r_mlj_s5_srch_analysis_crossover.csv').set_index('learner')
    for name, r in ref.iterrows():
        L, pt = name.rsplit('_', 1)
        mine = df[(df.learner == L) & (df.point == pt)]
        if mine.empty or abs(float(mine.K_star.iloc[0]) - float(r.K_star)) > 1e-9 \
                or abs(float(mine.ci_lo.iloc[0]) - float(r.ci_lo)) > 1e-9:
            raise SystemExit(f'crossover {name}: not reproduced ({mine.K_star.tolist()} vs {r.K_star})')
    # self-check: levels of the budget arms equal the stored training-budget levels
    bl = pd.read_csv(R / 'mlj_s4_r_mlj_s4_bud_analysis_levels.csv').set_index('arm')['mean']
    for a, v in zip(df.arm, df.level):
        if a in bl.index and abs(float(bl[a]) - v) > 1e-9 and not a.endswith('D16'):
            raise SystemExit(f'level {a}: {v} != stored {bl[a]}')

    df.to_csv(OUT, index=False)
    inputs = sorted({str(p) for p in R.glob('mlj_s4_r_mlj_s4_bud_*_seed*_targets.csv')} |
                    {str(R / 'mlj_s5_r_mlj_s5_srch_analysis_crossover.csv'), A.SRCH_REG, A.SAT_REG})
    prov = {'script': 'paper_autofill/derive_kstar_budget.py', 'script_sha256': sha(__file__),
            'analysis_py_sha256': sha('mlj_stage5/analysis.py'), 'output_sha256': sha(OUT),
            'registries': {p: sha(p) for p in (A.SRCH_REG, A.SAT_REG)}, 'n_input_target_files': len(inputs),
            'design': 'post hoc', 'self_checks': ['stored srch crossovers reproduced', 'budget levels reproduced']}
    OUT.with_suffix('.provenance.json').write_text(json.dumps(prov, indent=1))
    pd.set_option('display.width', 200)
    print(df[['arm', 'n_seeds', 'level', 'K_star', 'censor', 'ci_lo_label', 'ci_hi_label']].to_string(index=False))


if __name__ == '__main__':
    main()
