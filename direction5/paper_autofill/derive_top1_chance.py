"""Chance level of top-1 agreement on the B4 state bank (post hoc reference line for the ranking figure).

top-1 (mlj_stage2.b4_collisions.ranking_summary) counts a choice as correct when W[c] == W.min(); several candidates
can share the smallest W. A uniformly random choice among the state's candidates is therefore correct with probability
(#candidates with W == min W) / n_candidates. Same state set as the ranking metric: Stage 1 state bank, connected-G0
evaluation targets (mlj_stage5.diag.load_states), states with >= 2 candidates, split 'test' (target_id % 4 != 0),
per-seed mean over states, then the seed-level effect() of mlj_stage2.analysis (as for rank:B4_*_top1).

Out: results/mlj_s2_r_mlj_s2_b4_top1_chance.csv (+ _provenance.json). Run from direction5:
  python -m paper_autofill.derive_top1_chance
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage2 import common as C
C.init_dense()
from mlj_stage2 import analysis as AN2
from mlj_stage2 import b4_collisions as B4
from mlj_stage5 import diag as D

OUT = Path('results/mlj_s2_r_mlj_s2_b4_top1_chance.csv')


def main():
    rows, prov = [], {}
    for s in range(20):
        bundle = Path(f'results/mlj_s1_r_mlj_s1_state_seed{s}_bundle.json')
        states, info = D.load_states(s, bundle, D.P.BANK_DIR)
        prov[s] = {'state_id': info['state_id'], 'states_after': info['states_after']}
        ch, ties, n = [], 0, 0
        for st in states:
            W = np.array([float(np.abs(c['residual']).max()) for c in st['candidates']])
            if len(W) < 2 or B4.is_val(st['target_id']):
                continue
            k = int((W == W.min()).sum()); ch.append(k / len(W)); ties += k > 1; n += 1
        rows.append({'id': f'seed{s}', 'seed': s, 'n_states': n, 'chance_top1': float(np.mean(ch)), 'tied_min_frac': ties / n})
    d = pd.DataFrame(rows)
    e = AN2.effect(d.chance_top1.to_numpy() * 100, 1)
    summ = {'id': 'B4_random_top1', 'n_seeds': len(d), 'n_states_total': int(d.n_states.sum()),
            'tied_min_frac': float(d.tied_min_frac.mean()), **e}
    out = pd.concat([d, pd.DataFrame([summ])], ignore_index=True)
    out.to_csv(OUT, index=False)
    me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUT.with_name(OUT.stem + '_provenance.json').write_text(json.dumps({'script_sha256': me, 'states': prov}, indent=1))
    print(out.tail(1).T)


if __name__ == '__main__':
    main()
