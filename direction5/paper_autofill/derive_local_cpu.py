import os
import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
S5X = 'mlj_s5x_r_mlj_s5x_'
T = 60
rows = []
for k in (2, 4):
    per = {}
    for arm, pat in (('local', f'svlocal_k{k}_seed{{s}}'), ('signed', f'svheur_signed_k{k}_seed{{s}}')):
        v = []
        for s in range(20):
            d = pd.read_csv(os.path.join(R, S5X + pat.format(s=s) + '_timing.csv'))
            d = d[d.phase == 'eval']
            n_targets = d.oracle_calls.sum() / (1 + k * T)
            assert abs(n_targets - round(n_targets)) < 1e-9, (arm, k, s)
            v.append(d.cpu_s.sum() / n_targets)
        per[arm] = pd.Series(v)
    rows.append({'id': f'k{k}', 'cpu_local': per['local'].mean(), 'cpu_signed': per['signed'].mean(),
                 'cpu_diff': (per['local'] - per['signed']).mean(), 'n_seeds': 20})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(R, 'mlj_s7_r_mlj_s7_rev2_localcpu.csv'), index=False)
print(out)
