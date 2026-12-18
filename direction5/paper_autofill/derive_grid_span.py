import csv, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
rows = [r for r in csv.DictReader(open(os.path.join(R, 'mlj_s3_r_mlj_s3_a7_analysis_contrasts.csv')))
        if r['table'] == 'T-A7-2' and r['estimator'] == 'primary']
out = []
for kind in ('Wgreedy_minus_value', 'Wgreedy_minus_random'):
    v = {(int(float(r['N'])), int(float(r['kbar']))): float(r['estimate']) for r in rows if r['kind'] == kind}
    Ns = sorted({n for n, _ in v}); Ks = sorted({k for _, k in v})
    assert len(v) == 16
    within_N = [max(v[n, k] for k in Ks) - min(v[n, k] for k in Ks) for n in Ns]
    within_k = [max(v[n, k] for n in Ns) - min(v[n, k] for n in Ns) for k in Ks]
    out.append({'id': kind, 'deg_min': min(within_N), 'deg_max': max(within_N),
                'size_min': min(within_k), 'size_max': max(within_k)})
N, K, T = 200, 6, 60
E_ = N * K // 2
out.append({'id': 'bench', 'edges': E_, 'density': E_ / (N * (N - 1) / 2), 'edges_per_step': E_ / T})
keys = sorted({k for r in out for k in r})
w = csv.DictWriter(open(os.path.join(R, 'mlj_s7_r_mlj_s7_gridspan.csv'), 'w', newline=''), fieldnames=keys)
w.writeheader(); [w.writerow(r) for r in out]
for r in out: print(r)
