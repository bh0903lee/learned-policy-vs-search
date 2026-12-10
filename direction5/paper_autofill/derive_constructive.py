#!/usr/bin/env python
"""Constructive control (Protocol B, connected start graphs): per-band satisfaction of every arm and L.

Reads the per-target files results/mlj_s1_r_mlj_s1_constr2_seed{s}_L{L}_{arm}_targets.csv (s = 0..19,
L in {20, 40, 60}, arm in random, greedy, value_fiedler, bc); a target satisfies band b when hit_<b> >= 0.
Per seed: share of that seed's targets (%); reported: mean over the 20 seeds (the per-band columns of the
analysis table journal_MLJ/stage1_connected_tables/constr2_arms.csv, checked here to 1e-3).

Writes results/mlj_s1_r_mlj_s1_constr2_bandlevels.csv, columns L, arm, band, mean, n (seeds). Stdlib only.

Run from direction5:  python paper_autofill/derive_constructive.py
"""
import csv
from pathlib import Path

D5 = Path(__file__).resolve().parent.parent
R = D5 / 'results'
CHK = D5 / 'journal_MLJ' / 'stage1_connected_tables' / 'constr2_arms.csv'
OUT = R / 'mlj_s1_r_mlj_s1_constr2_bandlevels.csv'
BANDS = ['u1.0', 'u0.8', 'u0.6', 'u0.5', 'u0.45', 'u0.4', 'u0.35', 'u0.3', 'u0.25', 'u0.2', 'u0.15', 'u0.1']
ARMS = ['random', 'greedy', 'value_fiedler', 'bc']


def main():
    chk = {(r['L'], r['arm']): r for r in csv.DictReader(open(CHK, newline=''))}
    out = []
    for L in (20, 40, 60):
        for a in ARMS:
            per = {b: [] for b in BANDS}
            for s in range(20):
                t = list(csv.DictReader(open(R / f'mlj_s1_r_mlj_s1_constr2_seed{s}_L{L}_{a}_targets.csv', newline='')))
                if not t:
                    raise SystemExit(f'empty seed {s} L{L} {a}')
                for b in BANDS:
                    per[b].append(100 * sum(int(r['hit_' + b]) >= 0 for r in t) / len(t))
            for b in BANDS:
                m = sum(per[b]) / len(per[b])
                if abs(m - float(chk[(str(L), a)][b])) > 1e-3:
                    raise SystemExit(f'mismatch L{L} {a} {b}: {m} vs {chk[(str(L), a)][b]}')
                out.append((L, a, b, m, len(per[b])))
    with open(OUT, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['L', 'arm', 'band', 'mean', 'n']); w.writerows(out)
    for r in out:
        if r[0] == 60 and r[2] == 'u1.0':
            print(r)


if __name__ == '__main__':
    main()
