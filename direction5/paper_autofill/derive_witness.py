#!/usr/bin/env python
"""Witness search (Protocol B, 50 sampled targets): confirmed and unconfirmed targets per band.

Reads, for seeds 0..9: results/mlj_s1_r_mlj_s1_witness2_seed{s}_bands.csv (witness found per target and band),
..._witness.json (three SA chains per target; first_hit[band].path_length = accepted swaps from G0 to the first
graph satisfying the band) and ..._greedy_cmp.csv (tightest band satisfied within T=60 by W-greedy K=6 and by
weighted-L1 greedy K=8).
Per target and band: shortest witness path = min over the chains that hit the band; confirmed = witness path
<= 60 swaps or W-greedy satisfies the band; missed = confirmed and not satisfied by W-greedy.
Unconfirmed targets are split into those with a witness whose shortest path is longer than 60 swaps
(unconf_long) and those without a witness at that band (unconf_nowit).

Writes results/mlj_s1_r_mlj_s1_witness2_confirm.csv, one row per band. Stdlib only.

Run from direction5:  python paper_autofill/derive_witness.py
"""
import csv
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / 'results'
OUT = R / 'mlj_s1_r_mlj_s1_witness2_confirm.csv'
BANDS = ['u1.0', 'u0.8', 'u0.6', 'u0.5', 'u0.45', 'u0.4', 'u0.35', 'u0.3', 'u0.25', 'u0.2', 'u0.15', 'u0.1']
LMAX = 60


def main():
    T = {}
    for s in range(10):
        p = f'mlj_s1_r_mlj_s1_witness2_seed{s}'
        for r in csv.DictReader(open(R / f'{p}_bands.csv', newline='')):
            T.setdefault((s, int(r['target_id'])), {'wit': {}, 'path': {}})['wit'][r['band']] = int(r['witness'])
        for c in json.loads((R / f'{p}_witness.json').read_text()):
            d = T[(s, int(c['target_id']))]['path']
            for b, v in (c.get('first_hit') or {}).items():
                if v and v.get('path_length') is not None:
                    d[b] = min(d.get(b, 10 ** 9), int(v['path_length']))
        for r in csv.DictReader(open(R / f'{p}_greedy_cmp.csv', newline='')):
            d = T[(s, int(r['target_id']))]
            d['gw'] = float(r['greedyW_K6_matched_tightest_u']) if r['greedyW_K6_matched_tightest_u'] not in ('', 'nan') else None
            d['gl'] = float(r['greedy_wl1_K8_b1_tightest_u']) if r['greedy_wl1_K8_b1_tightest_u'] not in ('', 'nan') else None
    if len(T) != 50:
        raise SystemExit(f'expected 50 targets, got {len(T)}')
    rows = []
    for b in BANDS:
        u = float(b[1:])
        c = dict(band=b, n_targets=0, greedy_k6=0, wl1_k8=0, witness=0, le60=0, confirmed=0, missed=0,
                 unconfirmed=0, unconf_long=0, unconf_nowit=0)
        for d in T.values():
            gw = d.get('gw') is not None and d['gw'] <= u + 1e-9
            gl = d.get('gl') is not None and d['gl'] <= u + 1e-9
            wit = d['wit'][b] == 1
            if wit != (b in d['path']):
                raise SystemExit(f'witness flag and first-hit disagree at {b}')
            le = wit and d['path'][b] <= LMAX
            conf = le or gw
            c['n_targets'] += 1; c['greedy_k6'] += gw; c['wl1_k8'] += gl; c['witness'] += wit; c['le60'] += le
            c['confirmed'] += conf; c['missed'] += conf and not gw
            if not conf:
                c['unconfirmed'] += 1
                if wit:
                    c['unconf_long'] += 1
                else:
                    c['unconf_nowit'] += 1
        rows.append(c)
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
