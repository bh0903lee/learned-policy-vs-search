#!/usr/bin/env python
import csv
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / 'results'
SRC = R / 'mlj_s2_r_mlj_s2_a5select_grid.csv'
SEL = R / 'mlj_s2_r_mlj_s2_a5select_selection.json'
OUT = R / 'mlj_s2_r_mlj_s2_a5tune_spread.csv'


def main():
    rows = list(csv.DictReader(open(SRC, newline='')))
    sel = json.loads(SEL.read_text())
    cell = {}
    for r in rows:
        cell.setdefault((float(r['lr']), float(r['clip'])), {})[int(r['seed'])] = float(r['val_12band_mean'])
    seeds = sorted(sel['tune_seeds'])
    if len(cell) != 6 or any(sorted(v) != seeds for v in cell.values()):
        raise SystemExit('expected 6 settings x 3 tuning seeds')
    gm = {k: sum(v.values()) / len(v) for k, v in cell.items()}
    for r in rows:
        if abs(float(r['val_12band_mean_grid']) - gm[(float(r['lr']), float(r['clip']))]) > 1e-6:
            raise SystemExit('grid mean mismatch')
    best = max(gm, key=lambda k: (gm[k], -k[0], -k[1]))
    if best != (sel['lr'], sel['clip']):
        raise SystemExit(f'selection mismatch {best}')
    sm = [sum(cell[k][s] for k in cell) / len(cell) for s in seeds]
    spans = [max(v.values()) - min(v.values()) for v in cell.values()]
    gspan = max(gm.values()) - min(gm.values())
    res = [('grid_min', min(gm.values())), ('grid_max', max(gm.values())), ('grid_span', gspan),
           ('seed_span', max(sm) - min(sm)), ('cell_span_min', min(spans)), ('cell_span_max', max(spans)),
           ('n_cells_gt_grid_span', sum(s > gspan for s in spans)), ('n_settings', len(cell)), ('n_seeds', len(seeds))]
    with open(OUT, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['id', 'value', 'count'])
        w.writerows((k, '', v) if isinstance(v, int) else (k, v, '') for k, v in res)
    for k, v in res:
        print(f'{k:22s} {v}')


if __name__ == '__main__':
    main()
