"""A6 selection on VALIDATION only (plan §3.3) — sealed in the a6select bundle before any test job can run.

Inputs: for every tuning seed (40000-40004) the 6 configurations x 2 evaluation modes of ``gfn run --role tune``
(kind mlj_s3_gfn_eval, role 'tune', split a6val) and the Protocol B random baseline on the same a6val targets
(kind mlj_s3_a6_base). ANY other bundle (test role, other split, other seed) is refused.
Statistic per combination c = (config, mode): S_c = mean over the tuning seeds of [12-band mean of c's expected
satisfaction (p_<band>) - 12-band mean of random] on the identical eligible targets. The MAXIMUM is selected (the rule
most favourable to the learner; random is common, so this is the highest GFlowNet satisfaction).
Ties (|S_c - S_max| < 1e-9): fewer training oracle calls -> STOP allowed -> configuration name (alphabetical).
Outputs: grid (S_c, per-seed values, seed bootstrap and t 95% CIs, training calls / CPU), grid_bands (band-wise
means), ``_selection.json`` (winner, rule string, statistic table). The selected item is called the "selected
configuration" (never "best").

CLI: python -m mlj_stage3.a6_select --tune-bundle=... (60) --baseline-bundle=... (5) --tune-seeds 40000 ... \
        --out-prefix results/mlj_s3_r_mlj_s3_a6select
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage3 import common as C
from mlj_stage3 import registry as REG

P = C.P
ORACLE_MODE = 'dense'
TIE_EPS = 1e-9
RULE = ('argmax over (config, mode) of S_c = mean_seeds[12-band mean expected satisfaction - random 12-band mean] '
        'on a6val; ties |dS| < 1e-9 -> fewer training oracle calls -> STOP allowed -> config name')
MODE_ORDER = {'allow': 0, 'block': 1}


def _read(bp):
    pre = str(bp)[:-len('_bundle.json')]
    return pd.read_csv(pre + '_targets.csv'), pd.read_csv(pre + '_bands.csv'), C.read_manifest(bp)[1]


def _train_cost(bp, man):
    """Training calls / CPU of the linked training bundle."""
    for name in man.get('inputs', {}):
        if name.endswith('_train_bundle.json'):
            tb = Path(bp).parent / name
            t = pd.read_csv(str(tb)[:-len('_bundle.json')] + '_timing.csv')
            return float(t.oracle_calls.sum()), float(t.cpu_s.sum())
    raise ValueError(f'{Path(bp).name}: no linked training bundle')


def collect(tune_bundles, base_bundles, tune_seeds):
    """Validated per-(config, mode, seed) and random 12-band means on identical eligible ids."""
    rnd = {}
    for bp in base_bundles:
        C.validate_bundle(bp, 'mlj_s3_a6_base')
        tg, bd, man = _read(bp)
        s = int(man['config']['seed'])
        if s not in tune_seeds or str(bd.eval_split.iloc[0]) != 'a6val' or str(bd.method.iloc[0]) != 'random':
            raise ValueError(f'{Path(bp).name}: not a validation random baseline of a tuning seed')
        rnd[s] = tg.set_index('target_id')
    vals, bands, cost = {}, {}, {}
    for bp in tune_bundles:
        C.validate_bundle(bp, 'mlj_s3_gfn_eval')
        tg, bd, man = _read(bp)
        cfg = man['config']
        if cfg.get('role') != 'tune' or str(bd.eval_split.iloc[0]) != 'a6val' or int(cfg['seed']) not in tune_seeds:
            raise ValueError(f'{Path(bp).name}: only validation (tune-role, a6val, tuning-seed) bundles are accepted')
        s, key = int(cfg['seed']), (cfg['config'], cfg['mode'])
        if (key, s) in vals:
            raise ValueError(f'duplicate tuning bundle for {key} seed {s}')
        if s not in rnd:
            raise ValueError(f'no random baseline for tuning seed {s}')
        ids = sorted(tg.target_id.astype(int))
        r = rnd[s]
        if sorted(r.index.astype(int)) != ids:
            raise ValueError(f'seed {s}: random and {key} were evaluated on different targets')
        t = tg.set_index('target_id').loc[ids]
        if [str(x) for x in t.entry_digest] != [str(x) for x in r.loc[ids].entry_digest]:
            raise ValueError(f'seed {s}: target identity mismatch')
        g = np.array([100 * t[f'p_{b}'].astype(float).mean() for b in P.BANDS])
        rr = np.array([100 * (r.loc[ids][f'hit_{b}'].astype(float) >= 0).mean() for b in P.BANDS])
        vals[(key, s)] = float(g.mean() - rr.mean()); bands[(key, s)] = (g, rr)
        calls, cpu = _train_cost(bp, man)
        cost.setdefault(key, [0.0, 0.0]); cost[key][0] += calls; cost[key][1] += cpu
    return vals, bands, cost


CONFIG_NAMES = ('base', 'temper', 'explore', 'replay', 'subtb', 'combo')     # == exp_d5_37.CONFIGS (checked in main)
MODES = ('allow', 'block')


def select(vals, cost, tune_seeds, required=None):
    """required: the exact set of (config, mode) combinations that must be present (12 outside smokes; review m1)."""
    keys = sorted({k for k, _ in vals})
    if required is not None and set(keys) != set(required):
        raise ValueError(f'selection needs exactly the combinations {sorted(required)}; got {keys}')
    for k in keys:
        if {s for kk, s in vals if kk == k} != set(tune_seeds):
            raise ValueError(f'{k}: a validation value for every tuning seed is required')
    S = {k: float(np.mean([vals[(k, s)] for s in tune_seeds])) for k in keys}
    smax = max(S.values())
    tied = [k for k in keys if abs(S[k] - smax) < TIE_EPS]
    winner = sorted(tied, key=lambda k: (cost[k][0], MODE_ORDER[k[1]], k[0]))[0]
    return S, winner, tied


def ci(v):
    from mlj_stage2 import analysis as AN          # frozen Stage 2 statistics helper (seed bootstrap 10^4, t)
    if len(v) < 2:
        return {}
    e = AN.effect(v, 1)
    return {k: e[k] for k in ('boot95_low', 'boot95_high', 't95_low', 't95_high', 'sd_seed', 'n_pos', 'n_neg')}


def load_selection(path):
    """Validated a6select bundle -> selection dict (test / double jobs depend on it)."""
    C.validate_bundle(path, 'mlj_s3_a6_select')
    return json.loads(Path(str(path)[:-len('_bundle.json')] + '_selection.json').read_text())


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tune-bundle', action='append', default=[])
    ap.add_argument('--baseline-bundle', action='append', default=[])
    ap.add_argument('--tune-seeds', type=int, nargs='+', default=list(REG.A6_TUNE_SEEDS))
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    C.init_oracle(ORACLE_MODE)
    a = build_parser().parse_args(argv)
    C.check_prefix(a.out_prefix, a.smoke)
    if not a.smoke and sorted(a.tune_seeds) != sorted(REG.A6_TUNE_SEEDS):
        raise ValueError('selection uses exactly the registered tuning seeds')
    config = {'tune_bundles': sorted(Path(x).name for x in a.tune_bundle),
              'baseline_bundles': sorted(Path(x).name for x in a.baseline_bundle), 'tune_seeds': a.tune_seeds,
              'rule': RULE, 'tie_eps': TIE_EPS}
    if C.preflight(a.out_prefix, 'mlj_s3_a6_select', config):
        return
    vals, bands, cost = collect(a.tune_bundle, a.baseline_bundle, set(a.tune_seeds))
    required = None
    if not a.smoke:
        from mlj_stage3 import gfn
        if set(gfn.m5().CONFIGS) != set(CONFIG_NAMES):
            raise ValueError('exp_d5_37.CONFIGS differ from the six registered configurations')
        required = {(c, m) for c in CONFIG_NAMES for m in MODES}
    S, winner, tied = select(vals, cost, a.tune_seeds, required)
    grid, gb = [], []
    for k in sorted(S):
        per = [vals[(k, s)] for s in a.tune_seeds]
        grid.append({'config': k[0], 'mode': k[1], 'S_c': S[k], 'selected': int(k == winner), 'tied_with_max': int(k in tied),
                     'train_oracle_calls': cost[k][0], 'train_cpu_s': cost[k][1],
                     **{f'seed{s}': v for s, v in zip(a.tune_seeds, per)}, **ci(np.array(per))})
        for i, b in enumerate(P.BANDS):
            g = [bands[(k, s)][0][i] for s in a.tune_seeds]; r = [bands[(k, s)][1][i] for s in a.tune_seeds]
            gb.append({'config': k[0], 'mode': k[1], 'band': b, 'gfn_mean': float(np.mean(g)),
                       'random_mean': float(np.mean(r)), 'diff_mean': float(np.mean(g) - np.mean(r))})
    side = Path(a.out_prefix + '_selection.json')
    P.atomic_write_text(side, json.dumps({'winner': {'config': winner[0], 'mode': winner[1]}, 'S': {f'{k[0]}|{k[1]}': v for k, v in S.items()},
                                          'tied': [list(t) for t in tied], 'rule': RULE,
                                          'tune_seeds': a.tune_seeds, 'label': 'selected configuration'}, indent=1))
    C.write_artifacts(a.out_prefix, 'mlj_s3_a6_select', config,
                      {'grid': pd.DataFrame(grid), 'grid_bands': pd.DataFrame(gb)},
                      extra_files=[side, *[Path(x) for x in a.tune_bundle], *[Path(x) for x in a.baseline_bundle]],
                      metadata={'winner': list(winner)})
    print(f'selected configuration: {winner}')


if __name__ == '__main__':
    main()
