"""Stage 3 effect estimation for A6 and A7 (plan §2-4/§2-6, §3.5, §4.9). OUTSIDE the producer digest: every analysis
bundle records ``analysis_module_sha256``; an analysis fix never invalidates production bundles.

Reporting (author decision 2026-11-11, no verdict labels): per seed the 12-band EQUAL-WEIGHT mean satisfaction (first
hit) on the eligible targets; estimate = mean over seeds; seed-level paired percentile bootstrap 95% CI (10^4
resamples) and paired-t 95% CI; seed sign counts; Bonferroni-adjusted CIs (level 1 - 0.05/m) as extra columns for the
families defined in plan §2-6 (column 'family', 'group_m'); any other comparison is labelled
'none (descriptive)'. Statistics: mlj_stage2.analysis.effect (frozen Stage 2 implementation, same seeds).
Satisfaction of sampled arms (GFlowNet, random best-of-6) per target: 'expected' = mean over the n_s = 6 trajectories
(p_<band>), 'best_of' = any of them (bo_<band>); deterministic arms: hit_<band> >= 0.
HEADROOM estimator (A7, fixed): only (target, band) pairs whose G0 does NOT satisfy the band (hit_<band> != 0 of the
cell's random arm = the G0 status, arm-independent); per seed the band rates are averaged over the bands that have at
least one such pair (number of bands recorded; seeds without any pair drop out of that comparison, recorded).
Cross-cell trends (A7 T-A7-3) pair cells by protocol seed (seeds present in every cell of the estimator): per seed an
OLS slope over <k> (per N row) or over log N (per <k> column), or k10 - k4 / N800 - N200 differences.
Unpaired descriptive comparisons (T-A7-0 Protocol A vs B, T-A7-4 bridge to Stage 1): independent seed bootstrap
(10^4) of the difference of means and a Welch t CI.

PARTIAL MODE (registry written with ``queue registry-a7 --defer ...``): deferred categories are absent; each family's m
is recomputed as the number of comparisons actually present (columns m_planned, m_basis; table 'partial' lists every
deferred bundle and the optional extras that were present).

Families (m):
  A6-F1 (m = 2): GFN_sel - random, W-greedy K6 - GFN_sel. Every other A6 row: none (descriptive).
  A7 T-A7-2: each 16-cell comparison kind (W-greedy - random, value - random, W-greedy - value, BC - random,
      wl1K8 - random) is a family with m = 16; each 8-cell kind (BC-tight - random, DAgger-tight - random,
      W-greedy - DAgger-tight, W-greedy - BC-tight, DAgger-tight - value) m = 8; headroom versions are separate families
      of the same structure; window-set value - random: descriptive.
  A7 T-A7-3: (W-greedy - random, value - random) x (<k> slope per N row, log N slope per <k> column, k10 - k4 per N
      row) = 6 families, m = 4 each; DAgger-tight - random: <k> slope per N row (m = 2), N800 - N200 per <k> (m = 4).
  A7 T scale (N = 800): per comparison kind a 4-cell family (m = 4) at T_N and for the change T_N - T60.
  A7 E1 (N = 2000, only if opened; plan §2-6 note): each of the 4 E1 kinds (W-greedy - random, value - random,
      W-greedy - value, BC - random) is a family over the 4 E1 cells (m = 4; headroom separately); E1 trends at
      N = 2000: per estimator (<k> slope, k10 - k4) a family over the 4 kinds (m = 4). E1 never enters the 16-cell
      families or the N <= 800 trend families.

CLI (from direction5):
  python -m mlj_stage3.analysis a6 --registry results/mlj_s3_r_mlj_s3_a6_registry.json --out-prefix results/mlj_s3_r_mlj_s3_a6_analysis
  python -m mlj_stage3.analysis a7 --registry results/mlj_s3_r_mlj_s3_a7_registry.json --out-prefix results/mlj_s3_r_mlj_s3_a7_analysis
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from mlj_stage2 import analysis as AN2
from mlj_stage3 import common as C

P = C.P
BANDS = list(P.BANDS)
WINDOW_SET = ('u0.5', 'u0.4', 'u0.35')
N_BOOT = 10000
BOOT_SEED = 20261112
NONE = 'none (descriptive)'
# Stage 1 connected-G0 filter: the 20 eval targets (seed:target) with a disconnected stored G0 (stage1_results_connected_1111.md §1)
STAGE1_EXCLUDED = {(0, 0), (1, 3), (1, 19), (2, 1), (2, 7), (6, 15), (8, 3), (10, 9), (11, 7), (11, 14), (12, 8), (14, 1),
                   (14, 17), (15, 14), (16, 16), (18, 5), (18, 16), (18, 17), (19, 4), (19, 15)}


def _seed_for(cid):
    return BOOT_SEED + sum(map(ord, cid))


def effect(v, m=1, cid=''):
    e = AN2.effect(np.asarray(v, float), m, n_boot=N_BOOT, rng_seed=_seed_for(cid))
    e['correction'] = f'Bonferroni m={m}' if m > 1 else ''
    return e


def unpaired(a, b, cid=''):
    """Descriptive B - A for independent seed groups: seed bootstrap and Welch t 95% CIs."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    rng = np.random.default_rng(_seed_for(cid))
    d = b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1) - a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / ((va ** 2) / (len(a) - 1) + (vb ** 2) / (len(b) - 1)) if se > 0 else 1
    h = float(stats.t.ppf(0.975, df)) * se if se > 0 else 0.0
    est = float(b.mean() - a.mean())
    return {'estimate': est, 'boot95_low': float(np.quantile(d, .025)), 'boot95_high': float(np.quantile(d, .975)),
            'welch95_low': est - h, 'welch95_high': est + h, 'n_a': len(a), 'n_b': len(b), 'mean_a': float(a.mean()),
            'mean_b': float(b.mean()), 'family': NONE}


def check_stage1_population(eligible):
    """The A6 test population must be exactly the Stage 1 connected filter (380 targets, 20 excluded)."""
    excl = {(int(s), t) for s in eligible for t in range(20) if t not in set(eligible[s])}
    if excl != STAGE1_EXCLUDED:
        raise ValueError(f'eligible ids differ from the Stage 1 connected filter: {sorted(excl ^ STAGE1_EXCLUDED)[:5]}')
    return sum(len(v) for v in eligible.values())


# ───────────────────────────── arm loading ─────────────────────────────
def load_arm(bp, seed, eligible, rate='hit', table='targets', kinds=None, columns=None, ctx=None):
    """Validated bundle -> (success matrix targets x 12 on the eligible ids in sorted order, G0-satisfied mask or None,
    identity {tid: entry_digest})."""
    bp = Path(bp)
    b = C.validate_any(bp)
    if kinds and b['kind'] not in kinds:
        raise ValueError(f'{bp.name}: kind {b["kind"]} not in {sorted(kinds)}')
    pre = str(bp)[:-len('_bundle.json')]
    tg = pd.read_csv(f'{pre}_{table}.csv'); bd = pd.read_csv(f'{pre}_bands.csv')
    for col, val in (columns or {}).items():
        if col not in bd or set(bd[col].astype(str)) != {str(val)}:
            raise ValueError(f'{bp.name}: {col} != {val}')
    if set(tg.seed.astype(int)) != {int(seed)}:
        raise ValueError(f'{bp.name}: seed mismatch')
    for col, val in (ctx or {}).items():
        if str(bd[col].iloc[0]) != str(val):
            raise ValueError(f'{bp.name}: evaluation context {col}={bd[col].iloc[0]} != {val}')
    ids = [C.int_strict(x, 'target_id') for x in tg.target_id]
    if len(set(ids)) != len(ids) or not set(eligible) <= set(ids):
        raise ValueError(f'{bp.name}: eligible targets missing or duplicated')
    t = tg.set_index('target_id').loc[sorted(eligible)]
    if rate == 'hit':
        M = np.stack([(t[f'hit_{b}'].astype(float) >= 0).to_numpy(float) for b in BANDS], 1)
    elif rate == 'expected':
        M = np.stack([t[f'p_{b}'].astype(float).to_numpy() for b in BANDS], 1)
    elif rate == 'best_of':
        M = np.stack([t[f'bo_{b}'].astype(float).to_numpy() for b in BANDS], 1)
    else:
        raise ValueError(rate)
    g0 = np.stack([(t[f'hit_{b}'].astype(float) == 0).to_numpy() for b in BANDS], 1) if f'hit_{BANDS[0]}' in t else None
    return M, g0, {int(i): str(r.entry_digest) for i, r in t.iterrows()}


def rates(M):
    return 100.0 * M.mean(0)


def headroom_seed(Ma, Mb, g0):
    """Per-seed headroom contrast pieces: band rates of a and b over pairs with G0 not satisfied."""
    keep = ~g0
    ok = keep.any(0)
    if not ok.any():
        return None, None, 0
    ra = np.array([100 * Ma[keep[:, j], j].mean() if ok[j] else np.nan for j in range(len(BANDS))])
    rb = np.array([100 * Mb[keep[:, j], j].mean() if ok[j] else np.nan for j in range(len(BANDS))])
    return ra, rb, int(ok.sum())


# ───────────────────────────── A6 ─────────────────────────────
A6_ARMS = {
    'gfn_sel': ('expected', {'mlj_s3_gfn_eval'}), 'gfn_sel_bo6': ('best_of', {'mlj_s3_gfn_eval'}),
    'gfn_other': ('expected', {'mlj_s3_gfn_eval'}), 'explore_allow': ('expected', {'mlj_s3_gfn_eval'}),
    'explore_block': ('expected', {'mlj_s3_gfn_eval'}), 'gfn_2x': ('expected', {'mlj_s3_gfn_eval'}),
    'random_bo6': ('best_of', {'mlj_s3_gfn_eval'}),
    'random': ('hit', {'mlj_s1_b1', 'mlj_uni'}), 'wgreedy_k6': ('hit', {'mlj_s1_matched', 'mlj_s1_b1'}),
    'wl1_k8': ('hit', {'mlj_s1_b1'}), 'value_fiedler': ('hit', {'mlj_s1_b1'}),
    'bc_tight': ('hit', {'mlj_s1_a2_eval'}), 'dagger_tight': ('hit', {'mlj_s1_a2_eval'}),
    'dmgg': ('hit', {'mlj_s3_dmgg'}), 'mh_calls': ('hit', {'mlj_s3_sampler'}), 'mh_edits': ('hit', {'mlj_s3_sampler'}),
    'sa_calls': ('hit', {'mlj_s3_sampler'}), 'sa_edits': ('hit', {'mlj_s3_sampler'}),
}
A6_COLUMNS = {'random': {'method': 'random'}, 'wgreedy_k6': {'method': 'greedy', 'score': 'W', 'K': 6},
              'wl1_k8': {'method': 'greedy', 'score': 'wl1', 'K': 8}, 'value_fiedler': {'method': 'value_fiedler'},
              'bc_tight': {'label': 'bc-tight'}, 'dagger_tight': {'label': 'dagger-tight'},
              'random_bo6': {'method': 'random_bo6'}, 'dmgg': {'method': 'dmgg'},
              **{f'{s}_{b}': {'method': f'{s}_{b}'} for s in ('mh', 'sa') for b in ('calls', 'edits')}}
A6_CONTRASTS = (
    ('A6_GFNsel_minus_random', {'gfn_sel': 1, 'random': -1}, 'A6-F1', 2),
    ('A6_Wgreedy_minus_GFNsel', {'wgreedy_k6': 1, 'gfn_sel': -1}, 'A6-F1', 2),
    ('A6_wl1K8_minus_GFNsel', {'wl1_k8': 1, 'gfn_sel': -1}, NONE, 1),
    ('A6_GFNsel_minus_value', {'gfn_sel': 1, 'value_fiedler': -1}, NONE, 1),
    ('A6_GFNsel_minus_BCtight', {'gfn_sel': 1, 'bc_tight': -1}, NONE, 1),
    ('A6_GFNsel_minus_DAggertight', {'gfn_sel': 1, 'dagger_tight': -1}, NONE, 1),
    ('A6_GFNother_minus_random', {'gfn_other': 1, 'random': -1}, NONE, 1),
    ('A6_exploreAllow_minus_random', {'explore_allow': 1, 'random': -1}, NONE, 1),
    ('A6_exploreBlock_minus_random', {'explore_block': 1, 'random': -1}, NONE, 1),
    ('A6_GFN2x_minus_random', {'gfn_2x': 1, 'random': -1}, NONE, 1),
    ('A6_GFN2x_minus_GFNsel', {'gfn_2x': 1, 'gfn_sel': -1}, NONE, 1),
    ('A6_bo6_GFNsel_minus_randomBo6', {'gfn_sel_bo6': 1, 'random_bo6': -1}, NONE, 1),
    ('A6_bo6_Wgreedy_minus_GFNselBo6', {'wgreedy_k6': 1, 'gfn_sel_bo6': -1}, NONE, 1),
    ('A6_bo6_Wgreedy_minus_randomBo6', {'wgreedy_k6': 1, 'random_bo6': -1}, NONE, 1),
    ('A6b_DMGG_minus_random', {'dmgg': 1, 'random': -1}, NONE, 1),
    ('A6b_Wgreedy_minus_DMGG', {'wgreedy_k6': 1, 'dmgg': -1}, NONE, 1),
    *[(f'A6b_{s}_{b}_minus_random', {f'{s}_{b}': 1, 'random': -1}, NONE, 1) for s in ('mh', 'sa') for b in ('calls', 'edits')],
    *[(f'A6b_Wgreedy_minus_{s}_{b}', {'wgreedy_k6': 1, f'{s}_{b}': -1}, NONE, 1) for s in ('mh', 'sa') for b in ('calls', 'edits')],
)
GFN_SAMPLES = 6
A6_EVAL_T = 60


def arm_calls(bp, eligible, rate):
    """Mean oracle calls per eligible target actually used by the arm (review m3): deterministic arms oracle_total;
    sampled arms one trajectory (expected) or the sum of the n_s trajectories (best_of), from the 'samples' table."""
    pre = str(bp)[:-len('_bundle.json')]
    if rate == 'hit':
        t = pd.read_csv(pre + '_targets.csv').set_index('target_id').loc[sorted(eligible)]
        return float(t.oracle_total.mean())
    smp = pd.read_csv(pre + '_samples.csv')
    smp = smp[smp.target_id.isin(set(eligible))]
    per = smp.groupby('target_id').oracle_total
    return float(per.mean().mean() if rate == 'expected' else per.sum().mean())


def contrast(mats, w, bands=None):
    cols = [BANDS.index(b) for b in (bands or BANDS)]
    return sum(c * mats[a][:, cols].mean(1) for a, c in w.items())


def load_a6(reg_path):
    reg = json.loads(Path(reg_path).read_text())
    seeds = reg['expected_seeds']
    elig = {int(k): v for k, v in reg['eligible_targets'].items()}
    if set(elig) != set(seeds):
        raise ValueError('eligible_targets must cover every seed')
    if not reg.get('smoke'):
        check_stage1_population(elig)
    if set(reg['arms']) != set(A6_ARMS):
        raise ValueError(f'A6 registry arms must be exactly {sorted(A6_ARMS)}')
    mats, idents, bundles, calls = {}, {}, [], {}
    for arm, (rate, kinds) in A6_ARMS.items():
        rows = []
        for s in seeds:
            bp = Path(reg_path).parent / reg['arms'][arm][str(s)]
            sampler = arm.startswith(('mh_', 'sa_'))
            ctx = {'conn': 'reject', 'rng': 'seeded', **({} if sampler else {'eval_T': A6_EVAL_T})}   # review m10
            cols = dict(A6_COLUMNS.get(arm, {}))
            if rate != 'hit' and not reg.get('smoke'):
                cols['n_samples'] = GFN_SAMPLES
            M, _, ident = load_arm(bp, s, elig[s], rate, kinds=kinds, columns=cols, ctx=ctx)
            if s in idents and idents[s] != ident:
                raise ValueError(f'paired target identity mismatch: seed {s}, arm {arm}')
            idents[s] = ident; rows.append(rates(M)); bundles.append(bp)
            calls.setdefault(arm, []).append(arm_calls(bp, elig[s], rate))
        mats[arm] = np.vstack(rows)
    reg['calls_per_target'] = {a: float(np.mean(v)) for a, v in calls.items()}
    return reg, mats, list(dict.fromkeys(bundles))


def analyze_a6(mats, calls=None):
    rows = []
    for cid, w, fam, m in A6_CONTRASTS:
        rows.append({'experiment': 'A6', 'id': cid, 'unit': 'pp', 'weights': json.dumps(w), 'family': fam,
                     'calls_per_target': json.dumps({a: round((calls or {}).get(a, float('nan')), 1) for a in w}),
                     **effect(contrast(mats, w), m, cid)})
    curves = []
    for cid, w in (('GFNsel_minus_random', {'gfn_sel': 1, 'random': -1}),
                   ('Wgreedy_minus_GFNsel', {'wgreedy_k6': 1, 'gfn_sel': -1}),
                   ('GFNsel_minus_value', {'gfn_sel': 1, 'value_fiedler': -1})):
        for b in BANDS:
            curves.append({'experiment': 'A6', 'curve': cid, 'band': b, 'family': NONE,
                           **effect(contrast(mats, w, [b]), 1, cid + b)})
    levels = [{'arm': a, 'band': b, 'mean_sat_pp': float(M[:, i].mean())} for a, M in mats.items()
              for i, b in enumerate(BANDS)] + [{'arm': a, 'band': 'mean12', 'mean_sat_pp': float(M.mean())}
                                               for a, M in mats.items()]
    return pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame(levels)


def a6_side_tables(reg_path, reg):
    """Selection data, GFlowNet training diagnostics, sampler / DMGG adapter statistics and costs."""
    base = Path(reg_path).parent
    out = {}
    sel = base / reg['selection']
    C.validate_bundle(sel, 'mlj_s3_a6_select')
    out['selection'] = pd.read_csv(str(sel)[:-len('_bundle.json')] + '_grid.csv')
    diag, samp, adapt, cost = [], [], [], []
    for arm in ('gfn_sel', 'gfn_2x', 'explore_allow'):
        for s, rel in reg['arms'][arm].items():
            _, man = C.read_manifest(base / rel)
            for name in man['inputs']:
                if name.endswith('_train_bundle.json'):
                    _, tm = C.read_manifest(base / name)
                    diag.append({'arm': arm, 'seed': int(s), **tm['metadata'].get('diagnostics', {})})
    for arm in ('mh_calls', 'mh_edits', 'sa_calls', 'sa_edits'):
        for s, rel in reg['arms'][arm].items():
            t = pd.read_csv(str(base / rel)[:-len('_bundle.json')] + '_targets.csv')
            samp.append({'arm': arm, 'seed': int(s), 'accepted_mean': float(t.accepted.mean()),
                         'calls_mean': float(t.calls.mean()), 'uphill_acc_rate': float(t.uphill_accepted.sum() / max(t.uphill.sum(), 1)),
                         **{f'hit_swaps_median_{b}': float(t.loc[t[f'hit_{b}'] >= 0, f'hit_{b}'].median())
                            for b in ('u0.6', 'u0.4', 'u0.3', 'u0.2')},
                         **{f'hit_calls_median_{b}': float(t.loc[t[f'hit_oracle_{b}'] >= 0, f'hit_oracle_{b}'].median())
                            for b in ('u0.6', 'u0.4', 'u0.3', 'u0.2')}})
    for s, rel in reg['arms']['dmgg'].items():
        t = pd.read_csv(str(base / rel)[:-len('_bundle.json')] + '_adapter.csv')
        adapt.append({'seed': int(s), 'steps': len(t), 'redraw_steps': int((t.redraws > 0).sum()),
                      'redraws': int(t.redraws.sum()), 'noops': int(t.noop.sum())})
    for arm in reg['arms']:
        for s, rel in reg['arms'][arm].items():
            p = str(base / rel)[:-len('_bundle.json')] + '_timing.csv'
            if Path(p).exists():
                for r in pd.read_csv(p).to_dict('records'):
                    cost.append({'arm': arm, 'seed': int(s), **{k: r.get(k) for k in ('phase', 'wall_s', 'cpu_s', 'oracle_calls')}})
    out.update(train_diag=pd.DataFrame(diag), samplers=pd.DataFrame(samp), dmgg_adapter=pd.DataFrame(adapt),
               costs=pd.DataFrame(cost))
    return out


# ───────────────────────────── A7 ─────────────────────────────
A7_KINDS = {'random': {'mlj_s3_a7_arm'}, 'wgreedy': {'mlj_s3_a7_arm'}, 'wl1': {'mlj_s3_a7_arm'},
            'value_fiedler': {'mlj_s3_a7_arm'}, 'bc': {'mlj_s3_a7_arm'}, 'bc_tight': {'mlj_s3_a7_tight'},
            'dagger_tight': {'mlj_s3_a7_tight'}}
KINDS16 = (('Wgreedy_minus_random', {'wgreedy': 1, 'random': -1}), ('value_minus_random', {'value_fiedler': 1, 'random': -1}),
           ('Wgreedy_minus_value', {'wgreedy': 1, 'value_fiedler': -1}), ('BC_minus_random', {'bc': 1, 'random': -1}),
           ('wl1K8_minus_random', {'wl1': 1, 'random': -1}))
KINDS8 = (('BCtight_minus_random', {'bc_tight': 1, 'random': -1}),
          ('DAggertight_minus_random', {'dagger_tight': 1, 'random': -1}),
          ('Wgreedy_minus_DAggertight', {'wgreedy': 1, 'dagger_tight': -1}),
          ('Wgreedy_minus_BCtight', {'wgreedy': 1, 'bc_tight': -1}),
          ('DAggertight_minus_value', {'dagger_tight': 1, 'value_fiedler': -1}))
KINDS_E1 = KINDS16[:4]               # E1 arms: random, W-greedy K6, value_fiedler, BC (no wl1)
E1_TREND_KINDS = KINDS_E1
TSCALE_KINDS = (('Wgreedy_minus_random', {'wgreedy': 1, 'random': -1}), ('value_minus_random', {'value_fiedler': 1, 'random': -1}),
                ('BC_minus_random', {'bc': 1, 'random': -1}), ('BCtight_minus_random', {'bc_tight': 1, 'random': -1}),
                ('DAggertight_minus_random', {'dagger_tight': 1, 'random': -1}),
                ('Wgreedy_minus_DAggertight', {'wgreedy': 1, 'dagger_tight': -1}))


def cell_nk(cell):
    n, k = cell[1:].split('_k')
    return int(n), int(k)


def load_a7(reg_path):
    """{cell: {'seeds', 'arms': {arm: {seed: (M, g0)}}, 'tn': {arm: {seed: M}}}} on the eligible ids."""
    reg = json.loads(Path(reg_path).read_text()); base = Path(reg_path).parent
    data, bundles = {}, []
    for cell, spec in reg['cells'].items():
        elig = {int(s): v for s, v in spec['eligible'].items()}
        d = {'arms': {}, 'tn': {}, 'idents': {}}
        for arm, mp in spec['arms'].items():
            d['arms'][arm] = {}
            for s, rel in mp.items():
                s = int(s)
                if not elig.get(s):
                    continue
                bp = base / rel
                M, g0, ident = load_arm(bp, s, elig[s], 'hit', kinds=A7_KINDS[arm],
                                        ctx={'eval_T': spec.get('eval_T', 60), 'conn': 'reject', 'rng': 'seeded'})
                if s in d['idents'] and d['idents'][s] != ident:
                    raise ValueError(f'{cell} seed {s}: paired identity mismatch ({arm})')
                d['idents'][s] = ident; d['arms'][arm][s] = (M, g0); bundles.append(bp)
                if Path(str(bp)[:-len('_bundle.json')] + '_targets_tn.csv').exists():
                    Mt, _, _ = load_arm(bp, s, elig[s], 'hit', table='targets_tn', kinds=A7_KINDS[arm])
                    d['tn'].setdefault(arm, {})[s] = Mt
        data[cell] = d
    return reg, data, list(dict.fromkeys(bundles))


def cell_seed_values(d, w, headroom=False, tn=False, bands=None):
    """{seed: value} of a weighted contrast for the seeds where every arm exists."""
    src = d['tn'] if tn else {a: {s: v[0] for s, v in d['arms'][a].items()} for a in d['arms']}
    if any(a not in src for a in w):
        return {}, {}
    seeds = sorted(set.intersection(*(set(src[a]) for a in w)))
    out, nb = {}, {}
    cols = [BANDS.index(b) for b in (bands or BANDS)]
    for s in seeds:
        if headroom:
            g0 = d['arms']['random'][s][1] if 'random' in d['arms'] and s in d['arms']['random'] else None
            if g0 is None:
                continue
            keep = ~g0; ok = keep.any(0)
            bands_ok = [j for j in cols if ok[j]]
            if not bands_ok:
                continue
            val = sum(c * np.mean([100 * src[a][s][keep[:, j], j].mean() for j in bands_ok]) for a, c in w.items())
            out[s] = float(val); nb[s] = len(bands_ok)
        else:
            out[s] = float(sum(c * rates(src[a][s])[cols].mean() for a, c in w.items()))
    return out, nb


# ───────────────────────────── family m: planned vs present (partial mode) ─────────────────────────────
M_BASIS = {'mode': 'planned'}
PARTIAL_NOTE = ('PARTIAL MODE: deferred categories were not run; every Bonferroni family uses m = the number of '
                'comparisons of that family actually present in this table (column m_basis = "present"; the plan\'s '
                'nominal m is kept in column m_planned). Same estimators, CIs and sign counts as the full analysis.')      # 'planned' (plan §2-6 nominal m) | 'present' (partial mode: m = #comparisons computed)


def pend(v, m, cid):
    """Deferred effect: the Bonferroni m is fixed in finalize() once every comparison of the family is known."""
    return {'_vals': list(v), '_m': int(m), '_cid': cid}


def finalize(rows):
    """Compute effects. Planned mode: the plan's nominal m. Partial mode (registry 'partial'): m = number of comparisons
    of that family actually present in this table (families with a single comparison get m = 1). Descriptive rows
    (family 'none (descriptive)') always m = 1. Columns m_planned / m_basis record both."""
    present = {}
    for r in rows:
        if '_vals' in r:
            present[r['family']] = present.get(r['family'], 0) + 1
    out = []
    for r in rows:
        if '_vals' not in r:
            out.append(r); continue
        r = dict(r); v, m, cid = r.pop('_vals'), r.pop('_m'), r.pop('_cid')
        if r['family'] == NONE:
            m_use = 1
        elif M_BASIS['mode'] == 'present':
            m_use = present[r['family']]
        else:
            m_use = m
        out.append({**r, 'm_planned': m, 'm_basis': M_BASIS['mode'], **effect(v, m_use, cid)})
    return out


def within_cell(data, cells16, cells8, cells_e1=()):
    rows = []
    for est in ('primary', 'headroom'):
        for kinds, cells, m in ((KINDS16, cells16, 16), (KINDS8, cells8, 8)):
            for kid, w in kinds:
                for cell in cells:
                    vals, nb = cell_seed_values(data[cell], w, headroom=(est == 'headroom'))
                    if len(vals) < 2:
                        rows.append({'table': 'T-A7-2', 'estimator': est, 'kind': kid, 'cell': cell, 'n_seeds': len(vals),
                                     'family': f'{est}:{kid}', 'note': 'fewer than 2 seeds'}); continue
                    N, k = cell_nk(cell)
                    rows.append({'table': 'T-A7-2', 'estimator': est, 'kind': kid, 'cell': cell, 'N': N, 'kbar': k,
                                 'family': f'{est}:{kid}', 'weights': json.dumps(w),
                                 'headroom_bands_mean': float(np.mean(list(nb.values()))) if nb else np.nan,
                                 **pend(list(vals.values()), m, f'{est}{kid}{cell}')})
    for est in ('primary', 'headroom'):                    # E1 (N = 2000): family per kind, m = #E1 cells (= 4)
        for kid, w in KINDS_E1:
            for cell in cells_e1:
                vals, nb = cell_seed_values(data[cell], w, headroom=(est == 'headroom'))
                if len(vals) < 2:
                    continue
                N, k = cell_nk(cell)
                rows.append({'table': 'T-A7-2-E1', 'estimator': est, 'kind': kid, 'cell': cell, 'N': N, 'kbar': k,
                             'family': f'E1:{est}:{kid}', 'weights': json.dumps(w),
                             'headroom_bands_mean': float(np.mean(list(nb.values()))) if nb else np.nan,
                             **pend(list(vals.values()), len(cells_e1), f'E1{est}{kid}{cell}')})
    for cell in cells16:                                   # window set: descriptive
        vals, _ = cell_seed_values(data[cell], {'value_fiedler': 1, 'random': -1}, bands=list(WINDOW_SET))
        if len(vals) >= 2:
            rows.append({'table': 'T-A7-2', 'estimator': 'window_set', 'kind': 'value_minus_random', 'cell': cell,
                         'family': NONE, **pend(list(vals.values()), 1, 'win' + cell)})
    return pd.DataFrame(finalize(rows))


def _slope(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())


def trends(data, cells):
    rows = []
    core = [c for c in cells if cell_nk(c)[0] < 2000]
    Ns = sorted({cell_nk(c)[0] for c in core}); Ks = sorted({cell_nk(c)[1] for c in core})
    by = {cell_nk(c): c for c in cells}

    def per_seed(kid, w, group):
        vals = [cell_seed_values(data[by[g]], w)[0] for g in group]
        seeds = sorted(set.intersection(*(set(v) for v in vals))) if vals else []
        return seeds, vals

    for kid, w in (('Wgreedy_minus_random', {'wgreedy': 1, 'random': -1}), ('value_minus_random', {'value_fiedler': 1, 'random': -1})):
        for N in Ns:
            grp = [(N, k) for k in Ks if (N, k) in by]
            seeds, vals = per_seed(kid, w, grp)
            if len(seeds) >= 2 and len(grp) >= 2:
                sl = [_slope([g[1] for g in grp], [v[s] for v in vals]) for s in seeds]
                rows.append({'table': 'T-A7-3', 'kind': kid, 'estimator': 'kbar_slope_per_N', 'N': N,
                             'family': f'{kid}:kbar_slope', 'unit': 'pp per unit <k>', **pend(sl, 4, f'{kid}ks{N}')})
            if (N, 4) in by and (N, 10) in by:
                seeds, vals = per_seed(kid, w, [(N, 4), (N, 10)])
                if len(seeds) >= 2:
                    rows.append({'table': 'T-A7-3', 'kind': kid, 'estimator': 'k10_minus_k4_per_N', 'N': N,
                                 'family': f'{kid}:k10_minus_k4', 'unit': 'pp',
                                 **pend([vals[1][s] - vals[0][s] for s in seeds], 4, f'{kid}kd{N}')})
        for k in Ks:
            grp = [(N, k) for N in Ns if (N, k) in by]
            seeds, vals = per_seed(kid, w, grp)
            if len(seeds) >= 2 and len(grp) >= 2:
                sl = [_slope([math.log(g[0]) for g in grp], [v[s] for v in vals]) for s in seeds]
                rows.append({'table': 'T-A7-3', 'kind': kid, 'estimator': 'logN_slope_per_kbar', 'kbar': k,
                             'family': f'{kid}:logN_slope', 'unit': 'pp per unit log N', **pend(sl, 4, f'{kid}ns{k}')})
    e1 = [c for c in cells if cell_nk(c)[0] == 2000]
    if e1:                                                 # E1 row: per estimator a family over the 4 kinds (m = 4)
        grp = sorted(cell_nk(c) for c in e1)
        for kid, w in E1_TREND_KINDS:
            seeds, vals = per_seed(kid, w, grp)
            if len(seeds) >= 2 and len(grp) >= 2:
                sl = [_slope([g[1] for g in grp], [v[s] for v in vals]) for s in seeds]
                rows.append({'table': 'T-A7-3-E1', 'kind': kid, 'estimator': 'kbar_slope_N2000', 'N': 2000,
                             'family': 'E1_trend:kbar_slope', 'unit': 'pp per unit <k>',
                             **pend(sl, len(E1_TREND_KINDS), f'E1{kid}ks')})
            if (2000, 4) in by and (2000, 10) in by:
                seeds, vals = per_seed(kid, w, [(2000, 4), (2000, 10)])
                if len(seeds) >= 2:
                    rows.append({'table': 'T-A7-3-E1', 'kind': kid, 'estimator': 'k10_minus_k4_N2000', 'N': 2000,
                                 'family': 'E1_trend:k10_minus_k4', 'unit': 'pp',
                                 **pend([vals[1][s] - vals[0][s] for s in seeds], len(E1_TREND_KINDS), f'E1{kid}kd')})
    w = {'dagger_tight': 1, 'random': -1}; kid = 'DAggertight_minus_random'
    for N in (200, 800):
        grp = [(N, k) for k in Ks if (N, k) in by]
        seeds, vals = per_seed(kid, w, grp)
        if len(seeds) >= 2 and len(grp) >= 2:
            sl = [_slope([g[1] for g in grp], [v[s] for v in vals]) for s in seeds]
            rows.append({'table': 'T-A7-3', 'kind': kid, 'estimator': 'kbar_slope_per_N', 'N': N,
                         'family': f'{kid}:kbar_slope', 'unit': 'pp per unit <k>', **pend(sl, 2, f'{kid}ks{N}')})
    for k in Ks:
        if (200, k) in by and (800, k) in by:
            seeds, vals = per_seed(kid, w, [(200, k), (800, k)])
            if len(seeds) >= 2:
                rows.append({'table': 'T-A7-3', 'kind': kid, 'estimator': 'N800_minus_N200', 'kbar': k,
                             'family': f'{kid}:N800_minus_N200', 'unit': 'pp',
                             **pend([vals[1][s] - vals[0][s] for s in seeds], 4, f'{kid}nd{k}')})
    return pd.DataFrame(finalize(rows))


def tscale(data, cells):
    rows = []
    for kid, w in TSCALE_KINDS:
        for cell in cells:
            d = data[cell]
            v60, _ = cell_seed_values(d, w)
            vtn, _ = cell_seed_values(d, w, tn=True)
            seeds = sorted(set(v60) & set(vtn))
            if len(seeds) < 2:
                continue
            N, k = cell_nk(cell)
            rows.append({'table': 'T-A7-5', 'kind': kid, 'cell': cell, 'kbar': k, 'horizon': 'T60 (prefix)',
                         'family': NONE, **pend([v60[s] for s in seeds], 1, f'ts60{kid}{cell}')})
            rows.append({'table': 'T-A7-5', 'kind': kid, 'cell': cell, 'kbar': k, 'horizon': 'T_N',
                         'family': f'tscale:{kid}', **pend([vtn[s] for s in seeds], 4, f'tsN{kid}{cell}')})
            rows.append({'table': 'T-A7-5', 'kind': kid, 'cell': cell, 'kbar': k, 'horizon': 'T_N minus T60',
                         'family': f'tscale_change:{kid}', **pend([vtn[s] - v60[s] for s in seeds], 4, f'tsD{kid}{cell}')})
    return pd.DataFrame(finalize(rows))


def a7_levels(data):
    rows = []
    for cell, d in data.items():
        for arm, mp in d['arms'].items():
            if not mp:
                continue
            R = np.vstack([rates(v[0]) for v in mp.values()])
            rows += [{'cell': cell, 'arm': arm, 'band': b, 'mean_sat_pp': float(R[:, i].mean()), 'n_seeds': len(R)}
                     for i, b in enumerate(BANDS)]
            rows.append({'cell': cell, 'arm': arm, 'band': 'mean12', 'mean_sat_pp': float(R.mean()), 'n_seeds': len(R)})
            g0 = np.vstack([v[1] for v in mp.values()]) if arm == 'random' else None
            if g0 is not None:
                rows += [{'cell': cell, 'arm': 'G0_already_satisfied', 'band': b, 'mean_sat_pp': float(100 * g0[:, i].mean()),
                          'n_seeds': len(R)} for i, b in enumerate(BANDS)]
    return pd.DataFrame(rows)


def per_seed_12(bp, seed, eligible, kinds=None):
    M, _, _ = load_arm(bp, seed, eligible, 'hit', kinds=kinds)
    return float(rates(M).mean())


def bridge(reg_path, reg, data):
    """T-A7-4: A7 (200, 6) vs Stage 1 B1 / A2 (unpaired, descriptive)."""
    br = reg.get('stage1_bridge')
    if not br or 'N200_k6' not in data:
        return pd.DataFrame()
    base = Path(reg_path).parent
    elig = {int(s): v for s, v in br['eligible'].items()}
    rows = []
    for arm, mp in br['arms'].items():
        s1 = [per_seed_12(base / rel, int(s), elig[int(s)]) for s, rel in mp.items()]
        a7 = [float(rates(v[0]).mean()) for v in data['N200_k6']['arms'].get(arm, {}).values()]
        if len(s1) >= 2 and len(a7) >= 2:
            rows.append({'table': 'T-A7-4', 'arm': arm, 'contrast': 'A7(200,6) - Stage1', **unpaired(s1, a7, 'br' + arm)})
    return pd.DataFrame(rows)


def recon(reg_path, reg, data):
    """T-A7-0: Protocol B (A7) - Protocol A (exp_d5_19, different population; unpaired, descriptive)."""
    raw = reg.get('protocol_a_raw')
    if not raw:
        return pd.DataFrame()
    A = pd.read_csv(Path(reg_path).parent / raw)
    amap = {'random': 'random', 'wl1': 'greedy', 'value_fiedler': 'value_fiedler', 'bc': 'bc'}
    rows = []
    for cell, d in data.items():
        g = A[A.regime == cell]
        if g.empty:
            continue
        for arm, am in amap.items():
            pa = g[g.method == am].groupby('seed').sat_rate.mean().to_numpy(float)
            pb = [float(rates(v[0]).mean()) for v in d['arms'].get(arm, {}).values()]
            if len(pa) >= 2 and len(pb) >= 2:
                rows.append({'table': 'T-A7-0', 'cell': cell, 'arm': arm, 'protocol_a_method': am,
                             'contrast': 'Protocol B - Protocol A', **unpaired(pa, pb, 'rc' + cell + arm)})
    return pd.DataFrame(rows)


def feas_tables(reg_path, reg, data):
    base = Path(reg_path).parent
    desc, cert, wit = [], [], []
    for cell, mp in reg.get('describe', {}).items():
        for s, rel in mp.items():
            C.validate_bundle(base / rel, 'mlj_s3_a7_describe')
            desc.append(pd.read_csv(str(base / rel)[:-len('_bundle.json')] + '_describe.csv'))
    for cell, mp in reg.get('cert', {}).items():
        frames = []
        for s, rel in mp.items():
            C.validate_bundle(base / rel, 'mlj_s3_a7_cert')
            frames.append(pd.read_csv(str(base / rel)[:-len('_bundle.json')] + '_cert.csv'))
        if frames:
            c = pd.concat(frames)
            for b, g in c.groupby('band'):
                cert.append({'cell': cell, 'band': b, 'n_targets': len(g), 'fire_weak': int(g.fire_weak.sum()),
                             'strong_applicable': int(g.strong_applicable.sum()), 'fire_strong': int(g.fire_strong.sum())})
    for cell, mp in reg.get('witness', {}).items():
        for s, rel in mp.items():
            C.validate_bundle(base / rel, 'mlj_s3_a7_witness')
            wb = pd.read_csv(str(base / rel)[:-len('_bundle.json')] + '_bands.csv')
            wg = data.get(cell, {}).get('arms', {}).get('wgreedy', {})
            gp = Path(base / reg['cells'][cell]['arms']['wgreedy'][s]) if s in reg['cells'][cell]['arms'].get('wgreedy', {}) else None
            gt = pd.read_csv(str(gp)[:-len('_bundle.json')] + '_targets.csv').set_index('target_id') if gp else None
            for r in wb.to_dict('records'):
                wit.append({'cell': cell, 'seed': int(s), 'target_id': r['target_id'], 'band': r['band'],
                            'witness_found': r['witness_found'], 'path_length_min': r['path_length_min'],
                            'wgreedy_hit': int(gt.loc[r['target_id'], f'hit_{r["band"]}'] >= 0) if gt is not None else np.nan})
    W = pd.DataFrame(wit)
    if len(W):
        W = W.groupby(['cell', 'band']).agg(n=('witness_found', 'size'), witness_rate=('witness_found', 'mean'),
                                            wgreedy_rate=('wgreedy_hit', 'mean')).reset_index()
        W['note'] = 'within-cell comparison only (witness budget calibrated at N=200)'
    return (pd.concat(desc, ignore_index=True) if desc else pd.DataFrame()), pd.DataFrame(cert), W


# ───────────────────────────── CLI ─────────────────────────────
def _write(a, kind, tables, inputs, meta):
    config = {k: str(v) for k, v in vars(a).items() if k != 'func'}
    config['analysis_module_sha256'] = C.file_digest(__file__)
    if C.preflight(a.out_prefix, kind, config):
        return
    C.write_artifacts(a.out_prefix, kind, config, {k: v for k, v in tables.items()},
                      extra_files=list(dict.fromkeys(Path(x) for x in inputs)),
                      metadata={**meta, 'reporting': 'effects + bootstrap/t 95% CIs + Bonferroni columns; no verdicts'})


def cmd_a6(a):
    C.init_oracle('dense')
    reg, mats, bundles = load_a6(a.registry)
    con, cur, lev = analyze_a6(mats, reg['calls_per_target'])
    side = a6_side_tables(a.registry, reg)
    _write(a, 'mlj_s3_analysis_a6', {'contrasts': con, 'curves': cur, 'levels': lev, **side},
           [a.registry, Path(a.registry).parent / reg['selection'], *bundles],
           {'experiment': 'A6', 'seeds': reg['expected_seeds']})


def cmd_a7(a):
    C.init_oracle('dense-csrell')
    reg, data, bundles = load_a7(a.registry)
    partial = reg.get('partial')
    M_BASIS['mode'] = 'present' if partial else 'planned'
    cells = sorted(reg['cells'], key=cell_nk)
    cells16 = [c for c in cells if c in reg.get('cells16', cells) and cell_nk(c)[0] < 2000]
    cells_e1 = [c for c in cells if cell_nk(c)[0] == 2000]
    cells8 = [c for c in cells if c in reg.get('cells8', [c for c in cells if cell_nk(c)[0] in (200, 800)])]
    ts = [c for c in cells if c in reg.get('tscale_cells', [c for c in cells if cell_nk(c)[0] == 800])]
    desc, cert, wit = feas_tables(a.registry, reg, data)
    tables = {'contrasts': within_cell(data, cells16, cells8, cells_e1), 'trends': trends(data, cells16 + cells_e1), 'tscale': tscale(data, ts),
              'levels': a7_levels(data), 'bridge': bridge(a.registry, reg, data), 'recon': recon(a.registry, reg, data),
              'describe': desc, 'cert': cert, 'witness': wit}
    if partial:
        tables['partial'] = pd.DataFrame(partial['deferred'] + partial.get('optional_extras', []))
        if tables['partial'].empty:
            tables['partial'] = pd.DataFrame([{'status': 'nothing deferred'}])
    extra = [a.registry, *bundles]
    for grp in ('describe', 'cert', 'witness'):
        extra += [Path(a.registry).parent / rel for mp in reg.get(grp, {}).values() for rel in mp.values()]
    _write(a, 'mlj_s3_analysis_a7', tables, extra, {'experiment': 'A7', 'cells': cells,
                                                     'framing': 'fixed edit budget T = 60; no causal size/degree claim',
                                                     'family_m_basis': PARTIAL_NOTE if partial else 'planned (plan §2-6)',
                                                     'partial': {k: v for k, v in (partial or {}).items()
                                                                 if k in ('defer', 'note')}})


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name, fn in (('a6', cmd_a6), ('a7', cmd_a7)):
        s = sub.add_parser(name); s.add_argument('--registry', required=True); s.add_argument('--out-prefix', required=True)
        s.add_argument('--smoke', action='store_true'); s.set_defaults(func=fn)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.check_prefix(a.out_prefix, a.smoke)
    a.func(a)


if __name__ == '__main__':
    main()
