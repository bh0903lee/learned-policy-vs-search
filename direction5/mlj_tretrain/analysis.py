"""TR analysis (plan 개정 1113 R.6). Input: the registry only. Descriptive effects with seed-level paired inference.

Score: per seed, per band u, per prefix T' in {60, 120, 240}: share of the seed's CONNECTED evaluation targets whose
trajectory reaches W <= u within the first T' steps. Primary computation = `mlj.stage1.profiles.prefix_summaries` on
the stored trajectory (float64 `W <= float(u)`, the function that produced the stored A4 prefix_bands; review m1);
rates use n_sat / n_targets (unrounded). Cross-check = first-hit steps hit_u* of targets.csv (0 <= hit <= T'); the
number of disagreeing (seed, cell, prefix, band) entries is reported (identity.csv, summary.json).
Twelve-band mean = equal-weight mean of the 12 band rates; inference over the 20 seeds: percentile bootstrap with one
shared index matrix (10^4 resamples, numpy default_rng(20261113)), paired-t 95% CI, seeds with a positive difference.
Contrasts per learner L and training episode length T, at each prefix T':
  (a) L(T) - L(60)  for T != 60;   (b) W-greedy - L(T);   (c) L(T) - random;   gap recovery = mean(c) / mean(W-greedy
  - random) (Protocol B twelve-band ratio of means; glossary [1.29]). Per-band versions in perband_contrasts.csv.
  Bonferroni columns (m = number of (a) contrasts at the largest prefix; 6 in the core grid) are internal; the
  manuscript reports nominal intervals.
Self-test (`selftest`, run first by `run`): the same code on the Stage 1 horizon bundles reproduces the stored A4
T-prefix table (stage1_results_connected_1111 §6; arms.csv / contrasts.csv of stage1_connected_tables, embedded
below) to the stored 4 decimals, with the Stage 1 bootstrap matrix (default_rng(20261111)). On mismatch: stop.

CLI (from direction5): python -m mlj_tretrain.analysis selftest | run [--fixep] [--spec main|smoke --smoke-dir D]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from mlj_tretrain import cells as C
from mlj_tretrain.digest import tr_digest

BANDS = ('u1.0', 'u0.8', 'u0.6', 'u0.5', 'u0.45', 'u0.4', 'u0.35', 'u0.3', 'u0.25', 'u0.2', 'u0.15', 'u0.1')
NB = 10000
RNG_TR, RNG_S1 = 20261113, 20261111

A4_ARMS = {
    ('random', 30): (30.3855, 28.5715, 32.3241), ('random', 60): (33.2361, 31.1433, 35.3329),
    ('random', 120): (33.6223, 31.4855, 35.768), ('random', 240): (33.6223, 31.4855, 35.768),
    ('greedy', 30): (58.9742, 56.7306, 61.2137), ('greedy', 60): (64.6435, 62.3941, 66.822),
    ('greedy', 120): (65.2448, 62.9021, 67.4683), ('greedy', 240): (65.4415, 63.0649, 67.7318),
    ('value_fiedler', 30): (33.2957, 29.3831, 37.2911), ('value_fiedler', 60): (35.2987, 30.7134, 40.0805),
    ('value_fiedler', 120): (35.774, 30.9279, 40.7985), ('value_fiedler', 240): (35.9406, 30.9835, 41.1281),
    ('bc', 30): (27.7565, 24.9915, 30.5203), ('bc', 60): (28.2178, 25.4547, 30.9783),
    ('bc', 120): (28.5413, 25.7347, 31.3161), ('bc', 240): (28.8461, 25.9873, 31.6381),
}
# (group, A, B): diff, boot_lo, boot_hi, t_lo, t_hi, n_pos
A4_CONTRASTS = {
    ('A4 horizon T=30', 'greedy', 'value_fiedler'): (25.6785, 22.197, 29.151, 21.8927, 29.4644, 20),
    ('A4 horizon T=30', 'greedy', 'bc'): (31.2177, 28.2073, 34.0762, 27.9557, 34.4797, 20),
    ('A4 horizon T=30', 'greedy', 'random'): (28.5887, 26.4697, 30.6147, 26.3099, 30.8675, 20),
    ('A4 horizon T=30', 'value_fiedler', 'random'): (2.9101, -0.7114, 6.6384, -1.1054, 6.9257, 10),
    ('A4 horizon T=30', 'bc', 'random'): (-2.629, -4.5531, -0.6422, -4.7934, -0.4646, 7),
    ('A4 horizon T=60', 'greedy', 'value_fiedler'): (29.3447, 25.073, 33.7177, 24.6987, 33.9908, 20),
    ('A4 horizon T=60', 'greedy', 'bc'): (36.4256, 33.2402, 39.7973, 32.8046, 40.0466, 20),
    ('A4 horizon T=60', 'greedy', 'random'): (31.4073, 29.3191, 33.4279, 29.1368, 33.6779, 20),
    ('A4 horizon T=60', 'value_fiedler', 'random'): (2.0626, -2.5124, 6.7084, -2.9178, 7.043, 10),
    ('A4 horizon T=60', 'bc', 'random'): (-5.0183, -7.5685, -2.4172, -7.867, -2.1696, 4),
    ('A4 horizon T=120', 'greedy', 'value_fiedler'): (29.4708, 24.9094, 34.1525, 24.5189, 34.4228, 20),
    ('A4 horizon T=120', 'greedy', 'bc'): (36.7035, 33.3859, 40.2059, 32.9182, 40.4888, 20),
    ('A4 horizon T=120', 'greedy', 'random'): (31.6225, 29.5424, 33.6271, 29.3648, 33.8802, 20),
    ('A4 horizon T=120', 'value_fiedler', 'random'): (2.1516, -2.6413, 7.0234, -3.0672, 7.3704, 10),
    ('A4 horizon T=120', 'bc', 'random'): (-5.081, -7.8108, -2.3351, -8.1226, -2.0395, 5),
    ('A4 horizon T=240', 'greedy', 'value_fiedler'): (29.5008, 24.7594, 34.3222, 24.3674, 34.6342, 20),
    ('A4 horizon T=240', 'greedy', 'bc'): (36.5953, 33.0923, 40.2415, 32.6276, 40.5631, 20),
    ('A4 horizon T=240', 'greedy', 'random'): (31.8191, 29.69, 33.8708, 29.5021, 34.1361, 20),
    ('A4 horizon T=240', 'value_fiedler', 'random'): (2.3183, -2.5808, 7.3413, -3.0625, 7.6991, 10),
    ('A4 horizon T=240', 'bc', 'random'): (-4.7762, -7.6495, -1.8422, -7.9695, -1.5829, 5),
    ('A4 horizon T240 - T60', 'random@240', 'random@60'): (0.3862, 0.1781, 0.6047, 0.1526, 0.6198, 9),
    ('A4 horizon T240 - T60', 'greedy@240', 'greedy@60'): (0.798, 0.5046, 1.1089, 0.4683, 1.1277, 15),
    ('A4 horizon T240 - T60', 'value_fiedler@240', 'value_fiedler@60'): (0.6419, 0.0926, 1.3973, -0.0797, 1.3635, 5),
    ('A4 horizon T240 - T60', 'bc@240', 'bc@60'): (0.6283, 0.0877, 1.3158, -0.0528, 1.3094, 4),
}


# ───────────────────────────── scoring ─────────────────────────────
def read_traj(prefix):
    t = pd.read_csv(str(prefix) + '_traj.csv', float_precision='round_trip')
    if 'row_kind' in t:
        t = t[t.row_kind == 'path']
    return t


def bundle_rates(prefix, kept, prefixes):
    """{T': 12-vector of band rates (%)} from the trajectory (primary) and from targets.csv hits (cross-check)."""
    from mlj.stage1.profiles import prefix_summaries
    traj = read_traj(prefix)
    traj = traj[traj.target_id.isin(kept)]
    if sorted(set(traj.target_id)) != sorted(kept):
        raise ValueError(f'{prefix}: trajectory lacks kept targets')
    pb = prefix_summaries(traj, list(prefixes))
    prim = {}
    for Tp in prefixes:
        part = pb[pb.eval_T == Tp].set_index('band')
        if (part.n_targets != len(kept)).any():
            raise ValueError('population size mismatch')
        prim[Tp] = np.array([100.0 * part.loc[b, 'n_sat'] / part.loc[b, 'n_targets'] for b in BANDS])
    tg = pd.read_csv(str(prefix) + '_targets.csv')
    tg = tg[tg.target_id.isin(kept)]
    cross = {}
    for Tp in prefixes:
        H = tg[[f'hit_{b}' for b in BANDS]].to_numpy(int)
        cross[Tp] = 100.0 * ((H >= 0) & (H <= Tp)).mean(0)
    return prim, cross


def load_rates(entries, pop, prefixes):
    """rates[cell][T'] = array (n_seeds x 12) in registry seed order; cross-check mismatches counted."""
    rates, mism = {}, []
    seeds = sorted({e['seed'] for e in entries})
    for e in entries:
        kept = pop[str(e['seed'])] if isinstance(next(iter(pop)), str) else pop[e['seed']]
        prim, cross = bundle_rates(e['prefix'], kept, prefixes)
        for Tp in prefixes:
            rates.setdefault(e['cell'], {}).setdefault(Tp, {})[e['seed']] = prim[Tp]
            nbad = int((np.abs(prim[Tp] - cross[Tp]) > 1e-9).sum())          # counts differ (rates are k / n)
            if nbad:
                mism.append({'cell': e['cell'], 'seed': e['seed'], 'prefix': Tp, 'n_band_mismatch': nbad})
    out = {c: {Tp: np.vstack([v[Tp][s] for s in seeds]) for Tp in v} for c, v in rates.items()}
    return out, mism, seeds


# ───────────────────────────── inference ─────────────────────────────
def index_matrix(n, seed=RNG_TR, nb=NB):
    return np.random.default_rng(seed).integers(0, n, size=(nb, n))


def infer(d, idx, level=0.95):
    d = np.asarray(d, float); a = (1 - level) / 2
    bs = d[idx].mean(1)
    se = d.std(ddof=1) / np.sqrt(len(d)); tq = stats.t.ppf(1 - a, len(d) - 1)
    return dict(diff=float(d.mean()), boot_lo=float(np.percentile(bs, 100 * a)), boot_hi=float(np.percentile(bs, 100 * (1 - a))),
                t_lo=float(d.mean() - tq * se), t_hi=float(d.mean() + tq * se), n_pos=int((d > 0).sum()),
                n_zero=int((d == 0).sum()), n_seeds=len(d), sd=float(d.std(ddof=1)))


def m12(x):
    return x.mean(1)


def contrast_rows(rates, idx, A, B, Tp, family, gap=None, bonf_m=None):
    d = m12(rates[A][Tp]) - m12(rates[B][Tp])
    row = {'family': family, 'prefix': Tp, 'A': A, 'B': B, **infer(d, idx)}
    if gap is not None:
        row['gap_recovery'] = float(d.mean() / gap.mean())
    if bonf_m:
        rb = infer(d, idx, 1 - 0.05 / bonf_m)
        row.update(bonf_m=bonf_m, bonf_boot_lo=rb['boot_lo'], bonf_boot_hi=rb['boot_hi'], bonf_t_lo=rb['t_lo'], bonf_t_hi=rb['t_hi'])
    band = []
    for i, b in enumerate(BANDS):
        db = rates[A][Tp][:, i] - rates[B][Tp][:, i]
        band.append({'family': family, 'prefix': Tp, 'A': A, 'B': B, 'band': b, **infer(db, idx)})
    return row, band


def contrast_plan(cells, prefixes, fixep=False):
    """[(family, A, B, Tp, gap?, bonf?)] for the cells present."""
    top = max(prefixes)
    learner_cells = [c for c in cells if '@T' in c]
    a_top = [c for c in learner_cells if not c.endswith('@T60') and not c.startswith('dagger_tight_fixep')]
    plan = []
    for c in learner_cells:
        L, T = c.split('@T')
        for Tp in prefixes:
            if T != '60' and f'{L}@T60' in cells:
                plan.append(('(a) L(T)-L(60)', c, f'{L}@T60', Tp, False, len(a_top) if Tp == top and c in a_top else None))
            plan.append(('(b) W-greedy-L(T)', 'wgreedy', c, Tp, False, None))
            plan.append(('(c) L(T)-random', c, 'random', Tp, True, None))
    if fixep:
        for Tp in prefixes:
            plan.append(('(a) L(T)-L(60)', 'dagger_tight_fixep@T240', 'dagger_tight@T60', Tp, False, None))
            plan.append(('(f) fixed episodes - fixed budget', 'dagger_tight_fixep@T240', 'dagger_tight@T240', Tp, False, None))
    for Tp in prefixes:
        plan.append(('(ref) W-greedy-random', 'wgreedy', 'random', Tp, False, None))
    return plan


def arms_table(rates, idx, prefixes):
    out = []
    for c, v in rates.items():
        for Tp in prefixes:
            r = infer(m12(v[Tp]), idx)
            row = {'cell': c, 'prefix': Tp, 'mean12': r['diff'], 'boot_lo': r['boot_lo'], 'boot_hi': r['boot_hi'],
                   'sd_seed': r['sd']}
            row.update({b: float(v[Tp][:, i].mean()) for i, b in enumerate(BANDS)})
            out.append(row)
    return pd.DataFrame(out)


def analyse(rates, prefixes, seeds, rng_seed=RNG_TR, fixep=False):
    idx = index_matrix(len(seeds), rng_seed)
    cells = list(rates)
    con, band = [], []
    for fam, A, B, Tp, use_gap, m in contrast_plan(cells, prefixes, fixep):
        gap = m12(rates['wgreedy'][Tp]) - m12(rates['random'][Tp]) if use_gap else None
        r, b = contrast_rows(rates, idx, A, B, Tp, fam, gap, m)
        con.append(r); band += b
    return arms_table(rates, idx, prefixes), pd.DataFrame(con), pd.DataFrame(band)


# ───────────────────────────── self-test (A4 reproduction) ─────────────────────────────
def selftest(spec=None):
    """Recompute the stored A4 T-prefix table from the Stage 1 horizon bundles with this module's code."""
    from mlj_tretrain.registry import population
    spec = spec or C.main_spec()
    pop, _ = population(spec)
    prefixes = (30, 60, 120, 240)
    ents = [{'cell': m, 'seed': s, 'prefix': f'{spec.s1}_horizon_{m}_seed{s}'}
            for m in ('random', 'greedy', 'value_fiedler', 'bc') for s in spec.seeds]
    rates, mism, seeds = load_rates(ents, pop, prefixes)
    idx = index_matrix(len(seeds), RNG_S1)
    bad = []
    for (m, Tp), exp in A4_ARMS.items():
        r = infer(m12(rates[m][Tp]), idx)
        got = (r['diff'], r['boot_lo'], r['boot_hi'])
        if any(abs(round(g, 4) - e) > 1e-9 for g, e in zip(got, exp)):
            bad.append({'arm': m, 'prefix': Tp, 'got': [round(g, 4) for g in got], 'expected': exp})
    for (grp, A, B), exp in A4_CONTRASTS.items():
        if grp.startswith('A4 horizon T=') and '-' not in grp:
            Tp = int(grp.split('=')[1]); d = m12(rates[A][Tp]) - m12(rates[B][Tp])
        else:
            a, ta = A.split('@'); b, tb = B.split('@')
            d = m12(rates[a][int(ta)]) - m12(rates[b][int(tb)])
        r = infer(d, idx)
        got = (r['diff'], r['boot_lo'], r['boot_hi'], r['t_lo'], r['t_hi'], r['n_pos'])
        if any(abs(round(g, 4) - e) > 1e-9 for g, e in zip(got[:5], exp[:5])) or got[5] != exp[5]:
            bad.append({'contrast': [grp, A, B], 'got': [round(g, 4) for g in got[:5]] + [got[5]], 'expected': exp})
    return {'passed': not bad and not mism, 'n_arm_values': len(A4_ARMS), 'n_contrasts': len(A4_CONTRASTS),
            'mismatches': bad, 'traj_vs_targets_mismatch': mism, 'rng': RNG_S1}


# ───────────────────────────── run ─────────────────────────────
def _write_csv(df, path):
    path = Path(path); tmp = path.with_name('.' + path.name + '.tmp')      # dot-prefixed: never matched by pull
    df.to_csv(tmp, index=False); tmp.replace(path)


def _write_json(obj, path):
    path = Path(path); tmp = path.with_name('.' + path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str)); tmp.replace(path)


def run(spec, fixep=False, skip_selftest=False):
    reg_path = Path(C.registry_path(spec, fixep))
    reg = json.loads(reg_path.read_text())
    if reg['TR_DIGEST'] != tr_digest():
        raise SystemExit('registry was written by another TR_DIGEST')
    out = Path(C.analysis_prefix(spec, fixep))
    st = None
    if not skip_selftest:
        st = selftest()
        _write_json(st, str(out) + '_selftest.json')
        if not st['passed']:
            raise SystemExit('A4 self-test FAILED; analysis stopped (see _selftest.json)')
    prefixes = tuple(reg['prefixes'])
    rates, mism, seeds = load_rates(reg['entries'], reg['population'], prefixes)
    arms, con, band = analyse(rates, prefixes, seeds, fixep=fixep)
    from mlj_tretrain import diag
    tdiag = diag.collect(spec, fixep)
    ident, ident_sum = diag.identity(spec, fixep)
    stamp = {'TR_DIGEST': reg['TR_DIGEST'], 'registry_sha256': hashlib.sha256(reg_path.read_bytes()).hexdigest()}
    for name, df in (('arms', arms), ('contrasts', con), ('perband_contrasts', band), ('train_diag', tdiag),
                     ('identity', ident), ('identity_summary', ident_sum)):
        _write_csv(df.assign(**stamp), f'{out}_{name}.csv')
    abp = Path(C.abcheck_path(spec))
    ab = json.loads(abp.read_text()) if abp.exists() else None
    cost = tdiag[tdiag.seed != 'mean'].groupby(['learner', 'T'])[['train_cpu_s', 'train_oracle_calls']].mean().reset_index()
    _write_csv(cost.assign(**stamp), f'{out}_cost.csv')
    summary = {**stamp, 'spec': spec.name, 'fixep': fixep, 'seeds': seeds, 'prefixes': list(prefixes),
               'n_population': reg['n_population'], 'traj_vs_targets_mismatch': mism, 'selftest_passed': st and st['passed'],
               'bootstrap': {'resamples': NB, 'rng': RNG_TR, 'shared_index_matrix': True},
               'value_identity': ab and ab.get('value_identity', {}).get('n_identical'),
               'value_identity_n': ab and ab.get('value_identity', {}).get('n'),
               'identity_summary': ident_sum.to_dict(orient='records'),
               'abcheck_TR_DIGEST': ab and ab.get('TR_DIGEST'),
               'abcheck_digest_matches_registry': bool(ab) and ab.get('TR_DIGEST') == reg['TR_DIGEST'],
               'warnings': ([] if int(ident_sum.n_identical_weights_but_hits_differ.sum()) == 0 else
                            ['identical weights but different evaluations in some seeds (identity.csv)'])
               + ([] if ab and ab.get('TR_DIGEST') == reg['TR_DIGEST'] else ['abcheck TR_DIGEST differs from registry'])}
    _write_json(summary, f'{out}_summary.json')
    print(f'{out}_*: {len(arms)} arm rows, {len(con)} contrasts, {len(band)} per-band rows; mismatches {len(mism)}')
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['selftest', 'run']); ap.add_argument('--fixep', action='store_true')
    ap.add_argument('--spec', default='main'); ap.add_argument('--smoke-dir')
    a = ap.parse_args(argv)
    spec = C.get_spec(a.spec, a.smoke_dir)
    if a.action == 'selftest':
        st = selftest()
        print(json.dumps({k: v for k, v in st.items()}, indent=1)[:3000]); return 0 if st['passed'] else 1
    run(spec, a.fixep, skip_selftest=spec.smoke)
    return 0


if __name__ == '__main__':
    sys.exit(main())
