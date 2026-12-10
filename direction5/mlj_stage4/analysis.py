"""Stage 4 analyses (plan §2.0-§2.9, §8 '분석'). Outside the producer digest (records its own sha256).

Reporting rules: effect sizes with the seed-level paired percentile bootstrap 95% CI (10,000 resamples, one shared
index matrix per number of seeds, default_rng(20261119)), the paired-t 95% CI and the number of positive seeds. No
verdict labels. The Bonferroni column is the PAIRED-T interval at level 1 - 0.05/m with the family sizes fixed in the
plan: gen 3 (ordering) and 6 (generator effect); orc(b) 6 and 3; bud 10 and 10; lab 3; fam 21 per contrast and 3;
cost 1; head none (exploratory). Everything else is 'none (descriptive)'.
Every main contrast is also given on the "remaining pairs" (target-band pairs the start graph does not already
satisfy) and with the median / mean of W_min of both arms.
Populations: benchmark cell = stored targets with a connected G0; fam = all eval targets (start graphs are connected
by construction); orc(b) = the 20 Protocol A targets per seed.
SELF-TEST at start (``selftest``): the stored Stage 1 contrast H1_W_vs_value (results/mlj_s1_r_mlj_s1_analysis_
contrasts.csv) is recomputed from the Stage 1 bundles and must agree to 4 decimals (skipped only when the stored
inputs are absent, and recorded).

CLI (from direction5):  python -m mlj_stage4.analysis <gen|orc|bud|lab|fam|cost|head|tdim|rean> \
                            --registry results/mlj_s4_r_mlj_s4_<exp>_registry.json --out-prefix results/mlj_s4_r_mlj_s4_<exp>_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from mlj_stage4 import common as C
from mlj_stage4 import cost_batch as CB
from mlj_stage4 import reanalysis as RA

P = C.P
BANDS = list(P.BANDS)
HIT = [f'hit_{b}' for b in BANDS]
S1 = 'results/mlj_s1_r_mlj_s1'
S2 = 'results/mlj_s2_r_mlj_s2'
ONE_CONTROL = {'random': S1 + '_b1_random_seed{s}', 'wgreedy': S1 + '_matched_greedy_W_k6_seed{s}',
               'value_fiedler': S1 + '_b1_value_fiedler_seed{s}', 'bc': S1 + '_b1_bc_seed{s}',
               'bc_tight': S1 + '_a2eval_bc_tight_seed{s}', 'dagger_tight': S1 + '_a2eval_dagger_tight_seed{s}',
               'S4': S2 + '_c1_S4_seed{s}', 'ppo': S2 + '_a5final_seed{s}'}
FLOOR, CEIL = 5.0, 95.0
_IDX = {}


def idx_for(n):
    if n not in _IDX:
        _IDX[n] = RA.boot_index(n)
    return _IDX[n]


def effect(v, m=None, **lead):
    """RA.effect + Bonferroni paired-t interval for family size m (None -> no Bonferroni column)."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    e = RA.effect(v, idx_for(len(v)) if len(v) >= 2 else None)
    out = {**lead, **e, 'family_m': m if m else 0, 'bonf_lo': np.nan, 'bonf_hi': np.nan,
           'multiplicity': f'Bonferroni paired-t, m={m}' if m else 'none (descriptive)'}
    if m and len(v) >= 2:
        h = float(sps.t.ppf(1 - 0.025 / m, len(v) - 1)) * float(np.std(v, ddof=1)) / np.sqrt(len(v))
        out['bonf_lo'], out['bonf_hi'] = out['mean'] - h, out['mean'] + h
    return out


def sign(lo, hi):
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def read_targets(prefix, root='.'):
    return pd.read_csv(Path(root) / (prefix + '_targets.csv'), low_memory=False)


def seed_stats(df, connected_only=True, rest=False):
    """One seed's twelve-band mean (percent). rest: over pairs not satisfied at step 0 (a band with no remaining
    pair is left out of the band mean)."""
    if connected_only and 'g0_connected' in df:
        df = df[df.g0_connected == 1]
    if not len(df):
        return np.nan
    H = df[HIT].to_numpy()
    if not rest:
        return float(100.0 * (H >= 0).mean(axis=0).mean())
    keep = H != 0
    rates = [100.0 * (H[keep[:, j], j] > 0).mean() for j in range(H.shape[1]) if keep[:, j].any()]
    return float(np.mean(rates)) if rates else np.nan


class Arm:
    """Per-seed tables of one arm: {seed: targets DataFrame}."""

    def __init__(self, name):
        self.name = name; self.t = {}

    def add(self, seed, df):
        self.t[int(seed)] = df

    def series(self, seeds, **kw):
        return np.array([seed_stats(self.t[s], **kw) if s in self.t else np.nan for s in seeds], float)

    def wmin(self, connected_only=True):
        w = np.concatenate([(d[d.g0_connected == 1] if connected_only and 'g0_connected' in d else d).W_min.to_numpy()
                            for d in self.t.values()]) if self.t else np.array([])
        return (float(np.median(w)), float(w.mean())) if len(w) else (np.nan, np.nan)


def restrict(df, connected_ids):
    return df[df.target_id.isin(connected_ids)].assign(g0_connected=1)


def load_arms(reg, root, key=lambda e: e['arm'], keep=lambda e: e['kind'] == 'arm'):
    arms = {}
    for e in reg['entries']:
        if keep(e):
            arms.setdefault(key(e), Arm(key(e))).add(e['seed'], read_targets(e['prefix'], root))
    return arms


def control(name, pattern, seeds, root, connected=None):
    """Stored Stage 1/2 arm. connected: {seed: set(target ids)} of the paired Stage 4 tables (older tables lack the
    g0_connected column)."""
    a = Arm(name)
    for s in seeds:
        f = Path(root) / (pattern.format(s=s) + '_targets.csv')
        if f.exists():
            d = pd.read_csv(f, low_memory=False)
            if 'g0_connected' not in d and connected is not None:
                d = d.assign(g0_connected=d.target_id.isin(connected[s]).astype(int))
            a.add(s, d)
    return a


def contrast(a, b, seeds, m, cid, fam, **kw):
    """a - b with all-pairs and remaining-pairs versions and W_min summaries."""
    co = kw.pop('connected_only', True)
    va, vb = a.series(seeds, connected_only=co), b.series(seeds, connected_only=co)
    ra, rb = a.series(seeds, connected_only=co, rest=True), b.series(seeds, connected_only=co, rest=True)
    wa, wb = a.wmin(co), b.wmin(co)
    rows = [effect(va - vb, m, id=cid, family=fam, a=a.name, b=b.name, pairs='all', level_a=np.nanmean(va),
                   level_b=np.nanmean(vb), wmin_median_a=wa[0], wmin_mean_a=wa[1], wmin_median_b=wb[0],
                   wmin_mean_b=wb[1], **kw),
            effect(ra - rb, None, id=cid + '__rest', family=fam, a=a.name, b=b.name, pairs='remaining',
                   level_a=np.nanmean(ra), level_b=np.nanmean(rb), **kw)]
    return rows


def connected_ids(arm):
    return {s: set(d.loc[d.g0_connected == 1, 'target_id']) for s, d in arm.t.items()}


def selftest(root='.'):
    f = Path(root) / (S1 + '_analysis_contrasts.csv')
    if not f.exists():
        return {'status': 'skipped: stored Stage 1 analysis absent'}
    st = pd.read_csv(f).set_index('id').loc['H1_W_vs_value']
    d = []
    for s in range(20):
        a = Path(root) / f'{S1}_matched_greedy_W_k6_seed{s}_bands.csv'; b = Path(root) / f'{S1}_b1_value_fiedler_seed{s}_bands.csv'
        if not a.exists() or not b.exists():
            return {'status': 'skipped: Stage 1 bundles absent'}
        A, B = pd.read_csv(a).set_index('band').sat_rate, pd.read_csv(b).set_index('band').sat_rate
        d.append(float((A - B.reindex(A.index)).mean()))
    est = float(np.mean(d))
    if abs(est - float(st.estimate_pp)) > 5e-5:
        raise RuntimeError(f'analysis self-test failed: recomputed {est:.6f} vs stored {float(st.estimate_pp):.6f}')
    return {'status': 'passed', 'recomputed': est, 'stored': float(st.estimate_pp)}


def levels(arms, seeds, **kw):
    rows = []
    for n, a in sorted(arms.items()):
        v = a.series(seeds, **kw); w = a.wmin(kw.get('connected_only', True))
        rows.append({**effect(v, None, arm=n), 'wmin_median': w[0], 'wmin_mean': w[1]})
    return pd.DataFrame(rows)


# ───────────────────────────── gen ─────────────────────────────
def an_gen(reg, root):
    seeds = list(range(20)); flags = []
    both = load_arms(reg, root, keep=lambda e: e['kind'] == 'arm' and e.get('replica') != 'g2')
    rep = load_arms(reg, root, keep=lambda e: e['kind'] == 'arm' and e.get('replica') == 'g2')
    conn = connected_ids(both['both_wgreedy'])
    one = {k: control('one_' + k, p, seeds, root, conn) for k, p in ONE_CONTROL.items() if 'both_' + k in both}
    rows = []
    order = [('wgreedy', 'dagger_tight'), ('dagger_tight', 'random'), ('wgreedy', 'value_fiedler')]
    for x, y in order:
        if 'both_' + x in both and 'both_' + y in both:
            rb = contrast(both['both_' + x], both['both_' + y], seeds, 3, f'order_both_{x}_minus_{y}', 'gen_order')
            ro = contrast(one[x], one[y], seeds, None, f'order_one_{x}_minus_{y}', 'gen_order_one_reference')
            rows += rb + ro
            if sign(rb[0]['ci_lo'], rb[0]['ci_hi']) != sign(ro[0]['ci_lo'], ro[0]['ci_hi']):
                flags.append(f'GEN_ORDER_DISCREPANCY: {x} - {y}')
    for k in one:
        rows += contrast(both['both_' + k], one[k], seeds, 6, f'gen_effect_{k}', 'gen_effect')
    band = []
    for k in one:
        for b in BANDS:
            ss = [s for s in seeds if s in both['both_' + k].t and s in one[k].t]     # completed subset (B-2)
            va = np.array([100 * (both['both_' + k].t[s].query('g0_connected == 1')[f'hit_{b}'] >= 0).mean() for s in ss])
            vb = np.array([100 * (one[k].t[s].query('g0_connected == 1')[f'hit_{b}'] >= 0).mean() for s in ss])
            band.append(effect(va - vb, None, arm=k, band=b))
    repl = []
    for k, a in rep.items():
        for s in [s for s in seeds if s in a.t and k in both and s in both[k].t]:
            same = bool((a.t[s].set_index('target_id')[HIT] == both[k].t[s].set_index('target_id')[HIT]).all().all())
            repl.append({'arm': k, 'seed': s, 'rtx_equals_g2': int(same)})
    verdict = next(iter(reg.get('decisions', {}).values()), {}).get('verdict')
    if verdict != 'one':
        flags = [f for f in flags if not f.startswith('GEN_ORDER')]
    return {'contrasts': pd.DataFrame(rows), 'levels': levels({**both, **one}, seeds), 'band_effects': pd.DataFrame(band),
            'replica': pd.DataFrame(repl or [{'arm': '', 'seed': -1, 'rtx_equals_g2': -1}])}, \
        {'flags': flags, 'verdict': verdict}


# ───────────────────────────── orc ─────────────────────────────
def an_orc(reg, root):
    seeds = list(range(10)); flags = []
    arms = load_arms(reg, root)
    kw = {'connected_only': False}
    rows = []
    M = ('random', 'greedy', 'value_none', 'value_fiedler', 'bc', 'dagger')
    for m in M:
        if f'dense_{m}' in arms and f'eigsh_{m}' in arms:
            rows += contrast(arms[f'dense_{m}'], arms[f'eigsh_{m}'], seeds, 6, f'dense_minus_eigsh_{m}', 'orcb_method', **kw)
    def head(c):
        g = lambda m: arms[f'{c}_{m}'].series(seeds, **kw)
        return {'greedy_minus_value_PE': g('greedy') - g('value_fiedler'), 'value_PE_minus_random': g('value_fiedler') - g('random'),
                'imitation_minus_random': (g('bc') + g('dagger')) / 2 - g('random')}
    if all(f'{c}_{m}' in arms for c in ('dense', 'eigsh') for m in M):
        hd, he = head('dense'), head('eigsh')
        for k in hd:
            ed, ee = effect(hd[k], None, id=f'{k}__dense', family='orcb_headline_level'), effect(he[k], None, id=f'{k}__eigsh', family='orcb_headline_level')
            rows += [ed, ee, effect(hd[k] - he[k], 3, id=f'{k}__dense_minus_eigsh', family='orcb_headline')]
            if sign(ed['ci_lo'], ed['ci_hi']) != sign(ee['ci_lo'], ee['ci_hi']):
                flags.append(f'PROTO_A_ORACLE_SENSITIVE: {k}')
    aud = [pd.read_csv(Path(root) / (e['prefix'] + '_summary.csv')) for e in reg['entries'] if e['kind'] == 'orca']
    audit = pd.concat(aud, ignore_index=True) if aud else pd.DataFrame([{'stratum': '', 'n_graphs': 0}])
    for _, r in audit.iterrows():
        if r.get('ORACLE_AFFECTED', 0) in (1, True, 'True'):
            flags.append(f'ORACLE_AFFECTED: {r.get("stratum")}')
    return {'contrasts': pd.DataFrame(rows), 'levels': levels(arms, seeds, **kw), 'audit': audit}, {'flags': flags}


# ───────────────────────────── bud ─────────────────────────────
TOP = {'value_fiedler': 16, 'S4': 16, 'ppo': 16, 'dagger_tight': 4, 'bc_tight': 4}


def an_bud(reg, root):
    seeds = list(range(20))
    arms = load_arms(reg, root, keep=lambda e: e['kind'] == 'arm' and not e['conditional'])
    sens = load_arms(reg, root, key=lambda e: 'both_' + e['arm'], keep=lambda e: e['kind'] == 'arm' and e['conditional'])
    conn = {}
    for a in list(arms.values()) + list(sens.values()):          # every arm: an excluded seed of one arm is filled by another (C-09)
        for s, ids in connected_ids(a).items():
            if conn.setdefault(s, ids) != ids:
                raise RuntimeError(f'bud: connected target sets of seed {s} differ between arms')
    missing = [s for s in seeds if s not in conn]
    if missing and not reg.get('subset'):
        raise RuntimeError(f'bud: no arm has an evaluation table for seed(s) {missing}')
    seeds = [s for s in seeds if s in conn]                  # completed subset when jobs failed definitively (B-2)
    wg = control('wgreedy_K6', ONE_CONTROL['wgreedy'], seeds, root, conn)
    excl = {}
    for e in reg.get('excluded', []):
        excl.setdefault(e['arm'], []).append(e['seed'])
    rows, notes = [], []
    for L, top in TOP.items():
        base = arms.get(f'{L}_U1') or control(f'{L}_1x_stored', ONE_CONTROL[L], seeds, root, conn)
        for ax in ('U', 'D'):
            k = f'{L}_{ax}{top}'
            if k not in arms:
                continue
            if len(excl.get(k, [])) > 4:
                notes.append(f'{k}: {len(excl[k])} seeds excluded by rule -> dropped from the main contrasts'); continue
            rows += contrast(arms[k], base, seeds, 10, f'gain_{k}_minus_1x', 'bud_gain', one_x=base.name)
            rows += contrast(wg, arms[k], seeds, 10, f'gap_wgreedy_minus_{k}', 'bud_gap')
    for k in sorted(arms):
        if '_O' in k or k.endswith('_Uq'):
            L = k.rsplit('_', 1)[0]
            base = arms.get(f'{L}_U1') or control(f'{L}_1x_stored', ONE_CONTROL[L], seeds, root, conn)
            rows += contrast(arms[k], base, seeds, None, f'descriptive_{k}_minus_1x', 'bud_descriptive')
    for k, a in sens.items():
        one = arms.get(k[len('both_'):])
        if one is not None:
            rows += contrast(a, one, [s for s in seeds if s in a.t], None, f'sensitivity_{k}_minus_one', 'bud_both_sensitivity')
    diag = []
    for e in reg['entries']:
        f = Path(root) / (e['prefix'] + '_train.csv')
        if e['kind'] == 'arm' and f.exists():
            diag.append(pd.read_csv(f).assign(arm_key=e['arm'], conditional=e['conditional']))
    curve = levels({**arms, 'wgreedy_K6': wg}, seeds)
    return {'contrasts': pd.DataFrame(rows), 'levels': curve,
            'diagnostics': pd.concat(diag, ignore_index=True) if diag else pd.DataFrame([{'arm_key': ''}]),
            'excluded': pd.DataFrame([{'arm': k, 'n_excluded': len(v), 'seeds': json.dumps(sorted(v))} for k, v in excl.items()]
                                     or [{'arm': '', 'n_excluded': 0, 'seeds': '[]'}])}, {'notes': notes}


# ───────────────────────────── lab ─────────────────────────────
def _bank_connected(bank_dir, seeds):
    out = {}
    for s in seeds:
        f = P.bank_file(s, 'eval', bank_dir, 'dense')
        if f.exists():
            out[s] = {e['target_id'] for e in json.loads(f.read_text())['entries'][:20] if e['connected']}
    return out


def an_lab(reg, root, bank_dir):
    seeds = list(range(20))
    labs = [e for e in reg.get('entries', []) if e['kind'] == 'lab']
    if labs or reg.get('subset'):                            # seeds whose four lab arms are all complete (B-2)
        have = {}
        for e in labs:
            have.setdefault(e['seed'], set()).add(e['arm'])
        seeds = [s for s in seeds if have.get(s, set()) >= {'d0', 'd1', 'd2', 'd0L'}]
        if not seeds:
            raise RuntimeError('lab: no seed has all four arms')
    pat = {a: str(Path(root) / f'results/mlj_c2_r_mlj_s4_lab_{a}_seed{{seed}}') for a in ('d0', 'd1', 'd2', 'd0L')}
    pat['d3'] = str(Path(root) / 'results/mlj_c2_r_mlj_s1_c2_seed{seed}')
    F = {a: RA.head_seed_means(p, seeds, bank_dir, validate=False)[0]['connected'] for a, p in pat.items()}
    g = lambda a, h: F[a][h].to_numpy()
    # IDENTITIES (review C-04): the head `rel_const` has no model; it ranks by the true one-step W, i.e. it IS
    # W-greedy K6, the same policy in every arm (depth and collection do not enter). `abs_clip`@3 IS value_PE. So the
    # three terms sum exactly to the stored contrast W-greedy K6 - value_PE. Checked here against the Stage 1 tables.
    wg = control('wgreedy_K6', ONE_CONTROL['wgreedy'], seeds, root, _bank_connected(bank_dir, seeds))
    vp = control('value_PE', ONE_CONTROL['value_fiedler'], seeds, root, _bank_connected(bank_dir, seeds))
    ident = {'rel_const_d3_equals_wgreedy_K6': float(np.nanmax(np.abs(g('d3', 'rel_const') - wg.series(seeds)))),
             'abs_clip_d3_equals_value_PE': float(np.nanmax(np.abs(g('d3', 'abs_clip') - vp.series(seeds)))),
             'rel_const_same_in_every_arm': float(max(np.nanmax(np.abs(g(x, 'rel_const') - g('d3', 'rel_const'))) for x in F))}
    if wg.t and vp.t and max(ident.values()) > 1e-9:
        raise RuntimeError(f'lab identities violated (rel_const = W-greedy K6, abs_clip@3 = value_PE): {ident}')
    t_clip = g('d3', 'abs_noclip') - g('d3', 'abs_clip'); t_hor = g('d0', 'abs_noclip') - g('d3', 'abs_noclip')
    t_gap = g('d0', 'rel_const') - g('d0', 'abs_noclip')
    total = g('d3', 'rel_const') - g('d3', 'abs_clip')
    ident['terms_sum_minus_stored_contrast'] = float(np.nanmax(np.abs(t_clip + t_hor + t_gap - total)))
    if ident['terms_sum_minus_stored_contrast'] > 1e-9:
        raise RuntimeError(f'lab decomposition does not sum to W-greedy K6 - value_PE: {ident}')
    rows = [effect(t_clip, 3, id='clip', family='lab_decomposition', definition='abs_noclip@3 - abs_clip@3'),
            effect(t_hor, 3, id='horizon', family='lab_decomposition', definition='abs_noclip@0 - abs_noclip@3'),
            effect(t_gap, 3, id='wgreedy_minus_matched_learner', family='lab_decomposition',
                   definition='W-greedy K6 (= head rel_const) - abs_noclip@0: gap of the label-matched learner to the '
                              'oracle ranking it is trained to reproduce'),
            effect(total, None, id='total_wgreedy_minus_value_PE', family='lab_total',
                   definition='W-greedy K6 - value_PE = clip + horizon + wgreedy_minus_matched_learner'),
            effect(g('d0L', 'rel_const') - g('d0L', 'abs_noclip'), None, id='wgreedy_minus_matched_learner_d0L',
                   family='lab_collection', definition='W-greedy K6 - abs_noclip@0 with states from the whole T = 60 horizon'),
            effect(g('d0L', 'abs_noclip') - g('d0', 'abs_noclip'), None, id='collection_effect', family='lab_collection',
                   definition='abs_noclip@d0L - abs_noclip@d0')]
    lev = [effect(F[a][h].to_numpy(), None, arm=a, head=h) for a in F for h in F[a]]
    sat = []
    for a, p in pat.items():
        for s in seeds:
            f = Path(p.format(seed=s) + '_labels.csv')
            if f.exists():
                d = pd.read_csv(f)
                sat.append({'arm': a, 'seed': s, **{c: float(d[c].iloc[0]) for c in d.columns if c.startswith(('sat_frac', 'n_'))
                                                    and pd.api.types.is_numeric_dtype(d[c])}})
    return {'contrasts': pd.DataFrame(rows), 'levels': pd.DataFrame(lev),
            'saturation': pd.DataFrame(sat or [{'arm': '', 'seed': -1}])}, \
        {'limitation': 'collected states differ across depths (collection consumes random numbers depth-dependently)',
         'identities': ident}


# ───────────────────────────── fam ─────────────────────────────
def fam_cell(df, family):
    return df[df.family == family].assign(g0_connected=1)


def an_fam(reg, root):
    from mlj_stage4 import families as FAM
    seeds = list(range(60000, 60020)); flags = []
    verdict = next(iter(reg.get('decisions', {}).values()), {}).get('verdict', 'one')
    raw = load_arms(reg, root)                                   # keys like own_dec_dagger_tight, own_one_random ...
    def cell(key, fam):
        a = Arm(key)
        for s, d in raw[key].t.items():
            if (d.family == fam).any():
                a.add(s, fam_cell(d, fam))
        return a
    rows, lev, cells = [], [], []
    for start in ('own', 'deg', 'n60'):
        fam_means = {c: [] for c in ('C1', 'C2', 'C3')}
        for fam in FAM.FAMILIES:
            need = {x: f'{start}_{g}_{x}' for x, g in (('wgreedy', verdict), ('random', verdict), ('dagger_tight', 'dec'),
                                                        ('value_fiedler', 'dec'))}
            if any(k not in raw for k in need.values()):
                continue
            a = {x: cell(k, fam) for x, k in need.items()}
            spec = {'C1': ('wgreedy', 'dagger_tight'), 'C2': ('dagger_tight', 'random'), 'C3': ('wgreedy', 'value_fiedler')}
            r = {}
            for cn, (x, y) in spec.items():
                rr = contrast(a[x], a[y], seeds, 21, f'{cn}_{start}_{fam}', f'fam_{cn}', start=start, target_family=fam, contrast=cn)
                rows += rr; r[cn] = rr[0]
                fam_means[cn].append(a[x].series(seeds) - a[y].series(seeds))
            wg, rd = a['wgreedy'].series(seeds), a['random'].series(seeds)
            info = effect(wg - rd, None)
            cells.append({'start': start, 'family': fam, 'wgreedy': np.nanmean(wg), 'random': np.nanmean(rd),
                          'dagger_tight': np.nanmean(a['dagger_tight'].series(seeds)),
                          'value_fiedler': np.nanmean(a['value_fiedler'].series(seeds)),
                          'floor': int(np.nanmean(wg) < FLOOR), 'ceiling': int(np.nanmean(rd) > CEIL),
                          'order_nominal': int(r['C1']['ci_lo'] > 0 and r['C2']['ci_lo'] > 0),
                          'order_bonferroni': int(r['C1']['bonf_lo'] > 0 and r['C2']['bonf_lo'] > 0),
                          'informative': int(info['ci_lo'] > 0), 'main_matrix': int(start in ('own', 'deg')),
                          'mdd_C1_m21': RA.mdd(float(np.nanstd(fam_means['C1'][-1], ddof=1)), 20, alpha=0.05 / 21)[1],
                          'mdd_C2_m21': RA.mdd(float(np.nanstd(fam_means['C2'][-1], ddof=1)), 20, alpha=0.05 / 21)[1]})
        for cn, vs in fam_means.items():
            if vs:
                rows.append(effect(np.nanmean(np.vstack(vs), axis=0), 3, id=f'{cn}_{start}_family_mean', family=f'fam_{cn}_start',
                                   start=start, target_family='equal-weight mean', contrast=cn, pairs='all'))
    for key, a in sorted(raw.items()):                           # descriptive levels of every arm x family
        for fam in FAM.FAMILIES:
            c = cell(key, fam)
            if c.t:
                lev.append(effect(c.series(seeds), None, arm=key, family=fam))
    cd = pd.DataFrame(cells or [{'start': '', 'family': ''}])
    agg = []
    if len(cells):
        for label, sub in (('main 14 cells (own, deg)', cd[cd.main_matrix == 1]), ('all 21 learning cells', cd),
                           ('auxiliary: informative cells only (W-greedy - random CI low > 0)', cd[cd.informative == 1])):
            agg.append({'set': label, 'n_cells': len(sub), 'order_holds_nominal': int(sub.order_nominal.sum()),
                        'order_holds_bonferroni': int(sub.order_bonferroni.sum()), 'n_floor': int(sub.floor.sum()),
                        'n_ceiling': int(sub.ceiling.sum())})
    def gather(kind, suffix):
        fs = [pd.read_csv(Path(root) / (e['prefix'] + suffix)) for e in reg['entries'] if e['kind'] == kind]
        return pd.concat(fs, ignore_index=True) if fs else pd.DataFrame()
    desc, wit, cert = gather('describe', '_describe.csv'), gather('witness', '_bands.csv'), gather('cert', '_cert.csv')
    ledger = []
    if len(desc):
        num = [c for c in desc.columns if c not in ('start', 'family', 'seed') and pd.api.types.is_numeric_dtype(desc[c])
               and not c.startswith(('S4_', 'CODE'))]
        ledger = desc.groupby(['start', 'family'])[num].mean().reset_index()
        if len(wit):
            w = wit.groupby(['start', 'family', 'band']).witness_found.mean().unstack('band').add_prefix('witness_').reset_index()
            ledger = ledger.merge(w, how='left', on=['start', 'family'])
        if len(cert):
            c = cert.groupby('family')[['fire_weak', 'fire_strong']].sum().add_prefix('cert_').reset_index()
            ledger = ledger.merge(c, how='left', on='family')
        tf = Path(root) / (C.ROOT + '_tdim_tdim.csv')
        if tf.exists():
            t = pd.read_csv(tf).rename(columns={'set': 'family'})[['family', 'participation_ratio', 'eff_dim_90']]
            ledger = ledger.merge(t, how='left', on='family')
    tables = {'contrasts': pd.DataFrame(rows), 'levels': pd.DataFrame(lev or [{'arm': ''}]), 'cells': cd,
              'aggregate': pd.DataFrame(agg or [{'set': ''}]),
              'ledger': ledger if len(ledger) else pd.DataFrame([{'start': '', 'family': ''}])}
    return tables, {'flags': flags, 'verdict': verdict, 'excluded': reg.get('excluded', [])}


# ───────────────────────────── cost ─────────────────────────────
def an_cost(reg, root):
    seeds = list(range(20)); GK = (1, 2, 3, 4, 6, 8)
    T = {}
    for e in reg['entries']:
        if e['kind'] == 'cost' and '_rep2_' not in e['prefix'] and not e['conditional']:
            T[e['seed']] = pd.read_csv(Path(root) / (e['prefix'] + '_targets.csv'), low_memory=False).query('g0_connected == 1')
    seeds = [s for s in seeds if s in T]
    def rate(d):
        return float(100 * (d[HIT].to_numpy() >= 0).mean(axis=0).mean())
    def cut(d, B):
        ho = d[[f'hit_oracle_{b}' for b in BANDS]].to_numpy()
        return float(100 * np.mean([RA.truncation(ho[:, j], B).mean() for j in range(ho.shape[1])]))
    arms = sorted(set(T[seeds[0]].arm)) if seeds else []
    per = {a: np.array([rate(T[s][T[s].arm == a]) for s in seeds]) for a in arms}
    front = []
    for a in arms:
        d = pd.concat([T[s][T[s].arm == a] for s in seeds])
        cl, cs, cm = CB.call_columns(d)
        front.append({**effect(per[a], None, arm=a), 'calls_mean': float(cl.mean()), 'calls_state_mean': float(cs.mean()),
                      'calls_metric_equiv_mean': float(cm.mean()), 'in_call_budget_curve': int(not a.startswith('S')),
                      'cpu_s_median': float(d.cpu_s.median()), 'cpu_s_mean': float(d.cpu_s.mean())})
    budgets = [61, 121, 181, 241, 301, 361, 421, 481]
    curve = [{**effect(np.array([cut(T[s][T[s].arm == f'wgreedy{K}'], B) for s in seeds]), None, arm=f'wgreedy{K}', budget=B)}
             for K in (6, 8) for B in budgets if seeds]
    rows = []
    if seeds and 'dagger_tight' in per:
        M = np.array([[cut(T[s][T[s].arm == f'wgreedy{K}'], 61) for K in GK] for s in seeds])   # seeds x K
        dg = per['dagger_tight']; idx = idx_for(len(seeds))
        kbest = int(np.argmax(M.mean(axis=0)))
        bm = np.array([dg[i].mean() - M[i].mean(axis=0).max() for i in idx])                     # K re-chosen per resample
        e = effect(dg - M[:, kbest], 1, id='dagger_tight_minus_best_greedy_at_61_calls', family='cost_main', pairs='all',
                   K_selected=GK[kbest], note='bootstrap CI re-selects K in every resample')
        e['mean'] = float(dg.mean() - M.mean(axis=0).max()); e['ci_lo'], e['ci_hi'] = (float(x) for x in np.quantile(bm, [.025, .975]))
        rows.append(e)
        for K in (1, 2, 3, 4):
            rows.append(effect(dg - per[f'wgreedy{K}'], None, id=f'dagger_tight_minus_wgreedy_K{K}', family='cost_descriptive'))
        c6 = [float(np.mean([cut(T[s][T[s].arm == 'wgreedy6'], B) for s in seeds])) for B in range(1, 422)]
        tr = []
        for s in seeds:
            f = Path(root) / f'{S1}_a2train_dagger_tight_seed{s}_timing.csv'
            if f.exists():
                t = pd.read_csv(f); tr.append(float(t.oracle_calls.sum()))
        be = RA.break_even(float(np.mean(tr)) if tr else np.nan, 61, float(dg.mean()), list(range(1, 422)),
                           list(np.maximum.accumulate(c6)))
        breakeven = pd.DataFrame([{'version': 'calls', **be}])
    else:
        breakeven = pd.DataFrame([{'version': 'calls', 'status': 'inputs absent'}])
    rep = []
    for e in reg['entries']:
        if e['kind'] == 'cost' and '_rep2_' in e['prefix'] and e['seed'] in T:
            d2 = pd.read_csv(Path(root) / (e['prefix'] + '_targets.csv'), low_memory=False).query('g0_connected == 1')
            for a in arms:
                c1, c2 = T[e['seed']][T[e['seed']].arm == a].cpu_s.mean(), d2[d2.arm == a].cpu_s.mean()
                rep.append({'seed': e['seed'], 'arm': a, 'cpu_s_run1': c1, 'cpu_s_run2': c2, 'ratio': c2 / c1 if c1 else np.nan})
    sv = load_arms(reg, root)
    for k, a in sorted(sv.items()):
        front.append({**effect(a.series(seeds), None, arm=k), 'calls_mean': float(pd.concat(a.t.values()).oracle_total.mean()),
                      'calls_state_mean': float(pd.concat(a.t.values()).oracle_total.mean()), 'in_call_budget_curve': 0,
                      'cpu_s_median': float(pd.concat(a.t.values()).cpu_s.median()), 'cpu_s_mean': float(pd.concat(a.t.values()).cpu_s.mean())})
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'cost_frontier': pd.DataFrame(front or [{'arm': ''}]),
            'greedy_curve': pd.DataFrame(curve or [{'arm': ''}]), 'breakeven': breakeven,
            'cpu_repeat': pd.DataFrame(rep or [{'seed': -1}])}, {}


# ───────────────────────────── head / tdim / rean ─────────────────────────────
def an_head(reg, root):
    seeds = list(range(20))
    arms = load_arms(reg, root)
    conn = connected_ids(arms['S4p'])
    s4 = control('S4', ONE_CONTROL['S4'], seeds, root, conn); wg = control('wgreedy_K6', ONE_CONTROL['wgreedy'], seeds, root, conn)
    rows = contrast(arms['S4p'], s4, seeds, None, 'S4p_minus_S4', 'head_exploratory') + \
        contrast(wg, arms['S4p'], seeds, None, 'wgreedy_minus_S4p', 'head_exploratory')
    for r in rows:
        r['multiplicity'] = 'none (exploratory, post-hoc design)'
    return {'contrasts': pd.DataFrame(rows), 'levels': levels({'S4p': arms['S4p'], 'S4': s4, 'wgreedy_K6': wg}, seeds)}, \
        {'label': 'exploratory (post-hoc design); R10 (ratio head) is in the rean bundle'}


def an_passthrough(reg, root):
    rows = [{'id': e['prefix'], 'family': 'none (descriptive)', 'kind': e['kind'], 'sha256': e['sha256']} for e in reg['entries']]
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}])}, {}


def check_banks(reg, root):
    """All arms of a cell read the same eval bank (per seed); `fam` targets are identical across constructions."""
    eb, td = {}, {}
    for e in reg['entries']:
        if e['kind'] != 'arm':
            continue
        cfg = C.read_manifest(Path(root) / (e['prefix'] + '_bundle.json'))[1].get('config', {})
        key = (e.get('start') or 'bench', e['seed'], cfg.get('oracle', ''), tuple(cfg.get('families') or ()),
               len(cfg.get('eval_bank', [])))
        if eb.setdefault(key, cfg.get('eval_bank')) != cfg.get('eval_bank'):
            raise RuntimeError(f'{e["prefix"]}: eval bank differs from another arm of the same cell / seed {key[:2]}')
        if cfg.get('eval_target_digests') and e.get('start') != 'wsp':
            k2 = (e['seed'], tuple(cfg.get('families') or ()))
            if td.setdefault(k2, cfg['eval_target_digests']) != cfg['eval_target_digests']:
                raise RuntimeError(f'{e["prefix"]}: evaluation targets differ across start constructions')
    return len(eb)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('experiment', choices=['gen', 'orc', 'bud', 'lab', 'fam', 'cost', 'head', 'tdim', 'rean'])
    ap.add_argument('--registry', required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--root', default='.'); ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--no-validate', action='store_true', help='tests only')
    a = ap.parse_args(argv)
    C.init('dense-csrell' if a.experiment in ('fam', 'tdim') else 'dense', 'one')
    reg = json.loads(Path(a.registry).read_text())
    if reg['experiment'] != a.experiment:
        raise ValueError('registry belongs to another experiment')
    config = {'experiment': a.experiment, 'registry_sha256': P.file_sha256(a.registry),
              'analysis_py_sha256': C.file_digest(__file__), 'n_boot': C.N_BOOT, 'boot_seed': C.BOOT_SEED}
    if C.preflight(a.out_prefix, 'mlj_s4_analysis', config):
        return
    st = selftest(a.root)
    if not a.no_validate:
        for e in reg['entries'] + reg.get('excluded', []):
            bp = Path(a.root) / (e['prefix'] + ('_excluded' if e.get('excluded') else '') + '_bundle.json')
            if P.file_sha256(bp) != e['sha256']:
                raise ValueError(f'{bp.name}: changed since the registry was written')
            if e['kind'] != 'lab' and (a.experiment != 'orc' or e['kind'] != 'arm'):
                C.validate_bundle(bp, links=False)
            # eval / train disjointness and one eval bank per (cell, seed)
            cfg = C.read_manifest(bp)[1].get('config', {}) if e['kind'] == 'arm' and not e.get('excluded') else {}
            if set(cfg.get('eval_bank', [])) & set(cfg.get('train_bank', [])):
                raise RuntimeError(f'{bp.name}: evaluation target in the training set')
    if not a.no_validate:
        check_banks(reg, a.root)
    fn = {'gen': an_gen, 'orc': an_orc, 'bud': an_bud, 'fam': an_fam, 'cost': an_cost, 'head': an_head,
          'tdim': an_passthrough, 'rean': an_passthrough}.get(a.experiment)
    tables, meta = an_lab(reg, a.root, a.bank_dir) if a.experiment == 'lab' else fn(reg, a.root)
    gone = ([{'id': f['id'], 'prefix': f['prefix'], 'seed': f.get('seed'), 'arm': f.get('arm'), 'status': 'failed',
              'reason': f.get('failed', '')} for f in reg.get('failed_jobs', [])]
            + [{'id': m['id'], 'prefix': m['prefix'], 'seed': m.get('seed'), 'arm': m.get('arm'), 'status': 'missing',
                'reason': 'bundle absent'} for m in reg.get('missing', [])])
    tables['missing_jobs'] = pd.DataFrame(gone or [{'id': '', 'prefix': '', 'seed': -1, 'arm': '', 'status': 'none',
                                                    'reason': 'complete'}])
    C.write_artifacts(a.out_prefix, 'mlj_s4_analysis', config, tables, extra_files=[Path(a.registry)],
                      metadata={**meta, 'selftest': st, 'n_entries': len(reg['entries']),
                                'n_excluded': len(reg.get('excluded', [])), 'missing': reg.get('missing', []),
                                'failed_jobs': reg.get('failed_jobs', []), 'subset': bool(reg.get('subset')),
                                'subset_note': reg.get('note', '')})


if __name__ == '__main__':
    main()
