"""Stage 2 effect estimation (plan v2 §5; author decisions 2026-11-11).

The pre-registered/confirmatory framing and the δ = 5 pp four-way verdicts are ABOLISHED for Stage 2. Every analysis
reports effects only, never decision labels:
  * per seed, the 12-band EQUAL-WEIGHT mean satisfaction (bands are never independent samples) — or the stated
    band-set mean — of the paired difference;
  * estimate = mean over seeds; seed-level paired percentile bootstrap 95% CI (10,000 resamples of seeds);
  * paired t 95% CI as a cross-check; number of seeds with a positive / negative / zero difference;
  * where several comparisons answer ONE question (a declared group of size m), Bonferroni-adjusted CIs
    (bootstrap and t at level 1 − 0.05/m) as ADDITIONAL columns;
  * per-band curves (band-wise paired differences with the same statistics; Bonferroni group = all bands of all
    curves that answer one question: B2 2 variants × 12 bands = 24, otherwise 12 per curve).
Module digest (review M1): analysis.py is OUTSIDE the producer digest; every analysis bundle records
`analysis_module_sha256` in its config, so an analysis fix never invalidates production bundles.
Populations: only targets whose stored G0 is connected (registry `eligible_targets`, built with
mlj_stage2.splits.load_eligible). Satisfaction is recomputed from the per-target first-hit columns restricted to the
eligible ids, so Stage 1 arms evaluated on all 20 targets are compared on exactly the same targets.
Only complete, validated bundles from an explicit registry are accepted (no available-case fallback).

Questions / groups:
  C1: Dlocal=(S2−S0)/2, Dglobal=(S4−S2)/2, Dglobal−Dlocal (m=1 each); global arms S3_x−S2, x∈{ell,Q,lam} (m=3);
      S1−S0, S2−S1 (m=2); positive control W-greedy − S4, S4 − S0 (m=1); arm levels; curves.
  B2: band-wise curves value_x − random (x ∈ {none, fiedler}); per variant: 12-band mean (m=2 over variants),
      window set {u0.5,u0.4,u0.35} (m=2), loose end {u1.0,u0.8} and tight end {u0.15,u0.1} (m=4), mid−loose and
      mid−tight (m=4); peak-location bootstrap distribution; joint sign-flip max-stat p over 2×12 cells as ONE
      descriptive statistic (no pass/fail).
  A5: PPO-real − legacy PPO, PPO-real − random, W-greedy − PPO-real (m=3); curves; training cost table; REQUIRED
      PPO diagnostics per run (clip fraction, approx KL, ratio range, value loss; `ppo_diag`) and by
      (epoch, minibatch) (`ppo_epochs`).
  B4: per scorer/level mean of per-seed diagnostics with bootstrap and t 95% CIs.

CLI (from direction5):  python -m mlj_stage2.analysis c1 --registry results/mlj_s2_r_mlj_s2_c1_registry.json \
                            --out-prefix results/mlj_s2_r_mlj_s2_c1_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from mlj_stage2 import common as C
from mlj_stage2 import splits as SP

P = C.P
BANDS = list(P.BANDS)
WINDOW_SET = ('u0.5', 'u0.4', 'u0.35')
LOOSE_SET = ('u1.0', 'u0.8')
TIGHT_SET = ('u0.15', 'u0.1')
C1_ARMS = ('S0', 'S1', 'S2', 'S3_ell', 'S3_Q', 'S3_lam', 'S4')
B2_VARIANTS = ('value_none', 'value_fiedler')
N_BOOT = 10000
BOOT_SEED = 20261111

# (id, weights over arms, band set or None = all 12, question group, group size m)
C1_CONTRASTS = (
    ('C1_Dlocal', {'S2': 0.5, 'S0': -0.5}, None, 'local_increment', 1),
    ('C1_Dglobal', {'S4': 0.5, 'S2': -0.5}, None, 'global_increment', 1),
    ('C1_Dglobal_minus_Dlocal', {'S4': 0.5, 'S2': -1.0, 'S0': 0.5}, None, 'global_vs_local', 1),
    ('C1_S3_ell_minus_S2', {'S3_ell': 1.0, 'S2': -1.0}, None, 'single_global_metric', 3),
    ('C1_S3_Q_minus_S2', {'S3_Q': 1.0, 'S2': -1.0}, None, 'single_global_metric', 3),
    ('C1_S3_lam_minus_S2', {'S3_lam': 1.0, 'S2': -1.0}, None, 'single_global_metric', 3),
    ('C1_S1_minus_S0', {'S1': 1.0, 'S0': -1.0}, None, 'local_steps', 2),
    ('C1_S2_minus_S1', {'S2': 1.0, 'S1': -1.0}, None, 'local_steps', 2),
    ('C1_Wgreedy_minus_S4', {'w_greedy': 1.0, 'S4': -1.0}, None, 'positive_control_recovery', 1),
    ('C1_S4_minus_S0', {'S4': 1.0, 'S0': -1.0}, None, 'full_information_gain', 1),
)
C1_CURVES = (('S2_minus_S0', {'S2': 1.0, 'S0': -1.0}), ('S4_minus_S2', {'S4': 1.0, 'S2': -1.0}),
             ('S3_ell_minus_S2', {'S3_ell': 1.0, 'S2': -1.0}), ('S3_Q_minus_S2', {'S3_Q': 1.0, 'S2': -1.0}),
             ('S3_lam_minus_S2', {'S3_lam': 1.0, 'S2': -1.0}), ('Wgreedy_minus_S4', {'w_greedy': 1.0, 'S4': -1.0}))
A5_CONTRASTS = (('A5_real_minus_legacy_ppo', {'ppo_real': 1.0, 'ppo_legacy': -1.0}),
                ('A5_real_minus_random', {'ppo_real': 1.0, 'random': -1.0}),
                ('A5_Wgreedy_minus_real', {'w_greedy_k6': 1.0, 'ppo_real': -1.0}))


# ───────────────────────────── statistics (no decision labels) ─────────────────────────────
def _boot(v, alpha, n_boot, rng_seed):
    rng = np.random.default_rng(rng_seed)
    draws = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return [float(x) for x in np.quantile(draws, [alpha / 2, 1 - alpha / 2])]


def _t(v, alpha):
    n = len(v); sd = float(np.std(v, ddof=1))
    if sd == 0:
        return [float(v.mean())] * 2
    h = float(stats.t.ppf(1 - alpha / 2, n - 1)) * sd / np.sqrt(n)
    return [float(v.mean() - h), float(v.mean() + h)]


def effect(per_seed, m=1, n_boot=N_BOOT, rng_seed=BOOT_SEED):
    """Mean over seeds with bootstrap and paired-t 95% CIs, seed sign counts, and Bonferroni (m) CIs if m > 1."""
    v = np.asarray(per_seed, float)
    if v.ndim != 1 or len(v) < 2 or not np.isfinite(v).all() or m < 1:
        raise ValueError('effect needs >= 2 finite per-seed values and m >= 1')
    bl, bh = _boot(v, 0.05, n_boot, rng_seed); tl, th = _t(v, 0.05)
    out = {'estimate': float(v.mean()), 'boot95_low': bl, 'boot95_high': bh, 't95_low': tl, 't95_high': th,
           'sd_seed': float(np.std(v, ddof=1)), 'n_seeds': len(v), 'n_pos': int((v > 0).sum()),
           'n_neg': int((v < 0).sum()), 'n_zero': int((v == 0).sum()), 'group_m': int(m), 'n_boot': n_boot}
    if m > 1:
        a = 0.05 / m
        out['boot_bonf_low'], out['boot_bonf_high'] = _boot(v, a, n_boot, rng_seed)
        out['t_bonf_low'], out['t_bonf_high'] = _t(v, a)
    else:
        out.update(boot_bonf_low=np.nan, boot_bonf_high=np.nan, t_bonf_low=np.nan, t_bonf_high=np.nan)
    return out


def combo(mats, w, bands=None):
    """Per-seed weighted contrast of arm matrices (seeds × 12) averaged over `bands` (default all 12)."""
    cols = [BANDS.index(b) for b in (bands or BANDS)]
    return sum(c * mats[arm][:, cols].mean(axis=1) for arm, c in w.items())


def _seed_for(cid):
    return BOOT_SEED + sum(map(ord, cid))


def contrast_rows(mats, specs, experiment):
    return [{'experiment': experiment, 'id': cid, 'unit': 'pp', 'weights': json.dumps(w),
             'bands': ','.join(bands or ['all12']), 'group': g,
             **effect(combo(mats, w, bands), m, rng_seed=_seed_for(cid))} for cid, w, bands, g, m in specs]


def curve_rows(mats, curves, experiment, joint_group=None):
    """Band-wise curves. joint_group: one Bonferroni group over ALL bands of ALL curves (m = 12 × #curves);
    otherwise each curve is its own group (m = 12)."""
    out = []
    m = 12 * len(curves) if joint_group else 12
    for cid, w in curves:
        for b in BANDS:
            out.append({'experiment': experiment, 'curve': cid, 'band': b, 'unit': 'pp', 'weights': json.dumps(w),
                        'group': joint_group or cid, **effect(combo(mats, w, [b]), m, rng_seed=_seed_for(cid + b))})
    return out


def level_rows(mats, experiment):
    return [{'experiment': experiment, 'arm': arm, 'band': b, 'mean_sat_pp': float(m[:, i].mean())}
            for arm, m in mats.items() for i, b in enumerate(BANDS)] + \
           [{'experiment': experiment, 'arm': arm, 'band': 'mean12', 'mean_sat_pp': float(m.mean())}
            for arm, m in mats.items()]


# ───────────────────────────── registry loading ─────────────────────────────
def _resolve(reg_path, p):
    p = Path(p)
    return p if p.is_absolute() else Path(reg_path).parent / p


def load_arm(path, seed, eligible, expect, eval_ctx):
    """Validate one bundle (Stage 2 or Stage 1); satisfaction per band recomputed on the ELIGIBLE targets."""
    path = Path(path); kind = json.loads(path.read_text()).get('kind', '')
    b = C.validate_bundle(path) if kind.startswith('mlj_s2_') else C.external_bundle(path)
    if b['kind'] not in expect['kinds']:
        raise ValueError(f'{path.name}: kind {b["kind"]} not in {sorted(expect["kinds"])}')
    pre = str(path)[:-len('_bundle.json')]
    bands = pd.read_csv(pre + '_bands.csv'); targets = pd.read_csv(pre + '_targets.csv')
    for col, val in expect.get('columns', {}).items():
        if col not in bands or set(bands[col].astype(str)) != {str(val)}:
            raise ValueError(f'{path.name}: {col} != {val}')
    if set(bands.seed.astype(int)) != {seed} or (targets.seed.astype(int) != seed).any():
        raise ValueError(f'{path.name}: seed mismatch')
    tcol = 'eval_T' if 'eval_T' in bands else 'T'
    ctx = {'eval_T': int(bands[tcol].iloc[0]), 'conn': str(bands.conn.iloc[0]), 'rng': str(bands.rng.iloc[0]),
           'eps_profile': str(bands.eps_profile.iloc[0])}
    if ctx != eval_ctx:
        raise ValueError(f'{path.name}: evaluation context {ctx} != declared {eval_ctx}')
    ids = [C.int_strict(x, 'target_id') for x in targets.target_id]
    if len(set(ids)) != len(ids) or not set(eligible) <= set(ids):
        raise ValueError(f'{path.name}: eligible targets missing or duplicated')
    if kind.startswith('mlj_s2_') and set(ids) != set(eligible):
        raise ValueError(f'{path.name}: Stage 2 arm evaluated a target outside the eligible population')
    t = targets.set_index('target_id').loc[sorted(eligible)]
    rates = np.array([100.0 * float((t[f'hit_{bd}'].astype(float) >= 0).mean()) for bd in BANDS])
    ident = {int(i): (str(r.entry_digest), str(r.g0_sha1)) for i, r in t.iterrows()}
    return rates, ident, pd.read_csv(pre + '_timing.csv')


def load_registry(path, spec):
    """registry: expected_seeds, eligible_targets{seed:[ids]}, evaluation{eval_T,conn,rng,eps_profile},
    arms{arm:{seed:path}}. Exact arm set, every seed of every arm, paired target identities."""
    reg = json.loads(Path(path).read_text())
    seeds = reg.get('expected_seeds')
    if not isinstance(seeds, list) or len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError('registry needs >= 2 unique expected_seeds')
    if set(reg.get('arms', {})) != set(spec):
        raise ValueError(f'registry arms must be exactly {sorted(spec)}')
    elig = reg.get('eligible_targets', {})
    if set(elig) != {str(s) for s in seeds} or any(not v for v in elig.values()):
        raise ValueError('registry must list non-empty eligible_targets for every seed')
    ctx = reg.get('evaluation')
    if not isinstance(ctx, dict) or set(ctx) != {'eval_T', 'conn', 'rng', 'eps_profile'}:
        raise ValueError('registry must declare evaluation {eval_T, conn, rng, eps_profile}')
    mats, idents, timings, bundles = {}, {}, {}, []
    for arm, exp in spec.items():
        mapping = reg['arms'][arm]
        if set(mapping) != {str(s) for s in seeds}:
            raise ValueError(f'arm {arm}: explicit bundle for every seed required')
        rows = []
        for s in seeds:
            bp = _resolve(path, mapping[str(s)])
            rates, ident, timing = load_arm(bp, s, elig[str(s)], exp, ctx)
            if s in idents and idents[s] != ident:
                raise ValueError(f'paired target/G0 identity mismatch: seed {s}, arm {arm}')
            idents[s] = ident; rows.append(rates); timings[(arm, s)] = timing; bundles.append(bp)
        mats[arm] = np.vstack(rows)
    return reg, mats, timings, bundles


def c1_spec(K):
    sp = {arm: {'kinds': {'mlj_s2_c1_arm'}, 'columns': {'arm': arm, 'K': K}} for arm in C1_ARMS}
    sp['w_greedy'] = {'kinds': {'mlj_s2_cell'}, 'columns': {'method': 'greedy', 'score': 'W', 'K': K}}
    return sp


def b2_spec(K):
    sp = {'random': {'kinds': {'mlj_s2_cell'}, 'columns': {'method': 'random', 'eval_split': 'b2eval'}}}
    sp.update({v: {'kinds': {'mlj_s2_cell'}, 'columns': {'method': v, 'K': K, 'eval_split': 'b2eval'}}
               for v in B2_VARIANTS})
    return sp


def a5_spec():
    return {'ppo_real': {'kinds': {'mlj_s2_a5_train'}, 'columns': {'method': 'ppo_real', 'role': 'final'}},
            'ppo_legacy': {'kinds': {'mlj_s1_b1', 'mlj_uni'}, 'columns': {'method': 'ppo'}},
            'random': {'kinds': {'mlj_s1_b1', 'mlj_uni'}, 'columns': {'method': 'random'}},
            'w_greedy_k6': {'kinds': {'mlj_s1_matched', 'mlj_s1_b1'}, 'columns': {'method': 'greedy', 'score': 'W', 'K': 6}}}


# ───────────────────────────── experiments ─────────────────────────────
def analyze_c1(mats):
    return (pd.DataFrame(contrast_rows(mats, C1_CONTRASTS, 'C1')), pd.DataFrame(curve_rows(mats, C1_CURVES, 'C1')),
            pd.DataFrame(level_rows(mats, 'C1')))


def sign_flip_maxstat(J, n_mc=200000, rng_seed=BOOT_SEED, exact_max=20):
    """DESCRIPTIVE statistic: share of sign flips whose max_j mean_s(ε_s J_sj) >= the observed max (exchangeable
    signs under symmetry). Exact enumeration for n <= exact_max (identity included), else Monte Carlo + identity."""
    J = np.asarray(J, float); n = J.shape[0]; obs = float(J.mean(0).max())
    if n <= exact_max:
        ge = total = 0
        for start in range(0, 2 ** n, 1 << 14):
            codes = np.arange(start, min(2 ** n, start + (1 << 14)))
            signs = 1 - 2 * ((codes[:, None] >> np.arange(n)[None, :]) & 1)
            ge += int(np.count_nonzero((signs @ J / n).max(axis=1) >= obs - 1e-12)); total += len(codes)
        return obs, ge / total, 'exact', total
    rng = np.random.default_rng(rng_seed)
    stat = (rng.choice([-1.0, 1.0], size=(n_mc, n)) @ J / n).max(axis=1)
    return obs, (1 + int(np.count_nonzero(stat >= obs - 1e-12))) / (n_mc + 1), 'monte_carlo', n_mc + 1


def peak_distribution(D, n_boot=N_BOOT, rng_seed=BOOT_SEED):
    n = D.shape[0]; rng = np.random.default_rng(rng_seed); credit = np.zeros(D.shape[1])
    for idx in rng.integers(0, n, size=(n_boot, n)):
        m = D[idx].mean(0); top = np.flatnonzero(m == m.max()); credit[top] += 1.0 / len(top)
    return credit / n_boot


def b2_specs():
    out = []
    for v in B2_VARIANTS:
        w = {v: 1.0, 'random': -1.0}
        out += [(f'B2_{v}_mean12', w, None, 'mean12_by_variant', 2),
                (f'B2_{v}_window', w, list(WINDOW_SET), 'window_set', 2),
                (f'B2_{v}_loose_end', w, list(LOOSE_SET), 'end_bands', 4),
                (f'B2_{v}_tight_end', w, list(TIGHT_SET), 'end_bands', 4)]
    return out


def analyze_b2(mats):
    rows = contrast_rows(mats, b2_specs(), 'B2')
    for v in B2_VARIANTS:                                       # window minus end contrasts (one question, m = 4)
        w = {v: 1.0, 'random': -1.0}
        mid = combo(mats, w, list(WINDOW_SET))
        for end, bs in (('loose', LOOSE_SET), ('tight', TIGHT_SET)):
            cid = f'B2_{v}_window_minus_{end}'
            rows.append({'experiment': 'B2', 'id': cid, 'unit': 'pp', 'weights': json.dumps(w), 'bands': 'window-' + end,
                         'group': 'window_vs_ends', **effect(mid - combo(mats, w, list(bs)), 4, rng_seed=_seed_for(cid))})
    curves = curve_rows(mats, [(f'{v}_minus_random', {v: 1.0, 'random': -1.0}) for v in B2_VARIANTS], 'B2',
                        joint_group='b2_value_minus_random_bands')                       # m = 2 × 12 = 24
    J = np.hstack([mats[v] - mats['random'] for v in B2_VARIANTS])
    obs, p, how, nnull = sign_flip_maxstat(J)
    desc = [{'statistic': 'joint_maxstat_signflip', 'value_pp': obs, 'share_ge_observed': p, 'method': how,
             'n_null': nnull, 'cell': f'{B2_VARIANTS[int(np.argmax(J.mean(0))) // 12]}@'
                                  f'{BANDS[int(np.argmax(J.mean(0))) % 12]}',
             'note': 'descriptive only; not a pass/fail criterion'}]
    for v in B2_VARIANTS:
        pk = peak_distribution(mats[v] - mats['random'])
        desc.append({'statistic': f'peak_location_{v}', 'cell': BANDS[int(np.argmax(pk))],
                     **{f'p_peak_{b}': float(x) for b, x in zip(BANDS, pk)},
                     'note': 'bootstrap share of argmax band (ties share credit)'})
    return pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame(desc), pd.DataFrame(level_rows(mats, 'B2'))


def analyze_a5(mats, timings):
    specs = [(cid, w, None, 'ppo_comparisons', 3) for cid, w in A5_CONTRASTS]
    cost = []
    for (arm, s), t in timings.items():
        for r in t.to_dict('records'):
            cost.append({'arm': arm, 'seed': s, **{k: r.get(k) for k in (
                'phase', 'wall_s', 'cpu_s', 'oracle_calls', 'wall_s_method_total', 'cpu_s_method_total',
                'oracle_calls_method_total', 'env_steps', 'grad_updates') if k in r}})
    return (pd.DataFrame(contrast_rows(mats, specs, 'A5')), pd.DataFrame(curve_rows(mats, A5_CONTRASTS, 'A5')),
            pd.DataFrame(cost))


def ppo_diagnostics(reg_path, reg):
    """REQUIRED A5 output (review M3): per final run the `_ppo_log.csv` summary, and the (epoch, minibatch) table."""
    from mlj_stage2 import a5_ppo as A5
    diag, epochs = [], []
    for s in reg['expected_seeds']:
        bp = _resolve(reg_path, reg['arms']['ppo_real'][str(s)])
        log = pd.read_csv(str(bp)[:-len('_bundle.json')] + '_ppo_log.csv')
        diag.append({'seed': s, **A5.ppo_summary(log)})
        epochs.append(A5.ppo_epoch_table(log).assign(seed=s))
    d = pd.DataFrame(diag)
    pooled = {'seed': 'all', **{c: float(d[c].mean()) for c in d.columns if c != 'seed'}}
    return pd.concat([d, pd.DataFrame([pooled])], ignore_index=True), pd.concat(epochs, ignore_index=True)


B4_PAIR_METRICS = ('collided_frac', 'p_collided_given_distinct', 'p_distinct_given_collided', 'base_rate_distinct',
                   'collided_and_distinct_frac')
B4_TRANSITIONS = ('distinct_coincident_at_raw_receptive_frac', 'distinct_separated_raw_receptive_collided_pre_head_frac',
                  'distinct_separated_pre_head_tied_output_frac', 'distinct_coincident_at_raw_endpoint_frac')


def analyze_b4(bundles):
    """Per scorer: seed means with CIs of the test-split diagnostics at the criterion threshold and the main true gap
    (sensitivity rows stay in the per-seed bundles), of the transition shares and of the ranking metrics."""
    frames = {'pairs': [], 'transitions': [], 'ranking': []}
    for bp in bundles:
        C.validate_bundle(bp, 'mlj_s2_b4'); pre = str(bp)[:-len('_bundle.json')]
        for t in frames:
            frames[t].append(pd.read_csv(f'{pre}_{t}.csv'))
    pairs = pd.concat(frames['pairs']); tr = pd.concat(frames['transitions']); rank = pd.concat(frames['ranking'])
    rows = []
    main = pairs[(pairs.split == 'test') & (pairs.threshold == 'criterion') & (pairs.true_gap == pairs.main_gap)]
    for (sc, lv), g in main.groupby(['scorer', 'level']):
        for col in B4_PAIR_METRICS:
            v = g[col].dropna().to_numpy()
            if len(v) >= 2:
                rows.append({'experiment': 'B4', 'id': f'B4_{sc}_{lv}_{col}', 'scorer': sc, 'level': lv, 'metric': col,
                             'unit': 'percent', **effect(v * 100, 1, rng_seed=_seed_for(sc + lv + col))})
    for sc, g in tr[tr.split == 'test'].groupby('scorer'):
        for col in B4_TRANSITIONS:
            v = g[col].dropna().to_numpy()
            if len(v) >= 2:
                rows.append({'experiment': 'B4', 'id': f'B4_{sc}_{col}', 'scorer': sc, 'level': 'transition',
                             'metric': col, 'unit': 'percent', **effect(v * 100, 1, rng_seed=_seed_for(sc + col))})
    for sc, g in rank[(rank.split == 'test') & (rank.source == 'all')].groupby('scorer'):
        for col in ('pair_acc', 'top1', 'regret_W'):
            v = g[col].dropna().to_numpy()
            if len(v) >= 2:
                k = 1 if col == 'regret_W' else 100
                rows.append({'experiment': 'B4', 'id': f'B4_{sc}_{col}', 'scorer': sc, 'level': 'output', 'metric': col,
                             'unit': 'TOL units' if col == 'regret_W' else 'percent',
                             **effect(v * k, 1, rng_seed=_seed_for(sc + col))})
    return pd.DataFrame(rows)


# ───────────────────────────── CLI ─────────────────────────────
def _write(a, tables, inputs, meta, kind='mlj_s2_analysis'):
    config = {k: str(v) for k, v in vars(a).items() if k != 'func'}
    config['analysis_module_sha256'] = C.file_digest(__file__)       # review M1: own digest, not the producer digest
    if C.preflight(a.out_prefix, kind, config):
        return
    C.write_artifacts(a.out_prefix, kind, config, tables,
                      extra_files=list(dict.fromkeys(Path(x) for x in inputs)),
                      metadata={**meta, 'reporting': 'effects + bootstrap/t 95% CIs + Bonferroni columns; no verdicts'})


def cmd_c1(a):
    reg, mats, _, bundles = load_registry(a.registry, c1_spec(a.K))
    con, cur, lev = analyze_c1(mats)
    _write(a, {'contrasts': con, 'curves': cur, 'levels': lev}, [a.registry, *bundles],
           {'experiment': 'C1', 'seeds': reg['expected_seeds']})


def cmd_b2(a):
    _, side = SP.load_registry_bundle(a.seed_registry)
    reg, mats, _, bundles = load_registry(a.registry, b2_spec(a.K))
    if not a.smoke and sorted(reg['expected_seeds']) != sorted(side['b2_seeds']):
        raise ValueError('B2 registry seeds differ from the fixed seed registry')
    con, cur, desc, lev = analyze_b2(mats)
    _write(a, {'contrasts': con, 'curves': cur, 'descriptive': desc, 'levels': lev},
           [a.registry, a.seed_registry, *bundles], {'experiment': 'B2', 'seeds': reg['expected_seeds']})


def cmd_a5(a):
    reg, mats, timings, bundles = load_registry(a.registry, a5_spec())
    con, cur, cost = analyze_a5(mats, timings)
    diag, epochs = ppo_diagnostics(a.registry, reg)
    _write(a, {'contrasts': con, 'curves': cur, 'costs': cost, 'ppo_diag': diag, 'ppo_epochs': epochs,
               'levels': pd.DataFrame(level_rows(mats, 'A5'))},
           [a.registry, *bundles], {'experiment': 'A5'}, kind='mlj_s2_analysis_a5')


def cmd_b4(a):
    reg = json.loads(Path(a.registry).read_text())
    if set(reg['bundles']) != {str(s) for s in reg['expected_seeds']}:
        raise ValueError('B4 registry must list exactly one bundle per expected seed')
    bundles = [_resolve(a.registry, reg['bundles'][str(s)]) for s in reg['expected_seeds']]
    _write(a, {'contrasts': analyze_b4(bundles)}, [a.registry, *bundles], {'experiment': 'B4'})


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name, fn in (('c1', cmd_c1), ('b2', cmd_b2), ('a5', cmd_a5), ('b4', cmd_b4)):
        s = sub.add_parser(name); s.add_argument('--out-prefix', required=True); s.add_argument('--smoke', action='store_true')
        s.add_argument('--registry', required=True)
        if name in ('c1', 'b2'):
            s.add_argument('--K', type=int, default=6)
        if name == 'b2':
            s.add_argument('--seed-registry', required=True)
        s.set_defaults(func=fn)
    return ap


def main(argv=None):
    C.init_dense()                     # Stage 1 lesson: analysis entry points must install the dense oracle first
    a = build_parser().parse_args(argv)
    C.check_prefix(a.out_prefix, a.smoke)
    a.func(a)


if __name__ == '__main__':
    main()
