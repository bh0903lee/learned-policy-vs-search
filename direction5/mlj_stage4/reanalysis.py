"""`rean`: re-analyses of STORED benchmark-cell results (plan §2.9 R1-R6, R8, R10; statistics §2.0; cost §2.7; ratio
head §2.8). No rollout, no oracle call, no training: every number is recomputed from Stage 1 bundles and the eval bank.

CLI (from direction5):
  python -m mlj_stage4.reanalysis --items R1 R2 R3 R4 R5 R6 R8 R10 --out-prefix results/mlj_s4_r_mlj_s4_rean \
      [--results-dir results] [--bank-dir results/g0bank_r_mlj] [--seeds 0..19] [--allow-missing]

Inputs (per seed S; every bundle validated once with common.validate_any and recorded with its sha256):
  bank    <bank-dir>/g0bank_r_mlj_seed<S>_eval_dense.json   (connected, res0_at_build, target_cost.ws_p, entry_digest)
  arms    <results>/mlj_s1_r_mlj_s1_<tag>_seed<S>_{bundle.json,targets.csv[,traj.csv,cost_curve.csv,timing.csv]},
          tags in ARMS (random, value_PE, W-greedy K6/K8, tight BC/DAgger, BC, DAgger, PPO, REINFORCE)
  train   <results>/mlj_s1_r_mlj_s1_a2train_dagger_tight_seed<S>_{bundle.json,timing.csv}                       (R4)
  heads   <results>/mlj_c2_r_mlj_s1_c2_seed<S>_{bundle.json,rollout_targets.csv,rollout.csv}                    (R10)
Population: targets whose stored G0 is connected (380 over seeds 0-19), paired by (seed, target_id); the entry digest
of every result row must equal the bank entry. Per seed the statistic is the equal-weight mean over the 12 bands of the
satisfaction rate in percent, unless stated. Statistics: seed-level paired percentile bootstrap (10,000 resamples, ONE
index matrix from default_rng(20261119), nominal 95%), paired-t 95% CI, number of positive seeds. No verdict labels.

Output  <out-prefix>_{index,r1_presat,r1_bands,r1_contrasts,r1_check,r2_wmin,r2_curve,r3_curve,r3_check,r4_breakeven,
r4_inputs,r5_infer,r5_seed,r6_mdd,r8_strata,r10_heads,r10_contrasts,r10_check}.csv, manifest, bundle (kind
mlj_s4_rean; written LAST). `index`: one row per item (item, table, n_rows, description, status).
A missing input fails the run (exit 1) unless --allow-missing (the item is then recorded as missing in `index`).
Pure statistics (no file IO): boot_index, effect, presat, rate12, truncation, break_even, tercile, mdd.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from mlj_stage4 import common as C

P = C.P
KIND = 'mlj_s4_rean'
BANDS = list(P.BANDS)
U = np.array([float(b[1:]) for b in BANDS])
HIT = [f'hit_{b}' for b in BANDS]
HIT_ORACLE = [f'hit_oracle_{b}' for b in BANDS]
ITEMS = ('R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R8', 'R10')
S1 = 'mlj_s1_r_mlj_s1_{tag}_seed{seed}'
ARMS = {'random': 'b1_random', 'value_pe': 'b1_value_fiedler', 'wgreedy_k6': 'matched_greedy_W_k6',
        'wgreedy_k8': 'matched_greedy_W_k8', 'dagger_tight': 'a2eval_dagger_tight', 'bc_tight': 'a2eval_bc_tight',
        'bc': 'b1_bc', 'dagger': 'b1_dagger', 'ppo': 'b1_ppo', 'reinforce': 'b1_reinforce'}
MAIN = ('random', 'bc_tight', 'dagger_tight', 'value_pe', 'wgreedy_k6')
CONTRASTS = (('wgreedy_k6', 'value_pe'), ('wgreedy_k6', 'dagger_tight'), ('dagger_tight', 'random'),
             ('bc_tight', 'random'), ('value_pe', 'random'))
INFER_ARMS = ('bc', 'dagger', 'bc_tight', 'dagger_tight', 'ppo', 'reinforce', 'random', 'value_pe', 'wgreedy_k6')
TRAIN_TAG = 'a2train_dagger_tight'
C2_PATTERN = 'mlj_c2_r_mlj_s1_c2_seed{seed}'
HEAD_CONTRASTS = (('rel', 'rel_const'), ('rel', 'abs_clip'), ('rel_const', 'abs_noclip'))
U_GRID = np.round(np.arange(0.05, 1.5 + 1e-9, 0.05), 2)
BUDGETS = (1,) + tuple(range(31, 542, 30))          # includes 61, 121, 181, 241, 301, 361, 421, 541
LEARNER_CALLS = 61
TOL = 1e-6


class MissingInput(FileNotFoundError):
    pass


# ───────────────────────────── pure statistics (no file IO) ─────────────────────────────
@functools.lru_cache(maxsize=None)
def boot_index(n, n_boot=C.N_BOOT, seed=C.BOOT_SEED):
    """The shared resampling matrix (n_boot × n seeds) of every contrast with n seeds."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def effect(per_seed_values, idx=None):
    """Mean over seeds, percentile-bootstrap 95% CI (rows of idx = resamples), paired-t 95% CI, #positive seeds."""
    v = np.asarray(per_seed_values, float)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError('effect needs a 1-D array of finite per-seed values')
    n = len(v)
    out = {'mean': float(v.mean()) if n else np.nan, 'ci_lo': np.nan, 'ci_hi': np.nan, 't_lo': np.nan,
           't_hi': np.nan, 'n': n, 'n_pos': int((v > 0).sum())}
    if n < 2:
        return out
    idx = boot_index(n) if idx is None else np.asarray(idx)
    if idx.ndim != 2 or idx.shape[1] != n:
        raise ValueError(f'index matrix {idx.shape} does not match {n} seeds')
    out['ci_lo'], out['ci_hi'] = (float(x) for x in np.quantile(v[idx].mean(axis=1), [0.025, 0.975]))
    h = float(stats.t.ppf(0.975, n - 1)) * float(np.std(v, ddof=1)) / np.sqrt(n)
    out['t_lo'], out['t_hi'] = out['mean'] - h, out['mean'] + h
    return out


def presat(w0, u=U):
    """targets × bands: the start graph already satisfies the band (W(G0) <= u)."""
    return np.asarray(w0, float)[:, None] <= np.asarray(u, float)[None, :]


def rate12(hit, keep=None):
    """(per-band rate in percent over the kept (target, band) pairs, equal-weight mean over the bands that keep at
    least one pair). A band without a kept pair is NaN and is left out of the mean."""
    hit = np.asarray(hit, bool)
    keep = np.ones_like(hit) if keep is None else np.asarray(keep, bool)
    n = keep.sum(axis=0)
    rates = np.where(n > 0, 100.0 * (hit & keep).sum(axis=0) / np.maximum(n, 1), np.nan)
    return rates, (float(np.nanmean(rates)) if (n > 0).any() else np.nan)


def truncation(hit_oracle_array, budget):
    """Satisfied within an oracle-call budget: the first-hit call count is >= 0 (hit) and <= budget."""
    ho = np.asarray(hit_oracle_array)
    return (ho >= 0) & (ho <= budget)


def break_even(train_cost, learner_cost, learner_rate, curve_budgets, curve_rates):
    """Targets after which training is recovered: train_cost / (search cost at the learner's rate − learner_cost).
    The search cost is the linear interpolation along the (budget, rate) curve at the first crossing of learner_rate.
    An undefined denominator gives status text and NaN, never a number."""
    b = np.asarray(curve_budgets, float); r = np.asarray(curve_rates, float)
    if b.ndim != 1 or b.shape != r.shape or len(b) < 1 or (np.diff(b) <= 0).any() or (np.diff(r) < -1e-9).any():
        raise ValueError('curve needs increasing budgets and non-decreasing rates')
    out = {'train_cost': float(train_cost), 'learner_cost': float(learner_cost), 'learner_rate': float(learner_rate),
           'curve_rate_min': float(r[0]), 'curve_rate_max': float(r[-1]), 'search_cost': np.nan,
           'denominator': np.nan, 'break_even_targets': np.nan, 'status': ''}
    if learner_rate < r[0]:
        out['status'] = 'no break-even: learner below every greedy point of the curve'
    elif learner_rate > r[-1]:
        out['status'] = 'no break-even: the greedy curve never reaches the learner rate'
    else:
        i = int(np.argmax(r >= learner_rate))
        cost = b[0] if i == 0 else b[i - 1] + (learner_rate - r[i - 1]) / (r[i] - r[i - 1]) * (b[i] - b[i - 1])
        out['search_cost'], out['denominator'] = float(cost), float(cost - learner_cost)
        if cost - learner_cost > 0:
            out['break_even_targets'], out['status'] = float(train_cost / (cost - learner_cost)), 'defined'
        else:
            out['status'] = 'no break-even: greedy reaches the learner rate at no higher cost than the learner'
    return out


def tercile(values):
    """(labels 0/1/2, (q1/3, q2/3)) over the pooled values; a value equal to an edge goes to the lower stratum."""
    x = np.asarray(values, float)
    q = np.quantile(x, [1 / 3, 2 / 3])
    return np.searchsorted(q, x, side='left'), (float(q[0]), float(q[1]))


def mdd(sd, n, power=0.80, alpha=0.05):
    """(SE, minimum detectable difference) of a two-sided paired-t design with n seeds."""
    se = sd / np.sqrt(n)
    return float(se), float((stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)) * se)


# ───────────────────────────── stored inputs ─────────────────────────────
def load_bank(bank_dir, seed):
    """(frame indexed by target_id: connected, w0, ws_p, entry_digest; bank path)."""
    bank_dir = Path(bank_dir); p = bank_dir / f'{bank_dir.name}_seed{seed}_eval_dense.json'
    if not p.exists():
        raise MissingInput(str(p))
    es = json.loads(p.read_text())['entries']
    df = pd.DataFrame([{'target_id': int(e['target_id']), 'connected': bool(e['connected']), 'w0': C.w0(e),
                        'ws_p': float(e['target_cost']['ws_p']), 'entry_digest': e['entry_digest']} for e in es])
    if df.target_id.duplicated().any():
        raise ValueError(f'{p.name}: duplicate target_id')
    return df.set_index('target_id').sort_index(), p


class Store:
    """Read-only access to the stored results: validates each bundle once, pairs every table with the bank."""

    def __init__(self, results_dir, bank_dir, seeds):
        self.res, self.bank_dir, self.seeds = Path(results_dir), Path(bank_dir), list(seeds)
        self.used, self._bank, self._tab = {}, {}, {}

    def bank(self, seed):
        if seed not in self._bank:
            self._bank[seed], p = load_bank(self.bank_dir, seed)
            self.used[str(p)] = p
        return self._bank[seed]

    def conn(self, seed):
        b = self.bank(seed)
        return b[b.connected]

    def prefix(self, pattern, seed, tag=''):
        """Validated bundle prefix (string) of one stored run."""
        pre = self.res / pattern.format(seed=seed, tag=tag); bp = Path(f'{pre}_bundle.json')
        if str(bp) not in self.used:
            if not bp.exists():
                raise MissingInput(str(bp))
            C.validate_any(bp); self.used[str(bp)] = bp
        return str(pre)

    def table(self, pre, suffix, required=True):
        key = (pre, suffix)
        if key not in self._tab:
            p = Path(f'{pre}_{suffix}.csv')
            if not p.exists():
                if required:
                    raise MissingInput(str(p))
                return None
            self._tab[key] = pd.read_csv(p, low_memory=False)
        return self._tab[key]

    def paired(self, df, seed, name):
        """Rows of one arm indexed by target_id, in bank order, with the bank identity checked."""
        b = self.bank(seed); t = df.set_index('target_id')
        if t.index.duplicated().any() or set(t.index) != set(b.index):
            raise ValueError(f'{name}: target ids differ from the eval bank of seed {seed}')
        t = t.loc[b.index]
        if (t.entry_digest.astype(str) != b.entry_digest).any():
            raise ValueError(f'{name}: entry digest differs from the eval bank of seed {seed}')
        return t

    def targets(self, arm, seed):
        pre = self.prefix(S1, seed, ARMS[arm]); t = self.table(pre, 'targets')
        if set(t.seed.astype(int)) != {seed}:
            raise ValueError(f'{Path(pre).name}: seed mismatch')
        return self.paired(t, seed, Path(pre).name)

    def hits(self, arm, seed, connected=True):
        t = self.targets(arm, seed)
        return (t.loc[self.conn(seed).index] if connected else t)[HIT].to_numpy(float) >= 0

    def mean12(self, arm, keep=None):
        """Per-seed twelve-band mean on the connected targets (keep: seed -> targets × bands mask)."""
        return np.array([rate12(self.hits(arm, s), None if keep is None else keep[s])[1] for s in self.seeds])


def _eff(v, **lead):
    return {**lead, **effect(v)}


def _contrast_name(a, b):
    return f'{a}_minus_{b}'


# ───────────────────────────── items ─────────────────────────────
def r1(st):
    """Pre-satisfied (target, band) pairs and the main contrasts on all pairs / on the remaining pairs."""
    pre = {s: presat(st.conn(s).w0) for s in st.seeds}
    rem = {s: ~pre[s] for s in st.seeds}
    share = np.array([100.0 * pre[s].mean(axis=0) for s in st.seeds])
    n_pairs = sum(len(pre[s]) for s in st.seeds); n_pre = sum(pre[s].sum(axis=0) for s in st.seeds)
    presat_rows = [{'band': b, 'u': U[i], 'n_targets': n_pairs, 'n_presat': int(n_pre[i]),
                    'pooled_share_pct': 100.0 * n_pre[i] / n_pairs, **effect(share[:, i])} for i, b in enumerate(BANDS)]
    presat_rows.append({'band': 'mean12', 'u': np.nan, 'n_targets': n_pairs * 12, 'n_presat': int(n_pre.sum()),
                        'pooled_share_pct': 100.0 * n_pre.sum() / (n_pairs * 12), **effect(share.mean(axis=1))})
    checks, bands = [], []
    for arm in MAIN:
        dw, bad = 0.0, 0
        for s in st.seeds:
            tr = st.table(st.prefix(S1, s, ARMS[arm]), 'traj')
            w = tr[(tr.step == 0) & (tr.row_kind == 'path')].set_index('target_id').W
            b = st.bank(s)
            if set(w.index) != set(b.index) or w.index.duplicated().any():
                raise ValueError(f'{arm} seed {s}: step-0 trajectory rows do not cover the bank')
            dw = max(dw, float((w.loc[b.index] - b.w0).abs().max()))
            bad += int(((st.targets(arm, s).loc[st.conn(s).index, HIT].to_numpy(float) == 0) != pre[s]).sum())
        if dw > TOL or bad:
            raise ValueError(f'R1 cross-check failed for {arm}: max |W_traj0 − W_bank| = {dw}, {bad} pairs where '
                             f'"hit at step 0" differs from W(G0) <= u')
        checks.append({'arm': arm, 'max_abs_W_traj0_minus_bank': dw, 'n_presat_mismatch': bad})
        for pop, keep in (('all', None), ('remaining', rem)):
            m = np.array([rate12(st.hits(arm, s), None if keep is None else keep[s])[0] for s in st.seeds])
            for i, b in enumerate(BANDS):
                ok = np.isfinite(m[:, i])
                bands.append(_eff(m[ok, i], arm=arm, population=pop, band=b))
            bands.append(_eff(st.mean12(arm, keep), arm=arm, population=pop, band='mean12'))
    cons = [_eff(st.mean12(a, keep) - st.mean12(b, keep), contrast=_contrast_name(a, b), population=pop, unit='pp')
            for pop, keep in (('all', None), ('remaining', rem)) for a, b in CONTRASTS]
    return {'r1_presat': presat_rows, 'r1_bands': bands, 'r1_contrasts': cons, 'r1_check': checks}, \
        'share of (target, band) pairs satisfied by G0; arm levels and main contrasts on all / remaining pairs'


def r2(st):
    """W_min distribution per arm and satisfaction (share with W_min <= u) on a continuous u grid."""
    summ, curve = [], []
    for arm in MAIN + ('wgreedy_k8',):
        per = [st.targets(arm, s).loc[st.conn(s).index].W_min.to_numpy(float) for s in st.seeds]
        w = np.concatenate(per); q = np.quantile(w, [0.1, 0.25, 0.5, 0.75, 0.9])
        summ.append({'arm': arm, 'n_targets': len(w), 'median': q[2], 'mean': float(w.mean()), 'q10': q[0],
                     'q25': q[1], 'q75': q[3], 'q90': q[4], 'min': float(w.min()), 'max': float(w.max()),
                     **{f'seed_median_{k}': v for k, v in effect([np.median(x) for x in per]).items()}})
        curve += [_eff([100.0 * (x <= u).mean() for x in per], arm=arm, u=float(u)) for u in U_GRID]
    return {'r2_wmin': summ, 'r2_curve': curve}, \
        'W_min summary over the connected targets (pooled quantiles; seed-level CI of the per-seed median) and ' \
        'share of targets with W_min <= u, u = 0.05..1.5'


def _curve(st, arm, budgets):
    """seeds × budgets × 13 (12 bands + twelve-band mean) truncated satisfaction on the connected targets."""
    out = np.empty((len(st.seeds), len(budgets), 13))
    for si, s in enumerate(st.seeds):
        ho = st.targets(arm, s).loc[st.conn(s).index, HIT_ORACLE].to_numpy(float)
        for bi, B in enumerate(budgets):
            rates, m = rate12(truncation(ho, B)); out[si, bi, :12], out[si, bi, 12] = rates, m
    return out


def r3(st):
    """W-greedy K=6 / K=8 call-budget truncation curves; cross-check against the stored cost curves (all targets)."""
    rows, checks = [], []
    for arm in ('wgreedy_k6', 'wgreedy_k8'):
        cur = _curve(st, arm, BUDGETS)
        rows += [_eff(cur[:, bi, j], arm=arm, budget=B, band=b) for bi, B in enumerate(BUDGETS)
                 for j, b in enumerate(BANDS + ['mean12'])]
        diff, n, miss = 0.0, 0, 0
        for s in st.seeds:
            cc = st.table(st.prefix(S1, s, ARMS[arm]), 'cost_curve', required=False)
            if cc is None:
                miss += 1; continue
            ho = st.targets(arm, s)[HIT_ORACLE].to_numpy(float)
            for B, g in cc.groupby('oracle_budget'):
                mine = dict(zip(BANDS, rate12(truncation(ho, B))[0]))
                diff = max(diff, max(abs(mine[r.band] - float(r.sat_rate)) for r in g.itertuples())); n += len(g)
        if diff > TOL:
            raise ValueError(f'R3 cross-check failed for {arm}: stored cost curve differs by {diff} pp')
        checks.append({'arm': arm, 'population': 'all stored targets', 'n_cells_compared': n,
                       'n_seeds_without_stored_curve': miss, 'max_abs_diff_pp': diff})
    return {'r3_curve': rows, 'r3_check': checks}, \
        'satisfaction when the W-greedy trajectory is cut at an oracle-call budget (per band and twelve-band mean)'


def r4(st):
    """Break-even targets of tight DAgger against the W-greedy K=6 truncation curve (calls and CPU seconds)."""
    inputs = []
    for s in st.seeds:
        tm = st.table(st.prefix(S1, s, TRAIN_TAG), 'timing').set_index('phase')
        if not {'train_original', 'warm_train'} <= set(tm.index) or tm.index.duplicated().any():
            raise ValueError(f'{TRAIN_TAG} seed {s}: timing needs one train_original and one warm_train row')
        c = st.conn(s).index; lt, gt = st.targets('dagger_tight', s).loc[c], st.targets('wgreedy_k6', s).loc[c]
        inputs.append({'seed': s, 'n_targets': len(c),
                       'train_calls': float(tm.oracle_calls[['train_original', 'warm_train']].sum()),
                       'train_cpu_s': float(tm.cpu_s[['train_original', 'warm_train']].sum()),
                       'train_original_calls': float(tm.oracle_calls['train_original']),
                       'train_original_cpu_s': float(tm.cpu_s['train_original']),
                       'teacher_calls': float(tm.teacher_calls['train_original']),
                       'learner_calls_per_target': float(lt.oracle_total.mean()),
                       'learner_cpu_s_per_target': float(lt.cpu_s.mean()),
                       'greedy_calls_per_target': float(gt.oracle_total.mean()),
                       'greedy_cpu_s_per_target': float(gt.cpu_s.mean()),
                       'greedy_cpu_s_per_call': float(gt.cpu_s.sum() / gt.oracle_total.sum())})
    inp = pd.DataFrame(inputs)
    if (inp.learner_calls_per_target != LEARNER_CALLS).any():
        raise ValueError(f'tight DAgger inference is not {LEARNER_CALLS} calls per target')
    budgets = np.arange(1, int(inp.greedy_calls_per_target.max()) + 1)
    curve = _curve(st, 'wgreedy_k6', budgets)[:, :, 12].mean(axis=0)
    rate = float(st.mean12('dagger_tight').mean())
    per_call = float(inp.greedy_cpu_s_per_call.mean())
    rows = [{'version': 'calls', 'unit': 'oracle calls', 'greedy_cpu_s_per_call': np.nan,
             **break_even(inp.train_calls.mean(), LEARNER_CALLS, rate, budgets, curve)},
            {'version': 'cpu', 'unit': 'process CPU seconds', 'greedy_cpu_s_per_call': per_call,
             **break_even(inp.train_cpu_s.mean(), inp.learner_cpu_s_per_target.mean(), rate, budgets * per_call,
                          curve)}]
    return {'r4_breakeven': rows, 'r4_inputs': inputs}, \
        'training cost of tight DAgger / (cost of the K=6 greedy point with the same twelve-band satisfaction − ' \
        'learner inference cost); status text when the denominator is undefined'


def r5(st):
    """Measured inference cost per target (process CPU seconds, oracle calls) of the learners."""
    summ, seedrows = [], []
    for arm in INFER_ARMS:
        per = [st.targets(arm, s).loc[st.conn(s).index, ['cpu_s', 'oracle_total', 'oracle_select']] for s in st.seeds]
        allt = pd.concat(per)
        summ.append({'arm': arm, 'n_targets': len(allt), 'cpu_s_median': float(allt.cpu_s.median()),
                     'cpu_s_mean': float(allt.cpu_s.mean()), 'calls_median': float(allt.oracle_total.median()),
                     'calls_mean': float(allt.oracle_total.mean()),
                     'candidate_calls_mean': float(allt.oracle_select.mean()),
                     **{f'seed_cpu_s_{k}': v for k, v in effect([x.cpu_s.mean() for x in per]).items()}})
        seedrows += [{'arm': arm, 'seed': s, 'n_targets': len(x), 'cpu_s_mean': float(x.cpu_s.mean()),
                      'cpu_s_median': float(x.cpu_s.median()), 'calls_mean': float(x.oracle_total.mean())}
                     for s, x in zip(st.seeds, per)]
    return {'r5_infer': summ, 'r5_seed': seedrows}, \
        'per-target inference CPU seconds and oracle calls on the connected targets (pooled and per seed)'


def r6(st):
    """Minimum detectable difference of 10- and 20-seed paired designs from the stored per-seed differences."""
    rows = []
    for a, b in CONTRASTS:
        d = st.mean12(a) - st.mean12(b); sd = float(np.std(d, ddof=1)) if len(d) > 1 else np.nan
        row = {'contrast': _contrast_name(a, b), 'unit': 'pp', 'mean': float(d.mean()), 'sd_seed': sd,
               'n_seeds_observed': len(d)}
        for n in (10, 20):
            row[f'se_n{n}'], row[f'mdd_n{n}'] = mdd(sd, n)
        rows.append(row)
    return {'r6_mdd': rows}, \
        'sd of the per-seed differences (all pairs), SE = sd/sqrt(n) and two-sided 95% paired-t minimum detectable ' \
        'difference at 80% power for n = 10 and n = 20'


def r8(st):
    """Heterogeneity inside WS: strata by ws_p terciles and by W(G0) terciles (pooled connected targets)."""
    arms = ('random', 'dagger_tight', 'value_pe', 'wgreedy_k6')
    cons = [c for c in CONTRASTS if set(c) <= set(arms)]
    rows = []
    for col in ('ws_p', 'w0'):
        lab, edges = tercile(np.concatenate([st.conn(s)[col].to_numpy() for s in st.seeds]))
        cut = np.cumsum([0] + [len(st.conn(s)) for s in st.seeds])
        labs = {s: lab[cut[i]:cut[i + 1]] for i, s in enumerate(st.seeds)}
        lo_hi = [(-np.inf, edges[0]), edges, (edges[1], np.inf)]
        for k, name in enumerate(('low', 'mid', 'high')):
            seeds = [s for s in st.seeds if (labs[s] == k).any()]
            lead = {'stratifier': col, 'stratum': name, 'lower_excl': lo_hi[k][0], 'upper_incl': lo_hi[k][1],
                    'n_targets': int((lab == k).sum())}
            lev = {a: np.array([rate12(st.hits(a, s)[labs[s] == k])[1] for s in seeds]) for a in arms}
            rows += [_eff(lev[a], **lead, quantity=a, kind='level') for a in arms]
            rows += [_eff(lev[a] - lev[b], **lead, quantity=_contrast_name(a, b), kind='contrast') for a, b in cons]
    return {'r8_strata': rows}, \
        'twelve-band mean and ordering contrasts per tercile of target_cost.ws_p and of W(G0); n = seeds with at ' \
        'least one target in the stratum'


def head_seed_means(prefix_pattern, seeds, bank_dir, validate=True):
    """Closed-loop head rollouts of mlj/label_contrast.py. prefix_pattern holds '{seed}' (path without suffix).
    Returns ({'all' | 'connected': frame seeds × heads of twelve-band means}, bundle + bank paths, check rows)."""
    means = {'all': {}, 'connected': {}}; paths, checks = [], []
    for s in seeds:
        pre = str(prefix_pattern).format(seed=s)
        bp, tp = Path(f'{pre}_bundle.json'), Path(f'{pre}_rollout_targets.csv')
        for p in (bp, tp):
            if not p.exists():
                raise MissingInput(str(p))
        if validate:
            C.validate_any(bp)
        bank, bank_path = load_bank(bank_dir, s); paths += [bp, bank_path]
        t = pd.read_csv(tp, low_memory=False); diff, n = 0.0, 0
        stored = pd.read_csv(f'{pre}_rollout.csv') if Path(f'{pre}_rollout.csv').exists() else None
        for h, g in t.groupby('head', sort=False):
            g = g.set_index('target_id')
            if g.index.duplicated().any() or set(g.index) != set(bank.index) or \
                    (g.loc[bank.index].entry_digest.astype(str) != bank.entry_digest).any():
                raise ValueError(f'{tp.name}: head {h} is not paired with the eval bank of seed {s}')
            hit = g.loc[bank.index, HIT].to_numpy(float) >= 0
            rates, means['all'].setdefault(h, {})[s] = rate12(hit)
            means['connected'].setdefault(h, {})[s] = rate12(hit[bank.connected.to_numpy()])[1]
            if stored is not None:
                sr = stored[stored['head'] == h].set_index('band').sat_rate.reindex(BANDS).to_numpy(float)
                diff = max(diff, float(np.abs(sr - rates).max())); n += 12
        if diff > TOL:
            raise ValueError(f'{tp.name}: stored rollout.csv differs from the recomputed rates by {diff} pp')
        checks.append({'seed': s, 'n_targets': len(bank), 'n_connected': int(bank.connected.sum()),
                       'n_cells_compared': n, 'max_abs_diff_stored_rollout_pp': diff})
    frames = {pop: pd.DataFrame(m).reindex(list(seeds)) for pop, m in means.items()}
    if any(f.isna().any().any() for f in frames.values()):
        raise ValueError('head set differs between seeds')
    return frames, list(dict.fromkeys(paths)), checks


def head_contrasts(frames, pairs=HEAD_CONTRASTS):
    return [_eff((f[a] - f[b]).to_numpy(), contrast=_contrast_name(a, b), population=pop, unit='pp')
            for pop, f in frames.items() for a, b in pairs if a in f and b in f]


def head_table(prefix_pattern, seeds, bank_dir, validate=True, frames=None):
    """Twelve-band mean per head with seed-level CIs on all stored targets and on the connected targets. Reusable
    for every label_contrast output, e.g. 'results/mlj_c2_r_mlj_s4_lab_<arm>_seed{seed}'."""
    frames = frames or head_seed_means(prefix_pattern, seeds, bank_dir, validate)[0]
    return pd.DataFrame([_eff(f[h].to_numpy(), head=h, population=pop) for pop, f in frames.items() for h in f])


def r10(st):
    """Ratio-head closed loop re-aggregated on all stored targets and on the connected targets."""
    pattern = str(st.res / C2_PATTERN)
    for s in st.seeds:
        st.prefix(C2_PATTERN, s); st.bank(s)
    frames, _, checks = head_seed_means(pattern, st.seeds, st.bank_dir, validate=False)
    return {'r10_heads': head_table(pattern, st.seeds, st.bank_dir, frames=frames),
            'r10_contrasts': head_contrasts(frames), 'r10_check': checks}, \
        'twelve-band mean per head (all stored targets / connected targets) and head contrasts'


RUN = {'R1': r1, 'R2': r2, 'R3': r3, 'R4': r4, 'R5': r5, 'R6': r6, 'R8': r8, 'R10': r10}


# ───────────────────────────── CLI ─────────────────────────────
def parse_seeds(tokens):
    out = []
    for tok in tokens:
        if '..' in str(tok):
            a, b = str(tok).split('..'); out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    if not out or len(set(out)) != len(out):
        raise ValueError('seeds must be a non-empty list without repeats')
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--items', nargs='+', default=list(ITEMS), choices=ITEMS)
    ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--results-dir', default='results')
    ap.add_argument('--bank-dir', default='results/g0bank_r_mlj')
    ap.add_argument('--seeds', nargs='+', default=['0..19'])
    ap.add_argument('--allow-missing', action='store_true')
    a = ap.parse_args(argv)
    t0 = time.time()
    C.init('dense', 'one')
    seeds = parse_seeds(a.seeds); items = [i for i in ITEMS if i in set(a.items)]
    config = {'items': items, 'seeds': seeds, 'results_dir': str(a.results_dir), 'bank_dir': str(a.bank_dir),
              'allow_missing': bool(a.allow_missing), 'n_boot': C.N_BOOT, 'boot_seed': C.BOOT_SEED}
    if C.preflight(a.out_prefix, KIND, config):
        return 0
    st = Store(a.results_dir, a.bank_dir, seeds)
    tables, index, missing = {}, [], {}
    for item in items:
        try:
            out, desc = RUN[item](st)
        except MissingInput as e:
            if not a.allow_missing:
                print(f'[rean] {item}: missing input {e}', file=sys.stderr)
                return 1
            missing[item] = str(e)
            index.append({'item': item, 'table': '', 'n_rows': 0, 'description': f'missing input: {e}',
                          'status': 'missing'})
            continue
        out = {k: pd.DataFrame(v) for k, v in out.items()}
        tables.update(out)
        index.append({'item': item, 'table': ';'.join(out), 'n_rows': int(sum(map(len, out.values()))),
                      'description': desc, 'status': 'ok'})
        print(f'[rean] {item}: ' + ', '.join(f'{k}({len(v)})' for k, v in out.items()), flush=True)
    tables = {'index': pd.DataFrame(index), **tables}
    bp = C.write_artifacts(a.out_prefix, KIND, config, tables, extra_files=list(st.used.values()),
                           metadata={'module_sha256': C.file_digest(__file__), 'missing': missing,
                                     'n_inputs': len(st.used), 'bands': BANDS,
                                     'n_connected': int(sum(len(st.conn(s)) for s in st._bank))})
    print(f'[rean] bundle {bp} ({len(st.used)} inputs, {time.time() - t0:.1f} s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
