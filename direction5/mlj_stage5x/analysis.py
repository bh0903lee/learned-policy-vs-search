"""Stage 5x analyses (plan §13, §13.6). Outside the producer digest. Bootstrap 10,000, default_rng(20261119); the pure
Stage 4 / Stage 5 helpers are imported (Arm, control, contrast, effect, levels, break_even, truncation, curves).

fresh   seeds 81000-81021 without 81005 / 81014, connected targets. Main: tight D4 - W-greedy K6, paired-t 95% CI (m = 1) — lower > 0
        'reproduced', contains 0 'not reproduced (no difference detected)', upper < 0 'reversed'; bootstrap secondary.
        Power table first (seed SD of the seeds 0-19 contrast; power at the observed effect and at 2 pp). Descriptive:
        D4 - K32, D4 - 1x, D4 - random, 1x - K6, S4 D4 - K6. Reported apart from seeds 0-19 (never pooled).
rob     main learner tight D4 vs W-greedy K6: profiles (m = 6, T = 60), horizons T in {30, 60, 120, 240} (m = 4),
        constructive L in {20, 40, 60} (m = 3) plus learner - random there; every other learner descriptive. W-greedy
        K6 from the stored A4 / horizon / constr2 bundles after a self-check (A4 base profile = matched K6). Decision per
        cell as plan §12.4-7. Learners do not use the profile (asymmetry favours W-greedy: conservative direction).
        OFFICIAL horizons = first hits recomputed from the stored trajectories by rob_run.first_hits (float32
        sat_band); the stored `_prefix_bands.csv` is LEGACY (frozen prefix_summaries, float64 W <= u) and is never
        read here (audit 11-27 S4). Inputs: `rob-inputs` check (audit 11-27 M7) recorded in the config.
svb     screen-then-verify (candidate-oracle-augmented): call pairs sv k = 2 <-> W-greedy K = 1, k = 4 <-> K = 3
        (calls 1 + k T vs 1 + (K + 1) T), truncation curves on the srch call grid, break-even with the inference calls
        and with the scorer's training (incl. teacher) calls.
bandre  (registry = the sat registry inherited with its failed / missing / subset state and sha256; audit 11-27 M6)
        band-wise levels (fixed multipliers: tight D4 / D16, value D16 / D64, PPO D16 / D64, S4 D16): arm - W-greedy K6
        per band; value - random per band and budget (1x, D16, D64). Descriptive.
cost61  stored Stage 4 cost tables: tight DAgger (1x) - best W-greedy truncated to 61 calls (K re-selected in every
        bootstrap resample, as mlj_stage4.analysis.an_cost) and the break-even, under BOTH accountings: W-greedy K
        charged 1 + (K + 1) T (recorded calls) and 1 + K T (the record call of the chosen candidate not counted twice:
        recorded call counts rescaled 1 + (c - 1) K / (K + 1)). Same columns as the Stage 4 cost tables + `accounting`.

CLI (from direction5):  python -m mlj_stage5x.analysis <fresh|rob|svb|bandre|cost61> --registry R --out-prefix P
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from mlj_stage4 import analysis as AN4
from mlj_stage4 import reanalysis as RA
from mlj_stage5 import analysis as AN5

BANDS, HIT = AN4.BANDS, AN4.HIT
S1, S4 = 'results/mlj_s1_r_mlj_s1', 'results/mlj_s4_r_mlj_s4'
effect, contrast, Arm, control = AN4.effect, AN4.contrast, AN4.Arm, AN4.control
from mlj_stage5x.registry import FRESH_SEEDS as _FRESH  # one list (81005 / 81014 replaced by 81020 / 81021)
FRESH = list(_FRESH)
SEEDS = list(range(20))
PROFILES = ('base', 'sigma', 'equal', 'perm1', 'perm2', 'perm3')
HORIZONS = (30, 60, 120, 240)
LENGTHS = (20, 40, 60)
MAIN = 'dagger_tight_D4'
decision = AN5.decision


def t_verdict(e):
    """Plan §13.1. Audit 11-27 S5: no finite paired-t interval (fewer than 2 seeds) -> 'insufficient_data'."""
    lo, hi = e.get('t_lo', np.nan), e.get('t_hi', np.nan)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 'insufficient_data'
    return 'reproduced' if lo > 0 else ('reversed' if hi < 0 else 'not reproduced (no difference detected)')


def power(sd, delta, n=20, alpha=0.05):
    df = n - 1; tc = sps.t.ppf(1 - alpha / 2, df); nc = delta / (sd / np.sqrt(n))
    return float(1 - sps.nct.cdf(tc, df, nc) + sps.nct.cdf(-tc, df, nc))


# ───────────────────────────── fresh ─────────────────────────────
def fresh_scope(seeds_used, reg):
    """Audit 11-27 S5: completed-seed count and subset flag of a fresh verdict row."""
    failed = sorted({f.get('seed') for f in reg.get('failed_jobs', []) if f.get('seed') is not None})
    missing = sorted({m.get('seed') for m in reg.get('missing', []) if m.get('seed') is not None})
    sub = bool(reg.get('subset')) or len(seeds_used) < len(FRESH)
    return {'n_seeds_completed': len(seeds_used), 'n_seeds_planned': len(FRESH), 'subset': int(sub),
            'seeds_failed': json.dumps(failed), 'seeds_missing': json.dumps(missing),
            'scope': (f'completed subset: {len(seeds_used)} of {len(FRESH)} fresh seeds (paired intersection)' if sub
                      else f'all {len(FRESH)} fresh seeds')}



def an_fresh(reg, root):
    arms = {}
    for e in reg['entries']:
        if e['kind'] == 'arm':
            arms.setdefault(e['arm'], Arm(e['arm'])).add(e['seed'], AN4.read_targets(e['prefix'], root))
    rows, ver = [], []
    if MAIN in arms and 'wgreedy_K6' in arms:
        ss = sorted(set(arms[MAIN].t) & set(arms['wgreedy_K6'].t))
        r = contrast(arms[MAIN], arms['wgreedy_K6'], ss, 1, 'fresh_D4_minus_wgreedy_K6', 'fresh_main')
        rows += r; ver.append({**r[0], 'verdict': t_verdict(r[0]), 'statistic': 'paired-t 95% (m = 1); bootstrap secondary',
                               **fresh_scope(ss, reg)})
    else:                                               # audit 11-27 S5: the planned verdict row is never silently absent
        ver.append({'id': 'fresh_D4_minus_wgreedy_K6', 'mean': np.nan, 't_lo': np.nan, 't_hi': np.nan, 'n': 0,
                    'verdict': 'insufficient_data', 'statistic': 'paired-t 95% (m = 1); bootstrap secondary',
                    **fresh_scope([], reg)})
    for a_, b_ in (('dagger_tight_D4', 'wgreedy_K32'), ('dagger_tight_D4', 'dagger_tight_1x'), ('dagger_tight_D4', 'random'),
                   ('dagger_tight_1x', 'wgreedy_K6'), ('S4_D4', 'wgreedy_K6')):
        if a_ in arms and b_ in arms:
            ss = sorted(set(arms[a_].t) & set(arms[b_].t))
            rows += contrast(arms[a_], arms[b_], ss, None, f'fresh_{a_}_minus_{b_}', 'fresh_descriptive')
    conn = AN5.connected(root)
    d4 = control('D4', AN5.S4_ARMS[('dagger_tight', 'D4')], SEEDS, root, conn)
    k6 = control('K6', AN5.SEARCH['wgreedy_K6'], SEEDS, root, conn)
    d = d4.series(SEEDS) - k6.series(SEEDS); d = d[np.isfinite(d)]
    sd, obs = float(np.std(d, ddof=1)), float(np.mean(d))
    pw = pd.DataFrame([{'source': 'seeds 0-19 (Stage 4 D4 - Stage 1 K6)', 'seed_sd_pp': sd, 'observed_pp': obs, 'n': 20,
                        'power_at_observed': power(sd, obs), 'power_at_2pp': power(sd, 2.0)}])
    return {'power': pw, 'verdict': pd.DataFrame(ver or [{'id': ''}]), 'contrasts': pd.DataFrame(rows or [{'id': ''}]),
            'levels': AN4.levels(arms, FRESH)}, {'note': 'fresh seeds are reported apart from seeds 0-19 (never pooled)'}


# ───────────────────────────── rob ─────────────────────────────
def hits_from_traj(traj, T):
    """First-hit steps within T by the protocol's band test (rob_run.first_hits)."""
    from mlj_stage5x import rob_run as RB
    # W_min within the prefix (fix 12-08: the contrast summaries need W_min and no prefix table carried it)
    return pd.DataFrame([{'target_id': t, **RB.first_hits(g.to_dict('records'), T), 'W_min': float(g.loc[g.step <= T, 'W'].min())}
                         for t, g in traj.groupby('target_id')])


def profile_wmin(traj, T=60):
    """Per (target, profile) W_min within T, rescaled to each tolerance profile exactly as rob_run.profile_hits does
    (r_k * eps0_k / eps_k; the rob trajectories carry no m_k columns). fix 12-08: profile_targets.csv has no W_min."""
    from mlj import protocol as P
    from mlj_stage5x import rob_run as RB
    calib = json.loads(Path(RB.CALIB).read_text())['profiles']
    eps0 = np.array(P.TOL_VEC, float)
    t = traj[traj.step <= T]
    r = np.abs(t[[f'r_{k}' for k in P.KEYS]].to_numpy(float))
    out = []
    for n in PROFILES:
        w = (r * eps0 / np.array(P.TolProfile(n, tuple(calib[n])).eps, float)).max(axis=1)
        out.append(pd.DataFrame({'target_id': t.target_id.to_numpy(), 'profile': n, 'W_min': w}).groupby(
            ['target_id', 'profile'], as_index=False).W_min.min())
    return pd.concat(out, ignore_index=True)


def rob_arms(reg, root, conn):
    """{(view, cell, learner): Arm} for view in profile / horizon / constr."""
    out = {}
    for e in reg['entries']:
        if e['kind'] != 'rob':
            continue
        pre = Path(root) / e['prefix']; L, s = e['arm'], e['seed']
        pt = pd.read_csv(f'{pre}_profile_targets.csv')
        tr = pd.read_csv(f'{pre}_traj.csv', low_memory=False)
        if 'W_min' not in pt:
            pt = pt.merge(profile_wmin(tr), on=['target_id', 'profile'], how='left', validate='one_to_one')
        for p, g in pt.groupby('profile'):
            out.setdefault(('profile', p, L), Arm(L)).add(s, g.assign(g0_connected=g.target_id.isin(conn[s]).astype(int)))
        for T in HORIZONS:
            h = hits_from_traj(tr, T)
            out.setdefault(('horizon', T, L), Arm(L)).add(s, h.assign(g0_connected=h.target_id.isin(conn[s]).astype(int)))
        cf = Path(f'{pre}_constr_targets.csv')
        if cf.exists():
            ct = pd.read_csv(cf)
            for Lc, g in ct.groupby('L'):
                out.setdefault(('constr', int(Lc), L), Arm(L)).add(s, g.assign(g0_connected=1))
    return out


def stored_greedy(root, conn):
    out, checks = {}, []
    for s in SEEDS:
        for p in PROFILES:
            f = Path(root) / f'{S1}_profiles_greedy_seed{s}_{p}_targets.csv'
            if f.exists():
                d = pd.read_csv(f); out.setdefault(('profile', p, 'wgreedy_K6'), Arm('wgreedy_K6')).add(
                    s, d.assign(g0_connected=d.target_id.isin(conn[s]).astype(int)))
        f = Path(root) / f'{S1}_horizon_greedy_seed{s}_traj.csv'
        if f.exists():
            tr = pd.read_csv(f, low_memory=False); tr = tr[tr.row_kind == 'path'] if 'row_kind' in tr else tr
            mk = Path(root) / f'{AN5.SEARCH["wgreedy_K6"].format(s=s)}_targets.csv'
            if mk.exists():                              # fix verification minor: T = 60 prefix of the stored T = 240 greedy
                x = hits_from_traj(tr, 60).set_index('target_id')[HIT].sort_index()
                y = pd.read_csv(mk).set_index('target_id')[HIT].sort_index()
                checks.append({'seed': s, 'check': 'A4 horizon greedy T60 prefix == matched K6',
                               'equal': int(x.shape == y.shape and (x == y).all().all())})
            for T in HORIZONS:
                h = hits_from_traj(tr, T)
                out.setdefault(('horizon', T, 'wgreedy_K6'), Arm('wgreedy_K6')).add(s, h.assign(g0_connected=h.target_id.isin(conn[s]).astype(int)))
        for L in LENGTHS:
            for m, name in (('greedy', 'wgreedy_K6'), ('random', 'random')):
                f = Path(root) / f'{S1}_constr2_seed{s}_L{L}_{m}_targets.csv'
                if f.exists():
                    out.setdefault(('constr', L, name), Arm(name)).add(s, pd.read_csv(f).assign(g0_connected=1))
        a = Path(root) / f'{S1}_profiles_greedy_seed{s}_base_targets.csv'; b = Path(root) / f'{AN5.SEARCH["wgreedy_K6"].format(s=s)}_targets.csv'
        if a.exists() and b.exists():
            x = pd.read_csv(a).set_index('target_id')[HIT]; y = pd.read_csv(b).set_index('target_id')[HIT]
            checks.append({'seed': s, 'check': 'A4 greedy base == matched K6', 'equal': int((x.sort_index() == y.sort_index()).all().all())})
    return out, pd.DataFrame(checks or [{'seed': -1, 'equal': 0}])


def an_rob(reg, root):
    conn = AN5.connected(root)
    arms = rob_arms(reg, root, conn); g, chk = stored_greedy(root, conn)
    if len(chk) and not chk.equal.all():
        raise RuntimeError('stored A4 W-greedy base profile does not reproduce matched K6: cannot reuse it')
    arms.update(g)
    rows, dec = [], []
    views = {'profile': PROFILES, 'horizon': HORIZONS, 'constr': LENGTHS}
    for view, cells in views.items():
        m = len(cells)
        for c in cells:
            learners = sorted({L for (v, cc, L) in arms if v == view and cc == c} - {'wgreedy_K6', 'random'})
            for L in learners:
                for ref in ('wgreedy_K6',) + (('random',) if view == 'constr' else ()):
                    if (view, c, ref) not in arms:
                        continue
                    a, b = arms[(view, c, L)], arms[(view, c, ref)]
                    ss = sorted(set(a.t) & set(b.t))
                    if len(ss) < 2:
                        continue
                    main_ = L == MAIN and ref == 'wgreedy_K6'
                    r = contrast(a, b, ss, m if main_ else None, f'rob_{view}_{c}_{L}_minus_{ref}', f'rob_{view}' + ('' if main_ else '_descr'),
                                 view=view, cell=str(c), learner=L, reference=ref, connected_only=view != 'constr')
                    rows += r
                    if main_:
                        dec.append({'view': view, 'cell': str(c), 'mean': r[0]['mean'], 'bonf_lo': r[0]['bonf_lo'],
                                    'bonf_hi': r[0]['bonf_hi'], 'family_m': m, 'n': r[0]['n'],
                                    'decision': decision(r[0]['bonf_lo'], r[0]['bonf_hi'])})
    lev = [{**effect(a.series(sorted(a.t), connected_only=v != 'constr'), None), 'view': v, 'cell': str(c), 'arm': L}
           for (v, c, L), a in sorted(arms.items(), key=lambda x: str(x[0])) if a.t]
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'decisions': pd.DataFrame(dec or [{'view': ''}]),
            'levels': pd.DataFrame(lev or [{'arm': ''}]), 'selfcheck': chk}, \
        {'note': 'learners ignore the profile; W-greedy re-ranks under it (asymmetry favours W-greedy); S4 / value_PE use the default eps; '
                 'horizons from first_hits (float32 sat_band); _prefix_bands.csv is legacy (float64) and not used'}


# ───────────────────────────── svb ─────────────────────────────
def an_svb(reg, root):
    conn = AN5.connected(root)
    sv = {}
    for e in reg['entries']:
        if e['kind'] == 'arm':
            sv.setdefault((e['scorer'], e['k']), Arm(f'sv_{e["scorer"]}_k{e["k"]}')).add(e['seed'], AN4.read_targets(e['prefix'], root))
    lad = AN5.ladder(root, conn)
    rows, curve, be = [], [], []
    for (sc, k), a in sorted(sv.items()):
        for K in {2: (1,), 4: (3,)}.get(k, ()):
            ref = lad.get(f'wgreedy_K{K}')
            if ref is not None:
                ss = sorted(set(a.t) & set(ref.t))
                rows += contrast(a, ref, ss, None, f'svb_{sc}_k{k}_minus_wgreedy_K{K}', 'svb_call_matched', scorer=sc, k=k,
                                 calls_sv=1 + k * 60, calls_wgreedy=1 + (K + 1) * 60, classification='candidate-oracle-augmented')
        for B in AN5.GRID:
            curve.append({**effect(np.array([AN5.cut_rate(a.t[s], B) for s in sorted(a.t)]), None, arm=a.name, budget=B)})
        d = pd.concat(a.t.values())
        lv = float(np.nanmean(a.series(sorted(a.t))))
        tr = float(d.train_oracle_calls.dropna().mean()) if 'train_oracle_calls' in d else np.nan
        teach = float(d.teacher_calls.dropna().mean()) if 'teacher_calls' in d else np.nan
        levs = {k_: float(np.nanmean(v.series(sorted(v.t)))) for k_, v in lad.items()}
        for acc in ('K+1', 'K'):
            calls, rates = AN5.wg_curve(levs, acc)
            if len(calls) >= 2:
                r = RA.break_even(tr, 1 + k * 60, lv, calls, rates)
                be.append({'arm': a.name, 'accounting': f'W-greedy charged 1 + ({acc}) T', 'inference_calls': 1 + k * 60,
                           'train_calls_incl_teacher': tr, 'teacher_calls': teach, **r})
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'curve': pd.DataFrame(curve or [{'arm': ''}]),
            'breakeven': pd.DataFrame(be or [{'arm': ''}]), 'levels': AN4.levels({a.name: a for a in sv.values()}, SEEDS)}, \
        {'classification': 'candidate-oracle-augmented'}


# ───────────────────────────── bandre ─────────────────────────────
FIXED = (('dagger_tight', 'D4'), ('dagger_tight', 'D16'), ('value_fiedler', 'D16'), ('value_fiedler', 'D64'),
         ('ppo', 'D16'), ('ppo', 'D64'), ('S4', 'D16'))


def band_series(arm, seeds, b):
    out = []
    for s in seeds:
        d = arm.t.get(s)
        if d is None:
            out.append(np.nan); continue
        d = d[d.g0_connected == 1] if 'g0_connected' in d else d
        out.append(100.0 * float((d[f'hit_{b}'] >= 0).mean()))
    return np.array(out)


def an_bandre(reg, root):
    conn = AN5.connected(root)
    cur = AN5.curves(reg, root, conn)
    k6 = control('wgreedy_K6', AN5.SEARCH['wgreedy_K6'], SEEDS, root, conn)
    rnd = control('random', S1 + '_b1_random_seed{s}', SEEDS, root, conn)
    rows = []
    for key in FIXED:
        a = cur.get(key)
        if a is None or not a.t:
            continue
        for b in BANDS:
            v = band_series(a, SEEDS, b) - band_series(k6, SEEDS, b)
            rows.append(effect(v[np.isfinite(v)], None, id=f'bandre_{key[0]}_{key[1]}_minus_wgreedy_K6_{b}', arm=f'{key[0]}_{key[1]}',
                               reference='wgreedy_K6', band=b))
    for pt in ('1x', 'D16', 'D64'):
        a = cur.get(('value_fiedler', pt))
        if a is None or not a.t:
            continue
        for b in BANDS:
            v = band_series(a, SEEDS, b) - band_series(rnd, SEEDS, b)
            rows.append(effect(v[np.isfinite(v)], None, id=f'bandre_value_fiedler_{pt}_minus_random_{b}', arm=f'value_fiedler_{pt}',
                               reference='random', band=b))
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}])}, {'note': 'descriptive; multipliers fixed in advance (plan §13.6-7)'}


# ───────────────────────────── cost61 ─────────────────────────────
GK = (1, 2, 3, 4, 6, 8)


def an_cost61(reg, root):
    """Re-implementation of the 61-call part of mlj_stage4.analysis.an_cost on the stored cost tables, twice."""
    T_ = {}
    for s in SEEDS:
        f = Path(root) / f'{S4}_cost_batch_seed{s}_targets.csv'
        if f.exists():
            T_[s] = pd.read_csv(f, low_memory=False).query('g0_connected == 1')
    seeds = sorted(T_)
    if not seeds:
        return {'contrasts': pd.DataFrame([{'id': ''}]), 'breakeven': pd.DataFrame([{'version': 'calls', 'status': 'inputs absent'}])}, {}
    rate = lambda d: float(100 * (d[HIT].to_numpy() >= 0).mean(axis=0).mean())

    def cut(d, B, K=None):
        ho = d[[f'hit_oracle_{b}' for b in BANDS]].to_numpy().astype(float)
        if K is not None:                                   # 1 + K T accounting: calls c -> 1 + (c - 1) K / (K + 1)
            ho = np.where(ho >= 0, 1 + (ho - 1) * K / (K + 1), ho)
        return float(100 * np.mean([RA.truncation(ho[:, j], B).mean() for j in range(ho.shape[1])]))
    dg = np.array([rate(T_[s][T_[s].arm == 'dagger_tight']) for s in seeds])
    idx = AN4.idx_for(len(seeds)); rows, be = [], []
    tr = []
    for s in seeds:
        f = Path(root) / f'{S1}_a2train_dagger_tight_seed{s}_timing.csv'
        if f.exists():
            tr.append(float(pd.read_csv(f).oracle_calls.sum()))
    for acc in ('K+1', 'K'):
        M = np.array([[cut(T_[s][T_[s].arm == f'wgreedy{K}'], 61, None if acc == 'K+1' else K) for K in GK] for s in seeds])
        kbest = int(np.argmax(M.mean(axis=0)))
        bm = np.array([dg[i].mean() - M[i].mean(axis=0).max() for i in idx])
        e = effect(dg - M[:, kbest], 1, id=f'dagger_tight_minus_best_greedy_at_61_calls__{acc.replace("+", "p")}', family='cost_main',
                   pairs='all', K_selected=GK[kbest], note='bootstrap CI re-selects K in every resample',
                   accounting=f'W-greedy K charged 1 + ({acc}) T')
        e['mean'] = float(dg.mean() - M.mean(axis=0).max()); e['ci_lo'], e['ci_hi'] = (float(x) for x in np.quantile(bm, [.025, .975]))
        rows.append(e)
        c6 = [float(np.mean([cut(T_[s][T_[s].arm == 'wgreedy6'], B, None if acc == 'K+1' else 6) for s in seeds])) for B in range(1, 422)]
        r = RA.break_even(float(np.mean(tr)) if tr else np.nan, 61, float(dg.mean()), list(range(1, 422)), list(np.maximum.accumulate(c6)))
        be.append({'version': 'calls' if acc == 'K+1' else 'calls_1pKT', 'accounting': f'W-greedy K charged 1 + ({acc}) T', **r})
    return {'contrasts': pd.DataFrame(rows), 'breakeven': pd.DataFrame(be)}, {'seeds': seeds}


# ───────────────────────────── analysis-time input checks (audit 11-27) ─────────────────────────────
def analysis_deps():
    """M8: sha256 of the analysis modules outside every producer digest that this analysis imports (Stage 4 analysis,
    Stage 4 reanalysis, Stage 5 analysis); bound into the request identity."""
    return {**AN5.analysis_deps(), **AN5.dep_digests(AN5)}


def validate_linked(bp, _seen=None):
    """S3: a Stage 5x bundle (links=False) and every bundle it links as an input, each with its OWN validator:
    mlj_s5x_* recursively, mlj_s5_* by mlj_stage5.common.validate_bundle (Stage 5 schema / source / fingerprint),
    older stages as before (not re-validated here: their producer loaded them with the stage validator)."""
    from mlj_stage5 import common as C5
    from mlj_stage5x import common as CX
    bp = Path(bp); key = bp.resolve(); _seen = set() if _seen is None else _seen
    if key in _seen:
        return
    _seen.add(key)
    kind = json.loads(bp.read_text()).get('kind', '')
    if kind.startswith('mlj_s5x_'):
        CX.validate_bundle(bp, links=False)
        for name in CX.read_manifest(bp)[1].get('inputs', {}):
            if name.endswith('_bundle.json'):
                validate_linked(bp.parent / name, _seen)
    elif kind.startswith('mlj_s5_'):
        C5.validate_bundle(bp, links=False)


def validate_source_bundle(bp):
    """M7: the stored evaluation bundle of a rob checkpoint with its stage validator (the dispatch of
    mlj_stage5.diag.load_scorer; S4: the Stage 4 / Stage 5 validator, which rob_run skips)."""
    from mlj_stage2 import common as C2
    from mlj_stage4 import common as C4
    from mlj_stage5 import common as C5
    kind = json.loads(Path(bp).read_text()).get('kind', '')
    if kind == 'mlj_s5_arm':
        return C5.validate_bundle(bp, 'mlj_s5_arm', links=False), kind
    if kind == 'mlj_s4_arm':
        return C4.validate_bundle(bp, 'mlj_s4_arm', links=False), kind
    if kind.startswith('mlj_s2_'):
        return C2.validate_bundle(bp, kind), kind
    if kind.startswith('mlj_s1_'):
        return C2.external_bundle(bp, kind), kind
    raise ValueError(f'{Path(bp).name}: unexpected source bundle kind {kind!r}')


def rob_inputs_check(pairs, root='.', constr=True):
    """M7 (no rob_run change): for every (learner, seed) the rob job reads -- the source bundle validated, the
    checkpoint file sha256 equal to the bundle's model sha256 -- and for every seed the constr2 population validated
    (mlj.stage1.constructive.validate_population) with its sha256 / population_id. Raises on any mismatch.
    -> {'sources': {L_seedS: record | None}, 'populations': {seed: record}} (recorded in the rob analysis config)."""
    from mlj_stage5x import rob_run as RB
    root = Path(root); out = {'sources': {}, 'populations': {}}
    for L, s in sorted(set(pairs), key=lambda x: (x[0], int(x[1]))):
        pre = RB.source(L, int(s))
        if pre is None:
            out['sources'][f'{L}_seed{s}'] = None; continue
        bp = root / (pre + '_bundle.json')
        b, kind = validate_source_bundle(bp)
        models = b.get('models') or {}
        if len(models) != 1:
            raise RuntimeError(f'{bp.name}: must link exactly one checkpoint, found {len(models)}')
        name, want = next(iter(models.items()))
        got = AN5_sha(bp.parent / name)
        if got != want:
            raise RuntimeError(f'rob input {L} seed {s}: checkpoint {name} sha256 {got[:12]} != bundle record {want[:12]}')
        out['sources'][f'{L}_seed{s}'] = {'bundle': pre + '_bundle.json', 'bundle_kind': kind, 'bundle_sha256': AN5_sha(bp),
                                          'model': name, 'model_sha256': got}
    if constr:
        from mlj.stage1 import constructive as CS
        for s in sorted({int(s) for _, s in pairs}):
            pp = root / f'{S1}_constr2_seed{s}_population.json'
            pop = json.loads(pp.read_text())
            CS.validate_population(pop)
            out['populations'][str(s)] = {'file': f'{S1}_constr2_seed{s}_population.json', 'sha256': AN5_sha(pp),
                                          'population_id': pop.get('population_id')}
    return out


def AN5_sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rob_bundle_crosscheck(reg, root, inputs):
    """M7: every rob bundle was computed from the checked inputs: its recorded source bundle path (and, where rob_run
    records it, the source bundle sha256) and the population_id of its constructive rows equal the current ones."""
    from mlj_stage5x import common as CX
    bad = []
    for e in reg['entries']:
        if e['kind'] != 'rob':
            continue
        bp = Path(root) / (e['prefix'] + '_bundle.json')
        src = CX.read_manifest(bp)[1].get('config', {}).get('source', {}) or {}
        rec = inputs['sources'].get(f'{e["arm"]}_seed{e["seed"]}')
        if rec is not None:
            if src.get('bundle') and Path(src['bundle']).as_posix() != rec['bundle']:
                bad.append(f'{bp.name}: source {src["bundle"]} != {rec["bundle"]}')
            if src.get('bundle_sha256') and src['bundle_sha256'] != rec['bundle_sha256']:
                bad.append(f'{bp.name}: source bundle sha256 changed since the rob run')
        cf = Path(root) / (e['prefix'] + '_constr_targets.csv')
        pop = inputs['populations'].get(str(e['seed']))
        if cf.exists() and pop is not None:
            ids = set(pd.read_csv(cf, usecols=['population_id']).population_id.astype(str))
            if ids != {str(pop['population_id'])}:
                bad.append(f'{bp.name}: constructive population_id {sorted(ids)} != current {pop["population_id"]}')
    if bad:
        raise RuntimeError('rob inputs changed since the rob runs: ' + '; '.join(bad[:5]))


def bandre_source_check(reg, root):
    """M6: the bandre registry is a copy of the sat registry; refuse when the sat registry changed after it."""
    src = reg.get('source_registry')
    if not src:
        raise ValueError('bandre registry without its source (sat) registry: regenerate it (mlj_stage5x.queue)')
    if AN5_sha(Path(root) / src) != reg.get('source_registry_sha256'):
        raise ValueError(f'bandre: {src} changed since the bandre registry was written')


def main(argv=None):
    if (argv if argv is not None else __import__('sys').argv[1:])[:1] == ['rob-inputs']:
        return rob_inputs_main((argv if argv is not None else __import__('sys').argv[1:])[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('experiment', choices=['fresh', 'rob', 'svb', 'bandre', 'cost61'])
    ap.add_argument('--registry', required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--root', default='.'); ap.add_argument('--no-validate', action='store_true')
    a = ap.parse_args(argv)
    from mlj_stage5x import common as C
    C.init('dense', 'one')
    reg = json.loads(Path(a.registry).read_text())
    if reg['experiment'] != a.experiment:
        raise ValueError('registry belongs to another experiment')
    config = {'experiment': a.experiment, 'registry_sha256': C.P.file_sha256(a.registry),
              'analysis_py_sha256': C.file_digest(__file__), 'analysis_deps_sha256': analysis_deps(),
              'n_boot': C.N_BOOT, 'boot_seed': C.BOOT_SEED}
    if a.experiment == 'bandre':                        # M6: provenance of the inherited sat registry
        bandre_source_check(reg, a.root)
        config['source_registry_sha256'] = reg['source_registry_sha256']
    if a.experiment == 'rob':                           # M7: inputs checked BEFORE the identity is fixed
        pairs = [(e['arm'], int(e['seed'])) for e in reg['entries'] if e['kind'] == 'rob']
        config['rob_inputs'] = rob_inputs_check(pairs, a.root)
    if C.preflight(a.out_prefix, 'mlj_s5x_analysis', config):
        return
    if not a.no_validate and a.experiment in ('fresh', 'rob', 'svb', 'bandre'):
        from mlj_stage5 import common as C5
        for e in reg['entries'] + (reg.get('excluded', []) if a.experiment == 'bandre' else []):
            bp = Path(a.root) / (e['prefix'] + ('_excluded' if e.get('excluded') else '') + '_bundle.json')
            if C.P.file_sha256(bp) != e['sha256']:
                raise ValueError(f'{bp.name}: changed since the registry was written')
            if a.experiment == 'bandre':                 # M6: sat entries are Stage 5 bundles (S3: their own validator)
                C5.validate_bundle(bp, links=False)
            else:
                validate_linked(bp)                      # S3: linked mlj_s5_* inputs by the Stage 5 validator
    if a.experiment == 'rob' and not a.no_validate:
        rob_bundle_crosscheck(reg, a.root, config['rob_inputs'])
    fn = {'fresh': an_fresh, 'rob': an_rob, 'svb': an_svb, 'bandre': an_bandre, 'cost61': an_cost61}[a.experiment]
    tables, meta = fn(reg, a.root)
    C.write_artifacts(a.out_prefix, 'mlj_s5x_analysis', config, tables, extra_files=[Path(a.registry)],
                      metadata={**meta, 'n_entries': len(reg['entries']), 'failed_jobs': reg.get('failed_jobs', []),
                                'missing': reg.get('missing', []), 'subset': bool(reg.get('subset')),
                                **({'source_registry': reg.get('source_registry'),
                                    'source_registry_sha256': reg.get('source_registry_sha256')}
                                   if a.experiment == 'bandre' else {})})


def rob_inputs_main(argv):
    """`python -m mlj_stage5x.analysis rob-inputs [--seeds 0-19] [--learners ...] [--root .] [--out JSON]`: the M7 input
    check on its own (before / after the rob jobs); exit 1 on any mismatch. Writes JSON only when --out is given."""
    from mlj_stage5x import common as C
    from mlj_stage5x import rob_run as RB
    ap = argparse.ArgumentParser(prog='mlj_stage5x.analysis rob-inputs')
    ap.add_argument('--seeds', default='0-19'); ap.add_argument('--learners', nargs='*', default=list(RB.LEARNERS))
    ap.add_argument('--root', default='.'); ap.add_argument('--out'); ap.add_argument('--no-constr', action='store_true')
    a = ap.parse_args(argv)
    lo, _, hi = a.seeds.partition('-'); seeds = range(int(lo), int(hi or lo) + 1)
    C.init('dense', 'one')
    try:
        rec = rob_inputs_check([(L, s) for L in a.learners for s in seeds], a.root, constr=not a.no_constr)
    except (ValueError, RuntimeError, OSError, KeyError) as e:
        print(f'rob-inputs: FAILED: {e}'); return 1
    rec['analysis_py_sha256'] = C.file_digest(__file__)
    if a.out:
        C.P.atomic_write_text(a.out, json.dumps(rec, indent=1))
    n = sum(v is not None for v in rec['sources'].values())
    print(f'rob-inputs: ok ({n} source bundles / checkpoints, {len(rec["populations"])} populations)' + (f' -> {a.out}' if a.out else ''))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
