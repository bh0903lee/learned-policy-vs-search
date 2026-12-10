"""Stage 5 analyses (plan §5 as replaced by §10-5, §11, §11.4). Outside the producer digest (records its sha256).

Common rules: per-seed twelve-band mean (connected 380 benchmark targets; fam: the 160 targets of a cell), seed-level
percentile bootstrap with one index matrix per number of seeds (10,000 resamples, default_rng(20261119);
mlj_stage4.reanalysis.boot_index), paired-t intervals, Bonferroni = paired-t interval at 1 - 0.05 / m. The pure
Stage 4 functions (Arm, control, contrast, effect, levels, break_even) are imported, not copied.

sat   * saturation on the x4 step (dagger_tight D16 - D4; value_PE and PPO D64 - D16; plan §10-5): TOST with the 90%
        bootstrap CI and margin +-3 pp -> 'saturated'; else 95% CI low > 0 -> 'still rising'; else 'undetermined'
        and the 95% CI upper bound is reported. Learner-wise claims, no multiplicity correction (stated in the table).
        Fewer than 20 seeds -> 'interim' (verdict_status / verdict_reported 'interim: <verdict>'); fewer than 2 ->
        'insufficient_data' without a CI (audit 11-27 M4).
      * power table (first table of the report): the seed SD of the Stage 4 step of the same width, the 90% CI half
        width at n = 20 and the largest |mean| that could still be declared saturated.
      * top multiplier - W-greedy K6, - K8, - beam (Stage 1 b1_beam, B4 K6), Bonferroni m = 9.
      * full curves (levels), training CPU-h and oracle calls, break-even per learner with its own inference calls
        (value 421, others 61) against the W-greedy K ladder charged 1 + (K + 1) T and 1 + K T (T = 60).
famb  per cell (own / deg x 7 families): C1' = W-greedy - tight D4, C2' = tight D4 - random, G = D4 - 1x, m = 14;
      counts of cells with C1' upper < 0 / interval containing 0 / lower > 0 (bootstrap and Bonferroni); family means
      per construction with and without floor cells (W-greedy < 5%).
srch  (post hoc design) cost curves of every search arm recomputed on one call grid from hit_oracle_* on the 380
      connected targets; pre-check: Stage 1 W-greedy K6 recomputed = Stage 4 wgreedy_K6; learner - search contrasts;
      crossover K* (W-greedy K = learner) with a seed-paired bootstrap CI over all resamples (censored resamples at
      their bounds: '<= K1' / '> K32'; the interior-only interval is reported as conditional; audit 11-27 M5); pre-fixed reading of tight D4 vs K32
      (full-pool W-greedy).
gridb per cell (N200 k4/k8/k10, N400 k6, N800 k6): D4 - W-greedy K6 and D4 - K32 with Bonferroni over cells x
      {K6, K32}, m = 10 fixed by the plan (a failed cell is reported 'missing', m is not reduced; audit 11-27 M3);
      decision per cell (plan §12.4-7): Bonferroni lower > 0 'exceeds', interval contains 0 'indistinguishable', upper
      < 0 'below', no finite interval 'insufficient_data'; descriptive D4 - 1x, - random, - teacher (wl1 K8), - frozen
      benchmark D4 (in-cell training vs transfer).
realb per network x construction, model seed s paired with start s; per-cell intervals are conditional on that
      network's target; Bonferroni m = 22 cells x {K6, K32} x 5 planned learners = 220 fixed (missing contrasts
      listed as 'missing'); floor rule: W-greedy K32 < 5% cells leave the pooled contrasts (listed); pooled with the
      network as unit (n <= 11): mean of network means, exact sign-flip p, Wilcoxon p, two-level bootstrap, k of n
      positive; frozen N = 200 policies are 'transfer'; own_dagger_1x is trained on the network's own starts.
diag  B4 ranking (pairwise accuracy, top-1, regret) per scorer and budget, paired budget differences, best-of-k
      regret and the equivalent k of each scorer, score-sign check; full-pool replay: chosen-candidate regret vs the
      W-greedy K6 choice and vs the expected best of a random 6-subset. S4 / value_PE measure candidates (reported
      apart); the 'without measuring candidates' reading uses tight DAgger and PPO only.

CLI (from direction5):  python -m mlj_stage5.analysis <sat|famb|srch|diag> --registry <json> --out-prefix <prefix>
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

BANDS = AN4.BANDS
HIT = AN4.HIT
S1, S2, S4 = 'results/mlj_s1_r_mlj_s1', 'results/mlj_s2_r_mlj_s2', 'results/mlj_s4_r_mlj_s4'
ROOT_S5 = 'results/mlj_s5_r_mlj_s5'
SEEDS = list(range(20))
T = 60
MARGIN = 3.0
FLOOR = 5.0
INFER_CALLS = {'value_fiedler': 421, 'S4': 421, 'dagger_tight': 61, 'ppo': 61}
MEASURES_CANDIDATES = ('value_fiedler', 'S4')
TOP = {'dagger_tight': 16, 'value_fiedler': 64, 'ppo': 64}
MID = {'dagger_tight': 4, 'value_fiedler': 16, 'ppo': 16}
# Stage 4 points of every curve (seed 2 of the D16 arms is filled from the Stage 5 refill)
S4_ARMS = {('dagger_tight', '1x'): S1 + '_a2eval_dagger_tight_seed{s}', ('dagger_tight', 'U4'): S4 + '_bud_dagger_tight_U4_seed{s}',
           ('dagger_tight', 'D4'): S4 + '_bud_dagger_tight_D4_seed{s}',
           ('value_fiedler', '1x'): S4 + '_bud_value_fiedler_U1_seed{s}', ('value_fiedler', 'D4'): S4 + '_bud_value_fiedler_D4_seed{s}',
           ('value_fiedler', 'D16'): S4 + '_bud_value_fiedler_D16_seed{s}',
           ('ppo', '1x'): S2 + '_a5final_seed{s}', ('ppo', 'D4'): S4 + '_bud_ppo_D4_seed{s}', ('ppo', 'D16'): S4 + '_bud_ppo_D16_seed{s}',
           ('S4', '1x'): S4 + '_bud_S4_U1_seed{s}', ('S4', 'D4'): S4 + '_bud_S4_D4_seed{s}', ('S4', 'D16'): S4 + '_bud_S4_D16_seed{s}'}
# Stage 4 steps used for the power table (same x4 width)
POWER_STEP = {'dagger_tight': (('dagger_tight', 'D4'), ('dagger_tight', '1x')),          # x4 step (review minor)
              'value_fiedler': (('value_fiedler', 'D16'), ('value_fiedler', 'D4')),
              'ppo': (('ppo', 'D16'), ('ppo', 'D4'))}
SEARCH = {'wgreedy_K6': S1 + '_matched_greedy_W_k6_seed{s}', 'wgreedy_K8': S1 + '_matched_greedy_W_k8_seed{s}',
          'beam_B4K6': S1 + '_b1_beam_seed{s}'}
COST_BATCH = S4 + '_cost_batch_seed{s}'
SRCH_ARMS = {'srch_k12': 'wgreedy_K12', 'srch_k16': 'wgreedy_K16', 'srch_k32': 'wgreedy_K32', 'srch_b8k6': 'beam_B8K6',
             'srch_b4k12': 'beam_B4K12'}
K_OF = {'wgreedy_K1': 1, 'wgreedy_K2': 2, 'wgreedy_K3': 3, 'wgreedy_K4': 4, 'wgreedy_K6': 6, 'wgreedy_K8': 8,
        'wgreedy_K12': 12, 'wgreedy_K16': 16, 'wgreedy_K32': 32}
GRID = [61, 121, 181, 241, 301, 361, 421, 481, 541, 721, 960, 1201, 1423, 1621, 1981, 2401, 2881]
effect, contrast, Arm, control = AN4.effect, AN4.contrast, AN4.Arm, AN4.control


def connected(root, seeds=SEEDS):
    return AN4._bank_connected(Path(root) / 'results' / 'g0bank_r_mlj', seeds) if (Path(root) / 'results/g0bank_r_mlj').exists() \
        else AN4._bank_connected('results/g0bank_r_mlj', seeds)


def boot_ci(v, level):
    v = np.asarray(v, float); idx = AN4.idx_for(len(v)); m = v[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


N_FULL = 20                                    # planned seed pairs of a saturation step


def saturation(v, margin=MARGIN):
    """(verdict, record) of a per-seed step vector (plan §10-5). Audit 11-27 M4: fewer than 2 finite pairs ->
    'insufficient_data' (no CI; n = 0 never crashes); 2 <= n < 20 -> the rule output with verdict_status 'interim'
    (provisional, the report shows 'interim: <verdict>'); n >= 20 -> 'final'. The +-3 pp rule and endpoints are unchanged."""
    v = np.asarray(v, float); v = v[np.isfinite(v)]; n = len(v)
    base = {'n': n, 'interim': int(n < N_FULL), 'margin_pp': margin,
            'multiplicity': 'none (learner-wise claim; TOST alpha 0.05 per learner)'}
    if n < 2:
        return 'insufficient_data', {'mean': float(v.mean()) if n else np.nan, 'ci90_lo': np.nan, 'ci90_hi': np.nan,
                                     'ci95_lo': np.nan, 'ci95_hi': np.nan, **base, 'max_further_gain_pp': np.nan,
                                     'verdict_status': 'no verdict (fewer than 2 seed pairs)',
                                     'verdict_reported': 'insufficient_data'}
    lo90, hi90 = boot_ci(v, 0.90); lo95, hi95 = boot_ci(v, 0.95)
    if -margin <= lo90 and hi90 <= margin:
        verdict = 'saturated'
    elif lo95 > 0:
        verdict = 'still rising'
    else:
        verdict = 'undetermined'
    status = 'final' if n >= N_FULL else f'interim (n = {n} < {N_FULL}; provisional)'
    return verdict, {'mean': float(v.mean()), 'ci90_lo': lo90, 'ci90_hi': hi90, 'ci95_lo': lo95, 'ci95_hi': hi95, **base,
                     'max_further_gain_pp': hi95 if verdict == 'undetermined' else np.nan,
                     'verdict_status': status, 'verdict_reported': verdict if n >= N_FULL else f'interim: {verdict}'}


def power_row(sd, n=20, margin=MARGIN):
    hw = float(sps.t.ppf(0.95, n - 1)) * sd / np.sqrt(n)
    return {'seed_sd_pp': sd, 'n': n, 'ci90_halfwidth_pp': hw, 'max_abs_mean_for_saturated_pp': margin - hw}


def merge_arm(name, *arms):
    out = Arm(name)
    for a in arms:
        for s, d in a.t.items():
            out.t.setdefault(s, d)
    return out


def reg_arms(reg, root, conn, key):
    arms = {}
    for e in reg['entries']:
        if e['kind'] in ('arm',):
            k = key(e)
            if k is None:
                continue
            d = AN4.read_targets(e['prefix'], root)
            if 'g0_connected' not in d and 'family' not in d:
                d = d.assign(g0_connected=d.target_id.isin(conn[e['seed']]).astype(int))
            arms.setdefault(k, Arm(str(k))).add(e['seed'], d)
    return arms


def train_rows(prefixes, root):
    rows = []
    for p in prefixes:
        f = Path(root) / (p + '_train.csv')
        if f.exists():
            rows.append(pd.read_csv(f).iloc[0])
    return pd.DataFrame(rows)


def rate_by_seed(df):
    return AN4.seed_stats(df)


# ───────────────────────────── W-greedy ladder (levels at T = 60) ─────────────────────────────
def ladder(root, conn, seeds=SEEDS, srch=None):
    """{arm: Arm} of the W-greedy K ladder and the beams: K1-4 (Stage 4 cost batch), K6 / K8 / beam B4K6 (Stage 1),
    K12 / 16 / 32, beam B8K6 / B4K12 (srch)."""
    out = {k: control(k, p, seeds, root, conn) for k, p in SEARCH.items()}
    for K in (1, 2, 3, 4):
        a = Arm(f'wgreedy_K{K}')
        for s in seeds:
            f = Path(root) / (COST_BATCH.format(s=s) + '_targets.csv')
            if f.exists():
                d = pd.read_csv(f, low_memory=False)
                a.add(s, d[d.arm == f'wgreedy{K}'])
        if a.t:
            out[a.name] = a
    for k, a in (srch or {}).items():
        out[SRCH_ARMS.get(k, k)] = a
    return out


def wg_curve(levels, accounting):
    """(calls per target, rates) of the W-greedy K ladder (monotone envelope) for break-even."""
    ks = sorted((K_OF[k], v) for k, v in levels.items() if k in K_OF)
    calls = [1 + ((K + 1) if accounting == 'K+1' else K) * T for K, _ in ks]
    return calls, list(np.maximum.accumulate([v for _, v in ks]))


# ───────────────────────────── sat ─────────────────────────────
SAT_REG = f'{ROOT_S5}_sat_registry.json'
SRCH_REG = f'{ROOT_S5}_srch_registry.json'
S4_COLLECT = {'1x': S4 + '_bud_S4collect_U1_seed{s}', 'D4': S4 + '_bud_S4collect_D4_seed{s}',
              'D16': S4 + '_bud_S4collect_D16_seed{s}'}


def read_reg(path, root):
    p = Path(root) / path
    return json.loads(p.read_text()) if p.exists() else {'entries': []}


def curves(sat_reg, root, conn):
    """{(learner, point): Arm}: Stage 1/2/4 stored points + the Stage 5 sat arms (the seed-2 D16 refills merged)."""
    new = reg_arms(sat_reg, root, conn, lambda e: (e['learner'], f'D{e["mult"]}') if e.get('learner') else None)
    cur = {}
    for (L, pt), pat in S4_ARMS.items():
        a = control(f'{L}_{pt}', pat, SEEDS, root, conn)
        if (L, pt) in new:
            a = merge_arm(a.name, a, new[(L, pt)])
        cur[(L, pt)] = a
    for k, a in new.items():
        cur.setdefault(k, a)
    return cur


def srch_arms(srch_reg, root, conn):
    out = {}
    for e in srch_reg['entries']:
        if e['kind'] == 'srch':
            d = AN4.read_targets(e['prefix'], root)
            d = d.assign(g0_connected=d.target_id.isin(conn[e['seed']]).astype(int))
            out.setdefault(e['arm'], Arm(e['arm'])).add(e['seed'], d)
    return out


def collect_calls(L, pt, seeds, sat_reg, root):
    """S4 training oracle calls of the collection stage (review 8): Stage 4 collect bundles, Stage 5 refill collect."""
    if L != 'S4':
        return {}
    out = {}
    for s in seeds:
        pre = None
        for e in sat_reg['entries']:
            if e.get('learner') == 'S4' and e['seed'] == s and f'D{e.get("mult")}' == pt and e['kind'] == 'arm':
                pre = e['prefix'].replace('_sat_S4_', '_sat_S4collect_')
        pre = pre or (S4_COLLECT[pt].format(s=s) if pt in S4_COLLECT else None)
        f = Path(root) / f'{pre}_timing.csv' if pre else None
        if f is not None and f.exists():
            t = pd.read_csv(f)
            out[s] = float(t.loc[t.phase == 'collect', 'oracle_calls'].sum())
    return out


def breakeven_rows(cur, lev, sat_reg, root):
    be, cpu = [], []
    for (L, pt), a in sorted(cur.items()):
        pats = [S4_ARMS[(L, pt)].format(s=s) for s in a.t] if (L, pt) in S4_ARMS else []
        pats += [e['prefix'] for e in sat_reg['entries'] if e.get('learner') == L and f'D{e.get("mult")}' == pt]
        tr = train_rows(dict.fromkeys(pats), root)
        if not len(tr) or 'train_oracle_calls' not in tr:
            continue
        cc = collect_calls(L, pt, sorted(a.t), sat_reg, root)
        train_calls = float(tr.train_oracle_calls.mean()) + (float(np.mean(list(cc.values()))) if cc else 0.0)
        cpu.append({'arm': f'{L}_{pt}', 'n': len(tr), 'train_cpu_h_mean': float(tr.train_cpu_s.mean() / 3600),
                    'train_cpu_h_total': float(tr.train_cpu_s.sum() / 3600), 'train_oracle_calls_mean': train_calls,
                    'collect_calls_mean': float(np.mean(list(cc.values()))) if cc else 0.0,
                    'teacher_calls_mean': float(tr.d_teacher_calls.mean()) if 'd_teacher_calls' in tr else np.nan,
                    'max_rss_mb_max': float(tr.train_max_rss_mb.max()) if 'train_max_rss_mb' in tr else np.nan})
        for acc in ('K+1', 'K'):
            calls, rates = wg_curve(lev, acc)
            if len(calls) >= 2:
                r = RA.break_even(train_calls, INFER_CALLS.get(L, 61), float(lev.get(f'{L}_{pt}', np.nan)), calls, rates)
                be.append({'arm': f'{L}_{pt}', 'accounting': f'W-greedy charged 1 + ({acc}) T', 'inference_calls': INFER_CALLS.get(L, 61),
                           'ladder': json.dumps(sorted(K_OF[k] for k in lev if k in K_OF)),
                           'candidate_measuring': int(L in MEASURES_CANDIDATES), **r})
    return be, cpu


def an_sat(reg, root):
    conn = connected(root)
    cur = curves(reg, root, conn)
    lad = ladder(root, conn, srch=srch_arms(read_reg(SRCH_REG, root), root, conn))
    rows, sat, power, notes = [], [], [], []
    for L in TOP:
        top, mid = cur.get((L, f'D{TOP[L]}')), cur.get((L, f'D{MID[L]}'))
        if top is None or mid is None or not top.t:
            notes.append(f'{L}: top or mid point missing'); continue
        ss = sorted(set(top.t) & set(mid.t))
        v = top.series(ss) - mid.series(ss)
        verdict, rec = saturation(v)
        sat.append({'learner': L, 'step': f'D{TOP[L]} - D{MID[L]}', 'verdict': verdict, **rec,
                    'candidate_measuring': int(L in MEASURES_CANDIDATES)})
        a, b = POWER_STEP[L]
        if a in cur and b in cur:
            s2 = sorted(set(cur[a].t) & set(cur[b].t))
            d = cur[a].series(s2) - cur[b].series(s2)
            power.append({'learner': L, 'stage4_step': f'{a[1]} - {b[1]}', **power_row(float(np.nanstd(d, ddof=1)))})
        for ref in ('wgreedy_K6', 'wgreedy_K8', 'beam_B4K6'):
            if ref in lad:
                s3 = sorted(set(top.t) & set(lad[ref].t))
                rows += contrast(top, lad[ref], s3, 9, f'{L}_D{TOP[L]}_minus_{ref}', 'sat_vs_search', learner=L)
    curve = AN4.levels({**{f'{L}_{pt}': a for (L, pt), a in cur.items()}, **lad}, SEEDS)
    lev = dict(zip(curve.arm, curve['mean']))
    be, cpu = breakeven_rows(cur, lev, reg, root)
    return {'saturation': pd.DataFrame(sat or [{'learner': ''}]), 'power': pd.DataFrame(power or [{'learner': ''}]),
            'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'levels': curve, 'breakeven': pd.DataFrame(be or [{'arm': ''}]),
            'cpu': pd.DataFrame(cpu or [{'arm': ''}])}, {'notes': notes, 'ladder': sorted(k for k in lad)}


# ───────────────────────────── famb ─────────────────────────────
def an_famb(reg, root):
    from mlj_stage4 import families as FAM
    seeds = list(range(60000, 60020))
    reg4 = json.loads((Path(root) / f'{S4}_fam_registry.json').read_text())
    s4 = AN4.load_arms(reg4, root, keep=lambda e: e['kind'] == 'arm' and e['arm'] in
                       {f'{st}_{x}' for st in ('own', 'deg') for x in ('one_wgreedy', 'one_random', 'dec_dagger_tight')})
    s5 = AN4.load_arms(reg, root, key=lambda e: f'{e["start"]}_famb_D4', keep=lambda e: e['kind'] == 'arm')

    def cell(a, fam):
        c = Arm(a.name)
        for s, d in a.t.items():
            if (d.family == fam).any():
                c.add(s, AN4.fam_cell(d, fam))
        return c
    rows, cells, means = [], [], []
    for st in ('own', 'deg'):
        need = {'wg': f'{st}_one_wgreedy', 'rd': f'{st}_one_random', 'x1': f'{st}_dec_dagger_tight'}
        if any(k not in s4 for k in need.values()) or f'{st}_famb_D4' not in s5:
            continue
        per = {'C1p': [], 'C2p': [], 'G': []}; floor_flags = []
        for fam in FAM.FAMILIES:
            a = {k: cell(s4[v], fam) for k, v in need.items()}; d4 = cell(s5[f'{st}_famb_D4'], fam)
            ss = sorted(set(d4.t) & set(a['wg'].t) & set(a['rd'].t) & set(a['x1'].t))
            r = {}
            for cn, (x, y) in {'C1p': (a['wg'], d4), 'C2p': (d4, a['rd']), 'G': (d4, a['x1'])}.items():
                rr = contrast(x, y, ss, 14, f'{cn}_{st}_{fam}', f'famb_{cn}', start=st, target_family=fam, contrast=cn)
                rows += rr; r[cn] = rr[0]
                per[cn].append(pd.Series(x.series(ss) - y.series(ss), index=ss, name=fam))   # keyed by seed (S5)
            wg = float(np.nanmean(a['wg'].series(ss))); fl = int(wg < FLOOR); floor_flags.append(fl)
            cells.append({'start': st, 'family': fam, 'n_seeds': len(ss), 'wgreedy': wg, 'random': float(np.nanmean(a['rd'].series(ss))),
                          'dagger_tight_1x': float(np.nanmean(a['x1'].series(ss))), 'dagger_tight_D4': float(np.nanmean(d4.series(ss))),
                          'floor': fl, 'C1p_mean': r['C1p']['mean'], 'C1p_ci_lo': r['C1p']['ci_lo'], 'C1p_ci_hi': r['C1p']['ci_hi'],
                          'C1p_bonf_lo': r['C1p']['bonf_lo'], 'C1p_bonf_hi': r['C1p']['bonf_hi']})
        for cn, vs in per.items():
            if not vs:
                continue
            fm = family_mean_by_seed(vs, floor_flags)
            for lab, (v, nc, seeds_used) in fm.items():
                means.append(effect(v, None, id=f'{cn}_{st}_family_mean_{lab}', start=st, contrast=cn,
                                    floor_cells='included' if lab == 'all' else 'excluded', n_cells=nc,
                                    seeds=json.dumps(seeds_used)))
    cd = pd.DataFrame(cells or [{'start': '', 'family': ''}])
    counts = []
    if len(cells):
        for lab, lo, hi in (('bootstrap 95% CI', 'C1p_ci_lo', 'C1p_ci_hi'), ('Bonferroni m=14', 'C1p_bonf_lo', 'C1p_bonf_hi')):
            counts.append({'interval': lab, 'n_cells': len(cd), 'learner_ahead_hi_lt_0': int((cd[hi] < 0).sum()),
                           'contains_0': int(((cd[lo] <= 0) & (cd[hi] >= 0)).sum()), 'greedy_ahead_lo_gt_0': int((cd[lo] > 0).sum()),
                           'n_floor': int(cd.floor.sum())})
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'cells': cd, 'counts': pd.DataFrame(counts or [{'interval': ''}]),
            'family_means': pd.DataFrame(means or [{'id': ''}])}, \
        {'claim_scope': 'same total data as bud D4; per-family data 1/6 of bud D4'}


def family_mean_by_seed(per_family, floor_flags):
    """Audit 11-27 S5: per-family difference Series (index = seed id) joined BY SEED; the family mean of a seed is taken
    only over seeds present in every family of the set (all families; non-floor families), never by position.
    -> {'all' | 'nofloor': (per-seed family means, n_cells, seeds)}."""
    M = pd.concat(per_family, axis=1, join='outer')          # rows = seeds, columns = families
    keep = np.array(floor_flags) == 0
    out = {}
    for lab, cols in (('all', np.ones(M.shape[1], bool)), ('nofloor', keep)):
        if not cols.any():
            continue
        sub = M.loc[:, cols].dropna(axis=0, how='any')
        out[lab] = (sub.mean(axis=1).to_numpy(), int(cols.sum()), [int(x) for x in sub.index])
    return out


# ───────────────────────────── srch ─────────────────────────────
def cut_rate(df, budget):
    d = df[df.g0_connected == 1] if 'g0_connected' in df else df
    ho = d[[f'hit_oracle_{b}' for b in BANDS]].to_numpy()
    return float(100 * np.mean([RA.truncation(ho[:, j], budget).mean() for j in range(ho.shape[1])]))


def srch_precheck(root='.'):
    conn = connected(root)
    k6 = control('wgreedy_K6', SEARCH['wgreedy_K6'], SEEDS, root, conn)
    v = k6.series(SEEDS)
    lv = pd.read_csv(Path(root) / f'{S4}_bud_analysis_levels.csv', float_precision='round_trip').set_index('arm')
    ref = float(lv.loc['wgreedy_K6', 'mean'])
    return {'recomputed': float(np.mean(v)), 'stage4': ref, 'n_seeds': int(np.isfinite(v).sum()),
            'abs_diff': abs(float(np.mean(v)) - ref), 'ok': bool(abs(float(np.mean(v)) - ref) < 1e-9)}


def crossover(learner, wg, ks, seeds, idx=None):
    """K* where mean(W-greedy K) - mean(learner) crosses 0, linear in K between ladder points. Returns (K*, censor)."""
    def kstar(rows):
        g = wg[rows].mean(axis=0) - learner[rows].mean()
        if g[0] >= 0:
            return ks[0], 'at_or_below_K1'
        if g[-1] < 0:
            return np.nan, f'above_K{ks[-1]}'
        i = int(np.argmax(g >= 0))
        return ks[i - 1] + (0 - g[i - 1]) / (g[i] - g[i - 1]) * (ks[i] - ks[i - 1]), 'interior'
    k0, c0 = kstar(np.arange(len(seeds)))
    idx = AN4.idx_for(len(seeds)) if idx is None else idx
    bs = [kstar(r) for r in idx]
    fin = np.array([k for k, c in bs if c == 'interior'])
    # audit 11-27 M5: the K* CI is taken over ALL resamples; a censored resample is placed at its bound (at or below
    # K1 -> K1, above the largest K -> +inf), so a CI end inside censored mass is reported as '<= K1' / '> K<max>'.
    # The interval over the interior resamples only is kept as a CONDITIONAL interval (never the K* CI).
    big = float(ks[-1]) * 1e6                          # stands for '> K max' (any value above ks[-1] is censored)
    allk = np.array([k if c == 'interior' else (ks[0] if c == 'at_or_below_K1' else big) for k, c in bs], float)
    lo, hi = (float(x) for x in np.quantile(allk, [0.025, 0.975]))
    lo, hi = (np.inf if lo > ks[-1] else lo), (np.inf if hi > ks[-1] else hi)

    def lab(x):
        if not np.isfinite(x):
            return f'> K{ks[-1]}'
        if x <= ks[0]:
            return f'<= K{ks[0]}'
        return f'{x:.2f}'
    return {'K_star': k0, 'censor': c0, 'boot_interior_share': float(len(fin) / len(bs)),
            'boot_above_share': float(np.mean([c.startswith('above') for _, c in bs])),
            'boot_below_share': float(np.mean([c == 'at_or_below_K1' for _, c in bs])),
            'ci_lo': lo if np.isfinite(lo) else np.nan, 'ci_hi': hi if np.isfinite(hi) else np.nan,
            'ci_lo_label': lab(lo), 'ci_hi_label': lab(hi),
            'ci_censored': int(not np.isfinite(hi) or lo <= ks[0]),
            'ci_note': 'percentile 95% over all resamples; censored resamples at their bounds (<= K1, > K max)',
            'cond_interior_ci_lo': float(np.quantile(fin, 0.025)) if len(fin) else np.nan,
            'cond_interior_ci_hi': float(np.quantile(fin, 0.975)) if len(fin) else np.nan}


def an_srch(reg, root):
    pre = srch_precheck(root)
    if not pre['ok']:
        raise RuntimeError(f'srch pre-check failed: Stage 1 K6 {pre["recomputed"]} != Stage 4 {pre["stage4"]}')
    conn = connected(root)
    srch = {}
    for e in reg['entries']:
        if e['kind'] == 'srch':
            d = AN4.read_targets(e['prefix'], root)
            d = d.assign(g0_connected=d.target_id.isin(conn[e['seed']]).astype(int))
            srch.setdefault(e['arm'], Arm(e['arm'])).add(e['seed'], d)
    lad = ladder(root, conn, srch=srch)
    curve = []
    for k, a in sorted(lad.items()):
        ss = sorted(a.t)
        for B in GRID:
            curve.append({**effect(np.array([cut_rate(a.t[s], B) for s in ss]), None, arm=k, budget=B),
                          'calls_mean': float(pd.concat(a.t.values()).query('g0_connected == 1').oracle_total.mean())})
    cur = curves(read_reg(SAT_REG, root), root, conn)                  # review 5: Stage 5 endpoints included
    learners = {f'{L}_{pt}': a for (L, pt), a in cur.items()
                if (L, pt) in {('dagger_tight', 'D4'), ('dagger_tight', 'D8'), ('dagger_tight', 'D16'), ('value_fiedler', 'D16'),
                               ('value_fiedler', 'D64'), ('ppo', 'D16'), ('ppo', 'D64'), ('S4', 'D16')} and a.t}
    rows, cross = [], []
    for name, la in learners.items():
        for k, a in sorted(lad.items()):
            ss = sorted(set(la.t) & set(a.t))
            if len(ss) >= 2:
                rows += [dict(r, design='post hoc') for r in contrast(la, a, ss, None, f'{name}_minus_{k}', 'srch_descriptive')]
    ks_avail = sorted((K_OF[k], k) for k in lad if k in K_OF)
    for name in ('dagger_tight_D4', 'dagger_tight_D16', 'ppo_D64', 'value_fiedler_D64'):
        la = learners.get(name)
        if la is None:
            continue
        ss = sorted(set(la.t).intersection(*[set(lad[k].t) for _, k in ks_avail]))
        if len(ss) < 2:
            continue
        W = np.column_stack([lad[k].series(ss) for _, k in ks_avail]); Lv = la.series(ss)
        cross.append({'learner': name, 'n_seeds': len(ss), 'ladder': json.dumps([K for K, _ in ks_avail]),
                      **crossover(Lv, W, [K for K, _ in ks_avail], ss), 'design': 'post hoc'})
    reading = []
    d4 = learners.get('dagger_tight_D4')
    if d4 is not None and 'wgreedy_K32' in lad:
        ss = sorted(set(d4.t) & set(lad['wgreedy_K32'].t))
        e = effect(d4.series(ss) - lad['wgreedy_K32'].series(ss), None, id='dagger_tight_D4_minus_wgreedy_K32_fullpool')
        e['reading'] = ('(a) below full-pool W-greedy: the gain is ranking the whole pool without measuring it' if e['ci_hi'] < 0 else
                        '(b) at or above full-pool W-greedy: more than one-step information was learned' if e['ci_lo'] > 0 else
                        'undetermined (interval contains 0)')
        reading.append(e)
    lev = dict(zip(*[AN4.levels({**learners, **lad}, SEEDS)[c] for c in ('arm', 'mean')]))
    be, _ = breakeven_rows({k: v for k, v in cur.items() if f'{k[0]}_{k[1]}' in learners}, lev, read_reg(SAT_REG, root), root)
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'curve': pd.DataFrame(curve or [{'arm': ''}]),
            'crossover': pd.DataFrame(cross or [{'learner': ''}]), 'reading': pd.DataFrame(reading or [{'id': ''}]),
            'breakeven': pd.DataFrame(be or [{'arm': ''}]), 'precheck': pd.DataFrame([pre])}, {'label': 'post hoc design (chosen after Stage 4 results)', 'precheck': pre}


# ───────────────────────────── diag ─────────────────────────────
def k_equiv(regret, bestofk):
    """Smallest (interpolated) k whose expected best-of-k regret <= the scorer's regret (k = 1..8)."""
    k = bestofk.k.to_numpy(); r = bestofk.exp_regret_W.to_numpy()
    if regret >= r[0]:
        return 1.0
    if regret < r[-1]:
        return np.nan
    i = int(np.argmax(r <= regret))
    return float(k[i - 1] + (r[i - 1] - regret) / (r[i - 1] - r[i]) * (k[i] - k[i - 1]))


def an_diag(reg, root):
    rk, bk, sc, rp = [], [], [], []
    for e in reg['entries']:
        pre = Path(root) / e['prefix']
        if e['kind'] == 'diag':
            rk.append(pd.read_csv(str(pre) + '_ranking.csv')); bk.append(pd.read_csv(str(pre) + '_bestofk.csv'))
            sc.append(pd.read_csv(str(pre) + '_signcheck.csv'))
        elif e['kind'] == 'replay':
            rp.append(pd.read_csv(str(pre) + '_summary.csv'))
    rows, lev, eq = [], [], []
    if rk:
        R = pd.concat(rk); R = R[(R.split == 'test')]
        B = pd.concat(bk); B = B[(B.split == 'test')]
        for src, g in R.groupby('source'):
            for name, h in g.groupby('scorer'):
                for met in ('pair_acc', 'top1', 'regret_W'):
                    v = h.set_index('seed')[met]
                    lev.append(effect(v.to_numpy(), None, scorer=name, source=src, metric=met,
                                      candidate_measuring=int(name.startswith(MEASURES_CANDIDATES))))
                if src == 'all':
                    bb = B[B.source == 'all'].groupby('k').exp_regret_W.mean().reset_index()
                    eq.append({'scorer': name, 'regret_W': float(h.regret_W.mean()), 'k_equiv': k_equiv(float(h.regret_W.mean()), bb)})
        piv = R[R.source == 'all'].pivot_table(index='seed', columns='scorer', values=['pair_acc', 'top1'])
        for met in ('pair_acc', 'top1'):
            for hi, lo in (('dagger_tight_D4', 'dagger_tight_1x'), ('dagger_tight_D16', 'dagger_tight_D4'), ('dagger_tight_D8', 'dagger_tight_D4'),
                           ('value_fiedler_D16', 'value_fiedler_U1'), ('value_fiedler_D64', 'value_fiedler_D16'),
                           ('ppo_D16', 'ppo_1x'), ('ppo_D64', 'ppo_D16'), ('S4_D16', 'S4_U1')):
                if (met, hi) in piv and (met, lo) in piv:
                    d = (piv[(met, hi)] - piv[(met, lo)]).dropna()
                    rows.append(effect(d.to_numpy(), None, id=f'{met}_{hi}_minus_{lo}', family='diag_budget', metric=met))
    best = pd.DataFrame()
    if bk:
        B = pd.concat(bk)
        best = B[B.split == 'test'].groupby(['source', 'k']).exp_regret_W.mean().reset_index()
    rep = []
    if rp:
        S = pd.concat(rp); S = S[S.population == 'connected']
        for name, g in S.groupby('name'):
            for met in ('mean_regret_policy', 'mean_regret_k6', 'mean_exp_regret_rand6', 'mean_policy_beats_k6', 'mean_top1_policy',
                        'mean_rank_policy'):
                rep.append(effect(g[met].to_numpy(), None, name=name, metric=met))
            rows.append(effect((g.mean_regret_policy - g.mean_regret_k6).to_numpy(), None, id=f'replay_{name}_policy_minus_k6_regret',
                               family='diag_replay'))
            rows.append(effect((g.mean_regret_policy - g.mean_exp_regret_rand6).to_numpy(), None,
                               id=f'replay_{name}_policy_minus_rand6_regret', family='diag_replay'))
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'ranking': pd.DataFrame(lev or [{'scorer': ''}]),
            'kequiv': pd.DataFrame(eq or [{'scorer': ''}]), 'bestofk': best if len(best) else pd.DataFrame([{'k': 0}]),
            'signcheck': pd.concat(sc) if sc else pd.DataFrame([{'scorer': ''}]),
            'replay': pd.DataFrame(rep or [{'name': ''}])}, \
        {'label': 'descriptive; post hoc design', 'note': 'S4 and value_PE measure candidates (inference ~ K+1 calls per step)'}


# ───────────────────────────── gridb ─────────────────────────────
GRID_CELLS = {'N200_k4': 20, 'N200_k8': 20, 'N200_k10': 20, 'N400_k6': 20, 'N800_k6': 10}
S3 = 'results/mlj_s3_r_mlj_s3'
GRID_REFS = ('wgreedy_K6', 'wgreedy_K32')
GRID_M = len(GRID_CELLS) * len(GRID_REFS)          # = 10 (plan §12.1 m = 8 + N800 cell, §12.4-2)
GRID_S3 = {'wgreedy_K6': S3 + '_a7_{c}_wgreedy_seed{s}', 'random': S3 + '_a7_{c}_random_seed{s}',
           'teacher_wl1_K8': S3 + '_a7_{c}_wl1_seed{s}', 'dagger_tight_1x': S3 + '_a7tight_{c}_seed{s}_dagger_tight'}


def decision(lo, hi):
    """Plan §12.4-7. Audit 11-27 S5: a missing / non-finite interval (too few seeds) is 'insufficient_data', never
    'indistinguishable'."""
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return 'insufficient_data'
    return 'exceeds' if lo > 0 else ('below' if hi < 0 else 'indistinguishable')


def an_gridb(reg, root):
    new = {}
    for e in reg['entries']:
        if e['kind'] == 'arm':
            d = AN4.read_targets(e['prefix'], root).assign(g0_connected=1)
            new.setdefault((e['cell'], e['arm']), Arm(f'{e["cell"]}_{e["arm"]}')).add(e['seed'], d)
    # audit 11-27 M3: the Bonferroni family is the PLANNED one (every cell x {K6, K32}, plan §12.1 / §12.4-2), not the
    # observed count; a planned contrast that cannot be computed is a 'missing' decision row
    m = GRID_M
    rows, dec, lev = [], [], []
    for c in GRID_CELLS:
        if (c, 'dagger_tight_D4') not in new:
            dec += [{'cell': c, 'reference': ref, 'mean': np.nan, 'bonf_lo': np.nan, 'bonf_hi': np.nan, 'n': 0,
                     'family_m': m, 'decision': 'missing'} for ref in GRID_REFS]
            continue
        seeds = list(range(50000, 50000 + GRID_CELLS[c]))
        arms = {k: v for (cc, k), v in new.items() if cc == c}
        for k, pat in GRID_S3.items():
            if k not in arms:
                a = Arm(f'{c}_{k}')
                for s in seeds:
                    f = Path(root) / (pat.format(c=c, s=s) + '_targets.csv')
                    if f.exists():
                        a.add(s, pd.read_csv(f, low_memory=False).assign(g0_connected=1))
                if a.t:
                    arms[k] = a
        d4 = arms['dagger_tight_D4']
        for ref in GRID_REFS:
            if ref not in arms:
                dec.append({'cell': c, 'reference': ref, 'mean': np.nan, 'bonf_lo': np.nan, 'bonf_hi': np.nan, 'n': 0,
                            'family_m': m, 'decision': 'missing'})
            else:
                ss = sorted(set(d4.t) & set(arms[ref].t))
                r = contrast(d4, arms[ref], ss, m, f'{c}_D4_minus_{ref}', 'gridb_main', cell=c)
                rows += r
                dec.append({'cell': c, 'reference': ref, 'mean': r[0]['mean'], 'bonf_lo': r[0]['bonf_lo'],
                            'bonf_hi': r[0]['bonf_hi'], 'n': r[0]['n'], 'family_m': m,
                            'decision': decision(r[0]['bonf_lo'], r[0]['bonf_hi'])})
        for ref in ('dagger_tight_1x', 'random', 'teacher_wl1_K8', 'frozen_bench_D4'):
            if ref in arms:
                ss = sorted(set(d4.t) & set(arms[ref].t))
                rows += contrast(d4, arms[ref], ss, None, f'{c}_D4_minus_{ref}', 'gridb_descriptive', cell=c)
        lev.append(AN4.levels(arms, seeds).assign(cell=c))
    dd = pd.DataFrame(dec or [{'cell': ''}])
    cnt = (dd.groupby(['reference', 'decision']).size().reset_index(name='n_cells') if dec
           else pd.DataFrame([{'reference': ''}]))
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'decisions': dd, 'decision_counts': cnt,
            'levels': pd.concat(lev) if lev else pd.DataFrame([{'arm': ''}])}, \
        {'family_m': m, 'family': f'planned: {len(GRID_CELLS)} cells x {list(GRID_REFS)}',
         'n_missing_contrasts': int(sum(d['decision'] == 'missing' for d in dec))}


# ───────────────────────────── realb ─────────────────────────────
def sign_flip_p(x):
    """Exact two-sided sign-flip p of the mean (2^n sign patterns)."""
    from itertools import product
    x = np.asarray(x, float); n = len(x)
    if n == 0:
        return np.nan
    obs = abs(x.mean())
    cnt = sum(abs((np.array(sg) * x).mean()) >= obs - 1e-12 for sg in product((-1, 1), repeat=n))
    return cnt / 2 ** n


def two_level_ci(per_net, n_boot=10000, seed=20261119):
    """per_net: per-pair difference arrays, one per network. Resample networks, then pairs within a network."""
    rng = np.random.default_rng(seed); k = len(per_net); out = []
    for _ in range(n_boot):
        nets = rng.integers(0, k, k)
        out.append(np.mean([per_net[i][rng.integers(0, len(per_net[i]), len(per_net[i]))].mean() for i in nets]))
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


REAL_NETS = ('dolphins', 'as_19990829', 'polbooks', 'adjnoun', 'football', 'jazz', 'celegans_neural', 'copenhagen_calls',
             'netscience', 'celegans_metabolic', 'copenhagen_sms')       # = mlj_stage5.queue.REAL_NETS (test)
REAL_STARTS = ('own', 'deg')
REAL_REFS = ('wgreedy_K6', 'wgreedy_K32')
REAL_LEARNERS = ('transfer_bench_1x', 'transfer_bench_D4', 'transfer_fam_own_1x', 'transfer_famb_D4', 'own_dagger_1x')
REAL_M = len(REAL_NETS) * len(REAL_STARTS) * len(REAL_REFS) * len(REAL_LEARNERS)    # = 220


def realb_table(reg, root):
    rows = []
    for e in reg['entries']:
        if e['kind'] != 'arm':
            continue
        d = AN4.read_targets(e['prefix'], root)
        for _, r in d.iterrows():
            rows.append({'network': e['network'], 'start': r.get('start', e.get('start')), 'method': e['arm'],
                         'start_seed': int(r['start_seed']) if 'start_seed' in r else int(r['seed']),
                         'rate': float(100 * (r[HIT].to_numpy(dtype=float) >= 0).mean())})
    return pd.DataFrame(rows)


def an_realb(reg, root):
    df = realb_table(reg, root)
    if not len(df):
        return {'contrasts': pd.DataFrame([{'id': ''}])}, {}
    piv = df.pivot_table(index=['network', 'start', 'start_seed'], columns='method', values='rate')
    learners = list(REAL_LEARNERS) + sorted(c for c in piv.columns if c.startswith(('transfer_', 'own_')) and c not in REAL_LEARNERS)
    lev = df.groupby(['network', 'start', 'method']).rate.agg(['mean', 'count']).reset_index()
    floor = {(n, st) for (n, st), g in piv.groupby(level=[0, 1])
             if 'wgreedy_K32' in g and g['wgreedy_K32'].mean() < FLOOR}
    # audit 11-27 M3: PLANNED family = network x start cells x {K6, K32} x the planned learners (plan §12.2 / §12.4-11)
    m = REAL_M
    rows, pooled, dec = [], [], []
    cells_seen = {(n, st): g for (n, st), g in piv.groupby(level=[0, 1])}
    for L in learners:
        for ref in ('wgreedy_K6', 'wgreedy_K32', 'random', 'teacher_wl1_K8'):
            main_ = ref.startswith('wgreedy')
            per_net = {}
            for (n, st) in [(n, st) for n in REAL_NETS for st in REAL_STARTS] + sorted(set(cells_seen) - {
                    (n, st) for n in REAL_NETS for st in REAL_STARTS}):
                g = cells_seen.get((n, st))
                d = (g[L] - g[ref]).dropna().to_numpy() if g is not None and L in g and ref in g else np.array([])
                if len(d) < 2:
                    if main_:
                        dec.append({'network': n, 'start': st, 'learner': L, 'reference': ref, 'mean': np.nan,
                                    'bonf_lo': np.nan, 'bonf_hi': np.nan, 'family_m': m, 'n': len(d),
                                    'floor': int((n, st) in floor), 'decision': 'missing'})
                    continue
                e = effect(d, m if main_ else None, id=f'{n}_{st}_{L}_minus_{ref}', network=n, start=st, learner=L,
                           reference=ref, floor=int((n, st) in floor), note='conditional on this network target')
                rows.append(e)
                if main_:
                    dec.append({'network': n, 'start': st, 'learner': L, 'reference': ref, 'mean': e['mean'],
                                'bonf_lo': e['bonf_lo'], 'bonf_hi': e['bonf_hi'], 'family_m': m, 'n': e['n'],
                                'floor': int((n, st) in floor), 'decision': decision(e['bonf_lo'], e['bonf_hi'])})
                if (n, st) not in floor:
                    per_net.setdefault(st, {})[n] = d
            if ref not in piv:
                continue
            for st, nets in per_net.items():
                means = np.array([v.mean() for v in nets.values()])
                lo, hi = two_level_ci(list(nets.values())) if len(nets) >= 2 else (np.nan, np.nan)
                try:
                    wp = float(sps.wilcoxon(means).pvalue) if len(means) >= 2 and np.any(means != 0) else np.nan
                except ValueError:
                    wp = np.nan
                pooled.append({'learner': L, 'reference': ref, 'start': st, 'n_networks': len(nets),
                               'mean_of_network_means': float(means.mean()), 'two_level_ci_lo': lo, 'two_level_ci_hi': hi,
                               'sign_flip_p': sign_flip_p(means), 'wilcoxon_p': wp, 'n_positive': int((means > 0).sum()),
                               'networks': json.dumps(sorted(nets)),
                               'floor_excluded': json.dumps(sorted(n for n, s2 in floor if s2 == st))})
    dd = pd.DataFrame(dec or [{'network': ''}])
    cnt = (dd.groupby(['learner', 'reference', 'decision']).size().reset_index(name='n_cells') if dec
           else pd.DataFrame([{'learner': ''}]))
    fl = pd.DataFrame([{'network': n, 'start': st} for n, st in sorted(floor)] or [{'network': '', 'start': ''}])
    return {'contrasts': pd.DataFrame(rows or [{'id': ''}]), 'pooled': pd.DataFrame(pooled or [{'learner': ''}]),
            'decisions': dd, 'decision_counts': cnt, 'levels': lev, 'floor': fl}, \
        {'label': 'frozen N=200 policies = TRANSFER; own_dagger_1x trained on the network itself', 'family_m': m,
         'family': f'planned: {len(REAL_NETS)} networks x {list(REAL_STARTS)} x {list(REAL_REFS)} x {list(REAL_LEARNERS)}',
         'n_missing_contrasts': int(sum(d['decision'] == 'missing' for d in dec))}



def dep_digests(*modules):
    """Audit 11-27 M8: {path relative to direction5: sha256} of the analysis modules outside every producer digest that
    an analysis imports (bound into the analysis request identity)."""
    import hashlib
    d5 = Path(__file__).resolve().parent.parent
    return {Path(m.__file__).resolve().relative_to(d5).as_posix(): hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in modules}


def analysis_deps():
    """External analysis modules of this file: Stage 4 analysis (not in the Stage 4 producer digest) and Stage 4
    reanalysis (in it; recorded anyway)."""
    return dep_digests(AN4, RA)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('experiment', choices=['sat', 'famb', 'srch', 'diag', 'gridb', 'realb'])
    ap.add_argument('--registry', required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--root', default='.'); ap.add_argument('--no-validate', action='store_true', help='tests only')
    a = ap.parse_args(argv)
    from mlj_stage5 import common as C
    C.init('dense', 'one')
    reg = json.loads(Path(a.registry).read_text())
    if reg['experiment'] != a.experiment:
        raise ValueError('registry belongs to another experiment')
    config = {'experiment': a.experiment, 'registry_sha256': C.P.file_sha256(a.registry),
              'analysis_py_sha256': C.file_digest(__file__), 'analysis_deps_sha256': analysis_deps(),
              'n_boot': C.N_BOOT, 'boot_seed': C.BOOT_SEED, 'margin_pp': MARGIN}
    if C.preflight(a.out_prefix, 'mlj_s5_analysis', config):
        return
    if not a.no_validate:
        for e in reg['entries'] + reg.get('excluded', []):
            bp = Path(a.root) / (e['prefix'] + ('_excluded' if e.get('excluded') else '') + '_bundle.json')
            if C.P.file_sha256(bp) != e['sha256']:
                raise ValueError(f'{bp.name}: changed since the registry was written')
            if e['kind'] == 'replay':                    # the corrected replay is a Stage 5x producer (mlj_stage5x.replay)
                from mlj_stage5x import common as CX
                CX.validate_bundle(bp, 'mlj_s5x_replay', links=False)
            elif e['kind'] != 'srch':
                C.validate_bundle(bp, links=False)
            cfg = C.read_manifest(bp)[1].get('config', {}) if e['kind'] == 'arm' and not e.get('excluded') else {}
            if set(cfg.get('eval_bank', [])) & set(cfg.get('train_bank', [])):
                raise RuntimeError(f'{bp.name}: evaluation target in the training set')
    fn = {'sat': an_sat, 'famb': an_famb, 'srch': an_srch, 'diag': an_diag, 'gridb': an_gridb, 'realb': an_realb}[a.experiment]
    tables, meta = fn(reg, a.root)
    gone = [{'id': f['id'], 'prefix': f['prefix'], 'status': 'failed'} for f in reg.get('failed_jobs', [])] + \
           [{'id': m['id'], 'prefix': m['prefix'], 'status': 'missing'} for m in reg.get('missing', [])]
    tables['missing_jobs'] = pd.DataFrame(gone or [{'id': '', 'prefix': '', 'status': 'none'}])
    C.write_artifacts(a.out_prefix, 'mlj_s5_analysis', config, tables, extra_files=[Path(a.registry)],
                      metadata={**meta, 'n_entries': len(reg['entries']), 'n_excluded': len(reg.get('excluded', [])),
                                'failed_jobs': reg.get('failed_jobs', []), 'missing': reg.get('missing', []),
                                'subset': bool(reg.get('subset'))})


if __name__ == '__main__':
    main()
