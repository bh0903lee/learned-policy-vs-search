"""`rob` (plan §13.2, §13.6-3/4): frozen evaluation of budget-scaled checkpoints under the manuscript's robustness
settings. Oracle dense, generator one. Inference only.

One job = one (learner, seed). Per job:
  base      ONE T = 240 rollout per eval target (stored eval bank, 20 targets); from its trajectory: the prefixes
            T in {30, 60, 120, 240} (frozen ``mlj.stage1.profiles.prefix_summaries``) and the six tolerance profiles
            of the Stage 1 calibration (base, sigma, equal, perm1-3) at T = 60, recomputed per step from the stored
            metrics (``P.TolProfile.res``; S4 rows carry no metrics: residuals rescaled by eps0 / eps_profile). The
            learners do not use the profile to rank candidates (``protocol._select``), so one trajectory serves every
            profile; W-greedy re-ranks under each profile (stored A4 bundles, reused after a self-check in the
            analysis) — the asymmetry favours W-greedy and is stated with the results (conservative direction).
            S4 (``c1_rollout``) and value_PE pick candidates with the default eps.
  constr    the 20 stored constructive-control populations of ``mlj_ops/constructive_v2.py`` (r_mlj_s1_constr2,
            connected parents only; ``mlj.stage1.constructive.validate_population`` re-run first), L in {20, 40, 60},
            T = 60, K = 6.
Self-checks (the job fails otherwise): the T = 60 prefix of the base rollout reproduces the source bundle's hit_*
(Stage 1 / 4 / 5 evaluation of the same checkpoint); for value_fiedler_1x additionally the six recomputed profiles
equal the stored A4 profile bundles and the constructive hits equal the stored constr2 value_fiedler bundles.
Learners: tight DAgger 1x / U4 / D4 / D16 (Stage 5 sat), value_PE D16, S4 D16, PPO D16 (seed 2 of the D16 arms: the
Stage 5 refills), value_fiedler_1x (self-check arm) and W-greedy K32 (base and constructive only).

CLI (from direction5):
  python -m mlj_stage5x.rob_run --learner dagger_tight_D4 --seed 0 --out-prefix results/mlj_s5x_r_mlj_s5x_rob_dagger_tight_D4_seed0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj.stage1 import constructive as CS
from mlj.stage1 import profiles as PR
from mlj_stage2 import cells as CELLS2
from mlj_stage4 import arms as A
from mlj_stage4 import common as C4
from mlj_stage5 import diag as DG
from mlj_stage5x import common as C

P = C.P
ORACLE_MODE = 'dense'
S1, S2, S4, S5 = 'results/mlj_s1_r_mlj_s1', 'results/mlj_s2_r_mlj_s2', 'results/mlj_s4_r_mlj_s4', 'results/mlj_s5_r_mlj_s5'
T_MAX, HORIZONS = 240, (30, 60, 120, 240)
CALIB = f'{S1}_calibration_seedall_profiles.json'
PROFILES = ('base', 'sigma', 'equal', 'perm1', 'perm2', 'perm3')
LENGTHS = (20, 40, 60)


def source(learner, s):
    """(bundle prefix of the stored evaluation of the checkpoint, kind) — seed 2 D16 from the Stage 5 refills."""
    d16 = lambda L, a: f'{S5}_sat_{L}_D16_seed2' if s == 2 else f'{S4}_bud_{a}_D16_seed{s}'
    return {'dagger_tight_1x': f'{S1}_a2eval_dagger_tight_seed{s}', 'dagger_tight_U4': f'{S4}_bud_dagger_tight_U4_seed{s}',
            'dagger_tight_D4': f'{S4}_bud_dagger_tight_D4_seed{s}', 'dagger_tight_D16': f'{S5}_sat_dagger_tight_D16_seed{s}',
            'value_fiedler_D16': d16('value_fiedler', 'value_fiedler'), 'S4_D16': d16('S4', 'S4'), 'ppo_D16': d16('ppo', 'ppo'),
            'value_fiedler_1x': f'{S1}_b1_value_fiedler_seed{s}', 'wgreedy_K32': None}[learner]


LEARNERS = ('dagger_tight_1x', 'dagger_tight_U4', 'dagger_tight_D4', 'dagger_tight_D16', 'value_fiedler_D16', 'S4_D16',
            'ppo_D16', 'value_fiedler_1x', 'wgreedy_K32')


def evaluator(learner, s):
    """Function entries, T, seed, meta -> tables (and a record)."""
    pre = source(learner, s)
    if pre is None:
        return (lambda ev, T, sd, meta: CELLS2.evaluate(ev, 'greedy', T, 32, 'W', sd, meta)), {'learner': learner}
    bp = Path(pre + '_bundle.json')
    if learner.startswith('S4'):
        b = json.loads(bp.read_text())
        ck = C4.load_checkpoint_blob(bp.parent / next(iter(b['models'])), 'c1_S4', s)
        return (lambda ev, T, sd, meta: A.s4_evaluate(ev, ck, sd, meta, 6, T)), {'learner': learner, 'bundle': str(bp)}
    if learner.startswith('value'):
        kind, net, cfg, rec = DG.load_scorer(learner, bp, s)
        return (lambda ev, T, sd, meta: CELLS2.evaluate(ev, 'value_fiedler', T, 6, 'W', sd, meta, net=net, cfg=cfg)), rec
    kind, net, cfg, rec = DG.load_scorer(learner, bp, s)
    K = None if learner.startswith('ppo') else 6
    return (lambda ev, T, sd, meta: CELLS2.evaluate(ev, 'learned', T, K, 'W', sd, meta, policy=net, pcfg=cfg)), rec


def first_hits(rows, T):
    """{band: first step <= T at which the protocol's band test P.TB.sat_band holds, else -1}. This is the rule of
    P.rollout (float32 residual / band factors); the frozen prefix_summaries tests W <= u in float64 and differs from it
    at exact band edges (4 target-bands of the stored A4 greedy horizons), so the analyses use this rule for every arm."""
    out = {}
    rows = sorted((r for r in rows if r['step'] <= T), key=lambda r: r['step'])
    for b in P.BANDS:
        band = P.get_band(b)
        st = next((r['step'] for r in rows if P.TB.sat_band(np.array([r[f'r_{k}'] for k in P.KEYS], np.float32), band)), None)
        out[f'hit_{b}'] = int(st) if st is not None else -1
    return out


def profile_hits(rows, target, prof, T=60):
    eps0 = np.array(P.TOL_VEC, float); out = {}
    hit = {b: -1 for b in P.BANDS}
    for r in sorted((r for r in rows if r['step'] <= T), key=lambda r: r['step']):
        if all(f'm_{k}' in r and np.isfinite(r[f'm_{k}']) for k in P.KEYS):
            rp = prof.res({k: r[f'm_{k}'] for k in P.KEYS}, target)
        else:
            rp = np.array([r[f'r_{k}'] for k in P.KEYS], float) * eps0 / np.array(prof.eps, float)
        for b in P.BANDS:
            if hit[b] < 0 and P.TB.sat_band(rp, P.get_band(b)):
                hit[b] = int(r['step'])
    out.update({f'hit_{b}': v for b, v in hit.items()})
    return out


def compare_hits(mine, ref_csv, what):
    ref = pd.read_csv(ref_csv).set_index('target_id')
    cols = [f'hit_{b}' for b in P.BANDS]
    m = pd.DataFrame(mine).set_index('target_id')[cols]
    common = sorted(set(m.index) & set(ref.index))
    eq = bool(len(common) == len(m) and (m.loc[common] == ref.loc[common, cols]).all().all())
    return {'check': what, 'reference': str(ref_csv), 'n': len(common), 'equal': int(eq)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--learner', required=True, choices=LEARNERS); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out-prefix', required=True); ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--max-targets', type=int, default=0, help='pilot only'); ap.add_argument('--no-constr', action='store_true')
    a = ap.parse_args(argv)
    C.init(ORACLE_MODE, 'one'); P.setup_logging()
    C.check_prefix(a.out_prefix, 'one')
    if (a.max_targets or a.no_constr) and not C.is_pilot(a.out_prefix):
        raise ValueError('--max-targets / --no-constr are pilot options')
    ev = P.load_bank(a.seed, 'eval', 20, a.bank_dir, build_if_missing=False)[:a.max_targets or None]
    fn, rec = evaluator(a.learner, a.seed)
    calib = json.loads(Path(CALIB).read_text())['profiles']
    profs = {n: P.TolProfile(n, tuple(calib[n])) for n in PROFILES}
    config = {'experiment': 'rob', 'learner': a.learner, 'seed': a.seed, 'T_max': T_MAX, 'eval_bank': P.bank_digests(ev),
              'source': rec, 'calibration_sha256': P.file_sha256(CALIB), 'max_targets': a.max_targets, 'constr': not a.no_constr}
    if C.preflight(a.out_prefix, 'mlj_s5x_rob', config):
        return
    tm = P.Timer()
    meta = {'seed': a.seed, 'learner': a.learner, 'experiment': 'rob'}
    base = fn(ev, T_MAX, a.seed, {**meta, 'eval_T': T_MAX})
    traj = base['traj']
    if 'row_kind' in traj:
        traj = traj[traj.row_kind == 'path']
    prefix = PR.prefix_summaries(traj, HORIZONS, a.seed, a.learner, a.learner)
    by_t = {t: g.to_dict('records') for t, g in traj.groupby('target_id')}
    tgt = {e['target_id']: e['target'] for e in ev}
    pre60 = [{'target_id': t, **first_hits(rows, 60)} for t, rows in by_t.items()]
    prof_rows = [{'target_id': t, 'profile': n, 'g0_connected': int(next(e for e in ev if e['target_id'] == t)['connected']),
                  **profile_hits(rows, tgt[t], pf)} for t, rows in by_t.items() for n, pf in profs.items()]
    checks = []
    src = source(a.learner, a.seed)
    if src:
        checks.append(compare_hits(pre60, src + '_targets.csv', 'T60_prefix_equals_source'))
    if a.learner == 'value_fiedler_1x':
        for n in PROFILES:
            mine = [r for r in prof_rows if r['profile'] == n]
            checks.append(compare_hits(mine, f'{S1}_profiles_value_fiedler_seed{a.seed}_{n}_targets.csv', f'A4_profile_{n}'))
    constr = []
    if not a.no_constr:
        pop = json.loads(Path(f'{S1}_constr2_seed{a.seed}_population.json').read_text())
        CS.validate_population(pop)
        for L in LENGTHS:
            ents = [r['entry'] for r in pop['records'] if r['L'] == L]
            if not ents:
                continue
            t = fn(ents, 60, pop['seed'], {**meta, 'eval_T': 60, 'L': L})['targets'].assign(L=L, population_id=pop['population_id'])
            constr.append(t)
            if a.learner == 'value_fiedler_1x':
                checks.append(compare_hits(t.to_dict('records'), f'{S1}_constr2_seed{a.seed}_L{L}_value_fiedler_targets.csv',
                                           f'constr2_L{L}'))
    sc = pd.DataFrame(checks or [{'check': 'none', 'equal': 1}])
    if not sc.equal.all():
        raise RuntimeError(f'rob self-check failed: {sc[sc.equal == 0].to_dict("records")}')
    tables = {'targets': base['targets'], 'traj': traj, 'prefix_bands': prefix, 'profile_targets': pd.DataFrame(prof_rows),
              'selfcheck': sc, 'timing': pd.DataFrame([C.timing_row(meta, 'rob', tm.read())])}
    if constr:
        tables['constr_targets'] = pd.concat(constr, ignore_index=True)
    C.write_artifacts(a.out_prefix, 'mlj_s5x_rob', config, tables, metadata={**meta, 'source': rec})
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
