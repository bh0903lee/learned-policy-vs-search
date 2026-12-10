"""Stage 6 runs (plan journal_MLJ/실험계획_Stage6_ABC_1202.md). Protocol B: oracle dense, generator one, T = 60, pool 32,
conn reject, rng seeded, the stored benchmark-cell banks of seeds 0-19 (read only; file sha256 compared before / after).
One job = one (experiment, arm, [band,] seed) -> one bundle (kind mlj_s6_arm) or an exclusion bundle.

A  tolerance profile eps ∝ sigma (Stage 1 calibration, profile 'sigma') for EVERYTHING in the process
   (overrides.tol_profile): random, W-greedy K6, teacher (wl1 greedy K8), tight DAgger D4 RETRAINED under sigma (teacher
   score, stop band u = 0.1, student input, eligibility W(G0) > 1 all in sigma units). D4 training set: the A2 rule
   re-applied in sigma units to the STORED candidate sequences (first 12 eligible a2train candidates + first 36 eligible
   s4a2train entries in draw order; start graphs unchanged, plan §2.A-3). random / W-greedy K6 must reproduce the stored
   Stage 1 profile bundles (sigma) hit for hit (self-check; the job fails otherwise).
B  training band u in {0.2, 0.4} (overrides.train_band) for value_PE (value_fiedler), value_none, REINFORCE (PPO form)
   (run_unified 'ppo') and multi-epoch PPO (Stage 2 A5, lr / clip of the stored selection, train_band field); 1x recipes
   and the 12-target train split of Stage 4 `bud` U1; evaluation on all 12 bands (K = 6; learned policies whole pool).
C  uniform-only candidate pool (overrides.candidate_pool('uniform'), frac_bridge 0) for training AND evaluation:
   random, W-greedy K6, teacher, tight DAgger D4 retrained (teacher uses the uniform pool); training set = Stage 4 D4's.

Equivalence (``--equiv``, prefix must contain ``_equiv_``): the experiment's override installed with its DEFAULT value
(A: eps = TOL, B: u = 0.3, C: pool 'bridge'), Stage 4's training set and Stage 4's train_meta convention
(``--s4-axis``/``--s4-mult``), so the training fingerprint, the state dict and every hit must equal the Stage 4 bundle
(pilot items ``equiv_*`` / ``*pair``). Non-default values outside ``--equiv`` only; default values only with it.

CLI (from direction5):
  python -m mlj_stage6.abc_run --exp A --arm dagger_tight_D4 --seed 0 --out-prefix results/mlj_s6_r_mlj_s6_A_sigma_dagger_tight_D4_seed0
  python -m mlj_stage6.abc_run --exp B --arm value_fiedler --band u0.2 --seed 0 --out-prefix results/mlj_s6_r_mlj_s6_B_u0.2_value_fiedler_seed0
  python -m mlj_stage6.abc_run --exp C --arm wgreedy_K6 --seed 0 --out-prefix results/mlj_s6_r_mlj_s6_C_uniform_wgreedy_K6_seed0
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlj.stage1 import a2bank
from mlj.stage1 import common as S1C
from mlj_stage2 import a5_ppo as A5
from mlj_stage2 import cells as CELLS2
from mlj_stage4 import arms as A
from mlj_stage4 import banks as B4
from mlj_stage4 import bud_bank as BB4
from mlj_stage4 import bud_run as BR4
from mlj_stage6 import common as C
from mlj_stage6 import overrides as OV

P = C.P
R = A.R
ORACLE_MODE = 'dense'
EXPS = ('A', 'B', 'C')
ARMS = {'A': ('random', 'wgreedy_K6', 'teacher_K8', 'dagger_tight_D4'),
        'B': ('value_fiedler', 'value_none', 'reinforce_pf', 'ppo_me'),
        'C': ('random', 'wgreedy_K6', 'teacher_K8', 'dagger_tight_D4')}
B_BANDS = ('u0.2', 'u0.4')
LEARNED = ('dagger_tight_D4', 'value_fiedler', 'value_none', 'reinforce_pf', 'ppo_me')
R_METHOD = {'value_fiedler': 'value_fiedler', 'value_none': 'value_none', 'reinforce_pf': 'ppo'}
S1, S2, S4 = 'results/mlj_s1_r_mlj_s1', 'results/mlj_s2_r_mlj_s2', 'results/mlj_s4_r_mlj_s4'
CALIB_BUNDLE = f'{S1}_calibration_seedall_bundle.json'
SIGMA = 'sigma'
SELECTION = BR4.SELECTION
D4_QUOTA, D4_UPDATES, D4_BASE, D4_EXTRA = 10000, 1200, 12, 36
# stored references: A (sigma) self-check; equivalence (default values) per experiment
REF = {('A', 'random'): S1 + '_profiles_random_seed{s}_sigma', ('A', 'wgreedy_K6'): S1 + '_profiles_greedy_seed{s}_sigma',
       ('eq', 'random'): S1 + '_b1_random_seed{s}', ('eq', 'wgreedy_K6'): S1 + '_matched_greedy_W_k6_seed{s}',
       ('eq', 'dagger_tight_D4'): S4 + '_bud_dagger_tight_D4_seed{s}',
       ('eq', 'value_fiedler'): S4 + '_bud_value_fiedler_U1_seed{s}', ('eq', 'value_none'): S1 + '_b1_value_none_seed{s}',
       ('eq', 'reinforce_pf'): S1 + '_b1_ppo_seed{s}', ('eq', 'ppo_me'): S2 + '_a5final_seed{s}'}
HIT = [f'hit_{b}' for b in P.BANDS]


# ───────────────────────────── profile / references ─────────────────────────────
def sigma_eps(bundle=CALIB_BUNDLE):
    """eps of the Stage 1 calibration profile 'sigma' (bundle validated by the Stage 1 validator) + provenance."""
    b = S1C.validate_bundle(bundle, 'mlj_s1_calibration')
    files = [x for x in b['files'] if x.endswith('_profiles.json')]
    if len(files) != 1:
        raise ValueError('calibration bundle: missing unique profiles artifact')
    pf = Path(bundle).parent / files[0]
    cal = json.loads(pf.read_text())
    return tuple(float(x) for x in cal['profiles'][SIGMA]), {'bundle': str(bundle), 'profiles_sha256': P.file_sha256(pf),
                                                            'sigma': cal['sigma'], 'n': cal['n'], 'seed': cal['seed']}


def compare_hits(new, ref_prefix, root='.'):
    """{'equal': bool, 'n_targets', 'n_cells_differ'} of hit_u* per target vs a stored targets table."""
    f = Path(root) / (ref_prefix + '_targets.csv')
    if not f.exists():
        return {'equal': None, 'reference': ref_prefix, 'note': 'reference absent'}
    ref = pd.read_csv(f, low_memory=False).set_index('target_id')[HIT].sort_index()
    nw = new.set_index('target_id')[HIT].sort_index()
    same = nw.shape == ref.shape and list(nw.index) == list(ref.index)
    nd = int((nw != ref).to_numpy().sum()) if same else -1
    return {'equal': bool(same and nd == 0), 'n_targets': int(len(nw)), 'n_cells_differ': nd, 'reference': ref_prefix,
            'reference_sha256': P.file_sha256(f)}


# ───────────────────────────── training sets ─────────────────────────────
def a2_candidates(seed, bank_dir):
    """Every stored a2train candidate in draw order, fully validated by the frozen a2bank check (default units;
    must run OUTSIDE the tolerance override: it re-computes W(G0) and compares with the stored residual)."""
    bank = json.loads(a2bank.bank_file(seed, bank_dir).read_text())
    a2bank.verify_existing(seed, bank, bank.get('meta', {}).get('n_target', a2bank.N_ELIGIBLE))
    return list(bank['candidates'])


def s4a2_candidates(seed, bud_dir):
    """Every built s4a2train entry in slot (draw) order, validated by the frozen Stage 4 loaders."""
    BB4.load('s4a2train', seed, bud_dir)                       # recorded eligibility / summary reproduced
    by, side = B4.load(bud_dir, seed, 's4a2train', expect={'kind': 'bud'})
    return [by[s['target_id']] for s in side['slots'] if s['status'] == 'built']


def select_eligible(cands, n, w_gt=1.0, split=''):
    """First n candidates (draw order) with live W(G0) > w_gt in the units of the ACTIVE tolerance override.
    Returns (entries, rows); rows cover every candidate drawn up to the n-th eligible one."""
    sel, rows = [], []
    for e in cands:
        if len(sel) == n:
            break
        env = P.BankEnv(e); G = P.graph_from_record(e['graph'])
        with P.ORACLE.phase('s6_eligibility'):
            r = env.residuals(G)
        w = float(np.abs(r).max()); ok = w > w_gt
        rows.append({'split': split, 'target_id': e['target_id'], 'w0_default': float(C.C4.w0(e)), 'w0_active': w,
                     'eligible': int(ok), 'selected': int(ok)})
        if ok:
            sel.append(e)
    if len(sel) < n:
        raise ValueError(f'{split}: only {len(sel)} of {n} eligible candidates under the active tolerance')
    return sel, rows


def a_training_set(seed, bank_dir, bud_dir, base, extra):
    """Tight D4 training set of experiment A (call inside overrides.tol_profile)."""
    a2 = a2_candidates(seed, bank_dir); x = s4a2_candidates(seed, bud_dir) if extra else []
    return a2, x


def a_select(a2, x, base, extra):
    s1, r1 = select_eligible(a2, base, split='a2train')
    s2, r2 = select_eligible(x, extra, split='s4a2train') if extra else ([], [])
    tr = s1 + s2
    C.assert_unique_ids(tr, 'Stage 6 A training set')
    return tr, pd.DataFrame(r1 + r2), {'rule': 'live W_eps(G0) > 1.0 in the active tolerance units; first n in draw order',
                                       'a2train_ids': [e['target_id'] for e in s1],
                                       's4a2train_ids': [e['target_id'] for e in s2]}


def s4_training_set(arm, axis, mult, seed, bank_dir, bud_dir, base):
    learner = 'dagger_tight' if arm == 'dagger_tight_D4' else 'value_fiedler'
    return BR4.training_set(learner, axis, mult, seed, bank_dir, bud_dir, base)


# ───────────────────────────── trainers (frozen functions; adapted copies of A.train_legacy / A.train_ppo) ──────────
def train_legacy_any(method, seed, entries, ckpt_path, *, episodes, value_kw, train_T, extra_meta):
    """ADAPTED COPY of mlj_stage4.arms.train_legacy without its method restriction (value_none / REINFORCE PPO-form).
    Same trainer (run_unified.train), same checkpoint format and reuse rule."""
    if method == 'value_fiedler':
        return A.train_legacy(method, seed, entries, ckpt_path, episodes=episodes, value_kw=value_kw, train_T=train_T,
                              extra_meta=extra_meta)
    if method not in ('value_none', 'ppo'):
        raise ValueError(method)
    C.assert_unique_ids(entries, method)
    cfg = R.model_cfg(method, train_T)
    la = CELLS2.legacy_args(method, seed, train_T, len(entries), episodes, value_kw)
    meta = {**R.train_meta(la), 'train_T': train_T, **(extra_meta or {})}
    bank = P.bank_digests(entries); cfg_d = dataclasses.asdict(cfg)
    ck = A._reuse(ckpt_path, method, seed, meta, cfg_d, bank)
    if ck is not None:
        return ck
    stats = {}; cost = A._Cost()
    with A.capture_training_data(stats):
        model, extra = R.train(method, cfg, seed, entries, la)
    tc = cost.read()
    stats['train_oracle_calls'] = tc['oracle_calls']
    C.C4.save_checkpoint(ckpt_path, state_dict=model.state_dict(), method=method, cfg=cfg_d, train_meta=meta,
                         train_bank=bank, train_cost=tc, extra={**extra, **stats},
                         train_bank_build_cost=R.warm_build_cost(entries))
    return C.C4.load_checkpoint_blob(ckpt_path, method, seed)


def train_ppo_band(seed, entries, ckpt_path, lr, clip, episodes, band, extra_meta=None):
    """ADAPTED COPY of mlj_stage4.arms.train_ppo with the training band as the explicit PPOConfig field."""
    pc = A5.PPOConfig(lr=lr, clip=clip, total_episodes=int(episodes), train_band=band)
    cfg = A5.model_cfg(pc); cfg_d = dataclasses.asdict(cfg)
    meta = {'method': 'ppo_real', 'seed': seed, 'ppo': dataclasses.asdict(pc), 'train_targets': len(entries),
            **(extra_meta or {})}
    bank = P.bank_digests(entries)
    ck = A._reuse(ckpt_path, 'ppo_real', seed, meta, cfg_d, bank)
    if ck is not None:
        return ck
    cost = A._Cost()
    policy, cfg, plog, eps, counts = A5.train_ppo(entries, pc, seed)
    tcost = {**cost.read(), **counts}
    if plog.empty:
        raise RuntimeError('PPO produced no update (no transitions)')
    summ = A5.ppo_summary(plog)
    C.C4.save_checkpoint(ckpt_path, state_dict=policy.state_dict(), method='ppo_real', cfg=cfg_d, train_meta=meta,
                         train_bank=bank, train_cost=tcost, extra={**counts, **summ},
                         train_bank_build_cost=R.warm_build_cost(entries))
    return C.C4.load_checkpoint_blob(ckpt_path, 'ppo_real', seed)


# ───────────────────────────── evaluation ─────────────────────────────
def eval_meta(a, arm, K, profile):
    if arm == 'teacher_K8':
        m = dict(seed=a.seed, method='greedy', label='greedy-wl1-K8', arm=arm, eval_T=a.eval_T, K=K, score='wl1',
                 conn='reject', rng='seeded', eps_profile='tol', eval_split='eval')
    else:
        base_arm = {'wgreedy_K6': 'wgreedy', 'dagger_tight_D4': 'dagger_tight', 'reinforce_pf': 'reinforce_pf',
                    'ppo_me': 'ppo'}.get(arm, arm)
        m = A.eval_meta(a.seed, base_arm, K, 'eval', None, a.eval_T)
        m['arm'] = arm
    m.update(experiment=f's6{a.exp}', eps_profile=profile, pool=a.pool if a.exp == 'C' else 'bridge',
             train_band=a.band if a.exp == 'B' else '', equiv=int(a.equiv))
    return m


def evaluate(ev, arm, a, meta, ck=None):
    if arm == 'random':
        return A.evaluate(ev, 'random', a.seed, meta, 6, a.eval_T)
    if arm == 'wgreedy_K6':
        return A.evaluate(ev, 'wgreedy', a.seed, meta, 6, a.eval_T)
    if arm == 'teacher_K8':
        return CELLS2.evaluate(ev, 'greedy', a.eval_T, 8, 'wl1', a.seed, meta)
    if arm == 'dagger_tight_D4':
        return A.evaluate(ev, 'dagger_tight', a.seed, meta, 6, a.eval_T, ck)
    if arm == 'value_fiedler':
        return A.evaluate(ev, 'value_fiedler', a.seed, meta, 6, a.eval_T, ck)
    if arm == 'ppo_me':
        return A.evaluate(ev, 'ppo', a.seed, meta, 6, a.eval_T, ck)
    net, cfg = A.model_from(ck)
    if arm == 'value_none':
        return CELLS2.evaluate(ev, 'value_none', a.eval_T, 6, 'W', a.seed, meta, net=net, cfg=cfg)
    if arm == 'reinforce_pf':
        return CELLS2.evaluate(ev, 'learned', a.eval_T, 6, 'W', a.seed, meta, policy=net, pcfg=cfg)
    raise ValueError(arm)


# ───────────────────────────── one job ─────────────────────────────
def override_ctx(a, eps):
    """The experiment's override (default value under --equiv)."""
    if a.exp == 'A':
        return OV.tol_profile(eps, SIGMA if a.tol == 'sigma' else 'base')
    if a.exp == 'B':
        return OV.train_band(a.band)
    return OV.candidate_pool(a.pool)


def check_args(a):
    if a.arm not in ARMS[a.exp]:
        raise ValueError(f'arm {a.arm} is not part of experiment {a.exp}: {ARMS[a.exp]}')
    default = {'A': a.tol == 'base', 'B': a.band == OV.FROZEN_TRAIN_BAND, 'C': a.pool == 'bridge'}[a.exp]
    if a.exp == 'B' and a.band not in B_BANDS + (OV.FROZEN_TRAIN_BAND,):
        raise ValueError(f'training band must be one of {B_BANDS} (u0.3 only with --equiv)')
    if a.equiv != C.is_equiv(a.out_prefix):
        raise ValueError('--equiv and an "_equiv_" prefix go together')
    if a.equiv != default:
        raise ValueError('the default override value (A tol base / B u0.3 / C pool bridge) is used with --equiv only, '
                         'and --equiv uses only the default value')
    if a.exp != 'A' and a.tol != 'sigma':
        raise ValueError('--tol applies to experiment A only')
    if a.exp != 'C' and a.pool != 'uniform':
        raise ValueError('--pool applies to experiment C only')
    if a.exp != 'B' and a.band is not None:
        raise ValueError('--band applies to experiment B only')


def run(a):
    C.assert_frozen()
    rel = C.guard(a.seed, a.out_prefix, 'one')
    check_args(a)
    learned = a.arm in LEARNED
    tight = a.arm == 'dagger_tight_D4'
    if not rel:
        if a.seed not in range(20):
            raise ValueError('Stage 6 runs the benchmark-cell seeds 0-19 (dev seeds only under smoke / pilot)')
        C.fixed(a.out_prefix, eval_targets=(a.eval_targets, 20), eval_T=(a.eval_T, A.T_EVAL), base=(a.base, 12),
                extra=(a.extra, D4_EXTRA),
                quota=(a.quota, D4_QUOTA), updates=(a.updates, D4_UPDATES if tight else 0),
                episodes=(a.episodes, A.EPISODES), value_rollouts=(a.value_rollouts, 2), mem_need_gb=(a.mem_need_gb, None),
                s4_axis=(a.s4_axis, 'D' if tight else 'U'), s4_mult=(a.s4_mult, 4.0 if tight else 1.0))
    eps, cal = (sigma_eps(a.calibration) if (a.exp == 'A' and a.tol == 'sigma') else (tuple(P.TOL_VEC), None))
    bank_dir, bud_dir = Path(a.bank_dir), Path(a.bud_bank_dir)
    sha0 = bank_sha(bank_dir, bud_dir, a.seed)
    # ---- banks: loaded and validated OUTSIDE every override (default units) ----
    ev = P.load_bank(a.seed, 'eval', a.eval_targets, bank_dir, build_if_missing=False)
    tr, trec, sel_rows, a_cands = [], None, None, None
    if learned:
        if a.exp == 'A' and tight:
            a_cands = a_training_set(a.seed, bank_dir, bud_dir, a.base, a.extra)
            if a.equiv:                                  # the selection code must reproduce Stage 4's set at eps = TOL
                ref_tr, ref_rec = s4_training_set(a.arm, a.s4_axis, a.s4_mult, a.seed, bank_dir, bud_dir, a.base)
        elif a.exp == 'B':
            tr, trec = s4_training_set(a.arm, 'U', a.s4_mult if a.equiv else 1, a.seed, bank_dir, bud_dir, a.base)
        else:                                            # C (and A's non-tight arms have no training set)
            tr, trec = s4_training_set(a.arm, a.s4_axis, a.s4_mult, a.seed, bank_dir, bud_dir, a.base)
    with override_ctx(a, eps) as ov:
        if a_cands is not None:
            tr, sel_rows, srec = a_select(*a_cands, a.base, a.extra if (not a.equiv or a.s4_axis == 'D') else 0)
            trec = {'selection': srec}
            if a.equiv and [e['target_id'] for e in tr] != [e['target_id'] for e in ref_tr]:
                raise RuntimeError('equivalence: the Stage 6 eligibility selection at eps = TOL differs from Stage 4')
        if learned:
            C.assert_no_leak(ev, tr, f's6 {a.exp} {a.arm}')
        config = {**{k: v for k, v in vars(a).items() if k not in ('bank_dir', 'bud_bank_dir', 'mem_max_wait_h',
                                                                   'mem_priority', 'mem_need_gb', 'calibration')},
                  'experiment': f's6{a.exp}', 'overrides': OV.active(), 'eps': list(eps), 'calibration': cal,
                  'eval_bank': P.bank_digests(ev), 'train_bank': P.bank_digests(tr), 'training_set': trec,
                  'bank_files_sha256': sha0, 'frozen': C.assert_frozen()}
        if C.preflight(a.out_prefix, 'mlj_s6_arm', config):
            return
        if C.is_excluded(a.out_prefix):
            print('[skip] excluded by rule (exclusion bundle complete)'); return
        ck, mw, path = None, None, a.out_prefix + '_model.pt'
        profile = (SIGMA if a.tol == 'sigma' else 'tol') if a.exp == 'A' else 'tol'
        meta = eval_meta(a, a.arm, 8 if a.arm == 'teacher_K8' else 6, profile)
        if learned:
            need = a.mem_need_gb if a.mem_need_gb is not None else C.MEM_NEED_GB[a.arm]
            mw = C.mem_wait(need, Path(a.out_prefix).name, priority=a.mem_priority, max_wait_s=a.mem_max_wait_h * 3600)
            try:
                ck = train(a, tr)
            except A.Excluded as ex:
                C.write_excluded(a.out_prefix, config, ex.reason, ex.diagnostics)
                C.release(mw); _same(bank_dir, bud_dir, a.seed, sha0); return
            meta.update(train_fingerprint=ck['train_fingerprint'], model_id=P.file_sha256(path))
        tm = P.Timer()
        tables = evaluate(ev, a.arm, a, meta, ck)
        cost = tm.read()
        pool_stats = ({'calls': ov['calls'], 'abl_frac_bridge_seen': sorted(ov['abl_frac_bridge_seen'])}
                      if a.exp == 'C' else None)
    OV.assert_restored()
    applied = verify_applied(a, ev, tables, eps, pool_stats)      # review S4: the override was in effect (job fails otherwise)
    check = None
    if a.exp == 'A' and a.arm in ('random', 'wgreedy_K6') and not a.equiv and not rel:
        check = compare_hits(tables['targets'], REF[('A', a.arm)].format(s=a.seed))
        if check['equal'] is False:
            raise RuntimeError(f'self-check: sigma {a.arm} does not reproduce the stored Stage 1 profile bundle: {check}')
    if a.equiv:
        check = compare_hits(tables['targets'], REF[('eq', a.arm)].format(s=a.seed)) if not rel else None
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, cost, ck))
    if ck is not None:
        tables['train'] = A.train_table(meta, ck).assign(mem_wait_s=mw['wait_s'] if mw else 0)
    if sel_rows is not None:
        tables['selection'] = sel_rows.assign(seed=a.seed)
    C.write_artifacts(a.out_prefix, 'mlj_s6_arm', config, tables, checkpoints=[path] if ck else [],
                      metadata={**meta, 'training_set': trec, 'mem_wait': mw, 'selfcheck': check, 'pool_stats': pool_stats,
                                'override_applied': applied,
                                'training': (ck or {}).get('extra', {})})
    if mw:
        C.release(mw)
    _same(bank_dir, bud_dir, a.seed, sha0)
    C.require(ORACLE_MODE, 'one')


def verify_applied(a, ev, tables, eps, pool_stats):
    """Review S4. A: every stored step residual r_* equals (m_* - target) / eps (float32, TolProfile.res arithmetic) for
    every target and step, i.e. the rollout ran in the units of the active profile. C uniform: the pool wrapper was
    called and no candidate was bridge-built (targets bridge_frac_mean == 0, traj n_bridge == 0). Raises otherwise."""
    out = {}
    if a.exp == 'A':
        tr = tables['traj']; tgt = {e['target_id']: e['target'] for e in ev}
        M = tr[[f'm_{k}' for k in P.KEYS]].to_numpy(np.float64)
        T = np.array([[float(tgt[t][k]) for k in P.KEYS] for t in tr.target_id], np.float64)
        exp_r = ((M - T) / np.asarray(eps, np.float64)).astype(np.float32)
        got = tr[[f'r_{k}' for k in P.KEYS]].to_numpy(np.float64).astype(np.float32)
        ok = bool(len(tr) and np.array_equal(exp_r, got))
        out = {'units_rows_checked': int(len(tr)), 'units_ok': ok}
        if not ok:
            raise RuntimeError('experiment A: stored residuals are not in the units of the active tolerance profile')
    if a.exp == 'C':
        bf = tables['targets']['bridge_frac_mean'].fillna(0.0)
        nb = int(tables['traj']['n_bridge'].sum()) if 'n_bridge' in tables['traj'] else -1
        out = {'pool_calls': int(pool_stats['calls']), 'bridge_frac_max': float(bf.max()), 'n_bridge_sum': nb}
        if a.pool == 'uniform' and not (pool_stats['calls'] > 0 and float(bf.max()) == 0.0 and nb == 0):
            raise RuntimeError(f'experiment C: the uniform pool was not in effect: {out}')
        if a.pool == 'bridge' and not (pool_stats['calls'] > 0 and float(bf.max()) > 0.0):
            raise RuntimeError(f'experiment C (bridge equivalence): no bridge-built candidate seen: {out}')
    return out


def train(a, tr):
    path = a.out_prefix + '_model.pt'
    if a.arm == 'dagger_tight_D4':
        if a.equiv:
            xm = {'experiment': 'bud', 'axis': a.s4_axis, 'mult': float(a.s4_mult)}
            q = BR4.scaled(a.quota, a.s4_mult) if a.s4_axis == 'U' else a.quota
            u = BR4.scaled(a.updates, a.s4_mult) if a.s4_axis == 'U' else a.updates
            recipe = {'quota': q, 'updates': u, 'train_T': 60}
        else:
            xm = {'experiment': f's6{a.exp}', 'axis': 'D', 'mult': 4.0, 'overrides': OV.active()}
            recipe = {'quota': a.quota, 'updates': a.updates, 'train_T': 60}
            if a.exp == 'A':
                recipe['eligibility_w0_gt'] = None       # applied before, in sigma units (select_eligible)
        return A.train_tight('dagger_tight', a.seed, tr, path, recipe, xm)
    if a.equiv:
        xm = {'experiment': 'bud', 'axis': 'U', 'mult': float(a.s4_mult)}
        vr, ep = BR4.value_recipe('U', a.s4_mult, a.value_rollouts, a.episodes)
    else:
        xm = {'experiment': 's6B', 'overrides': OV.active()}
        vr, ep = a.value_rollouts, a.episodes
    if a.arm == 'ppo_me':
        sel = A5.load_selection(SELECTION)
        if a.seed in sel['tune_seeds']:
            raise ValueError('a final seed must not be a tuning seed')
        return train_ppo_band(a.seed, tr, path, sel['lr'], sel['clip'], ep, a.band, xm)
    vkw = {**A.VALUE_KW, 'value_rollouts': vr}
    return train_legacy_any(R_METHOD[a.arm], a.seed, tr, path, episodes=ep, value_kw=vkw, train_T=60, extra_meta=xm)


def bank_sha(bank_dir, bud_dir, seed):
    return {**B4.files_sha(bank_dir, [seed], ('eval', 'train', 'a2train')), **B4.files_sha(bud_dir, [seed], ('s4a2train',))}


def _same(bank_dir, bud_dir, seed, sha0):
    if bank_sha(bank_dir, bud_dir, seed) != sha0:
        raise RuntimeError('a stored bank file changed during the run')


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', required=True, choices=EXPS); ap.add_argument('--arm', required=True)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--band', default=None, help='B: u0.2 | u0.4 (u0.3 only with --equiv)')
    ap.add_argument('--tol', default='sigma', choices=['sigma', 'base'], help='A: base only with --equiv')
    ap.add_argument('--pool', default='uniform', choices=list(OV.POOL_MODES), help='C: bridge only with --equiv')
    ap.add_argument('--equiv', action='store_true')
    ap.add_argument('--s4-axis', default=None, choices=['U', 'D'], help='--equiv: Stage 4 train_meta axis')
    ap.add_argument('--s4-mult', type=float, default=None, help='--equiv: Stage 4 train_meta mult')
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--bud-bank-dir', default=str(Path(C.C4.BANK_ROOT) / BB4.BUD_DIR))
    ap.add_argument('--calibration', default=CALIB_BUNDLE)
    ap.add_argument('--eval-targets', type=int, default=20); ap.add_argument('--eval-T', type=int, default=A.T_EVAL)
    ap.add_argument('--base', type=int, default=12); ap.add_argument('--extra', type=int, default=36)
    ap.add_argument('--quota', type=int, default=D4_QUOTA); ap.add_argument('--updates', type=int, default=None)
    ap.add_argument('--episodes', type=int, default=A.EPISODES); ap.add_argument('--value-rollouts', type=int, default=2)
    ap.add_argument('--mem-need-gb', type=float); ap.add_argument('--mem-priority', type=int, default=50)
    ap.add_argument('--mem-max-wait-h', type=float, default=168.0)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    tight = a.arm == 'dagger_tight_D4'
    if a.s4_axis is None:
        a.s4_axis = 'D' if tight else 'U'
    if a.s4_mult is None:
        a.s4_mult = 4.0 if tight else 1.0
    if a.updates is None:
        a.updates = D4_UPDATES if tight else 0
    if a.exp == 'B' and a.band is None:
        raise SystemExit('--band is required for experiment B')
    C.init(ORACLE_MODE, 'one'); P.setup_logging()
    run(a)


if __name__ == '__main__':
    main()
