"""Screen-then-verify control experiments (12-10, inference only). Two sub-commands:

`uni`   Screen-then-verify on the UNIFORM-ONLY pool with the Stage 6 C tight DAgger D4 checkpoint of the seed
        (results/mlj_s6_r_mlj_s6_C_uniform_dagger_tight_D4_seed<s>_model.pt), k in {1, 2, 4}, T = 60, seeds 0-19, the
        benchmark evaluation targets. The pool is switched with the Stage 6 runtime override
        ``mlj_stage6.overrides.candidate_pool('uniform')`` (frozen candidate builders called with frac_bridge = 0; the
        frozen ``mlj_stage4.screen_verify.sv_rollout`` is called unchanged and resolves the builder at call time).
        k = 1 must reproduce the stored Stage 6 C uniform D4 evaluation (hit columns) or the job fails.
`uniwg` W-greedy at K = 6 / 12 on the uniform-only pool (same call as the Stage 6 C wgreedy_K6 arm,
        ``A.evaluate(ev, 'wgreedy', seed, meta, K, T)`` inside the override). K = 6 with --check-against reproduces the
        stored Stage 6 C uniform K6 arm.
`heur`  Screen-then-verify on the BENCHMARK pool with a NON-LEARNED order (no oracle call, no training), k in {2, 4}:
          bridge  : candidates built across the spectral bisection first (the bridge-built half of the pool, which the
                    candidate generator already marks), then the uniform ones; pool order inside each group.
          signed  : the bridge-built group first when the current residual asks for what a cross-bisection swap does
                    (shorter paths, lower modularity, larger spectral gap, lower clustering), otherwise the uniform group
                    first; the score is   s = max(r_l,0)+max(r_Q,0)+max(-r_lam,0)+max(r_C,0)
                                              - max(-r_l,0)-max(-r_Q,0)-max(r_lam,0)-max(-r_C,0)
                    computed from the CURRENT state's residual only (the input every candidate-oracle-free learner
                    receives); bridge group first if s > 0, uniform group first if s < 0, pool order if s = 0.
        The rollout is a copy of sv_rollout with the scorer replaced (`ctrl_rollout`); with the learned D4 scorer it
        must reproduce the stored svb k = 2 run of seed 0 (`check` sub-command).
        Seeds 0-19 (benchmark banks) and the 20 held-out seeds (fresh banks).

Calls per target: 1 + k T (as sv_rollout). Artifacts through mlj_stage5x.common.write_artifacts (kind mlj_s5x_arm);
prefixes results/mlj_s5x_r_mlj_s5x_svuni_dagger_tight_D4_k<k>_seed<s>, ..._wguni_K<K>_seed<s>,
..._svheur_<h>_k<k>_seed<s>. This file's sha256 is in every config.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch

from mlj.stage1 import imitation as IM
from mlj_stage4 import arms as A
from mlj_stage4 import common as C4
from mlj_stage4 import screen_verify as SV
from mlj_stage5x import common as C
from mlj_stage5x import fresh_run as FR
from mlj_stage5x import registry as REG

P = C.P
ORACLE_MODE = 'dense'
T = 60
UNI = 'results/mlj_s6_r_mlj_s6_C_uniform_{arm}_seed{s}'
SVB = 'results/mlj_s5x_r_mlj_s5x_svb_dagger_tight_D4_k2_seed{s}'
S4D4 = 'results/mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed{s}'
FRESH_D4 = 'results/mlj_s5x_r_mlj_s5x_fresh_dagger_tight_D4_seed{s}'
IDX = {k: i for i, k in enumerate(P.KEYS)}


def _bank(seed):
    if seed in range(20):
        return Path(P.BANK_DIR)
    if seed in REG.FRESH_SEEDS:
        return Path(FR.bank_dir())
    raise ValueError(f'seed {seed}: 0-19 or a held-out seed')


def _check(summ, ref_csv, what):
    ref = pd.read_csv(ref_csv).set_index('target_id')
    cols = [f'hit_{x}' for x in P.BANDS]; mine = pd.DataFrame(summ).set_index('target_id')[cols]
    if not (mine == ref.loc[mine.index, cols]).all().all():
        raise RuntimeError(f'{what} does not reproduce {Path(ref_csv).name}')
    print(f'[check] {what} reproduces {Path(ref_csv).name} on {len(mine)} targets')


def _load_policy(prefix, seed):
    mp = Path(prefix + '_model.pt')
    ck = C4.load_checkpoint_blob(mp, 'dagger', seed)
    policy, cfg = A.model_from(ck)
    return policy, cfg, P.file_sha256(mp)


# ───────────────────────────── heuristic orders ─────────────────────────────
def signed_score(res):
    r = np.asarray(res, np.float64)
    rl, rq, rlam, rc = r[IDX['avg_path_length']], r[IDX['modularity']], r[IDX['spectral_gap']], r[IDX['clustering']]
    pro = max(rl, 0) + max(rq, 0) + max(-rlam, 0) + max(rc, 0)
    con = max(-rl, 0) + max(-rq, 0) + max(rlam, 0) + max(-rc, 0)
    return pro - con


def heur_scores(name, res, cands, nb):
    """Higher = earlier. Bridge-built candidates are the first nb of the pool (mlj.protocol._spectral_instr)."""
    m = len(cands); isb = np.zeros(m); isb[:nb] = 1.0
    if name == 'bridge':
        return isb
    if name == 'signed':
        s = signed_score(res)
        return isb if s > 0 else (1.0 - isb if s < 0 else np.zeros(m))
    raise ValueError(name)


def ctrl_rollout(entry, scorer, cfg, k, T, seed):
    """Copy of mlj_stage4.screen_verify.sv_rollout with the scoring call replaced by scorer(G, res, cands, pe, nb)."""
    w0, c0, o0 = time.time(), time.process_time(), P.ORACLE.total
    env = P.BankEnv(entry); tid = entry['target_id']; law = P.CandidateLaw('seeded', seed, tid, cfg.cand_cfg())
    G, res = env.reset(entry['warm_seed']); G = G.copy(); n = G.number_of_nodes()
    first = {b: -1 for b in P.BANDS}; hit_or = {b: -1 for b in P.BANDS}; rows = []
    tot_rej = tot_noop = 0; cur_h = entry['g0_sha1']; nb_sum = 0

    def mark(step, r):
        for b in P.BANDS:
            if first[b] < 0 and P.TB.sat_band(r, P.get_band(b)):
                first[b] = step; hit_or[b] = P.ORACLE.total - o0

    def row(step, sw, noop, n_ver, rej):
        rows.append({'target_id': tid, 'row_kind': 'path', 'step': step, 'noop': int(noop), 'n_verified': n_ver,
                     'n_rejected': rej, 'a': sw[0] if sw else -1, 'b': sw[1] if sw else -1, 'c': sw[2] if sw else -1,
                     'd': sw[3] if sw else -1, 'g_sha1': cur_h, 'oracle_cum': P.ORACLE.total - o0,
                     'W': float(np.abs(res).max()), **{f'r_{key}': float(res[i]) for i, key in enumerate(P.KEYS)}})

    mark(0, res); row(0, None, False, 0, 0)
    for t in range(T):
        cands, pe, nb = law.pool(G, n, t); nb_sum += int(nb)
        if not cands:
            tot_noop += 1; mark(t + 1, res); row(t + 1, None, True, 0, 0); continue
        was = nx.is_connected(G); ncc = 1 if was else nx.number_connected_components(G)
        sc = np.asarray(scorer(G, res, cands, pe, nb), np.float64)
        picked, rej = [], 0
        for i in np.argsort(-sc, kind='stable'):
            if len(picked) >= k:
                break
            sw = cands[int(i)]; P.base.apply_swap(G, sw); ok = P._valid_after(G, was, ncc); P.base.apply_swap(G, P._revert(sw))
            if ok:
                picked.append(sw)
            else:
                rej += 1
        tot_rej += rej
        best, best_r = None, None
        for sw in picked:
            P.base.apply_swap(G, sw); r2 = P._try_res(env, G); P.base.apply_swap(G, P._revert(sw))
            if r2 is not None and (best is None or float(np.abs(r2).max()) < float(np.abs(best_r).max())):
                best, best_r = sw, r2
        if best is None:
            tot_noop += 1; mark(t + 1, res); row(t + 1, None, True, len(picked), rej); continue
        P.base.apply_swap(G, best); res = best_r; cur_h = P.edge_sha1(G)
        mark(t + 1, res); row(t + 1, best, False, len(picked), rej)
    s = {'target_id': tid, 'warm_seed': entry['warm_seed'], 'g0_sha1': entry['g0_sha1'],
         'entry_digest': entry['entry_digest'], 'g0_connected': int(entry['connected']), 'steps': T,
         'n_rejected': tot_rej, 'n_noop': tot_noop, 'oracle_errors': env.oracle_errors,
         'oracle_total': P.ORACLE.total - o0, 'W_min': float(min(r['W'] for r in rows)),
         'bridge_built_mean': nb_sum / T, 'wall_s': round(time.time() - w0, 3), 'cpu_s': round(time.process_time() - c0, 3)}
    for b in P.BANDS:
        s[f'hit_{b}'] = first[b]
    for b in P.BANDS:
        s[f'hit_oracle_{b}'] = hit_or[b]
    return rows, s


def learned_scorer(policy, cfg):
    def f(G, res, cands, pe, nb):
        with torch.no_grad():
            return IM.policy_scores(policy, cfg, G, res, cands, pe).detach().cpu().numpy()
    return f


# ───────────────────────────── commands ─────────────────────────────
def _start(a, seeds_ok):
    C.init(ORACLE_MODE, 'one'); P.setup_logging()
    C.guard(a.seed, a.out_prefix, 'one')
    if a.seed not in seeds_ok:
        raise ValueError(f'seed {a.seed} not allowed for {a.cmd}')
    ev = P.load_bank(a.seed, 'eval', 20, _bank(a.seed), build_if_missing=False)
    return ev, {'eval_bank': P.bank_digests(ev), 'screen_ctrl_sha256': P.file_sha256(__file__)}


def _write(a, config, meta, summ, traj, tm, extra_files=()):
    C.write_artifacts(a.out_prefix, 'mlj_s5x_arm', config,
                      {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)), 'targets': pd.DataFrame(summ),
                       'traj': pd.DataFrame(traj), 'timing': pd.DataFrame([C.timing_row(meta, 'eval', tm.read())])},
                      extra_files=list(extra_files), metadata=meta)


def cmd_uni(a):
    from mlj_stage6 import overrides as OV
    ev, base = _start(a, range(20))
    src = UNI.format(arm='dagger_tight_D4', s=a.seed)
    policy, cfg, mid = _load_policy(src, a.seed)
    config = {**base, 'experiment': 'svuni', 'pool': 'uniform', 'scorer': 's6C_uniform_dagger_tight_D4', 'k': a.k,
              'seed': a.seed, 'model_sha256': mid, 'classification': 'candidate-oracle-augmented'}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, f'sv_uni_dagger_tight_D4_k{a.k}', 6, 'eval',
                       {'experiment': 'svuni', 'gen': 'one', 'k_verify': a.k, 'pool': 'uniform', 'model_id': mid}, T)
    tm = P.Timer(); traj, summ = [], []
    with OV.candidate_pool('uniform') as st, P.ORACLE.phase('eval'):
        for e in ev:
            rows, s = SV.sv_rollout(e, policy, cfg, a.k, T, a.seed)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s})
        calls = st['calls']
    OV.assert_restored()
    if calls <= 0:
        raise RuntimeError('uniform pool override was never called')
    if a.k == 1:
        _check(summ, src + '_targets.csv', 'uniform k = 1')
    _write(a, config, {**meta, 'pool_calls': calls}, summ, traj, tm)


def cmd_uniwg(a):
    from mlj_stage6 import overrides as OV
    ev, base = _start(a, range(20))
    config = {**base, 'experiment': 'wguni', 'pool': 'uniform', 'arm': f'wgreedy_K{a.K}', 'K': a.K, 'seed': a.seed,
              'eval_T': T}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, f'wgreedy_K{a.K}', a.K, 'eval', {'experiment': 'wguni', 'gen': 'one', 'pool': 'uniform'}, T)
    with OV.candidate_pool('uniform') as st:
        tables = A.evaluate(ev, 'wgreedy', a.seed, A.eval_meta(a.seed, 'wgreedy', a.K, 'eval', {'experiment': 'wguni'}, T), a.K, T)
        calls = st['calls']
    OV.assert_restored()
    if calls <= 0:
        raise RuntimeError('uniform pool override was never called')
    if a.check_against:
        _check(tables['targets'], a.check_against, f'uniform W-greedy K = {a.K}')
    tables['timing'] = pd.DataFrame(A.timing_rows(meta, {}, None))
    C.write_artifacts(a.out_prefix, 'mlj_s5x_arm', config, tables, metadata={**meta, 'pool_calls': calls})


def cmd_heur(a):
    ev, base = _start(a, list(range(20)) + list(REG.FRESH_SEEDS))
    src = (S4D4 if a.seed < 20 else FRESH_D4).format(s=a.seed)    # cfg only (candidate law); the scores are not used
    _, cfg, _ = _load_policy(src, a.seed)
    config = {**base, 'experiment': 'svheur', 'order': a.h, 'k': a.k, 'seed': a.seed, 'pool': 'benchmark',
              'classification': 'candidate-oracle-augmented (non-learned order)'}
    if C.preflight(a.out_prefix, 'mlj_s5x_arm', config):
        return
    meta = A.eval_meta(a.seed, f'sv_heur_{a.h}_k{a.k}', 6, 'eval', {'experiment': 'svheur', 'gen': 'one', 'k_verify': a.k,
                                                                    'order': a.h}, T)
    scorer = (lambda G, res, cands, pe, nb: heur_scores(a.h, res, cands, nb))
    tm = P.Timer(); traj, summ = [], []
    with P.ORACLE.phase('eval'):
        for e in ev:
            rows, s = ctrl_rollout(e, scorer, cfg, a.k, T, a.seed)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s})
    _write(a, config, meta, summ, traj, tm)


def cmd_check(a):
    """ctrl_rollout with the learned D4 scorer reproduces the stored svb k = 2 run (seed a.seed)."""
    C.init(ORACLE_MODE, 'one'); P.setup_logging()
    ev = P.load_bank(a.seed, 'eval', 20, _bank(a.seed), build_if_missing=False)[:a.max_targets or None]
    policy, cfg, _ = _load_policy(S4D4.format(s=a.seed), a.seed)
    summ = []
    with P.ORACLE.phase('eval'):
        for e in ev:
            _, s = ctrl_rollout(e, learned_scorer(policy, cfg), cfg, 2, T, a.seed); summ.append(s)
    _check(summ, SVB.format(s=a.seed) + '_targets.csv', 'ctrl_rollout (learned D4, k = 2)')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('uni', 'uniwg', 'heur', 'check'):
        s = sub.add_parser(name); s.add_argument('--seed', type=int, required=True)
        if name != 'check':
            s.add_argument('--out-prefix', required=True)
        else:
            s.add_argument('--max-targets', type=int, default=0)
        if name in ('uni', 'heur'):
            s.add_argument('--k', type=int, required=True)
        if name == 'uniwg':
            s.add_argument('--K', type=int, required=True); s.add_argument('--check-against')
        if name == 'heur':
            s.add_argument('--h', required=True, choices=('bridge', 'signed'))
    a = ap.parse_args(argv)
    {'uni': cmd_uni, 'uniwg': cmd_uniwg, 'heur': cmd_heur, 'check': cmd_check}[a.cmd](a)
    C.require(ORACLE_MODE)


if __name__ == '__main__':
    main()
