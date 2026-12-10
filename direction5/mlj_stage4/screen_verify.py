"""`cost` optional arm (plan §2.7, exploratory): screen-then-verify with the stored tight DAgger policy. Oracle dense.

Per step the policy ranks the seeded candidate pool (the protocol's `learned` scoring); the first k VALID candidates
in rank order (conn=reject) are evaluated with the oracle (k calls) and the one with the smallest W is applied; its
evaluation is the next state's residual (no further call). Calls per target: 1 + k T (k = 1: 61, identical to the
plain learned rollout — the k = 1 run must reproduce the stored a2eval_dagger_tight first-hit steps, otherwise the
job fails; k = 2: 121). Nothing is trained; the Stage 1 checkpoint is read.

CLI (from direction5):
  python -m mlj_stage4.screen_verify --seed 0 --k 2 --out-prefix results/mlj_s4_r_mlj_s4_cost_sv_k2_seed0
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch

from mlj.stage1 import imitation as IM
from mlj.stage1 import runner as S1R
from mlj_stage4 import arms as A
from mlj_stage4 import banks as B
from mlj_stage4 import common as C
from mlj_stage4 import cost_batch as CB

P = C.P
ORACLE_MODE = 'dense'
KS = (1, 2)


def sv_rollout(entry, policy, cfg, k, T, seed):
    """(traj rows, summary) of one screen-then-verify rollout from the banked G0."""
    w0, c0, o0 = time.time(), time.process_time(), P.ORACLE.total
    env = P.BankEnv(entry); tid = entry['target_id']; law = P.CandidateLaw('seeded', seed, tid, cfg.cand_cfg())
    G, res = env.reset(entry['warm_seed']); G = G.copy(); n = G.number_of_nodes()
    first = {b: -1 for b in P.BANDS}; hit_or = {b: -1 for b in P.BANDS}; rows = []
    tot_rej = tot_noop = 0; cur_h = entry['g0_sha1']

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
        cands, pe, _ = law.pool(G, n, t)
        if not cands:
            tot_noop += 1; mark(t + 1, res); row(t + 1, None, True, 0, 0); continue
        was = nx.is_connected(G); ncc = 1 if was else nx.number_connected_components(G)
        with torch.no_grad():
            sc = IM.policy_scores(policy, cfg, G, res, cands, pe).detach().cpu().numpy()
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
         'wall_s': round(time.time() - w0, 3), 'cpu_s': round(time.process_time() - c0, 3)}
    for b in P.BANDS:
        s[f'hit_{b}'] = first[b]
    for b in P.BANDS:
        s[f'hit_oracle_{b}'] = hit_or[b]
    return rows, s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--k', type=int, required=True)
    ap.add_argument('--out-prefix', required=True); ap.add_argument('--bank-dir', default=str(P.BANK_DIR))
    ap.add_argument('--checkpoint', help='default: the Stage 1 tight DAgger checkpoint of the seed')
    ap.add_argument('--eval-targets', type=int, default=20); ap.add_argument('--eval-T', type=int, default=A.T_EVAL)
    ap.add_argument('--root', default='.')
    a = ap.parse_args(argv)
    C.init(ORACLE_MODE, 'one')
    P.setup_logging()
    rel = C.guard(a.seed, a.out_prefix, 'one')
    if not rel and (a.k not in KS or a.checkpoint):
        raise ValueError('screen-then-verify: k in {1, 2} with the stored Stage 1 tight DAgger checkpoint')
    C.fixed(a.out_prefix, eval_targets=(a.eval_targets, 20), eval_T=(a.eval_T, A.T_EVAL))
    ckpt = a.checkpoint or str(Path(a.root) / CB.CKPT['dagger_tight'].format(s=a.seed))
    sha0 = B.files_sha(a.bank_dir, [a.seed], ('eval',))
    ev = P.load_bank(a.seed, 'eval', a.eval_targets, a.bank_dir, build_if_missing=False)
    config = {'experiment': 'cost', 'seed': a.seed, 'k': a.k, 'eval_T': a.eval_T, 'eval_targets': a.eval_targets,
              'eval_bank': P.bank_digests(ev), 'checkpoint_sha256': P.file_sha256(ckpt), 'gen': 'one'}
    if C.preflight(a.out_prefix, 'mlj_s4_arm', config):
        return
    if a.checkpoint:
        ck = C.load_checkpoint_blob(ckpt, any_gen=True); policy, cfg = A.model_from(ck)   # smoke / pilot only
    else:
        policy, cfg, _ = S1R.load_checkpoint(ckpt)
    meta = A.eval_meta(a.seed, f'sv_k{a.k}', 6, 'eval', {'experiment': 'cost', 'gen': 'one', 'k_verify': a.k,
                                                        'model_id': P.file_sha256(ckpt)}, a.eval_T)
    tm = P.Timer(); traj, summ = [], []
    with P.ORACLE.phase('eval'):
        for e in ev:
            rows, s = sv_rollout(e, policy, cfg, a.k, a.eval_T, a.seed)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s})
    cost = tm.read()
    if a.k == 1 and not rel:
        chk = CB.selfcheck('dagger_tight', summ, a.seed, a.root)
        if chk['status'] != 'equal':
            raise RuntimeError(f'k = 1 does not reproduce the stored tight DAgger evaluation: {chk}')
    if B.files_sha(a.bank_dir, [a.seed], ('eval',)) != sha0:
        raise RuntimeError('the eval bank file changed during the run')
    C.write_artifacts(a.out_prefix, 'mlj_s4_arm', config,
                      {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)), 'targets': pd.DataFrame(summ),
                       'traj': pd.DataFrame(traj), 'timing': pd.DataFrame([C.timing_row(meta, 'eval', cost)])},
                      metadata=meta)
    C.require(ORACLE_MODE, 'one')


if __name__ == '__main__':
    main()
