"""`diag` replay (plan §11.2, §11.4-6), corrected: the on-policy full-pool replay of a policy checkpoint along ITS OWN
stored evaluation trajectory. Oracle dense, generator one. Descriptive (post hoc design).

ADAPTED COPY of ``mlj_stage5.diag.replay_target`` / ``cmd_replay`` (PROVENANCE.json) with one correction and the Stage 5x
bundle contract (kind ``mlj_s5x_replay``, prefix tag ``r_mlj_s5x_``). The Stage 5 copy validated every candidate on
the live graph G (apply / revert all 32) BEFORE scoring; the frozen evaluator (``mlj/protocol.py``, learned policy,
conn='reject') scores first and applies / reverts on G only the candidates it tries in score order up to the first
valid one. apply / revert reorders the networkx adjacency, and the next step's candidate pool and node features depend
on that order, so the Stage 5 copy left the recorded trajectory after a few steps (pilot g9: target 0, step 4). Here
the operations on G follow the frozen evaluator exactly; the validity of the whole pool is computed on a copy of G.
Everything else (pool, scores, oracle evaluation of the valid candidates, the W-greedy K = 6 comparison, the expected
best of a random 6-subset, the per-step check against the recorded W) is the Stage 5 code, imported unmodified from
``mlj_stage5.diag`` (load_policy_from_arm, _policy_scores, expected_best_of_k, POOL_K).

CLI (from direction5):
  python -m mlj_stage5x.replay --seed 0 --name dagger_tight_D4 \
      --arm-bundle results/mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed0_bundle.json \
      --out-prefix results/mlj_s5x_r_mlj_s5x_diag_replay_dagger_tight_D4_seed0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mlj_stage2 import common as C2
from mlj_stage5 import diag as D5
from mlj_stage5x import common as C

P = C.P
POOL_K = D5.POOL_K


def replay_target(entry, model, cfg, traj, seed, T=60, K=POOL_K):
    """Rows (one per step) of the full-pool replay of one target along its recorded trajectory."""
    import networkx as nx
    env = P.BankEnv(entry); tid = entry['target_id']
    law = P.CandidateLaw('seeded', seed, tid, cfg.cand_cfg())
    G, res = env.reset(entry['warm_seed']); G = G.copy(); n = G.number_of_nodes()
    rec = traj[(traj.target_id == tid) & (traj.row_kind == 'path')].set_index('step')
    rows = []
    for t in range(T):
        cands, pe, nb = law.pool(G, n, t)
        was = nx.is_connected(G); ncc = 1 if was else nx.number_connected_components(G)
        # the frozen evaluator's order of operations on G: score, then try candidates in score order up to the first
        # valid one (apply / revert on G itself)
        sc = D5._policy_scores(model, cfg, G, n, res, cands, pe) if cands else np.array([])
        chosen = None
        for i in (np.argsort(-sc, kind='stable') if cands else ()):
            sw = cands[int(i)]; P.base.apply_swap(G, sw); ok = P._valid_after(G, was, ncc); P.base.apply_swap(G, P._revert(sw))
            if ok:
                chosen = int(i); break
        # validity of the whole pool on a copy (G keeps the adjacency order the frozen evaluator leaves)
        Hv = G.copy(); valid = []
        for sw in cands:
            P.base.apply_swap(Hv, sw); ok = P._valid_after(Hv, was, ncc); P.base.apply_swap(Hv, P._revert(sw))
            valid.append(ok)
        if chosen is not None and not valid[chosen]:
            raise RuntimeError(f'replay validity differs on the copy at target {tid} step {t + 1}')
        r = rec.loc[t + 1]
        want = None if int(r['noop']) else (int(r['a']), int(r['b']), int(r['c']), int(r['d']))
        got = tuple(int(x) for x in cands[chosen]) if chosen is not None else None
        if got != want:
            raise RuntimeError(f'replay diverged at target {tid} step {t + 1}: recorded {want}, recomputed {got}')
        vidx = [i for i in range(len(cands)) if valid[i]]
        Wv, Rv = {}, {}
        with P.ORACLE.phase('diag_replay'):
            for i in vidx:
                H = G.copy(); P.base.apply_swap(H, cands[i]); rr = env.residuals(H)
                Rv[i] = rr; Wv[i] = float(np.abs(rr).max())
        k6 = []
        for i in law.order(len(cands), t):
            if len(k6) >= K:
                break
            if valid[i]:
                k6.append(i)
        row = {'target_id': tid, 'step': t + 1, 'n_pool': len(cands), 'n_valid': len(vidx),
               'W_current': float(np.abs(res).max())}
        if chosen is not None:
            ws = np.array([Wv[i] for i in vidx]); best = float(ws.min()); wc = Wv[chosen]
            wk6 = min(Wv[i] for i in k6)
            row.update(W_chosen=wc, W_best=best, regret_policy=wc - best, rank_policy=int((ws < wc).sum()) + 1,
                       top1_policy=int(wc == best), W_k6=wk6, regret_k6=wk6 - best,
                       exp_regret_rand6=(D5.expected_best_of_k(ws, min(K, len(ws))) - best),
                       policy_beats_k6=int(wc < wk6), policy_ties_k6=int(wc == wk6),
                       chosen_in_k6=int(chosen in k6), policy_rank_frac=(int((ws < wc).sum())) / max(len(ws) - 1, 1))
            P.base.apply_swap(G, cands[chosen])
            res = np.asarray(env.residuals(G))
            if not np.allclose(res, Rv[chosen]) or abs(float(np.abs(res).max()) - float(r['W'])) > 1e-9:
                raise RuntimeError(f'replay state differs from the recorded W at target {tid} step {t + 1}')
        rows.append(row)
    return rows


def _guard(a):
    """Read-only inference on stored real-seed results; pilot runs (``_pilot``) may reduce the target count."""
    C.check_prefix(a.out_prefix, 'one')
    if a.seed in C.DEV_SEEDS:
        raise ValueError('diag reads stored real-seed results (seeds 0-19)')
    if a.max_targets and not C.is_pilot(a.out_prefix):
        raise ValueError('--max-targets is a pilot option (prefix with _pilot)')


def cmd_replay(a):
    _guard(a)
    model, cfg, rec, traj_p, targ_p = D5.load_policy_from_arm(a.arm_bundle, a.seed)
    traj = pd.read_csv(traj_p, low_memory=False)
    ents = P.load_bank(a.seed, 'eval', a.eval_targets, a.bank_dir, build_if_missing=False)
    tg = pd.read_csv(targ_p, low_memory=False)
    tids = sorted(set(traj.target_id))
    ents = [e for e in ents if e['target_id'] in tids][:a.max_targets or None]
    config = {'seed': a.seed, 'name': a.name, 'arm': rec, 'eval_bank': P.bank_digests(ents), 'T': a.eval_T, 'K': POOL_K,
              'traj_sha256': P.file_sha256(traj_p), 'experiment': 'diag_replay', 'max_targets': a.max_targets}
    if C.preflight(a.out_prefix, 'mlj_s5x_replay', config):
        return
    tm = P.Timer(); o0 = P.ORACLE.total; rows = []
    for e in ents:
        rows += [{**r, 'connected': int(bool(e['connected']))} for r in replay_target(e, model, cfg, traj, a.seed, a.eval_T)]
    st = pd.DataFrame(rows)
    if 'g0_connected' in tg:
        st['connected'] = st.target_id.map(dict(zip(tg.target_id, tg.g0_connected))).fillna(st.connected).astype(int)
    ok = st.dropna(subset=['regret_policy']) if 'regret_policy' in st else st.iloc[0:0]
    summ = []
    for label, d in (('all', ok), ('connected', ok[ok.connected == 1])):
        summ.append({'name': a.name, 'seed': a.seed, 'population': label, 'n_steps': len(d),
                     'n_targets': int(d.target_id.nunique()) if len(d) else 0,
                     **{f'mean_{c}': float(d[c].mean()) if len(d) else np.nan
                        for c in ('regret_policy', 'regret_k6', 'exp_regret_rand6', 'rank_policy', 'top1_policy',
                                  'policy_beats_k6', 'policy_ties_k6', 'chosen_in_k6', 'n_valid', 'policy_rank_frac')}})
    meta = {'seed': a.seed, 'experiment': 'diag_replay', 'name': a.name, 'oracle_calls': P.ORACLE.total - o0}
    C.write_artifacts(a.out_prefix, 'mlj_s5x_replay', config,
                      {'steps': st.assign(seed=a.seed, name=a.name), 'summary': pd.DataFrame(summ),
                       'timing': pd.DataFrame([C.timing_row(meta, 'diag_replay', tm.read())])},
                      extra_files=[Path(a.arm_bundle)], metadata=meta)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--arm-bundle', required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR)); ap.add_argument('--eval-targets', type=int, default=20)
    ap.add_argument('--eval-T', type=int, default=60)
    ap.add_argument('--max-targets', type=int, default=0, help='pilot / smoke only (0 = all)')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init('dense', 'one'); C2.init_dense()
    P.setup_logging()
    cmd_replay(a)
    C.require('dense')


if __name__ == '__main__':
    main()
