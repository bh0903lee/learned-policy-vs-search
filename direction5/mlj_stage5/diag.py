"""`diag` (plan §11.2, §11.4-4/5/6): same-state ranking diagnostics of the budget-scaled learners, and the on-policy
full-pool replay of tight DAgger. Oracle dense, generator one. Descriptive (post hoc design).

b4       Loader-only ADAPTER around the unchanged ``mlj_stage2.b4_collisions``: the module is imported and its
         ``analyze()`` is called unmodified on the Stage 1 A1(a) state bank (connected-G0 targets only, exactly as
         ``b4_collisions.main``). Only checkpoint reading is new (``load_scorer``):
           mlj_s1_b1 / mlj_s1_a2_train / mlj_s1_a2_eval   Stage 1 checkpoints (mlj.stage1.runner.load_checkpoint)
           mlj_s2_c1_arm                                  Stage 2 C1 ladder (as B4)
           mlj_s2_a5_train                                Stage 2 multi-epoch PPO (mlj_stage2.common checkpoint)
           mlj_s4_arm / mlj_s5_arm                        Stage 4 checkpoints (mlj_stage4.common.load_checkpoint_blob):
                                                          dagger / bc / ppo_real -> policy, value_fiedler -> value,
                                                          c1_S4 -> C1 scorer (mlj_stage4.arms.s4_model)
         Scorer names are free (e.g. dagger_tight_D4). Extra tables: ``bestofk`` (expected regret of the best of a
         uniformly random k-subset of the state's candidates, k = 1..8, exact combinatorial formula, no oracle call;
         by source and depth) and ``signcheck`` (the extracted score orders candidates as the rollout does: policies
         pick argmax of policy.score with the rollout's inputs, value scorers argmin of VAL.value_of; C1 by
         construction = argmin of the same forward as c1_rollout).
         ``regress``: the original Stage 2 B4 bundle inputs of one seed (B1 value_fiedler, dagger, C1 S4) through the
         adapter must reproduce the stored ranking rows of those scorers bit for bit (after CSV serialisation).
replay   Tight DAgger (any policy checkpoint) on ITS OWN stored evaluation trajectory: at every step the full pool
         (32 candidates, seeded law) is rebuilt, the policy's choice is recomputed and must equal the recorded swap
         (else the job fails), every connectivity-valid candidate is evaluated with the oracle (phase diag_replay),
         and the chosen candidate's rank / regret is compared with the W-greedy K=6 choice (first 6 valid in the
         seeded order) and with the expected best of a random 6-subset of the valid candidates.

CLI (from direction5):
  python -m mlj_stage5.diag b4 --seed 0 --scorer dagger_tight_D4=results/mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed0_bundle.json \
      --out-prefix results/mlj_s5_r_mlj_s5_diag_b4_early_seed0
  python -m mlj_stage5.diag regress --seed 0 --out results/mlj_s5_r_mlj_s5_diag_regress_seed0_<server>.json
  python -m mlj_stage5.diag replay --seed 0 --name dagger_tight_D4 \
      --arm-bundle results/mlj_s4_r_mlj_s4_bud_dagger_tight_D4_seed0_bundle.json \
      --out-prefix results/mlj_s5_r_mlj_s5_diag_replay_dagger_tight_D4_seed0
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mlj import run_unified as R
from mlj_stage2 import b4_collisions as B4
from mlj_stage2 import c1_ladder as L
from mlj_stage2 import common as C2
from mlj_stage4 import arms as A
from mlj_stage4 import common as C4
from mlj_stage5 import common as C

P = C.P
d0 = R.d0
STAGE2_REGRESS = ('value_fiedler', 'dagger', 'c1_S4')
STATE = 'results/mlj_s1_r_mlj_s1_state_seed{s}_bundle.json'
S1, S2 = 'results/mlj_s1_r_mlj_s1_', 'results/mlj_s2_r_mlj_s2_'
POOL_K = 6
STAMP = ('CODE_VERSION', 'ORACLE_ID', 'stage2_source', 'fingerprint', 'attempt_id', 'S4_ORACLE_ID', 'stage4_source',
         'stage5_source', 'gen')


# ───────────────────────────── loader adapter ─────────────────────────────
def _model_path(bundle, b):
    if len(b.get('models', {})) != 1:
        raise ValueError(f'{Path(bundle).name}: must link exactly one checkpoint')
    return Path(bundle).parent / next(iter(b['models']))


def load_scorer(name, bundle, seed):
    """(kind, model, aux, record) for B4.analyze: kind in {'value', 'policy', 'c1'}."""
    from mlj.stage1 import runner as RN
    bundle = Path(bundle); kind = json.loads(bundle.read_text()).get('kind', '')
    rec = {'name': name, 'bundle': str(bundle), 'bundle_kind': kind, 'bundle_sha256': P.file_sha256(bundle)}
    if kind == 'mlj_s2_c1_arm':
        b = C2.validate_bundle(bundle, 'mlj_s2_c1_arm')
        model, ck, norm = L.load_arm_model(_model_path(bundle, b))
        if ck['train_meta']['seed'] != seed:
            raise ValueError(f'{name}: C1 seed mismatch')
        return 'c1', model, norm, {**rec, 'method': 'c1'}
    if kind.startswith('mlj_s1_'):
        b = C2.external_bundle(bundle, kind)
        model, cfg, blob = RN.load_checkpoint(_model_path(bundle, b))
        if blob['train_meta'].get('seed', blob.get('seed')) != seed:
            raise ValueError(f'{name}: Stage 1 checkpoint seed mismatch')
        return ('value' if blob['method'] in R.VALUE else 'policy'), model, cfg, {**rec, 'method': blob['method']}
    if kind == 'mlj_s2_a5_train':
        b = C2.validate_bundle(bundle, 'mlj_s2_a5_train')
        ck = C2.load_checkpoint_blob(_model_path(bundle, b), 'ppo_real', seed)
        net, cfg = A.model_from(ck)
        return 'policy', net, cfg, {**rec, 'method': 'ppo_real'}
    if kind in ('mlj_s4_arm', 'mlj_s5_arm'):
        b = (C4.validate_bundle(bundle, 'mlj_s4_arm', links=False) if kind == 'mlj_s4_arm'
             else C.validate_bundle(bundle, 'mlj_s5_arm', links=False))
        ck = C4.load_checkpoint_blob(_model_path(bundle, b), None, seed)
        if ck['method'] == 'c1_S4':
            model, norm = A.s4_model(ck)
            return 'c1', model, norm, {**rec, 'method': 'c1_S4'}
        net, cfg = A.model_from(ck)
        return ('value' if ck['method'] in R.VALUE else 'policy'), net, cfg, {**rec, 'method': ck['method']}
    raise ValueError(f'{name}: unsupported bundle kind {kind!r}')


def load_scorers(specs, seed):
    out, recs, inputs = {}, [], []
    for spec in specs:
        name, bundle = spec.split('=', 1)
        if name in out:
            raise ValueError(f'duplicate scorer name {name}')
        k, m, aux, rec = load_scorer(name, bundle, seed)
        out[name] = (k, m, aux); recs.append(rec); inputs.append(Path(bundle))
    return out, recs, inputs


def load_states(seed, state_bundle, bank_dir, eval_targets=20):
    """The B4 production state set: Stage 1 A1(a) state bank, connected-G0 eval targets only (b4_collisions.main)."""
    from mlj_stage2 import splits as SP
    C2.external_bundle(state_bundle, 'mlj_s1_state_bank')
    sp = Path(str(state_bundle)[:-len('_bundle.json')] + '_states.json')
    states = json.loads(sp.read_text())
    if {s['seed'] for s in states} != {seed}:
        raise ValueError('state bank seed mismatch')
    _, erec = SP.load_eligible(seed, 'eval', eval_targets, bank_dir)
    digests = {e['entry_digest'] for e in P.load_bank(seed, 'eval', eval_targets, bank_dir, False)
               if e['target_id'] in erec['eligible_ids']}
    n0 = len(states)
    states = [s for s in states if s['target_id'] in erec['eligible_ids'] and s['entry_digest'] in digests]
    return states, {'state_id': P.file_sha256(sp), 'states_before': n0, 'states_after': len(states),
                    'eligible_ids': erec['eligible_ids']}


# ───────────────────────────── extra metrics ─────────────────────────────
def expected_best_of_k(W, k):
    """E[min of a uniformly random k-subset of W] (exact): P(min = k-th order statistic i) = C(n-i, k-1) / C(n, k)."""
    w = np.sort(np.asarray(W, float)); n = len(w)
    if not 1 <= k <= n:
        raise ValueError(f'k = {k} outside 1..{n}')
    tot = comb(n, k)
    return float(sum(w[i] * comb(n - 1 - i, k - 1) for i in range(n - k + 1)) / tot)


def bestofk_table(states):
    rows = []
    for s in states:
        W = [float(np.abs(c['residual']).max()) for c in s['candidates']]
        if len(W) < 2:
            continue
        for k in range(1, len(W) + 1):
            rows.append({'state': s['state'], 'target_id': s['target_id'], 'source': s['source'], 'depth': s['depth'],
                         'n_cand': len(W), 'k': k, 'exp_regret': expected_best_of_k(W, k) - min(W),
                         'split': 'validation' if B4.is_val(s['target_id']) else 'test'})
    d = pd.DataFrame(rows)
    out = []
    for keys, g in [(('all',), d)] + [((s,), g) for s, g in d.groupby('source')]:
        for k, gk in g.groupby('k'):
            for split, gs in [('all', gk)] + list(gk.groupby('split')):
                out.append({'source': keys[0], 'k': int(k), 'split': split, 'exp_regret_W': float(gs.exp_regret.mean()),
                            'n_states': int(gs.state.nunique())})
    for (dep, k), g in d.groupby(['depth', 'k']):
        out.append({'source': f'depth{int(dep)}', 'k': int(k), 'split': 'all', 'exp_regret_W': float(g.exp_regret.mean()),
                    'n_states': int(g.state.nunique())})
    return pd.DataFrame(out)


def sign_check(scorers, states, n_states=20):
    """Does the extracted output score (lower = preferred) pick the candidate the ROLLOUT would pick?"""
    rows = []
    use = [s for s in states if len(s['candidates']) >= 2][:n_states]
    for name, (kind, model, aux) in scorers.items():
        agree = 0
        for s in use:
            G = B4.state_graph(s); n = G.number_of_nodes(); cands = [tuple(c['swap']) for c in s['candidates']]
            r_now = B4.r_now_of(s)
            if kind == 'policy':
                ex = B4.extract_policy(model, aux, s, r_now)
                cfg = aux
                with torch.no_grad():
                    X = torch.tensor(d0.node_features(G, n, cfg), device=P.DEV); An = d0.norm_adj_dev(G, n)
                    Araw = d0.dense_raw_adj(G, n) if cfg.encoder in ('gin', 'gat') else An
                    h = model.encode(An, Araw, X)
                    cf = d0.lookahead_feats(G, cands) if cfg.lookahead else None
                    w_t = torch.ones(5, device=P.DEV) if cfg.preference else None
                    sc = model.score(h, torch.tensor(cands, device=P.DEV).long(), torch.tensor(r_now, device=P.DEV), cf, w_t)
                roll = int(np.argsort(-sc.detach().cpu().numpy(), kind='stable')[0])
            elif kind == 'value':
                ex = B4.extract_value(model, aux, s)
                vals = []
                for c in s['candidates']:
                    Gc = G.copy(); P.base.apply_swap(Gc, tuple(c['swap']))
                    vals.append(float(R.VAL.value_of(model, Gc, n, np.asarray(c['residual'], np.float32), aux)))
                roll = int(np.argmin(vals))
            else:
                ex = B4.extract_c1(model, aux, s, r_now); roll = int(np.argmin([x['score'] for x in ex]))
            agree += int(int(np.argmin([x['score'] for x in ex])) == roll)
        rows.append({'scorer': name, 'kind': kind, 'n_states': len(use), 'n_agree': agree,
                     'check': 'by construction (c1_rollout argmin of the same forward)' if kind == 'c1' else 'recomputed',
                     'ok': int(agree == len(use))})
    return pd.DataFrame(rows)


# ───────────────────────────── commands ─────────────────────────────
def _guard(a):
    """Read-only inference on stored real-seed results: the prefix contract applies; pilot runs (``_pilot``) may use a
    real seed with a reduced target count."""
    C.check_prefix(a.out_prefix, 'one')
    if a.seed in C.DEV_SEEDS:
        raise ValueError('diag reads stored real-seed results (seeds 0-19)')


def cmd_b4(a):
    _guard(a)
    states, srec = load_states(a.seed, a.state_bundle or STATE.format(s=a.seed), a.bank_dir)
    scorers, recs, inputs = load_scorers(a.scorer, a.seed)
    config = {'seed': a.seed, 'scorers': [s.split('=', 1)[0] for s in a.scorer], 'scorer_records': recs,
              'true_gap': a.true_gap, 'noise_reps': a.noise_reps, 'state_id': srec['state_id'],
              'b4_collisions_sha256': C.file_digest(B4.__file__), 'experiment': 'diag'}
    if C.preflight(a.out_prefix, 'mlj_s5_diag', config):
        return
    tm = P.Timer()
    th, pairs, trans, rank, noise = B4.analyze(states, scorers, a.true_gap, a.noise_reps)
    sc = sign_check(scorers, states)
    if not sc.ok.all():
        raise RuntimeError(f'score-sign check failed: {sc[sc.ok == 0].to_dict("records")}')
    meta = {'seed': a.seed, 'experiment': 'diag', 'states': srec}
    C.write_artifacts(a.out_prefix, 'mlj_s5_diag', config,
                      {'thresholds': th.assign(seed=a.seed), 'pairs': pairs.assign(seed=a.seed),
                       'transitions': trans.assign(seed=a.seed), 'ranking': rank.assign(seed=a.seed),
                       'noise': noise.assign(seed=a.seed), 'bestofk': bestofk_table(states).assign(seed=a.seed),
                       'signcheck': sc.assign(seed=a.seed),
                       'timing': pd.DataFrame([C.timing_row(meta, 'diag_b4', tm.read())])},
                      extra_files=list(dict.fromkeys(inputs + [Path(a.state_bundle or STATE.format(s=a.seed))])),
                      metadata=meta)


def regress(seed, bank_dir, state_bundle=None, names=STAGE2_REGRESS):
    """Stored Stage 2 B4 ranking rows of `names` reproduced bit for bit by the adapter (CSV serialisation)."""
    stored_req = json.loads(Path(f'{S2}b4_seed{seed}_request.json').read_text())['config']
    spec = {s.split('=', 1)[0]: s.split('=', 1)[1] for s in stored_req['scorer']}
    states, _ = load_states(seed, state_bundle or stored_req['state_bundle'], bank_dir)
    scorers, _, _ = load_scorers([f'{n}={spec[n]}' for n in names], seed)
    _, _, _, rank, _ = B4.analyze(states, scorers, stored_req['true_gap'], stored_req['noise_reps'])
    mine = rank.assign(seed=seed)
    old = pd.read_csv(f'{S2}b4_seed{seed}_ranking.csv', float_precision='round_trip')
    old = old[old.scorer.isin(names)].drop(columns=[c for c in STAMP if c in old.columns]).reset_index(drop=True)
    cols = list(old.columns)
    t_old = old.to_csv(index=False); t_new = mine[cols].reset_index(drop=True).to_csv(index=False)
    return {'seed': seed, 'scorers': list(names), 'n_rows': len(old), 'identical': t_old == t_new,
            'first_diff': next((i for i, (x, y) in enumerate(zip(t_old.splitlines(), t_new.splitlines())) if x != y), None)}


def _policy_scores(model, cfg, G, n, res, cands, pe):
    with torch.no_grad():
        X = torch.tensor(d0.node_features(G, n, cfg, pe_cache=pe), device=P.DEV)
        An = d0.norm_adj_dev(G, n); Araw = d0.dense_raw_adj(G, n) if cfg.encoder in ('gin', 'gat') else An
        h = model.encode(An, Araw, X)
        cf = d0.lookahead_feats(G, cands) if cfg.lookahead else None
        w_t = torch.ones(5, device=P.DEV) if cfg.preference else None
        sc = model.score(h, torch.tensor(cands, device=P.DEV).long(), torch.tensor(res, device=P.DEV), cf, w_t)
    return sc.detach().cpu().numpy()


def load_policy_from_arm(bundle, seed):
    """(model, cfg, record, traj path, eval meta) of a policy evaluation bundle (Stage 1 a2eval or Stage 4/5 arm)."""
    k, model, cfg, rec = load_scorer('policy', bundle, seed)
    if k != 'policy':
        raise ValueError(f'{bundle}: replay needs a policy checkpoint, got {k}')
    pre = str(bundle)[:-len('_bundle.json')]
    return model, cfg, rec, Path(pre + '_traj.csv'), Path(pre + '_targets.csv')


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
        valid = []
        for i, sw in enumerate(cands):
            P.base.apply_swap(G, sw); ok = P._valid_after(G, was, ncc); P.base.apply_swap(G, P._revert(sw))
            valid.append(ok)
        sc = _policy_scores(model, cfg, G, n, res, cands, pe) if cands else np.array([])
        chosen = next((int(i) for i in np.argsort(-sc, kind='stable') if valid[int(i)]), None) if cands else None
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
                       exp_regret_rand6=(expected_best_of_k(ws, min(K, len(ws))) - best),
                       policy_beats_k6=int(wc < wk6), policy_ties_k6=int(wc == wk6),
                       chosen_in_k6=int(chosen in k6), policy_rank_frac=(int((ws < wc).sum())) / max(len(ws) - 1, 1))
            P.base.apply_swap(G, cands[chosen])
            res = np.asarray(env.residuals(G))
            if not np.allclose(res, Rv[chosen]) or abs(float(np.abs(res).max()) - float(r['W'])) > 1e-9:
                raise RuntimeError(f'replay state differs from the recorded W at target {tid} step {t + 1}')
        rows.append(row)
    return rows


def cmd_replay(a):
    _guard(a)
    model, cfg, rec, traj_p, targ_p = load_policy_from_arm(a.arm_bundle, a.seed)
    traj = pd.read_csv(traj_p, low_memory=False)
    ents = P.load_bank(a.seed, 'eval', a.eval_targets, a.bank_dir, build_if_missing=False)
    tg = pd.read_csv(targ_p, low_memory=False)
    tids = sorted(set(traj.target_id))
    ents = [e for e in ents if e['target_id'] in tids][:a.max_targets or None]
    config = {'seed': a.seed, 'name': a.name, 'arm': rec, 'eval_bank': P.bank_digests(ents), 'T': a.eval_T, 'K': POOL_K,
              'traj_sha256': P.file_sha256(traj_p), 'experiment': 'diag_replay', 'max_targets': a.max_targets}
    if C.preflight(a.out_prefix, 'mlj_s5_replay', config):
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
    C.write_artifacts(a.out_prefix, 'mlj_s5_replay', config,
                      {'steps': st.assign(seed=a.seed, name=a.name), 'summary': pd.DataFrame(summ),
                       'timing': pd.DataFrame([C.timing_row(meta, 'diag_replay', tm.read())])},
                      extra_files=[Path(a.arm_bundle)], metadata=meta)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('b4')
    b.add_argument('--seed', type=int, required=True); b.add_argument('--out-prefix', required=True)
    b.add_argument('--scorer', action='append', default=[], required=True)
    b.add_argument('--state-bundle'); b.add_argument('--true-gap', type=float, default=0.1)
    b.add_argument('--noise-reps', type=int, default=1); b.add_argument('--bank-dir', default=str(P.BANK_DIR))
    r = sub.add_parser('regress')
    r.add_argument('--seed', type=int, default=0); r.add_argument('--out', required=True)
    r.add_argument('--bank-dir', default=str(P.BANK_DIR))
    p = sub.add_parser('replay')
    p.add_argument('--seed', type=int, required=True); p.add_argument('--name', required=True)
    p.add_argument('--arm-bundle', required=True); p.add_argument('--out-prefix', required=True)
    p.add_argument('--bank-dir', default=str(P.BANK_DIR)); p.add_argument('--eval-targets', type=int, default=20)
    p.add_argument('--eval-T', type=int, default=60)
    p.add_argument('--max-targets', type=int, default=0, help='pilot / smoke only (0 = all)')
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.init('dense', 'one'); C2.init_dense()
    P.setup_logging()
    if a.cmd == 'b4':
        cmd_b4(a)
    elif a.cmd == 'regress':
        r = regress(a.seed, a.bank_dir)
        P.atomic_write_text(a.out, json.dumps(r, indent=1))
        print(f'regress seed {a.seed}: identical={r["identical"]} ({r["n_rows"]} rows) -> {a.out}')
        if not r['identical']:
            raise SystemExit(1)
    else:
        if a.max_targets and not C.is_pilot(a.out_prefix):
            raise ValueError('--max-targets is a pilot option (prefix with _pilot)')
        cmd_replay(a)
    C.require('dense')


if __name__ == '__main__':
    main()
