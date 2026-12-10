"""Protocol B rollouts for SAMPLED policies (GFlowNet, random best-of-6), the DMGG adapter, and long-horizon (T_N)
prefixes (plan §3.2, §3.4, §4.8).

``sample_rollout`` follows the protocol's learned-kind rules (mlj.protocol.rollout, conn=reject, rng=seeded):
  * every step t: candidate pool from the SEEDED law (CandidateLaw('seeded', seed, target_id), keyed by
    (seed, target, step, sub = sample index): sample 0 uses the protocol's CRN pool, samples 1..5 their own pool
    streams, so the n_s trajectories of best-of-6 are independent also in their candidate pools (review m2)); candidates that disconnect the graph are removed (validity is checked in the
    seeded K-order, i.e. with the same apply/revert history as the protocol's oracle-scored kinds); the policy scores
    the WHOLE valid pool (no oracle call, the graph is not mutated); one oracle call evaluates the post-step state
    (61 calls for T = 60 incl. G0);
  * no valid candidate -> no-op step (counted); the rollout never stops early on a band;
  * selection: 'argmax' (first maximum), 'sample' (inverse CDF of softmax(logits) with ONE uniform per step from a
    separate stream numpy PCG64(SeedSequence([seed, target_id, sample_index, salt, protocol SALT])) — torch's global RNG
    is never consumed), 'uniform' (uniform over the valid pool from the same kind of stream);
  * STOP (GFlowNet): stop_mode 'allow' appends the policy's STOP logit (choosing it ends the trajectory: the remaining
    steps are not taken and no further hit is possible), 'block' masks it (always T steps);
  * rows have the protocol row schema (+ 'n_valid', 'stop'); hits are marked right after each oracle call with the
    protocol band test (TB.sat_band); summary fields match mlj.protocol.rollout (hit_<b>, hit_oracle_<b>, ...).
``prefix_summary(rows, summ, T)`` derives the T-step result from a longer rollout of the same entry: first hits are
monotone, so hit_b(T) = hit_b if hit_b <= T else -1; oracle and rejection counts are summed over the rows with
step <= T; wall/CPU are NaN (not separable). Valid for every protocol kind (the candidate law and all selection
streams are keyed by step, so the first T steps of a T_N rollout are the T-step rollout; tested).
``dmgg_rollout``: the factorized DMGG policy has its own action space (pairs of edges), so the protocol candidate law
cannot be matched (table footnote). Pool = the SEEDED plain law (k_pe=0, frac_bridge=0: DMGG's own
base.Ablation('dmgg', 0, 0.0)) keyed like the protocol; first choice = the legacy greedy decoding
(exp_d5_45._factorized_pick(greedy=True), u12 path); if that swap disconnects the graph it is REDRAWN from the policy's
factorized distribution restricted to the not-yet-rejected pool (stream salt 949), at most 32 times; then a no-op.
Redraws and no-ops are recorded per step and per target.
"""
from __future__ import annotations

import time

import networkx as nx
import numpy as np
import torch

from mlj_stage3 import common as C

P = C.P
base = P.base
TB = P.TB
MAX_REDRAW = 32


def stream(seed, tid, sample_idx, salt):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [int(seed), int(tid), int(sample_idx), int(salt), P.SALT])))


def _softmax(x):
    x = np.asarray(x, np.float64); z = x - x.max(); e = np.exp(z)
    return e / e.sum()


def choose(logits, select, u, rank=None):
    """Index chosen from logits. 'argmax': maximum, ties broken by `rank` (the seeded K-order position; default: first
    index) — the tie rule of the protocol's scored kinds; 'sample'/'uniform': inverse CDF with the uniform u."""
    if select == 'argmax':
        x = np.asarray(logits, np.float64)
        top = np.flatnonzero(x == x.max())
        return int(top[0] if rank is None else min(top, key=lambda i: rank[i]))
    p = np.full(len(logits), 1.0 / len(logits)) if select == 'uniform' else _softmax(logits)
    c = np.cumsum(p); c[-1] = 1.0
    return int(np.searchsorted(c, u, side='right'))


def valid_pool(G, cands, order=None):
    """Valid (connectivity-preserving) candidates in POOL order. Each candidate is applied and reverted once, in the
    seeded K-order of the protocol (law.order) — exactly the mutation history of the protocol's oracle-scored kinds
    (adjacency insertion order, and hence later seeded pools, depend on it; parity-tested against kind 'head')."""
    was = nx.is_connected(G); ncc = 1 if was else nx.number_connected_components(G)
    ok = {}
    for i in (order if order is not None else range(len(cands))):
        sw = cands[i]; base.apply_swap(G, sw); ok[i] = P._valid_after(G, was, ncc); base.apply_swap(G, P._revert(sw))
    out = [cands[i] for i in range(len(cands)) if ok[i]]
    return out, len(cands) - len(out)


def _row(tid, step, sw, noop, pool, nb, nvalid, rej, otraj, m, r, gh, o_cum, stop=0, oerr=0):
    d = {'target_id': tid, 'row_kind': 'path', 'step': step, 'noop': int(noop), 'node_id': -1, 'parent_id': -1,
         'a': sw[0] if sw else -1, 'b': sw[1] if sw else -1, 'c': sw[2] if sw else -1, 'd': sw[3] if sw else -1,
         'g_sha1': gh, 'pool': pool, 'n_bridge': nb, 'n_scored': 0, 'n_valid': nvalid, 'n_rejected': rej,
         'oracle_select': 0, 'oracle_traj': otraj, 'oracle_error': oerr, 'oracle_cum': o_cum, 'oracle': P.ORACLE_MODE,
         'stop': int(stop)}
    for k in P.KEYS:
        d[f'm_{k}'] = float(m[k]) if m is not None else float('nan')
    for i, k in enumerate(P.KEYS):
        d[f'r_{k}'] = float(r[i])
    d['W'] = float(np.abs(r).max())
    return d


def sample_rollout(entry, T, seed, scorer, *, select='sample', stop_mode='none', sample_idx=0, salt=None,
                   abl=None, record_traj=True):
    """scorer(G, n, valid_cands, res, pe) -> (cand_logits[len(valid)], stop_logit or None). See module docstring."""
    if select not in ('sample', 'argmax', 'uniform') or stop_mode not in ('none', 'allow', 'block'):
        raise ValueError('invalid select / stop_mode')
    if select != 'argmax' and salt is None:
        raise ValueError('sampled selection requires a stream salt')
    w0, c0, o0 = time.time(), time.process_time(), P.ORACLE.total
    env = P.BankEnv(entry); warm = entry['warm_seed']; tid = entry['target_id']
    abl = abl or base.Ablation('mlj', k_pe=base.K_PE_DEFAULT, frac_bridge=base.FRAC_BRIDGE_DEFAULT)
    law = P.CandidateLaw('seeded', seed, tid, abl)
    rng = stream(seed, tid, sample_idx, salt) if select != 'argmax' else None
    G, res = env.reset(warm); G = G.copy(); n = G.number_of_nodes()
    cur_m = dict(env.last_m); cur_h = entry['g0_sha1']
    first_hit = {b: -1 for b in P.BANDS}; hit_oracle = {b: -1 for b in P.BANDS}
    rows = []; tot_rej = tot_noop = 0; stopped_at = -1; bridge = []

    def mark(step, r):
        for b in P.BANDS:
            if first_hit[b] < 0 and TB.sat_band(r, P.get_band(b)):
                first_hit[b] = step; hit_oracle[b] = P.ORACLE.total - o0

    mark(0, res)
    rows.append(_row(tid, 0, None, False, 0, 0, 0, 0, 1, cur_m, res, cur_h, P.ORACLE.total - o0))
    for t in range(T):
        u = float(rng.random()) if rng is not None else None
        cands, pe, nb = law.pool(G, n, t, sub=sample_idx)
        if cands:
            bridge.append(nb / len(cands))
        order = law.order(len(cands), t, sub=sample_idx)
        valid, rej = valid_pool(G, cands, order)
        tot_rej += rej
        if not valid:
            tot_noop += 1; mark(t + 1, res)
            rows.append(_row(tid, t + 1, None, True, len(cands), nb, 0, rej, 0, cur_m, res, cur_h, P.ORACLE.total - o0))
            continue
        logits, stop_logit = scorer(G, n, valid, res, pe)
        logits = list(np.asarray(logits, np.float64))
        if len(logits) != len(valid):
            raise ValueError('scorer returned a wrong number of logits')
        if stop_mode == 'allow':
            if stop_logit is None:
                raise ValueError('stop_mode allow needs a STOP logit')
            logits.append(float(stop_logit))
        pos = {i: r for r, i in enumerate(order)}
        rank = [pos[cands.index(sw)] for sw in valid] + [len(order)]
        i = choose(logits, select, u, rank)
        if stop_mode == 'allow' and i == len(valid):
            stopped_at = t
            rows.append(_row(tid, t + 1, None, True, len(cands), nb, len(valid), rej, 0, cur_m, res, cur_h,
                             P.ORACLE.total - o0, stop=1))
            tot_noop += 1
            break
        sw = valid[i]; base.apply_swap(G, sw); r_new = P._try_res(env, G)
        if r_new is None:
            base.apply_swap(G, P._revert(sw)); tot_noop += 1; mark(t + 1, res)
            rows.append(_row(tid, t + 1, None, True, len(cands), nb, len(valid), rej, 1, cur_m, res, cur_h,
                             P.ORACLE.total - o0, oerr=1))
            continue
        res = r_new; cur_m = dict(env.last_m); cur_h = P.edge_sha1(G); mark(t + 1, res)
        rows.append(_row(tid, t + 1, sw, False, len(cands), nb, len(valid), rej, 1, cur_m, res, cur_h,
                         P.ORACLE.total - o0))
    summ = {'target_id': tid, 'warm_seed': warm, 'g0_sha1': entry['g0_sha1'], 'g0_hash_ok': 1,
            'entry_digest': entry['entry_digest'], 'steps': rows[-1]['step'], 'n_rejected': tot_rej, 'n_noop': tot_noop,
            'oracle_errors': env.oracle_errors, 'oracle': P.ORACLE_MODE, 'oracle_total': P.ORACLE.total - o0,
            'oracle_select': 0, 'oracle_traj': int(sum(r['oracle_traj'] for r in rows)),
            'bridge_frac_mean': float(np.mean(bridge)) if bridge else float('nan'),
            'W_min': float(min(r['W'] for r in rows)), 'stopped_at': stopped_at, 'sample': sample_idx,
            'wall_s': round(time.time() - w0, 3), 'cpu_s': round(time.process_time() - c0, 3)}
    assert summ['oracle_traj'] == summ['oracle_total'], 'oracle accounting mismatch'
    for b in P.BANDS:
        summ[f'hit_{b}'] = first_hit[b]
    for b in P.BANDS:
        summ[f'hit_oracle_{b}'] = hit_oracle[b]
    return (rows if record_traj else []), summ


def prefix_summary(rows, summ, T):
    """T-step summary of a longer rollout (see module docstring). rows: that rollout's path rows."""
    pre = [r for r in rows if r['step'] <= T]
    if not pre or max(r['step'] for r in pre) != min(T, summ['steps']):
        raise ValueError('prefix needs the full trajectory rows up to T')
    out = dict(summ)
    out['steps'] = pre[-1]['step']
    for k in ('n_rejected', 'oracle_select', 'oracle_traj', 'oracle_error'):
        if k in pre[0]:
            out[{'oracle_error': 'oracle_errors'}.get(k, k)] = int(sum(r[k] for r in pre))
    out['n_noop'] = int(sum(r['noop'] for r in pre))
    out['oracle_total'] = int(pre[-1]['oracle_cum'])
    out['W_min'] = float(min(r['W'] for r in pre))
    for b in P.BANDS:
        h = summ[f'hit_{b}']
        keep = 0 <= h <= T
        out[f'hit_{b}'] = h if keep else -1
        out[f'hit_oracle_{b}'] = summ[f'hit_oracle_{b}'] if keep else -1
        if f'hit_oracle_depthdone_{b}' in summ:
            out[f'hit_oracle_depthdone_{b}'] = summ[f'hit_oracle_depthdone_{b}'] if keep else -1
    if 'stopped_at' in summ and summ['stopped_at'] >= T:
        out['stopped_at'] = -1
    out['wall_s'] = float('nan'); out['cpu_s'] = float('nan'); out['prefix_of_T'] = summ['steps']
    return out


# ───────────────────────────── GFlowNet scorer ─────────────────────────────
def gfn_scorer(pol, target):
    """GFN_M5 forward logits over the valid pool + STOP logit (features identical to exp_d5_37.rollout_m5; the Fiedler
    PE comes from the protocol pool call, i.e. the same base.laplacian_pe(G, n, 6))."""
    D = P.d0.DEV
    goal = torch.tensor(np.array([target[k] for k in P.KEYS], np.float32), device=D)

    def f(G, n, valid, res, pe):
        with torch.no_grad():
            X = torch.tensor(base.node_features_pe(G, n, 6, sign_flip=False, pe=pe), device=D)
            h = pol.enc(P.d0.norm_adj_dev(G, n), X)
            sc, st = pol.forward_logits(h, torch.tensor(valid, device=D).long(),
                                        torch.tensor(np.asarray(res, np.float32), device=D), goal)
        return sc.detach().cpu().numpy(), float(st.detach().cpu())
    return f


def uniform_scorer(G, n, valid, res, pe):
    return np.zeros(len(valid)), None


# ───────────────────────────── DMGG adapter ─────────────────────────────
def _factorized_joint(M45, pol, h, cands):
    """Joint probability p1(first edge) * p2(second | first) per candidate (same arithmetic as _factorized_pick)."""
    import torch.nn.functional as Fnn
    by_first = {}
    for sw in cands:
        by_first.setdefault((sw[0], sw[1]), []).append(sw)
    firsts = list(by_first)
    fe = pol._edge_emb(h, firsts)
    p1 = Fnn.softmax(torch.clamp(pol.h1(fe).squeeze(-1), -20, 20), dim=0)
    out = {}
    for i1, first in enumerate(firsts):
        seconds = by_first[first]
        se = pol._edge_emb(h, [(s[2], s[3]) for s in seconds])
        l2 = torch.clamp(pol.h2(torch.cat([fe[i1].unsqueeze(0).expand(len(seconds), -1), se], dim=-1)).squeeze(-1), -20, 20)
        p2 = Fnn.softmax(l2, dim=0)
        for j, s in enumerate(seconds):
            out[tuple(s)] = float(p1[i1]) * float(p2[j])
    return out


def dmgg_rollout(entry, T, seed, pol, M45, *, salt, record_traj=True):
    w0, c0, o0 = time.time(), time.process_time(), P.ORACLE.total
    env = P.BankEnv(entry); warm = entry['warm_seed']; tid = entry['target_id']
    abl = base.Ablation('dmgg', k_pe=0, frac_bridge=0.0)
    law = P.CandidateLaw('seeded', seed, tid, abl)
    rng = stream(seed, tid, 0, salt)
    G, res = env.reset(warm); G = G.copy(); n = G.number_of_nodes()
    tvec = torch.tensor([entry['target'][k] for k in P.KEYS], dtype=torch.float32, device=M45.DEV)
    cur_m = dict(env.last_m); cur_h = entry['g0_sha1']
    first_hit = {b: -1 for b in P.BANDS}; hit_oracle = {b: -1 for b in P.BANDS}
    rows, adapter = [], []; tot_rej = tot_noop = 0

    def mark(step, r):
        for b in P.BANDS:
            if first_hit[b] < 0 and TB.sat_band(r, P.get_band(b)):
                first_hit[b] = step; hit_oracle[b] = P.ORACLE.total - o0

    mark(0, res); rows.append(_row(tid, 0, None, False, 0, 0, 0, 0, 1, cur_m, res, cur_h, P.ORACLE.total - o0))
    pol.eval()
    for t in range(T):
        cands, _pe, nb = law.pool(G, n, t)
        redraws = rej = 0; sw = None
        if cands:
            with torch.no_grad():
                h = pol.embed(M45._feats(G, n), M45._adj(G, n), tvec)
                first, _lp = M45._factorized_pick(pol, h, cands, greedy=True)
                was = nx.is_connected(G); ncc = 1 if was else nx.number_connected_components(G)
                cand, remaining = tuple(first), [tuple(c) for c in cands]
                while True:
                    base.apply_swap(G, cand); ok = P._valid_after(G, was, ncc); base.apply_swap(G, P._revert(cand))
                    if ok:
                        sw = cand; break
                    rej += 1; remaining = [c for c in remaining if c != cand]
                    if redraws >= MAX_REDRAW or not remaining:
                        break
                    joint = _factorized_joint(M45, pol, h, remaining)
                    p = np.array([joint[c] for c in remaining], np.float64); p = p / p.sum()
                    cdf = np.cumsum(p); cdf[-1] = 1.0
                    cand = remaining[int(np.searchsorted(cdf, float(rng.random()), side='right'))]; redraws += 1
        tot_rej += rej
        adapter.append({'target_id': tid, 'step': t + 1, 'pool': len(cands), 'redraws': redraws, 'rejected': rej,
                        'noop': int(sw is None)})
        if sw is None:
            tot_noop += 1; mark(t + 1, res)
            rows.append(_row(tid, t + 1, None, True, len(cands), nb, 0, rej, 0, cur_m, res, cur_h, P.ORACLE.total - o0))
            continue
        base.apply_swap(G, sw); r_new = P._try_res(env, G)
        if r_new is None:
            base.apply_swap(G, P._revert(sw)); tot_noop += 1; mark(t + 1, res)
            rows.append(_row(tid, t + 1, None, True, len(cands), nb, 0, rej, 1, cur_m, res, cur_h, P.ORACLE.total - o0,
                             oerr=1))
            continue
        res = r_new; cur_m = dict(env.last_m); cur_h = P.edge_sha1(G); mark(t + 1, res)
        rows.append(_row(tid, t + 1, sw, False, len(cands), nb, 0, rej, 1, cur_m, res, cur_h, P.ORACLE.total - o0))
    summ = {'target_id': tid, 'warm_seed': warm, 'g0_sha1': entry['g0_sha1'], 'g0_hash_ok': 1,
            'entry_digest': entry['entry_digest'], 'steps': rows[-1]['step'], 'n_rejected': tot_rej, 'n_noop': tot_noop,
            'oracle_errors': env.oracle_errors, 'oracle': P.ORACLE_MODE, 'oracle_total': P.ORACLE.total - o0,
            'oracle_select': 0, 'oracle_traj': int(sum(r['oracle_traj'] for r in rows)),
            'redraws': int(sum(a['redraws'] for a in adapter)), 'W_min': float(min(r['W'] for r in rows)),
            'wall_s': round(time.time() - w0, 3), 'cpu_s': round(time.process_time() - c0, 3)}
    for b in P.BANDS:
        summ[f'hit_{b}'] = first_hit[b]
    for b in P.BANDS:
        summ[f'hit_oracle_{b}'] = hit_oracle[b]
    return (rows if record_traj else []), summ, adapter
