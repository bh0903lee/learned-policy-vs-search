"""C1 information ladder (plan v2 §5 C1; audit §3 C1 — binding redesign).

ONE learner, SEVEN arms that differ ONLY in a fixed per-candidate channel mask:
  common to every arm : current-state graph encoding (GCN, Fiedler PE of the CURRENT state, emb 32), the swap's four
                        endpoint embeddings, the current 5 residuals and the (standardised) target vector;
  per-candidate extra : exact one-step residual change Δr_k(candidate) = r_k(after swap) − r_k(now) for the OPEN
                        channels k only; closed channels are fed as exact zeros by a fixed (non-trainable) mask buffer
                        and are NEVER computed at evaluation time.
  arms (KEYS order C, ℓ, Q, λ2, r):
      S0     : none                        S3_ell : r, C, ℓ
      S1     : r   (assortativity, local)  S3_Q   : r, C, Q
      S2     : r, C (both local metrics)   S3_lam : r, C, λ2
      S4     : all five (= full oracle per candidate)
Identical across arms: architecture (input width included — masked inputs are zeros, not removed; the mask itself
is NOT an input feature, so the initial FUNCTION is identical across arms, review N7), initial weights
(seed_everything(seed) before construction), collected states/candidates/labels (one shared collection
bundle per seed), label (log1p of the TRUE one-step W after the swap), loss, optimiser, number of updates and the
minibatch sequence (own seeded generator). Hence any arm difference is attributable to the opened channels.

Costs are accounted SEPARATELY (audit): current-state measurement (post-step full oracle, 1/step, P.ORACLE),
candidate channel evaluations per metric (calls and process-CPU seconds per key), encoder/feature time.

Positive control: direct W-greedy K6 (mlj_stage2.cells --method greedy --score W --K 6) on the same eval banks.

Effects (analysis.py; estimates with CIs, no verdicts): per seed S_arm = 12-band equal-weight mean satisfaction;
Dlocal=(S2−S0)/2, Dglobal=(S4−S2)/2, Dglobal−Dlocal; S3_x − S2 for x∈{ℓ,Q,λ2} (three arms, Bonferroni column);
W-greedy − S4 (positive-control recovery).

CLI (from direction5):
  python -m mlj_stage2.c1_ladder collect --seed 0 --out-prefix results/mlj_s2_r_mlj_s2_c1collect_seed0
  python -m mlj_stage2.c1_ladder arm --seed 0 --arm S2 --collect-bundle results/mlj_s2_r_mlj_s2_c1collect_seed0_bundle.json \
      --out-prefix results/mlj_s2_r_mlj_s2_c1_S2_seed0
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from mlj import run_unified as R
from mlj_stage2 import common as C
from mlj_stage2 import splits as SP

P = C.P
d0 = R.d0
CM = P.CM
KEYS = list(P.KEYS)
TOL = np.array([P.base.TOL[k] for k in KEYS], np.float32)
ARMS = {
    'S0': (),
    'S1': ('assortativity',),
    'S2': ('assortativity', 'clustering'),
    'S3_ell': ('assortativity', 'clustering', 'avg_path_length'),
    'S3_Q': ('assortativity', 'clustering', 'modularity'),
    'S3_lam': ('assortativity', 'clustering', 'spectral_gap'),
    'S4': tuple(KEYS),
}
LOCAL = ('assortativity', 'clustering')
GLOBAL = ('avg_path_length', 'modularity', 'spectral_gap')
COLLECT_STEP_OFFSET = 100000          # candidate-law step keys of collection never meet evaluation keys (0..T)


def mask_of(arm):
    return np.array([k in ARMS[arm] for k in KEYS], np.float32)


def model_cfg():
    """Shared encoder/PE config: GCN + Fiedler PE (k_pe 6), emb 32, candidate law of the protocol."""
    return d0.D0Config(encoder='gcn', pe='fiedler', lookahead=False)


def sym_log(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


class C1Scorer(nn.Module):
    """Lower score = better candidate (predicts log1p(W after swap))."""

    def __init__(self, in_dim, cfg, hidden=64):
        super().__init__()
        self.cfg = cfg; e = cfg.emb
        self.enc = d0.Encoder(in_dim, cfg)
        self.head = nn.Sequential(nn.Linear(5 * e + 15, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))
        self.register_buffer('mask', torch.zeros(5))           # FIXED per arm; part of the state_dict

    def head_input(self, h, cands, r_now, tgt_std, delta):
        """cands [K,4] long; r_now [5]; tgt_std [5]; delta [K,5] (closed channels are zeroed HERE as well)."""
        K = cands.shape[0]
        emb = h[cands].reshape(K, -1)
        g = h.mean(0, keepdim=True).expand(K, -1)
        state = torch.cat([sym_log(r_now), tgt_std]).unsqueeze(0).expand(K, -1)
        ch = sym_log(delta) * self.mask
        return torch.cat([emb, g, state, ch], dim=1)

    def forward(self, An, X, cands, r_now, tgt_std, delta):
        h = self.enc(An, An, X)
        return self.head(self.head_input(h, cands, r_now, tgt_std, delta)).squeeze(1)


def new_scorer(cfg, arm, seed):
    P.seed_everything(seed)                                    # identical initial weights for every arm
    m = C1Scorer(4 + cfg.k_pe, cfg).to(P.DEV)
    m.mask.copy_(torch.tensor(mask_of(arm)))
    return m


# ───────────────────────────── exact per-channel evaluation ─────────────────────────────
class ChannelCost:
    def __init__(self):
        self.calls = {k: 0 for k in KEYS}; self.cpu = {k: 0.0 for k in KEYS}; self.errors = 0

    def as_dict(self, prefix='ch'):
        d = {f'{prefix}_calls_{k}': self.calls[k] for k in KEYS}
        d.update({f'{prefix}_cpu_{k}': round(self.cpu[k], 4) for k in KEYS})
        return d


def channel_residuals(G, keys, targets, cost):
    """Exact TOL-unit residuals of ONLY the requested metrics (same functions as compute5 under the installed
    oracle). Closed channels stay 0 and are not computed. Raises P.OracleError (strict policy)."""
    out = np.zeros(5, np.float32)
    for k in keys:
        i = KEYS.index(k); c0 = time.process_time()
        try:
            v = float(CM.METRIC_FUNCTIONS[k](G))
        except P.OracleError:
            cost.errors += 1; raise
        except Exception as e:                                 # strict: never a 0.0 surrogate
            cost.errors += 1; raise P.OracleError(f'{k} failed: {e!r}') from e
        finally:
            cost.cpu[k] += time.process_time() - c0; cost.calls[k] += 1
        if not math.isfinite(v):
            cost.errors += 1; raise P.OracleError(f'non-finite {k}')
        out[i] = np.float32((v - targets[k]) / P.base.TOL[k])
    return out


def deltas_for(G, cands_valid, keys, targets, r_now, cost):
    """Per candidate Δ for the open keys (zeros elsewhere). Returns (list of valid swaps, [K,5] array)."""
    keep, rows = [], []
    for sw in cands_valid:
        P.base.apply_swap(G, sw)
        try:
            r = channel_residuals(G, keys, targets, cost)
        except P.OracleError:
            P.base.apply_swap(G, P._revert(sw)); continue
        P.base.apply_swap(G, P._revert(sw))
        d = np.zeros(5, np.float32)
        for k in keys:
            i = KEYS.index(k); d[i] = r[i] - r_now[i]
        keep.append(sw); rows.append(d)
    return keep, (np.stack(rows) if rows else np.zeros((0, 5), np.float32))


# ───────────────────────────── collection (shared by all arms) ─────────────────────────────
def graph_from_edges(edges, n):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(map(tuple, edges)); return G


def collect(entries, seed, episodes, T, K, p_greedy, cfg):
    """States from a fixed behaviour policy (per step: W-greedy over the evaluated candidates with probability
    p_greedy, else a uniformly random evaluated candidate; own seeded generator), each with the first K VALID
    candidates of the seeded protocol law and their EXACT full post-swap residuals (labels need all five)."""
    if T >= 1000:
        raise ValueError('collect T must be < 1000 (step-key layout)')
    abl = cfg.cand_cfg(); states = []; rows = []
    for e in entries:
        P.validate_entry(e)
        env = P.BankEnv(e); tid = e['target_id']; law = P.CandidateLaw('seeded', seed, tid, abl)
        tvec = np.array([e['target'][k] for k in KEYS], np.float32)
        for ep in range(episodes):
            rng = np.random.default_rng(np.random.SeedSequence([seed, tid, ep, 0xC1C0]))
            G, res = env.reset(e['warm_seed']); G = G.copy(); n = G.number_of_nodes()
            for t in range(T):
                key = COLLECT_STEP_OFFSET + ep * 1000 + t
                pool, pe, _ = law.pool(G, n, key)
                was = nx.is_connected(G); ncc = 1 if was else nx.number_connected_components(G)
                cands, after = [], []
                for i in law.order(len(pool), key):
                    if len(cands) >= K:
                        break
                    sw = pool[i]; P.base.apply_swap(G, sw)
                    if not P._valid_after(G, was, ncc):
                        P.base.apply_swap(G, P._revert(sw)); continue
                    r2 = env.residuals(G)                      # collection: oracle errors abort (strict policy)
                    P.base.apply_swap(G, P._revert(sw)); cands.append(sw); after.append(r2)
                if not cands:
                    rows.append({'target_id': tid, 'episode': ep, 'step': t, 'n_cands': 0, 'stored': 0}); continue
                after = np.stack(after).astype(np.float32); Wa = np.abs(after).max(1)
                X = d0.node_features(G, n, cfg, pe_cache=pe).astype(np.float32)
                si = len(states)
                states.append({'state': si, 'target_id': tid, 'episode': ep, 'step': t, 'n': n,
                               'edges': np.array(sorted((min(u, v), max(u, v)) for u, v in G.edges()), np.int32),
                               'X': X, 'r_now': res.astype(np.float32), 'target': tvec,
                               'cands': np.array(cands, np.int64), 'r_after': after, 'g_sha1': P.edge_sha1(G)})
                greedy = bool(rng.random() < p_greedy)
                pick = int(np.argmin(Wa)) if greedy else int(rng.integers(len(cands)))
                rows.append({'target_id': tid, 'episode': ep, 'step': t, 'n_cands': len(cands), 'stored': 1,
                             'state': si, 'W_now': float(np.abs(res).max()), 'W_best_after': float(Wa.min()),
                             'pick': pick, 'behaviour': 'greedy' if greedy else 'random'})
                P.base.apply_swap(G, cands[pick]); res = after[pick]   # exact: same oracle, deterministic
    return states, pd.DataFrame(rows)


# ───────────────────────────── training ─────────────────────────────
def split_states(states):
    """Fixed, outcome-independent: the LAST collection episode of every target is the diagnostic hold-out (if there
    is only one episode, every 5th state). Never used for selection or early stopping."""
    eps = max(s['episode'] for s in states)
    if eps >= 1:
        val = [i for i, s in enumerate(states) if s['episode'] == eps]
    else:
        val = [i for i in range(len(states)) if i % 5 == 4]
    vs = set(val)
    return [i for i in range(len(states)) if i not in vs], val


def tensors(s, mask_np, norm):
    An = d0.norm_adj_dev(graph_from_edges(s['edges'], s['n']), s['n'])
    X = torch.tensor(s['X'], device=P.DEV)
    cands = torch.tensor(s['cands'], device=P.DEV).long()
    r_now = torch.tensor(s['r_now'], device=P.DEV)
    tgt = torch.tensor((s['target'] - norm['mu']) / norm['sd'], device=P.DEV, dtype=torch.float32)
    delta = torch.tensor((s['r_after'] - s['r_now'][None, :]) * mask_np[None, :], device=P.DEV)
    y = torch.tensor(np.log1p(np.abs(s['r_after']).max(1)), device=P.DEV)
    return An, X, cands, r_now, tgt, delta, y


def target_norm(states):
    T = np.stack([s['target'] for s in states]).astype(np.float64)
    return {'mu': T.mean(0).astype(np.float32), 'sd': np.maximum(T.std(0), 1e-6).astype(np.float32)}


def rank_metrics(pred, W):
    """Within ONE state: pairwise order accuracy on truly different pairs, top-1 hit and W regret of argmin."""
    pred = np.asarray(pred, float); W = np.asarray(W, float); ok = tot = 0
    for i in range(len(W)):
        for j in range(i + 1, len(W)):
            if abs(W[i] - W[j]) > 1e-9:
                tot += 1; ok += int((pred[i] - pred[j]) * (W[i] - W[j]) > 0)
    c = int(np.argmin(pred))
    return ok, tot, int(W[c] == W.min()), float(W[c] - W.min())


def train_arm(states, arm, seed, updates, states_per_batch, lr):
    cfg = model_cfg(); mask_np = mask_of(arm); norm = target_norm(states)
    model = new_scorer(cfg, arm, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tr, val = split_states(states)
    gen = np.random.default_rng(np.random.SeedSequence([seed, 0xC1A7]))   # same minibatch sequence for every arm
    log = []
    for u in range(updates):
        idx = gen.choice(tr, size=min(states_per_batch, len(tr)), replace=False)
        loss = 0.0; npairs = 0
        for i in idx:
            An, X, cands, r_now, tgt, delta, y = tensors(states[i], mask_np, norm)
            pred = model(An, X, cands, r_now, tgt, delta)
            loss = loss + ((pred - y) ** 2).sum(); npairs += len(y)
        loss = loss / max(npairs, 1)
        opt.zero_grad(); loss.backward(); opt.step()
        if u % 100 == 0 or u == updates - 1:
            log.append({'update': u, 'train_mse': float(loss.detach())})
    model.eval(); ok = tot = top = 0; reg = []; mse = []
    with torch.no_grad():
        for i in val:
            An, X, cands, r_now, tgt, delta, y = tensors(states[i], mask_np, norm)
            pred = model(An, X, cands, r_now, tgt, delta).cpu().numpy()
            W = np.abs(states[i]['r_after']).max(1)
            a, b, c, d = rank_metrics(pred, W); ok += a; tot += b; top += c; reg.append(d)
            mse.append(float(((pred - y.cpu().numpy()) ** 2).mean()))
    diag = {'val_states': len(val), 'train_states': len(tr), 'val_mse': float(np.mean(mse)) if mse else np.nan,
            'val_pair_acc': ok / tot if tot else np.nan, 'val_pairs': tot,
            'val_top1': top / len(val) if val else np.nan, 'val_regret_W': float(np.mean(reg)) if reg else np.nan}
    return model, cfg, norm, log, diag


# ───────────────────────────── evaluation rollout ─────────────────────────────
def c1_rollout(entry, model, arm, norm, T, K, seed):
    """Protocol-identical rollout (seeded pool + order, reject rule, K-valid walk, post-step full evaluation for the
    state), scoring candidates with the C1 scorer from OPEN channels only."""
    C.require_dense()
    keys = ARMS[arm]; cfg = model.cfg; cost = ChannelCost()
    w0, c0, o0 = time.time(), time.process_time(), P.ORACLE.total
    env = P.BankEnv(entry); tid = entry['target_id']; law = P.CandidateLaw('seeded', seed, tid, cfg.cand_cfg())
    G, res = env.reset(entry['warm_seed']); G = G.copy(); n = G.number_of_nodes()
    tgt = torch.tensor((np.array([entry['target'][k] for k in KEYS], np.float32) - norm['mu']) / norm['sd'],
                       device=P.DEV, dtype=torch.float32)
    first = {b: -1 for b in P.BANDS}; hit_or = {b: -1 for b in P.BANDS}; rows = []
    enc_cpu = 0.0; tot_rej = tot_noop = post_err = 0

    def mark(step, r):
        for b in P.BANDS:
            if first[b] < 0 and P.TB.sat_band(r, P.get_band(b)):
                first[b] = step; hit_or[b] = P.ORACLE.total - o0

    def row(step, sw, noop, nsc, rej, ch_calls):
        rows.append({'target_id': tid, 'step': step, 'noop': int(noop), 'n_scored': nsc, 'n_rejected': rej,
                     'a': sw[0] if sw else -1, 'b': sw[1] if sw else -1, 'c': sw[2] if sw else -1,
                     'd': sw[3] if sw else -1, 'channel_calls': ch_calls, 'oracle_cum': P.ORACLE.total - o0,
                     'W': float(np.abs(res).max()), **{f'r_{k}': float(res[i]) for i, k in enumerate(KEYS)}})

    mark(0, res); row(0, None, False, 0, 0, 0)
    for t in range(T):
        pool, pe, _ = law.pool(G, n, t)
        was = nx.is_connected(G); ncc = 1 if was else nx.number_connected_components(G)
        valid, rej = [], 0
        for i in law.order(len(pool), t):                       # same K-valid walk as greedy (conn=reject)
            if len(valid) >= K:
                break
            sw = pool[i]; P.base.apply_swap(G, sw); ok = P._valid_after(G, was, ncc); P.base.apply_swap(G, P._revert(sw))
            if ok:
                valid.append(sw)
            else:
                rej += 1
        calls0 = sum(cost.calls.values())
        cands, delta = deltas_for(G, valid, keys, env.targets, res, cost)
        tot_rej += rej
        if not cands:
            tot_noop += 1; mark(t + 1, res); row(t + 1, None, True, 0, rej, sum(cost.calls.values()) - calls0)
            continue
        e0 = time.process_time()
        with torch.no_grad():
            X = torch.tensor(d0.node_features(G, n, cfg, pe_cache=pe), device=P.DEV)
            An = d0.norm_adj_dev(G, n)
            sc = model(An, X, torch.tensor(cands, device=P.DEV).long(), torch.tensor(res, device=P.DEV), tgt,
                       torch.tensor(delta, device=P.DEV)).cpu().numpy()
        enc_cpu += time.process_time() - e0
        sw = cands[int(np.argmin(sc))]
        P.base.apply_swap(G, sw)
        try:
            r_new = env.residuals(G)
        except P.OracleError:
            P.base.apply_swap(G, P._revert(sw)); tot_noop += 1; post_err += 1
            mark(t + 1, res); row(t + 1, None, True, len(cands), rej, sum(cost.calls.values()) - calls0); continue
        res = r_new; mark(t + 1, res); row(t + 1, sw, False, len(cands), rej, sum(cost.calls.values()) - calls0)
    s = {'target_id': tid, 'warm_seed': entry['warm_seed'], 'g0_sha1': entry['g0_sha1'],
         'entry_digest': entry['entry_digest'], 'g0_connected': int(entry['connected']), 'steps': T,
         'n_rejected': tot_rej, 'n_noop': tot_noop, 'channel_errors': cost.errors, 'post_step_errors': post_err,
         'oracle_total': P.ORACLE.total - o0, 'W_min': float(min(r['W'] for r in rows)),
         'encoder_cpu_s': round(enc_cpu, 4), 'wall_s': round(time.time() - w0, 3),
         'cpu_s': round(time.process_time() - c0, 3), **cost.as_dict()}
    for b in P.BANDS:
        s[f'hit_{b}'] = first[b]
    for b in P.BANDS:
        s[f'hit_oracle_{b}'] = hit_or[b]
    return rows, s


# ───────────────────────────── CLI ─────────────────────────────
def load_collection(bundle):
    b = C.validate_bundle(bundle, 'mlj_s2_c1_collect')
    _, man = C.read_manifest(bundle)
    data = P.gz_pickle_load(str(bundle)[:-len('_bundle.json')] + '_data.pkl.gz')
    if data['content_id'] != man['metadata']['content_id']:
        raise ValueError('C1 collection content id mismatch')
    return b, man, data


def content_id(states):
    import hashlib
    h = hashlib.sha256()
    for s in states:
        for k in ('edges', 'X', 'r_now', 'target', 'cands', 'r_after'):
            h.update(np.ascontiguousarray(s[k]).tobytes())
        h.update(f"{s['target_id']}:{s['episode']}:{s['step']}:{s['n']}".encode())
    return h.hexdigest()


def cmd_collect(a):
    C.guard_smoke(a.seed, a.train_targets, a.collect_T, a.smoke, a.out_prefix)
    entries, trec = SP.load_eligible(a.seed, 'train', a.train_targets, a.bank_dir)
    cfg = model_cfg()
    config = {k: v for k, v in vars(a).items() if k not in ('bank_dir', 'func')}
    config['train_bank'] = P.bank_digests(entries); config['eligibility'] = {'train': trec}
    if C.preflight(a.out_prefix, 'mlj_s2_c1_collect', config):
        return
    tm = P.Timer()
    with P.ORACLE.phase('collect'):
        states, rows = collect(entries, a.seed, a.episodes, a.collect_T, a.collect_K, a.p_greedy, cfg)
    cost = tm.read()
    if not states:
        raise RuntimeError('C1 collection produced no states')
    cid = content_id(states)
    data = Path(a.out_prefix + '_data.pkl.gz')
    P.atomic_pickle_gz({'states': states, 'content_id': cid, 'cfg': dataclasses.asdict(cfg)}, data)
    meta = {'seed': a.seed, 'experiment': 'C1', 'n_states': len(states), 'content_id': cid,
            'eligibility': {'train': trec}}
    C.write_artifacts(a.out_prefix, 'mlj_s2_c1_collect', config,
                      {'states': rows.assign(seed=a.seed), 'timing': pd.DataFrame([C.timing_row(meta, 'collect', cost)])},
                      extra_files=[data], metadata=meta)


def cmd_arm(a):
    C.guard_smoke(a.seed, a.eval_targets, a.eval_T, a.smoke, a.out_prefix)
    if a.arm not in ARMS:
        raise ValueError(a.arm)
    _, man, data = load_collection(a.collect_bundle)
    if man['config']['seed'] != a.seed:
        raise ValueError('collection seed mismatch')
    entries, erec = SP.load_eligible(a.seed, 'eval', a.eval_targets, a.bank_dir)
    config = {k: v for k, v in vars(a).items() if k not in ('bank_dir', 'func')}
    config.update(eval_bank=P.bank_digests(entries), collection_id=man['metadata']['content_id'],
                  eligibility={'eval': erec},
                  open_channels=list(ARMS[a.arm]))
    if C.preflight(a.out_prefix, 'mlj_s2_c1_arm', config):
        return
    tm = P.Timer()
    model, cfg, norm, log, diag = train_arm(data['states'], a.arm, a.seed, a.updates, a.states_per_batch, a.lr)
    train_cost = tm.read()
    train_meta = {'method': 'c1_' + a.arm, 'arm': a.arm, 'seed': a.seed, 'updates': a.updates,
                  'states_per_batch': a.states_per_batch, 'lr': a.lr, 'collection_id': man['metadata']['content_id'],
                  'label': 'log1p(W after swap, exact dense)', 'loss': 'MSE', 'open_channels': list(ARMS[a.arm])}
    ckpt = Path(a.out_prefix + '_model.pt')
    blob = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'method': 'c1_' + a.arm,
            'cfg': dataclasses.asdict(cfg), 'train_meta': train_meta, 'train_bank': man['config']['train_bank'],
            'norm': {k: v.tolist() for k, v in norm.items()}, 'train_cost': train_cost, 'diag': diag,
            'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(), 'stage2_source': C.source_digest()}
    blob['train_fingerprint'] = C.fingerprint(train_meta=train_meta, model_cfg=blob['cfg'], train_bank=blob['train_bank'])
    P.atomic_torch_save(blob, ckpt)
    meta = {'seed': a.seed, 'method': 'c1_' + a.arm, 'label': 'c1_' + a.arm, 'arm': a.arm, 'eval_T': a.eval_T,
            'K': a.K, 'conn': 'reject', 'rng': 'seeded', 'eps_profile': 'tol', 'eval_split': 'eval',
            'model_id': P.file_sha256(ckpt), 'train_fingerprint': blob['train_fingerprint']}
    tm = P.Timer(); traj = []; summ = []
    with P.ORACLE.phase('eval'):
        for e in entries:
            P.validate_entry(e)
            rows, s = c1_rollout(e, model, a.arm, norm, a.eval_T, a.K, a.seed)
            traj += [{**meta, **r} for r in rows]; summ.append({**meta, **s})
    ev = tm.read()
    tables = {'bands': pd.DataFrame(P.band_rows_from_summaries(summ, meta)), 'targets': pd.DataFrame(summ),
              'traj': pd.DataFrame(traj),
              'timing': pd.DataFrame([C.timing_row(meta, 'eval', ev), C.timing_row(meta, 'train', train_cost)]),
              'train': pd.DataFrame([{**meta, **r} for r in log] + [{**meta, 'update': -1, **diag}])}
    C.write_artifacts(a.out_prefix, 'mlj_s2_c1_arm', config, tables, extra_files=[a.collect_bundle],
                      checkpoints=[ckpt], metadata={**meta, 'diag': diag, 'eligibility': {'eval': erec}})


def load_arm_model(ckpt_path, arm=None):
    ck = C.load_checkpoint_blob(ckpt_path)
    if arm is not None and ck['train_meta']['arm'] != arm:
        raise ValueError('C1 checkpoint arm mismatch')
    cfg = d0.D0Config(**ck['cfg']); m = C1Scorer(4 + cfg.k_pe, cfg).to(P.DEV)
    m.load_state_dict(ck['state_dict']); m.eval()
    if not np.array_equal(m.mask.cpu().numpy(), mask_of(ck['train_meta']['arm'])):
        raise ValueError('C1 checkpoint mask differs from its arm definition')
    return m, ck, {k: np.array(v, np.float32) for k, v in ck['norm'].items()}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--seed', type=int, required=True); c.add_argument('--out-prefix', required=True)
    c.add_argument('--train-targets', type=int, default=12); c.add_argument('--episodes', type=int, default=4)
    c.add_argument('--collect-T', type=int, default=60); c.add_argument('--collect-K', type=int, default=8)
    c.add_argument('--p-greedy', type=float, default=0.5)
    c.add_argument('--bank-dir', default=str(P.BANK_DIR)); c.add_argument('--smoke', action='store_true')
    c.set_defaults(func=cmd_collect)
    r = sub.add_parser('arm')
    r.add_argument('--seed', type=int, required=True); r.add_argument('--arm', choices=sorted(ARMS), required=True)
    r.add_argument('--collect-bundle', required=True); r.add_argument('--out-prefix', required=True)
    r.add_argument('--eval-targets', type=int, default=20); r.add_argument('--eval-T', type=int, default=60)
    r.add_argument('--K', type=int, default=6); r.add_argument('--updates', type=int, default=3000)
    r.add_argument('--states-per-batch', type=int, default=8); r.add_argument('--lr', type=float, default=1e-3)
    r.add_argument('--bank-dir', default=str(P.BANK_DIR)); r.add_argument('--smoke', action='store_true')
    r.set_defaults(func=cmd_arm)
    return ap


def main(argv=None):
    C.init_dense(); P.setup_logging()
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == '__main__':
    main()
