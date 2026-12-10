"""B4 representation collisions (plan v2 §5 B4; audit §3 B4). Descriptive, per seed; connected-G0 targets only.

Data: the Stage 1 A1(a) mixed-source state bank (random / greedy / value rollouts, depths 0-9, 8 shared VALID
candidates per state with their exact dense post-swap residuals) — validated with the unmodified Stage 1 validator.
Scorers: the ACTUAL B1 checkpoints (value_fiedler, value_none, bc, dagger, ppo, reinforce, scst; validated B1
bundles, mlj.stage1.runner.load_checkpoint) and, optionally, the C1 ladder arms (Stage 2 bundles).

For every scorer and every state, each candidate is described at FIVE levels taken from the real forward pass
(review M2):
  raw_endpoint   : pre-encoder node features of the 4 swap endpoints + every non-graph input of that candidate
                   (policy: current residual, lookahead features standardised over the state's candidates; C1: state
                   vector + masked channels; value: candidate residual), endpoints read on the graph the scorer encodes
  raw_receptive  : the scorer's actual full input incl. what its 2-layer GCN receives: for policies / C1 the endpoint
                   rows of [X, An X, An^2 X] (the 2-hop receptive field of the endpoint embeddings) + non-graph
                   inputs; for value scorers (which encode the whole candidate graph and mean-pool) the full
                   flattened [X, An X, An^2 X] of the candidate graph + residual
  pre_head       : the encoder's per-candidate representation entering the scoring head
  hidden         : the head's last hidden layer
  output         : the scalar score (oriented so that lower = preferred)
Distances are computed ONLY between candidates of the SAME state. Validation states (target_id % 4 == 0,
outcome-independent) fix, per scorer and level, a scale (median within-state distance) and a collision threshold by
an explicit criterion (NOT a quantile, which would make collision rates ≈ q by construction):
  tie tolerance ε = TIE_REL × max(1, median |score|) — the scorer's own numerical noise (deterministic float32
  forward; differences below ε are not resolvable);
  output level: collided iff |Δscore| ≤ ε;
  other levels: τ_L = the largest scaled distance d* such that, among validation pairs with d ≤ d* (at least
  N_MIN pairs), ≥ TIE_SHARE of the pairs have |Δscore| ≤ ε — i.e. the radius inside which the scorer itself does
  not separate candidates; if no such radius exists, τ_L = 0 (no collision zone; reported).
A pair is "truly distinct" when its true one-step W gap exceeds max(--true-gap, 2 × label-noise floor); the floor
is measured by re-evaluating every candidate's true W (--noise-reps). Sensitivity: fixed scaled thresholds
SENS_TAUS and true-gap levels SENS_GAPS are reported next to the criterion row, each row with the base rate
of truly distinct pairs. Transitions (criterion threshold, main gap): truly distinct pairs coincident at
raw_receptive; separated at raw_receptive but collided at pre_head; separated at pre_head but tied at output.
Held-out pairwise ranking accuracy, top-1 rate and selection regret are reported on test states.

This is a diagnostic of these checkpoints on this bank; it does NOT establish a bounded-radius impossibility.

CLI (from direction5):
  python -m mlj_stage2.b4_collisions --seed 0 --state-bundle results/mlj_s1_r_mlj_s1_state_seed0_bundle.json \
     --scorer value_fiedler=results/mlj_s1_r_mlj_s1_b1_value_fiedler_seed0_bundle.json ... \
     --out-prefix results/mlj_s2_r_mlj_s2_b4_seed0
"""
from __future__ import annotations

import argparse
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from mlj import run_unified as R
from mlj_stage2 import common as C
from mlj_stage2 import c1_ladder as L

P = C.P
d0 = R.d0
KEYS = list(P.KEYS)
LEVELS = ('raw_endpoint', 'raw_receptive', 'pre_head', 'hidden', 'output')
TIE_REL = 1e-5            # scorer tie tolerance relative to max(1, median |score|)
TIE_SHARE = 0.95          # share of validation pairs inside the radius that the scorer must leave tied
N_MIN = 5                 # minimum validation pairs inside a collision radius
SENS_TAUS = (0.01, 0.03, 0.1)
SENS_GAPS = (0.02, 0.05)
B1_METHODS = ('value_fiedler', 'value_none', 'bc', 'dagger', 'ppo', 'reinforce', 'scst')


def is_val(target_id):
    return int(target_id) % 4 == 0


# ───────────────────────────── extractors (actual forward passes) ─────────────────────────────
def _head_hidden(seq, x):
    """Run an nn.Sequential head; return (last hidden activation, output)."""
    mods = list(seq); last_lin = max(i for i, m in enumerate(mods) if isinstance(m, torch.nn.Linear))
    h = x
    for m in mods[:last_lin]:
        h = m(h)
    return h, mods[last_lin](h)


def state_graph(state):
    return P.graph_from_record(state['graph'])


def _receptive(An, X):
    """[X, An X, An^2 X] — exactly what a 2-layer GCN on (An, X) can see at each node."""
    AX = An @ X
    return torch.cat([X, AX, An @ AX], 1)


def extract_value(net, cfg, state):
    G = state_graph(state); n = G.number_of_nodes(); out = []
    for cand in state['candidates']:
        Gc = G.copy(); P.base.apply_swap(Gc, tuple(cand['swap']))
        if P.edge_sha1(Gc) != cand['candidate_hash']:
            raise ValueError('candidate hash mismatch')
        r = torch.tensor(np.asarray(cand['residual'], np.float32), device=P.DEV)
        X = torch.tensor(d0.node_features(Gc, n, cfg), device=P.DEV)
        An = d0.norm_adj_dev(Gc, n); Araw = d0.dense_raw_adj(Gc, n) if cfg.encoder in ('gin', 'gat') else An
        ends = torch.tensor(list(cand['swap']), device=P.DEV).long()
        with torch.no_grad():
            h = net.enc(An, Araw, X); emb = torch.cat([h.mean(0), r]); hid, o = _head_hidden(net.head, emb)
            ref = float(net.forward(An, Araw, X, r))
            rf = _receptive(An, X)
        if not np.isclose(float(o), ref, atol=1e-5):
            raise RuntimeError('value extractor diverged from the real forward pass')
        out.append({'raw_endpoint': torch.cat([X[ends].flatten(), r]).numpy(),
                    'raw_receptive': torch.cat([rf.flatten(), r]).numpy(),
                    'pre_head': emb.numpy(), 'hidden': hid.numpy(), 'score': float(o)})
    return out


def extract_policy(policy, cfg, state, r_now):
    G = state_graph(state); n = G.number_of_nodes()
    cands = [tuple(c['swap']) for c in state['candidates']]; K = len(cands)
    X = torch.tensor(d0.node_features(G, n, cfg), device=P.DEV)
    An = d0.norm_adj_dev(G, n); Araw = d0.dense_raw_adj(G, n) if cfg.encoder in ('gin', 'gat') else An
    rt = torch.tensor(r_now, device=P.DEV)
    with torch.no_grad():
        h = policy.encode(An, Araw, X)
        cf = d0.lookahead_feats(G, cands) if cfg.lookahead else None
        ci = torch.tensor(cands, device=P.DEV).long()
        extra = [rt.unsqueeze(0).expand(K, -1)] + ([cf] if cf is not None else [])
        emb = torch.cat([h[ci].reshape(K, -1)] + extra, 1)
        hid, o = _head_hidden(policy.scorer, emb)
        ref = policy.score(h, ci, rt, cf, None)
        raw_e = torch.cat([X[ci].reshape(K, -1)] + extra, 1)
        raw_r = torch.cat([_receptive(An, X)[ci].reshape(K, -1)] + extra, 1)
    if not torch.allclose(o.squeeze(1), ref, atol=1e-5):
        raise RuntimeError('policy extractor diverged from the real forward pass')
    return [{'raw_endpoint': raw_e[i].numpy(), 'raw_receptive': raw_r[i].numpy(), 'pre_head': emb[i].numpy(),
             'hidden': hid[i].numpy(), 'score': -float(o[i])}       # policies maximise: negate so lower = preferred
            for i in range(K)]


def extract_c1(model, norm, state, r_now):
    G = state_graph(state); n = G.number_of_nodes(); cfg = model.cfg
    cands = np.array([c['swap'] for c in state['candidates']], np.int64); K = len(cands)
    after = np.stack([np.asarray(c['residual'], np.float32) for c in state['candidates']])
    mask = model.mask.cpu().numpy()
    tvec = np.array([state['target'][k] for k in KEYS], np.float32)
    X = torch.tensor(d0.node_features(G, n, cfg), device=P.DEV); An = d0.norm_adj_dev(G, n)
    ci = torch.tensor(cands, device=P.DEV).long(); rt = torch.tensor(r_now, device=P.DEV)
    tg = torch.tensor((tvec - norm['mu']) / norm['sd'], device=P.DEV, dtype=torch.float32)
    de = torch.tensor((after - r_now[None, :]) * mask[None, :], device=P.DEV)
    with torch.no_grad():
        h = model.enc(An, An, X)
        emb = model.head_input(h, ci, rt, tg, de); hid, o = _head_hidden(model.head, emb)
        ref = model(An, X, ci, rt, tg, de)
        extra = emb[:, 5 * cfg.emb:]                         # state vector (10) + masked channels (5)
        raw_e = torch.cat([X[ci].reshape(K, -1), extra], 1)
        raw_r = torch.cat([_receptive(An, X)[ci].reshape(K, -1), extra], 1)
    if not torch.allclose(o.squeeze(1), ref, atol=1e-5):
        raise RuntimeError('C1 extractor diverged from the real forward pass')
    return [{'raw_endpoint': raw_e[i].numpy(), 'raw_receptive': raw_r[i].numpy(), 'pre_head': emb[i].numpy(),
             'hidden': hid[i].numpy(), 'score': float(o[i])} for i in range(K)]


# ───────────────────────────── within-state pair statistics ─────────────────────────────
def within_pairs(per_state):
    """per_state: list of dicts {state, target_id, source, W[K], levels{level: [K,D]}}. One record per unordered
    candidate pair INSIDE each state (never across states)."""
    out = []
    for s in per_state:
        W = np.asarray(s['W'], float); K = len(W)
        sc = np.asarray(s['levels']['output'], float).reshape(-1)
        for i in range(K):
            for j in range(i + 1, K):
                rec = {'state': s['state'], 'target_id': s['target_id'], 'source': s['source'], 'i': i, 'j': j,
                       'gap': abs(W[i] - W[j]), 'sign_true': np.sign(W[i] - W[j]),
                       'sign_score': np.sign(sc[i] - sc[j]), 'dscore': abs(sc[i] - sc[j])}
                for lv, V in s['levels'].items():
                    v = np.asarray(V, float)
                    rec['d_' + lv] = float(np.linalg.norm(np.atleast_1d(v[i] - v[j])))
                out.append(rec)
    return pd.DataFrame(out)


def tie_tolerance(per_state):
    scores = np.concatenate([np.asarray(s['levels']['output'], float).reshape(-1) for s in per_state]) \
        if per_state else np.zeros(1)
    return TIE_REL * max(1.0, float(np.median(np.abs(scores))))


def fit_thresholds(val_pairs, eps):
    """Scale and collision threshold per level from VALIDATION pairs only (criterion in the module docstring)."""
    th = {}
    for lv in LEVELS:
        d = val_pairs['d_' + lv].to_numpy(float)
        med = float(np.median(d)) if len(d) else 0.0
        scale = med if med > 0 else 1.0
        if lv == 'output':
            th[lv] = {'scale': scale, 'tau': eps / scale, 'eps': eps, 'n_val_pairs': len(d),
                      'n_val_inside': int((d <= eps).sum()), 'criterion': '|dscore| <= eps'}
            continue
        order = np.argsort(d / scale, kind='stable'); ds = (d / scale)[order]
        tied = (val_pairs['dscore'].to_numpy(float) <= eps)[order]
        share = np.cumsum(tied) / np.arange(1, len(ds) + 1) if len(ds) else np.zeros(0)
        ok = [k for k in range(N_MIN - 1, len(ds)) if share[k] >= TIE_SHARE]
        tau = float(ds[max(ok)]) if ok else 0.0
        th[lv] = {'scale': scale, 'tau': tau, 'eps': eps, 'n_val_pairs': len(d),
                  'n_val_inside': int(max(ok) + 1) if ok else 0,
                  'criterion': f'largest radius with >= {TIE_SHARE:g} of >= {N_MIN} val pairs tied at output'}
    return th


def _collided(pairs, lv, th, tau=None):
    t = th[lv]['tau'] if tau is None else tau
    if lv == 'output' and tau is None:
        return pairs.dscore <= th[lv]['eps']
    return (pairs['d_' + lv] / th[lv]['scale']) <= t


def collision_summary(pairs, th, gaps):
    """Rows per (level, threshold kind, true-gap level), each with the base rate of truly distinct pairs."""
    rows = []
    for gap in gaps:
        distinct = pairs.gap > gap
        for lv in LEVELS:
            for kind, tau in [('criterion', None)] + [(f'fixed_{t:g}', t) for t in SENS_TAUS]:
                c = _collided(pairs, lv, th, tau)
                rows.append({'level': lv, 'threshold': kind,
                             'tau_scaled': th[lv]['tau'] if tau is None else tau, 'true_gap': gap,
                             'n_pairs': len(pairs), 'n_distinct': int(distinct.sum()),
                             'base_rate_distinct': float(distinct.mean()) if len(pairs) else np.nan,
                             'collided_frac': float(c.mean()) if len(c) else np.nan,
                             'collided_and_distinct_frac': float((c & distinct).mean()) if len(c) else np.nan,
                             'p_collided_given_distinct': float(c[distinct].mean()) if distinct.any() else np.nan,
                             'p_distinct_given_collided': float(distinct[c].mean()) if c.any() else np.nan})
    return rows


def transitions(pairs, th, gap):
    """Once per scorer (criterion thresholds): where do truly distinct pairs stop being separated?"""
    distinct = pairs.gap > gap
    c = {lv: _collided(pairs, lv, th) for lv in LEVELS}
    n = max(len(pairs), 1)
    return {'true_gap': gap, 'n_pairs': len(pairs), 'n_distinct': int(distinct.sum()),
            'distinct_coincident_at_raw_receptive_frac': float((c['raw_receptive'] & distinct).sum() / n),
            'distinct_separated_raw_receptive_collided_pre_head_frac':
                float((~c['raw_receptive'] & c['pre_head'] & distinct).sum() / n),
            'distinct_separated_pre_head_tied_output_frac': float((~c['pre_head'] & c['output'] & distinct).sum() / n),
            'distinct_coincident_at_raw_endpoint_frac': float((c['raw_endpoint'] & distinct).sum() / n)}


def ranking_summary(per_state, pairs, gap_eff):
    d = pairs[pairs.gap > gap_eff]
    acc = float((d.sign_score == d.sign_true).mean()) if len(d) else np.nan
    ties = float((d.sign_score == 0).mean()) if len(d) else np.nan
    reg, top = [], []
    for s in per_state:
        W = np.asarray(s['W'], float); sc = np.asarray(s['levels']['output'], float).reshape(-1)
        c = int(np.argmin(sc)); reg.append(W[c] - W.min()); top.append(float(W[c] == W.min()))
    return {'pair_acc': acc, 'score_ties_on_distinct': ties, 'n_distinct_pairs': len(d),
            'top1': float(np.mean(top)) if top else np.nan, 'regret_W': float(np.mean(reg)) if reg else np.nan,
            'n_states': len(per_state)}


# ───────────────────────────── inputs ─────────────────────────────
def r_now_of(state):
    """True current residual of a state (1 counted dense oracle call; not stored by the Stage 1 bank)."""
    env = types.SimpleNamespace(targets=state['target'])
    return P.counted_residuals(env, state_graph(state)).astype(np.float32)


def noise_floor(states, reps):
    """Re-evaluate the true post-swap residual of every candidate `reps` times; report the maximum discrepancy
    (the label-noise floor of the true one-step W) and order flips among pairs."""
    if reps <= 0:
        return {'reps': 0, 'max_abs_dW': np.nan, 'pair_flips': np.nan, 'n_pairs': 0}, 0.0
    mx = 0.0; flips = 0; npair = 0
    for s in states:
        G = state_graph(s); env = types.SimpleNamespace(targets=s['target'])
        W0 = np.array([np.abs(c['residual']).max() for c in s['candidates']], float)
        for _ in range(reps):
            W1 = []
            for c in s['candidates']:
                Gc = G.copy(); P.base.apply_swap(Gc, tuple(c['swap']))
                W1.append(float(np.abs(P.counted_residuals(env, Gc)).max()))
            W1 = np.array(W1); mx = max(mx, float(np.abs(W1 - W0).max()) if len(W1) else 0.0)
            for i in range(len(W0)):
                for j in range(i + 1, len(W0)):
                    npair += 1; flips += int(np.sign(W0[i] - W0[j]) != np.sign(W1[i] - W1[j]))
    return {'reps': reps, 'max_abs_dW': mx, 'pair_flips': flips, 'n_pairs': npair}, mx


def load_scorers(specs, seed):
    """name=bundle. Stage 1 B1 bundles -> legacy checkpoints (validated); Stage 2 C1 arm bundles -> C1 scorers."""
    from mlj.stage1 import runner as RN
    out, inputs = {}, []
    for spec in specs:
        name, bundle = spec.split('=', 1); bundle = Path(bundle)
        head = json.loads(bundle.read_text()).get('kind', '')
        if head.startswith('mlj_s2_'):
            b = C.validate_bundle(bundle, 'mlj_s2_c1_arm')
            model, ck, norm = L.load_arm_model(bundle.parent / next(iter(b['models'])))
            if ck['train_meta']['seed'] != seed:
                raise ValueError(f'{name}: C1 seed mismatch')
            out[name] = ('c1', model, norm)
        else:
            b = C.external_bundle(bundle, 'mlj_s1_b1')
            if len(b.get('models', {})) != 1:
                raise ValueError(f'{name}: B1 bundle must link exactly one checkpoint')
            model, cfg, blob = RN.load_checkpoint(bundle.parent / next(iter(b['models'])))
            if blob['train_meta'].get('seed', blob.get('seed')) != seed or blob['method'] != name:
                raise ValueError(f'{name}: B1 checkpoint method/seed mismatch')
            out[name] = ('value' if blob['method'] in R.VALUE else 'policy', model, cfg)
        inputs.append(bundle)
    return out, inputs


def collect_dev_states(entries, seed, steps, rank_cands):
    """DEV/SMOKE ONLY: a Stage-1-format state bank from random and W-greedy rollouts of dev-seed entries."""
    states = []
    for e in entries:
        for source in ('random', 'greedy'):
            rows, _ = P.rollout(e, P.RolloutCfg(source, T=steps, K=6, conn='reject', rng='seeded', seed=seed,
                                                score='W'))
            G = P.graph_from_record(e['graph']); env = P.BankEnv(e)
            for row in rows[:steps]:
                if row['step'] and not row['noop']:
                    P.base.apply_swap(G, tuple(row[k] for k in 'abcd'))
                n = G.number_of_nodes(); law = P.CandidateLaw('seeded', seed, e['target_id'], L.model_cfg().cand_cfg())
                pool, _, _ = law.pool(G, n, 20000 + row['step'], stream='aux')
                was = P.nx.is_connected(G); ncc = P.nx.number_connected_components(G); sel = []
                for ci in law.order(len(pool), 20000 + row['step'], stream='aux'):
                    if len(sel) >= rank_cands:
                        break
                    ch = G.copy(); P.base.apply_swap(ch, pool[ci])
                    if not P._valid_after(ch, was, ncc):
                        continue
                    sel.append({'swap': list(pool[ci]), 'residual': [float(x) for x in env.residuals(ch)],
                                'candidate_hash': P.edge_sha1(ch)})
                states.append({'state': len(states), 'seed': seed, 'target_id': e['target_id'], 'source': source,
                               'depth': row['step'], 'graph': P.graph_to_record(G), 'target': e['target'],
                               'entry_digest': e['entry_digest'], 'candidates': sel})
    return states


def analyze(states, scorers, true_gap, noise_reps):
    usable = [s for s in states if len(s['candidates']) >= 2]
    with P.ORACLE.phase('b4_rnow'):
        rnow = {s['state']: r_now_of(s) for s in usable}
    with P.ORACLE.phase('b4_noise'):
        noise, mx = noise_floor(usable, noise_reps)
    gap_eff = max(true_gap, 2 * (mx if np.isfinite(mx) else 0.0))
    gaps = sorted(set(SENS_GAPS) | {gap_eff})
    th_rows, pair_rows, tr_rows, rank_rows = [], [], [], []
    for name, (kind, model, aux) in scorers.items():
        per = []
        for s in usable:
            if kind == 'value':
                ex = extract_value(model, aux, s)
            elif kind == 'policy':
                ex = extract_policy(model, aux, s, rnow[s['state']])
            else:
                ex = extract_c1(model, aux, s, rnow[s['state']])
            levels = {lv: np.stack([x[lv] for x in ex]) for lv in LEVELS if lv != 'output'}
            levels['output'] = np.array([[x['score']] for x in ex])
            per.append({'state': s['state'], 'target_id': s['target_id'], 'source': s['source'],
                        'W': [float(np.abs(c['residual']).max()) for c in s['candidates']], 'levels': levels})
        pairs = within_pairs(per)
        isv = pairs.target_id.map(is_val)
        val, test = pairs[isv], pairs[~isv]
        eps = tie_tolerance([x for x in per if is_val(x['target_id'])])
        th = fit_thresholds(val, eps)
        th_rows += [{'scorer': name, 'level': lv, **v} for lv, v in th.items()]
        for split, pp in (('validation', val), ('test', test)):
            pair_rows += [{'scorer': name, 'split': split, 'main_gap': gap_eff, **r} for r in collision_summary(pp, th, gaps)]
            tr_rows.append({'scorer': name, 'split': split, **transitions(pp, th, gap_eff)})
        for split, keep in (('validation', True), ('test', False)):
            ps = [x for x in per if is_val(x['target_id']) == keep]
            pp = pairs[isv == keep]
            rank_rows.append({'scorer': name, 'split': split, 'source': 'all', **ranking_summary(ps, pp, gap_eff)})
            for src in sorted({x['source'] for x in ps}):
                rank_rows.append({'scorer': name, 'split': split, 'source': src,
                                  **ranking_summary([x for x in ps if x['source'] == src], pp[pp.source == src], gap_eff)})
    return (pd.DataFrame(th_rows), pd.DataFrame(pair_rows), pd.DataFrame(tr_rows), pd.DataFrame(rank_rows),
            pd.DataFrame([{**noise, 'true_gap': true_gap, 'gap_eff': gap_eff, 'n_states': len(usable),
                           'n_states_lt2': len(states) - len(usable)}]))


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--out-prefix', required=True)
    ap.add_argument('--state-bundle', help='Stage 1 A1(a) state-bank bundle (production input)')
    ap.add_argument('--scorer', action='append', default=[], help='name=bundle (B1 bundle or C1 arm bundle)')
    ap.add_argument('--true-gap', type=float, default=0.1, help='minimum true W gap (TOL units; tightest band u)')
    ap.add_argument('--noise-reps', type=int, default=1)
    ap.add_argument('--dev-states', action='store_true', help='SMOKE ONLY: build a dev state bank from the dev bank')
    ap.add_argument('--dev-targets', type=int, default=2); ap.add_argument('--dev-steps', type=int, default=3)
    ap.add_argument('--eval-targets', type=int, default=20, help='size of the Stage 1 eval population (filtered)')
    ap.add_argument('--bank-dir', default=str(P.BANK_DIR)); ap.add_argument('--smoke', action='store_true')
    return ap


def main(argv=None):
    C.init_dense(); P.setup_logging()
    a = build_parser().parse_args(argv)
    C.guard_smoke(a.seed, a.dev_targets if a.dev_states else 0, a.dev_steps if a.dev_states else 0, a.smoke,
                  a.out_prefix)
    if a.dev_states != a.smoke:
        raise ValueError('--dev-states is the smoke path and requires --smoke (production uses --state-bundle)')
    if a.true_gap < 0 or not a.scorer:
        raise ValueError('invalid B4 settings')
    from mlj_stage2 import splits as SP
    inputs = []
    if a.dev_states:
        ents, erec = SP.load_eligible(a.seed, 'eval', a.dev_targets, a.bank_dir)
        states = collect_dev_states(ents, a.seed, a.dev_steps, 4)
        state_id = P.sha256_json(states)
    else:
        C.external_bundle(a.state_bundle, 'mlj_s1_state_bank')
        sp =Path(str(a.state_bundle)[:-len('_bundle.json')] + '_states.json')
        states = json.loads(sp.read_text())
        if {s['seed'] for s in states} != {a.seed}:
            raise ValueError('state bank seed mismatch')
        inputs.append(Path(a.state_bundle)); state_id = P.file_sha256(sp)
        # author decision 2026-11-11: states of targets whose eval G0 is disconnected are excluded (recorded)
        _, erec = SP.load_eligible(a.seed, 'eval', a.eval_targets, a.bank_dir)
        digests = {e['entry_digest'] for e in P.load_bank(a.seed, 'eval', a.eval_targets, a.bank_dir, False)
                   if e['target_id'] in erec['eligible_ids']}
        n0 = len(states)
        states = [s for s in states if s['target_id'] in erec['eligible_ids'] and s['entry_digest'] in digests]
        erec = {**erec, 'states_before': n0, 'states_after': len(states)}
    scorers, sinputs = load_scorers(a.scorer, a.seed); inputs += sinputs
    config = {k: v for k, v in vars(a).items() if k != 'bank_dir'}; config['state_id'] = state_id
    config['eligibility'] = {'eval': erec}
    if C.preflight(a.out_prefix, 'mlj_s2_b4', config):
        return
    tm = P.Timer()
    th, pairs, trans, rank, noise = analyze(states, scorers, a.true_gap, a.noise_reps)
    meta = {'seed': a.seed, 'experiment': 'B4', 'val_rule': 'target_id % 4 == 0', 'eligibility': {'eval': erec}}
    C.write_artifacts(a.out_prefix, 'mlj_s2_b4', config,
                      {'thresholds': th.assign(seed=a.seed), 'pairs': pairs.assign(seed=a.seed),
                       'transitions': trans.assign(seed=a.seed),
                       'ranking': rank.assign(seed=a.seed), 'noise': noise.assign(seed=a.seed),
                       'timing': pd.DataFrame([C.timing_row(meta, 'b4', tm.read())])},
                      extra_files=list(dict.fromkeys(inputs)), metadata=meta)


if __name__ == '__main__':
    main()
