"""A5 real PPO (plan v2 §5 A5; audit §3 A5; review 2026-11-11 M3, N2, N3).

Reference arm: the Stage 1 B1 rows 'ppo' / 'reinforce' (d4_tightband.train_band = one policy-gradient update per
trajectory with a value baseline; for 'ppo' the ratio is identically 1 and the clip never acts).

KEPT IDENTICAL to that arm (mirrors train_band / run_episode_band line by line):
  policy and features (D0Policy, GCN, Fiedler PE with random sign flips, lookahead features); candidate law during
  training (base.candidates_for under the global `random` state, pool of 32, NO connectivity rule, i.e. the action
  mask is all-valid); trainer seeding (seed_everything(100+seed), env._start(100+seed+i)); the training targets of
  the final runs (the full B1 train bank of that seed, 12 targets, not filtered); reward (Δphi − step cost, solve
  bonus), termination band u0.3, γ = 0.97, 300 training episodes, Adam, entropy coefficient 0, value-loss form
  (0.5 × smooth-L1), no gradient clipping; evaluation (Stage 1 protocol rollout 'learned': full pool, best valid).
DIFFERENT because multi-epoch PPO needs it (the complete list):
  1. rollout buffer of `episodes_per_iter` (8) episodes instead of one; every decision stores the graph (edges),
     candidate set, action mask, PE sign vector, node / lookahead features, residual, action, OLD log-prob, value;
  2. log-probs are RE-EVALUATED from the buffer under the current parameters; before the first gradient step of
     every iteration they must equal the stored ones (|Δ| <= reeval_tol) or the job aborts;
  3. `epochs` (4) × minibatches (64) of the clipped surrogate; the ratio is 1 only before the first step;
  4. advantages by GAE(γ, λ = 0.95) with terminal (band solved: no bootstrap) vs truncation (horizon / empty pool:
     bootstrap with V(s_T)); value targets = GAE returns (the reference uses Monte-Carlo returns, no bootstrap);
  5. advantages normalised over the iteration batch (reference: per episode); losses are minibatch MEANS (reference:
     sum over the episode) — so the learning rate is not on the same scale and is tuned;
  6. learning rate and clip range chosen on VALIDATION targets only (reference: lr 1e-3, no tuning).
Other differences that remain and are NOT part of PPO: tuning runs train on split a5train (connected-G0 targets of
the tuning seeds 30000-30002); a separate generator draws the PE signs of the truncation-bootstrap state.
Logged per minibatch (`_ppo_log.csv`): ratio mean/min/max, clip fraction, approximate KL, policy / value loss,
entropy, gradient norm, buffer re-evaluation deviation. `ppo_summary` / `ppo_epoch_table` condense the log; `select`
adds the summary to its grid table. Reported cost: environment steps, oracle calls, CPU time.

Hyper-parameters: the grid lr × clip is evaluated by tuning runs (role tune: tuning seeds, train a5train, evaluate
a5val); `select` fixes the winner (highest mean 12-band validation satisfaction; ties -> lower lr, then lower clip)
before any final run; final runs (role final: seeds 0-19) read only the selection bundle.

CLI (from direction5):
  python -m mlj_stage2.a5_ppo train --role tune --seed 30000 --lr 3e-4 --clip 0.2 \
      --seed-registry results/mlj_s2_r_mlj_s2_seedreg_bundle.json --out-prefix results/mlj_s2_r_mlj_s2_a5tune_lr3e-04_c0.2_seed30000
  python -m mlj_stage2.a5_ppo select --tune-bundle ... --out-prefix results/mlj_s2_r_mlj_s2_a5select
  python -m mlj_stage2.a5_ppo train --role final --seed 0 --selection results/mlj_s2_r_mlj_s2_a5select_bundle.json \
      --out-prefix results/mlj_s2_r_mlj_s2_a5final_seed0
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from mlj import run_unified as R
from mlj_stage2 import cells as CE
from mlj_stage2 import common as C
from mlj_stage2 import splits as SP

P = C.P
d0 = R.d0
GRID_LR = (3e-4, 1e-3)
GRID_CLIP = (0.05, 0.1, 0.2)               # clip 0.05 added: author decision 2026-11-11 after the pilot
MASK_MODES = ('none', 'connectivity')
DEV_LEVELS = (0.05, 0.1, 0.2)


@dataclasses.dataclass
class PPOConfig:
    lr: float = 3e-4
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 64
    episodes_per_iter: int = 8
    total_episodes: int = 300
    gamma: float = 0.97
    lam: float = 0.95
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.0            # 0 = no gradient clipping (as the reference arm)
    train_T: int = 60
    train_band: str = P.TRAIN_BAND
    sign_flip: bool = True
    mask_mode: str = 'none'               # reference arm: no connectivity rule in training
    reeval_tol: float = 1e-4


def model_cfg(pc):
    cfg = R.model_cfg('ppo', pc.train_T)
    cfg.lr = pc.lr; cfg.ppo_clip = pc.clip; cfg.ppo_epochs = pc.epochs
    return cfg


def an_from_edges(edges, n):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(map(tuple, edges))
    return d0.norm_adj_dev(G, n)


def dist_value(policy, X, An, cands, res, cf, mask):
    h = policy.encode(An, An, X)
    logits = policy.score(h, cands, res, cf, None)
    if not bool(mask.all()):
        logits = logits.masked_fill(~mask, -1e9)
    return torch.distributions.Categorical(logits=logits), policy.baseline(h, res, None)


def gae(rewards, values, dones, last_value, gamma, lam):
    """Generalised advantage estimation for ONE episode. dones[t]=1: terminal at t (no bootstrap); the final step of
    a non-terminal episode is a TRUNCATION and bootstraps with last_value = V(s_T)."""
    T = len(rewards); adv = np.zeros(T, np.float64); g = 0.0
    for t in reversed(range(T)):
        if dones[t]:
            next_v, cont = 0.0, 0.0
        else:
            next_v, cont = (values[t + 1] if t + 1 < T else last_value), 1.0
        delta = rewards[t] + gamma * next_v - values[t]
        g = delta + gamma * lam * cont * (g if t + 1 < T else 0.0)
        adv[t] = g
    return adv, adv + np.asarray(values, np.float64)


def run_episode(policy, cfg, pc, env, start_seed, boot_gen):
    """One sampled episode; mirrors d4_tightband.run_episode_band (same global-RNG consumption: candidates_for,
    np.random sign choice, torch Categorical sample) and additionally fills the rollout buffer."""
    band = P.get_band(pc.train_band)
    G, res = env.reset(start_seed); G = G.copy(); n = G.number_of_nodes()
    buf = []; solved = False; reason = 'horizon'
    for t in range(pc.train_T):
        cands, pe = P.base.candidates_for(G, n, cfg.cand_cfg())
        if not cands:
            reason = 'no_pool'; break
        if pc.sign_flip and pe.shape[1] > 0:                 # == base.node_features_pe(sign_flip=True)
            signs = np.random.choice([-1.0, 1.0], size=pe.shape[1]).astype(np.float32)
        else:
            signs = np.ones(pe.shape[1], np.float32)
        if pc.mask_mode == 'connectivity':
            was = nx.is_connected(G); ncc = 1 if was else nx.number_connected_components(G); mask = []
            for sw in cands:
                P.base.apply_swap(G, sw); mask.append(P._valid_after(G, was, ncc)); P.base.apply_swap(G, P._revert(sw))
            if not any(mask):
                reason = 'no_valid'; break
        else:
            mask = [True] * len(cands)
        X = torch.tensor(d0.node_features(G, n, cfg, pe_cache=pe * signs[None, :]), device=P.DEV)
        cf = d0.lookahead_feats(G, cands)
        ci = torch.tensor(cands, device=P.DEV).long(); mk = torch.tensor(mask, device=P.DEV)
        rt = torch.tensor(res, device=P.DEV)
        edges = np.array(sorted((min(u, w), max(u, w)) for u, w in G.edges()), np.int32)   # decision-time graph
        with torch.no_grad():
            dist, v = dist_value(policy, X, an_from_edges(edges, n), ci, rt, cf, mk)
            act = dist.sample(); logp = dist.log_prob(act)
        if not mask[int(act)]:
            raise RuntimeError('masked action sampled')
        pb = P.base.phi(res); P.base.apply_swap(G, cands[int(act)])
        res2 = env.residuals(G)                               # training: oracle errors abort (strict policy)
        r = (P.base.phi(res2) - pb) - P.base.STEP_COST
        solved = P.TB.sat_band(res2, band)
        if solved:
            r += P.base.SOLVE_BONUS
        buf.append({'edges': edges, 'n': n, 'X': X.cpu().numpy(), 'cf': cf.cpu().numpy(),
                    'cands': np.array(cands, np.int64), 'mask': np.array(mask, bool), 'signs': signs,
                    'res': res.astype(np.float32), 'action': int(act), 'old_logp': float(logp), 'value': float(v),
                    'reward': float(r), 'done': int(solved), 'step': t})
        res = res2
        if solved:
            reason = 'terminal'; break
    last_v = 0.0
    if buf and not solved:                                    # truncation: bootstrap V(s_T)
        k = cfg.k_pe
        signs = (boot_gen.choice([-1.0, 1.0], size=k) if pc.sign_flip else np.ones(k)).astype(np.float32)
        pe = P.base.laplacian_pe(G, n, k)
        X = torch.tensor(d0.node_features(G, n, cfg, pe_cache=pe * signs[None, :]), device=P.DEV)
        with torch.no_grad():
            An = an_from_edges(G.edges(), n)
            last_v = float(policy.baseline(policy.encode(An, An, X), torch.tensor(res, device=P.DEV), None))
    if buf:
        adv, ret = gae([b['reward'] for b in buf], [b['value'] for b in buf], [b['done'] for b in buf], last_v,
                       pc.gamma, pc.lam)
        for b, a_, r_ in zip(buf, adv, ret):
            b['adv'] = float(a_); b['ret'] = float(r_)
    info = {'target_id': env.entry['target_id'], 'steps': len(buf), 'solved': int(solved), 'end': reason,
            'return': float(sum(b['reward'] for b in buf)), 'W_final': float(np.abs(res).max()),
            'bootstrap_value': last_v}
    return buf, info


def reevaluate(policy, tr, An):
    X = torch.tensor(tr['X'], device=P.DEV); cf = torch.tensor(tr['cf'], device=P.DEV)
    ci = torch.tensor(tr['cands'], device=P.DEV).long(); mk = torch.tensor(tr['mask'], device=P.DEV)
    dist, v = dist_value(policy, X, An, ci, torch.tensor(tr['res'], device=P.DEV), cf, mk)
    a = torch.tensor(tr['action'], device=P.DEV)
    return dist.log_prob(a), v, dist.entropy()


def ppo_update(policy, opt, batch, pc, gen, it):
    """E epochs × minibatches of the clipped surrogate on a fixed buffer. Returns per-minibatch log rows."""
    ans = [an_from_edges(tr['edges'], tr['n']) for tr in batch]
    old = torch.tensor([tr['old_logp'] for tr in batch], device=P.DEV)
    adv = torch.tensor([tr['adv'] for tr in batch], dtype=torch.float32, device=P.DEV)
    ret = torch.tensor([tr['ret'] for tr in batch], dtype=torch.float32, device=P.DEV)
    if len(batch) > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    with torch.no_grad():                                     # buffer re-evaluability check (before any step)
        lp0 = torch.stack([reevaluate(policy, tr, an)[0] for tr, an in zip(batch, ans)])
    dev0 = float((lp0 - old).abs().max())
    if dev0 > pc.reeval_tol:
        raise RuntimeError(f'buffer re-evaluation mismatch {dev0:.2e} > {pc.reeval_tol}: stored state is incomplete')
    rows = []
    for ep in range(pc.epochs):
        perm = gen.permutation(len(batch))
        for mbi, start in enumerate(range(0, len(batch), pc.minibatch)):
            idx = perm[start:start + pc.minibatch]
            out = [reevaluate(policy, batch[i], ans[i]) for i in idx]
            lp = torch.stack([o[0] for o in out]); v = torch.stack([o[1] for o in out]); ent = torch.stack([o[2] for o in out])
            ii = torch.tensor(idx, device=P.DEV)
            logr = lp - old[ii]; ratio = torch.exp(logr); A = adv[ii]
            pg = -torch.min(ratio * A, torch.clamp(ratio, 1 - pc.clip, 1 + pc.clip) * A).mean()
            vl = F.smooth_l1_loss(v, ret[ii]); en = ent.mean()
            loss = pg + pc.vf_coef * vl - pc.ent_coef * en
            opt.zero_grad(); loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(policy.parameters(),
                                                      pc.max_grad_norm if pc.max_grad_norm > 0 else float('inf')))
            opt.step()
            with torch.no_grad():
                rows.append({'iteration': it, 'epoch': ep, 'minibatch': mbi, 'n': len(idx),
                             'ratio_mean': float(ratio.mean()), 'ratio_min': float(ratio.min()),
                             'ratio_max': float(ratio.max()),
                             'clip_frac': float(((ratio - 1).abs() > pc.clip).float().mean()),
                             # share of |ratio-1| above fixed reference levels (comparable across grid points)
                             **{f'dev_gt_{c:g}': float(((ratio - 1).abs() > c).float().mean()) for c in DEV_LEVELS},
                             'approx_kl': float(((ratio - 1) - logr).mean()), 'policy_loss': float(pg),
                             'value_loss': float(vl), 'entropy': float(en), 'grad_norm': gn,
                             'reeval_max_dev': dev0})
    return rows


def train_ppo(entries, pc, seed):
    if pc.mask_mode not in MASK_MODES:
        raise ValueError(pc.mask_mode)
    cfg = model_cfg(pc)
    P.seed_everything(100 + seed)                             # run_unified.train: seed_everything(100+seed)
    envs = [P.BankEnv(e) for e in entries]                    # validates every entry
    for i, env in enumerate(envs):                            # train_band: env._start(seed0 + i), seed0 = 100+seed
        env._start(100 + seed + i)
    policy = d0.D0Policy(4 + cfg.k_pe, cfg).to(P.DEV)
    opt = torch.optim.Adam(policy.parameters(), lr=pc.lr)
    boot_gen = np.random.default_rng(np.random.SeedSequence([seed, 0xA5]))
    mb_gen = np.random.default_rng(np.random.SeedSequence([seed, 0xA5B]))
    ep = it = 0; logs = []; eps = []; steps = updates = 0
    with P.ORACLE.phase('train'):
        while ep < pc.total_episodes:
            batch = []
            for _ in range(min(pc.episodes_per_iter, pc.total_episodes - ep)):
                ti = ep % len(envs)
                buf, info = run_episode(policy, cfg, pc, envs[ti], 100 + seed + ti, boot_gen)
                eps.append({'episode': ep, 'iteration': it, **info}); batch += buf; ep += 1
            steps += len(batch)
            if batch:
                rows = ppo_update(policy, opt, batch, pc, mb_gen, it); logs += rows; updates += len(rows)
            it += 1
    policy.eval()
    return policy, cfg, pd.DataFrame(logs), pd.DataFrame(eps), {'env_steps': steps, 'grad_updates': updates,
                                                                 'iterations': it}


# ───────────────────────────── PPO diagnostics (review M3) ─────────────────────────────
LOG_COLUMNS = ('iteration', 'epoch', 'minibatch', 'n', 'ratio_mean', 'ratio_min', 'ratio_max', 'clip_frac',
               'approx_kl', 'policy_loss', 'value_loss', 'entropy', 'grad_norm', 'reeval_max_dev')


def ppo_summary(log):
    """One-row summary of a `_ppo_log.csv` table (all minibatches of one run)."""
    if not set(LOG_COLUMNS) <= set(log.columns) or log.empty:
        raise ValueError('PPO log is empty or lacks the diagnostic columns')
    later = log[~((log.epoch == 0) & (log.minibatch == 0))]   # after at least one gradient step of the iteration
    w = log.n / log.n.sum()
    return {'n_minibatches': int(len(log)), 'n_iterations': int(log.iteration.nunique()),
            'clip_frac_mean': float((log.clip_frac * w).sum()), 'clip_frac_max': float(log.clip_frac.max()),
            'frac_minibatches_clipped': float((log.clip_frac > 0).mean()),
            'ratio_min': float(log.ratio_min.min()), 'ratio_max': float(log.ratio_max.max()),
            'ratio_dev_mean_after_first_step': float((later.ratio_mean - 1).abs().mean()) if len(later) else np.nan,
            **{f'dev_gt_{c:g}_mean': float((log[f'dev_gt_{c:g}'] * w).sum()) for c in DEV_LEVELS
               if f'dev_gt_{c:g}' in log},
            'approx_kl_mean': float(log.approx_kl.mean()), 'approx_kl_max': float(log.approx_kl.max()),
            'value_loss_mean': float(log.value_loss.mean()), 'entropy_mean': float(log.entropy.mean()),
            'grad_norm_mean': float(log.grad_norm.mean()), 'reeval_max_dev': float(log.reeval_max_dev.max())}


def ppo_epoch_table(log):
    """Diagnostics by (epoch, minibatch index), averaged over the iterations of one run."""
    g = log.groupby(['epoch', 'minibatch'])
    return g.agg(n_iterations=('iteration', 'nunique'), clip_frac_mean=('clip_frac', 'mean'),
                 approx_kl_mean=('approx_kl', 'mean'), ratio_mean=('ratio_mean', 'mean'),
                 ratio_min=('ratio_min', 'min'), ratio_max=('ratio_max', 'max'),
                 value_loss_mean=('value_loss', 'mean'), policy_loss_mean=('policy_loss', 'mean')).reset_index()


# ───────────────────────────── CLI ─────────────────────────────
def load_selection(path):
    C.validate_bundle(path, 'mlj_s2_a5_select')
    return json.loads(Path(str(path)[:-len('_bundle.json')] + '_selection.json').read_text())


def cmd_train(a):
    C.guard_smoke(a.seed, max(a.train_targets, a.eval_targets), max(a.train_T, a.eval_T), a.smoke, a.out_prefix)
    inputs = []
    if a.role == 'final':
        if not a.selection:
            raise ValueError('final runs require --selection (validation-only choice)')
        sel = load_selection(a.selection); a.lr, a.clip = sel['lr'], sel['clip']; inputs.append(Path(a.selection))
        if a.seed in sel['tune_seeds']:
            raise ValueError('a final seed must not be a tuning seed (review N2)')
        # the reference arm's training population: the full B1 train bank of this seed (not filtered)
        train = P.load_bank(a.seed, 'train', a.train_targets, a.bank_dir, build_if_missing=False)
        trec = {'rule': 'none: full B1 train bank, identical to the Stage 1 ppo/reinforce arm', 'split': 'train',
                'seed': a.seed, 'eligible_ids': [int(e['target_id']) for e in train],
                'disconnected_g0_ids': [int(e['target_id']) for e in train if not SP.g0_connected(e)]}
        split, tsplit = 'eval', 'train'
    else:
        if a.selection:
            raise ValueError('tuning runs must not read a selection')
        if not a.smoke:
            if not a.seed_registry:
                raise ValueError('tuning runs require --seed-registry')
            _, side = SP.load_registry_bundle(a.seed_registry)
            if a.seed not in side['a5_tune_seeds']:
                raise ValueError(f'seed {a.seed} is not a registered A5 tuning seed')
            inputs.append(Path(a.seed_registry))
        train, trec = SP.load_eligible(a.seed, 'a5train', a.train_targets, a.bank_dir)
        split, tsplit = 'a5val', 'a5train'
    entries, erec = SP.load_eligible(a.seed, split, a.eval_targets, a.bank_dir)
    pc = PPOConfig(lr=a.lr, clip=a.clip, epochs=a.epochs, minibatch=a.minibatch, episodes_per_iter=a.episodes_per_iter,
                   total_episodes=a.episodes, ent_coef=a.ent_coef, train_T=a.train_T, lam=a.lam,
                   max_grad_norm=a.max_grad_norm, mask_mode=a.mask_mode)
    config = {**{k: v for k, v in vars(a).items() if k not in ('bank_dir', 'func')}, 'ppo': dataclasses.asdict(pc),
              'eval_split': split, 'train_split': tsplit, 'train_bank': P.bank_digests(train),
              'eval_bank': P.bank_digests(entries), 'eligibility': {'eval': erec, 'train': trec},
              'selection_id': P.file_sha256(a.selection) if a.selection else '',
              'seed_registry_id': P.file_sha256(a.seed_registry) if a.seed_registry else ''}
    if C.preflight(a.out_prefix, 'mlj_s2_a5_train', config):
        return
    tm = P.Timer()
    policy, cfg, plog, eps, counts = train_ppo(train, pc, a.seed)
    tcost = {**tm.read(), **counts}
    if plog.empty:
        raise RuntimeError('PPO produced no update (no transitions)')
    summ = ppo_summary(plog)
    train_meta = {'method': 'ppo_real', 'seed': a.seed, 'role': a.role, 'ppo': dataclasses.asdict(pc),
                  'train_split': tsplit, 'train_targets': len(train)}
    ckpt = Path(a.out_prefix + '_model.pt'); bank = P.bank_digests(train)
    blob = {'state_dict': {k: v.detach().cpu() for k, v in policy.state_dict().items()}, 'method': 'ppo_real',
            'cfg': dataclasses.asdict(cfg), 'train_meta': train_meta, 'train_bank': bank, 'train_cost': tcost,
            'ppo_summary': summ, 'CODE_VERSION': P.code_version(), 'ORACLE_ID': P.oracle_id(),
            'stage2_source': C.source_digest()}
    blob['train_fingerprint'] = C.fingerprint(train_meta=train_meta, model_cfg=blob['cfg'], train_bank=bank)
    P.atomic_torch_save(blob, ckpt)
    meta = CE.eval_meta(a.seed, 'ppo_real', a.eval_T, 0, '', split,
                        {'role': a.role, 'lr': a.lr, 'clip': a.clip, 'model_id': P.file_sha256(ckpt),
                         'train_fingerprint': blob['train_fingerprint']})
    meta['label'] = 'ppo_real'
    tm = P.Timer()
    tables = CE.evaluate(entries, 'learned', a.eval_T, None, 'W', a.seed, meta, policy=policy, pcfg=cfg)
    ev = tm.read()
    tables['timing'] = pd.DataFrame([C.timing_row(meta, 'eval', ev), {**C.timing_row(meta, 'train', tcost), **counts}])
    tables['ppo_log'] = plog.assign(seed=a.seed, lr=a.lr, clip=a.clip)
    tables['episodes'] = eps.assign(seed=a.seed)
    C.write_artifacts(a.out_prefix, 'mlj_s2_a5_train', config, tables, extra_files=inputs, checkpoints=[ckpt],
                      metadata={**meta, 'counts': counts, 'ppo_summary': summ,
                                'eligibility': {'eval': erec, 'train': trec}})


def band_mean(bundle):
    pre = str(bundle)[:-len('_bundle.json')]
    df = pd.read_csv(pre + '_bands.csv')
    if list(df.band) != list(P.BANDS):
        raise ValueError(f'{bundle}: band grid mismatch')
    return float(df.sat_rate.mean()), df


def cmd_select(a):
    C.check_prefix(a.out_prefix, a.smoke)
    rows = []
    for bp in a.tune_bundle:
        C.validate_bundle(bp, 'mlj_s2_a5_train')
        _, man = C.read_manifest(bp)
        cfgd = man['config']
        if cfgd['role'] != 'tune' or cfgd['eval_split'] != 'a5val':
            raise ValueError(f'{bp}: not a validation-split tuning run')
        m, _ = band_mean(bp)
        log = pd.read_csv(str(bp)[:-len('_bundle.json')] + '_ppo_log.csv')
        rows.append({'bundle': Path(bp).name, 'seed': cfgd['seed'], 'lr': cfgd['ppo']['lr'], 'clip': cfgd['ppo']['clip'],
                     'val_12band_mean': m, **ppo_summary(log)})
    df = pd.DataFrame(rows)
    seeds = sorted(set(df.seed)); grid = sorted({(r.lr, r['clip']) for _, r in df.iterrows()})
    want = {(lr, c) for lr in a.grid_lr for c in a.grid_clip}
    if set(grid) != want or len(df) != len(want) * len(seeds) or df.duplicated(['seed', 'lr', 'clip']).any():
        raise ValueError(f'incomplete or unexpected tuning grid: have {grid}, want {sorted(want)}, seeds {seeds}')
    if sorted(seeds) != sorted(a.tune_seeds):
        raise ValueError(f'tuning seeds {seeds} != declared {a.tune_seeds}')
    agg = df.groupby(['lr', 'clip'], as_index=False).agg(val_12band_mean_grid=('val_12band_mean', 'mean'),
                                                         clip_frac_mean_grid=('clip_frac_mean', 'mean'))
    agg['score'] = agg.val_12band_mean_grid.round(9)
    best = agg.sort_values(['score', 'lr', 'clip'], ascending=[False, True, True]).iloc[0]
    sel = {'lr': float(best['lr']), 'clip': float(best['clip']), 'criterion': 'mean over tuning seeds of the 12-band '
           'mean validation satisfaction (split a5val); ties -> lower lr, then lower clip', 'tune_seeds': seeds,
           'grid': [list(g) for g in grid],
           'clip_frac_mean_by_grid': {f'{r.lr:g}/{r["clip"]:g}': float(r.clip_frac_mean_grid) for _, r in agg.iterrows()}}
    side = Path(a.out_prefix + '_selection.json')
    config = {'tune_bundles': [Path(b).name for b in a.tune_bundle], 'grid_lr': a.grid_lr, 'grid_clip': a.grid_clip,
              'tune_seeds': a.tune_seeds}
    if C.preflight(a.out_prefix, 'mlj_s2_a5_select', config):
        return
    P.atomic_write_text(side, json.dumps(sel, indent=1))
    C.write_artifacts(a.out_prefix, 'mlj_s2_a5_select', config, {'grid': df.merge(agg, on=['lr', 'clip'])},
                      extra_files=[side, *a.tune_bundle], metadata=sel)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--role', choices=['tune', 'final'], required=True)
    t.add_argument('--seed', type=int, required=True); t.add_argument('--out-prefix', required=True)
    t.add_argument('--lr', type=float, default=3e-4); t.add_argument('--clip', type=float, default=0.2)
    t.add_argument('--selection'); t.add_argument('--seed-registry')
    t.add_argument('--epochs', type=int, default=4)
    t.add_argument('--minibatch', type=int, default=64); t.add_argument('--episodes-per-iter', type=int, default=8)
    t.add_argument('--episodes', type=int, default=300); t.add_argument('--ent-coef', type=float, default=0.0)
    t.add_argument('--lam', type=float, default=0.95); t.add_argument('--max-grad-norm', type=float, default=0.0)
    t.add_argument('--mask-mode', choices=MASK_MODES, default='none')
    t.add_argument('--train-T', type=int, default=60); t.add_argument('--eval-T', type=int, default=60)
    t.add_argument('--train-targets', type=int, default=12); t.add_argument('--eval-targets', type=int, default=20)
    t.add_argument('--bank-dir', default=str(P.BANK_DIR)); t.add_argument('--smoke', action='store_true')
    t.set_defaults(func=cmd_train)
    s = sub.add_parser('select')
    s.add_argument('--tune-bundle', action='append', required=True); s.add_argument('--out-prefix', required=True)
    s.add_argument('--grid-lr', type=float, nargs='+', default=list(GRID_LR))
    s.add_argument('--grid-clip', type=float, nargs='+', default=list(GRID_CLIP))
    s.add_argument('--tune-seeds', type=int, nargs='+', default=list(SP.A5_TUNE_SEEDS))
    s.add_argument('--smoke', action='store_true')
    s.set_defaults(func=cmd_select)
    return ap


def main(argv=None):
    C.init_dense(); P.setup_logging()
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == '__main__':
    main()
