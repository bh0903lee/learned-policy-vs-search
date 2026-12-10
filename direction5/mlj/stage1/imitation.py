"""A2 budget-capped BC and online DAgger, using the evaluation candidate law."""
from __future__ import annotations
import argparse
import dataclasses
import json
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
import torch
import torch.nn.functional as F
from mlj import protocol as P
from mlj import run_unified as R


@dataclasses.dataclass
class TrainConfig:
    method: str = 'bc'
    train_T: int = 60
    quota: int = 10000  # Exact teacher oracle calls per target; episodes are recorded, not fixed.
    teacher_budget: int = 120000
    updates: int = 300
    batch_size: int = 32
    expert_k: int = 8
    stop_band: float | None = 1.0
    seed: int = 0
    score: str = 'wl1'
    deep_depth: int = 30
    # S1-01: pre-registered A2 eligibility (identical for all arms); the CLI sets 1.0 (a2bank.ELIGIBILITY_W0_GT).
    eligibility_w0_gt: float | None = None


class BudgetUnderfillError(ValueError):
    def __init__(self, calls, quota, episodes):
        self.diagnostics = {'per_target_calls': calls, 'quota': quota, 'episodes': episodes}
        super().__init__(f'Unfilled teacher budget: {calls}, quota={quota}; no complete model emitted')


def policy_scores(model, cfg, G, res, cands, pe=None):
    n = len(G)
    X = torch.tensor(R.d0.node_features(G, n, cfg, pe_cache=pe), device=P.DEV)
    An = R.d0.norm_adj_dev(G, n)
    Araw = R.d0.dense_raw_adj(G, n) if cfg.encoder in ('gin', 'gat') else An
    h = model.encode(An, Araw, X)
    cf = R.d0.lookahead_feats(G, cands) if cfg.lookahead else None
    return model.score(h, torch.tensor(cands, device=P.DEV).long(),
                       torch.tensor(res, dtype=torch.float32, device=P.DEV), cf, None)


def valid_candidates(G, cands):
    out = []
    for sw in cands:
        H = G.copy(); P.base.apply_swap(H, sw)
        if P._valid_after(H, nx.is_connected(G), nx.number_connected_components(G)):
            out.append(sw)
    return out


def train_imitation(entries, config):
    c = config
    if c.method not in ('bc', 'dagger') or min(c.train_T, c.quota, c.teacher_budget, c.updates, c.batch_size, c.expert_k) < 1:
        raise ValueError('Invalid training controls')
    if c.stop_band is not None and (not np.isfinite(c.stop_band) or c.stop_band <= 0):
        raise ValueError('stop_band must be positive or none')
    if not entries or len({e['target_id'] for e in entries}) != len(entries):
        raise ValueError('A fixed nonempty unique target set is required')
    for e in entries: P.validate_entry(e)
    if c.eligibility_w0_gt is not None:
        bad=[e['target_id'] for e in entries if not max(abs(float(x)) for x in e['res0_at_build'])>c.eligibility_w0_gt]
        if bad:
            raise ValueError(f'A2 eligibility W(G0) > {c.eligibility_w0_gt} violated by targets {bad} (same rule for every arm)')
    P.seed_everything(c.seed)
    cfg = R.model_cfg(c.method, c.train_T)
    model = R.new_model(c.method, cfg)
    initial = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(c.seed)
    data, episodes, losses = [], [], []
    calls = transitions = completed_updates = 0
    per_target_calls = {e['target_id']: 0 for e in entries}
    # Equal per-target caps prevent target order from consuming another target's budget.
    if c.teacher_budget != c.quota * len(entries):
        raise ValueError('teacher_budget must equal quota * fixed target count')
    cap = c.quota

    def update():
        nonlocal completed_updates
        if not data: raise ValueError('No labels collected; cannot claim matched optimizer exposure')
        batch = rng.integers(0, len(data), size=c.batch_size)
        terms = []
        model.train()
        for ix in batch:
            d = data[int(ix)]
            sc = policy_scores(model, cfg, P.graph_from_record(d['graph']), d['residual'], d['candidates'], np.asarray(d['pe'], np.float32))
            terms.append(F.cross_entropy(sc[None], torch.tensor([d['label']], device=P.DEV)))
        loss = torch.stack(terms).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        completed_updates += 1; losses.append(float(loss.detach().cpu()))

    for episode in range(c.quota):
        for e in entries:
            if per_target_calls[e['target_id']] == cap: continue
            tid = e['target_id']; G = P.graph_from_record(e['graph'])
            env = P.BankEnv(e)
            with P.ORACLE.phase('student_state'):
                res = env.residuals(G)
            law = P.CandidateLaw('seeded', c.seed, tid, cfg.cand_cfg())
            depth = 0; tight = P.score_res('W', res) <= .1
            reason = 'horizon'; start_labels = len(data)
            for depth0 in range(c.train_T):
                if c.stop_band is not None and P.score_res('W', res) <= c.stop_band:
                    reason = 'stop_band'; break
                remaining = cap - per_target_calls[tid]
                if remaining <= 0:
                    reason = 'teacher_budget'; break
                step = episode * c.train_T + depth0
                pool, pe, _ = law.pool(G, len(G), step)
                # Keep original pool order for the student; expert walks the evaluation permutation.
                mask = {tuple(sw) for sw in valid_candidates(G, pool)}
                candidates = [sw for sw in pool if tuple(sw) in mask]
                if not candidates: reason = 'no_valid_candidate'; break
                ordered = [pool[i] for i in law.order(len(pool), step) if tuple(pool[i]) in mask]
                selected = ordered[:min(c.expert_k, remaining)]
                beta = max(0., 1. - 2. * calls / c.teacher_budget) if c.method == 'dagger' else 1.
                scored = []
                for sw in selected:
                    H = G.copy(); P.base.apply_swap(H, sw)
                    with P.ORACLE.phase('teacher'):
                        rr = env.residuals(H)  # Strict errors abort; never replace labels with zero.
                    calls += 1; per_target_calls[tid] += 1
                    scored.append((P.score_res(c.score, rr), sw, rr))
                _, best, teacher_res = min(scored, key=lambda x:x[0])
                label = candidates.index(best)
                data.append(dict(target_id=tid, episode=episode, depth=depth0, beta=beta,
                                 teacher_calls=calls, graph=P.graph_to_record(G), residual=res.tolist(),
                                 candidates=[list(s) for s in candidates], pe=pe.tolist(), label=label,
                                 teacher_W=P.score_res('W', teacher_res), deep=depth0 >= c.deep_depth))
                with torch.no_grad():
                    model.eval(); act = label if rng.random() < beta else int(policy_scores(model,cfg,G,res,candidates,pe).argmax())
                P.base.apply_swap(G, candidates[act]); transitions += 1; depth = depth0 + 1
                with P.ORACLE.phase('student_state'): res = env.residuals(G)
                tight = tight or P.score_res('W', teacher_res) <= .1
            episodes.append(dict(target_id=tid, episode=episode, stop_depth=depth, reason=reason,
                                 labels=len(data)-start_labels, teacher_tight_hit=int(tight)))
        # DAgger updates between collection rounds. Total optimizer count is fixed.
        desired = calls * c.updates // c.teacher_budget if c.method == 'dagger' else 0
        while completed_updates < desired: update()
        if calls == c.teacher_budget: break
    if calls != c.teacher_budget:
        raise BudgetUnderfillError(per_target_calls, cap, episodes)
    while completed_updates < c.updates: update()
    model.eval()
    stats = dict(teacher_calls=calls, teacher_budget=c.teacher_budget, unused_teacher_budget=c.teacher_budget-calls,
                 per_target_calls=per_target_calls, quota=c.quota, quota_unit='teacher_oracle_calls_per_target',
                 transitions=transitions, labels=len(data), updates=completed_updates,
                 batch_size=c.batch_size, optimizer_exposure=completed_updates*c.batch_size,
                 teacher_candidate_tight_hit_rate=float(np.mean([r['teacher_tight_hit'] for r in episodes])),
                 deep_label_fraction=float(np.mean([r['deep'] for r in data])),
                 episodes=episodes, losses=losses)
    return model, data, stats, initial


A2_DISTRIBUTION_NOTE = ('A2 trains on split a2train with the pre-registered eligibility W(G0) > 1.0 (identical for all '
                        'arms); its training distribution therefore differs from the B1 train split (no filter).')


def run(entries, config, prefix, eligibility=None):
    from mlj.stage1.common import source_digest, fingerprint, write_artifacts, preflight
    meta = {**dataclasses.asdict(config), 'T':config.train_T, 'conn':'reject', 'rng':'seeded'}
    prefix = Path(prefix); prefix.parent.mkdir(parents=True, exist_ok=True)
    request={**meta,'train_bank':P.bank_digests(entries),'eligibility':eligibility}
    done=preflight(prefix,'mlj_s1_a2_train',request)
    if done: return done
    ckpath = Path(str(prefix)+'_model.pt'); datapath = Path(str(prefix)+'_data.pkl.gz')
    reusable=ckpath.exists() and datapath.exists()
    if reusable:
        from mlj.stage1.runner import load_checkpoint
        _,_,ck=load_checkpoint(ckpath)
        if ck['train_bank']!=P.bank_digests(entries) or ck['train_meta'].get('data_id')!=P.file_sha256(datapath):
            raise ValueError('Partial checkpoint input mismatch')
        stats=ck['collection_stats']; cost=ck['train_cost']; tfp=ck['train_fingerprint']
    else:
        tm = P.Timer()
        try:
            model, data, stats, _ = train_imitation(entries, config)
        except BudgetUnderfillError as exc:
            P.atomic_write_text(str(prefix)+'_failure.json', json.dumps({'config':meta, 'failure':str(exc),
                                'diagnostics':exc.diagnostics, 'attempt_id':P.ATTEMPT_ID},indent=2))
            raise
        cost = tm.read()
        P.atomic_pickle_gz(data, datapath)
        cfg = R.model_cfg(config.method, config.train_T)
        meta['data_id'] = P.file_sha256(datapath)
        tfp = fingerprint(train_meta=meta, model_cfg=dataclasses.asdict(cfg), train_bank=P.bank_digests(entries))
        ck = dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}, method=config.method,
                  cfg=dataclasses.asdict(cfg), train_meta=meta, train_fingerprint=tfp,
                  train_cost=cost, train_bank_build_cost=R.warm_build_cost(entries),
                  train_bank=P.bank_digests(entries), seed=config.seed, collection_stats=stats,
                  CODE_VERSION=P.code_version(), ORACLE_ID=P.oracle_id(), stage1_source=source_digest(),
                  a2_eligibility=eligibility, training_distribution=A2_DISTRIBUTION_NOTE,
                  extra={k:v for k,v in stats.items() if k not in ('episodes','losses')})
        P.atomic_torch_save(ck, ckpath)
    tables = {'episodes':pd.DataFrame(stats['episodes']), 'updates':pd.DataFrame({'update':range(1,len(stats['losses'])+1),'loss':stats['losses']}),
              'timing':pd.DataFrame([dict(phase='train_original', **cost, teacher_calls=stats['teacher_calls']),
                                      dict(phase='warm_train', **ck['train_bank_build_cost'])])}
    return write_artifacts(prefix, 'mlj_s1_a2_train', request, tables,
                           extra_files=[datapath], checkpoints=[ckpath],
                           metadata={'train_fingerprint':tfp,'train_bank':P.bank_digests(entries),'diagnostics':ck['extra'],
                                     'eligibility':eligibility,'training_distribution':A2_DISTRIBUTION_NOTE})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method', choices=['bc','dagger'], default='bc')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--train-targets', type=int, default=12)
    ap.add_argument('--bank-dir', required=True); ap.add_argument('--out-prefix', required=True)
    for name, default in [('train-T',60),('quota',10000),('teacher-budget',120000),('updates',300),('batch-size',32),('expert-k',8),('deep-depth',30)]:
        ap.add_argument('--'+name,type=int,default=default)
    ap.add_argument('--stop-band', default='1.0', choices=['1.0','0.1','0.3','none'])
    ap.add_argument('--score',choices=['wl1','W','l1'],default='wl1'); ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args(); P.set_oracle('dense')
    if a.smoke and not (9000<=a.seed<=9999 and a.train_targets<=3 and a.train_T<=10 and 'r_mlj_s1_smoke' in a.out_prefix):
        ap.error('smoke requires development seed, <=3 targets, train-T<=10 and smoke prefix')
    from mlj.stage1 import a2bank
    entries,eligibility=a2bank.load(a.seed,a.train_targets,a.bank_dir)        # S1-01: eligible a2train targets only
    c=TrainConfig(**{f.name:getattr(a,f.name) for f in dataclasses.fields(TrainConfig) if f.name not in ('stop_band','eligibility_w0_gt')},
                  stop_band=None if a.stop_band=='none' else float(a.stop_band), eligibility_w0_gt=a2bank.ELIGIBILITY_W0_GT)
    run(entries,c,a.out_prefix,eligibility)

if __name__=='__main__': main()
