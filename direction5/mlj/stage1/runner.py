"""B1, A1 matched/beam and frozen-model evaluation without modifying Stage 0.

Run from direction5: python -m mlj.stage1.runner --help
"""
from __future__ import annotations
import argparse
import dataclasses
import json
from pathlib import Path
import pandas as pd
from mlj import run_unified as R
from mlj.stage1 import common as C
P=C.P
EVAL_OVERRIDES=frozenset({'eval_T','K','profile','score','beam_b'})

def validate_overrides(overrides):
    bad=set(overrides or {})-EVAL_OVERRIDES
    if bad: raise ValueError(f'Not evaluation-only overrides: {sorted(bad)}')

def load_checkpoint(path, overrides=None):
    """Restore cfg from checkpoint; never synthesize training settings from eval T."""
    validate_overrides(overrides)
    b=P.torch_load(path)
    required={'cfg','method','train_meta','train_bank','train_fingerprint','state_dict','train_cost','CODE_VERSION','ORACLE_ID'}
    if not required<=set(b): raise ValueError(f'Missing checkpoint fields: {required-set(b)}')
    # S1-05: top-level semantic fields must agree with the fingerprinted train_meta (a relabelled top-level method or
    # seed cannot ride on another model's fingerprint).
    tm=b['train_meta']
    if not isinstance(tm,dict) or ('method' in tm and tm['method']!=b['method']):
        raise ValueError('Checkpoint method differs from its train_meta')
    if 'seed' in b and b['seed'] is not None and tm.get('seed')!=b['seed']:
        raise ValueError('Checkpoint seed differs from its train_meta')
    if b['CODE_VERSION']!=P.code_version() or b['ORACLE_ID']!=P.oracle_id():
        raise ValueError('Checkpoint code/oracle mismatch')
    parts=dict(train_meta=b['train_meta'],model_cfg=b['cfg'],train_bank=b['train_bank'])
    if 'stage1_source' in b:
        if b['stage1_source']!=C.source_digest(): raise ValueError('Checkpoint Stage 1 source mismatch')
        fp=C.fingerprint(**parts)
    else:
        fp=P.fingerprint(**parts,code=P.code_version(),oracle_id=P.oracle_id())
    if fp!=b['train_fingerprint']: raise ValueError('Checkpoint training fingerprint mismatch')
    if b['cfg']['T'] != b['train_meta'].get('train_T',b['train_meta'].get('T')):
        raise ValueError('Checkpoint training horizon inconsistent')
    cfg=R.d0.D0Config(**b['cfg']); model=R.new_model(b['method'],cfg)
    model.load_state_dict(b['state_dict']); model.eval()
    return model,cfg,b

def arm_label(method, K, score, blob=None):
    if blob and 'stop_band' in blob['train_meta'] and method in ('bc','dagger'):
        stop=blob['train_meta']['stop_band']
        return method+'-'+{1.0:'current',0.1:'tight',0.3:'aux03',None:'nonstop'}.get(stop,str(stop))
    return f'{method}-{score}-K{K}' if method in ('greedy','beam') else f'{method}-K{K}' if method in R.VALUE else method

def evaluate(entries, method, eval_T, K=6, score='W', checkpoint=None, profile=None, seed=0, beam_b=4):
    if eval_T<0 or K<1 or beam_b<1: raise ValueError('Invalid evaluation budget')
    P.set_oracle('dense')
    model=cfg=blob=None; loadcost=None
    if method in R.LEARNED+R.VALUE:
        if not checkpoint: raise ValueError('Learned evaluation requires checkpoint')
        tm=P.Timer(); model,cfg,blob=load_checkpoint(checkpoint,{'eval_T':eval_T,'K':K}); loadcost=tm.read()
        if blob['method']!=method: raise ValueError('Checkpoint method mismatch')
        if blob['train_meta'].get('seed',blob.get('seed'))!=seed: raise ValueError('Checkpoint seed mismatch')
    profile=profile or P.TolProfile()
    label=arm_label(method,K,score,blob)
    meta=dict(seed=seed,method=method,label=label,eval_T=eval_T,K=K,score=score,beam_b=beam_b,
              conn='reject',rng='seeded',eps_profile=profile.short_id,
              train_T=cfg.T if cfg else None,train_fingerprint=blob['train_fingerprint'] if blob else '',
              model_id=P.file_sha256(checkpoint) if checkpoint else '')
    kind='learned' if method in R.LEARNED else 'value' if method in R.VALUE else method
    kw={'policy':model,'d0cfg':cfg} if kind=='learned' else {'net':model,'value_cfg':cfg} if kind=='value' else {}
    traj=[]; summaries=[]; nodes=[]; tm=P.Timer()
    with P.ORACLE.phase('eval'):
        for e in entries:
            P.validate_entry(e)
            rows,s=P.rollout(e,P.RolloutCfg(kind,T=eval_T,K=K,conn='reject',rng='seeded',seed=seed,
                                            score=score,beam_b=beam_b,profile=profile),**kw)
            nodes += [{**meta,'target_id':e['target_id'],**n} for n in s.pop('beam_nodes',[]) or []]
            traj += [{**meta,**r} for r in rows]; summaries.append({**meta,**s})
    cost=tm.read()
    timing=[{**meta,**R._trow('warm_build',None,R.warm_build_cost(entries),shared=True)},
            {**meta,**R._trow('eval',cost,cost)}]
    if blob and 'train_bank_build_cost' in blob:
        timing.append({**meta,**R._trow('warm_train',None,blob['train_bank_build_cost'])})
    if blob:
        timing += [{**meta,**R._trow('train_original',None,blob['train_cost'])},
                   {**meta,**R._trow('checkpoint_load',loadcost,None)}]
    tables={'bands':pd.DataFrame(P.band_rows_from_summaries(summaries,meta)),
            'targets':pd.DataFrame(summaries),'traj':pd.DataFrame(traj),'timing':pd.DataFrame(timing)}
    if method=='beam': tables['beamnodes']=pd.DataFrame(nodes)
    return tables,meta

def train_checkpoint(a, entries, path):
    """Reuse the exact B1 legacy trainer with a separate immutable train horizon."""
    cfg=R.model_cfg(a.method,a.train_T)
    legacy=R.build_parser().parse_args([])
    for k,v in vars(a).items():
        if hasattr(legacy,k): setattr(legacy,k,v)
    legacy.T=a.train_T; legacy.oracle='dense'; legacy.train_g0='bank'; legacy.trainer_seeding='fixed'
    meta=R.train_meta(legacy); meta['train_T']=a.train_T
    fp=C.fingerprint(train_meta=meta,model_cfg=dataclasses.asdict(cfg),train_bank=P.bank_digests(entries))
    if Path(path).exists():
        _,_,blob=load_checkpoint(path)
        if blob['train_fingerprint']!=fp: raise ValueError('Existing checkpoint training configuration differs')
        return
    tm=P.Timer(); model,extra=R.train(a.method,cfg,a.seed,entries,legacy); cost=tm.read()
    P.atomic_torch_save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
        'method':a.method,'cfg':dataclasses.asdict(cfg),'train_meta':meta,'train_fingerprint':fp,
        'train_bank':P.bank_digests(entries),'train_cost':cost,'train_bank_build_cost':R.warm_build_cost(entries),'extra':extra,'seed':a.seed,
        'CODE_VERSION':P.code_version(),'ORACLE_ID':P.oracle_id(),'stage1_source':C.source_digest()},path)

def cost_curves(targets,budgets):
    """First observed success over ALL beam nodes, against explicit oracle budgets."""
    out=[]
    for budget in budgets:
        if budget<1: raise ValueError('Positive call budgets required')
        for band in P.BANDS:
            hit=targets[f'hit_oracle_{band}']
            out.append({'oracle_budget':budget,'band':band,'n_targets':len(targets),
                        'sat_rate':100*float(((hit>=0)&(hit<=budget)).mean())})
    return pd.DataFrame(out)

def build_parser():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=0); ap.add_argument('--method',choices=R.METHODS,default='greedy')
    ap.add_argument('--tag',default='r_mlj_s1_b1'); ap.add_argument('--out-prefix',required=True)
    ap.add_argument('--kind',choices=sorted(C.EVAL_KINDS),default='mlj_s1_b1')
    ap.add_argument('--checkpoint'); ap.add_argument('--bank-dir'); ap.add_argument('--no-build',action='store_true')
    ap.add_argument('--train-T',type=int,default=60); ap.add_argument('--eval-T',type=int,default=60)
    ap.add_argument('--episodes',type=int,default=300); ap.add_argument('--train-targets',type=int,default=12)
    ap.add_argument('--eval-targets',type=int,default=20); ap.add_argument('--K',type=int,default=6)
    ap.add_argument('--score',choices=['wl1','W','l1'],default='W'); ap.add_argument('--beam-b',type=int,default=4)
    for name,default in [('expert-k',8),('value-depth',3),('value-b',4),('value-kexpand',6),
                         ('value-rollouts',2),('value-rollout-len',10),('value-collect-k',6)]:
        ap.add_argument('--'+name,type=int,default=default)
    ap.add_argument('--eps',default=''); ap.add_argument('--eps-name',default='')
    ap.add_argument('--call-budgets',default='60,120,240,480,960,1920')
    ap.add_argument('--smoke',action='store_true')
    return ap

def main():
    a=build_parser().parse_args(); P.set_oracle('dense'); P.setup_logging()
    C.guard_smoke(a.seed,max(a.eval_targets,a.train_targets if not a.checkpoint and a.method in R.LEARNED+R.VALUE else 0),
                  max(a.eval_T,a.train_T if not a.checkpoint and a.method in R.LEARNED+R.VALUE else 0),a.smoke,a.tag)
    if not a.tag.startswith('r_mlj_s1_'): raise ValueError('Stage 1 tag required')
    if a.kind=='mlj_s1_profile_trained':
        raise ValueError('Legacy trainers are not profile-conditioned; use a separately implemented profile trainer')
    if a.eps and a.kind!='mlj_s1_profile_frozen': raise ValueError('Custom eps requires profile_frozen kind')
    if a.kind=='mlj_s1_value_retrained' and (a.method not in R.VALUE or a.checkpoint):
        raise ValueError('Value retraining requires fresh value training, not an external frozen checkpoint')
    entries=P.load_bank(a.seed,'eval',a.eval_targets,a.bank_dir,build_if_missing=not a.no_build)
    train=None
    if a.method in R.LEARNED+R.VALUE and not a.checkpoint:
        train=P.load_bank(a.seed,'train',a.train_targets,a.bank_dir,build_if_missing=not a.no_build)
    config={**vars(a),'eval_bank':P.bank_digests(entries),'train_bank':P.bank_digests(train) if train else [],
            'checkpoint_id':P.file_sha256(a.checkpoint) if a.checkpoint else ''}
    if C.preflight(a.out_prefix,a.kind,config): return
    checkpoint=a.checkpoint
    if a.method in R.LEARNED+R.VALUE and not checkpoint:
        checkpoint=a.out_prefix+'_model.pt'; train_checkpoint(a,train,checkpoint)
    tables,meta=evaluate(entries,a.method,a.eval_T,a.K,a.score,checkpoint,
                         P.TolProfile.parse(a.eps_name,a.eps),a.seed,a.beam_b)
    if a.method in ('greedy','beam'):
        tables['cost_curve']=cost_curves(tables['targets'],[int(x) for x in a.call_budgets.split(',')]).assign(**meta)
    metadata=dict(meta)
    if checkpoint:                      # N03: propagate A2 eligibility / distribution provenance to the eval manifest
        ck=P.torch_load(checkpoint)
        if 'training_distribution' in ck:
            metadata.update(training_distribution=ck['training_distribution'],a2_eligibility=ck.get('a2_eligibility'),
                            a2_training_bundle=str(checkpoint)[:-len('_model.pt')]+'_bundle.json'
                            if str(checkpoint).endswith('_model.pt') else '')
    C.write_artifacts(a.out_prefix,a.kind,config,tables,
                      checkpoints=[checkpoint] if checkpoint else [],metadata=metadata)

if __name__=='__main__': main()
