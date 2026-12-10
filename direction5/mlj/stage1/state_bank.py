"""A1 fixed mixed-source state/candidate bank and shared-candidate scorer diagnostics."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from mlj import label_contrast as LC
from mlj.stage1 import common as C, runner
P=C.P

def load_heads(bundle_path, seed=None):
    """Only actual trained C2 checkpoints from a complete C2 bundle are accepted."""
    b=C.validate_bundle(bundle_path,'mlj_c2'); out={}
    manifest=json.loads((Path(bundle_path).parent/b['manifest']).read_text())
    if seed is not None and manifest.get('seed')!=seed: raise ValueError('C2 bundle seed mismatch')
    for name in b['files']:
        if not name.endswith('.pt'): continue
        ck=P.torch_load(Path(bundle_path).parent/name); head=ck['head']
        if ck['CODE_VERSION']!=P.code_version() or ck['ORACLE_ID']!=P.oracle_id(): raise ValueError('C2 provenance mismatch')
        cfg=runner.R.d0.D0Config(**ck['cfg']); arch=LC.TRAINED[head][0]
        net=runner.R.new_model('value_fiedler',cfg) if arch=='graph' else LC.ResOnlyNet().to(P.DEV)
        net.load_state_dict(ck['state_dict']); net.eval()
        out['c2_'+head]=LC.make_score_fn(head,net,cfg)
    expected={'c2_'+h for h in LC.TRAINED}
    if set(out)!=expected: raise ValueError(f'Missing C2 trained heads: {expected-set(out)}')
    out['c2_rel_const']=LC.make_score_fn('rel_const',None,None)
    return out

def collect(entries,value_checkpoint,seed=0,steps=10,K=6,rank_cands=8):
    """Store states at depths 0..steps-1, equally from each predeclared source.

    A terminal/no-candidate state remains in the bank. Candidate-empty states are
    reported explicitly and excluded only from conditional ranking statistics.
    """
    if not 1<=steps<=10 or rank_cands<1: raise ValueError('State bank uses first 1..10 steps and positive candidate count')
    net,cfg,blob=runner.load_checkpoint(value_checkpoint)
    if blob['method'] not in runner.R.VALUE: raise ValueError('Value source checkpoint required')
    if blob['train_meta'].get('seed',blob.get('seed'))!=seed: raise ValueError('Source checkpoint seed mismatch')
    states=[]; candidates=[]; source_rows=[]
    for e in entries:
        P.validate_entry(e)
        for source in ('random','greedy','value'):
            rc=P.RolloutCfg(source,T=steps,K=K,conn='reject',rng='seeded',seed=seed,score='W')
            kw={'net':net,'value_cfg':cfg} if source=='value' else {}
            rows,_=P.rollout(e,rc,**kw)
            G=P.graph_from_record(e['graph']); env=P.BankEnv(e)
            for row in rows[:steps]:
                if row['step'] and not row['noop']:
                    P.base.apply_swap(G,tuple(row[k] for k in ('a','b','c','d')))
                if P.edge_sha1(G)!=row['g_sha1']: raise ValueError('Trajectory replay graph mismatch')
                si=len(states); depth=row['step']; n=G.number_of_nodes()
                law=P.CandidateLaw('seeded',seed,e['target_id'],cfg.cand_cfg())
                pool,_,_=law.pool(G,n,20000+depth,stream='aux')
                was=nx.is_connected(G); ncc=nx.number_connected_components(G)
                selected=[]
                for ci in law.order(len(pool),20000+depth,stream='aux'):
                    if len(selected)>=rank_cands: break
                    sw=pool[ci]; child=G.copy(); P.base.apply_swap(child,sw)
                    if not P._valid_after(child,was,ncc): continue
                    # Collection errors abort. No candidate can quietly become an artificial zero.
                    res=env.residuals(child)
                    item={'state':si,'cand':len(selected),'swap':list(sw),'residual':list(map(float,res)),
                          'candidate_hash':P.edge_sha1(child)}
                    selected.append(item)
                    candidates.append({'seed':seed,'target_id':e['target_id'],'source':source,'depth':depth,
                        **{k:v for k,v in item.items() if k not in ('swap','residual')},
                        **dict(zip(('a','b','c','d'),sw)),**{f'r_{k}':float(res[i]) for i,k in enumerate(P.KEYS)}})
                states.append({'state':si,'seed':seed,'target_id':e['target_id'],'source':source,'depth':depth,
                               'graph':P.graph_to_record(G),'graph_hash':P.edge_sha1(G),'target':e['target'],
                               'entry_digest':e['entry_digest'],'candidates':selected})
                source_rows.append({'state':si,'seed':seed,'target_id':e['target_id'],'source':source,
                                    'depth':depth,'graph_hash':P.edge_sha1(G),'n_candidates':len(selected)})
    return states,pd.DataFrame(candidates),pd.DataFrame(source_rows)

def score_bank(states,value_checkpoint,heads):
    net,cfg,_=runner.load_checkpoint(value_checkpoint)
    fns={name:(lambda G,n,r,rp,name=name:P.score_res(name,rp)) for name in ('wl1','W','l1')}
    def value(G,n,r,rp):
        with torch.no_grad(): return float(runner.R.VAL.value_of(net,G,n,r,cfg))
    fns['value']=value; fns.update(heads)
    scored=[]; stats=[]
    for state in states:
        scores={k:[] for k in fns}; truths=[]
        for cand in state['candidates']:
            G=P.graph_from_record(state['graph']); P.base.apply_swap(G,cand['swap'])
            if P.edge_sha1(G)!=cand['candidate_hash']: raise ValueError('Candidate hash mismatch')
            r=np.asarray(cand['residual'],np.float32); W=float(np.abs(r).max()); truths.append(W)
            for name,fn in fns.items():
                v=float(fn(G,G.number_of_nodes(),r,r))
                if not np.isfinite(v): raise ValueError('Nonfinite scorer output')
                scores[name].append(v)
                scored.append({'state':state['state'],'source':state['source'],'target_id':state['target_id'],
                               'cand':cand['cand'],'scorer':name,'score':v,'W':W})
        truth=np.asarray(truths); rank=rankdata(truth)
        for name,v in scores.items():
            selected=int(np.argmin(v)) if v else -1
            vr=rankdata(v)
            corr=float(np.corrcoef(rank,vr)[0,1]) if len(v)>1 and np.std(rank)>0 and np.std(vr)>0 else np.nan
            stats.append({'state':state['state'],'source':state['source'],'target_id':state['target_id'],
                          'scorer':name,'n_candidates':len(v),'chosen':selected,
                          'regret_W':float(truth[selected]-truth.min()) if v else np.nan,
                          'rank_spearman':corr,'empty':int(not v)})
    return pd.DataFrame(scored),pd.DataFrame(stats)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=0); ap.add_argument('--eval-targets',type=int,default=20)
    ap.add_argument('--steps',type=int,default=10); ap.add_argument('--K',type=int,default=6)
    ap.add_argument('--rank-cands',type=int,default=8); ap.add_argument('--value-checkpoint',required=True)
    ap.add_argument('--c2-bundle',required=True); ap.add_argument('--bank-dir'); ap.add_argument('--out-prefix',required=True)
    ap.add_argument('--tag',default='r_mlj_s1_a1bank'); ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args(); P.set_oracle('dense'); P.setup_logging()
    C.guard_smoke(a.seed,a.eval_targets,a.steps,a.smoke,a.tag)
    entries=P.load_bank(a.seed,'eval',a.eval_targets,a.bank_dir)
    config={**vars(a),'eval_bank':P.bank_digests(entries),
            'value_model_id':P.file_sha256(a.value_checkpoint),'c2_bundle_id':P.file_sha256(a.c2_bundle)}
    if C.preflight(a.out_prefix,'mlj_s1_state_bank',config): return
    heads=load_heads(a.c2_bundle,a.seed); tm=P.Timer()
    with P.ORACLE.phase('state_collect'):
        states,cands,sources=collect(entries,a.value_checkpoint,a.seed,a.steps,a.K,a.rank_cands)
    collection=tm.read(); scores,stats=score_bank(states,a.value_checkpoint,heads)
    data=Path(a.out_prefix+'_states.json'); P.atomic_write_text(data,json.dumps(states))
    C.write_artifacts(a.out_prefix,'mlj_s1_state_bank',config,
        {'candidates':cands,'sources':sources,'scores':scores,'regret':stats,'timing':pd.DataFrame([collection])},
        extra_files=[data,a.c2_bundle],checkpoints=[a.value_checkpoint],
        metadata={'sources':['random','greedy','value'],'depths':list(range(a.steps))})

if __name__=='__main__': main()
