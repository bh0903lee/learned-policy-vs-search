"""A3 reachable control population: stored G0, connected swap proof, separate target split."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
from mlj import protocol as P
from mlj.stage1.witness import proposal, replay


def make_population(entries, lengths=(20,40,60), seed=0):
    if not entries or not lengths or any(int(L)!=L or L<1 for L in lengths) or len(set(lengths))!=len(lengths):
        raise ValueError('Nonempty parents and distinct positive path lengths required')
    records=[]
    for e in entries:
        P.validate_entry(e)
        if not nx.is_connected(P.graph_from_record(e['graph'])):
            raise ValueError('Constructive connected control requires a connected parent G0')
        for L in lengths:
            G=P.graph_from_record(e['graph']); path=[]
            rng=np.random.default_rng(P._ss_int(seed,e['target_id'],int(L),920))
            attempts=0
            while len(path)<L and attempts<1000*L:
                attempts+=1; item=proposal(G,rng)
                if item is None: continue
                sw,G=item; path.append(list(sw))
            if len(path)!=L: raise ValueError('Could not construct the specified path length')
            with P.ORACLE.phase('constructive_target'):
                P.ORACLE.hit(); target=P.compute5(G)
            # A derived entry is an explicit separate population, never written into the Stage 0 bank.
            derived=copy.deepcopy(e)
            derived['split']='constructive_reachable_control'
            derived['rng_design']='stored_parent_plus_symmetric_connected_path_v1'
            derived['target_seed_derived']=None
            derived['target']={k:float(target[k]) for k in P.KEYS}
            derived['target_vec']=[float(target[k]) for k in P.KEYS]
            derived['res0_at_build']=[float(np.float32((e['m0_at_build'][k]-target[k])/P.base.TOL[k])) for k in P.KEYS]
            derived['entry_digest']=P.entry_digest(derived)
            P.validate_entry(derived)
            records.append(dict(parent=e,entry=derived,L=int(L),path=path,gstar=P.graph_to_record(G),
                                target=derived['target'],proposal_attempts=attempts))
    result=dict(schema='mlj_s1_constructive_v1',split='constructive_reachable_control',seed=seed,
                scope='Separate reachable target distribution; not the original WS target population',records=records)
    result['population_id']=P.sha256_json(result)
    return result


def validate_population(population):
    if population.get('schema')!='mlj_s1_constructive_v1' or population.get('split')!='constructive_reachable_control':
        raise ValueError('Wrong population schema/split')
    body={k:v for k,v in population.items() if k!='population_id'}
    if P.sha256_json(body)!=population.get('population_id'): raise ValueError('Population digest mismatch')
    seen=set()
    for r in population['records']:
        e,d=r['parent'],r['entry']; P.validate_entry(e); P.validate_entry(d)
        key=(e['target_id'],r['L'])
        if key in seen: raise ValueError('Duplicate constructive target')
        seen.add(key)
        if e['seed']!=population['seed'] or d['graph']!=e['graph'] or d['g0_sha1']!=e['g0_sha1'] or len(r['path'])!=r['L']:
            raise ValueError('Constructive parent/path mismatch')
        if not nx.is_connected(P.graph_from_record(e['graph'])): raise ValueError('Disconnected parent')
        G=replay(e,r['path'])
        if P.edge_sha1(G)!=P.edge_sha1(P.graph_from_record(r['gstar'])): raise ValueError('Endpoint proof mismatch')
        with P.ORACLE.phase('constructive_rescore'): P.ORACLE.hit(); target=P.compute5(G)
        if any(abs(target[k]-r['target'][k])>1e-9 or d['target'][k]!=r['target'][k] for k in P.KEYS):
            raise ValueError('Constructive target rescore mismatch')
    return True


def evaluate_population(population, prefix, eval_T=60, K=6, value_checkpoint=None, bc_checkpoint=None,
                        methods=('random','greedy','value_fiedler','bc')):
    from mlj.stage1 import runner
    from mlj.stage1.common import write_artifacts, preflight
    validate_population(population)
    prefix=Path(prefix); prefix.parent.mkdir(parents=True,exist_ok=True)
    config={'seed':population['seed'],'population_id':population['population_id']}
    population_done=preflight(str(prefix)+'_population','mlj_s1_constructive_population',config)
    if any(m not in ('random','greedy','value_fiedler','bc') for m in methods): raise ValueError('Unsupported control arm')
    if 'value_fiedler' in methods and not value_checkpoint or 'bc' in methods and not bc_checkpoint:
        raise ValueError('Requested learned arms require preserved checkpoints')
    population_path=Path(str(prefix)+'_population.json')
    if not population_done: P.atomic_write_text(population_path,json.dumps(population,indent=2))
    registry=pd.DataFrame([dict(seed=population['seed'],target_id=r['entry']['target_id'],L=r['L'],
                                parent_digest=r['parent']['entry_digest'],derived_digest=r['entry']['entry_digest']) for r in population['records']])
    write_artifacts(str(prefix)+'_population','mlj_s1_constructive_population',config,
                    {'registry':registry},extra_files=[population_path],metadata={'population_id':population['population_id']})
    bundles=[]
    for L in sorted({r['L'] for r in population['records']}):
        entries=[r['entry'] for r in population['records'] if r['L']==L]
        for method in methods:
            ck=value_checkpoint if method=='value_fiedler' else bc_checkpoint if method=='bc' else None
            arm_prefix=f'{prefix}_L{L}_{method}'
            arm_config={**config,'method':method,'eval_T':eval_T,'K':K,'L':L,
                        'model_id':P.file_sha256(ck) if ck else ''}
            done=preflight(arm_prefix,'mlj_s1_constructive_eval',arm_config)
            if done:
                bundles.append(done); continue
            tables,meta=runner.evaluate(entries,method,eval_T,K=K,checkpoint=ck,seed=population['seed'])
            for df in tables.values():
                df['L']=L; df['population_id']=population['population_id']
                df['proof_within_eval_T']=int(L<=eval_T)
            bundles.append(write_artifacts(arm_prefix,'mlj_s1_constructive_eval',arm_config,tables,
                                            extra_files=[population_path],checkpoints=[ck] if ck else [],
                                            metadata={'population_id':population['population_id'],'bank':P.bank_digests(entries),'L':L,
                                                      'scope':population['scope']}))
    return bundles


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,default=0); ap.add_argument('--n-targets',type=int,default=20)
    ap.add_argument('--lengths',type=int,nargs='+',default=[20,40,60]); ap.add_argument('--eval-T',type=int,default=60)
    ap.add_argument('--K',type=int,default=6); ap.add_argument('--bank-dir',required=True); ap.add_argument('--out-prefix',required=True)
    ap.add_argument('--value-checkpoint'); ap.add_argument('--bc-checkpoint'); ap.add_argument('--population-only',action='store_true')
    ap.add_argument('--smoke',action='store_true'); a=ap.parse_args(); P.set_oracle('dense')
    if a.smoke and (not 9000<=a.seed<=9999 or a.n_targets>3 or max(a.lengths+[a.eval_T])>10 or 'r_mlj_s1_smoke' not in a.out_prefix):
        ap.error('smoke needs dev seed, <=3 targets, lengths/eval-T<=10 and smoke prefix')
    entries=P.load_bank(a.seed,'eval',a.n_targets,a.bank_dir,build_if_missing=False)
    pop=make_population(entries,a.lengths,a.seed)
    evaluate_population(pop,a.out_prefix,a.eval_T,a.K,a.value_checkpoint,a.bc_checkpoint,
                        methods=() if a.population_only else ('random','greedy','value_fiedler','bc'))

if __name__=='__main__': main()
