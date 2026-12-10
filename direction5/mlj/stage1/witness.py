"""A3: two independent SA chains and one symmetric-proposal MH chain per sampled target."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import networkx as nx
import pandas as pd
from mlj import protocol as P
from mlj.cert_recompute import cert_rows


def proposal(G, rng):
    """Uniform ordered pair of distinct undirected edges, with independent orientations.

    The reverse switch has the same probability (edge count is invariant), so q cancels.
    Invalid and disconnected proposals are self-loops, never conditional resampling.
    """
    edges=list(G.edges())
    if len(edges)<2: return None
    i,j=rng.choice(len(edges),2,replace=False)
    a,b=edges[int(i)]; c,d=edges[int(j)]
    if rng.integers(2): a,b=b,a
    if rng.integers(2): c,d=d,c
    if len({a,b,c,d})<4 or G.has_edge(a,d) or G.has_edge(c,b): return None
    H=G.copy(); sw=(a,b,c,d); P.base.apply_swap(H,sw)
    if not P._valid_after(H,nx.is_connected(G),nx.number_connected_components(G)): return None
    return sw,H


def search_run(entry, solver, restart, budget=20000, seed=0, temperature=1., final_temperature=.01, max_steps=None):
    P.validate_entry(entry)
    if solver not in ('SA','MH') or budget<1 or temperature<=0 or final_temperature<=0:
        raise ValueError('Invalid solver or budget/temperature')
    chain_seed=P._ss_int(seed,entry['target_id'],restart, 913 if solver=='SA' else 914)
    rng=np.random.default_rng(chain_seed); G=P.graph_from_record(entry['graph']); env=P.BankEnv(entry)
    with P.ORACLE.phase('witness_search'): r=env.residuals(G)
    calls=1; W=P.score_res('W',r); best=G.copy(); best_r=r.copy(); best_path=[]; path=[]
    hits={b:None for b in P.BANDS}
    hit_graphs={}
    def mark(H, rr, depth, candidate_path):
        for b in P.BANDS:
            if hits[b] is None and P.score_res('W',rr)<=float(b[1:]):
                hits[b]={'oracle_call':calls,'proposal':depth,'path_length':len(candidate_path)}
                hit_graphs[b]={'graph':P.graph_to_record(H),'residual':rr.tolist(),'path':[list(s) for s in candidate_path]}
    mark(G,r,0,[])
    proposals=accepted=valid=0
    limit=max_steps if max_steps is not None else budget*100
    while calls<budget and min(float(b[1:]) for b in P.BANDS)<P.score_res('W',best_r) and proposals<limit:
        proposals+=1; item=proposal(G,rng)
        if item is None: continue
        sw,H=item; valid+=1
        with P.ORACLE.phase('witness_search'): rr=env.residuals(H)
        calls+=1; W2=P.score_res('W',rr)
        candidate_path=path+[sw]; mark(H,rr,proposals,candidate_path)
        if W2<P.score_res('W',best_r): best=H.copy(); best_r=rr.copy(); best_path=list(candidate_path)
        temp=temperature if solver=='MH' else temperature*(final_temperature/temperature)**((calls-1)/max(1,budget-1))
        if np.log(max(float(rng.random()),np.finfo(float).tiny))<min(0.,(W-W2)/temp):
            G=H; r=rr; W=W2; path.append(sw); accepted+=1
    return dict(solver=solver,restart=restart,seed=seed,chain_seed=chain_seed,target_id=entry['target_id'],
                parent_digest=entry['entry_digest'],g0_sha1=entry['g0_sha1'],budget=budget,oracle_calls=calls,
                proposals=proposals,valid_proposals=valid,accepted=accepted,temperature=temperature,
                final_temperature=final_temperature if solver=='SA' else temperature,
                proposal_law='symmetric_uniform_oriented_edge_pair_with_self_loops',
                stop_reason='tight_hit' if P.score_res('W',best_r)<=min(float(b[1:]) for b in P.BANDS) else ('oracle_budget' if calls==budget else 'proposal_limit'),
                graph=P.graph_to_record(best),degree_seq=[best.degree(u) for u in entry['graph']['nodes']],
                connected=nx.is_connected(best),residual=best_r.tolist(),W=P.score_res('W',best_r),
                best_path=[list(s) for s in best_path],first_hit=hits,hit_graphs=hit_graphs)


def replay(entry, path):
    G=P.graph_from_record(entry['graph'])
    for sw in path:
        if len(sw)!=4 or len(set(sw))!=4: raise ValueError('Invalid swap proof')
        a,b,c,d=sw
        if not G.has_edge(a,b) or not G.has_edge(c,d) or G.has_edge(a,d) or G.has_edge(c,b):
            raise ValueError('Illegal swap proof')
        ncc=nx.number_connected_components(G); connected=nx.is_connected(G)
        P.base.apply_swap(G,sw)
        if not P._valid_after(G,connected,ncc): raise ValueError('Connectivity proof failed')
    return G


VERIFIED_SCOPE = ('graph/path/residual existence: every stored witness graph is replayed from the parent G0 by its '
                  'swap path and re-scored with the oracle. Counters, budget and first-hit proposal/call indices are '
                  'only CONSISTENCY-checked (attribution, integer ranges, path lengths); exact first-hit timing / call '
                  'history is NOT replay-proven and must not be reported as verified cost/first-hit evidence.')


def _nonneg_int(x, what):
    if not (isinstance(x, int) and not isinstance(x, bool) and x >= 0):
        raise ValueError(f'Witness {what} must be a non-negative integer, got {x!r}')
    return x


def check_metadata(entry, record, expected_budget=None):
    """S1-07: attribution, integer counters within the budget, and first-hit geometry consistent with the paths."""
    if record.get('solver') not in ('SA','MH'): raise ValueError('Witness solver invalid')
    if record.get('target_id')!=entry['target_id'] or record.get('seed')!=entry['seed']:
        raise ValueError('Witness seed/target attribution mismatch')
    restart=_nonneg_int(record.get('restart'),'restart')
    if record.get('chain_seed')!=P._ss_int(record['seed'],entry['target_id'],restart,913 if record['solver']=='SA' else 914):
        raise ValueError('Witness chain seed does not match its (seed, target, restart, solver)')
    budget=_nonneg_int(record.get('budget'),'budget'); calls=_nonneg_int(record.get('oracle_calls'),'oracle_calls')
    props=_nonneg_int(record.get('proposals'),'proposals'); valid=_nonneg_int(record.get('valid_proposals'),'valid_proposals')
    acc=_nonneg_int(record.get('accepted'),'accepted')
    if budget<1 or (expected_budget is not None and budget!=expected_budget):
        raise ValueError(f'Witness budget {budget} invalid / differs from the run budget {expected_budget}')
    if not 1<=calls<=budget or calls!=valid+1 or not acc<=valid<=props:
        raise ValueError('Witness counters inconsistent (calls/valid/accepted/proposals/budget)')
    if len(record.get('best_path',[]))>acc+1: raise ValueError('Witness best path longer than accepted moves allow')
    for b,h in record.get('first_hit',{}).items():
        if h is None: continue
        oc=_nonneg_int(h.get('oracle_call'),'first_hit.oracle_call'); pr=_nonneg_int(h.get('proposal'),'first_hit.proposal')
        pl=_nonneg_int(h.get('path_length'),'first_hit.path_length')
        if not 1<=oc<=calls or pr>props: raise ValueError(f'first-hit {b}: call/proposal index out of range')
        hg=record.get('hit_graphs',{}).get(b)
        if hg is None or pl!=len(hg.get('path',[])) or pl>acc+1: raise ValueError(f'first-hit {b}: path length inconsistent')
        if (pr==0)!=(oc==1) or (pr==0 and pl!=0): raise ValueError(f'first-hit {b}: G0 hit geometry inconsistent')


def rescore(entry, record, expected_budget=None):
    """Recompute every saved first-hit witness independently; no stored residual is trusted. Scope: VERIFIED_SCOPE."""
    P.validate_entry(entry)
    if record['parent_digest']!=entry['entry_digest'] or record['g0_sha1']!=entry['g0_sha1']:
        raise ValueError('Witness parent mismatch')
    check_metadata(entry, record, expected_budget)
    env=P.BankEnv(entry)
    for item, path, band in [(record,record['best_path'],None)]+[(v,v['path'],b) for b,v in record['hit_graphs'].items()]:
        G=P.graph_from_record(item['graph']); proof=replay(entry,path)
        if P.edge_sha1(G)!=P.edge_sha1(proof) or [G.degree(u) for u in entry['graph']['nodes']]!=entry['degree_seq']:
            raise ValueError('Witness graph/path/degree mismatch')
        with P.ORACLE.phase('witness_rescore'): r=env.residuals(G)
        if not np.allclose(r,item['residual'],rtol=0,atol=1e-6): raise ValueError('Witness residual mismatch')
        if band is not None and P.score_res('W',r)>float(band[1:]): raise ValueError('False first-hit witness')
    if abs(record['W']-P.score_res('W',record['residual']))>1e-6:
        raise ValueError('Stored W mismatch')
    if any(v is not None and not 1<=v['oracle_call']<=record['oracle_calls'] for v in record['first_hit'].values()):
        raise ValueError('Invalid first-hit call index')
    if record['degree_seq']!=entry['degree_seq'] or record['connected']!=nx.is_connected(P.graph_from_record(record['graph'])):
        raise ValueError('Stored witness structure mismatch')
    if set(record['hit_graphs']) != {b for b,v in record['first_hit'].items() if v is not None}:
        raise ValueError('Missing first-hit graph')
    return True


def run(entries, sample_count, prefix, budget=20000, seed=0, temperature=1., final_temperature=.01, max_steps=None):
    from mlj.stage1.common import write_artifacts, preflight
    prefix=Path(prefix); prefix.parent.mkdir(parents=True,exist_ok=True)
    config=dict(seed=seed,sample_count=sample_count,per_run_budget=budget,temperature=temperature,
                final_temperature=final_temperature,max_steps=max_steps,bank=P.bank_digests(entries))
    done=preflight(prefix,'mlj_s1_witness',config)
    if done: return done
    if not 1<=sample_count<=len(entries): raise ValueError('Invalid fixed sample size')
    rng=np.random.default_rng(P._ss_int(seed,919)); selected=set(map(int,rng.choice(len(entries),sample_count,replace=False)))
    records=[]; rows=[]; registry=[]; tm=P.Timer()
    for i,e in enumerate(entries):
        registry.append(dict(seed=seed,target_id=e['target_id'],selected=int(i in selected),inclusion_probability=sample_count/len(entries),parent_digest=e['entry_digest']))
        runs=[]
        if i in selected:
            for solver,restart in [('SA',0),('SA',1),('MH',0)]:
                r=search_run(e,solver,restart,budget,seed,temperature,final_temperature,max_steps)
                rescore(e,r,budget); runs.append(r); records.append(r)
        for cert in cert_rows(seed,e['target_id'],e['target'],P.TolProfile(),'validated_parent_bank'):
            b=cert['band']; feasible=any(r['first_hit'][b] is not None for r in runs)
            inf=bool(cert['fire_strong'])
            if feasible and inf: raise ValueError('Certificate and witness conflict: integrity failure')
            rows.append({**cert,'sampled':int(i in selected),'stratum':'CERT-INF' if inf else ('WITNESS-FEAS' if feasible else 'UNKNOWN'),
                         'population_n':len(entries),'sample_n':sample_count,'inclusion_probability':sample_count/len(entries)})
    data=Path(str(prefix)+'_witness.json')
    P.atomic_write_text(data,json.dumps(records,indent=2))
    summary=pd.DataFrame(rows).groupby(['band','stratum','sampled'],as_index=False).size().rename(columns={'size':'n_targets'})
    return write_artifacts(prefix,'mlj_s1_witness',config,
                           {'strata':pd.DataFrame(rows),'registry':pd.DataFrame(registry),'summary':summary,
                            'timing':pd.DataFrame([dict(phase='witness_search_and_rescore',**tm.read())])},extra_files=[data],
                           metadata={'bank':P.bank_digests(entries),'verified_scope':VERIFIED_SCOPE,
                                     'scope':'Full population certificate; witness strata conditional on sampled solver coverage'})


def rescore_file(path, entries, prefix):
    """Separate invocation rechecks stored witnesses against validated parent entries."""
    from mlj.stage1.common import write_artifacts, preflight
    source=Path(path); records=json.loads(source.read_text())
    parents={e['entry_digest']:e for e in entries}
    # The run budget comes from the producing witness bundle (validated), not from the records themselves.
    from mlj.stage1.common import validate_bundle
    wb=Path(str(source)[:-len('_witness.json')]+'_bundle.json')
    expected_budget=None
    if wb.exists():
        b=validate_bundle(wb,'mlj_s1_witness')
        expected_budget=json.loads((wb.parent/b['manifest']).read_text())['config']['per_run_budget']
    rows=[]; tm=P.Timer()
    for r in records:
        if r['parent_digest'] not in parents: raise ValueError('Rescore parent is absent')
        rescore(parents[r['parent_digest']],r,expected_budget)
        rows.append(dict(target_id=r['target_id'],solver=r['solver'],restart=r['restart'],
                         W=r['W'],verified_graph_residual=1,metadata_consistent=1,first_hit_replay_proven=0,
                         parent_digest=r['parent_digest']))
    return write_artifacts(prefix,'mlj_s1_witness_rescore',{'source_sha256':P.file_sha256(source)},
                           {'rescore':pd.DataFrame(rows),'timing':pd.DataFrame([dict(phase='witness_rescore',**tm.read())])},
                           extra_files=[source],metadata={'bank':P.bank_digests(entries),'verified_scope':VERIFIED_SCOPE,
                                                          'expected_budget':expected_budget})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds',type=int,nargs='+',default=list(range(10)))
    ap.add_argument('--n-targets',type=int,default=20); ap.add_argument('--sample-count',type=int,default=5)
    ap.add_argument('--budget',type=int,default=20000); ap.add_argument('--temperature',type=float,default=1.)
    ap.add_argument('--final-temperature',type=float,default=.01); ap.add_argument('--max-steps',type=int)
    ap.add_argument('--rescore-file',help='Recompute stored witness graphs in a separate process (one seed)')
    ap.add_argument('--bank-dir',required=True); ap.add_argument('--out-prefix',required=True); ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args(); P.set_oracle('dense')
    if a.smoke and (not all(9000<=s<=9999 for s in a.seeds) or a.n_targets>3 or a.max_steps is None or a.max_steps>10 or 'r_mlj_s1_smoke' not in a.out_prefix):
        ap.error('smoke needs dev seeds, <=3 targets, max-steps<=10 and smoke prefix')
    if a.rescore_file and len(a.seeds)!=1: ap.error('rescore-file requires exactly one seed')
    for seed in a.seeds:
        entries=P.load_bank(seed,'eval',a.n_targets,a.bank_dir,build_if_missing=False)
        if a.rescore_file:
            rescore_file(a.rescore_file,entries,f'{a.out_prefix}_seed{seed}'); continue
        run(entries,a.sample_count,f'{a.out_prefix}_seed{seed}',a.budget,seed,a.temperature,a.final_temperature,a.max_steps)

if __name__=='__main__': main()
