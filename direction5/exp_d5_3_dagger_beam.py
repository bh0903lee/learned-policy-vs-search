"""
exp-d5-3 (direction5, STAGE-3): ONLINE DAgger of the BEAM expert.

Stage-2 finding: OFFLINE BC of the beam expert failed (beam_bc ≈ random, CE loss flat).
Two candidate causes: (a) DISTRIBUTION SHIFT — offline BC only sees states on the expert's
own path, but at test time the policy visits its OWN (imperfect) states it never trained on;
(b) REPRESENTATION — the beam's non-myopic value is not present in local state features, so
the expert action is ~unlearnable from the observation.

DAgger (Ross+ 2011) directly attacks (a): roll out the CURRENT policy to visit states, query
the BEAM expert (a depth-limited beam FROM each visited state) for the label, AGGREGATE
(policy-visited-state, expert-action) pairs, retrain, repeat. If DAgger recovers a chunk of the
gap → distribution shift was a real factor. If it STILL ≈ random → (b) dominates, confirming the
deeper diagnosis that distilling search needs a value signal, not just coverage. Either way:
a clean, honest result for the paper's "amortize the search" open problem.

Reuses direction0/d0_common, poc/exp30_ablation (env/candidates), direction4/d4_tightband
(bands, run_traj/sat_traj eval), direction5/exp_d5_1 (worst_scaled), exp_d5_2 (train_beam_bc).
For consistency (unlike stage-2) the beam expert searches over the SAME candidate set the
policy sees (cfg.cand_cfg()), so expert moves are in-distribution for the policy.

Usage:
    python direction5/exp_d5_3_dagger_beam.py --smoke
    python direction5/exp_d5_3_dagger_beam.py --seed 0 --train-targets 12 --eval-targets 15 \
        --rounds 3 --rollout 12 --depth 3 --b 4 --k-expand 6 --epochs 600 --greedy-k 8 --aggregate
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, exp_d5_1_beam as B, exp_d5_2_beam_bc as D2
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d5-3")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV=d0.DEV
BANDS=["u0.6","u0.4","u0.3"]     # tight bands where beam>greedy (stage-1) but offline BC failed (stage-2)


def beam_next_action(env, G0, band, depth, b, k_expand, n, abl, rr):
    """Depth-limited beam search FROM the current state G0 → best FIRST swap (the non-myopic
    expert recommendation at G0). Returns None if G0 already satisfies the band. Cost per call
    ≈ depth*b*k_expand metric evals."""
    res0=env.residuals(G0)
    if TB.sat_band(res0,band): return None
    beam=[(G0.copy(), B.worst_scaled(res0,band), None)]   # (graph, score, first_action)
    best=(None, beam[0][1], None)
    for t in range(depth):
        children=[]
        for (G,_,first) in beam:
            cands,_=base.candidates_for(G,n,abl)
            if not cands: continue
            pool=cands if len(cands)<=k_expand else rr.sample(cands,k_expand)
            for sw in pool:
                a,bb,c,d=sw; G.remove_edge(a,bb); G.remove_edge(c,d); G.add_edge(a,d); G.add_edge(c,bb)
                r=env.residuals(G); conn=nx.is_connected(G); sc=B.worst_scaled(r,band)
                if conn:
                    fa=first if first is not None else sw
                    children.append((G.copy(), sc, fa))
                G.remove_edge(a,d); G.remove_edge(c,bb); G.add_edge(a,bb); G.add_edge(c,d)
        if not children: break
        children.sort(key=lambda x:x[1])
        if children[0][1]<best[1]: best=children[0]
        if children[0][1]<=1.0: return children[0][2]     # a path satisfies → its first move
        beam=children[:b]
    return best[2]


def policy_action(pol, G, n, cands, res, cfg, pe):
    """Greedy (argmax) action of the current policy over the candidate list."""
    with torch.no_grad():
        X=torch.tensor(d0.node_features(G,n,cfg,pe_cache=pe),device=DEV)
        An=d0.norm_adj_dev(G,n); Araw=d0.dense_raw_adj(G,n) if cfg.encoder in ("gin","gat") else An
        h=pol.encode(An,Araw,X); cf=d0.lookahead_feats(G,cands) if cfg.lookahead else None
        sc=pol.score(h,torch.tensor(cands,device=DEV).long(),torch.tensor(res,device=DEV),cf,None)
        return cands[int(sc.argmax().item())]


def dagger_round_collect(pol, band, targets, seed, rnd, cfg, rollout, depth, b, k_expand, beta):
    """One DAgger pass: roll out CURRENT policy (beta-mix with expert), label every visited
    state with the beam expert, return new (state,cands,idx,res) pairs."""
    new=[]
    for ti,t in enumerate(targets):
        spec=base.make_spec(t); sd=1000+seed*100+ti
        env=base.SwapEnv(spec, forward_sweep=True); G,res=env.reset(sd); G=G.copy(); n=G.number_of_nodes()
        abl=cfg.cand_cfg(); rr=random.Random(sd*7+rnd*101)
        for step in range(rollout):
            if TB.sat_band(res,band): break
            cands,pe=base.candidates_for(G,n,abl)
            if not cands: break
            exp_sw=beam_next_action(env,G,band,depth,b,k_expand,n,abl,rr)
            if exp_sw is None: break
            cc=cands if exp_sw in cands else cands+[exp_sw]
            new.append((G.copy(), cc, cc.index(exp_sw), res.copy()))
            # step the env: follow expert w.p. beta (round-0 all-expert since pol is None), else policy
            if pol is None or rr.random()<beta: act=exp_sw
            else: act=policy_action(pol,G,n,cands,res,cfg,pe)
            base.apply_swap(G,act); res=env.residuals(G)
    return new


def run(seed, train_targets, eval_targets, rounds, rollout, depth, b, k_expand, epochs, greedy_k, beta0):
    cfg=d0.D0Config(encoder="gcn", lookahead=True)
    ttargets=e37.sample_targets(train_targets, seed=1000+seed); etargets=e37.sample_targets(eval_targets, seed=7000+seed)
    rg=[]
    for ti,t in enumerate(etargets):
        spec=base.make_spec(t); sd=50_000+seed*1000+ti
        rg.append((TB.run_traj("random",spec,cfg,sd), TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k)))
    rows=[]
    for bname in BANDS:
        band=TB.BAND_DEFS[bname]; D=[]; pol=None; t0=time.time()
        rnd_sat=[]
        for rnd in range(rounds):
            beta=beta0**rnd
            new=dagger_round_collect(pol,band,ttargets,seed,rnd,cfg,rollout,depth,b,k_expand,beta)
            D+=new
            log.info(f"[seed{seed}] {bname} round{rnd}: +{len(new)} pairs (|D|={len(D)}, beta={beta:.2f}); training…")
            pol=D2.train_beam_bc(cfg, D, epochs, seed)
            # eval this round
            sat=0
            for ti,t in enumerate(etargets):
                spec=base.make_spec(t); sd=50_000+seed*1000+ti
                sat+=TB.sat_traj(TB.run_traj("learned",spec,cfg,sd,policy=pol), band)
            s=round(100*sat/len(etargets),1); rnd_sat.append(s)
            log.info(f"[seed{seed}] {bname} round{rnd}: dagger={s} ({time.time()-t0:.0f}s, |D|={len(D)})")
        rnd_ = {f"dagger_r{r}":rnd_sat[r] for r in range(rounds)}
        rr=gg=0
        for ti,t in enumerate(etargets):
            band_=band; rr+=TB.sat_traj(rg[ti][0],band_); gg+=TB.sat_traj(rg[ti][1],band_)
        nT=len(etargets)
        row={"seed":seed,"band":bname,"random":round(100*rr/nT,1),"greedy":round(100*gg/nT,1),
             "dagger_final":rnd_sat[-1],"dagger_best":max(rnd_sat),"pairs":len(D), **rnd_}
        row["dagger_minus_greedy"]=round(row["dagger_best"]-row["greedy"],1)
        rows.append(row)
        log.info(f"[seed{seed}] band={bname}: random={row['random']} greedy={row['greedy']} "
                 f"dagger(best)={row['dagger_best']} (d-greedy={row['dagger_minus_greedy']:+}) rounds={rnd_sat}")
        pd.DataFrame(rows).to_csv(R/f"exp_d5_3_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d5_3_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d5_3_raw.csv",index=False)
    cols=["random","greedy","dagger_final","dagger_best","dagger_minus_greedy"]
    agg=df.groupby("band",sort=False)[cols].mean().reindex(BANDS).round(1).reset_index()
    agg.to_csv(R/"exp_d5_3_summary.csv",index=False)
    log.info("\n"+"="*72); log.info(f"exp-d5-3 online DAgger of beam ({df['seed'].nunique()} seeds)"); log.info("="*72)
    log.info(f"  {'band':<7}{'random':>8}{'greedy':>8}{'dag_fin':>9}{'dag_best':>9}{'best−greedy':>13}")
    for _,r in agg.iterrows():
        flag=" ★dagger≈/>greedy" if r['dagger_minus_greedy']>-5 else ""
        log.info(f"  {r['band']:<7}{r['random']:>8.1f}{r['greedy']:>8.1f}{r['dagger_final']:>9.1f}{r['dagger_best']:>9.1f}{r['dagger_minus_greedy']:>+13.1f}{flag}")
    log.info("  → DAgger가 offline BC(≈random) 대비 gap을 회복하면 '분포이동'이 원인, 여전히 ≈random이면 '표현/가치신호' 문제.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--train-targets",type=int,default=12)
    ap.add_argument("--eval-targets",type=int,default=15); ap.add_argument("--rounds",type=int,default=3)
    ap.add_argument("--rollout",type=int,default=12); ap.add_argument("--depth",type=int,default=3)
    ap.add_argument("--b",type=int,default=4); ap.add_argument("--k-expand",type=int,default=6)
    ap.add_argument("--epochs",type=int,default=600); ap.add_argument("--greedy-k",type=int,default=8)
    ap.add_argument("--beta0",type=float,default=0.5)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u0.4"]
        run(0, 3, 3, 2, 6, 2, 3, 4, 40, 4, 0.5); aggregate(); return
    if a.aggregate:      # aggregate-only: do NOT trigger a fresh run() (would overwrite seed CSVs)
        aggregate(); return
    log.info(f"device={DEV}")
    run(a.seed,a.train_targets,a.eval_targets,a.rounds,a.rollout,a.depth,a.b,a.k_expand,a.epochs,a.greedy_k,a.beta0)
if __name__=="__main__": main()
