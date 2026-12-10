"""
exp-d5-2 (direction5, 260707_Greedy뛰어넘기 §3 STAGE-2): distill the BEAM expert into a
fast policy (BC). If stage-1 (exp_d5_1) shows beam-search > greedy, then a policy that
imitates the *beam* expert (not greedy) should be able to exceed a greedy-imitating BC
— and approach/relax the greedy ceiling at cheap inference. This is "search distillation"
(AlphaZero-style: search generates improved trajectories, a policy amortizes them).

Method (offline BC of beam, tractable): for each band+train target, run the beam PLANNER
once, take its BEST trajectory (sequence of swaps), and collect (graph-state, candidate
list, chosen-swap index) pairs; train a D0Policy with cross-entropy to reproduce the
beam's move. Evaluate beam-BC vs random / greedy / bc(greedy) / (stage-1 beam) per band.

Band-specific (beam optimizes a band's worst-scaled residual) — train/eval per band.
Reuses direction0/d0_common (D0Policy, _forward_pass, node features) + direction4/
d4_tightband (bands, run_traj, sat_traj) + direction5/exp_d5_1 (beam objective).
Usage:
    python direction5/exp_d5_2_beam_bc.py --smoke
    python direction5/exp_d5_2_beam_bc.py --band u0.4 --seed 0 --train-targets 30 --epochs 400 --aggregate
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch, torch.nn.functional as F
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, exp_d5_1_beam as B
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d5-2")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV=d0.DEV
BANDS=["u0.6","u0.4","u0.3"]     # bands where stage-1 suggested search helps


def beam_best_actions(spec, band, T, b, k_expand, seed):
    """Run beam planner; return the BEST trajectory's swap sequence (list of swaps)."""
    env=base.SwapEnv(spec); G0,res0=env.reset(seed); G0=G0.copy(); n=G0.number_of_nodes()
    abl=base.Ablation("d5",k_pe=6,frac_bridge=0.5); random.seed(seed)
    if TB.sat_band(res0,band): return []
    beam=[(G0, B.worst_scaled(res0,band), [])]           # (graph, score, actions)
    best=(beam[0][0], beam[0][1], [])
    for t in range(T):
        children=[]
        for (G,_,acts) in beam:
            cands,_=base.candidates_for(G,n,abl)
            if not cands: continue
            pool=cands if len(cands)<=k_expand else random.sample(cands,k_expand)
            for sw in pool:
                a,bb,c,d=sw; G.remove_edge(a,bb); G.remove_edge(c,d); G.add_edge(a,d); G.add_edge(c,bb)
                r=env.residuals(G); conn=nx.is_connected(G); sc=B.worst_scaled(r,band)
                if conn: children.append((G.copy(), sc, acts+[sw]))
                G.remove_edge(a,d); G.remove_edge(c,bb); G.add_edge(a,bb); G.add_edge(c,d)
        if not children: break
        children.sort(key=lambda x:x[1])
        if children[0][1] < best[1]: best=children[0]
        if children[0][1] <= 1.0: return children[0][2]  # satisfied → this is the expert seq
        beam=children[:b]
    return best[2]


def collect_dataset(spec, band, actions, seed, cfg):
    """Replay the beam actions; record (graph, candidates(+chosen), chosen_idx) per step."""
    env=base.SwapEnv(spec); G,_=env.reset(seed); G=G.copy(); n=G.number_of_nodes()
    abl=cfg.cand_cfg(); data=[]
    for sw in actions:
        a,bb,c,d=sw
        # defensive: the expert swap must be applicable at this replayed state
        if not (G.has_edge(a,bb) and G.has_edge(c,d) and not G.has_edge(a,d) and not G.has_edge(c,bb)):
            break
        cands,pe=base.candidates_for(G,n,abl)
        if sw not in cands: cands=cands+[sw]              # ensure expert move is a candidate
        idx=cands.index(sw)
        data.append((G.copy(), cands, idx, env.residuals(G)))
        base.apply_swap(G,sw)
    return data


def train_beam_bc(cfg, dataset, epochs, seed):
    in_dim=4+(cfg.k_pe if cfg.pe!="none" else 0); pol=d0.D0Policy(in_dim,cfg).to(DEV)
    opt=torch.optim.Adam(pol.parameters(),lr=cfg.lr); rng=np.random.default_rng(seed); t0=time.time()
    if not dataset: return pol
    for ep in range(epochs):
        G,cands,idx,res=dataset[rng.integers(len(dataset))]; n=G.number_of_nodes()
        fp=d0._forward_pass(pol,G,n,res,cfg,None,sign_flip=True)
        if fp is None: continue
        h,cc,cf=fp
        # score the STORED candidate list (may differ from cc); rebuild scores on stored cands
        with torch.no_grad(): pass
        An=d0.norm_adj_dev(G,n); Araw=d0.dense_raw_adj(G,n) if cfg.encoder in ("gin","gat") else An
        X=torch.tensor(d0.node_features(G,n,cfg),device=DEV); h2=pol.encode(An,Araw,X)
        cfeat=d0.lookahead_feats(G,cands) if cfg.lookahead else None
        sc=pol.score(h2,torch.tensor(cands,device=DEV).long(),torch.tensor(res,device=DEV),cfeat,None)
        loss=F.cross_entropy(sc.unsqueeze(0),torch.tensor([idx],device=DEV))
        opt.zero_grad(); loss.backward(); opt.step()
        if ep%150==0: log.info(f"    [beam-bc] ep{ep} loss={float(loss):.3f} ({time.time()-t0:.0f}s)")
    return pol


def run(seed, train_targets, eval_targets, epochs, T, b, k_expand, greedy_k):
    cfg=d0.D0Config(encoder="gcn", lookahead=True)
    ttargets=e37.sample_targets(train_targets, seed=1000+seed); etargets=e37.sample_targets(eval_targets, seed=7000+seed)
    # random/greedy trajectories once (band-indep)
    rg=[]
    for ti,t in enumerate(etargets):
        spec=base.make_spec(t); sd=50_000+seed*1000+ti
        rg.append((TB.run_traj("random",spec,cfg,sd), TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k)))
    rows=[]
    for bname in BANDS:
        band=TB.BAND_DEFS[bname]
        log.info(f"[seed{seed}] band={bname}: collecting beam-expert trajectories ({train_targets} targets)…")
        dataset=[]
        for ti,t in enumerate(ttargets):
            spec=base.make_spec(t); acts=beam_best_actions(spec,band,T,b,k_expand,1000+seed*100+ti)
            dataset+=collect_dataset(spec,band,acts,1000+seed*100+ti,cfg)
        log.info(f"[seed{seed}] band={bname}: {len(dataset)} (state,action) pairs; training beam-BC…")
        pol=train_beam_bc(cfg, dataset, epochs, seed)
        rr=gg=bb_=0
        for ti,t in enumerate(etargets):
            spec=base.make_spec(t); sd=50_000+seed*1000+ti
            rr+=TB.sat_traj(rg[ti][0],band); gg+=TB.sat_traj(rg[ti][1],band)
            bb_+=TB.sat_traj(TB.run_traj("learned",spec,cfg,sd,policy=pol), band)
        nT=len(etargets)
        rows.append({"seed":seed,"band":bname,"random":round(100*rr/nT,1),"greedy":round(100*gg/nT,1),
                     "beam_bc":round(100*bb_/nT,1),"beambc_minus_greedy":round(100*(bb_-gg)/nT,1)})
        log.info(f"[seed{seed}] band={bname}: random={rows[-1]['random']} greedy={rows[-1]['greedy']} beam_bc={rows[-1]['beam_bc']} (bc-greedy={rows[-1]['beambc_minus_greedy']:+})")
        pd.DataFrame(rows).to_csv(R/f"exp_d5_2_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d5_2_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d5_2_raw.csv",index=False)
    agg=df.groupby("band",sort=False)[["random","greedy","beam_bc","beambc_minus_greedy"]].mean().round(1).reset_index()
    agg.to_csv(R/"exp_d5_2_summary.csv",index=False)
    log.info("\n"+"="*64); log.info(f"exp-d5-2 beam-expert BC (search distillation) ({df['seed'].nunique()} seeds)"); log.info("="*64)
    log.info(f"  {'band':<7}{'random':>8}{'greedy':>8}{'beam_bc':>9}{'bc−greedy':>11}")
    for _,r in agg.iterrows():
        flag=" ★beam_bc>greedy" if r['beambc_minus_greedy']>1 else (" (근접)" if r['beambc_minus_greedy']>-5 else "")
        log.info(f"  {r['band']:<7}{r['random']:>8.1f}{r['greedy']:>8.1f}{r['beam_bc']:>9.1f}{r['beambc_minus_greedy']:>+11.1f}{flag}")
    log.info("  → beam_bc가 greedy에 근접/초과하면 '탐색을 amortize한 빠른 정책'(핵심 positive).")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--train-targets",type=int,default=30)
    ap.add_argument("--eval-targets",type=int,default=20); ap.add_argument("--epochs",type=int,default=400)
    ap.add_argument("--T",type=int,default=60); ap.add_argument("--b",type=int,default=4); ap.add_argument("--k-expand",type=int,default=6)
    ap.add_argument("--greedy-k",type=int,default=8); ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.aggregate and not a.smoke:   # aggregate-only: do NOT trigger a fresh run() (would overwrite seed CSVs)
        aggregate(); return
    if a.smoke:
        global BANDS; BANDS=["u0.4"]; a.train_targets=3; a.eval_targets=3; a.epochs=20; a.T=15; a.b=3; a.k_expand=4; a.greedy_k=4
    log.info(f"device={DEV}"); run(a.seed,a.train_targets,a.eval_targets,a.epochs,a.T,a.b,a.k_expand,a.greedy_k)
    if a.smoke: aggregate()
if __name__=="__main__": main()
