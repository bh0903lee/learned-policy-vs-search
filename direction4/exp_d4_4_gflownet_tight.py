"""
exp-d4-4 (direction4, future-work #4): re-run the PRODUCTION GFlowNet (TB + learned
backward, from d3-4) in the TIGHT-band regime, with a band-scaled reward, and compare
to random + greedy at the same tight band. d3-4 showed GFlowNet ≈ random at the wide
band; the fair test (per d3-2) is the tight band where horizon is long and headroom
exists. Reward is band-aware: R = exp(-beta * worst_scaled) with worst_scaled =
max_k |res_k|/factors_k (so the flow is pushed into the tight region), Q weighted via
the same normalized residual (exact metric).

Reuses direction3 exp_d3_4 (GFN_TB, backward policy) + d4_tightband (bands, greedy/
random eval). Usage:
    python direction4/exp_d4_4_gflownet_tight.py --smoke
    python direction4/exp_d4_4_gflownet_tight.py --targets 40 --episodes 600 --seed 0 --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction1")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction2"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction3")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import exp_d1_7_gflownet as GF, exp_d3_4_gflownet_tb as D34
import d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-4")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=base.KEYS; TOL=base.TOL; DEV=d0.DEV
BANDS=["u0.6","u0.4"]


def worst_scaled(res, band):
    factors,_=band; return float((np.abs(np.asarray(res,np.float32))/factors).max())


def rollout(pol, env, seed, goal, T, beta, band, sample=True):
    G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes(); abl=base.Ablation("d44",k_pe=6,frac_bridge=0.5)
    gt=torch.tensor(goal,device=DEV); lpf=[]; lpb=[]; applied=[]
    for t in range(T):
        cands,_=base.candidates_for(G,n,abl); cands=GF.conn_preserving(G,cands)
        if not cands: break
        X=torch.tensor(base.node_features_pe(G,n,6,sign_flip=False,pe=None),device=DEV); An=d0.norm_adj_dev(G,n)
        h=pol.enc(An,X); rest=torch.tensor(res,device=DEV)
        sc,st=pol.forward_logits(h,torch.tensor(cands,device=DEV).long(),rest,gt)
        logits=torch.cat([sc,st.reshape(1)]); dist=torch.distributions.Categorical(logits=logits)
        a=dist.sample() if sample else logits.argmax(); lpf.append(dist.log_prob(a))
        if int(a.item())==len(cands): break
        sw=cands[int(a.item())]; base.apply_swap(G,sw); applied.append(sw); res=env.residuals(G)
        Xn=torch.tensor(base.node_features_pe(G,n,6,sign_flip=False,pe=None),device=DEV); hn=pol.enc(d0.norm_adj_dev(G,n),Xn)
        bl=pol.back_logits(hn,applied); lpb.append(torch.log_softmax(bl,0)[-1])
        if TB.sat_band(res,band): break
    ws=worst_scaled(res,band); Rterm=(float(np.exp(-beta*ws))+1e-4) if nx.is_connected(G) else 1e-4
    lpf=torch.stack(lpf) if lpf else torch.zeros(1,device=DEV); lpb=torch.stack(lpb) if lpb else torch.zeros(1,device=DEV)
    return G,res,lpf,lpb,Rterm


def train(targets, episodes, T, band, seed):
    pol=D34.GFN_TB(4+6).to(DEV); opt=torch.optim.Adam(pol.parameters(),lr=1e-3)
    envs=[base.SwapEnv(base.make_spec(t)) for t in targets]
    for ep in range(episodes):
        ti=ep%len(targets); goal=np.array([targets[ti][k] for k in KEYS],np.float32); beta=2.0+6.0*ep/max(episodes-1,1)
        G,res,lpf,lpb,Rt=rollout(pol,envs[ti],seed*1000+ti,goal,T,beta,band)
        tb=(pol.logZ+lpf.sum()-lpb.sum()-np.log(Rt))**2; opt.zero_grad(); tb.backward(); opt.step()
        if ep%150==0: log.info(f"    [gfn-tight] ep{ep} logZ={float(pol.logZ):.2f} R={Rt:.3f}")
    return pol


def gfn_sat(pol, target, T, band, seed, K=6):
    env=base.SwapEnv(base.make_spec(target)); goal=np.array([target[k] for k in KEYS],np.float32); s=0
    for k in range(K):
        with torch.no_grad(): G,res,_,_,_=rollout(pol,env,seed*100+k,goal,T,8.0,band,sample=False)
        s+=int(TB.sat_band(res,band) and nx.is_connected(G))
    return s/K*100


def run(n_targets, episodes, T, seed):
    ttargets=e37.sample_targets(n_targets,seed=1000+seed); etargets=e37.sample_targets(n_targets,seed=7000+seed)
    cfg=d0.D0Config(); rows=[]
    for bname in BANDS:
        band=TB.BAND_DEFS[bname]
        log.info(f"[seed{seed}] band={bname}: training GFlowNet…"); pol=train(ttargets,episodes,T,band,seed)
        Gf=Rr=Gg=0
        for ti,t in enumerate(etargets):
            spec=base.make_spec(t); sd=50_000+seed*1000+ti
            Gf+=gfn_sat(pol,t,T,band,sd)
            Rr+=TB.eval_band("random",spec,cfg,band,seed0=sd)
            Gg+=TB.eval_band("greedy",spec,cfg,band,seed0=sd,greedy_k=16)
        nT=len(etargets); Gf/=nT; Rr/=nT; Gg/=nT
        rows.append({"seed":seed,"band":bname,"gfn":round(Gf,1),"random":round(Rr,1),"greedy":round(Gg,1),
                     "gfn_minus_random":round(Gf-Rr,1)})
        log.info(f"[seed{seed}] band={bname}: gfn={Gf:.1f} random={Rr:.1f} greedy={Gg:.1f} (gfn-R={Gf-Rr:+.1f})")
        pd.DataFrame(rows).to_csv(R/f"exp_d4_4_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_4_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_4_raw.csv",index=False)
    agg=df.groupby("band",sort=False).mean(numeric_only=True).round(1).reset_index(); agg.to_csv(R/"exp_d4_4_summary.csv",index=False)
    log.info("\n"+"="*60); log.info(f"exp-d4-4 tight-band production GFlowNet ({df['seed'].nunique()} seeds)"); log.info("="*60)
    log.info(f"  {'band':<8}{'gfn':>8}{'random':>8}{'greedy':>8}{'gfn-R':>8}")
    for _,r in agg.iterrows():
        log.info(f"  {r['band']:<8}{r['gfn']:>8.1f}{r['random']:>8.1f}{r['greedy']:>8.1f}{r['gfn_minus_random']:>+8.1f}")
    log.info("  → 좁은 band서 gfn>random이면 'GFlowNet 가치는 좁은 band' 실증.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",type=int,default=40); ap.add_argument("--episodes",type=int,default=600)
    ap.add_argument("--T",type=int,default=50); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u0.6"]; a.targets=3; a.episodes=20; a.T=15
    log.info(f"device={DEV}"); run(a.targets,a.episodes,a.T,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
