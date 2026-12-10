"""
exp-d3-4 (direction3, future-work #4): a PRODUCTION-grade goal-conditioned GFlowNet
with a *parameterized* backward policy and full Trajectory Balance, upgrading the
exp-d1-7 prototype (which used a uniform-backward approximation).

Trajectory Balance:  L = ( logZ + sum_t logP_F(a_t|s_{t-1}) - sum_t logP_B(s_{t-1}|s_t) - logR(x) )^2
Backward policy P_B: at state s_t (after t swaps) a learned head scores each of the
t applied swaps by its 4 endpoint embeddings in the CURRENT graph; P_B(undo a_t) =
softmax over applied swaps. This gives a proper, learnable backward flow instead of
the uniform assumption. Forward P_F over candidate swaps + STOP (connectivity as an
action constraint). Reward R = exp(-beta*max|rho|)*[connected], beta annealed.

Evaluates satisfaction + diversity at the standard band, plus tight-band (f=0.5)
satisfaction, vs random. Question: does a proper backward flow lift the GFlowNet to
match/beat random, especially where diversity or the tight band matters?

Usage:
    python direction3/exp_d3_4_gflownet_tb.py --smoke
    python direction3/exp_d3_4_gflownet_tb.py --targets 40 --episodes 600 --K 8 --seed 0 --aggregate
"""
import argparse, glob, itertools, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction1"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction2")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch, torch.nn as nn
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d1_generate as G1, exp_d1_7_gflownet as GF
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d3-4")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=base.KEYS; TOL=base.TOL; DEV=d0.DEV


class GFN_TB(GF.GFN):
    """GFN with a parameterized backward head over applied swaps."""
    def __init__(self, in_dim, emb=32):
        super().__init__(in_dim, emb)
        self.back=nn.Sequential(nn.Linear(4*emb,64),nn.ReLU(),nn.Linear(64,1))
    def back_logits(self, h, swaps):
        # swaps: list of executed swaps; endpoints in current graph = (a,d,c,b) order preserved
        idx=torch.tensor([[a,d,c,b] for (a,b,c,d) in swaps],device=DEV).long()
        e=h[idx].reshape(len(swaps),-1)
        return self.back(e).squeeze(1)


def rollout_tb(pol, env, seed, goal, T, beta, mode="max"):
    G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes(); abl=base.Ablation("d34",k_pe=6,frac_bridge=0.5)
    gt=torch.tensor(goal,device=DEV); logpf=[]; logpb=[]; applied=[]
    for t in range(T):
        cands,_=base.candidates_for(G,n,abl); cands=GF.conn_preserving(G,cands)
        X=torch.tensor(base.node_features_pe(G,n,6,sign_flip=False,pe=None),device=DEV); An=d0.norm_adj_dev(G,n)
        h=pol.enc(An,X); rest=torch.tensor(res,device=DEV)
        if not cands: break
        sc,st=pol.forward_logits(h,torch.tensor(cands,device=DEV).long(),rest,gt)
        logits=torch.cat([sc,st.reshape(1)]); dist=torch.distributions.Categorical(logits=logits)
        a=dist.sample(); logpf.append(dist.log_prob(a))
        if int(a.item())==len(cands): break        # STOP (terminal)
        sw=cands[int(a.item())]; base.apply_swap(G,sw); applied.append(sw); res=env.residuals(G)
        # backward prob of having reached here by this swap (score in the NEW graph state)
        Xn=torch.tensor(base.node_features_pe(G,n,6,sign_flip=False,pe=None),device=DEV); hn=pol.enc(d0.norm_adj_dev(G,n),Xn)
        bl=pol.back_logits(hn,applied); logpb.append(torch.log_softmax(bl,0)[-1])
        if np.all(np.abs(res)<=1.0): break
    Rterm=GF.reward(res, nx.is_connected(G), beta, mode)
    lpf=torch.stack(logpf) if logpf else torch.zeros(1,device=DEV)
    lpb=torch.stack(logpb) if logpb else torch.zeros(1,device=DEV)
    return G,res,lpf,lpb,Rterm


def train(targets, episodes, T, seed):
    pol=GFN_TB(4+6).to(DEV); opt=torch.optim.Adam(pol.parameters(),lr=1e-3)
    envs=[base.SwapEnv(base.make_spec(t)) for t in targets]
    for ep in range(episodes):
        ti=ep%len(targets); goal=np.array([targets[ti][k] for k in KEYS],np.float32)
        beta=2.0+6.0*ep/max(episodes-1,1)
        G,res,lpf,lpb,Rterm=rollout_tb(pol,envs[ti],seed*1000+ti,goal,T,beta)
        tb=(pol.logZ+lpf.sum()-lpb.sum()-np.log(Rterm))**2
        opt.zero_grad(); tb.backward(); opt.step()
        if ep%150==0: log.info(f"  [tb] ep{ep} logZ={float(pol.logZ):.2f} R={Rterm:.3f}")
    return pol


def sample(pol, target, K, T, seed):
    env=base.SwapEnv(base.make_spec(target)); goal=np.array([target[k] for k in KEYS],np.float32)
    gs=[]; sat=0; tight=0
    for k in range(K):
        with torch.no_grad():
            G,res,_,_,_=rollout_tb(pol,env,seed*100+k,goal,T,8.0)
        mx=float(np.max(np.abs(res))); conn=nx.is_connected(G)
        if mx<=1.0 and conn: gs.append(G); sat+=1
        if mx<=0.5 and conn: tight+=1
    div=float(np.mean([G1.graph_distance(a,b) for a,b in itertools.combinations(gs,2)])) if len(gs)>=2 else 0.0
    return sat/K*100, tight/K*100, len(gs), div


def run(n_targets, episodes, K, T, seed):
    targets=e37.sample_targets(n_targets,seed=seed)
    log.info(f"training TB-GFlowNet ({episodes} ep)…"); pol=train(targets,episodes,T,seed)
    rows=[]
    for ti,t in enumerate(targets):
        s,tt,ns,dv=sample(pol,t,K,T,seed*10000+ti)
        rows.append({"target":ti,"method":"gfn_tb","sat":s,"tight_sat":tt,"distinct":ns,"diversity":round(dv,3)})
        # random baseline
        gs=[]; sat=0; tight=0
        for k in range(K):
            Gd,res,c=GF._rand(t,seed*10000+ti*7+k); mx=float(np.max(np.abs(list(res.values()))))
            if mx<=1.0 and c: gs.append(Gd); sat+=1
            if mx<=0.5 and c: tight+=1
        dv=float(np.mean([G1.graph_distance(a,b) for a,b in itertools.combinations(gs,2)])) if len(gs)>=2 else 0.0
        rows.append({"target":ti,"method":"random","sat":100*sat/K,"tight_sat":100*tight/K,"distinct":len(gs),"diversity":round(dv,3)})
        if (ti+1)%10==0: log.info(f"  eval {ti+1}/{n_targets}")
    pd.DataFrame(rows).to_csv(R/f"exp_d3_4_raw_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d3_4_raw_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d3_4_raw.csv",index=False)
    log.info("\n"+"="*64); log.info(f"exp-d3-4 production GFlowNet (TB + learned backward) ({df['target'].nunique()} targets)"); log.info("="*64)
    summ=[]
    for m in ("gfn_tb","random"):
        s=df[df.method==m]; row={"method":m,"sat":round(s['sat'].mean(),1),"tight_sat":round(s['tight_sat'].mean(),1),
                                  "distinct":round(s['distinct'].mean(),2),"diversity":round(s['diversity'].mean(),3)}
        summ.append(row); log.info(f"  {m:<8} sat={row['sat']:5.1f}%  tight(f=.5)={row['tight_sat']:5.1f}%  distinct={row['distinct']:.2f}  div={row['diversity']:.3f}")
    pd.DataFrame(summ).to_csv(R/"exp_d3_4_summary.csv",index=False)
    log.info("  → 정식 backward가 prototype(exp_d1_7) 대비 오르고 random에 근접/우위(특히 다양성·tight)면 positive.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",type=int,default=40); ap.add_argument("--episodes",type=int,default=600)
    ap.add_argument("--K",type=int,default=8); ap.add_argument("--T",type=int,default=40); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke: a.targets=3; a.episodes=30; a.K=3; a.T=15
    log.info(f"device={DEV}"); run(a.targets,a.episodes,a.K,a.T,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
