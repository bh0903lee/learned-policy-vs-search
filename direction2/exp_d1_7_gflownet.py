"""
exp-d1-7 (direction2, 260704 §B.2): minimal goal-conditioned GFlowNet PROTOTYPE for
diverse feasible graph generation (verifies the idea + the reward design of part 3).

Sampler: from the deterministic warm start, take up to T degree-preserving swaps or
STOP. Forward policy P_F scores candidates (+ stop) with a small GNN conditioned on
the target vector. Trained by a Trajectory-Balance-style objective toward sampling
graphs in proportion to a TEMPERED FEASIBILITY reward R = exp(-beta*max_k|rho_k|),
with beta annealed and connectivity enforced as an ACTION constraint (disconnecting
swaps are filtered out -- part-3 recommendation). NOTE: this is a minimal prototype
(uniform backward approximation) to (a) verify the pipeline runs and (b) enable the
reward-design study; a production GFlowNet needs a proper backward policy.

Compares GFlowNet samples vs random on satisfaction + diversity, and two reward
variants (max vs mean; beta fixed vs annealed).

Usage:
    python direction2/exp_d1_7_gflownet.py --smoke
    python direction2/exp_d1_7_gflownet.py --targets 40 --episodes 300 --K 8 --aggregate
"""
import argparse, glob, logging, random, sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction1"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch, torch.nn as nn, torch.nn.functional as Fnn
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37
import d0_common as d0, d1_generate as G1
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d1-7")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=base.KEYS; TOL=base.TOL; DEV=d0.DEV


class GFN(nn.Module):
    """Forward policy over candidate swaps + STOP, goal-conditioned; learnable logZ."""
    def __init__(self, in_dim, emb=32):
        super().__init__()
        self.w1=nn.Linear(in_dim,emb); self.w2=nn.Linear(emb,emb)
        self.score=nn.Sequential(nn.Linear(4*emb+5+5,64),nn.ReLU(),nn.Linear(64,1))  # +res(5)+goal(5)
        self.stop=nn.Sequential(nn.Linear(emb+5+5,32),nn.ReLU(),nn.Linear(32,1))
        self.logZ=nn.Parameter(torch.zeros(1))
    def enc(self,An,X): h=Fnn.relu(self.w1(An@X)); return Fnn.relu(self.w2(An@h))
    def forward_logits(self,h,cand,res,goal):
        e=h[cand].reshape(cand.shape[0],-1); r=res.unsqueeze(0).expand(e.shape[0],-1); g=goal.unsqueeze(0).expand(e.shape[0],-1)
        sc=self.score(torch.cat([e,r,g],1)).squeeze(1)
        st=self.stop(torch.cat([h.mean(0),res,goal],0)).squeeze()
        return sc, st


def reward(res, connected, beta, mode="max"):
    if not connected: return 1e-4
    v = float(np.max(np.abs(res))) if mode=="max" else float(np.mean(np.abs(res)))
    return float(np.exp(-beta*v)) + 1e-4


def conn_preserving(G, cands):
    out=[]
    for (a,b,c,d) in cands:
        G.remove_edge(a,b); G.remove_edge(c,d); G.add_edge(a,d); G.add_edge(c,b)
        ok=nx.is_connected(G); G.remove_edge(a,d); G.remove_edge(c,b); G.add_edge(a,b); G.add_edge(c,d)
        if ok: out.append((a,b,c,d))
    return out


def rollout(pol, env, seed, goal, T, beta, mode, sample=True):
    G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes(); abl=base.Ablation("d17",k_pe=6,frac_bridge=0.5)
    gt=torch.tensor(goal,device=DEV); logpf=[]
    for t in range(T):
        cands,pe=base.candidates_for(G,n,abl); cands=conn_preserving(G,cands)
        X=torch.tensor(base.node_features_pe(G,n,6,sign_flip=False,pe=None),device=DEV); An=d0.norm_adj_dev(G,n)
        h=pol.enc(An,X); rest=torch.tensor(res,device=DEV)
        if not cands:
            break
        sc,st=pol.forward_logits(h,torch.tensor(cands,device=DEV).long(),rest,gt)
        logits=torch.cat([sc,st.reshape(1)]); dist=torch.distributions.Categorical(logits=logits)
        idx=dist.sample() if sample else logits.argmax()
        logpf.append(dist.log_prob(idx))
        if int(idx.item())==len(cands):   # STOP
            break
        base.apply_swap(G,cands[int(idx.item())]); res=env.residuals(G)
        if np.all(np.abs(res)<=1.0):      # feasible -> stop
            break
    Rterm=reward(res, nx.is_connected(G), beta, mode)
    return G,res,torch.stack(logpf) if logpf else torch.zeros(1,device=DEV),Rterm


def train(targets, episodes, T, mode, anneal, seed):
    pol=GFN(4+6).to(DEV); opt=torch.optim.Adam(pol.parameters(),lr=1e-3)
    envs=[base.SwapEnv(base.make_spec(t)) for t in targets]
    for i,env in enumerate(envs): env._start(seed*1000+i)
    for ep in range(episodes):
        ti=ep%len(targets); goal=np.array([targets[ti][k] for k in KEYS],np.float32)
        beta=(2.0+6.0*ep/max(episodes-1,1)) if anneal else 5.0
        G,res,logpf,Rterm=rollout(pol,envs[ti],seed*1000+ti,goal,T,beta,mode)
        # trajectory-balance (uniform backward approx): (logZ + sum logPF - log R)^2
        tb=(pol.logZ + logpf.sum() - np.log(Rterm))**2
        opt.zero_grad(); tb.backward(); opt.step()
        if ep%100==0: log.info(f"  [gfn {mode} anneal={anneal}] ep{ep} logZ={float(pol.logZ):.2f} R={Rterm:.3f}")
    return pol


def sample_graphs(pol, target, K, T, seed):
    env=base.SwapEnv(base.make_spec(target)); goal=np.array([target[k] for k in KEYS],np.float32)
    gs=[]; sats=0
    for k in range(K):
        with torch.no_grad():
            G,res,_,_=rollout(pol,env,seed*100+k,goal,T,8.0,"max",sample=True)
        ok=bool(np.all(np.abs(res)<=1.0) and nx.is_connected(G))
        if ok: gs.append(G)
        sats+=ok
    return sats/K*100, gs


def run(n_targets, episodes, K, T, seed):
    targets=e37.sample_targets(n_targets,seed=seed); rows=[]
    for mode,anneal,name in [("max",True,"gfn_max_anneal"),("mean",False,"gfn_mean_fixed")]:
        pol=train(targets, episodes, T, mode, anneal, seed)
        for ti,t in enumerate(targets):
            sat,gs=sample_graphs(pol,t,K,T,seed*10000+ti)
            div=float(np.mean([G1.graph_distance(a,b) for a,b in itertools.combinations(gs,2)])) if len(gs)>=2 else 0.0
            rows.append({"target":ti,"method":name,"sat_rate":round(sat,1),"distinct":len(gs),"diversity":round(div,3)})
    # random baseline
    for ti,t in enumerate(targets):
        gs=[]; sats=0
        for k in range(K):
            Gd,res,c=_rand(t,seed*10000+ti*7+k)
            if G1.satisfied(res,connected=c): gs.append(Gd); sats+=1
        div=float(np.mean([G1.graph_distance(a,b) for a,b in itertools.combinations(gs,2)])) if len(gs)>=2 else 0.0
        rows.append({"target":ti,"method":"random","sat_rate":round(100*sats/K,1),"distinct":len(gs),"diversity":round(div,3)})
    pd.DataFrame(rows).to_csv(R/f"exp_d1_7_raw_seed{seed}.csv",index=False)


def _rand(t,seed):
    abl=base.Ablation("r",learned=False,frac_bridge=0.0); env=base.SwapEnv(base.make_spec(t))
    Gg,res=env.reset(seed); Gg=Gg.copy(); n=Gg.number_of_nodes(); random.seed(seed)
    for _ in range(base.T_SWAPS):
        cands,_=base.candidates_for(Gg,n,abl)
        if not cands: break
        base.apply_swap(Gg,cands[random.randrange(len(cands))]); res=env.residuals(Gg)
        if np.all(np.abs(res)<=1.0): break
    m=base.compute_metrics(Gg,KEYS); return Gg,{k:(m[k]-t[k])/TOL[k] for k in KEYS},bool(nx.is_connected(Gg))


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d1_7_raw_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d1_7_raw.csv",index=False)
    log.info("\n"+"="*56); log.info(f"exp-d1-7 GFlowNet prototype ({df['target'].nunique()} targets)"); log.info("="*56)
    summ=[]
    for meth in df['method'].unique():
        s=df[df.method==meth]; summ.append({"method":meth,"sat_rate":round(s['sat_rate'].mean(),1),"distinct":round(s['distinct'].mean(),2),"diversity":round(s['diversity'].mean(),3)})
        log.info(f"  {meth:<16} sat={summ[-1]['sat_rate']:5.1f}%  distinct={summ[-1]['distinct']:.2f}  div={summ[-1]['diversity']:.3f}")
    pd.DataFrame(summ).to_csv(R/"exp_d1_7_summary.csv",index=False)
    log.info("  → GFlowNet이 random 대비 다양성/커버리지 우위면 positive. (프로토타입: 보상설계 A/B 확인.)")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",type=int,default=40); ap.add_argument("--episodes",type=int,default=300)
    ap.add_argument("--K",type=int,default=8); ap.add_argument("--T",type=int,default=40); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke: a.targets=2; a.episodes=20; a.K=3; a.T=15
    log.info(f"device={DEV}"); run(a.targets,a.episodes,a.K,a.T,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
