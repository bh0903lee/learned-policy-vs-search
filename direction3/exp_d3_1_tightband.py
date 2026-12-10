"""
exp-d3-1 (direction3, future-work #1): does LEARNING gain over random in the
TIGHT-band regime? exp-d2-band showed greedy dominates random when the band is
tight; exp-d0-diag says the wide-band regime has no learning headroom. Prediction:
in the tight-band regime headroom appears, so a policy trained to *minimize the
worst residual* (dense shaping) should beat random and approach greedy.

Setup: goal-conditioned policy (reuse exp_d1_7 GFN) trained with reward
exp(-beta*maxerr) where maxerr = max_k|exact-target|/tol (NO early stop at f=1, so
it keeps optimizing into the tight region). Evaluate satisfaction at band factors
f in {0.4,0.6,0.8,1.0} for random / greedy / learned, plus the achieved max-error.

Also reports a diag-at-tight-band probe: horizon to reach max-err<=f and improving
density near the tight target (does the landscape get harder as f shrinks?).

Usage:
    python direction3/exp_d3_1_tightband.py --smoke
    python direction3/exp_d3_1_tightband.py --targets 40 --episodes 400 --seed 0 --aggregate
"""
import argparse, glob, logging, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction1"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction2")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import exp_d1_7_gflownet as GF
import exp_d2_band as BAND
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d3-1")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=base.KEYS; TOL=base.TOL; DEV=d0.DEV
BANDS=[0.4,0.6,0.8,1.0]


def maxerr(G,tgt):
    m=base.compute_metrics(G,KEYS); return max(abs(m[k]-tgt[k])/TOL[k] for k in KEYS)


def rollout_tight(pol, spec, tgt, seed, goal, T, beta, sample=True):
    """Minimize worst residual over T swaps (no early stop). Return best max-err + logpf."""
    abl=base.Ablation("d31",k_pe=6,frac_bridge=0.5); env=base.SwapEnv(spec)
    G,_=env.reset(seed); G=G.copy(); n=G.number_of_nodes()
    gt=torch.tensor(goal,device=DEV); logpf=[]; best=maxerr(G,tgt) if nx.is_connected(G) else 1e9
    for t in range(T):
        cands,_=base.candidates_for(G,n,abl); cands=GF.conn_preserving(G,cands)
        if not cands: break
        X=torch.tensor(base.node_features_pe(G,n,6,sign_flip=False,pe=None),device=DEV); An=d0.norm_adj_dev(G,n)
        h=pol.enc(An,X); res=torch.tensor(env.residuals(G),device=DEV)
        sc,st=pol.forward_logits(h,torch.tensor(cands,device=DEV).long(),res,gt)
        logits=torch.cat([sc,st.reshape(1)]); dist=torch.distributions.Categorical(logits=logits)
        idx=dist.sample() if sample else logits.argmax(); logpf.append(dist.log_prob(idx))
        if int(idx.item())==len(cands): break            # STOP
        base.apply_swap(G,cands[int(idx.item())])
        if nx.is_connected(G): best=min(best,maxerr(G,tgt))
    Rterm=float(np.exp(-beta*best))+1e-4
    return best, torch.stack(logpf) if logpf else torch.zeros(1,device=DEV), Rterm


def train_tight(targets, episodes, T, seed):
    pol=GF.GFN(4+6).to(DEV); opt=torch.optim.Adam(pol.parameters(),lr=1e-3)
    specs=[base.make_spec(t) for t in targets]
    for ep in range(episodes):
        ti=ep%len(targets); goal=np.array([targets[ti][k] for k in KEYS],np.float32)
        beta=2.0+6.0*ep/max(episodes-1,1)
        best,logpf,Rterm=rollout_tight(pol,specs[ti],targets[ti],seed*1000+ti,goal,T,beta)
        tb=(pol.logZ+logpf.sum()-np.log(Rterm))**2
        opt.zero_grad(); tb.backward(); opt.step()
        if ep%100==0: log.info(f"  [tight] ep{ep} logZ={float(pol.logZ):.2f} best_maxerr={best:.3f}")
    return pol


def learned_maxerr(pol, spec, tgt, seed, T):
    goal=np.array([tgt[k] for k in KEYS],np.float32)
    with torch.no_grad():
        best,_,_=rollout_tight(pol,spec,tgt,seed,goal,T,8.0,sample=False)
    return best


def run(n_targets, episodes, T, seed):
    targets=e37.sample_targets(n_targets,seed=seed)
    log.info(f"training tight-band policy ({episodes} ep)…"); pol=train_tight(targets,episodes,T,seed)
    rows=[]
    for ti,t in enumerate(targets):
        spec=base.make_spec(t)
        errs={"random":BAND.run_min("random",spec,t,seed*7000+ti,T,None),
              "greedy":BAND.run_min("greedy",spec,t,seed*7000+ti,T,8),
              "learned":learned_maxerr(pol,spec,t,seed*7000+ti,T)}
        row={"target":ti}
        for m,e in errs.items():
            row[f"{m}_maxerr"]=round(e,3)
            for f in BANDS: row[f"{m}_sat_{f}"]=int(e<=f)
        rows.append(row)
        if (ti+1)%10==0: log.info(f"  eval {ti+1}/{n_targets}")
    pd.DataFrame(rows).to_csv(R/f"exp_d3_1_raw_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d3_1_raw_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d3_1_raw.csv",index=False)
    log.info("\n"+"="*64); log.info(f"exp-d3-1 tight-band: satisfaction (%) by band ({len(df)} targets)"); log.info("="*64)
    log.info("  band " + "".join(f"{m:>10}" for m in ("random","greedy","learned")))
    out=[]
    for f in BANDS:
        v={m:100*df[f"{m}_sat_{f}"].mean() for m in ("random","greedy","learned")}
        out.append({"band":f,**{f"{m}_sat":round(v[m],1) for m in v},
                    "learned_minus_random":round(v["learned"]-v["random"],1),
                    "greedy_minus_random":round(v["greedy"]-v["random"],1)})
        log.info(f"  {f:<4} "+"".join(f"{v[m]:>9.1f} " for m in ("random","greedy","learned")))
    pd.DataFrame(out).to_csv(R/"exp_d3_1_summary.csv",index=False)
    log.info("  achieved max-err: "+", ".join(f"{m}={df[f'{m}_maxerr'].mean():.2f}" for m in ("random","greedy","learned")))
    log.info("  → 좁은 band(f=0.4)서 learned>random이면 diag 예측대로 '좁은 band에 학습 headroom' 입증.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",type=int,default=40); ap.add_argument("--episodes",type=int,default=400)
    ap.add_argument("--T",type=int,default=50); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke: a.targets=3; a.episodes=20; a.T=15
    log.info(f"device={DEV}"); run(a.targets,a.episodes,a.T,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
