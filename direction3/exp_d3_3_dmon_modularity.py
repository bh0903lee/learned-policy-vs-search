"""
exp-d3-3 (direction3, future-work #3): a DMoN-style differentiable modularity
surrogate. The spectral 2-split surrogate (d2_surrogates.modularity_spectral) only
reached spearman~0.41 vs Louvain, because Louvain finds a K-WAY partition while a
2-split cannot. DMoN (Tsitsulin+ 2023) learns a soft K-way assignment
S in R^{n x K} (row-softmax) and maximizes soft modularity with a collapse
regularizer -- the correct object.

Soft modularity:  Q_soft(A,S) = 1/2m * tr(S^T B S),  B = A - d d^T / 2m
Collapse reg:     (sqrt(K)/n)*||sum_i S_i||_2 - 1   (pushes away from trivial 1-cluster)

Validation: for each sample graph optimize S (a few hundred Adam steps) to maximize
Q_soft; the optimized Q_soft is the DMoN estimate. Correlate with true Louvain Q
across graphs (pearson/spearman), vs the spectral-2-split baseline.

Usage:
    python direction3/exp_d3_3_dmon_modularity.py --smoke
    python direction3/exp_d3_3_dmon_modularity.py --graphs 60 --K 8 --iters 300 --seed 0 --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent/"direction1")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction2"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch
from scipy.stats import pearsonr, spearmanr
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37
import d1_generate as G1, d1_surrogates as S1, d2_surrogates as S2
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d3-3")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV=S1.DEV


def dmon_modularity(A, S):
    """Soft K-way modularity of assignment S (row-stochastic)."""
    d=A.sum(1); m=A.sum()/2.0
    StA=S.t()@A; StAS=(StA*S.t()).sum()          # tr(S^T A S)
    Std=S.t()@d                                  # (K,)
    return (StAS-(Std*Std).sum()/(2.0*m))/(2.0*m)


def dmon_estimate(G, n, K, iters, seed):
    A=S2.to_soft_adj(G,n).to(DEV).float(); torch.manual_seed(seed)
    logits=torch.randn(n,K,device=DEV,requires_grad=True)
    opt=torch.optim.Adam([logits],lr=0.05)
    sk=float(np.sqrt(K))
    for _ in range(iters):
        S=torch.softmax(logits,dim=1)
        q=dmon_modularity(A,S)
        collapse=sk/n*torch.linalg.norm(S.sum(0))-1.0   # DMoN collapse reg
        loss=-q+0.7*collapse
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        S=torch.softmax(logits,dim=1); q=float(dmon_modularity(A,S))
        hard_k=int(torch.argmax(S,1).unique().numel())
    return q, hard_k


def run(n_graphs, K, iters, seed):
    targets=e37.sample_targets(n_graphs,seed=seed); rows=[]
    for gi,t in enumerate(targets):
        G=G1._largest_cc(G1.warm_start_graph(t,seed*1000+gi)); n=G.number_of_nodes()
        q_true=base.compute_metrics(G,["modularity"])["modularity"]
        q_spec=float(S2.modularity_spectral(S2.to_soft_adj(G,n).to(DEV)))
        q_dmon,hk=dmon_estimate(G,n,K,iters,seed*13+gi)
        rows.append({"graph":gi,"q_true":round(q_true,4),"q_spectral":round(q_spec,4),
                     "q_dmon":round(q_dmon,4),"dmon_clusters":hk})
        if (gi+1)%15==0: log.info(f"  {gi+1}/{n_graphs}  q_true={q_true:.3f} q_dmon={q_dmon:.3f} (K*={hk})")
    pd.DataFrame(rows).to_csv(R/f"exp_d3_3_raw_seed{seed}.csv",index=False)


def _corr(x,y):
    x,y=np.asarray(x),np.asarray(y)
    return round(float(pearsonr(x,y)[0]),3), round(float(spearmanr(x,y)[0]),3)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d3_3_raw_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d3_3_raw.csv",index=False)
    ps,ss=_corr(df.q_dmon,df.q_true); pp,sp=_corr(df.q_spectral,df.q_true)
    log.info("\n"+"="*60); log.info(f"exp-d3-3 DMoN modularity surrogate ({len(df)} graphs)"); log.info("="*60)
    log.info(f"  spectral 2-split  vs Louvain: pearson={pp}  spearman={sp}")
    log.info(f"  DMoN K-way        vs Louvain: pearson={ps}  spearman={ss}")
    log.info(f"  DMoN clusters used (mean K*): {df.dmon_clusters.mean():.1f}  |  Louvain Q range [{df.q_true.min():.2f},{df.q_true.max():.2f}]")
    log.info("  → DMoN spearman이 0.41(스펙트럴)보다 크게 오르면 modularity surrogate 해결.")
    pd.DataFrame([{"surrogate":"spectral_2split","pearson":pp,"spearman":sp},
                  {"surrogate":"dmon_kway","pearson":ps,"spearman":ss}]).to_csv(R/"exp_d3_3_summary.csv",index=False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--graphs",type=int,default=60); ap.add_argument("--K",type=int,default=8)
    ap.add_argument("--iters",type=int,default=300); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke: a.graphs=6; a.iters=100
    log.info(f"device={DEV}"); run(a.graphs,a.K,a.iters,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
