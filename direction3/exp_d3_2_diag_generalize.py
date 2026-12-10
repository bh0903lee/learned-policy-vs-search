"""
exp-d3-2 (direction3, future-work #2): does the exp-d0-diag diagnostic GENERALIZE?
The claim we want for the paper: the landscape diagnostic (improving density rho,
horizon, Delta-predictability R^2) *predicts* whether random suffices -- not just in
our default task. So we run the diagnostic on several TASK VARIANTS and check that a
harder landscape (lower rho / higher R^2) goes with a larger greedy-over-random gap.

Task variants (all N=200 warm start, vary which constraints count + the band):
  base       : all 5 descriptors, band f=1.0
  subset_easy: only clustering + spectral_gap (the reliably-movable ones), f=1.0
  subset_hard: only modularity + assortativity (the sticky ones), f=1.0
  tight      : all 5 descriptors, band f=0.5 (optimization regime)

Per variant we report: rho_first, steps-to-band, Delta-predictability R^2, and the
random-vs-greedy satisfaction gap at that band. Then correlate (rho, R^2) with gap
across variants.

Usage:
    python direction3/exp_d3_2_diag_generalize.py --smoke
    python direction3/exp_d3_2_diag_generalize.py --targets 60 --seed 0 --aggregate
"""
import argparse, glob, logging, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
import exp30_ablation as base, d0_common as d0
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d3-2")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=base.KEYS; TOL=base.TOL
VARIANTS={
    "base":        (KEYS, 1.0),
    "subset_easy": (["clustering","spectral_gap"], 1.0),
    "subset_hard": (["modularity","assortativity"], 1.0),
    "tight":       (KEYS, 0.5),
}
T=50; CAP=12


def amax(G, tgt, keys):
    m=base.compute_metrics(G,keys); return max(abs(m[k]-tgt[k])/TOL[k] for k in keys)


def diag_variant(spec, tgt, seed, keys, band, T=T, CAP=CAP):
    abl=base.Ablation("d32",k_pe=6,frac_bridge=0.5); env=base.SwapEnv(spec)
    G,_=env.reset(seed); G=G.copy(); n=G.number_of_nodes(); random.seed(seed)
    rhos=[]; feats=[]; deltas=[]; sts=None; cur=amax(G,tgt,keys)
    for t in range(T):
        cands,_=base.candidates_for(G,n,abl)
        if not cands: break
        pool=cands if len(cands)<=CAP else random.sample(cands,CAP); imp=0; deg=dict(G.degree())
        for (a,b,c,d) in pool:
            base.apply_swap(G,(a,b,c,d)); e=amax(G,tgt,keys); base.apply_swap(G,(a,d,c,b))
            dl=e-cur; imp+=(dl<-1e-9)
            feats.append([deg[a],deg[b],deg[c],deg[d],deg[a]*deg[d]+deg[c]*deg[b]-deg[a]*deg[b]-deg[c]*deg[d]]); deltas.append(dl)
        rhos.append(imp/len(pool))
        base.apply_swap(G,cands[random.randrange(len(cands))]); cur=amax(G,tgt,keys)
        if sts is None and cur<=band: sts=t+1
    return rhos, feats, deltas, sts


def minmax(method, spec, tgt, seed, keys, greedy_k=8, T=T):
    abl=base.Ablation("d32",k_pe=6,frac_bridge=0.5); env=base.SwapEnv(spec)
    G,_=env.reset(seed); G=G.copy(); n=G.number_of_nodes(); best=amax(G,tgt,keys); random.seed(seed+1)
    for _ in range(T):
        cands,_=base.candidates_for(G,n,abl)
        if not cands: break
        if method=="random":
            idx=random.randrange(len(cands))
        else:
            pool=cands if greedy_k>=len(cands) else random.sample(cands,greedy_k); bi,bv=None,1e18
            for sw in pool:
                base.apply_swap(G,sw); e=amax(G,tgt,keys); base.apply_swap(G,(sw[0],sw[3],sw[2],sw[1]))
                if e<bv: bv,bi=e,sw
            idx=cands.index(bi)
        base.apply_swap(G,cands[idx])
        import networkx as nx
        if nx.is_connected(G): best=min(best,amax(G,tgt,keys))
    return best


def run(n_targets, seed, Tsteps=T, cap=CAP):
    targets=d0.sample_targets(n_targets,seed=40_000+seed); rows=[]
    for vname,(keys,band) in VARIANTS.items():
        allF=[]; allD=[]; rf=[]; stsl=[]; rnd=[]; grd=[]
        for ti,t in enumerate(targets):
            spec=base.make_spec(t); sd=1_600_000+seed*1000+ti
            rhos,feats,deltas,sts=diag_variant(spec,t,sd,keys,band,T=Tsteps,CAP=cap)
            allF+=feats; allD+=deltas; rf.append(rhos[0] if rhos else np.nan); stsl.append(sts if sts else Tsteps+1)
            rnd.append(int(minmax("random",spec,t,sd,keys,T=Tsteps)<=band)); grd.append(int(minmax("greedy",spec,t,sd,keys,T=Tsteps)<=band))
        r2=np.nan
        if len(allF)>50:
            r2=round(float(LinearRegression().fit(np.asarray(allF),np.asarray(allD)).score(np.asarray(allF),np.asarray(allD))),3)
        rows.append({"variant":vname,"rho_first":round(np.nanmean(rf),3),"steps_median":float(np.median(stsl)),
                     "deltapred_r2":r2,"random_sat":round(100*np.mean(rnd),1),"greedy_sat":round(100*np.mean(grd),1),
                     "greedy_minus_random":round(100*(np.mean(grd)-np.mean(rnd)),1)})
        log.info(f"  [{vname}] rho1={rows[-1]['rho_first']} R2={r2} gap={rows[-1]['greedy_minus_random']}")
    pd.DataFrame(rows).to_csv(R/f"exp_d3_2_raw_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d3_2_raw_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
    agg=df.groupby("variant",sort=False).mean(numeric_only=True).round(3).reset_index()
    agg.to_csv(R/"exp_d3_2_summary.csv",index=False); df.to_csv(R/"exp_d3_2_raw.csv",index=False)
    log.info("\n"+"="*72); log.info(f"exp-d3-2 diagnostic generalization ({df['variant'].nunique()} variants)"); log.info("="*72)
    log.info(f"  {'variant':<12}{'rho1':>7}{'steps':>7}{'R2':>7}{'rnd':>7}{'grd':>7}{'gap':>7}")
    for _,r in agg.iterrows():
        log.info(f"  {r['variant']:<12}{r['rho_first']:>7.2f}{r['steps_median']:>7.1f}{r['deltapred_r2']:>7.3f}{r['random_sat']:>7.1f}{r['greedy_sat']:>7.1f}{r['greedy_minus_random']:>7.1f}")
    if len(agg)>=3:
        from scipy.stats import pearsonr
        c1=pearsonr(agg.rho_first,agg.greedy_minus_random)[0]; c2=pearsonr(agg.deltapred_r2,agg.greedy_minus_random)[0]
        log.info(f"  corr(rho_first, gap)={c1:.2f}  corr(R2, gap)={c2:.2f}  (음/양의 상관이면 진단이 gap 예측)")
    log.info("  → 진단(rho낮음/R2높음)이 큰 greedy-random gap과 함께 가면 diag가 태스크 넘어 일반화.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",type=int,default=60); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--T",type=int,default=T); ap.add_argument("--cap",type=int,default=CAP)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke: a.targets=2; a.T=5; a.cap=5
    run(a.targets,a.seed,Tsteps=a.T,cap=a.cap)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
