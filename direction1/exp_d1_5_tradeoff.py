"""
exp-d1-5 (direction1): diversity-feasibility trade-off. Sweep the number of guided
swap steps; for each setting measure satisfaction rate and diversity (distinct
feasible graphs per target + pairwise distance). More steps -> more edits -> more
diversity but possibly lower satisfaction. Produces the trade-off curve that
quantifies how many DISTINCT feasible graphs we can get at one target.
Usage:
    python direction1/exp_d1_5_tradeoff.py --smoke
    python direction1/exp_d1_5_tradeoff.py --targets 30 --K 8 --aggregate
"""
import argparse, glob, logging, sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
import numpy as np, pandas as pd
import d1_generate as G, d1_surrogates as S
import exp37_random300_learned_vs_fixed as e37, exp30_ablation as base
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d1-5")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True)

def run(n_targets, K, steps_grid, seed):
    targets=e37.sample_targets(n_targets, seed=seed); rows=[]
    for steps in steps_grid:
        for ti,t in enumerate(targets):
            gs=[]; sats=0
            for k in range(K):
                Gd,res,c=G.guided_swap_generate(t, seed*10000+ti*100+k, steps=steps)
                if G.satisfied(res,connected=c): gs.append(Gd)
                sats+=G.satisfied(res,connected=c)
            div=float(np.mean([G.graph_distance(a,b) for a,b in itertools.combinations(gs,2)])) if len(gs)>=2 else 0.0
            rows.append({"steps":steps,"target":ti,"sat_rate":round(100*sats/K,1),
                         "distinct_feasible":len(gs),"diversity":round(div,3)})
        log.info(f"  steps={steps} done")
    pd.DataFrame(rows).to_csv(R/f"exp_d1_5_raw_seed{seed}.csv",index=False)

def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d1_5_raw_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d1_5_raw.csv",index=False)
    log.info("\n"+"="*56); log.info("exp-d1-5 diversity-feasibility trade-off"); log.info("="*56)
    summ=[]
    for steps,s in df.groupby("steps"):
        summ.append({"steps":int(steps),"sat_rate":round(s['sat_rate'].mean(),1),
                     "distinct_feasible":round(s['distinct_feasible'].mean(),2),"diversity":round(s['diversity'].mean(),3)})
        log.info(f"  steps={int(steps):3d}: sat={summ[-1]['sat_rate']:5.1f}%  distinct={summ[-1]['distinct_feasible']:.2f}  div={summ[-1]['diversity']:.3f}")
    pd.DataFrame(summ).to_csv(R/"exp_d1_5_summary.csv",index=False); log.info("  saved exp_d1_5_{summary,raw}.csv")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",type=int,default=30); ap.add_argument("--K",type=int,default=8)
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    grid=[10,20] if a.smoke else [0,20,40,80,150]
    if a.smoke: a.targets=2; a.K=3
    log.info(f"device={S.DEV}"); run(a.targets,a.K,grid,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
