"""
exp-d1-3 (direction1): DIVERSE feasible generation. For each target, generate K
graphs with guided-swap (different seeds/randomized candidate order) and measure
(i) per-target satisfaction rate and (ii) diversity = mean pairwise structural
distance among the satisfying graphs. The deterministic pipeline gives ~1 graph;
a sampler that yields MANY distinct feasible graphs at one target is the value
(statistical power for controlled experiments).
Usage:
    python direction1/exp_d1_3_diverse.py --smoke
    python direction1/exp_d1_3_diverse.py --targets 30 --K 8 --steps 60 --aggregate
"""
import argparse, glob, logging, sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
import numpy as np, pandas as pd
import d1_generate as G, d1_surrogates as S
import exp37_random300_learned_vs_fixed as e37, exp30_ablation as base
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d1-3")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True)

def run(n_targets, K, steps, seed):
    targets=e37.sample_targets(n_targets, seed=seed); rows=[]
    for ti,t in enumerate(targets):
        gs=[]; sats=0
        for k in range(K):
            Gd,res,c=G.guided_swap_generate(t, seed*10000+ti*100+k, steps=steps)
            ok=G.satisfied(res, connected=c)
            if ok: gs.append(Gd)
            sats+=ok
        # diversity among satisfying graphs
        if len(gs)>=2:
            div=float(np.mean([G.graph_distance(a,b) for a,b in itertools.combinations(gs,2)]))
        else: div=0.0
        rows.append({"target":ti,"K":K,"n_sat":sats,"sat_rate":round(100*sats/K,1),
                     "n_distinct_feasible":len(gs),"diversity":round(div,3)})
        if (ti+1)%10==0: log.info(f"  {ti+1}/{n_targets}")
    pd.DataFrame(rows).to_csv(R/f"exp_d1_3_raw_seed{seed}.csv",index=False); return

def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d1_3_raw_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d1_3_raw.csv",index=False)
    log.info("\n"+"="*56); log.info(f"exp-d1-3 diverse ({len(df)} targets)"); log.info("="*56)
    log.info(f"  mean sat_rate={df['sat_rate'].mean():.1f}%  mean distinct feasible/target={df['n_distinct_feasible'].mean():.1f}"
             f"  mean diversity={df['diversity'].mean():.3f}")
    pd.DataFrame([{"metric":"sat_rate","value":round(df['sat_rate'].mean(),1)},
                  {"metric":"distinct_feasible_per_target","value":round(df['n_distinct_feasible'].mean(),2)},
                  {"metric":"diversity","value":round(df['diversity'].mean(),3)}]).to_csv(R/"exp_d1_3_summary.csv",index=False)
    log.info("  saved exp_d1_3_{summary,raw}.csv")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",type=int,default=30); ap.add_argument("--K",type=int,default=8)
    ap.add_argument("--steps",type=int,default=60); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke: a.targets=2; a.K=3; a.steps=20
    log.info(f"device={S.DEV}"); run(a.targets,a.K,a.steps,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
