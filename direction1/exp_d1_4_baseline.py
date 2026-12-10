"""
exp-d1-4 (direction1): head-to-head on the SAME targets.
Internal baselines we can run offline:
  fixed   : deterministic CHDGN n_passes=5 (1 graph/target; ~0 diversity)
  random  : warm start + random swaps + early stop (exp35's method)
  guided  : gradient-guided swap generation (this work)
Metric: five-constraint satisfaction (connectivity-gated) + diversity (distinct
feasible graphs per target). External SOTA (GDSS/DiGress/ConStruct/PRODIGY/NGG)
need their own repos+GPU; this file leaves a documented hook (see run_external())
but does not depend on them (uv env has torch; PyG needed for some -> `uv sync`).
Usage:
    python direction1/exp_d1_4_baseline.py --smoke
    python direction1/exp_d1_4_baseline.py --targets 40 --K 6 --aggregate
"""
import argparse, glob, logging, random, sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
import numpy as np, pandas as pd, networkx as nx
import d1_generate as G, d1_surrogates as S
import exp37_random300_learned_vs_fixed as e37, exp30_ablation as base
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d1-4")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=base.KEYS

def _fixed_graph(t, seed):
    random.seed(seed); np.random.seed(seed)
    return base.CHDGN(base.make_spec(t), n_passes=5, verbose=False, stage_configs=base.STAGE_CFG).generate()

def _random_swap_graph(t, seed):
    abl=base.Ablation("r", learned=False, frac_bridge=0.0)
    env=base.SwapEnv(base.make_spec(t)); Gg,res=env.reset(seed); Gg=Gg.copy(); n=Gg.number_of_nodes()
    for _ in range(base.T_SWAPS):
        cands,_=base.candidates_for(Gg,n,abl)
        if not cands: break
        base.apply_swap(Gg,cands[random.randrange(len(cands))]); res=env.residuals(Gg)
        if np.all(np.abs(res)<=1.0): break
    m=base.compute_metrics(Gg,KEYS); return Gg,{k:(m[k]-t[k])/base.TOL[k] for k in KEYS},bool(nx.is_connected(Gg))

def run(n_targets, K, steps, seed):
    targets=e37.sample_targets(n_targets, seed=seed); rows=[]
    for ti,t in enumerate(targets):
        for method in ("fixed","random","guided"):
            gs=[]; sats=0
            reps = 1 if method=="fixed" else K   # fixed is deterministic-ish
            for k in range(reps):
                sd=seed*10000+ti*100+k
                if method=="fixed": Gd=_fixed_graph(t,sd); m=base.compute_metrics(Gd,KEYS); res={kk:(m[kk]-t[kk])/base.TOL[kk] for kk in KEYS}; c=nx.is_connected(Gd)
                elif method=="random": Gd,res,c=_random_swap_graph(t,sd)
                else: Gd,res,c=G.guided_swap_generate(t,sd,steps=steps)
                ok=G.satisfied(res,connected=c)
                if ok: gs.append(Gd)
                sats+=ok
            div=float(np.mean([G.graph_distance(a,b) for a,b in itertools.combinations(gs,2)])) if len(gs)>=2 else 0.0
            rows.append({"target":ti,"method":method,"reps":reps,"sat_rate":round(100*sats/reps,1),
                         "distinct_feasible":len(gs),"diversity":round(div,3)})
        if (ti+1)%10==0: log.info(f"  {ti+1}/{n_targets}")
    pd.DataFrame(rows).to_csv(R/f"exp_d1_4_raw_seed{seed}.csv",index=False)

def run_external():
    """Hook for external SOTA baselines (GDSS/DiGress/ConStruct/PRODIGY/NGG).
    Requires their repos + `uv sync` (torch-geometric). Not run offline here."""
    raise NotImplementedError("external baselines: set up repos + uv sync, then wire here")

def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d1_4_raw_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d1_4_raw.csv",index=False)
    log.info("\n"+"="*56); log.info(f"exp-d1-4 baseline ({df['target'].nunique()} targets)"); log.info("="*56)
    summ=[]
    for meth in ("fixed","random","guided"):
        s=df[df.method==meth]; summ.append({"method":meth,"sat_rate":round(s['sat_rate'].mean(),1),
            "distinct_feasible":round(s['distinct_feasible'].mean(),2),"diversity":round(s['diversity'].mean(),3)})
        log.info(f"  {meth:<8} sat={summ[-1]['sat_rate']:5.1f}%  distinct_feasible={summ[-1]['distinct_feasible']:.2f}  diversity={summ[-1]['diversity']:.3f}")
    pd.DataFrame(summ).to_csv(R/"exp_d1_4_summary.csv",index=False); log.info("  saved exp_d1_4_{summary,raw}.csv")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",type=int,default=40); ap.add_argument("--K",type=int,default=6)
    ap.add_argument("--steps",type=int,default=60); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke: a.targets=2; a.K=3; a.steps=20
    log.info(f"device={S.DEV}"); run(a.targets,a.K,a.steps,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
