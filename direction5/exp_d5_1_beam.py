"""
exp-d5-1 (direction5, 260707_Greedy뛰어넘기 §3 STAGE-1): does multi-step SEARCH beat
greedy? We run a BEAM-SEARCH planner over swap sequences and compare its band
satisfaction to greedy(1-step) and random. This is the decisive sanity check: if the
beam planner (non-myopic) beats greedy, then "greedy is the ceiling" is only because
we lacked search — and learning should distill the beam expert (stage 2). If it does
NOT beat greedy, greedy is robust even against multi-step lookahead (also a strong result).

Beam planner: keep b partial-solution graphs; each step expand each by k_expand candidate
swaps (apply→worst-scaled-residual→revert), keep the top-b children (connectivity-
preserving), stop when any beam graph enters the band. Cost ≈ b×k_expand×T metric evals
per target (vs greedy's k×T) — expensive, so use modest targets.

Reuses direction4/d4_tightband (bands, sat_band, run_traj for random/greedy) + base.
Usage:
    python direction5/exp_d5_1_beam.py --smoke
    python direction5/exp_d5_1_beam.py --seeds 0 1 2 --targets 20 --b 4 --k-expand 6 --aggregate
"""
import argparse, glob, logging, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent/"direction4")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d5-1")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=base.KEYS; TOL=base.TOL
BANDS=["u1.0","u0.6","u0.4","u0.3"]   # informative moderate-tight set (u0.2/u0.1 all ≈0 per d4-6, expensive)


def worst_scaled(res, band):
    factors,_=band
    return float((np.abs(np.asarray(res,np.float32))/factors).max())


def beam_plan(spec, band, T, b, k_expand, seed):
    """Beam-search planner over swap sequences. Return True if any beam graph enters band."""
    env=base.SwapEnv(spec); G0,res0=env.reset(seed); G0=G0.copy(); n=G0.number_of_nodes()
    abl=base.Ablation("d5",k_pe=6,frac_bridge=0.5); random.seed(seed)
    if TB.sat_band(res0,band): return True
    beam=[(G0, worst_scaled(res0,band))]                 # (graph, score) low=better
    for t in range(T):
        children=[]
        for (G,_) in beam:
            cands,_=base.candidates_for(G,n,abl)
            if not cands: continue
            pool=cands if len(cands)<=k_expand else random.sample(cands,k_expand)
            for (a,bb,c,d) in pool:
                G.remove_edge(a,bb); G.remove_edge(c,d); G.add_edge(a,d); G.add_edge(c,bb)
                r=env.residuals(G); conn=nx.is_connected(G); sc=worst_scaled(r,band)
                if conn:
                    children.append((G.copy(), sc, bool(sc<=1.0)))
                G.remove_edge(a,d); G.remove_edge(c,bb); G.add_edge(a,bb); G.add_edge(c,d)
        if not children: break
        children.sort(key=lambda x:x[1])
        if children[0][2]: return True                   # best child satisfies band
        beam=[(gc,sc) for gc,sc,ok in children[:b]]
    return any(TB.sat_band(env.residuals(g),band) for g,_ in beam)


def run_seed(seed, n_targets, b, k_expand, T, greedy_k):
    out=R/f"exp_d5_1_seed{seed}.csv"
    if out.exists() and len(pd.read_csv(out))>=len(BANDS):
        log.info(f"[seed {seed}] done"); return
    cfg=d0.D0Config(); targets=e37.sample_targets(n_targets, seed=7000+seed)
    # random/greedy trajectories once per target (band-independent)
    rg=[]
    for ti,t in enumerate(targets):
        spec=base.make_spec(t); sd=50_000+seed*1000+ti
        rg.append((TB.run_traj("random",spec,cfg,sd), TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k)))
    rows=[]
    for bi,bname in enumerate(BANDS):
        band=TB.BAND_DEFS[bname]; rnd=grd=gw=bm=0
        for ti,t in enumerate(targets):
            spec=base.make_spec(t); sd=50_000+seed*1000+ti
            rnd+=TB.sat_traj(rg[ti][0],band); grd+=TB.sat_traj(rg[ti][1],band)
            gw+=beam_plan(spec,band,T,1,greedy_k,sd)      # greedy_worst: 1-step on SAME worst-scaled objective (b=1)
            bm+=beam_plan(spec,band,T,b,k_expand,sd)      # beam: depth-b search on worst-scaled
        nT=len(targets)
        rows.append({"seed":seed,"band":bname,"random":round(100*rnd/nT,1),
                     "greedy":round(100*grd/nT,1),"greedy_worst":round(100*gw/nT,1),"beam":round(100*bm/nT,1),
                     "beam_minus_greedy":round(100*(bm-grd)/nT,1),"beam_minus_gw":round(100*(bm-gw)/nT,1)})
        log.info(f"[seed {seed}] {bname}: rand={rows[-1]['random']} greedy(phi)={rows[-1]['greedy']} gr_worst={rows[-1]['greedy_worst']} beam={rows[-1]['beam']} (b-greedy={rows[-1]['beam_minus_greedy']:+}, b-gw={rows[-1]['beam_minus_gw']:+})")
        pd.DataFrame(rows).to_csv(out,index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d5_1_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d5_1_raw.csv",index=False)
    agg=df.groupby("band",sort=False)[["random","greedy","greedy_worst","beam","beam_minus_greedy","beam_minus_gw"]].mean().reindex(BANDS).round(1).reset_index()
    agg.to_csv(R/"exp_d5_1_summary.csv",index=False)
    log.info("\n"+"="*74); log.info(f"exp-d5-1 beam-search planner vs greedy ({df['seed'].nunique()} seeds)"); log.info("="*74)
    log.info(f"  {'band':<7}{'random':>8}{'greedy':>8}{'gr_worst':>9}{'beam':>8}{'b-greedy':>10}{'b-gw':>8}")
    for _,r in agg.iterrows():
        flag=" ★beam>greedy" if r['beam_minus_greedy']>1 else ""
        log.info(f"  {r['band']:<7}{r['random']:>8.1f}{r['greedy']:>8.1f}{r['greedy_worst']:>9.1f}{r['beam']:>8.1f}{r['beam_minus_greedy']:>+10.1f}{r['beam_minus_gw']:>+8.1f}{flag}")
    wins=(agg.beam_minus_greedy>1).sum()
    log.info(f"  ▶ beam>greedy band 수: {wins}/{len(agg)}  → beam이 greedy를 넘으면 '탐색이 상한 갱신, 학습은 탐색을 amortize'(stage2 진행).")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",type=int,nargs="+",default=[]); ap.add_argument("--targets",type=int,default=20)
    ap.add_argument("--b",type=int,default=4); ap.add_argument("--k-expand",type=int,default=6)
    ap.add_argument("--T",type=int,default=60); ap.add_argument("--greedy-k",type=int,default=8)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u1.0","u0.4","u0.2"]
        run_seed(0,3,3,4,12,4); aggregate(); return
    for s in a.seeds: run_seed(s,a.targets,a.b,a.k_expand,a.T,a.greedy_k)
    if a.aggregate: aggregate()
    if not a.seeds and not a.aggregate: ap.error("pass --seeds/--aggregate/--smoke")
if __name__=="__main__": main()
