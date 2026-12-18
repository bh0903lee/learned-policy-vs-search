import argparse, glob, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction1")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, exp_d5_1_beam as B, d1_surrogates as d1s, d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d5-5")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV=d1s.DEV
BANDS=["u0.6","u0.4","u0.3"]; KEYS=base.KEYS; TOL=base.TOL
U12=["u1.0","u0.8","u0.6","u0.5","u0.45","u0.4","u0.35","u0.3","u0.25","u0.2","u0.15","u0.1"]

SUR_FNS=[d1s.clustering_soft, d1s.apl_soft, d1s.modularity_soft, d1s.lambda2_soft, d1s.assortativity_soft]


def sur_metrics(A):
    out=[]
    for fn in SUR_FNS:
        try: out.append(float(fn(A)))
        except Exception: out.append(float("nan"))
    return np.array(out, np.float64)


def calibrate(seeds, n_graphs, greedy_k):
    Ss=[]; Ts=[]
    targets=e37.sample_targets(max(6,n_graphs//6), seed=321)
    per=max(1, n_graphs//len(targets))
    for ti,t in enumerate(targets):
        spec=base.make_spec(t); env=base.SwapEnv(spec, forward_sweep=True)
        G,_=env.reset(4000+ti); G=G.copy(); n=G.number_of_nodes(); abl=base.Ablation("d5",k_pe=6,frac_bridge=0.5)
        rr=random.Random(900+ti)
        for st in range(per):
            m=base.compute_metrics(G,KEYS); Ts.append([m[k] for k in KEYS])
            A=d1s.to_soft_adj(G,n); Ss.append(sur_metrics(A))
            cands,_=base.candidates_for(G,n,abl)
            if not cands: break
            base.apply_swap(G, rr.choice(cands))
    S=np.array(Ss); T=np.array(Ts); a=np.ones(5); b=np.zeros(5); r2=np.zeros(5)
    for k in range(5):
        x=S[:,k]; y=T[:,k]; ok=np.isfinite(x)&np.isfinite(y)
        if ok.sum()>=5 and np.std(x[ok])>1e-9:
            A1=np.polyfit(x[ok],y[ok],1); a[k],b[k]=A1[0],A1[1]
            pred=a[k]*x[ok]+b[k]; ss=((y[ok]-pred)**2).sum(); st=((y[ok]-y[ok].mean())**2).sum()+1e-12
            r2[k]=1-ss/st
        else:
            a[k]=1.0; b[k]=float(np.nanmean(y-x)) if ok.any() else 0.0; r2[k]=0.0
    return a,b,r2


def sur_worst(A, cal, targets, factors):
    a,b=cal; sm=sur_metrics(A); cm=a*sm+b
    res=np.array([(cm[i]-targets[KEYS[i]])/TOL[KEYS[i]] for i in range(5)], np.float64)
    if not np.all(np.isfinite(res)): return 1e6
    return float((np.abs(res)/factors).max())


def adj_tensor(G, n):
    return d1s.to_soft_adj(G, n)


def sur_beam_action(G, n, cal, targets, factors, depth, width, k_expand, abl, rr):
    A0=adj_tensor(G,n)
    beam=[(G.copy(), A0, sur_worst(A0,cal,targets,factors), None)]
    best=(beam[0][2], None)
    for t in range(depth):
        children=[]
        for (Gc,Ac,_,first) in beam:
            cands,_=base.candidates_for(Gc,n,abl)
            if not cands: continue
            pool=cands if len(cands)<=k_expand else rr.sample(cands,k_expand)
            for sw in pool:
                a_,bb,c_,d_=sw
                Gc.remove_edge(a_,bb); Gc.remove_edge(c_,d_); Gc.add_edge(a_,d_); Gc.add_edge(c_,bb)
                conn=nx.is_connected(Gc)
                if conn:
                    An=Ac.clone()
                    for (u,v) in [(a_,bb),(c_,d_)]: An[u,v]=0.0; An[v,u]=0.0
                    for (u,v) in [(a_,d_),(c_,bb)]: An[u,v]=1.0; An[v,u]=1.0
                    sc=sur_worst(An,cal,targets,factors)
                    children.append((Gc.copy(), An, sc, first if first is not None else sw))
                Gc.remove_edge(a_,d_); Gc.remove_edge(c_,bb); Gc.add_edge(a_,bb); Gc.add_edge(c_,d_)
        if not children: break
        children.sort(key=lambda x:x[2])
        if children[0][2]<best[0]: best=(children[0][2], children[0][3])
        beam=children[:width]
    return best[1]


def run_sur_traj(spec, cfg, seed, band, cal, depth, width, k_expand, greedy_k):
    factors=band[0]; env=base.SwapEnv(spec, forward_sweep=True); G,res=env.reset(seed); G=G.copy()
    n=G.number_of_nodes(); abl=cfg.cand_cfg(); rr=random.Random(seed*29); traj=[res.copy()]
    for t in range(cfg.T):
        if B.worst_scaled(res,band)<=1.0: break
        cands,_=base.candidates_for(G,n,abl)
        if not cands: break
        sw=sur_beam_action(G,n,cal,env.targets,factors,depth,width,k_expand,abl,rr)
        if sw is None: sw=rr.choice(cands)
        base.apply_swap(G,sw); res=env.residuals(G); traj.append(res.copy())
    return traj


def run(seed, eval_targets, depth, width, k_expand, greedy_k, calib_graphs, tag=""):
    pfx=f"{tag}_" if tag else ""
    p=R/f"exp_d5_5_{pfx}seed{seed}.csv"
    if p.exists():
        try: done=set(BANDS)<=set(pd.read_csv(p)["band"])
        except Exception: done=False
        if done: log.info(f"[skip] {p.name} complete ({len(BANDS)} bands)"); return
    cfg=d0.D0Config(encoder="gcn", pe="none", lookahead=False)
    knobs=dict(eval_targets=eval_targets,depth=depth,width=width,k_expand=k_expand,greedy_k=greedy_k,calib_graphs=calib_graphs)
    d5_io.save_manifest("exp_d5_5", tag, dict(seed=seed, bands=list(BANDS), **knobs))
    a,b,r2=calibrate([seed], calib_graphs, greedy_k)
    r2d={k:round(float(x),3) for k,x in zip(KEYS,r2)}
    log.info(f"[seed{seed}] calibration R^2 per metric {r2d}")
    cal=(a,b)
    d5_io.save_checkpoint({"a":a.tolist(),"b":b.tolist(),"r2":r2d,"keys":KEYS}, "exp_d5_5", tag, seed, "calib", meta=knobs)
    etargets=e37.sample_targets(eval_targets, seed=7000+seed)
    rg=[]
    for ti,t in enumerate(etargets):
        spec=base.make_spec(t); sd=50_000+seed*1000+ti
        rg.append((TB.run_traj("random",spec,cfg,sd), TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k)))
    rows=[]
    for bname in BANDS:
        band=TB.BAND_DEFS[bname] if bname in TB.BAND_DEFS else (np.full(5,float(bname[1:]),np.float32),"worst")
        t0=time.time(); rr=gg=sg=sm=0
        for ti,t in enumerate(etargets):
            spec=base.make_spec(t); sd=50_000+seed*1000+ti
            rr+=TB.sat_traj(rg[ti][0],band); gg+=TB.sat_traj(rg[ti][1],band)
            sg+=TB.sat_traj(run_sur_traj(spec,cfg,sd,band,cal,1,1,k_expand,greedy_k), band)
            sm+=TB.sat_traj(run_sur_traj(spec,cfg,sd,band,cal,depth,width,k_expand,greedy_k), band)
        nT=len(etargets)
        row={"exp":"exp_d5_5","tag":tag,"seed":seed,"band":bname,
             "random":round(100*rr/nT,1),"greedy":round(100*gg/nT,1),
             "sur_greedy":round(100*sg/nT,1),"sur_mpc":round(100*sm/nT,1),
             "depth":depth,"width":width,"k_expand":k_expand,"greedy_k":greedy_k,"eval_targets":eval_targets,
             "r2_clustering":r2d["clustering"],"r2_apl":r2d["avg_path_length"],"r2_modularity":r2d["modularity"],
             "r2_spectral":r2d["spectral_gap"],"r2_assort":r2d["assortativity"]}
        row["mpc_minus_greedy"]=round(row["sur_mpc"]-row["greedy"],1)
        rows.append(row)
        log.info(f"[seed{seed}] band={bname}: random={row['random']} greedy={row['greedy']} "
                 f"sur_greedy={row['sur_greedy']} sur_mpc={row['sur_mpc']} (mpc-greedy={row['mpc_minus_greedy']:+}) ({time.time()-t0:.0f}s)")
        pfx=f"{tag}_" if tag else ""
        pd.DataFrame(rows).to_csv(R/f"exp_d5_5_{pfx}seed{seed}.csv",index=False)


def aggregate(tag=""):
    pfx=f"{tag}_" if tag else ""
    fs=sorted(glob.glob(str(R/f"exp_d5_5_{pfx}seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/f"exp_d5_5_{pfx}raw.csv",index=False)
    cols=["random","greedy","sur_greedy","sur_mpc","mpc_minus_greedy"]
    g=df.groupby("band",sort=False)[cols]; mean=g.mean(); sd=g.std(ddof=1); n=g.size()
    agg=mean.round(1).reset_index(); agg["n_seeds"]=n.values
    agg["sur_mpc_sd"]=sd["sur_mpc"].round(1).values; agg["sur_mpc_se"]=(sd["sur_mpc"]/np.sqrt(n)).round(1).values
    agg.to_csv(R/f"exp_d5_5_{pfx}summary.csv",index=False)
    ns=int(df['seed'].nunique())
    log.info("\n"+"="*88); log.info(f"exp-d5-5 surrogate world-model MPC (tag={tag or '(default)'}, {ns} seeds)"); log.info("="*88)
    log.info(f"  {'band':<7}{'random':>8}{'greedy':>8}{'sur_grd':>9}{'sur_mpc':>9}{'mpc_sd':>8}{'mpc_se':>8}{'mpc−grd':>9}{'n':>4}")
    for _,r in agg.iterrows():
        se=r['sur_mpc_sd']/np.sqrt(max(int(r['n_seeds']),1))
        flag=" mpc>greedy" if r['mpc_minus_greedy']>1 else (" (≈greedy)" if r['mpc_minus_greedy']>-5 else "")
        log.info(f"  {r['band']:<7}{r['random']:>8.1f}{r['greedy']:>8.1f}{r['sur_greedy']:>9.1f}{r['sur_mpc']:>9.1f}"
                 f"{r['sur_mpc_sd']:>8.1f}{se:>8.1f}{r['mpc_minus_greedy']:>+9.1f}{int(r['n_seeds']):>4}{flag}")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--eval-targets",type=int,default=15)
    ap.add_argument("--depth",type=int,default=3); ap.add_argument("--width",type=int,default=4)
    ap.add_argument("--k-expand",type=int,default=6); ap.add_argument("--greedy-k",type=int,default=8)
    ap.add_argument("--calib-graphs",type=int,default=60); ap.add_argument("--bands",type=str,nargs="+",default=[])
    ap.add_argument("--tag",type=str,default="")
    ap.add_argument("--full-bands",action="store_true",help="evaluate on the 12 bands")
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    global BANDS
    if a.full_bands: BANDS=U12
    if a.bands: BANDS=a.bands
    if a.aggregate and not a.smoke: aggregate(a.tag); return
    if a.smoke:
        tg=a.tag or "smoke"; BANDS=["u0.4"]
        (R/f"exp_d5_5_{tg}_seed0.csv").unlink(missing_ok=True)
        run(0, 3, 2, 3, 4, 4, 20, tag=tg); aggregate(tg); return
    log.info(f"device={DEV} tag={a.tag or '(default)'}")
    run(a.seed,a.eval_targets,a.depth,a.width,a.k_expand,a.greedy_k,a.calib_graphs,tag=a.tag)
if __name__=="__main__": main()
