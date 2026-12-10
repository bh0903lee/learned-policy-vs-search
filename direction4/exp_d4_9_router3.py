"""
exp-d4-9 (future-work ③): a 3-WAY cascade router (random -> BC -> greedy) tracing the
cost-performance frontier. d4-3's 2-way router (random/greedy) saved cost; adding the
cheap-but-decent BC tier as a middle step should push the frontier further: try random
(cost 1); if it misses the band, try BC (cost ~1); only if that also misses, pay for
greedy (cost greedy_k). Satisfaction ≈ greedy's (greedy is the last resort), cost is
much lower because easy targets stop at random/BC.

Reports, per band: satisfaction + avg cost for random-only / BC-only / greedy-only /
cascade, plus the greedy-cost-saving. Reuses exp_d4_1 BC + d4_tightband trajectories.
Usage:
    python direction4/exp_d4_9_router3.py --smoke
    python direction4/exp_d4_9_router3.py --seed 0 --targets 80 --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import d0_common as d0, exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB, exp_d4_1_dagger as D41
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-9")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
BANDS=["u1.0","u0.6","u0.4","u0.3","u0.2","u0.1"]; GREEDY_K=8
C_RANDOM=1.0; C_BC=1.0        # inference-only tiers ≈ 1 metric-eval budget each
C_GREEDY=float(GREEDY_K)


def run(seed, targets, bc_ep=500, eval_t=None):
    cfg=d0.D0Config(); bc_cfg=d0.D0Config(encoder="gcn", lookahead=True)
    if eval_t: cfg.T=eval_t; bc_cfg.T=eval_t
    ttargets=e37.sample_targets(40, seed=1000+seed); etargets=e37.sample_targets(targets, seed=7000+seed)
    log.info(f"[d4-9 seed{seed}] training BC tier…")
    bc=D41.train_dagger(bc_cfg, ttargets, episodes=bc_ep, seed0=100+seed, greedy_k=16)
    rows=[]
    # per target: does random/bc/greedy solve at each band?
    solve={b:{"r":[], "b":[], "g":[]} for b in BANDS}
    for ti,t in enumerate(etargets):
        spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
        rt=TB.run_traj("random",spec,cfg,sd)
        bt=TB.run_traj("learned",spec,bc_cfg,sd,policy=bc)
        gt=TB.run_traj("greedy",spec,cfg,sd,greedy_k=GREEDY_K)
        for b in BANDS:
            band=TB.BAND_DEFS[b]
            solve[b]["r"].append(TB.sat_traj(rt,band)); solve[b]["b"].append(TB.sat_traj(bt,band)); solve[b]["g"].append(TB.sat_traj(gt,band))
    nT=len(etargets)
    for b in BANDS:
        r=np.array(solve[b]["r"]); bb=np.array(solve[b]["b"]); g=np.array(solve[b]["g"])
        # cascade: random -> bc -> greedy
        casc_ok=0; casc_cost=0.0
        for i in range(nT):
            if r[i]: casc_ok+=1; casc_cost+=C_RANDOM
            elif bb[i]: casc_ok+=1; casc_cost+=C_RANDOM+C_BC
            else: casc_ok+=g[i]; casc_cost+=C_RANDOM+C_BC+C_GREEDY
        rows.append({"seed":seed,"band":b,
                     "random_sat":round(100*r.mean(),1),"bc_sat":round(100*bb.mean(),1),"greedy_sat":round(100*g.mean(),1),
                     "cascade_sat":round(100*casc_ok/nT,1),"cascade_cost":round(casc_cost/nT,2),"greedy_cost":C_GREEDY})
        log.info(f"[d4-9 seed{seed}] {b}: random={rows[-1]['random_sat']} bc={rows[-1]['bc_sat']} greedy={rows[-1]['greedy_sat']} | cascade={rows[-1]['cascade_sat']} @cost {rows[-1]['cascade_cost']}(vs {C_GREEDY})")
    pd.DataFrame(rows).to_csv(R/f"exp_d4_9_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_9_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_9_raw.csv",index=False)
    agg=df.groupby("band",sort=False).mean(numeric_only=True).reindex(BANDS).round(2).reset_index()
    agg.to_csv(R/"exp_d4_9_summary.csv",index=False)
    log.info("\n"+"="*94); log.info(f"exp-d4-9 3-way cascade router random→BC→greedy ({df['seed'].nunique()} seeds)"); log.info("="*94)
    log.info(f"  {'band':<7}{'rand':>7}{'bc':>7}{'greedy':>8}{'cascade':>9}{'c-cost':>8}{'g-cost':>8}{'save%':>7}")
    for _,r in agg.iterrows():
        save=100*(1-r['cascade_cost']/r['greedy_cost'])
        log.info(f"  {r['band']:<7}{r['random_sat']:>7.1f}{r['bc_sat']:>7.1f}{r['greedy_sat']:>8.1f}{r['cascade_sat']:>9.1f}{r['cascade_cost']:>8.1f}{r['greedy_cost']:>8.1f}{save:>6.0f}%")
    log.info("  → cascade가 greedy 만족률 유지하며 비용을 크게 아끼면 '3-way 프론티어 개선' 실증(BC tier가 greedy 호출 절감).")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--targets",type=int,default=80); ap.add_argument("--bc-episodes",type=int,default=300)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u1.0","u0.3"]; a.targets=3
        log.info(f"device={d0.DEV} SMOKE"); run(a.seed, a.targets, bc_ep=6, eval_t=10); aggregate(); return
    log.info(f"device={d0.DEV}"); run(a.seed, a.targets, bc_ep=a.bc_episodes)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
