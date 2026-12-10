"""
exp-d4-8 (future-work ②): BC warm-start + RL fine-tune. d4-1 showed imitation (BC) of
greedy beats random at tight bands; d4-5 showed RL-from-scratch gives smaller/noisier
wins. Hypothesis: initialize the policy by cloning greedy (BC), then fine-tune with the
band-specific RL objective -> get BC's head start AND RL's band adaptation.

Compares at u0.6 and u0.3: random / greedy / bc / rl_scratch / bc_then_rl.
Reuses exp_d4_1.train_dagger (BC) + d4_tightband.train_band(init_policy=...) (RL fine-tune).
Usage:
    python direction4/exp_d4_8_bc_rl.py --smoke
    python direction4/exp_d4_8_bc_rl.py --seed 0 --bc-episodes 500 --rl-episodes 300 --aggregate
"""
import argparse, glob, logging, sys, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import d0_common as d0, exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB, exp_d4_1_dagger as D41
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-8")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
BANDS=["u0.6","u0.3"]


def run(seed, bc_ep, rl_ep, targets, eval_t=None):
    cfg=d0.D0Config(encoder="gcn", lookahead=True)   # shared arch (BC used lookahead)
    if eval_t: cfg.T=eval_t
    ttargets=e37.sample_targets(40, seed=1000+seed); etargets=e37.sample_targets(targets, seed=7000+seed)
    # random/greedy once
    rnd={b:0 for b in BANDS}; grd={b:0 for b in BANDS}
    for ti,t in enumerate(etargets):
        spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
        rt=TB.run_traj("random",spec,cfg,sd); gt=TB.run_traj("greedy",spec,cfg,sd,greedy_k=16)
        for b in BANDS: rnd[b]+=TB.sat_traj(rt,TB.BAND_DEFS[b]); grd[b]+=TB.sat_traj(gt,TB.BAND_DEFS[b])
    nT=len(etargets); rows=[]
    for b in BANDS:
        rows.append({"seed":seed,"method":"random","band":b,"sat":round(100*rnd[b]/nT,1)})
        rows.append({"seed":seed,"method":"greedy","band":b,"sat":round(100*grd[b]/nT,1)})
    # BC (band-independent), used both as a method and as warm start
    log.info(f"[d4-8 seed{seed}] training BC warm start…")
    bc=D41.train_dagger(cfg, ttargets, episodes=bc_ep, seed0=100+seed, greedy_k=16)
    def evalpol(pol,b):
        band=TB.BAND_DEFS[b]; s=0
        for ti,t in enumerate(etargets):
            spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
            s+=TB.sat_traj(TB.run_traj("learned",spec,cfg,sd,policy=pol), band)
        return round(100*s/nT,1)
    for b in BANDS: rows.append({"seed":seed,"method":"bc","band":b,"sat":evalpol(bc,b)})
    # per band: rl_scratch and bc_then_rl
    for b in BANDS:
        band=TB.BAND_DEFS[b]
        log.info(f"[d4-8 seed{seed}] band={b}: rl_scratch…")
        rls=TB.train_band(cfg, ttargets, rl_ep, seed0=100+seed, band=band)
        rows.append({"seed":seed,"method":"rl_scratch","band":b,"sat":evalpol(rls,b)})
        log.info(f"[d4-8 seed{seed}] band={b}: bc_then_rl…")
        bc_init=copy.deepcopy(bc)
        bcr=TB.train_band(cfg, ttargets, rl_ep, seed0=100+seed, band=band, init_policy=bc_init)
        rows.append({"seed":seed,"method":"bc_then_rl","band":b,"sat":evalpol(bcr,b)})
        log.info(f"[d4-8 seed{seed}] band={b}: random={round(100*rnd[b]/nT,1)} greedy={round(100*grd[b]/nT,1)} bc={rows[-3]['sat'] if False else evalpol(bc,b)} rl={rows[-2]['sat']} bc+rl={rows[-1]['sat']}")
        pd.DataFrame(rows).to_csv(R/f"exp_d4_8_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_8_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_8_raw.csv",index=False)
    tab=df.groupby(["band","method"])["sat"].mean().reset_index().pivot(index="band",columns="method",values="sat").reindex(BANDS).round(1)
    tab.to_csv(R/"exp_d4_8_summary.csv")
    log.info("\n"+"="*80); log.info(f"exp-d4-8 BC warm-start + RL fine-tune ({df['seed'].nunique()} seeds)"); log.info("="*80)
    cols=["random","greedy","bc","rl_scratch","bc_then_rl"]; cols=[c for c in cols if c in tab.columns]
    log.info("  band   "+"".join(f"{c[:11]:>12}" for c in cols))
    for b in BANDS:
        if b in tab.index: log.info("  "+f"{b:<7}"+"".join(f"{tab.loc[b,c]:>12.1f}" for c in cols))
    log.info("  → bc_then_rl가 bc·rl_scratch 둘 다 넘으면 'imitation warm-start + RL fine-tune'가 최선 실증.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--bc-episodes",type=int,default=500)
    ap.add_argument("--rl-episodes",type=int,default=300); ap.add_argument("--targets",type=int,default=50)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u0.3"]; a.bc_episodes=6; a.rl_episodes=6; a.targets=2
        log.info(f"device={d0.DEV} SMOKE"); run(a.seed, a.bc_episodes, a.rl_episodes, a.targets, eval_t=10); aggregate(); return
    log.info(f"device={d0.DEV}"); run(a.seed, a.bc_episodes, a.rl_episodes, a.targets)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
