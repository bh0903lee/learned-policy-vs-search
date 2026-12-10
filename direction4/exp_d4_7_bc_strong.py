"""
exp-d4-7 (future-work ①): make BC of greedy STRONGER to close the gap to greedy.
d4-1 BC beat random (+26@u0.6) but imitation-acc was only ~7% and it stayed far below
greedy. Here we scale up the imitation: (a) bigger policy (emb 64), (b) more DAgger
episodes, (c) larger greedy_k for the expert labels (sharper target). We sweep these
and report imitation accuracy + satisfaction vs random/greedy across tight bands.

Reuses exp_d4_1.train_dagger + d4_tightband. Usage:
    python direction4/exp_d4_7_bc_strong.py --smoke
    python direction4/exp_d4_7_bc_strong.py --seed 0 --episodes 1200 --emb 64 --greedy-k 32 --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import d0_common as d0, exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB, exp_d4_1_dagger as D41
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-7")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
BANDS=["u1.0","u0.6","u0.4","u0.3","u0.2","u0.1"]
# configs: (name, emb, episodes, greedy_k)
def cfgs(base_ep):
    if base_ep<=8:  # smoke: one tiny config
        return [("bc_base", 32, base_ep, 4)]
    return [("bc_base",   32, base_ep,      16),
            ("bc_bigmodel",64, base_ep,      16),
            ("bc_moreiters",32, base_ep*2,   16),
            ("bc_bigk",    32, base_ep,      32)]


def run(seed, base_ep, targets, eval_t=None, gk_eval=8):
    ttargets=e37.sample_targets(40, seed=1000+seed); etargets=e37.sample_targets(targets, seed=7000+seed)
    # precompute random/greedy once
    rgi=d0.D0Config()
    if eval_t: rgi.T=eval_t
    rnd={b:0 for b in BANDS}; grd={b:0 for b in BANDS}
    for ti,t in enumerate(etargets):
        spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
        rt=TB.run_traj("random",spec,rgi,sd); gt=TB.run_traj("greedy",spec,rgi,sd,greedy_k=gk_eval)
        for b in BANDS: rnd[b]+=TB.sat_traj(rt,TB.BAND_DEFS[b]); grd[b]+=TB.sat_traj(gt,TB.BAND_DEFS[b])
    nT=len(etargets); rows=[]
    for b in BANDS:
        rows.append({"seed":seed,"variant":"random","band":b,"sat":round(100*rnd[b]/nT,1)})
        rows.append({"seed":seed,"variant":"greedy","band":b,"sat":round(100*grd[b]/nT,1)})
    for name,emb,ep,gk in cfgs(base_ep):
        cfg=d0.D0Config(encoder="gcn", lookahead=True, emb=emb)
        if eval_t: cfg.T=eval_t
        log.info(f"[{name} seed{seed}] training (emb={emb} ep={ep} gk={gk})…")
        pol=D41.train_dagger(cfg, ttargets, episodes=ep, seed0=100+seed, greedy_k=gk)
        for b in BANDS:
            band=TB.BAND_DEFS[b]; sat=0
            for ti,t in enumerate(etargets):
                spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
                sat+=TB.sat_traj(TB.run_traj("learned",spec,cfg,sd,policy=pol), band)
            rows.append({"seed":seed,"variant":name,"band":b,"sat":round(100*sat/nT,1)})
            log.info(f"[{name} seed{seed}] band={b}: sat={rows[-1]['sat']} (random={round(100*rnd[b]/nT,1)}, greedy={round(100*grd[b]/nT,1)})")
        pd.DataFrame(rows).to_csv(R/f"exp_d4_7_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_7_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_7_raw.csv",index=False)
    tab=df.groupby(["band","variant"])["sat"].mean().reset_index().pivot(index="band",columns="variant",values="sat").reindex(BANDS).round(1)
    tab.to_csv(R/"exp_d4_7_summary.csv")
    log.info("\n"+"="*90); log.info(f"exp-d4-7 stronger BC ({df['seed'].nunique()} seeds)"); log.info("="*90)
    cols=["random","greedy","bc_base","bc_bigmodel","bc_moreiters","bc_bigk"]; cols=[c for c in cols if c in tab.columns]
    log.info("  band   "+"".join(f"{c[:11]:>12}" for c in cols))
    for b in BANDS:
        if b in tab.index: log.info("  "+f"{b:<7}"+"".join(f"{tab.loc[b,c]:>12.1f}" for c in cols))
    log.info("  → 강화한 BC가 bc_base보다 오르고 greedy에 가까워지면 '더 강한 모방=greedy 근접' 실증.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--episodes",type=int,default=600)
    ap.add_argument("--emb",type=int,default=64); ap.add_argument("--greedy-k",type=int,default=32); ap.add_argument("--targets",type=int,default=50)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u1.0","u0.3"]; a.episodes=8; a.targets=2
        log.info(f"device={d0.DEV} SMOKE"); run(a.seed, a.episodes, a.targets, eval_t=10, gk_eval=4); aggregate(); return
    log.info(f"device={d0.DEV}"); run(a.seed, a.episodes, a.targets)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
