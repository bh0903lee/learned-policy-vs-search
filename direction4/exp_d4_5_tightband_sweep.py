"""
exp-d4-5 (direction4, ★the big one): re-run ALL prior learning variants (GNN encoders
+ RL algorithms + lookahead) under MULTIPLE tight-band definitions, TRAINING each
policy at the tight band, to hunt for any (variant, band) where LEARNING beats random
and/or greedy.

Motivation: direction3 (d3-1) showed the tight band has headroom (greedy >> random)
but a single β-annealed policy didn't capture it. Here we give learning its best shot:
train each variant directly at each tight band's satisfaction criterion, across several
band definitions (uniform 1.0/0.6/0.4/0.3, hard-only 0.4, mean-0.5), and compare
learned vs random vs greedy — all judged at the SAME band.

Reuses direction0/d0_common variants via direction4/d4_tightband (band-parameterized
train/eval). One (variant, seed) per process; sweeps all bands internally.

Usage:
    python direction4/exp_d4_5_tightband_sweep.py --smoke
    python direction4/exp_d4_5_tightband_sweep.py --variant gat --seed 0 \
        --train-targets 40 --eval-targets 60 --episodes 400 --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import d0_common as d0, exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-5")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
BANDS=["u1.0","u0.6","u0.4","u0.3","hard0.4","mean0.5"]

# the learning variants we swept in direction0 (best-of each axis + baselines)
def make_cfg(v):
    if v=="gcn":            return d0.D0Config(encoder="gcn"), 0.0
    if v=="gin":            return d0.D0Config(encoder="gin"), 0.0
    if v=="gat":            return d0.D0Config(encoder="gat"), 0.0
    if v=="reinforce_ent":  return d0.D0Config(encoder="gcn", rl="reinforce"), 0.02
    if v=="ppo":            return d0.D0Config(encoder="gcn", rl="ppo"), 0.0
    if v=="lookahead":      return d0.D0Config(encoder="gcn", lookahead=True), 0.0
    raise ValueError(v)
VARIANTS=["gcn","gin","gat","reinforce_ent","ppo","lookahead"]


def run(variant, seed, train_targets, eval_targets, episodes, greedy_k, t_cap=None):
    cfg, ent = make_cfg(variant)
    if t_cap: cfg.T = t_cap
    ttargets=e37.sample_targets(train_targets, seed=1000+seed)
    etargets=e37.sample_targets(eval_targets, seed=7000+seed)
    # random/greedy trajectories are band-independent → run once per target, judge all bands
    log.info(f"[{variant} seed{seed}] pre-running random/greedy trajectories on {len(etargets)} targets…")
    rg_traj=[]
    for ti,t in enumerate(etargets):
        spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
        rg_traj.append((TB.run_traj("random",spec,cfg,sd),
                        TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k)))
    # train one policy per band (band-specific objective) and eval learned per band
    rows=[]
    for bname in BANDS:
        band=TB.BAND_DEFS[bname]
        log.info(f"[{variant} seed{seed}] band={bname}: training…")
        pol=TB.train_band(cfg, ttargets, episodes, seed0=100+seed, band=band, ent_coef=ent)
        L=R_=G_=0
        for ti,t in enumerate(etargets):
            spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
            L +=TB.sat_traj(TB.run_traj("learned",spec,cfg,sd,policy=pol),band)*100
            R_+=TB.sat_traj(rg_traj[ti][0],band)*100
            G_+=TB.sat_traj(rg_traj[ti][1],band)*100
        nT=len(etargets); L/=nT; R_/=nT; G_/=nT
        rows.append({"variant":variant,"seed":seed,"band":bname,
                     "learned":round(L,1),"random":round(R_,1),"greedy":round(G_,1),
                     "learned_minus_random":round(L-R_,1),"learned_minus_greedy":round(L-G_,1)})
        log.info(f"[{variant} seed{seed}] band={bname}: learned={L:.1f} random={R_:.1f} greedy={G_:.1f} (L-R={L-R_:+.1f})")
        pd.DataFrame(rows).to_csv(R/f"exp_d4_5_{variant}_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_5_*_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_5_raw.csv",index=False)
    agg=df.groupby(["variant","band"],sort=False)[["learned","random","greedy","learned_minus_random","learned_minus_greedy"]].mean().round(1).reset_index()
    agg.to_csv(R/"exp_d4_5_summary.csv",index=False)
    log.info("\n"+"="*84); log.info(f"exp-d4-5 tight-band sweep over learning variants ({df['variant'].nunique()} variants × {df['band'].nunique()} bands)"); log.info("="*84)
    log.info(f"  {'variant':<14}{'band':<9}{'learned':>8}{'random':>8}{'greedy':>8}{'L-R':>7}{'L-G':>7}")
    for _,r in agg.iterrows():
        flag=" ★L>R" if r['learned_minus_random']>1 else ""
        log.info(f"  {r['variant']:<14}{r['band']:<9}{r['learned']:>8.1f}{r['random']:>8.1f}{r['greedy']:>8.1f}{r['learned_minus_random']:>+7.1f}{r['learned_minus_greedy']:>+7.1f}{flag}")
    wins=agg[agg.learned_minus_random>1]
    log.info(f"\n  ▶ learning이 random을 이긴 (variant,band) 조합: {len(wins)}개")
    if len(wins): log.info("    "+", ".join(f"{r.variant}/{r.band}(+{r.learned_minus_random})" for _,r in wins.iterrows()))
    log.info("  → 어떤 좁은 band서 learned>random이면 '좁은 band에 학습 가치' 실증(목표 달성).")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--variant",choices=VARIANTS,default="gcn"); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--train-targets",type=int,default=40); ap.add_argument("--eval-targets",type=int,default=60)
    ap.add_argument("--episodes",type=int,default=400); ap.add_argument("--greedy-k",type=int,default=16)
    ap.add_argument("--t-cap",type=int,default=None); ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u1.0","u0.4"]
        a.train_targets=3; a.eval_targets=3; a.episodes=15; a.variant="gcn"; a.greedy_k=4; a.t_cap=12
    log.info(f"device={d0.DEV}")
    run(a.variant,a.seed,a.train_targets,a.eval_targets,a.episodes,a.greedy_k,t_cap=a.t_cap)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
