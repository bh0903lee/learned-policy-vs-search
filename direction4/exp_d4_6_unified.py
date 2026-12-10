"""
exp-d4-6 (direction4, ★UNIFIED narrow-band sweep): put every learning method on the
SAME footing and evaluate satisfaction across a FINE band grid down to 0.05, so the
result is a single comparable table (methods = columns, bands = rows).

Methods
  random, greedy      : band-independent trajectories (run once/target, judged at every band)
  bc                  : DAgger/BC of greedy — band-INDEPENDENT policy (train once/seed)
  gcn/gin/gat/ppo/
    reinforce_ent/
    lookahead         : RL swap policies trained AT each band (band-specific)
  dmon_noQ/dmon_DMoNQ : gradient-guided generation (band-independent), judged at every band

Groups (for parallel launch):
  --group bandindep --seed S            -> random, greedy, bc, dmon_noQ, dmon_DMoNQ  (all fine bands)
  --group rl --variant V --seed S       -> one RL variant across all fine bands
  --aggregate                           -> merge everything into the unified table

Usage:
    python direction4/exp_d4_6_unified.py --smoke
    python direction4/exp_d4_6_unified.py --group bandindep --seed 0 --targets 40
    python direction4/exp_d4_6_unified.py --group rl --variant ppo --seed 0 --episodes 200
    python direction4/exp_d4_6_unified.py --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction1")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction2"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction3")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import d0_common as d0, exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
import exp_d4_1_dagger as D41
import exp_d4_2_dmon_guidance as D42
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-6")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=d0.KEYS
BANDS=TB.FINE_BANDS
RL_VARIANTS=["gcn","gin","gat","reinforce_ent","ppo","lookahead"]

def rl_cfg(v):
    if v=="gcn":            return d0.D0Config(encoder="gcn"), 0.0
    if v=="gin":            return d0.D0Config(encoder="gin"), 0.0
    if v=="gat":            return d0.D0Config(encoder="gat"), 0.0
    if v=="reinforce_ent":  return d0.D0Config(encoder="gcn", rl="reinforce"), 0.02
    if v=="ppo":            return d0.D0Config(encoder="gcn", rl="ppo"), 0.0
    if v=="lookahead":      return d0.D0Config(encoder="gcn", lookahead=True), 0.0
    raise ValueError(v)


def _dmon_sat_rows(seed, targets, K, steps, use_Q, name):
    """band-independent guided generation; satisfaction rate per band."""
    rows={b:0 for b in BANDS}; nT=len(targets)
    for ti,t in enumerate(targets):
        # per-band count of satisfying samples / K
        cnt={b:0 for b in BANDS}
        for k in range(K):
            _,res,c=D42.guided(t, seed*9000+ti*100+k, steps, use_Q=use_Q)
            arr=np.array([res[kk] for kk in KEYS],np.float32)
            for b in BANDS:
                if c and TB.sat_band(arr, TB.BAND_DEFS[b]): cnt[b]+=1
        for b in BANDS: rows[b]+=cnt[b]/K
    return [{"seed":seed,"band":b,"method":name,"sat":round(100*rows[b]/nT,1)} for b in BANDS]


def run_bandindep(seed, n_targets, K, steps, greedy_k, bc_ep=500, eval_t=None):
    cfg=d0.D0Config()                     # for random/greedy trajectory encoding
    if eval_t: cfg.T=eval_t
    etargets=e37.sample_targets(n_targets, seed=7000+seed)
    log.info(f"[bandindep seed{seed}] random/greedy trajectories ({n_targets} targets)…")
    rnd={b:0 for b in BANDS}; grd={b:0 for b in BANDS}
    for ti,t in enumerate(etargets):
        spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
        rt=TB.run_traj("random",spec,cfg,sd); gt=TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k)
        for b in BANDS:
            rnd[b]+=TB.sat_traj(rt,TB.BAND_DEFS[b]); grd[b]+=TB.sat_traj(gt,TB.BAND_DEFS[b])
    nT=len(etargets)
    rows=[{"seed":seed,"band":b,"method":"random","sat":round(100*rnd[b]/nT,1)} for b in BANDS]
    rows+=[{"seed":seed,"band":b,"method":"greedy","sat":round(100*grd[b]/nT,1)} for b in BANDS]
    # BC (band-independent policy: imitate greedy once)
    log.info(f"[bandindep seed{seed}] training BC of greedy…")
    bc_cfg=d0.D0Config(encoder="gcn", lookahead=True)
    if eval_t: bc_cfg.T=eval_t
    ttargets=e37.sample_targets(40, seed=1000+seed)
    bc=D41.train_dagger(bc_cfg, ttargets, episodes=bc_ep, seed0=100+seed, greedy_k=16)
    bcs={b:0 for b in BANDS}
    for ti,t in enumerate(etargets):
        spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
        tr=TB.run_traj("learned",spec,bc_cfg,sd,policy=bc)
        for b in BANDS: bcs[b]+=TB.sat_traj(tr,TB.BAND_DEFS[b])
    rows+=[{"seed":seed,"band":b,"method":"bc","sat":round(100*bcs[b]/nT,1)} for b in BANDS]
    # DMoN-Q guided (band-independent generation)
    log.info(f"[bandindep seed{seed}] DMoN-Q guided generation…")
    rows+=_dmon_sat_rows(seed, etargets, K, steps, use_Q=False, name="dmon_noQ")
    rows+=_dmon_sat_rows(seed, etargets, K, steps, use_Q=True,  name="dmon_DMoNQ")
    pd.DataFrame(rows).to_csv(R/f"exp_d4_6_bandindep_seed{seed}.csv",index=False)
    log.info(f"[bandindep seed{seed}] DONE")


def run_rl(seed, variant, n_targets, episodes, t_cap):
    cfg, ent = rl_cfg(variant)
    if t_cap: cfg.T = t_cap
    ttargets=e37.sample_targets(40, seed=1000+seed)
    etargets=e37.sample_targets(n_targets, seed=7000+seed)
    rows=[]
    for b in BANDS:
        band=TB.BAND_DEFS[b]
        log.info(f"[rl {variant} seed{seed}] band={b}: training…")
        pol=TB.train_band(cfg, ttargets, episodes, seed0=100+seed, band=band, ent_coef=ent)
        cfg.T=60                          # full budget at eval
        sat=0
        for ti,t in enumerate(etargets):
            spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
            sat+=TB.sat_traj(TB.run_traj("learned",spec,cfg,sd,policy=pol), band)
        if t_cap: cfg.T=t_cap
        rows.append({"seed":seed,"band":b,"method":variant,"sat":round(100*sat/len(etargets),1)})
        log.info(f"[rl {variant} seed{seed}] band={b}: sat={rows[-1]['sat']}")
        pd.DataFrame(rows).to_csv(R/f"exp_d4_6_rl_{variant}_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_6_bandindep_seed*.csv")))+sorted(glob.glob(str(R/"exp_d4_6_rl_*_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_6_raw.csv",index=False)
    nseed=df.groupby("method")["seed"].nunique().to_dict()
    piv=df.groupby(["band","method"])["sat"].mean().reset_index()
    table=piv.pivot(index="band",columns="method",values="sat").reindex(BANDS)
    # learned - random columns
    methods=["random","greedy","bc","gcn","gin","gat","reinforce_ent","ppo","lookahead","dmon_noQ","dmon_DMoNQ"]
    methods=[m for m in methods if m in table.columns]
    table=table[methods].round(1)
    table.to_csv(R/"exp_d4_6_summary.csv")
    log.info("\n"+"="*110); log.info(f"exp-d4-6 UNIFIED narrow-band sweep  (seeds/method: "+", ".join(f"{m}:{nseed.get(m,0)}" for m in methods)+")"); log.info("="*110)
    hdr="  band   "+"".join(f"{m[:8]:>9}" for m in methods); log.info(hdr)
    for b in BANDS:
        if b in table.index:
            log.info("  "+f"{b:<7}"+"".join(f"{table.loc[b,m]:>9.1f}" for m in methods))
    # best learned vs random per band
    learn=[m for m in methods if m not in ("random","greedy")]
    log.info("\n  band별 best-learned − random:")
    for b in BANDS:
        if b in table.index:
            rr=table.loc[b,"random"]; best=max((table.loc[b,m],m) for m in learn if not np.isnan(table.loc[b,m]))
            log.info(f"    {b:<7} best={best[1]}({best[0]:.1f})  random={rr:.1f}  Δ={best[0]-rr:+.1f}"+("  ★L>R" if best[0]-rr>1 else ""))
    log.info("  → 좁은 band(0.1,0.05)로 갈수록 best-learned−random이 커지면 '더 좁을수록 학습 유리' 입증.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--group",choices=["bandindep","rl"]); ap.add_argument("--variant",choices=RL_VARIANTS)
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--targets",type=int,default=40)
    ap.add_argument("--K",type=int,default=4); ap.add_argument("--steps",type=int,default=60)
    ap.add_argument("--episodes",type=int,default=200); ap.add_argument("--t-cap",type=int,default=30); ap.add_argument("--greedy-k",type=int,default=8)
    ap.add_argument("--bc-ep",type=int,default=500); ap.add_argument("--bands",type=str,default="")
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    global BANDS
    if a.smoke:
        BANDS=["u1.0","u0.2","u0.05"]
        log.info(f"device={d0.DEV} SMOKE")
        run_bandindep(0, 2, 2, 10, 4, bc_ep=5, eval_t=10)
        run_rl(0, "ppo", 2, 8, t_cap=8)
        aggregate(); return
    if a.bands: BANDS=[b for b in a.bands.split(",") if b]     # override band set (e.g. for RL grid)
    log.info(f"device={d0.DEV}  bands={BANDS}")
    if a.aggregate: aggregate(); return
    if a.group=="bandindep": run_bandindep(a.seed, a.targets, a.K, a.steps, a.greedy_k, bc_ep=a.bc_ep)
    elif a.group=="rl":
        assert a.variant, "--variant required for rl group"
        run_rl(a.seed, a.variant, a.targets, a.episodes, a.t_cap)
    else: ap.error("pass --group, --aggregate, or --smoke")
if __name__=="__main__": main()
