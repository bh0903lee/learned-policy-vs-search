"""
exp-d4-10 (future-work ④): WHY does the lookahead policy collapse when trained at tight
bands? d4-5 found lookahead (gcn + exact 1-step delta features) drops to -18~-27 vs
random at tight bands, worse than plain gcn. Hypotheses: (H1) it over-commits to the
1-step-greedy direction the delta features encode (low action entropy / policy collapse),
which is myopic for the long horizon a tight band needs; (H2) train instability.

Diagnostic: train gcn vs lookahead at u1.0 / u0.3 / u0.1, and measure at eval:
  - satisfaction (confirm the collapse),
  - mean action entropy over candidate swaps (low => collapsed / over-confident),
  - mean top-1 probability mass (high => near-deterministic).
Reuses d0_common (_forward_pass) + d4_tightband. Usage:
    python direction4/exp_d4_10_lookahead_diag.py --smoke
    python direction4/exp_d4_10_lookahead_diag.py --seed 0 --episodes 300 --aggregate
"""
import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch
import d0_common as d0, exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-10")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
BANDS=["u1.0","u0.3","u0.1"]; DEV=d0.DEV


def eval_policy(pol, cfg, band, etargets, seed):
    """satisfaction + mean action entropy + mean top1-prob at eval."""
    sat=0; ents=[]; top1s=[]
    for ti,t in enumerate(etargets):
        spec=d0.base.make_spec(t); env=d0.base.SwapEnv(spec, forward_sweep=True)
        G,res=env.reset(50_000+seed*1000+ti); G=G.copy(); n=G.number_of_nodes()
        for _ in range(cfg.T):
            fp=d0._forward_pass(pol,G,n,res,cfg,None,sign_flip=False)
            if fp is None: break
            h,cands,cf=fp
            with torch.no_grad():
                sc=pol.score(h,torch.tensor(cands,device=DEV).long(),torch.tensor(res,device=DEV),cf,None)
                p=torch.softmax(sc,0); ent=float(-(p*torch.log(p+1e-9)).sum()); top1=float(p.max())
                idx=int(sc.argmax().item())
            ents.append(ent/np.log(max(len(cands),2))); top1s.append(top1)   # normalized entropy in [0,1]
            d0.base.apply_swap(G,cands[idx]); res=env.residuals(G)
            if TB.sat_band(res,band): break
        sat+=TB.sat_traj([res],band) if False else TB.sat_band(res,band)
    return round(100*sat/len(etargets),1), round(float(np.mean(ents)),3), round(float(np.mean(top1s)),3)


def run(seed, episodes, targets, eval_t=None):
    etargets=e37.sample_targets(targets, seed=7000+seed); ttargets=e37.sample_targets(40, seed=1000+seed)
    rows=[]
    for vname,cfg,ent in [("gcn",d0.D0Config(encoder="gcn"),0.0),
                          ("lookahead",d0.D0Config(encoder="gcn",lookahead=True),0.0)]:
        for b in BANDS:
            band=TB.BAND_DEFS[b]
            log.info(f"[{vname} seed{seed}] band={b}: training…")
            if eval_t: cfg.T=eval_t
            pol=TB.train_band(cfg, ttargets, episodes, seed0=100+seed, band=band, ent_coef=ent)
            sat,ent_m,top1=eval_policy(pol,cfg,band,etargets,seed)
            rows.append({"seed":seed,"variant":vname,"band":b,"sat":sat,"act_entropy":ent_m,"top1_prob":top1})
            log.info(f"[{vname} seed{seed}] band={b}: sat={sat} act_entropy={ent_m} top1_prob={top1}")
            pd.DataFrame(rows).to_csv(R/f"exp_d4_10_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_10_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_10_raw.csv",index=False)
    agg=df.groupby(["variant","band"],sort=False)[["sat","act_entropy","top1_prob"]].mean().round(3).reset_index()
    agg.to_csv(R/"exp_d4_10_summary.csv",index=False)
    log.info("\n"+"="*76); log.info(f"exp-d4-10 lookahead collapse diagnosis ({df['seed'].nunique()} seeds)"); log.info("="*76)
    log.info(f"  {'variant':<11}{'band':<7}{'sat':>8}{'act_ent':>10}{'top1_prob':>11}")
    for _,r in agg.iterrows():
        log.info(f"  {r['variant']:<11}{r['band']:<7}{r['sat']:>8.1f}{r['act_entropy']:>10.3f}{r['top1_prob']:>11.3f}")
    log.info("  → tight band서 lookahead의 act_entropy↓·top1_prob↑(정책 붕괴)면 H1(1-step delta 과신) 지지.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--episodes",type=int,default=300); ap.add_argument("--targets",type=int,default=40)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u1.0","u0.3"]; a.episodes=10; a.targets=3
        log.info(f"device={d0.DEV} SMOKE"); run(a.seed, a.episodes, a.targets, eval_t=12); aggregate(); return
    log.info(f"device={d0.DEV}"); run(a.seed, a.episodes, a.targets)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
