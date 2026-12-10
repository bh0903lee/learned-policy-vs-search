"""
exp-d4-1 (direction4, future-work #1): can we AMORTIZE greedy by imitation learning
(behaviour cloning / DAgger) so a fast policy reaches greedy-level satisfaction at the
tight band? d3-1 showed RL-trained policies stay at random level; greedy (direct 1-step
evaluation) wins. Here we train the policy to DIRECTLY COPY greedy's choice.

Online DAgger: roll out the current policy; at each visited state the EXPERT label is
greedy's chosen candidate; minimize cross-entropy(policy scores, greedy index). Early
episodes follow the expert (beta schedule) for stable state coverage, later follow the
student. Evaluate BC-policy vs greedy vs random at several tight bands.

Reuses d0_common (D0Policy, greedy_select, _forward_pass) + d4_tightband (bands, eval).
Usage:
    python direction4/exp_d4_1_dagger.py --smoke
    python direction4/exp_d4_1_dagger.py --seed 0 --episodes 500 --eval-targets 60 --aggregate
"""
import argparse, glob, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import d0_common as d0, exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-1")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV=d0.DEV
BANDS=["u1.0","u0.6","u0.4","u0.3","hard0.4"]


def train_dagger(cfg, targets, episodes, seed0, greedy_k=16):
    specs=[d0.base.make_spec(t) for t in targets]; envs=[d0.base.SwapEnv(sp,forward_sweep=True) for sp in specs]
    for i,e in enumerate(envs): e._start(seed0+i)
    in_dim=4+(cfg.k_pe if cfg.pe!="none" else 0); pol=d0.D0Policy(in_dim,cfg).to(DEV)
    opt=torch.optim.Adam(pol.parameters(),lr=cfg.lr); t0=time.time(); accs=[]
    import random
    for ep in range(episodes):
        ti=ep%len(envs); env=envs[ti]; G,res=env.reset(seed0+ti); G=G.copy(); n=G.number_of_nodes()
        beta=max(0.0,1.0-ep/(0.5*episodes))     # expert-mixing prob (DAgger anneal)
        losses=[]; correct=0; steps=0
        for _t in range(cfg.T):
            fp=d0._forward_pass(pol,G,n,res,cfg,None,sign_flip=True)
            if fp is None: break
            h,cands,cf=fp
            if len(cands)<2: break
            scores=pol.score(h,torch.tensor(cands,device=DEV).long(),torch.tensor(res,device=DEV),cf,None)
            exp_idx=d0.greedy_select(env,G,res,cands,None,greedy_k)   # expert label
            losses.append(F.cross_entropy(scores.unsqueeze(0),torch.tensor([exp_idx],device=DEV)))
            correct+=int(scores.argmax().item()==exp_idx); steps+=1
            act=exp_idx if random.random()<beta else int(scores.argmax().item())  # DAgger mixing
            d0.base.apply_swap(G,cands[act]); res=env.residuals(G)
            if np.all(np.abs(res)<=1.0): break
        if losses:
            loss=torch.stack(losses).mean(); opt.zero_grad(); loss.backward(); opt.step()
            accs.append(correct/max(steps,1))
        if ep%100==0 or ep==episodes-1:
            log.info(f"    [dagger] ep{ep} imitation-acc(last50)={100*np.mean(accs[-50:]) if accs else 0:.0f}% ({time.time()-t0:.0f}s)")
    return pol


def run(seed, train_targets, eval_targets, episodes, greedy_k):
    cfg=d0.D0Config(encoder="gcn", lookahead=True)   # lookahead helps imitate 1-step greedy
    ttargets=e37.sample_targets(train_targets,seed=1000+seed); etargets=e37.sample_targets(eval_targets,seed=7000+seed)
    log.info(f"[dagger seed{seed}] training BC-of-greedy ({episodes} ep)…")
    pol=train_dagger(cfg,ttargets,episodes,seed0=100+seed,greedy_k=greedy_k)
    rows=[]
    for bname in BANDS:
        band=TB.BAND_DEFS[bname]; L=Rr=Gg=0
        for ti,t in enumerate(etargets):
            spec=d0.base.make_spec(t); sd=50_000+seed*1000+ti
            L +=TB.eval_band("learned",spec,cfg,band,policy=pol,seed0=sd)
            Rr+=TB.eval_band("random", spec,cfg,band,seed0=sd)
            Gg+=TB.eval_band("greedy", spec,cfg,band,seed0=sd,greedy_k=greedy_k)
        nT=len(etargets); L/=nT; Rr/=nT; Gg/=nT
        rows.append({"seed":seed,"band":bname,"bc_learned":round(L,1),"random":round(Rr,1),"greedy":round(Gg,1),
                     "bc_minus_random":round(L-Rr,1),"bc_minus_greedy":round(L-Gg,1)})
        log.info(f"[dagger seed{seed}] band={bname}: bc={L:.1f} random={Rr:.1f} greedy={Gg:.1f} (bc-R={L-Rr:+.1f}, bc-G={L-Gg:+.1f})")
    pd.DataFrame(rows).to_csv(R/f"exp_d4_1_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_1_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_1_raw.csv",index=False)
    agg=df.groupby("band",sort=False).mean(numeric_only=True).round(1).reset_index()
    agg.to_csv(R/"exp_d4_1_summary.csv",index=False)
    log.info("\n"+"="*64); log.info(f"exp-d4-1 DAgger/BC of greedy ({df['seed'].nunique()} seeds)"); log.info("="*64)
    log.info(f"  {'band':<9}{'bc':>8}{'random':>8}{'greedy':>8}{'bc-R':>7}{'bc-G':>7}")
    for _,r in agg.iterrows():
        log.info(f"  {r['band']:<9}{r['bc_learned']:>8.1f}{r['random']:>8.1f}{r['greedy']:>8.1f}{r['bc_minus_random']:>+7.1f}{r['bc_minus_greedy']:>+7.1f}")
    log.info("  → bc가 random을 넘고 greedy에 근접하면 '학습으로 greedy를 amortize 가능' 실증.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--train-targets",type=int,default=40)
    ap.add_argument("--eval-targets",type=int,default=60); ap.add_argument("--episodes",type=int,default=500)
    ap.add_argument("--greedy-k",type=int,default=16); ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u1.0","u0.4"]; a.train_targets=3; a.eval_targets=4; a.episodes=15
    log.info(f"device={DEV}"); run(a.seed,a.train_targets,a.eval_targets,a.episodes,a.greedy_k)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
