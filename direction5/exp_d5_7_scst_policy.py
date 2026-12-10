"""
exp-d5-7 (direction5, STAGE-7a): GOAL-CONDITIONED SELF-CRITICAL (SCST) SWAP POLICY.

WHY (260710_NewExp.md §2-C1, reconciled with our findings):
  - imitation(BC/DAgger, Stage2·3) FAILED here (≈random): the expert's move encodes multi-step
    value absent from local features. → drop imitation.
  - our REINFORCE(exp11/15) had baseline=0 → "0 reward signal". → fix the BASELINE, not the method.
  SCST (Rennie 2017 / Kool 2019 greedy-rollout baseline): advantage = R(sample) − R(greedy-decode),
  from the SAME policy. Reinforces only sampled trajectories that beat the policy's own greedy decode
  → the "beat greedy" objective is written directly into the loss, and the greedy baseline slashes
  REINFORCE variance (fixes our 0-signal failure).

AMORTIZATION (wall-clock, 260709 finding): the scorer D0Policy.score(h, cands, res) ranks ALL K
  candidates from a SINGLE encode of the current graph — no per-candidate env.residuals (the 111ms
  bottleneck greedy pays). Residual-free inference ⇒ ≈7× faster than greedy per decision.

GOAL-CONDITIONING (UVFA): the policy is conditioned on res = y − m(G_t) (fed to .score every step),
  so ONE trained policy serves arbitrary targets → generalizes to UNSEEN target vectors (eval split).

Reuses direction0/d0_common (D0Policy, _forward_pass, Encoder, greedy_select), poc/exp30_ablation
(SwapEnv/candidates/apply_swap), direction4/d4_tightband (run_traj/sat_traj/BAND_DEFS), exp_d5_1
(worst_scaled), exp37 (sample_targets), d5_io (checkpoints/manifests/self-describing CSV).

Judgment (§3 Stage-7a):
  - policy ≈/> greedy on sat AND ≈7× faster (wall-clock)  → learned AMORTIZED rewiring (path①, key).
  - policy > greedy on sat                                 → beat-greedy by direct terminal RL (path②).
  - policy generalizes to unseen targets                  → the ML contribution imitation couldn't give.

Usage:
    python direction5/exp_d5_7_scst_policy.py --smoke
    python direction5/exp_d5_7_scst_policy.py --seed 0 --bands u0.5 u0.4 --train-targets 16 \
        --eval-targets 20 --epochs 1500 --tag scst
"""
import argparse, glob, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, exp_d5_1_beam as B, d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d5-7")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV=d0.DEV
BANDS=["u0.5","u0.4","u0.3"]


def get_band(bname):
    if bname in TB.BAND_DEFS: return TB.BAND_DEFS[bname]
    return (np.full(5, float(bname[1:]), np.float32), "worst")


def rollout(policy, env, spec, cfg, band, seed, sample):
    """One trajectory under the CURRENT policy. Residual-free scoring (single encode/step).
       Returns (reward, sum_logp_tensor_or_None). reward = −min_t worst_scaled (higher=closer to band)."""
    G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes()
    best=B.worst_scaled(res,band); logps=[]
    for _t in range(cfg.T):
        fp=d0._forward_pass(policy,G,n,res,cfg,None,sign_flip=sample)   # sign_flip only when sampling (train)
        if fp is None: break
        h,cands,cf=fp
        scores=policy.score(h, torch.tensor(cands,device=DEV).long(), torch.tensor(res,device=DEV), cf, None)
        if sample:
            dist=torch.distributions.Categorical(logits=scores); idx=dist.sample(); logps.append(dist.log_prob(idx))
        else:
            with torch.no_grad(): idx=scores.argmax()
        base.apply_swap(G, cands[int(idx.item())]); res=env.residuals(G)
        ws=B.worst_scaled(res,band); best=min(best,ws)
        if ws<=1.0: break                                              # entered band → done
    sum_logp=torch.stack(logps).sum() if logps else None
    return -float(best), sum_logp


def train_scst(cfg, targets, band, epochs, seed):
    """Self-critical policy gradient: advantage = R(sample) − R(greedy-decode), same policy."""
    torch.manual_seed(seed)
    in_dim=4+(cfg.k_pe if cfg.pe!="none" else 0); policy=d0.D0Policy(in_dim,cfg).to(DEV)
    opt=torch.optim.Adam(policy.parameters(), lr=cfg.lr); rng=np.random.default_rng(seed); t0=time.time()
    specs=[base.make_spec(t) for t in targets]; envs=[base.SwapEnv(sp, forward_sweep=True) for sp in specs]
    win=[]
    for ep in range(epochs):
        ti=int(rng.integers(len(targets))); env=envs[ti]; sd=1000+seed*100+ti+ep*7
        R_s, logp = rollout(policy, env, specs[ti], cfg, band, sd, sample=True)     # sampled (grad)
        R_g, _    = rollout(policy, env, specs[ti], cfg, band, sd, sample=False)    # self-critic greedy
        win.append(1.0 if R_s>R_g else 0.0)
        if logp is None: continue
        adv=R_s-R_g                                                                 # SCST advantage
        loss=-(adv)*logp                                                            # reinforce sample iff it beat greedy
        opt.zero_grad(); loss.backward(); opt.step()
        if ep%200==0:
            wr=100*np.mean(win[-200:]) if win else 0.0
            log.info(f"    [scst] ep{ep} adv={adv:+.3f} loss={float(loss):+.3f} sample>greedy={wr:.0f}% ({time.time()-t0:.0f}s)")
    return policy


def precompute_baselines(cfg, eval_targets, seed0, greedy_k):
    """random/greedy trajectories are BAND-INDEPENDENT → compute once, score all bands via sat_traj."""
    rg=[]
    for ti,t in enumerate(eval_targets):
        spec=base.make_spec(t); sd=50_000+seed0*1000+ti
        rg.append((TB.run_traj("random",spec,cfg,sd), TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k)))
    return rg


def eval_sat(policy, cfg, eval_targets, band, seed0, rg):
    """learned is band-specific (policy trained per band); random/greedy reuse precomputed rg."""
    rr=gg=pp=0; nT=len(eval_targets)
    for ti,t in enumerate(eval_targets):
        spec=base.make_spec(t); sd=50_000+seed0*1000+ti
        rr+=TB.sat_traj(rg[ti][0],band); gg+=TB.sat_traj(rg[ti][1],band)
        pp+=TB.sat_traj(TB.run_traj("learned",spec,cfg,sd,policy=policy),band)      # residual-free amortized
    return 100*rr/nT, 100*gg/nT, 100*pp/nT


def run(seed, bands, train_targets, eval_targets, epochs, greedy_k, pe, tag, t_cap=None):
    cfg=d0.D0Config(encoder="gcn", pe=pe, lookahead=True)     # lookahead=True → cheap cand_feat into scorer
    if t_cap is not None: cfg.T=int(t_cap)                    # cap swap budget (smoke: keep rollouts short)
    knobs=dict(pe=pe,epochs=epochs,greedy_k=greedy_k,train_targets=train_targets,eval_targets=eval_targets,lookahead=True)
    d5_io.save_manifest("exp_d5_7", tag, dict(seed=seed, bands=list(bands), **knobs))
    ttargets=e37.sample_targets(train_targets, seed=1000+seed)                      # train split
    etargets=e37.sample_targets(eval_targets, seed=7000+seed)                       # UNSEEN target split
    rg=precompute_baselines(cfg, etargets, seed, greedy_k)                          # random/greedy once (band-indep)
    rows=[]
    for bname in bands:
        band=get_band(bname); t0=time.time()
        log.info(f"[seed{seed}] {bname}: training SCST policy ({epochs} ep, {train_targets} targets)…")
        policy=train_scst(cfg, ttargets, band, epochs, seed)
        d5_io.save_checkpoint(policy, "exp_d5_7", tag, seed, bname, meta=knobs)
        rnd,grd,pol=eval_sat(policy, cfg, etargets, band, seed, rg)
        row={"exp":"exp_d5_7","tag":tag,"seed":seed,"band":bname,"pe":pe,
             "random":round(rnd,1),"greedy":round(grd,1),"policy":round(pol,1),
             "policy_minus_greedy":round(pol-grd,1),"policy_minus_random":round(pol-rnd,1),
             "epochs":epochs,"train_targets":train_targets,"eval_targets":eval_targets}
        rows.append(row)
        log.info(f"[seed{seed}] band={bname}: random={rnd:.1f} greedy={grd:.1f} policy={pol:.1f} "
                 f"(p-greedy={pol-grd:+.1f}, p-random={pol-rnd:+.1f}) ({time.time()-t0:.0f}s)")
        pfx=f"{tag}_" if tag else ""; pd.DataFrame(rows).to_csv(R/f"exp_d5_7_{pfx}seed{seed}.csv",index=False)


def aggregate(tag=""):
    pfx=f"{tag}_" if tag else ""; fs=sorted(glob.glob(str(R/f"exp_d5_7_{pfx}seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/f"exp_d5_7_{pfx}raw.csv",index=False)
    cols=["random","greedy","policy","policy_minus_greedy","policy_minus_random"]
    g=df.groupby("band",sort=False)[cols]; mean=g.mean(); sd=g.std(ddof=1); n=g.size()
    agg=mean.round(1).reset_index(); agg["n_seeds"]=n.values
    for c in ["policy","policy_minus_greedy"]:
        agg[f"{c}_sd"]=sd[c].round(1).values; agg[f"{c}_se"]=(sd[c]/np.sqrt(n)).round(1).values
    agg.to_csv(R/f"exp_d5_7_{pfx}summary.csv",index=False)
    log.info(f"summary → exp_d5_7_{pfx}summary.csv:\n{agg.to_string(index=False)}")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--bands",type=str,nargs="+",default=BANDS)
    ap.add_argument("--train-targets",type=int,default=16); ap.add_argument("--eval-targets",type=int,default=20)
    ap.add_argument("--epochs",type=int,default=1500); ap.add_argument("--greedy-k",type=int,default=8)
    ap.add_argument("--pe",type=str,default="fiedler"); ap.add_argument("--tag",type=str,default="scst")
    ap.add_argument("--t-cap",type=int,default=None)      # cap swap budget (default=cfg.T=60)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        log.info("SMOKE: 3 train / 4 eval targets, 10 epochs, band u0.5, T=12")
        run(0, ["u0.5"], 3, 4, 10, 8, "fiedler", "smoke", t_cap=12); aggregate("smoke"); return
    if a.aggregate: aggregate(a.tag); return
    log.info(f"device={DEV} pe={a.pe} tag={a.tag}")
    run(a.seed, a.bands, a.train_targets, a.eval_targets, a.epochs, a.greedy_k, a.pe, a.tag, t_cap=a.t_cap)


if __name__=="__main__":
    main()
