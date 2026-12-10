"""
exp-d5-9 (direction5, C5): CURRICULUM — k=1 단일-metric 진단 (사용자 item1, 260710_NewExp §13).

WHY: 5-metric 동시 만족은 (i)stage 간섭 (ii)sparse reward로 너무 어려움 → SCST(S7a)가 죽음(≈random).
  DMGG는 **단일 metric(assortativity)**으로 성공. 그 간극이 curriculum이 메울 자리.
  k=1 진단 = "★단일 metric이면 학습(SCST 정책)이 random/greedy를 넘나?" — curriculum의 최소·최고정보 실험.
  결과 해석:
    - 어떤 j서 policy>greedy → 학습이 단일 metric은 풀 수 있음 → curriculum(k증가)로 확장 가치(경로② 재점화).
    - 전 j서 policy≈random<greedy → 단일 metric도 residual-free론 못 풂 → 근본 천장 확인(경로③ 강화).

설계: masked-target. 목표 y는 5D지만 **활성 metric j 하나만 만족 요구**. masked_worst=|res[j]|/factor[j], sat=≤1.
  - policy: SCST(residual-free scorer, exp_d5_7과 동일 구조)로 masked reward 학습, argmax 추론.
  - greedy: greedy_select(w=one-hot(j)) = metric j 전용 true 1-step. random: 무작위 swap.
재사용: d0(D0Policy·_forward_pass·greedy_select), exp30(SwapEnv·candidates·apply_swap·make_spec), e37, V4(get_band), d5_io.

Usage:
    python direction5/exp_d5_9_curriculum.py --smoke
    python direction5/exp_d5_9_curriculum.py --metrics 0 1 2 3 4 --seeds 0 1 2 --band u0.4 --epochs 300
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import exp_d5_4_value_policy as V4, d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d5-9")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV=d0.DEV
METRICS=["clustering","apl","modularity","spectral","assortativity"]      # res index 0..4


def masked_worst(res, factors, j):
    """single-metric worst-scaled: |res[j]|/factor[j] (≤1 = metric j satisfied)."""
    return abs(float(res[j]))/float(factors[j])


def onehot(j):
    w=np.zeros(5,np.float32); w[j]=1.0; return w


# ── policy rollout (SCST), masked to metric j ────────────────────────────────
def rollout(policy, env, cfg, factors, j, seed, sample):
    G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes()
    best=masked_worst(res,factors,j); logps=[]
    for _t in range(cfg.T):
        fp=d0._forward_pass(policy,G,n,res,cfg,None,sign_flip=sample)
        if fp is None: break
        h,cands,cf=fp
        scores=policy.score(h, torch.tensor(cands,device=DEV).long(), torch.tensor(res,device=DEV), cf, None)
        if sample:
            dist=torch.distributions.Categorical(logits=scores); idx=dist.sample(); logps.append(dist.log_prob(idx))
        else:
            with torch.no_grad(): idx=scores.argmax()
        base.apply_swap(G, cands[int(idx.item())]); res=env.residuals(G)
        w=masked_worst(res,factors,j); best=min(best,w)
        if w<=1.0: break
    return -best, (torch.stack(logps).sum() if logps else None)


def train_scst(cfg, targets, factors, j, epochs, seed):
    torch.manual_seed(seed)
    in_dim=4+(cfg.k_pe if cfg.pe!="none" else 0); policy=d0.D0Policy(in_dim,cfg).to(DEV)
    opt=torch.optim.Adam(policy.parameters(), lr=cfg.lr); rng=np.random.default_rng(seed); t0=time.time()
    specs=[base.make_spec(t) for t in targets]; envs=[base.SwapEnv(sp, forward_sweep=True) for sp in specs]
    for ep in range(epochs):
        ti=int(rng.integers(len(targets))); env=envs[ti]; sd=1000+seed*100+ti+ep*7
        R_s,logp=rollout(policy,env,cfg,factors,j,sd,sample=True)
        R_g,_  =rollout(policy,env,cfg,factors,j,sd,sample=False)
        if logp is None: continue
        loss=-(R_s-R_g)*logp
        opt.zero_grad(); loss.backward(); opt.step()
        if ep%150==0: log.info(f"      [d5_9 {METRICS[j]}] ep{ep} adv={R_s-R_g:+.3f} ({time.time()-t0:.0f}s)")
    return policy


# ── baseline rollouts (masked sat) ───────────────────────────────────────────
def sat_masked(traj_res, factors, j):
    return any(masked_worst(r,factors,j)<=1.0 for r in traj_res)


def baseline_traj(method, env, spec, cfg, seed, j, greedy_k):
    """random / greedy(w=one-hot j) trajectory → list of residuals for masked sat."""
    G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes(); abl=cfg.cand_cfg(); rr=random.Random(seed*11)
    traj=[res.copy()]; w=onehot(j)
    for _t in range(cfg.T):
        cands,_=base.candidates_for(G,n,abl)
        if not cands: break
        if method=="random": idx=rr.randrange(len(cands))
        else:               idx=d0.greedy_select(env,G,res,cands,w,greedy_k)   # metric-j greedy
        base.apply_swap(G,cands[idx]); res=env.residuals(G); traj.append(res.copy())
    return traj


def policy_traj(policy, env, cfg, seed, factors, j):
    G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes(); traj=[res.copy()]
    for _t in range(cfg.T):
        fp=d0._forward_pass(policy,G,n,res,cfg,None,sign_flip=False)
        if fp is None: break
        h,cands,cf=fp
        with torch.no_grad():
            scores=policy.score(h, torch.tensor(cands,device=DEV).long(), torch.tensor(res,device=DEV), cf, None)
            idx=int(scores.argmax().item())
        base.apply_swap(G,cands[idx]); res=env.residuals(G); traj.append(res.copy())
    return traj


def run(metrics, seeds, bname, train_targets, eval_targets, epochs, greedy_k, tag, t_cap=None):
    cfg=d0.D0Config(encoder="gcn", pe="fiedler", lookahead=True)
    if t_cap is not None: cfg.T=int(t_cap)
    factors,_=V4.get_band(bname)
    knobs=dict(band=bname,epochs=epochs,greedy_k=greedy_k,train_targets=train_targets,eval_targets=eval_targets)
    d5_io.save_manifest("exp_d5_9", tag, dict(metrics=[METRICS[j] for j in metrics], seeds=list(seeds), **knobs))
    rows=[]
    for j in metrics:
        for seed in seeds:
            ttargets=e37.sample_targets(train_targets, seed=1000+seed)
            etargets=e37.sample_targets(eval_targets, seed=7000+seed)
            t0=time.time()
            policy=train_scst(cfg, ttargets, factors, j, epochs, seed)
            rnd=gg=pp=0; nT=len(etargets)
            for ti,t in enumerate(etargets):
                spec=base.make_spec(t); env=base.SwapEnv(spec, forward_sweep=True); sd=50_000+seed*1000+ti
                rnd+=sat_masked(baseline_traj("random",env,spec,cfg,sd,j,greedy_k),factors,j)
                gg +=sat_masked(baseline_traj("greedy",env,spec,cfg,sd,j,greedy_k),factors,j)
                pp +=sat_masked(policy_traj(policy,env,cfg,sd,factors,j),factors,j)
            row={"exp":"exp_d5_9","tag":tag,"metric":METRICS[j],"metric_idx":j,"seed":seed,"band":bname,
                 "random":round(100*rnd/nT,1),"greedy":round(100*gg/nT,1),"policy":round(100*pp/nT,1),
                 "policy_minus_greedy":round(100*(pp-gg)/nT,1),"policy_minus_random":round(100*(pp-rnd)/nT,1)}
            rows.append(row)
            log.info(f"[{METRICS[j]} seed{seed}] random={row['random']} greedy={row['greedy']} policy={row['policy']} "
                     f"(p-greedy={row['policy_minus_greedy']:+}, p-random={row['policy_minus_random']:+}) ({time.time()-t0:.0f}s)")
            pfx=f"{tag}_" if tag else ""; pd.DataFrame(rows).to_csv(R/f"exp_d5_9_{pfx}raw.csv",index=False)
    aggregate(tag)


def aggregate(tag=""):
    pfx=f"{tag}_" if tag else ""; f=R/f"exp_d5_9_{pfx}raw.csv"
    if not f.exists(): log.error("no results"); return
    df=pd.read_csv(f); cols=["random","greedy","policy","policy_minus_greedy","policy_minus_random"]
    g=df.groupby("metric",sort=False)[cols]; mean=g.mean().round(1); sd=g.std(ddof=1).round(1); n=g.size()
    out=mean.reset_index(); out["n_seeds"]=n.values
    for c in ["policy_minus_greedy","policy_minus_random"]: out[f"{c}_sd"]=sd[c].values
    out.to_csv(R/f"exp_d5_9_{pfx}summary.csv",index=False)
    log.info(f"summary → exp_d5_9_{pfx}summary.csv:\n{out.to_string(index=False)}")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--metrics",type=int,nargs="+",default=[0,1,2,3,4]); ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    ap.add_argument("--band",type=str,default="u0.4"); ap.add_argument("--train-targets",type=int,default=16)
    ap.add_argument("--eval-targets",type=int,default=20); ap.add_argument("--epochs",type=int,default=300)
    ap.add_argument("--greedy-k",type=int,default=8); ap.add_argument("--tag",type=str,default="curric1")
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        log.info("SMOKE: metric 0(clustering), seed0, band u0.4, 15 epochs, 4 eval, T=12")
        run([0],[0],"u0.4",3,4,15,8,"smoke",t_cap=12); return
    if a.aggregate: aggregate(a.tag); return
    log.info(f"device={DEV} metrics={[METRICS[j] for j in a.metrics]} band={a.band}")
    run(a.metrics, a.seeds, a.band, a.train_targets, a.eval_targets, a.epochs, a.greedy_k, a.tag)


if __name__=="__main__":
    main()
