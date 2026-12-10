"""
exp-d4-2 (direction4, future-work #2): put the now-accurate DMoN modularity gradient
(d3-3, spearman 0.97) into gradient-guided generation. Previously modularity was left
to the warm start (weight 0) because its surrogate was unreliable. Now we add a
differentiable DMoN-Q term to the guidance loss and ask: does accurate Q-guidance
improve satisfaction — especially on Q-demanding targets?

DMoN-Q surrogate wrt soft adjacency A: optimize a soft K-way assignment S (few steps,
detached from A) to maximize soft modularity, then return Q_soft(A, S.detach()) which
is differentiable in A. Added to the exp-d1-6 accurate-surrogate guided swaps.

Compares: random / guided_noQ (C,APL,lambda2 only) / guided_DMoNQ (adds Q gradient).
Reuses direction2 exp_d1_6 + d2_surrogates + direction3 exp_d3_3 (dmon_modularity).
Usage:
    python direction4/exp_d4_2_dmon_guidance.py --smoke
    python direction4/exp_d4_2_dmon_guidance.py --targets 60 --K 8 --steps 60 --seed 0 --aggregate
    python direction4/exp_d4_2_dmon_guidance.py --u12 --smoke                       # ★통일 경로 검증
    python direction4/exp_d4_2_dmon_guidance.py --u12 --seed 0 --tag u12            # ★통일: U12 12밴드(멱등)
    python direction4/exp_d4_2_dmon_guidance.py --u12 --aggregate --tag u12         # 취합+260807_E5_guidance.md
"""
import argparse, glob, logging, random, sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction1"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction2")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction3"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37
import d1_generate as G1, d2_surrogates as S2, exp_d3_3_dmon_modularity as D3
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-2")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=base.KEYS; TOL=base.TOL; DEV=S2.DEV
# ── 통일 프로토콜(E5 승급, --u12): 12밴드 grid·held-out 타깃(7000+s)·결과는 direction5/results ──
# guidance는 one-shot 생성기(swap 궤적 아님) → d5_50 ERGM처럼 최종 그래프의 worst-scaled residual로 밴드 채점.
sys.path.insert(0, str(Path(__file__).parent.parent/"direction5"))
U12=["u1.0","u0.8","u0.6","u0.5","u0.45","u0.4","u0.35","u0.3","u0.25","u0.2","u0.15","u0.1"]
BV={b:float(b[1:]) for b in U12}


def dmon_Q(A, K=8, iters=40):
    """Differentiable DMoN modularity of soft adjacency A (S optimized then detached)."""
    n=A.shape[0]; Ad=A.detach()
    torch.manual_seed(0); logits=torch.randn(n,K,device=A.device,requires_grad=True)
    opt=torch.optim.Adam([logits],lr=0.1); sk=float(np.sqrt(K))
    for _ in range(iters):
        S=torch.softmax(logits,1); q=D3.dmon_modularity(Ad,S); coll=sk/n*torch.linalg.norm(S.sum(0))-1.0
        loss=-q+0.7*coll; opt.zero_grad(); loss.backward(); opt.step()
    S=torch.softmax(logits.detach(),1)
    return D3.dmon_modularity(A, S)     # differentiable in A, S fixed


def guided(target, seed, steps, use_Q):
    G0=G1._largest_cc(G1.warm_start_graph(target,seed)); Gg=G0.copy(); n=Gg.number_of_nodes()
    tgt={k:float(target[k]) for k in KEYS}; abl=base.Ablation("d42",k_pe=6,frac_bridge=0.5); random.seed(seed)
    W={"clustering":1.0,"avg_path_length":1.0,"spectral_gap":1.0}
    for _ in range(steps):
        A=S2.to_soft_adj(Gg,n).float().clone().requires_grad_(True); loss=0.0
        for k in W:
            sk=S2.SURROGATES[k](A); loss=loss+W[k]*((sk-tgt[k])/TOL[k])**2
        if use_Q:
            q=dmon_Q(A); loss=loss+1.0*((q-tgt["modularity"])/TOL["modularity"])**2
        g,=torch.autograd.grad(loss,A); gnp=g.detach()
        cands,_=base.candidates_for(Gg,n,abl)
        if not cands: break
        best,bv=None,1e18
        for (a,b,c,d) in cands:
            dl=float(gnp[a,d]+gnp[c,b]-gnp[a,b]-gnp[c,d])
            if dl<bv: bv,best=dl,(a,b,c,d)
        if best is None or bv>=0: break
        a,b,c,d=best; Gg.remove_edge(a,b); Gg.remove_edge(c,d); Gg.add_edge(a,d); Gg.add_edge(c,b)
        if not nx.is_connected(Gg):
            Gg.remove_edge(a,d); Gg.remove_edge(c,b); Gg.add_edge(a,b); Gg.add_edge(c,d)
    m=base.compute_metrics(Gg,KEYS); res={k:(m[k]-tgt[k])/TOL[k] for k in KEYS}
    return Gg,res,bool(nx.is_connected(Gg))


def _random(t,seed):
    env=base.SwapEnv(base.make_spec(t)); Gg,res=env.reset(seed); Gg=Gg.copy(); n=Gg.number_of_nodes()
    abl=base.Ablation("r",learned=False,frac_bridge=0.0); random.seed(seed)
    for _ in range(base.T_SWAPS):
        cands,_=base.candidates_for(Gg,n,abl)
        if not cands: break
        base.apply_swap(Gg,cands[random.randrange(len(cands))]); res=env.residuals(Gg)
        if np.all(np.abs(res)<=1.0): break
    m=base.compute_metrics(Gg,KEYS); return Gg,{k:(m[k]-t[k])/TOL[k] for k in KEYS},bool(nx.is_connected(Gg))


def run(n_targets,K,steps,seed):
    targets=e37.sample_targets(n_targets,seed=seed); rows=[]
    for ti,t in enumerate(targets):
        for method in ("random","guided_noQ","guided_DMoNQ"):
            gs=[]; sat=0; qsat=0
            for k in range(K):
                sd=seed*10000+ti*100+k
                if method=="random": Gd,res,c=_random(t,sd)
                elif method=="guided_noQ": Gd,res,c=guided(t,sd,steps,use_Q=False)
                else: Gd,res,c=guided(t,sd,steps,use_Q=True)
                ok=G1.satisfied(res,connected=c)
                if ok: gs.append(Gd)
                sat+=ok; qsat+=int(abs(res["modularity"])<=1.0)
            div=float(np.mean([G1.graph_distance(a,b) for a,b in itertools.combinations(gs,2)])) if len(gs)>=2 else 0.0
            rows.append({"target":ti,"method":method,"sat_rate":round(100*sat/K,1),
                         "q_sat":round(100*qsat/K,1),"distinct":len(gs),"diversity":round(div,3)})
        if (ti+1)%10==0: log.info(f"  {ti+1}/{n_targets}")
    pd.DataFrame(rows).to_csv(R/f"exp_d4_2_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_2_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_2_raw.csv",index=False)
    log.info("\n"+"="*64); log.info(f"exp-d4-2 DMoN-Q guidance ({df['target'].nunique()} targets)"); log.info("="*64)
    summ=[]
    for meth in ("random","guided_noQ","guided_DMoNQ"):
        s=df[df.method==meth]; summ.append({"method":meth,"sat_rate":round(s.sat_rate.mean(),1),
            "q_sat":round(s.q_sat.mean(),1),"distinct":round(s.distinct.mean(),2),"diversity":round(s.diversity.mean(),3)})
        log.info(f"  {meth:<14} sat={summ[-1]['sat_rate']:5.1f}%  Q-sat={summ[-1]['q_sat']:5.1f}%  distinct={summ[-1]['distinct']:.2f}  div={summ[-1]['diversity']:.3f}")
    pd.DataFrame(summ).to_csv(R/"exp_d4_2_summary.csv",index=False)
    log.info("  → DMoN-Q 추가로 sat·Q-sat이 guided_noQ보다 오르면 '정확 Q surrogate가 guidance에 기여' 실증.")


def run_u12(seed,n_targets,K,steps,tag):
    """★통일 프로토콜 1-seed(멱등): held-out 타깃(e37 seed 7000+s, 학습 없음→전부 eval)에 대해
    random/guided_noQ/guided_DMoNQ × K restart → 최종 그래프 worst-scaled residual로 U12 12밴드 채점.
    seed별 CSV(direction5/results) 존재 시 스킵."""
    import time, d5_io
    p=d5_io.RES/f"exp_d4_2_{tag}_seed{seed}.csv"
    if p.exists() and p.stat().st_size>0: log.info(f"[skip] {p.name} exists"); return
    targets=e37.sample_targets(n_targets,seed=7000+seed)
    rows=[]; t0=time.time()
    for ti,t in enumerate(targets):
        for method in ("random","guided_noQ","guided_DMoNQ"):
            worsts=[]
            for k in range(K):
                sd=(7000+seed)*10000+ti*100+k
                if method=="random": _G,res,c=_random(t,sd)
                else: _G,res,c=guided(t,sd,steps,use_Q=(method=="guided_DMoNQ"))
                w=max(abs(v) for v in res.values())
                worsts.append(w if (c and np.isfinite(w)) else 1e9)
            for b in U12:
                rows.append(dict(exp="exp_d4_2",tag=tag,seed=seed,ti=ti,method=method,band=b,
                                 sat_rate=round(100.0*float(np.mean([w<=BV[b] for w in worsts])),1),
                                 K=K,steps=steps,n_targets=n_targets))
        if (ti+1)%5==0 or ti+1==n_targets: log.info(f"  [s{seed}] {ti+1}/{n_targets} ({time.time()-t0:.0f}s)")
    pd.DataFrame(rows).to_csv(p,index=False)
    log.info(f"[seed{seed}] wrote {p} ({time.time()-t0:.0f}s)")


def aggregate_u12(tag):
    """seed별 CSV 취합 → raw/summary(direction5/results) + direction5/260807_E5_guidance.md(구 프로토콜 대조)."""
    import d5_io
    fs=sorted(d5_io.RES.glob(f"exp_d4_2_{tag}_seed*.csv"))
    if not fs: log.error(f"[aggregate] no per-seed files for tag={tag}"); return
    raw=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
    raw.to_csv(d5_io.RES/f"exp_d4_2_{tag}_raw.csv",index=False)
    per=raw.groupby(["method","band","seed"])["sat_rate"].mean().reset_index()   # seed 내 타깃평균
    g=per.groupby(["method","band"])["sat_rate"]
    summ=g.mean().round(1).reset_index().rename(columns={"sat_rate":"sat"})
    summ["sat_sd"]=g.std(ddof=1).round(1).values; summ["n_seeds"]=g.size().values
    summ.to_csv(d5_io.RES/f"exp_d4_2_{tag}_summary.csv",index=False)
    name="260807_E5_guidance"+("_smoke" if "smoke" in (tag or "") else "")
    ns=raw["seed"].nunique()
    L=[f"# 260807_E5_guidance.md — 미분가능 guidance(DMoN-Q) 통일 프로토콜 승급 (tag={tag})\n",
       f"> exp_d4_2_dmon_guidance.py --u12 --seed S(멱등) + --u12 --aggregate. {ns}seed × 12밴드(U12) × "
       f"held-out WS 타깃(e37 seed 7000+s). ★프로토콜 주의: guidance는 one-shot 생성기 — swap 궤적의 anytime "
       f"만족이 아니라 최종 그래프의 worst-scaled residual로 밴드 채점(d5_50 ERGM과 동일 규약). "
       f"비연결 그래프는 전 밴드 불만족 처리.\n",
       "## 통일 결과 (시드평균 sat%, method × band)\n"]
    piv=summ.pivot(index="band",columns="method",values="sat").reindex(U12)
    cols=[c for c in ("random","guided_noQ","guided_DMoNQ") if c in piv.columns]
    L+=["| band | "+" | ".join(cols)+" |","|---|"+"---|"*len(cols)]
    for b,r in piv.iterrows():
        L.append(f"| {b} | "+" | ".join(f"{r[c]:.1f}" for c in cols)+" |")
    old=R/"exp_d4_2_summary.csv"
    if old.exists():
        od=pd.read_csv(old)
        L+=["\n## 구 프로토콜 대조 (direction4/results/exp_d4_2_summary.csv: 2seed·u1.0 단일밴드·타깃 seed=s)\n",
            "| method | sat(구, u1.0) | sat(신, u1.0) |","|---|---|---|"]
        for _,o in od.iterrows():
            m=o["method"]
            new=piv.loc["u1.0",m] if ("u1.0" in piv.index and m in piv.columns) else float("nan")
            L.append(f"| {m} | {o['sat_rate']:.1f} | {new:.1f} |")
    L.append(f"\nraw=`direction5/results/exp_d4_2_{tag}_raw.csv`, summary=`direction5/results/exp_d4_2_{tag}_summary.csv`.")
    (Path(__file__).parent.parent/"direction5"/f"{name}.md").write_text("\n".join(L),encoding="utf-8")
    log.info(f"[aggregate] {tag}: {len(fs)} seeds → wrote direction5/{name}.md")
    return summ


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--targets",type=int,default=60); ap.add_argument("--K",type=int,default=8)
    ap.add_argument("--steps",type=int,default=60); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--u12",action="store_true",help="★통일 프로토콜(12밴드 U12·held-out 7000+s·멱등 seed CSV)")
    ap.add_argument("--tag",type=str,default="u12")
    a=ap.parse_args()
    if a.u12:
        import d5_io
        if a.smoke:
            log.info(f"SMOKE(통일 경로) device={DEV}: 1seed, 2 targets, K=2, steps=15")
            (d5_io.RES/"exp_d4_2_smoke_seed0.csv").unlink(missing_ok=True)
            run_u12(0,2,2,15,"smoke"); aggregate_u12("smoke"); return
        if a.aggregate: aggregate_u12(a.tag); return
        log.info(f"★통일 1-seed device={DEV}: seed={a.seed} targets={a.targets} K={a.K} steps={a.steps} tag={a.tag}")
        run_u12(a.seed,a.targets,a.K,a.steps,a.tag); return
    if a.smoke: a.targets=2; a.K=2; a.steps=15
    log.info(f"device={DEV}"); run(a.targets,a.K,a.steps,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
