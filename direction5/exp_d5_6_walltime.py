"""
exp-d5-6 (direction5, STAGE-6): WALL-CLOCK / COST-vs-QUALITY of the value-augmented policy.

WHY (핵심 질문, 260709_결과.md '비판적 검토' (b)):
  value가 greedy를 '탐색을 싸게 amortize'한다고 주장하려면, value의 추론 비용이 실제로 싸야 한다.
  그런데 value_traj(exp_d5_4)의 추론은 후보마다:
      swap 적용 → env.residuals(G)            ← greedy와 '똑같은' TRUE metric 재계산
                → node_features(pe=fiedler)   ← 라플라시안 고유분해 O(N^3)
                → GNN forward
  즉 value = greedy가 하는 것 + (Fiedler eig + GNN). ⇒ value는 greedy보다 '더 비싸다'는 가설.
  amortization이 성립하는 유일한 축은 value vs BEAM(다단계 탐색). 이 스크립트는 random/greedy/value/beam을
  '비용 × 품질' 평면에 올려, value가 Pareto 프론티어에 있는지(아니면 greedy가 지배하는지)를 정직하게 측정한다.

무엇을 재나:
  [A] 궤적당 wall-clock + 만족률 (N=200, 실제 env·checkpoint): method별 total_s / 결정수 / ms·결정 / sat_rate.
  [B] 결정당 비용 분해 (N=200): env.residuals vs node_features(fiedler) vs node_features(none) vs laplacian_pe(eig) vs GNN forward.
  [C] eig/PE 비용의 N-스케일링 (합성 WS 그래프): laplacian_pe(=Fiedler eig, O(N^3))가 N에 따라 어떻게 커지나.
      → 큰 N에서 value의 후보평가 비용이 greedy보다 더 빨리 폭발함을 보인다(= as-is 구현으론 amortization 불가).

저장(실험가이드2 규약): exp_d5_6_walltime_traj.csv (A), _decomp.csv (B), _scaling.csv (C), manifest(JSON).
재현: checkpoint(exp_d5_4_wide12_seed<S>_band<B>.pt) 재사용. 시드/타깃은 exp_d5_4의 eval 세트와 동일(seed=7000+s).

Usage:
    python direction5/exp_d5_6_walltime.py --tag wide12 --seed 0 --band u0.5 --targets 5 --reps 30
    python direction5/exp_d5_6_walltime.py --smoke
"""
import argparse, logging, sys, time, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, exp_d5_1_beam as B, d5_io
import exp_d5_4_value_policy as V           # reuse ValueNet / value_traj / get_band
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log=logging.getLogger("d5-6"); R=Path(__file__).parent/"results"; DEV=d0.DEV


def load_value_net(cfg, tag, seed, band):
    """Rebuild ValueNet and load trained weights from the saved checkpoint (exp_d5_4)."""
    ck=d5_io.load_checkpoint("exp_d5_4", tag, seed, band, map_location=DEV)
    if ck is None: return None
    in_dim=4+(cfg.k_pe if cfg.pe!="none" else 0); net=V.ValueNet(in_dim,cfg).to(DEV)
    net.load_state_dict(ck["state_dict"]); net.eval(); return net


def time_call(fn, reps):
    """median + mean wall-clock (ms) of fn() over reps calls (1 warmup)."""
    fn()
    ts=[]
    for _ in range(reps):
        t0=time.perf_counter(); fn(); ts.append((time.perf_counter()-t0)*1e3)
    return statistics.median(ts), float(np.mean(ts))


def beam_timed(spec, band, T, b, k_expand, seed):
    """Mirror exp_d5_1.beam_plan but also return the number of beam ROUNDS actually
    executed (it early-stops on satisfaction) → honest per-decision cost for beam."""
    import random as _r
    env=base.SwapEnv(spec); G0,res0=env.reset(seed); G0=G0.copy(); n=G0.number_of_nodes()
    abl=base.Ablation("d5",k_pe=6,frac_bridge=0.5); _r.seed(seed)
    if TB.sat_band(res0,band): return True, 1
    beam=[(G0, B.worst_scaled(res0,band))]; rounds=0
    for t in range(T):
        rounds+=1; children=[]
        for (G,_) in beam:
            cands,_=base.candidates_for(G,n,abl)
            if not cands: continue
            pool=cands if len(cands)<=k_expand else _r.sample(cands,k_expand)
            for (a,bb,c,d) in pool:
                G.remove_edge(a,bb); G.remove_edge(c,d); G.add_edge(a,d); G.add_edge(c,bb)
                r=env.residuals(G); conn=nx.is_connected(G); sc=B.worst_scaled(r,band)
                if conn: children.append((G.copy(), sc, bool(sc<=1.0)))
                G.remove_edge(a,d); G.remove_edge(c,bb); G.add_edge(a,bb); G.add_edge(c,d)
        if not children: break
        children.sort(key=lambda x:x[1])
        if children[0][2]: return True, rounds
        beam=[(gc,sc) for gc,sc,ok in children[:b]]
    return any(TB.sat_band(env.residuals(g),band) for g,_ in beam), rounds


# ── [A] trajectory wall-clock + satisfaction ──────────────────────────────────
def traj_walltime(net, cfg, band, targets, seed0, value_k, greedy_k, beam_b, beam_kx):
    rows=[]
    methods=["random","greedy","value","beam"] if net is not None else ["random","greedy","beam"]
    for name in methods:
        tot=0.0; dec=0; sat=0
        for ti,t in enumerate(targets):
            spec=base.make_spec(t); sd=seed0+ti
            t0=time.perf_counter()
            if name=="random":
                traj=TB.run_traj("random",spec,cfg,sd);            ok=TB.sat_traj(traj,band); nd=len(traj)-1
            elif name=="greedy":
                traj=TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k); ok=TB.sat_traj(traj,band); nd=len(traj)-1
            elif name=="value":
                traj=V.value_traj(net,spec,cfg,sd,band,value_k);   ok=TB.sat_traj(traj,band); nd=len(traj)-1
            else:  # beam — the expensive multi-step search (Stage-1 planner), early-stops on sat
                ok,nd=beam_timed(spec,band,cfg.T,beam_b,beam_kx,sd); ok=bool(ok)
            dt=time.perf_counter()-t0
            tot+=dt; dec+=nd; sat+=int(ok)
        nT=len(targets)
        rows.append(dict(method=name, targets=nT, total_s=round(tot,3),
                         decisions=dec, ms_per_decision=round(1e3*tot/max(dec,1),3),
                         s_per_target=round(tot/nT,3), sat_rate=round(100*sat/nT,1)))
        log.info(f"  [A] {name:7s}: {1e3*tot/max(dec,1):8.2f} ms/decision  {tot/nT:6.3f} s/target  sat={100*sat/nT:5.1f}%")
    return rows


# ── [B] per-candidate cost decomposition @ N=200 ──────────────────────────────
def decision_decomp(net, cfg, target, seed, reps):
    spec=base.make_spec(target); env=base.SwapEnv(spec, forward_sweep=True)
    G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes()
    cfg_none=d0.D0Config(encoder="gcn", pe="none", lookahead=False)
    prim={}
    prim["residuals (greedy/cand)"]     = time_call(lambda: env.residuals(G), reps)
    prim["node_features fiedler"]       = time_call(lambda: d0.node_features(G,n,cfg), reps)
    prim["node_features none"]          = time_call(lambda: d0.node_features(G,n,cfg_none), reps)
    prim["laplacian_pe (Fiedler eig)"]  = time_call(lambda: base.laplacian_pe(G,n,cfg.k_pe), reps)
    def _vscore():
        X=torch.tensor(d0.node_features(G,n,cfg),device=DEV); An=d0.norm_adj_dev(G,n)
        with torch.no_grad(): net.forward(An,An,X,torch.tensor(res,device=DEV))
    if net is not None:
        prim["value score (feat+GNN)/cand"]=time_call(_vscore, reps)
    rows=[dict(N=n, primitive=k, ms_median=round(v[0],4), ms_mean=round(v[1],4)) for k,v in prim.items()]
    for r in rows: log.info(f"  [B] N={r['N']}  {r['primitive']:30s} {r['ms_median']:8.3f} ms")
    return rows


# ── [C] eig / PE cost scaling with N (synthetic WS) ───────────────────────────
def eig_scaling(cfg, Ns, k_ws, p_ws, reps):
    cfg_none=d0.D0Config(encoder="gcn", pe="none", lookahead=False)
    rows=[]
    for N in Ns:
        G=nx.watts_strogatz_graph(N, k_ws, p_ws, seed=0)
        lap=time_call(lambda: base.laplacian_pe(G,N,cfg.k_pe), reps)
        ff =time_call(lambda: d0.node_features(G,N,cfg), reps)
        nf =time_call(lambda: d0.node_features(G,N,cfg_none), reps)
        rows.append(dict(N=N, laplacian_pe_ms=round(lap[0],4), feat_fiedler_ms=round(ff[0],4),
                         feat_none_ms=round(nf[0],4), eig_overhead_ms=round(ff[0]-nf[0],4)))
        log.info(f"  [C] N={N:5d}  eig(Fiedler)={lap[0]:8.3f} ms  feat_fiedler={ff[0]:8.3f}  feat_none={nf[0]:7.3f}  eig_overhead={ff[0]-nf[0]:8.3f}")
    return rows


def run(tag, seed, band, n_targets, reps, value_k, greedy_k, beam_b, beam_kx, scaling_Ns):
    cfg=d0.D0Config(encoder="gcn", pe="fiedler", lookahead=False)
    knobs=dict(seed=seed, band=band, n_targets=n_targets, reps=reps, value_k=value_k,
               greedy_k=greedy_k, beam_b=beam_b, beam_kx=beam_kx, T=cfg.T, scaling_Ns=scaling_Ns)
    d5_io.save_manifest("exp_d5_6", tag, knobs)
    net=load_value_net(cfg, tag, seed, band)
    if net is None: log.warning(f"no checkpoint exp_d5_4/{tag}/seed{seed}/{band} — [A]/[B] value rows skipped")
    bnd=V.get_band(band)
    targets=e37.sample_targets(n_targets, seed=7000+seed)          # SAME eval set as exp_d5_4
    seed0=50_000+seed*1000

    log.info(f"== [A] trajectory wall-clock  (band={band}, {n_targets} targets, N=200) ==")
    a=traj_walltime(net,cfg,bnd,targets,seed0,value_k,greedy_k,beam_b,beam_kx)
    log.info(f"== [B] per-candidate cost decomposition (N=200) ==")
    b=decision_decomp(net,cfg,targets[0],seed0,reps)
    log.info(f"== [C] Fiedler-eig cost scaling with N ==")
    c=eig_scaling(cfg, scaling_Ns, 6, 0.3, max(5,reps//3))

    pfx=f"{tag}_" if tag else ""
    for k,v in [("cost_traj",a),("cost_decomp",b),("cost_scaling",c)]:
        for r in v: r.update(dict(exp="exp_d5_6", tag=tag, seed=seed))
        pd.DataFrame(v).to_csv(R/f"exp_d5_6_{pfx}{k}.csv", index=False)
    log.info(f"saved: exp_d5_6_{pfx}{{cost_traj,cost_decomp,cost_scaling}}.csv + manifests/{d5_io.run_id('exp_d5_6',tag)}.json")

    # honest verdict line for the log
    d={r['method']:r for r in a}
    if 'greedy' in d and 'value' in d:
        gd=d['greedy']; vv=d['value']
        dom = (gd['ms_per_decision']<=vv['ms_per_decision']) and (gd['sat_rate']>=vv['sat_rate'])
        log.info("="*80)
        log.info(f"VERDICT: greedy {gd['ms_per_decision']}ms/dec·sat{gd['sat_rate']}%  vs  value {vv['ms_per_decision']}ms/dec·sat{vv['sat_rate']}%"
                 f"  → {'greedy Pareto-DOMINATES value (더 싸고 더 정확)' if dom else 'value가 Pareto 프론티어에 있음(비용 또는 품질 우위)'}")
        log.info("="*80)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--tag",default="wide12"); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--band",default="u0.5"); ap.add_argument("--targets",type=int,default=5)
    ap.add_argument("--reps",type=int,default=30); ap.add_argument("--value-k",type=int,default=6)
    ap.add_argument("--greedy-k",type=int,default=8); ap.add_argument("--beam-b",type=int,default=4)
    ap.add_argument("--beam-kx",type=int,default=6)
    ap.add_argument("--scaling-Ns",type=int,nargs="+",default=[100,200,400,800])
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:                                    # exercise the real checkpoint/value path (seed0 done)
        run("wide12",0,"u0.5",2,5,6,8,4,6,[100,200]); return
    run(a.tag,a.seed,a.band,a.targets,a.reps,a.value_k,a.greedy_k,a.beam_b,a.beam_kx,a.scaling_Ns)


if __name__=="__main__":
    main()
