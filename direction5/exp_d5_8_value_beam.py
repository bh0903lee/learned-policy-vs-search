"""
exp-d5-8 (direction5, STAGE-7b/C2): VALUE-GUIDED BEAM SEARCH — the last greedy-beating candidate.

WHY (260710_NewExp.md §8-9, item2/4):
  전 프로그램서 greedy를 넘긴 건 오직 beam-search(exp_d5_1, +13pp, TRUE-metric 다단계 탐색). 학습 1-step
  (value Stage4 / SCST Stage7a)은 전부 greedy 미달. ⟹ greedy를 넘을 유일 희망은 "탐색을 학습으로".
  Stage4 value V(G,res)=beam-도달가치를 근시안적 1-step-argmin으로만 썼다(모순). 여기선 SAME V를 재학습 없이
  **depth-d beam으로 감싼다**(AlphaZero/ExIt: 비근시안 가치는 lookahead로 써야 값한다).

핵심 검증 질문:
  (Q1) value-beam(depth≥2)이 value-1step(Stage4)보다 오르나?  → V를 search로 쓰는 게 이득인가.
  (Q2) 얕은 value-beam이 깊은 beam-true(greedy 초월자)에 붙나?  → V가 탐색깊이를 amortize하나(핵심).
  (Q3) value-beam이 greedy를 넘나?  → 넘으면 경로②(beyond-greedy) 성공, 아니면 C2도 사망→경로③/④.

재사용: exp_d5_4(value_of·get_band·value_traj·ValueNet), exp_d5_1(beam_plan=beam-true·worst_scaled),
d4_tightband(run_traj greedy/random·sat_traj), d5_io(checkpoint 로드), exp_d5_6(load_value_net 패턴).
★재학습 없음 — exp_d5_4_wide12 checkpoint 로드. inference-only라 저비용(item8: 소규모).

Usage:
    python direction5/exp_d5_8_value_beam.py --smoke
    python direction5/exp_d5_8_value_beam.py --tag vbeam --seeds 0 1 2 --bands u0.5 u0.4 u0.3 --depths 1 2 3
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, exp_d5_1_beam as B, exp_d5_4_value_policy as V4, d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d5-8")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV=d0.DEV


def load_value_net(cfg, tag, seed, band):
    ck=d5_io.load_checkpoint("exp_d5_4", tag, seed, band, map_location=DEV)
    if ck is None: return None
    in_dim=4+(cfg.k_pe if cfg.pe!="none" else 0); net=V4.ValueNet(in_dim,cfg).to(DEV)
    net.load_state_dict(ck["state_dict"]); net.eval(); return net


def value_beam_traj(net, spec, cfg, band, seed, width, depth, value_k):
    """Receding-horizon value-guided beam POLICY: each step run a depth-d beam whose children are
       ranked by the LEARNED value V(G',res') (not true worst_scaled), execute the FIRST action of the
       best path, replan. depth=1 reduces to Stage4 value-1step. Returns residual trajectory."""
    env=base.SwapEnv(spec, forward_sweep=True); G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes()
    abl=cfg.cand_cfg(); rr=random.Random(seed*19); traj=[res.copy()]
    for _t in range(cfg.T):
        if B.worst_scaled(res,band)<=1.0: break
        cands,_=base.candidates_for(G,n,abl)
        if not cands: break
        pool=cands if len(cands)<=value_k else rr.sample(cands,value_k)
        # beam over depth, ranking leaves by V; track first action taken from root
        beams=[]                                  # (G_copy, res, first_action, V_of_state)
        for sw in pool:
            a,bb,c,d=sw; G.remove_edge(a,bb);G.remove_edge(c,d);G.add_edge(a,d);G.add_edge(c,bb)
            if nx.is_connected(G):
                rp=env.residuals(G); beams.append((G.copy(), rp, sw, V4.value_of(net,G,n,rp,cfg)))
            G.remove_edge(a,d);G.remove_edge(c,bb);G.add_edge(a,bb);G.add_edge(c,d)
        if not beams: break
        beams.sort(key=lambda x:x[3]); beams=beams[:width]                # keep width best by V
        for _dd in range(depth-1):                                        # extend each beam by 1, rerank by V
            nxt=[]
            for (Gb,rb,first,_v) in beams:
                cb,_=base.candidates_for(Gb,n,abl)
                if not cb: nxt.append((Gb,rb,first,_v)); continue
                pb=cb if len(cb)<=value_k else rr.sample(cb,value_k)
                for sw in pb:
                    a,bb,c,d=sw; Gb.remove_edge(a,bb);Gb.remove_edge(c,d);Gb.add_edge(a,d);Gb.add_edge(c,bb)
                    if nx.is_connected(Gb):
                        rp=env.residuals(Gb); nxt.append((Gb.copy(), rp, first, V4.value_of(net,Gb,n,rp,cfg)))
                    Gb.remove_edge(a,d);Gb.remove_edge(c,bb);Gb.add_edge(a,bb);Gb.add_edge(c,d)
            if not nxt: break
            nxt.sort(key=lambda x:x[3]); beams=nxt[:width]
        first_action=beams[0][2]                                          # first move of best-V path
        base.apply_swap(G, first_action); res=env.residuals(G); traj.append(res.copy())
    return traj


def run(seeds, bands, depths, width, value_k, greedy_k, beam_b, beam_kx, eval_targets, ck_tag, tag):
    cfg=d0.D0Config(encoder="gcn", pe="fiedler", lookahead=False)
    knobs=dict(depths=depths,width=width,value_k=value_k,greedy_k=greedy_k,beam_b=beam_b,beam_kx=beam_kx,
               eval_targets=eval_targets,ck_tag=ck_tag)
    d5_io.save_manifest("exp_d5_8", tag, dict(seeds=list(seeds), bands=list(bands), **knobs))
    rows=[]
    for seed in seeds:
        etargets=e37.sample_targets(eval_targets, seed=7000+seed)
        # baselines (band-independent): random / greedy / beam-true
        rg=[]
        for ti,t in enumerate(etargets):
            spec=base.make_spec(t); sd=50_000+seed*1000+ti
            rg.append((TB.run_traj("random",spec,cfg,sd), TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k), spec, sd))
        for bname in bands:
            band=V4.get_band(bname); net=load_value_net(cfg,ck_tag,seed,bname)
            if net is None: log.warning(f"no ckpt exp_d5_4/{ck_tag}/seed{seed}/{bname} — skip"); continue
            t0=time.time()
            rnd=gg=bt=0; nT=len(etargets)
            v1=0; vb={d:0 for d in depths if d>=2}
            for ti,(rtraj,gtraj,spec,sd) in enumerate(rg):
                rnd+=TB.sat_traj(rtraj,band); gg+=TB.sat_traj(gtraj,band)
                bt+=int(bool(B.beam_plan(spec,band,cfg.T,beam_b,beam_kx,sd)))          # beam-true (greedy 초월자)
                v1+=TB.sat_traj(V4.value_traj(net,spec,cfg,sd,band,value_k),band)      # value-1step (Stage4)
                for d in vb:
                    vb[d]+=TB.sat_traj(value_beam_traj(net,spec,cfg,band,sd,width,d,value_k),band)  # value-beam depth-d
            row={"exp":"exp_d5_8","tag":tag,"seed":seed,"band":bname,
                 "random":round(100*rnd/nT,1),"greedy":round(100*gg/nT,1),"beam_true":round(100*bt/nT,1),
                 "value_1step":round(100*v1/nT,1)}
            for d in vb: row[f"value_beam_d{d}"]=round(100*vb[d]/nT,1)
            row["vbeam_best_minus_greedy"]=round(max([row["value_1step"]]+[row[f"value_beam_d{d}"] for d in vb])-row["greedy"],1)
            rows.append(row)
            log.info(f"[seed{seed}] {bname}: rnd={row['random']} greedy={row['greedy']} beam_true={row['beam_true']} "
                     f"v1={row['value_1step']} " + " ".join(f"vb{d}={row[f'value_beam_d{d}']}" for d in vb)
                     + f" (vbeam_best−greedy={row['vbeam_best_minus_greedy']:+}) ({time.time()-t0:.0f}s)")
            pfx=f"{tag}_" if tag else ""; pd.DataFrame(rows).to_csv(R/f"exp_d5_8_{pfx}raw.csv",index=False)
    aggregate(tag)


def aggregate(tag=""):
    pfx=f"{tag}_" if tag else ""; f=R/f"exp_d5_8_{pfx}raw.csv"
    if not f.exists(): log.error("no results"); return
    df=pd.read_csv(f); cols=[c for c in df.columns if c in
        ("random","greedy","beam_true","value_1step") or c.startswith("value_beam_d") or c=="vbeam_best_minus_greedy"]
    g=df.groupby("band",sort=False)[cols]; mean=g.mean().round(1); sd=g.std(ddof=1).round(1); n=g.size()
    out=mean.reset_index(); out["n_seeds"]=n.values
    out.to_csv(R/f"exp_d5_8_{pfx}summary.csv",index=False)
    log.info(f"summary → exp_d5_8_{pfx}summary.csv:\n{out.to_string(index=False)}")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2]); ap.add_argument("--bands",type=str,nargs="+",default=["u0.5","u0.4","u0.3"])
    ap.add_argument("--depths",type=int,nargs="+",default=[2,3]); ap.add_argument("--width",type=int,default=4)
    ap.add_argument("--value-k",type=int,default=6); ap.add_argument("--greedy-k",type=int,default=8)
    ap.add_argument("--beam-b",type=int,default=4); ap.add_argument("--beam-kx",type=int,default=6)
    ap.add_argument("--eval-targets",type=int,default=20); ap.add_argument("--ck-tag",type=str,default="wide12")
    ap.add_argument("--tag",type=str,default="vbeam"); ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        log.info("SMOKE: seed0, band u0.5, depths 2, 4 eval targets")
        run([0], ["u0.5"], [2], 3, 6, 8, 4, 6, 4, "wide12", "smoke"); return
    if a.aggregate: aggregate(a.tag); return
    log.info(f"device={DEV} tag={a.tag} ck={a.ck_tag}")
    run(a.seeds, a.bands, a.depths, a.width, a.value_k, a.greedy_k, a.beam_b, a.beam_kx, a.eval_targets, a.ck_tag, a.tag)


if __name__=="__main__":
    main()
