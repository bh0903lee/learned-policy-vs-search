"""
exp-d5-4 (direction5, STAGE-4): VALUE-AUGMENTED POLICY — amortize the search with a learned
NON-MYOPIC value, not with imitation.

Stages 2 & 3 finding: distilling the beam expert by IMITATION (offline BC, online DAgger) fails
— beam_bc ≈ dagger ≈ random. Diagnosis: the beam's move is chosen by its MULTI-STEP future
value, and that value is not present in local state features, so imitating the discrete argmax
(which of K moves the beam picked) is ~unlearnable (CE loss flat, ≈7% imitation-acc amplified).

Stage-4 fixes the SIGNAL, not the coverage: instead of imitating WHICH move, we regress the
VALUE of a state — specifically V(G) ≈ the best worst-scaled residual REACHABLE from G under
beam play (a smooth, non-myopic scalar). Regressing a scalar is far more learnable than
classifying an argmax. At inference the policy does a 1-step lookahead scored by the LEARNED
value: for each candidate, apply → V(G'), pick argmin. Same inference budget as greedy
(value_k = greedy_k candidate evals/step), but the value is NON-MYOPIC → can beat greedy while
being a cheap reactive policy (the search is amortized into V).

Judgment:
  - value ≈/> greedy  AND  ≫ BC/DAgger(≈random)  → "value amortizes the search" (KEY POSITIVE):
    the missing ingredient was VALUE, not imitation. § required-④ fully met by a *learned* policy.
  - value ≈ random too → even value regression fails from these features (deeper negative;
    points to richer state/value features or surrogate world-model MPC).

Reuses direction0/d0_common (Encoder/node_features/adj/DEV), poc/exp30_ablation (env/candidates),
direction4/d4_tightband (bands/run_traj/sat_traj), direction5/exp_d5_1 (worst_scaled).
Usage:
    python direction5/exp_d5_4_value_policy.py --smoke
    python direction5/exp_d5_4_value_policy.py --seed 0 --train-targets 12 --eval-targets 15 \
        --depth 3 --b 4 --k-expand 6 --rollouts 2 --rollout-len 10 --epochs 1500 \
        --value-k 8 --greedy-k 8 --aggregate
"""
import argparse, glob, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, networkx as nx, torch, torch.nn as nn
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, exp_d5_1_beam as B, d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d5-4")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV=d0.DEV
BANDS=["u0.6","u0.4","u0.3"]


def get_band(bname):
    """Band def from d4_tightband if present, else build a uniform band on the fly (e.g. u0.45)."""
    if bname in TB.BAND_DEFS: return TB.BAND_DEFS[bname]
    return (np.full(5, float(bname[1:]), np.float32), "worst")    # 'u0.45' -> uniform 0.45, worst criterion


class ValueNet(nn.Module):
    """V(G,res) → predicted best worst-scaled residual reachable from G (lower=better)."""
    def __init__(self, in_dim, cfg):
        super().__init__(); self.cfg=cfg; self.enc=d0.Encoder(in_dim, cfg); e=cfg.emb
        self.head=nn.Sequential(nn.Linear(e+5,64), nn.ReLU(), nn.Linear(64,1))
    def forward(self, An, Araw, X, res):
        h=self.enc(An,Araw,X); g=h.mean(0)
        return self.head(torch.cat([g,res],0)).squeeze()


def value_of(net, G, n, res, cfg):
    """Cheap forward: predicted reachable value of state (G,res)."""
    X=torch.tensor(d0.node_features(G,n,cfg),device=DEV)
    An=d0.norm_adj_dev(G,n); Araw=d0.dense_raw_adj(G,n) if cfg.encoder in ("gin","gat") else An
    return float(net.forward(An,Araw,X,torch.tensor(res,device=DEV)))


def beam_reachable_value(env, G0, band, depth, b, k_expand, n, abl, rr):
    """Depth-limited beam FROM G0 → best (lowest) worst-scaled reachable within depth (the
    NON-MYOPIC value target). Mirrors exp_d5_3.beam_next_action but returns the score."""
    res0=env.residuals(G0); best=B.worst_scaled(res0,band)
    if best<=1.0: return best
    beam=[(G0.copy(), best)]
    for t in range(depth):
        children=[]
        for (G,_) in beam:
            cands,_=base.candidates_for(G,n,abl)
            if not cands: continue
            pool=cands if len(cands)<=k_expand else rr.sample(cands,k_expand)
            for sw in pool:
                a,bb,c,d=sw; G.remove_edge(a,bb); G.remove_edge(c,d); G.add_edge(a,d); G.add_edge(c,bb)
                r=env.residuals(G); conn=nx.is_connected(G); sc=B.worst_scaled(r,band)
                if conn: children.append((G.copy(), sc))
                G.remove_edge(a,d); G.remove_edge(c,bb); G.add_edge(a,bb); G.add_edge(c,d)
        if not children: break
        children.sort(key=lambda x:x[1])
        best=min(best, children[0][1])
        if children[0][1]<=1.0: return children[0][1]
        beam=children[:b]
    return best


def collect(band, targets, seed, cfg, depth, b, k_expand, rollouts, rollout_len, value_k):
    """Sample states along random + greedy_worst rollouts; label each with beam-reachable value."""
    abl=cfg.cand_cfg(); data=[]
    for ti,t in enumerate(targets):
        spec=base.make_spec(t); env=base.SwapEnv(spec, forward_sweep=True)
        for ro in range(rollouts):
            sd=1000+seed*100+ti; rr=random.Random(sd*13+ro)
            G,res=env.reset(sd); G=G.copy(); n=G.number_of_nodes(); mode="rand" if ro%2==0 else "gw"
            for step in range(rollout_len):
                tv=beam_reachable_value(env,G,band,depth,b,k_expand,n,abl,rr)
                data.append((G.copy(), res.copy(), tv))
                if B.worst_scaled(res,band)<=1.0: break
                cands,_=base.candidates_for(G,n,abl)
                if not cands: break
                if mode=="rand":
                    sw=rr.choice(cands)
                else:                                   # greedy_worst step (true 1-step, capped)
                    pool=cands if len(cands)<=value_k else rr.sample(cands,value_k)
                    bestsw,bestsc=pool[0],1e9
                    for cand in pool:
                        a,bb,c,d=cand; G.remove_edge(a,bb);G.remove_edge(c,d);G.add_edge(a,d);G.add_edge(c,bb)
                        sc=B.worst_scaled(env.residuals(G),band) if nx.is_connected(G) else 1e9
                        G.remove_edge(a,d);G.remove_edge(c,bb);G.add_edge(a,bb);G.add_edge(c,d)
                        if sc<bestsc: bestsc,bestsw=sc,cand
                    sw=bestsw
                base.apply_swap(G,sw); res=env.residuals(G)
    return data


def train_value(cfg, data, epochs, seed):
    torch.manual_seed(seed)                    # ★reproducibility: fix value-net init (was uncontrolled → big run-to-run variance)
    in_dim=4+(cfg.k_pe if cfg.pe!="none" else 0); net=ValueNet(in_dim,cfg).to(DEV)
    opt=torch.optim.Adam(net.parameters(),lr=cfg.lr); rng=np.random.default_rng(seed); t0=time.time()
    if not data: return net
    tgt=np.array([min(d[2],3.0) for d in data],np.float32)      # clip extreme targets for stable MSE
    for ep in range(epochs):
        i=int(rng.integers(len(data))); G,res,_=data[i]; n=G.number_of_nodes()
        X=torch.tensor(d0.node_features(G,n,cfg),device=DEV)
        An=d0.norm_adj_dev(G,n); Araw=d0.dense_raw_adj(G,n) if cfg.encoder in ("gin","gat") else An
        pred=net.forward(An,Araw,X,torch.tensor(res,device=DEV))
        loss=(pred-torch.tensor(float(tgt[i]),device=DEV))**2
        opt.zero_grad(); loss.backward(); opt.step()
        if ep%400==0: log.info(f"    [value] ep{ep} loss={float(loss):.3f} ({time.time()-t0:.0f}s)")
    return net


def value_traj(net, spec, cfg, seed, band, value_k):
    """Roll out the value-augmented policy: 1-step lookahead scored by the LEARNED value."""
    env=base.SwapEnv(spec, forward_sweep=True); G,res=env.reset(seed); G=G.copy(); n=G.number_of_nodes()
    abl=cfg.cand_cfg(); rr=random.Random(seed*17); traj=[res.copy()]
    for t in range(cfg.T):
        cands,_=base.candidates_for(G,n,abl)
        if not cands: break
        pool=cands if len(cands)<=value_k else rr.sample(cands,value_k)
        bestsw,bestv=None,1e9
        for sw in pool:
            a,bb,c,d=sw; G.remove_edge(a,bb);G.remove_edge(c,d);G.add_edge(a,d);G.add_edge(c,bb)
            if nx.is_connected(G):
                rp=env.residuals(G); v=value_of(net,G,n,rp,cfg)
                if v<bestv: bestv,bestsw=v,sw
            G.remove_edge(a,d);G.remove_edge(c,bb);G.add_edge(a,bb);G.add_edge(c,d)
        if bestsw is None: bestsw=pool[0]
        base.apply_swap(G,bestsw); res=env.residuals(G); traj.append(res.copy())
    return traj


def run(seed, train_targets, eval_targets, depth, b, k_expand, rollouts, rollout_len, epochs, value_k, greedy_k,
        pe="none", tag=""):
    cfg=d0.D0Config(encoder="gcn", pe=pe, lookahead=False)        # pe=none cheap; pe=fiedler adds global signal
    knobs=dict(pe=pe,depth=depth,b=b,k_expand=k_expand,rollouts=rollouts,rollout_len=rollout_len,
               epochs=epochs,value_k=value_k,greedy_k=greedy_k,train_targets=train_targets,eval_targets=eval_targets)
    d5_io.save_manifest("exp_d5_4", tag, dict(seed=seed, bands=list(BANDS), **knobs))   # full config → manifests/
    ttargets=e37.sample_targets(train_targets, seed=1000+seed); etargets=e37.sample_targets(eval_targets, seed=7000+seed)
    rg=[]
    for ti,t in enumerate(etargets):
        spec=base.make_spec(t); sd=50_000+seed*1000+ti
        rg.append((TB.run_traj("random",spec,cfg,sd), TB.run_traj("greedy",spec,cfg,sd,greedy_k=greedy_k)))
    rows=[]
    for bname in BANDS:
        band=get_band(bname); t0=time.time()
        log.info(f"[seed{seed}] {bname}: collecting value targets (beam-reachable)…")
        data=collect(band,ttargets,seed,cfg,depth,b,k_expand,rollouts,rollout_len,value_k)
        log.info(f"[seed{seed}] {bname}: {len(data)} (state,value) pairs; training value net…")
        net=train_value(cfg,data,epochs,seed)
        d5_io.save_checkpoint(net, "exp_d5_4", tag, seed, bname, meta=dict(pairs=len(data), **knobs))  # value-net weights → checkpoints/
        rr=gg=vv=0
        for ti,t in enumerate(etargets):
            spec=base.make_spec(t); sd=50_000+seed*1000+ti
            rr+=TB.sat_traj(rg[ti][0],band); gg+=TB.sat_traj(rg[ti][1],band)
            vv+=TB.sat_traj(value_traj(net,spec,cfg,sd,band,value_k), band)
        nT=len(etargets)
        row={"exp":"exp_d5_4","tag":tag,"seed":seed,"band":bname,"pe":pe,   # ← self-describing id/knob columns
             "random":round(100*rr/nT,1),"greedy":round(100*gg/nT,1),
             "value":round(100*vv/nT,1),"pairs":len(data),
             "depth":depth,"value_k":value_k,"greedy_k":greedy_k,"train_targets":train_targets,"eval_targets":eval_targets}
        row["value_minus_greedy"]=round(row["value"]-row["greedy"],1)
        row["value_minus_random"]=round(row["value"]-row["random"],1)
        rows.append(row)
        log.info(f"[seed{seed}] band={bname}: random={row['random']} greedy={row['greedy']} value={row['value']} "
                 f"(v-greedy={row['value_minus_greedy']:+}, v-random={row['value_minus_random']:+}) ({time.time()-t0:.0f}s)")
        pfx=f"{tag}_" if tag else ""
        pd.DataFrame(rows).to_csv(R/f"exp_d5_4_{pfx}seed{seed}.csv",index=False)


def aggregate(tag=""):
    pfx=f"{tag}_" if tag else ""
    fs=sorted(glob.glob(str(R/f"exp_d5_4_{pfx}seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/f"exp_d5_4_{pfx}raw.csv",index=False)
    cols=["random","greedy","value","value_minus_greedy","value_minus_random"]
    g=df.groupby("band",sort=False)[cols]
    mean=g.mean().reindex(BANDS); sd=g.std(ddof=1).reindex(BANDS); n=g.size().reindex(BANDS)
    # summary with mean + sd + SE (R2: always report spread, not single numbers)
    agg=mean.round(1).reset_index(); agg["n_seeds"]=n.values
    for c in ["value","value_minus_random"]:
        agg[f"{c}_sd"]=sd[c].round(1).values
        agg[f"{c}_se"]=(sd[c]/np.sqrt(n)).round(1).values
    agg.to_csv(R/f"exp_d5_4_{pfx}summary.csv",index=False)
    ns=int(df['seed'].nunique())
    log.info("\n"+"="*88); log.info(f"exp-d5-4 value-augmented policy (tag={tag or '(default)'}, {ns} seeds)"); log.info("="*88)
    log.info(f"  {'band':<7}{'random':>8}{'greedy':>8}{'value':>8}{'v_sd':>7}{'v_se':>7}{'v−rand':>9}{'vr_sd':>7}{'n':>4}")
    for b in BANDS:
        if b not in mean.index or np.isnan(mean.loc[b,'value']): continue
        m=mean.loc[b]; s=sd.loc[b]; nb=int(n.loc[b]); se=s['value']/np.sqrt(max(nb,1))
        flag=" ★≈/>greedy" if m['value_minus_greedy']>-5 else (" (>random)" if m['value_minus_random']>5 else "")
        log.info(f"  {b:<7}{m['random']:>8.1f}{m['greedy']:>8.1f}{m['value']:>8.1f}{s['value']:>7.1f}{se:>7.1f}"
                 f"{m['value_minus_random']:>+9.1f}{s['value_minus_random']:>7.1f}{nb:>4}{flag}")
    log.info(f"  → 결과는 mean±sd로 해석. SE≤3pp 되려면 시드·타깃 늘릴 것(실험가이드2 R2). summary: exp_d5_4_{pfx}summary.csv")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--train-targets",type=int,default=12)
    ap.add_argument("--eval-targets",type=int,default=15); ap.add_argument("--depth",type=int,default=3)
    ap.add_argument("--b",type=int,default=4); ap.add_argument("--k-expand",type=int,default=6)
    ap.add_argument("--rollouts",type=int,default=2); ap.add_argument("--rollout-len",type=int,default=10)
    ap.add_argument("--epochs",type=int,default=1500); ap.add_argument("--value-k",type=int,default=8)
    ap.add_argument("--greedy-k",type=int,default=8)
    ap.add_argument("--pe",type=str,default="none"); ap.add_argument("--tag",type=str,default="")
    ap.add_argument("--bands",type=str,nargs="+",default=[])   # override band list, e.g. u0.6 u0.5 u0.45 ...
    ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    global BANDS
    if a.bands: BANDS=a.bands
    if a.aggregate and not a.smoke:      # aggregate-only: do NOT trigger a run() (would overwrite CSVs)
        aggregate(a.tag); return
    if a.smoke:
        BANDS=["u0.4"]
        run(0,3,3,2,3,4,2,6,60,4,4,pe=a.pe,tag=a.tag); aggregate(a.tag); return
    log.info(f"device={DEV} pe={a.pe} tag={a.tag or '(none)'}")
    run(a.seed,a.train_targets,a.eval_targets,a.depth,a.b,a.k_expand,a.rollouts,a.rollout_len,a.epochs,a.value_k,a.greedy_k,
        pe=a.pe,tag=a.tag)
if __name__=="__main__": main()
