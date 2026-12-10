"""
exp-d4-3 (direction4, future-work #3): a HORIZON-PREDICTOR ROUTER. d3-2 found the
greedy-over-random gap is predicted almost perfectly by horizon (steps-to-satisfaction,
corr 0.99). So instead of always paying for greedy, predict up-front whether the cheap
method (random) will solve this target; if not, route to greedy. Goal: near-greedy
satisfaction at much lower average cost.

Predictor: logistic regression on warm-start features (|warm-start residuals| + target
descriptor) -> P(random fails within T at this band). Router: predict; if likely-fail
route to greedy, else random. Compare satisfaction + relative cost (random=1 unit,
greedy=greedy_k units) vs always-random / always-greedy / oracle router.

Reuses d4_tightband (bands, eval_band) + sklearn. Usage:
    python direction4/exp_d4_3_horizon_router.py --smoke
    python direction4/exp_d4_3_horizon_router.py --train 120 --test 120 --seed 0 --aggregate
"""
import argparse, glob, logging, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent/"poc")); sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import d0_common as d0, exp30_ablation as base, exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log=logging.getLogger("d4-3")
R=Path(__file__).parent/"results"; R.mkdir(exist_ok=True); KEYS=base.KEYS; TOL=base.TOL
BANDS=["u1.0","u0.6","u0.4"]; GREEDY_K=16
CFG=d0.D0Config()


def features(t, seed):
    """warm-start |residuals| (5) + target descriptor (5)."""
    env=base.SwapEnv(base.make_spec(t)); G,res=env.reset(seed)
    return np.concatenate([np.abs(res), [t[k] for k in KEYS]]).astype(np.float32)


def random_fails(t, seed, band):
    """does random FAIL to reach the band within T? (label=1 means route-to-greedy)."""
    spec=base.make_spec(t)
    return int(TB.eval_band("random", spec, CFG, band, seed0=seed) < 100.0)


def run(n_train, n_test, seed):
    tr=e37.sample_targets(n_train,seed=2000+seed); te=e37.sample_targets(n_test,seed=9000+seed); rows=[]
    for bname in BANDS:
        band=TB.BAND_DEFS[bname]
        Xtr=np.array([features(t,3000+i) for i,t in enumerate(tr)]); ytr=np.array([random_fails(t,3000+i,band) for i,t in enumerate(tr)])
        if len(set(ytr))<2:   # degenerate (all solve or all fail) -> trivial router
            clf=None
        else:
            clf=LogisticRegression(max_iter=1000).fit(Xtr,ytr)
        # evaluate on test
        rnd=grd=rout=orac=0; cost_rnd=cost_grd=cost_rout=cost_orac=0.0; nT=len(te)
        for i,t in enumerate(te):
            spec=base.make_spec(t); sd=60_000+seed*1000+i
            sr=TB.eval_band("random",spec,CFG,band,seed0=sd); sg=TB.eval_band("greedy",spec,CFG,band,seed0=sd,greedy_k=GREEDY_K)
            rnd+=sr>=100; grd+=sg>=100; cost_rnd+=1; cost_grd+=GREEDY_K
            x=features(t,60_000+seed*1000+i).reshape(1,-1)
            pred_fail = 1 if clf is None else int(clf.predict(x)[0])
            if pred_fail: rout+=sg>=100; cost_rout+=GREEDY_K
            else:         rout+=sr>=100; cost_rout+=1
            # oracle: choose the cheaper method that solves (random if it solves, else greedy)
            if sr>=100: orac+=1; cost_orac+=1
            else:       orac+=sg>=100; cost_orac+=GREEDY_K
        rows.append({"seed":seed,"band":bname,
            "random_sat":round(100*rnd/nT,1),"greedy_sat":round(100*grd/nT,1),"router_sat":round(100*rout/nT,1),"oracle_sat":round(100*orac/nT,1),
            "greedy_cost":round(cost_grd/nT,2),"router_cost":round(cost_rout/nT,2),"oracle_cost":round(cost_orac/nT,2)})
        log.info(f"[seed{seed}] {bname}: random={rows[-1]['random_sat']} greedy={rows[-1]['greedy_sat']} router={rows[-1]['router_sat']} (cost {rows[-1]['router_cost']} vs greedy {rows[-1]['greedy_cost']})")
    pd.DataFrame(rows).to_csv(R/f"exp_d4_3_seed{seed}.csv",index=False)


def aggregate():
    fs=sorted(glob.glob(str(R/"exp_d4_3_seed*.csv")))
    if not fs: log.error("no results"); return
    df=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True); df.to_csv(R/"exp_d4_3_raw.csv",index=False)
    agg=df.groupby("band",sort=False).mean(numeric_only=True).round(2).reset_index(); agg.to_csv(R/"exp_d4_3_summary.csv",index=False)
    log.info("\n"+"="*78); log.info(f"exp-d4-3 horizon router ({df['seed'].nunique()} seeds)"); log.info("="*78)
    log.info(f"  {'band':<8}{'rand':>7}{'greedy':>7}{'router':>7}{'oracle':>7} | {'r-cost':>7}{'g-cost':>7}{'save%':>7}")
    for _,r in agg.iterrows():
        save=100*(1-r['router_cost']/r['greedy_cost'])
        log.info(f"  {r['band']:<8}{r['random_sat']:>7.1f}{r['greedy_sat']:>7.1f}{r['router_sat']:>7.1f}{r['oracle_sat']:>7.1f} | {r['router_cost']:>7.1f}{r['greedy_cost']:>7.1f}{save:>6.0f}%")
    log.info("  → router가 greedy 만족률에 근접하면서 비용을 크게 아끼면 '진단(horizon) 라우팅 유용' 실증.")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--train",type=int,default=120); ap.add_argument("--test",type=int,default=120)
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--aggregate",action="store_true"); ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    if a.smoke:
        global BANDS; BANDS=["u0.6"]; a.train=8; a.test=8
    log.info(f"device={d0.DEV}"); run(a.train,a.test,a.seed)
    if a.aggregate or a.smoke: aggregate()
if __name__=="__main__": main()
