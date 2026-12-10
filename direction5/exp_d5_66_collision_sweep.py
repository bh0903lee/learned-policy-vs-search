"""
exp_d5_66 — endpoint-degree collision statistics along the warm-start heterogeneity sweep of exp_d5_48
(families ws / er / pl_g3.0 / pl_g2.5 / pl_g2.1 at N=200, kbar=6; sigma_e^2 ~ 2 -> 355).
Reuses exp_d5_48.make_degseq/gen_targets (same degree sequences and targets as the sweep) and
exp_d5_33.exact_collision/approx_collision (same statistics as the 96.7% figure). Per family x seed:
n_states states x k_cand candidates at band u0.4.
Run  : PY exp_d5_66_collision_sweep.py --seed 0 --tag cs
Smoke: PY exp_d5_66_collision_sweep.py --smoke
Agg  : PY exp_d5_66_collision_sweep.py --aggregate --tag cs
"""
import argparse, glob, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd
import exp_d5_48_warmstart as WS
import exp_d5_33_collision as COL
import exp_d5_27_eoh_scoring as eoh
import exp30_ablation as base
import d4_tightband as TB
import d5_io
log = logging.getLogger("d5_66"); EXP = "exp_d5_66"

def run(seed, families, n_targets, n_states, k_cand, K, tag):
    band = TB.BAND_DEFS["u0.4"] if "u0.4" in TB.BAND_DEFS else (np.full(5, 0.4, np.float32), "worst")
    rows = []
    for fam in families:
        t0 = time.time()
        base.N_NODES = 200; base.AVG_DEG = 6.0; base.STAGE_CFG = dict(WS.STAGE_CAPS)
        D = WS.make_degseq(fam, 200, 6, seed); base.DEGREE_SEQ = D; s2 = WS.sigma_e2(D)
        targets = WS.gen_targets(n_targets, 7000 + seed)
        pool = eoh.build_eval_pool(targets, band, n_states, k_cand, seed)
        r = COL._flatten(pool)
        ex = COL.exact_collision(r); ap = COL.approx_collision(r, K)
        rows.append(dict(exp=EXP, tag=tag, seed=seed, family=fam, sigma_e2=round(s2, 2), n_states=len(pool), **ex, **ap))
        log.info(f"[s{seed}] {fam:8s} σe²={s2:6.1f} n_cand={ex['n_cand']} collision={ex['collision_rate']:.3f} "
                 f"confusable={ex['confusable_state_rate']:.3f} within_var={ap['within_cluster_var_frac']:.3f} "
                 f"regret={ap['local_bayes_top1_regret']:.3f} ({time.time()-t0:.0f}s)")
        pd.DataFrame(rows).to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed{seed}.csv", index=False)
    base.DEGREE_SEQ = None
    return pd.DataFrame(rows)

def aggregate(tag):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_seed*.csv")))])
    g = d.groupby("family").agg(sigma_e2=("sigma_e2", "mean"), n_seeds=("seed", "nunique"),
                               collision=("collision_rate", "mean"), collision_se=("collision_rate", "sem"),
                               confusable=("confusable_state_rate", "mean"), confusable_se=("confusable_state_rate", "sem"),
                               within_var=("within_cluster_var_frac", "mean"), within_var_se=("within_cluster_var_frac", "sem"),
                               regret=("local_bayes_top1_regret", "mean"), regret_se=("local_bayes_top1_regret", "sem")).sort_values("sigma_e2")
    g.to_csv(d5_io.RES / f"{d5_io.run_id(EXP, tag)}_summary.csv")
    md = "# exp_d5_66 collision statistics along the warm-start sweep (u=0.4, mean±SE over seeds)\n\n" + g.round(3).to_markdown()
    (d5_io.RES / f"260828_collision_sweep_{tag}.md").write_text(md); print(md)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--families", default=",".join(WS.FAMILIES_A))
    ap.add_argument("--n-targets", type=int, default=8); ap.add_argument("--n-states", type=int, default=200)
    ap.add_argument("--k-cand", type=int, default=16); ap.add_argument("--K", type=int, default=40)
    ap.add_argument("--tag", default="cs"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    if a.aggregate: aggregate(a.tag); return
    if a.smoke: run(0, ["ws", "pl_g2.1"], 2, 6, 6, 4, "smoke"); print("SMOKE OK"); return
    run(a.seed, a.families.split(","), a.n_targets, a.n_states, a.k_cand, a.K, a.tag)

if __name__ == "__main__":
    main()
