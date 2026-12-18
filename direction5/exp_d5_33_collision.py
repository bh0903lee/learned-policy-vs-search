import argparse, logging, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction4")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction0"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
import exp_d5_27_eoh_scoring as eoh
import exp37_random300_learned_vs_fixed as e37
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("d5-33"); R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
FEAT = eoh.FEATURE_KEYS


def _flatten(pool):
    rows = []
    for si, st in enumerate(pool):
        for f, im in zip(st["feats"], st["impr"]):
            vec = np.array([f[k] for k in FEAT], np.float32)
            fp = (tuple(sorted((round(f["d_a"]), round(f["d_b"])))), tuple(sorted((round(f["d_c"]), round(f["d_d"])))))
            rows.append((si, vec, float(im), fp))
    return rows


def exact_collision(rows):
    from collections import defaultdict
    groups = defaultdict(list)
    for si, vec, im, fp in rows: groups[fp].append((si, im))
    ncand = len(rows); in_coll = sum(len(v) for v in groups.values() if len(v) >= 2)
    stds = [np.std([im for _, im in v]) for v in groups.values() if len(v) >= 2]
    by_state = defaultdict(lambda: defaultdict(list))
    for si, vec, im, fp in rows: by_state[si][fp].append(im)
    confusable_states = 0; total_states = 0; regrets = []
    state_best = defaultdict(lambda: -1e9)
    for si, vec, im, fp in rows: state_best[si] = max(state_best[si], im)
    for si, fpmap in by_state.items():
        total_states += 1; conf = False; best = state_best[si]
        for fp, ims in fpmap.items():
            if len(ims) >= 2 and (max(ims) - min(ims)) > 1e-9:
                conf = True
                if abs(max(ims) - best) < 1e-9:
                    regrets.append(best - float(np.mean(ims)))
        confusable_states += int(conf)
    return dict(n_cand=ncand, collision_rate=in_coll/ncand,
                within_group_std=float(np.mean(stds)) if stds else 0.0,
                confusable_state_rate=confusable_states/max(total_states, 1),
                tie_break_regret=float(np.mean(regrets)) if regrets else 0.0)


def approx_collision(rows, K):
    X = np.array([vec for _, vec, _, _ in rows], np.float32)
    y = np.array([im for _, _, im, _ in rows], np.float32)
    Xz = (X - X.mean(0)) / (X.std(0) + 1e-9)
    K = min(K, max(2, len(rows)//5))
    lab = KMeans(n_clusters=K, n_init=8, random_state=0).fit_predict(Xz)
    tot = float(y.var()) + 1e-12
    within = 0.0
    cl_mean = {}
    for c in range(K):
        m = lab == c
        if m.sum() == 0: continue
        cl_mean[c] = float(y[m].mean()); within += float(y[m].var()) * m.sum()
    within /= len(y)
    within_frac = within / tot
    from collections import defaultdict
    by_state = defaultdict(list)
    for (si, vec, im, fp), c in zip(rows, lab): by_state[si].append((im, cl_mean.get(c, 0.0)))
    regs = []
    for si, lst in by_state.items():
        if len(lst) < 2: continue
        true_best = max(im for im, _ in lst)
        chosen = max(lst, key=lambda t: t[1])[0]
        regs.append(true_best - chosen)
    return dict(K=K, within_cluster_var_frac=within_frac, local_bayes_top1_regret=float(np.mean(regs)) if regs else 0.0)


def run(targets, n_states, k_cand, band_name, K, families, seed, tag):
    band = eoh.get_band(band_name); allrows = []
    out = []
    for fam in families:
        if fam == "ws":
            tg = e37.sample_targets(targets, seed=1000+seed)
        else:
            import exp30_ablation as base
            tg = e37.sample_targets(targets, seed=2000+seed)
        pool = eoh.build_eval_pool(tg, band, n_states, k_cand, seed)
        rows = _flatten(pool); allrows += rows
        ex = exact_collision(rows); ap = approx_collision(rows, K)
        rec = dict(family=fam, band=band_name, **ex, **ap)
        out.append(rec)
        log.info(f"[{fam}] cand={ex['n_cand']} collision_rate={ex['collision_rate']:.3f} "
                 f"confusable_state={ex['confusable_state_rate']:.3f} tie_regret={ex['tie_break_regret']:.4f}")
        log.info(f"[{fam}] within-cluster var frac={ap['within_cluster_var_frac']:.3f} "
                 f"local Bayes top-1 regret={ap['local_bayes_top1_regret']:.4f}")
    df = pd.DataFrame(out); df.to_csv(R/f"exp_d5_33_{tag+'_' if tag else ''}collision.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, default=40); ap.add_argument("--n-states", type=int, default=1000)
    ap.add_argument("--k-cand", type=int, default=16); ap.add_argument("--band", type=str, default="u0.4")
    ap.add_argument("--K", type=int, default=40); ap.add_argument("--families", type=str, default="ws")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", type=str, default="coll")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info("SMOKE"); run(3, 50, 10, "u0.4", 8, ["ws"], 0, "smoke"); return
    run(a.targets, a.n_states, a.k_cand, a.band, a.K, a.families.split(","), a.seed, a.tag)


if __name__ == "__main__":
    main()
