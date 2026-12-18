import argparse, logging, os, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, networkx as nx
from scipy import stats as st
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import exp_d5_27_eoh_scoring as eoh
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import exp_d5_1_beam as B, d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-36")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
LOCAL_KEYS = ["d_a", "d_b", "d_c", "d_d", "delta_r", "worst_now"]
DYN_KEYS = LOCAL_KEYS + ["fied_ab", "fied_cd", "fied_prod"]


def get_band(b): return TB.BAND_DEFS[b] if b in TB.BAND_DEFS else (np.full(5, float(b[1:]), np.float32), "worst")


def _fit_eval(pool, keys, seed=0):
    ns = len(pool); rng = np.random.default_rng(seed); perm = rng.permutation(ns); ntr = int(0.8*ns)
    def rows(idxs):
        X, y, groups = [], [], []
        for gi, si in enumerate(idxs):
            st_ = pool[si]
            for f, im in zip(st_["feats"], st_["impr"]):
                X.append([f[k] for k in keys]); y.append(im); groups.append(gi)
        return np.array(X, float), np.array(y, float), np.array(groups)
    Xtr, ytr, _ = rows(perm[:ntr]); Xte, yte, gte = rows(perm[ntr:])
    sc = StandardScaler().fit(Xtr); m = Ridge(alpha=1.0).fit(sc.transform(Xtr), ytr)
    pred = m.predict(sc.transform(Xte))
    ss_res = float(((yte-pred)**2).sum()); ss_tot = float(((yte-yte.mean())**2).sum())+1e-12
    r2 = 1 - ss_res/ss_tot
    sp, reg, pacc = [], [], []
    for g in np.unique(gte):
        mask = gte == g; yy, pp = yte[mask], pred[mask]
        if len(yy) < 3 or np.std(yy) < 1e-9: continue
        if np.std(pp) > 1e-12: sp.append(st.spearmanr(pp, yy).correlation)
        reg.append(float(yy.max() - yy[int(np.argmax(pp))]))
        ag = tot = 0
        for i in range(len(yy)):
            for j in range(i+1, len(yy)):
                if abs(yy[i]-yy[j]) < 1e-12: continue
                ag += int((pp[i]-pp[j] > 0) == (yy[i]-yy[j] > 0)); tot += 1
        if tot: pacc.append(ag/tot)
    return dict(r2=r2, spearman=float(np.nanmean(sp)) if sp else np.nan,
                top1_regret=float(np.mean(reg)) if reg else np.nan,
                pairwise_acc=float(np.mean(pacc)) if pacc else np.nan, weights=m.coef_, scaler=sc)


def _rollout_policy(spec, keys, w, sc, band, T, k_cand, seed):
    cfg = d0.D0Config(encoder="gcn", pe="none"); abl = cfg.cand_cfg()
    env = base.SwapEnv(spec, forward_sweep=True); G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    rr = random.Random(seed*13)
    for t in range(T):
        if B.worst_scaled(res, band) <= 1.0: return True
        cands, pe = base.candidates_for(G, n, abl); fied = pe[:, 0] if (pe is not None and pe.shape[1] > 0) else None
        if not cands: break
        take = cands if len(cands) <= k_cand else rr.sample(cands, k_cand)
        feats = eoh._cheap_feats(G, n, take, fied, B.worst_scaled(res, band))
        X = sc.transform(np.array([[f[k] for k in keys] for f in feats], float))
        sw = take[int(np.argmax(X @ w))]
        base.apply_swap(G, sw); res = env.residuals(G)
    return B.worst_scaled(res, band) <= 1.0


def run(targets, n_states, k_cand, band_name, T, seed, tag):
    band = get_band(band_name)
    tg = e37.sample_targets(targets, seed=1000+seed)
    t0 = time.time()
    pool = eoh.build_eval_pool(tg, band, n_states, k_cand, seed)
    log.info(f"pool={len(pool)} states ({time.time()-t0:.0f}s)")
    rL = _fit_eval(pool, LOCAL_KEYS, seed); rD = _fit_eval(pool, DYN_KEYS, seed)
    log.info(f"[A supervised] LOCAL      : R²={rL['r2']:+.3f} spearman={rL['spearman']:+.3f} "
             f"top1reg={rL['top1_regret']:.3f} pairAcc={rL['pairwise_acc']:.3f}")
    log.info(f"[A supervised] +DYN_FIEDLER: R²={rD['r2']:+.3f} spearman={rD['spearman']:+.3f} "
             f"top1reg={rD['top1_regret']:.3f} pairAcc={rD['pairwise_acc']:.3f}")
    etg = e37.sample_targets(min(targets, 15), seed=7000+seed); especs = [base.make_spec(t) for t in etg]
    satL = satD = satR = satG = 0
    for sp in especs:
        s0 = 60000+seed
        satL += int(_rollout_policy(sp, LOCAL_KEYS, rL["weights"], rL["scaler"], band, T, k_cand, s0))
        satD += int(_rollout_policy(sp, DYN_KEYS, rD["weights"], rD["scaler"], band, T, k_cand, s0))
        satR += int(TB.eval_band("random", sp, d0.D0Config(), band, seed0=s0) >= 100)
        satG += int(TB.eval_band("greedy", sp, d0.D0Config(), band, seed0=s0, greedy_k=k_cand) >= 100)
    nT = len(especs)
    log.info(f"[B closed-loop] random={100*satR/nT:.0f}% LOCAL={100*satL/nT:.0f}% "
             f"DYN_FIEDLER={100*satD/nT:.0f}% greedy={100*satG/nT:.0f}%")
    rows = [dict(feature_set="LOCAL", **{k: rL[k] for k in ["r2","spearman","top1_regret","pairwise_acc"]},
                 closed_loop_sat=round(100*satL/nT, 1)),
            dict(feature_set="DYN_FIEDLER", **{k: rD[k] for k in ["r2","spearman","top1_regret","pairwise_acc"]},
                 closed_loop_sat=round(100*satD/nT, 1))]
    df = pd.DataFrame(rows); df.to_csv(R/f"exp_d5_36_{tag}_result.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, default=40); ap.add_argument("--n-states", type=int, default=1000)
    ap.add_argument("--k-cand", type=int, default=16); ap.add_argument("--band", type=str, default="u0.4")
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="ea"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info("SMOKE"); run(3, 60, 10, "u0.4", 20, 0, "smoke"); return
    run(a.targets, a.n_states, a.k_cand, a.band, a.T, a.seed, a.tag)


if __name__ == "__main__":
    main()
