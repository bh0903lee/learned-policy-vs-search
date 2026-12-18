import argparse, glob, logging, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

ROOT = Path(__file__).parent
for p in ("poc", "direction0", "direction4", "direction1", "src"):
    sys.path.insert(0, str(ROOT.parent / p))
sys.path.insert(0, str(ROOT))
import exp30_ablation as base
import d5_targets as d5t
import exp_d5_13_unified_benchmark as UNI
import d5_io

log = logging.getLogger("d5_56")
EXP = "exp_d5_56"
R = d5_io.RES
FAMILIES = ["soft_rgg", "sbm", "holme_kim"]
KEY_BANDS = ["u1.0", "u0.6", "u0.4", "u0.3", "u0.2"]
KEYS = base.KEYS
STAGE_CAPS = {"stage2": {"max_iterations": 2000}, "stage3": {"max_iterations": 1500},
              "stage4": {"max_iterations": 600}, "stage5": {"max_iterations": 500},
              "stage6": {"max_iterations": 1500}}


def sigma_e2(seq):
    d = np.array(seq, float); w = d / d.sum(); mean = (w * d).sum()
    return float((w * (d - mean) ** 2).sum())


def build_pool(fam, pool_n):
    p = R / f"{EXP}_pool_{fam}.csv"
    if p.exists():
        try:
            df = pd.read_csv(p)
            assert len(df) >= pool_n and all(k in df.columns for k in KEYS + ["degseq"])
        except Exception as e:
            log.warning(f"  [{fam}] incomplete pool cache, rebuilding ({p.name}: {type(e).__name__})")
        else:
            return _parse_pool(df, pool_n)
    gen = d5t._GEN[fam][0]
    rng = np.random.default_rng(5600 + FAMILIES.index(fam))
    rows, tried = [], 0
    while len(rows) < pool_n and tried < pool_n * 60:
        tried += 1
        try:
            G = gen(rng)
        except Exception:
            continue
        if G is None or G.number_of_nodes() < 30 or not nx.is_connected(G):
            continue
        t = d5t._target_from(G)
        if t is None:
            continue
        D = sorted((d for _, d in G.degree()), reverse=True)
        assert nx.is_graphical(D)
        rows.append(dict(fold=fam, idx=len(rows), N=len(D), kbar=round(2 * G.number_of_edges() / len(D), 3),
                         sigma_e2=round(sigma_e2(D), 3), **t, degseq="|".join(map(str, D))))
    if len(rows) < pool_n:
        raise RuntimeError(f"[{fam}] pool too small: {len(rows)}/{pool_n} (tried {tried})")
    df = pd.DataFrame(rows); df.to_csv(p, index=False)
    return _parse_pool(df, pool_n)


def _parse_pool(df, pool_n):
    out = []
    for _, r in df.iloc[:pool_n].iterrows():
        out.append(dict(target={k: float(r[k]) for k in KEYS},
                        degseq=[int(x) for x in str(r["degseq"]).split("|")],
                        N=int(r["N"]), kbar=float(r["kbar"]), sigma_e2=float(r["sigma_e2"])))
    return out


def cell_path(tag, fold, seed):
    return R / f"{d5_io.run_id(EXP, tag)}_{fold}_seed{seed}.csv"


def make_espec(item):
    D = item["degseq"]
    params = {**item["target"], "degree_seq": list(D)}
    return base.make_spec(params, n_nodes=len(D), avg_degree=float(np.mean(D)))


def assert_owndeg_warmstarts(especs, items, seed):
    t0 = time.time()
    for ti, (sp, it) in enumerate(zip(especs, items)):
        env = base.SwapEnv(sp, forward_sweep=True)
        G0, _ = env.reset(7000 + seed + ti)
        ws = sorted((d for _, d in G0.degree()), reverse=True)
        src = sorted(it["degseq"], reverse=True)
        assert ws == src, (f"degree-seq mismatch @target{ti}: warm-start != source "
                           f"(N {len(ws)} vs {len(src)}, head {ws[:5]} vs {src[:5]})")


def run_cell(fold, seed, pools, methods, episodes, greedy_k, T, tag, n_eval=None, n_train_per_fam=None):
    out = cell_path(tag, fold, seed)
    if out.exists():
        return None
    base.STAGE_CFG = dict(STAGE_CAPS)
    train_fams = [f for f in FAMILIES if f != fold]
    ttargets = [it["target"] for f in train_fams for it in pools[f][:n_train_per_fam]]
    items = pools[fold][:n_eval]
    especs = [make_espec(it) for it in items]
    d5_io.save_manifest(EXP, tag, dict(fold=fold, seed=seed, methods=methods, n_train=len(ttargets),
                                       n_eval=len(items), episodes=episodes, greedy_k=greedy_k, T=T,
                                       train_band=UNI.TRAIN_BAND, stage_caps=STAGE_CAPS,
                                       warmstart="own-degree (feasible-by-construction)"))
    log.info(f"[fold={fold} s{seed}] train={train_fams}({len(ttargets)}) eval={fold}({len(items)}, own-deg warm)")
    assert_owndeg_warmstarts(especs, items, seed)
    rows, t0 = [], time.time()
    for method in methods:
        holder = [None]
        try:
            roller = UNI.build_roller(method, holder, ttargets, seed, episodes, greedy_k, T)
            sat = UNI.eval_method(method, roller, especs, seed, greedy_k, T)
        except Exception as e:
            log.error(f"  [{fold} s{seed}] {method} FAILED: {e}"); continue
        for b in UNI.BANDS:
            rows.append(dict(exp=EXP, tag=tag, fold=fold, seed=seed, method=method,
                             family_m=UNI.FAMILY[method], band=b, sat_rate=sat[b],
                             n_eval=len(items), n_train=len(ttargets), T=T, episodes=episodes,
                             greedy_k=greedy_k, git=d5_io.git_commit()))
        log.info(f"  [{fold} s{seed}] {method:14s} " +
                 " ".join(f"{b}={sat[b]}" for b in KEY_BANDS) + f" ({time.time()-t0:.0f}s)")
    if not rows:
        log.error(f"[{fold} s{seed}] all methods failed, no CSV written"); return None
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    log.info(f"wrote {out.name} ({len(df)} rows, {time.time()-t0:.0f}s)")
    return df


def _delta_str(g, method, band):
    piv = g[g.band == band].pivot_table(index="seed", columns="method", values="sat_rate")
    if method not in piv.columns or "random" not in piv.columns:
        return "—"
    d = (piv[method] - piv["random"]).dropna()
    if len(d) == 0:
        return "—"
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return f"{d.mean():+.1f}±{se:.1f}"


def _d40_delta(d40, holdout, method, band):
    sub = d40[d40["holdout"] == holdout].set_index("method")
    if method not in sub.index or "random" not in sub.index or band not in sub.columns:
        return "—"
    return f"{sub.loc[method, band] - sub.loc['random', band]:+.1f}"


def aggregate(tag):
    files = sorted(glob.glob(str(R / f"{d5_io.run_id(EXP, tag)}_*_seed*.csv")))
    files = [f for f in files if "_pool_" not in f]
    if not files:
        print(f"[aggregate] no cell files for tag='{tag}'"); return None
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(R / f"{d5_io.run_id(EXP, tag)}_raw.csv", index=False)
    out = []
    for (fold, method, band), g in raw.groupby(["fold", "method", "band"]):
        per_seed = g.groupby("seed")["sat_rate"].mean()
        S = len(per_seed); sd = float(per_seed.std(ddof=1)) if S > 1 else 0.0
        out.append(dict(fold=fold, method=method, band=band, n_seeds=S,
                        sat_rate=round(float(per_seed.mean()), 1),
                        sat_rate_se=round(sd / math.sqrt(S), 1) if S > 1 else 0.0))
    summ = pd.DataFrame(out)
    summ["band"] = pd.Categorical(summ["band"], categories=UNI.BANDS, ordered=True)
    summ = summ.sort_values(["fold", "method", "band"]).reset_index(drop=True)
    summ.to_csv(R / f"{d5_io.run_id(EXP, tag)}_summary.csv", index=False)
    n_seeds = raw.groupby("fold")["seed"].nunique().to_dict()
    print(f"[aggregate] {tag}: {len(files)} cells, folds×seeds={n_seeds}")

    return summ


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("chdgn").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=str, default="all", choices=FAMILIES + ["all"])
    ap.add_argument("--seed", type=int, default=-1, help="-1 = all of 0..seeds-1")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--pool-n", type=int, default=12)
    ap.add_argument("--methods", type=str, default="random,greedy,value_fiedler")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--greedy-k", type=int, default=8)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--tag", type=str, default="owndeg")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    pools = {fam: build_pool(fam, a.pool_n) for fam in FAMILIES}
    if a.smoke:
        run_cell("sbm", 0, pools, ["random", "greedy", "value_fiedler"], episodes=8, greedy_k=4, T=15,
                 tag="smoke", n_eval=2, n_train_per_fam=2)
        aggregate("smoke"); log.info("SMOKE OK"); return
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    folds = FAMILIES if a.fold == "all" else [a.fold]
    seeds = list(range(a.seeds)) if a.seed < 0 else [a.seed]
    log.info(f"E2 own-deg LOFO: folds={folds} seeds={seeds} methods={methods} "
             f"pool_n={a.pool_n} episodes={a.episodes} T={a.T} tag={a.tag}")
    for fold in folds:
        for seed in seeds:
            run_cell(fold, seed, pools, methods, a.episodes, a.greedy_k, a.T, a.tag)


if __name__ == "__main__":
    main()
